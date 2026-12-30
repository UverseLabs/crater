//! Deterministic, handle-constrained deformation of indexed triangle meshes.
//!
//! This module solves a harmonic displacement field on the mesh's indexed
//! edge graph. Handle positions are hard constraints. Callers may either make
//! every non-handle vertex free or provide an explicit free-vertex set; every
//! other vertex is fixed at its source position. Connectivity, vertex order,
//! vertex channels, and triangle materials are preserved exactly.
//!
//! The graph is topological rather than geometric: every distinct non-self
//! edge named by a triangle is used once, regardless of facet winding or edge
//! incidence. Consequently open boundaries, orientation conflicts,
//! non-manifold edges, and degenerate facets can be preserved explicitly. No
//! repair, welding, component deletion, or implicit normal recomputation is
//! performed. Unreferenced free vertices and unanchored free components remain
//! unchanged. Stored normals and tangents are attributes and are deliberately
//! retained byte-for-byte; callers that want deformed shading frames must
//! recompute them separately.
//!
//! The solved energy is the weighted sum of squared displacement differences
//! across graph edges. This is harmonic deformation, not as-rigid-as-possible
//! (ARAP) deformation: a common translation propagates naturally and dense
//! boundary handles can describe rotations, but sparse handles under a large
//! rotation may shear or flatten local detail. No rigidity claim is made.

use std::collections::TryReserveError;

use thiserror::Error;

use crate::{Mesh, MeshAttributes, TopologyReport};

const UNMAPPED: usize = usize::MAX;
const MAXIMUM_SUPPORTED_ITERATIONS: u32 = 1_000_000;

#[cfg(test)]
#[path = "deformation_fma_tests.rs"]
mod deformation_fma_tests;

/// How a diagnosed topology condition is handled before deformation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DeformationTopologyHandling {
    /// Accept the condition and preserve the indexed topology exactly.
    #[default]
    Preserve,
    /// Reject a mesh containing the condition.
    Reject,
}

/// Independent topology policies for deformation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeformationTopologyPolicy {
    pub open_boundaries: DeformationTopologyHandling,
    pub non_manifold_edges: DeformationTopologyHandling,
    pub orientation_conflicts: DeformationTopologyHandling,
    pub degenerate_triangles: DeformationTopologyHandling,
    pub unreferenced_vertices: DeformationTopologyHandling,
}

/// Edge weights used by the harmonic displacement solve.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DeformationWeighting {
    /// Give every distinct indexed edge weight one.
    #[default]
    Uniform,
    /// Weight an edge by the inverse of its source-space Euclidean length.
    /// Distinct coincident vertices are rejected because this weight is
    /// undefined for their edge.
    InverseSourceEdgeLength,
}

/// Bounded preprocessing and iterative-solve configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshDeformationOptions {
    pub weighting: DeformationWeighting,
    pub topology: DeformationTopologyPolicy,
    /// Maximum conjugate-gradient iterations. Must be non-zero.
    pub maximum_iterations: u32,
    /// Relative residual tolerance. Must be finite and non-negative.
    pub relative_tolerance: f64,
    /// Absolute residual tolerance. Must be finite and non-negative.
    pub absolute_tolerance: f64,
    /// Refuse preprocessing above this vertex count.
    pub maximum_vertices: usize,
    /// Refuse preprocessing above this number of unique undirected edges.
    pub maximum_unique_edges: usize,
    /// Refuse preprocessing above this number of raw triangle edge events.
    /// This is separate from the unique-edge limit so duplicate and highly
    /// non-manifold soups retain their explicit semantics.
    pub maximum_edge_events: usize,
}

impl Default for MeshDeformationOptions {
    fn default() -> Self {
        Self {
            weighting: DeformationWeighting::Uniform,
            topology: DeformationTopologyPolicy::default(),
            maximum_iterations: 1_024,
            relative_tolerance: 1.0e-10,
            absolute_tolerance: 1.0e-12,
            maximum_vertices: 20_000_000,
            maximum_unique_edges: 60_000_000,
            maximum_edge_events: 180_000_000,
        }
    }
}

/// One exact positional constraint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeformationHandle {
    pub vertex: u32,
    /// Required output position. Since meshes store `f32`, using an `f32`
    /// target makes exact hard-constraint semantics unambiguous.
    pub target: [f32; 3],
}

/// Hard constraints and the optional explicit set of solve variables.
#[derive(Clone, Copy, Debug)]
pub struct DeformationConstraints<'a> {
    pub handles: &'a [DeformationHandle],
    /// `None` makes every non-handle vertex free. `Some` makes only the listed
    /// non-handle vertices free; all unspecified vertices stay fixed at their
    /// source positions. The list must be unique and must not contain handles.
    pub free_vertices: Option<&'a [u32]>,
}

/// Compact provenance for an operation that preserves indexed identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeformationProvenance {
    /// Output vertex `i` is source vertex `i`.
    pub identity_vertex_map: bool,
    /// Output triangle `i` is source triangle `i` with identical indices.
    pub identity_triangle_map: bool,
    /// Sorted vertices whose positions were supplied as hard constraints.
    pub handle_vertices: Vec<u32>,
    /// Sorted vertices included as variables in the linear solve.
    pub solved_free_vertices: Vec<u32>,
}

/// Auditable result metrics for one solve.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshDeformationReport {
    pub topology_before: TopologyReport,
    pub topology_after: TopologyReport,
    pub weighting: DeformationWeighting,
    pub handle_count: usize,
    pub requested_free_vertices: usize,
    pub solved_free_vertices: usize,
    /// Free vertices in unanchored components, including unreferenced ones.
    pub unchanged_unanchored_vertices: usize,
    pub requested_maximum_iterations: u32,
    pub completed_iterations: u32,
    /// Whether the iterative `f64` displacement solve reached its configured
    /// residual threshold. The final mesh is subsequently rounded to `f32`.
    pub converged: bool,
    pub initial_residual_norm: f64,
    pub final_residual_norm: f64,
    pub moved_vertices: usize,
    pub maximum_displacement: f64,
    /// This is exactly zero for every successful result because handles are
    /// copied from their requested `f32` targets after the iterative solve.
    pub maximum_handle_error: f64,
    pub provenance: DeformationProvenance,
}

/// Deformed mesh and its complete report.
#[derive(Clone, Debug)]
pub struct MeshDeformationResult {
    pub mesh: Mesh,
    pub report: MeshDeformationReport,
}

/// Errors specific to bounded deformation preparation or solving.
#[derive(Debug, Error)]
pub enum DeformationError {
    #[error("deformation requires at least one handle")]
    NoHandles,
    #[error("{field} must be finite and non-negative")]
    InvalidTolerance { field: &'static str },
    #[error("maximum_iterations must be non-zero")]
    InvalidIterationLimit,
    #[error("maximum_iterations {requested} exceeds supported safety limit {supported_maximum}")]
    IterationLimitTooLarge {
        requested: u32,
        supported_maximum: u32,
    },
    #[error("all deformation capacity limits must be non-zero")]
    InvalidCapacityLimit,
    #[error("mesh has {actual} {resource}, exceeding configured limit {limit}")]
    CapacityLimit {
        resource: &'static str,
        actual: usize,
        limit: usize,
    },
    #[error("allocation failed while preparing {resource}")]
    AllocationFailed {
        resource: &'static str,
        #[source]
        source: TryReserveError,
    },
    #[error("{kind} index {vertex} is outside the mesh's {vertex_count} vertices")]
    InvalidVertex {
        kind: &'static str,
        vertex: u32,
        vertex_count: usize,
    },
    #[error("{kind} vertex {vertex} is listed more than once")]
    DuplicateVertex { kind: &'static str, vertex: u32 },
    #[error("vertex {vertex} cannot be both a handle and a free vertex")]
    ConflictingVertexRole { vertex: u32 },
    #[error("handle vertex {vertex} has a non-finite target")]
    NonFiniteHandleTarget { vertex: u32 },
    #[error("topology policy rejects {kind}; mesh contains {count}")]
    TopologyRejected { kind: &'static str, count: usize },
    #[error("inverse-length weighting is undefined for coincident edge ({first}, {second})")]
    CoincidentWeightedEdge { first: u32, second: u32 },
    #[error("solver encountered a non-finite or non-positive conjugate-gradient denominator")]
    SolverBreakdown,
    #[error("deformed coordinate of vertex {vertex} cannot be represented as finite f32")]
    OutputCoordinateOverflow { vertex: u32 },
    #[error("deformation violated an internal mesh-output invariant")]
    OutputInvariantViolation,
}

#[derive(Clone, Copy, Debug)]
struct Neighbor {
    vertex: u32,
    weight: f64,
}

#[derive(Clone, Debug)]
struct EdgeGraph {
    offsets: Vec<usize>,
    neighbors: Vec<Neighbor>,
    unique_edges: usize,
}

/// Reusable source mesh and weighted edge graph.
///
/// Preparing once amortizes topology analysis, edge sorting, deduplication,
/// and source-length weighting across changing handle targets. It is a
/// structural cache, not an exact-result cache.
#[derive(Clone, Debug)]
pub struct PreparedMeshDeformation {
    mesh: Mesh,
    topology: TopologyReport,
    graph: EdgeGraph,
    options: MeshDeformationOptions,
}

impl PreparedMeshDeformation {
    pub fn new(mesh: &Mesh, options: MeshDeformationOptions) -> Result<Self, DeformationError> {
        validate_options(options)?;
        let indexed_vertex_limit = (u32::MAX as usize).saturating_add(1);
        if mesh.vertex_count() > indexed_vertex_limit {
            return Err(DeformationError::CapacityLimit {
                resource: "u32-addressable vertices",
                actual: mesh.vertex_count(),
                limit: indexed_vertex_limit,
            });
        }
        if mesh.vertex_count() > options.maximum_vertices {
            return Err(DeformationError::CapacityLimit {
                resource: "vertices",
                actual: mesh.vertex_count(),
                limit: options.maximum_vertices,
            });
        }
        // This hard event-count guard must precede topology diagnosis: the
        // latter is linear in triangle count and allocates one event per edge.
        let edge_event_count = checked_edge_event_count(mesh, options.maximum_edge_events)?;
        let topology = robust_topology_report(mesh, edge_event_count)?;
        validate_topology(&topology, options.topology)?;
        let graph = EdgeGraph::build(mesh, options, edge_event_count)?;
        Ok(Self {
            mesh: mesh.clone(),
            topology,
            graph,
            options,
        })
    }

    pub fn source_mesh(&self) -> &Mesh {
        &self.mesh
    }

    pub fn unique_edge_count(&self) -> usize {
        self.graph.unique_edges
    }

    pub fn deform(
        &self,
        constraints: DeformationConstraints<'_>,
    ) -> Result<MeshDeformationResult, DeformationError> {
        let selection = Selection::build(&self.mesh, &self.graph, constraints)?;
        let solve = solve_displacements(
            &self.mesh,
            &self.graph,
            &selection,
            self.options.maximum_iterations,
            self.options.relative_tolerance,
            self.options.absolute_tolerance,
        )?;
        self.assemble(selection, solve)
    }

    fn assemble(
        &self,
        selection: Selection,
        solve: SolveResult,
    ) -> Result<MeshDeformationResult, DeformationError> {
        let mut vertices = try_clone_slice(self.mesh.vertices(), "output vertices")?;
        for (&vertex, &target) in selection
            .handle_vertices
            .iter()
            .zip(&selection.handle_targets)
        {
            vertices[vertex as usize] = target;
        }
        for (local, &vertex) in selection.active_free.iter().enumerate() {
            let source = self.mesh.vertices()[vertex as usize];
            let displacement = solve.displacements[local];
            let output = [
                f64::from(source[0]) + displacement[0],
                f64::from(source[1]) + displacement[1],
                f64::from(source[2]) + displacement[2],
            ];
            let converted = [output[0] as f32, output[1] as f32, output[2] as f32];
            if !converted.iter().all(|coordinate| coordinate.is_finite()) {
                return Err(DeformationError::OutputCoordinateOverflow { vertex });
            }
            vertices[vertex as usize] = converted;
        }

        let (moved_vertices, maximum_displacement) = vertices
            .iter()
            .zip(self.mesh.vertices())
            .fold((0_usize, 0.0_f64), |(count, maximum), (output, source)| {
                let dx = f64::from(output[0]) - f64::from(source[0]);
                let dy = f64::from(output[1]) - f64::from(source[1]);
                let dz = f64::from(output[2]) - f64::from(source[2]);
                let distance = fma(dx, dx, fma(dy, dy, dz * dz)).sqrt();
                (
                    count + usize::from(!position_bits_equal(*output, *source)),
                    maximum.max(distance),
                )
            });

        let output_mesh = if moved_vertices == 0 {
            self.mesh.clone()
        } else {
            Mesh::new_with_attributes(
                vertices,
                try_clone_slice(self.mesh.triangles(), "output triangles")?,
                try_clone_attributes(self.mesh.attributes())?,
                self.mesh
                    .triangle_materials()
                    .map(|values| try_clone_slice(values, "triangle materials"))
                    .transpose()?,
            )
            .map_err(|_| DeformationError::OutputInvariantViolation)?
        };
        let topology_after = if moved_vertices == 0 {
            self.topology.clone()
        } else {
            robust_geometry_report(&output_mesh, &self.topology)
        };
        let requested_free_vertices = selection.requested_free_count;
        let solved_free_vertices = selection.active_free.len();
        let handle_count = selection.handle_vertices.len();
        let provenance = DeformationProvenance {
            identity_vertex_map: true,
            identity_triangle_map: true,
            handle_vertices: selection.handle_vertices,
            solved_free_vertices: selection.active_free,
        };

        Ok(MeshDeformationResult {
            mesh: output_mesh,
            report: MeshDeformationReport {
                topology_before: self.topology.clone(),
                topology_after,
                weighting: self.options.weighting,
                handle_count,
                requested_free_vertices,
                solved_free_vertices,
                unchanged_unanchored_vertices: requested_free_vertices
                    .saturating_sub(solved_free_vertices),
                requested_maximum_iterations: self.options.maximum_iterations,
                completed_iterations: solve.iterations,
                converged: solve.converged,
                initial_residual_norm: solve.initial_residual,
                final_residual_norm: solve.final_residual,
                moved_vertices,
                maximum_displacement,
                maximum_handle_error: 0.0,
                provenance,
            },
        })
    }
}

/// Prepares and solves one deformation.
///
/// The implementation is deliberately serial on every target, including
/// native builds, so sorted graph order and `f64` accumulation produce
/// repeatable results independent of worker count. The prepared form should be
/// preferred for interactive CPU-mesh workflows with changing handle targets.
pub fn deform_mesh(
    mesh: &Mesh,
    constraints: DeformationConstraints<'_>,
    options: MeshDeformationOptions,
) -> Result<MeshDeformationResult, DeformationError> {
    PreparedMeshDeformation::new(mesh, options)?.deform(constraints)
}

/// `a * b + c`. WebAssembly has no such instruction and would compute the
/// fused form in software, which took two thirds of a solve.
#[inline(always)]
fn fma(a: f64, b: f64, c: f64) -> f64 {
    if cfg!(target_arch = "wasm32") {
        a * b + c
    } else {
        a.mul_add(b, c)
    }
}

fn validate_options(options: MeshDeformationOptions) -> Result<(), DeformationError> {
    if options.maximum_iterations == 0 {
        return Err(DeformationError::InvalidIterationLimit);
    }
    if options.maximum_iterations > MAXIMUM_SUPPORTED_ITERATIONS {
        return Err(DeformationError::IterationLimitTooLarge {
            requested: options.maximum_iterations,
            supported_maximum: MAXIMUM_SUPPORTED_ITERATIONS,
        });
    }
    if !options.relative_tolerance.is_finite() || options.relative_tolerance < 0.0 {
        return Err(DeformationError::InvalidTolerance {
            field: "relative_tolerance",
        });
    }
    if !options.absolute_tolerance.is_finite() || options.absolute_tolerance < 0.0 {
        return Err(DeformationError::InvalidTolerance {
            field: "absolute_tolerance",
        });
    }
    if options.maximum_vertices == 0
        || options.maximum_unique_edges == 0
        || options.maximum_edge_events == 0
    {
        return Err(DeformationError::InvalidCapacityLimit);
    }
    Ok(())
}

fn validate_topology(
    report: &TopologyReport,
    policy: DeformationTopologyPolicy,
) -> Result<(), DeformationError> {
    for (handling, kind, count) in [
        (
            policy.open_boundaries,
            "open boundary edges",
            report.boundary_edges,
        ),
        (
            policy.non_manifold_edges,
            "non-manifold edges",
            report.non_manifold_edges,
        ),
        (
            policy.orientation_conflicts,
            "orientation-conflict edges",
            report.orientation_conflicts,
        ),
        (
            policy.degenerate_triangles,
            "degenerate triangles",
            report.degenerate_triangles,
        ),
        (
            policy.unreferenced_vertices,
            "unreferenced vertices",
            report.unreferenced_vertices,
        ),
    ] {
        if handling == DeformationTopologyHandling::Reject && count != 0 {
            return Err(DeformationError::TopologyRejected { kind, count });
        }
    }
    Ok(())
}

impl EdgeGraph {
    fn build(
        mesh: &Mesh,
        options: MeshDeformationOptions,
        edge_events: usize,
    ) -> Result<Self, DeformationError> {
        let mut edges = Vec::new();
        try_reserve_exact(&mut edges, edge_events, "edge events")?;
        for &[a, b, c] in mesh.triangles() {
            for (first, second) in [(a, b), (b, c), (c, a)] {
                if first != second {
                    edges.push(if first < second {
                        (first, second)
                    } else {
                        (second, first)
                    });
                }
            }
        }
        edges.sort_unstable();
        edges.dedup();
        if edges.len() > options.maximum_unique_edges {
            return Err(DeformationError::CapacityLimit {
                resource: "unique edges",
                actual: edges.len(),
                limit: options.maximum_unique_edges,
            });
        }

        let mut degrees = zeroed_vec(mesh.vertex_count(), "vertex degrees")?;
        for &(first, second) in &edges {
            degrees[first as usize] =
                degrees[first as usize]
                    .checked_add(1)
                    .ok_or(DeformationError::CapacityLimit {
                        resource: "vertex degree",
                        actual: usize::MAX,
                        limit: options.maximum_unique_edges,
                    })?;
            degrees[second as usize] =
                degrees[second as usize]
                    .checked_add(1)
                    .ok_or(DeformationError::CapacityLimit {
                        resource: "vertex degree",
                        actual: usize::MAX,
                        limit: options.maximum_unique_edges,
                    })?;
        }
        let offset_count =
            mesh.vertex_count()
                .checked_add(1)
                .ok_or(DeformationError::CapacityLimit {
                    resource: "adjacency offsets",
                    actual: usize::MAX,
                    limit: options.maximum_vertices.saturating_add(1),
                })?;
        let mut offsets = zeroed_vec(offset_count, "adjacency offsets")?;
        for vertex in 0..mesh.vertex_count() {
            offsets[vertex + 1] = offsets[vertex].checked_add(degrees[vertex]).ok_or(
                DeformationError::CapacityLimit {
                    resource: "directed adjacency entries",
                    actual: usize::MAX,
                    limit: options.maximum_unique_edges.saturating_mul(2),
                },
            )?;
        }
        let directed_count = offsets[mesh.vertex_count()];
        let mut neighbors = Vec::new();
        try_reserve_exact(&mut neighbors, directed_count, "adjacency entries")?;
        neighbors.resize(
            directed_count,
            Neighbor {
                vertex: 0,
                weight: 0.0,
            },
        );
        let mut cursors = try_clone_slice(
            &offsets[..mesh.vertex_count()],
            "adjacency insertion cursors",
        )?;
        for &(first, second) in &edges {
            let weight = edge_weight(mesh, first, second, options.weighting)?;
            neighbors[cursors[first as usize]] = Neighbor {
                vertex: second,
                weight,
            };
            cursors[first as usize] += 1;
            neighbors[cursors[second as usize]] = Neighbor {
                vertex: first,
                weight,
            };
            cursors[second as usize] += 1;
        }
        for vertex in 0..mesh.vertex_count() {
            neighbors[offsets[vertex]..offsets[vertex + 1]]
                .sort_unstable_by_key(|neighbor| neighbor.vertex);
        }
        Ok(Self {
            offsets,
            neighbors,
            unique_edges: edges.len(),
        })
    }

    fn neighbors(&self, vertex: usize) -> &[Neighbor] {
        &self.neighbors[self.offsets[vertex]..self.offsets[vertex + 1]]
    }
}

fn checked_edge_event_count(mesh: &Mesh, limit: usize) -> Result<usize, DeformationError> {
    let edge_events =
        mesh.triangle_count()
            .checked_mul(3)
            .ok_or(DeformationError::CapacityLimit {
                resource: "triangle edge events",
                actual: usize::MAX,
                limit,
            })?;
    if edge_events > limit {
        Err(DeformationError::CapacityLimit {
            resource: "triangle edge events",
            actual: edge_events,
            limit,
        })
    } else {
        Ok(edge_events)
    }
}

#[derive(Clone, Copy, Debug)]
struct TopologyEdgeEvent {
    first: u32,
    second: u32,
    direction: i8,
}

/// Deformation uses its own f64 geometry diagnosis because policy decisions
/// must not depend on f32 cross-product underflow/overflow at valid mesh
/// scales. Edge incidence remains purely indexed and exact.
fn robust_topology_report(
    mesh: &Mesh,
    edge_event_count: usize,
) -> Result<TopologyReport, DeformationError> {
    let mut report = TopologyReport {
        vertex_count: mesh.vertex_count(),
        triangle_count: mesh.triangle_count(),
        ..TopologyReport::default()
    };
    let mut events = Vec::new();
    try_reserve_exact(&mut events, edge_event_count, "topology edge events")?;
    let mut referenced = filled_vec(mesh.vertex_count(), false, "topology references")?;
    for &[a, b, c] in mesh.triangles() {
        referenced[a as usize] = true;
        referenced[b as usize] = true;
        referenced[c as usize] = true;
        report.degenerate_triangles += usize::from(robust_degenerate_triangle(mesh, a, b, c));
        report.signed_volume += robust_triangle_volume(mesh, a, b, c);
        for (from, to) in [(a, b), (b, c), (c, a)] {
            let (first, second) = if from < to { (from, to) } else { (to, from) };
            events.push(TopologyEdgeEvent {
                first,
                second,
                direction: if from < to { 1 } else { -1 },
            });
        }
    }
    events.sort_unstable_by_key(|event| (event.first, event.second, event.direction));
    let mut offset = 0;
    while offset < events.len() {
        let first = events[offset].first;
        let second = events[offset].second;
        let mut end = offset + 1;
        let mut direction_balance = i128::from(events[offset].direction);
        while end < events.len() && events[end].first == first && events[end].second == second {
            direction_balance += i128::from(events[end].direction);
            end += 1;
        }
        match end - offset {
            1 => report.boundary_edges += 1,
            2 if direction_balance != 0 => report.orientation_conflicts += 1,
            2 => {}
            _ => report.non_manifold_edges += 1,
        }
        offset = end;
    }
    report.unreferenced_vertices = referenced.iter().filter(|&&value| !value).count();
    Ok(report)
}

fn robust_geometry_report(mesh: &Mesh, connectivity: &TopologyReport) -> TopologyReport {
    let mut report = connectivity.clone();
    report.degenerate_triangles = 0;
    report.signed_volume = 0.0;
    for &[a, b, c] in mesh.triangles() {
        report.degenerate_triangles += usize::from(robust_degenerate_triangle(mesh, a, b, c));
        report.signed_volume += robust_triangle_volume(mesh, a, b, c);
    }
    report
}

fn robust_degenerate_triangle(mesh: &Mesh, a: u32, b: u32, c: u32) -> bool {
    if a == b || b == c || c == a {
        return true;
    }
    let a = position_f64(mesh, a);
    let b = position_f64(mesh, b);
    let c = position_f64(mesh, c);
    let ab = subtract(b, a);
    let ac = subtract(c, a);
    let bc = subtract(c, b);
    let maximum_edge_squared = squared_length(ab)
        .max(squared_length(ac))
        .max(squared_length(bc));
    let cross = cross(ab, ac);
    let area_squared = squared_length(cross);
    // Symmetric in vertex permutation and conditioned by the triangle's own
    // scale. All finite f32 coordinate differences and fourth powers fit f64.
    area_squared <= maximum_edge_squared * maximum_edge_squared * 1.0e-12
}

fn robust_triangle_volume(mesh: &Mesh, a: u32, b: u32, c: u32) -> f64 {
    let [a, b, c] = if a <= b && a <= c {
        [a, b, c]
    } else if b <= c {
        [b, c, a]
    } else {
        [c, a, b]
    };
    let a = position_f64(mesh, a);
    let b = position_f64(mesh, b);
    let c = position_f64(mesh, c);
    dot(a, cross(b, c)) / 6.0
}

fn position_f64(mesh: &Mesh, vertex: u32) -> [f64; 3] {
    let position = mesh.vertices()[vertex as usize];
    [
        f64::from(position[0]),
        f64::from(position[1]),
        f64::from(position[2]),
    ]
}

fn subtract(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn squared_length(value: [f64; 3]) -> f64 {
    fma(value[0], value[0], fma(value[1], value[1], value[2] * value[2]))
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        fma(a[1], b[2], -a[2] * b[1]),
        fma(a[2], b[0], -a[0] * b[2]),
        fma(a[0], b[1], -a[1] * b[0]),
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    fma(a[0], b[0], fma(a[1], b[1], a[2] * b[2]))
}

fn edge_weight(
    mesh: &Mesh,
    first: u32,
    second: u32,
    weighting: DeformationWeighting,
) -> Result<f64, DeformationError> {
    match weighting {
        DeformationWeighting::Uniform => Ok(1.0),
        DeformationWeighting::InverseSourceEdgeLength => {
            let a = mesh.vertices()[first as usize];
            let b = mesh.vertices()[second as usize];
            let dx = f64::from(a[0]) - f64::from(b[0]);
            let dy = f64::from(a[1]) - f64::from(b[1]);
            let dz = f64::from(a[2]) - f64::from(b[2]);
            let length = fma(dx, dx, fma(dy, dy, dz * dz)).sqrt();
            if length == 0.0 {
                Err(DeformationError::CoincidentWeightedEdge { first, second })
            } else {
                Ok(1.0 / length)
            }
        }
    }
}

#[derive(Debug)]
struct Selection {
    handle_vertices: Vec<u32>,
    handle_targets: Vec<[f32; 3]>,
    roles: Vec<VertexRole>,
    active_free: Vec<u32>,
    active_mapping: Vec<usize>,
    requested_free_count: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VertexRole {
    Fixed,
    Handle,
    CandidateFree,
    ActiveFree,
}

impl Selection {
    fn build(
        mesh: &Mesh,
        graph: &EdgeGraph,
        constraints: DeformationConstraints<'_>,
    ) -> Result<Self, DeformationError> {
        if constraints.handles.is_empty() {
            return Err(DeformationError::NoHandles);
        }
        if constraints.handles.len() > mesh.vertex_count() {
            return Err(DeformationError::CapacityLimit {
                resource: "handle constraints",
                actual: constraints.handles.len(),
                limit: mesh.vertex_count(),
            });
        }
        if let Some(free_vertices) = constraints.free_vertices
            && free_vertices.len() > mesh.vertex_count()
        {
            return Err(DeformationError::CapacityLimit {
                resource: "free-vertex constraints",
                actual: free_vertices.len(),
                limit: mesh.vertex_count(),
            });
        }
        let mut handles = try_clone_slice(constraints.handles, "deformation handles")?;
        handles.sort_unstable_by_key(|handle| handle.vertex);
        for (index, handle) in handles.iter().enumerate() {
            validate_vertex("handle", handle.vertex, mesh.vertex_count())?;
            if !handle.target.iter().all(|value| value.is_finite()) {
                return Err(DeformationError::NonFiniteHandleTarget {
                    vertex: handle.vertex,
                });
            }
            if index != 0 && handles[index - 1].vertex == handle.vertex {
                return Err(DeformationError::DuplicateVertex {
                    kind: "handle",
                    vertex: handle.vertex,
                });
            }
        }

        let mut roles = filled_vec(mesh.vertex_count(), VertexRole::Fixed, "vertex roles")?;
        if constraints.free_vertices.is_none() {
            roles.fill(VertexRole::CandidateFree);
        } else if let Some(free_vertices) = constraints.free_vertices {
            let mut sorted = try_clone_slice(free_vertices, "free vertices")?;
            sorted.sort_unstable();
            for (index, &vertex) in sorted.iter().enumerate() {
                validate_vertex("free", vertex, mesh.vertex_count())?;
                if index != 0 && sorted[index - 1] == vertex {
                    return Err(DeformationError::DuplicateVertex {
                        kind: "free",
                        vertex,
                    });
                }
                roles[vertex as usize] = VertexRole::CandidateFree;
            }
        }
        for handle in &handles {
            if constraints.free_vertices.is_some()
                && roles[handle.vertex as usize] == VertexRole::CandidateFree
            {
                return Err(DeformationError::ConflictingVertexRole {
                    vertex: handle.vertex,
                });
            }
            roles[handle.vertex as usize] = VertexRole::Handle;
        }
        let requested_free_count = roles
            .iter()
            .filter(|&&role| role == VertexRole::CandidateFree)
            .count();

        let mut visited = filled_vec(mesh.vertex_count(), false, "component visitation")?;
        let mut stack = Vec::new();
        let mut component = Vec::new();
        try_reserve_exact(
            &mut stack,
            requested_free_count,
            "component traversal stack",
        )?;
        try_reserve_exact(&mut component, requested_free_count, "component vertices")?;
        let mut active_free = Vec::new();
        try_reserve_exact(
            &mut active_free,
            requested_free_count,
            "active free vertices",
        )?;
        for start in 0..mesh.vertex_count() {
            if roles[start] != VertexRole::CandidateFree || visited[start] {
                continue;
            }
            stack.clear();
            component.clear();
            stack.push(start as u32);
            visited[start] = true;
            let mut anchored = false;
            while let Some(vertex) = stack.pop() {
                component.push(vertex);
                for neighbor in graph.neighbors(vertex as usize) {
                    match roles[neighbor.vertex as usize] {
                        VertexRole::CandidateFree if !visited[neighbor.vertex as usize] => {
                            visited[neighbor.vertex as usize] = true;
                            stack.push(neighbor.vertex);
                        }
                        VertexRole::Fixed | VertexRole::Handle => anchored = true,
                        VertexRole::CandidateFree | VertexRole::ActiveFree => {}
                    }
                }
            }
            if anchored {
                for &vertex in &component {
                    roles[vertex as usize] = VertexRole::ActiveFree;
                }
                active_free.extend_from_slice(&component);
            }
        }
        active_free.sort_unstable();
        let mut active_mapping = filled_vec(mesh.vertex_count(), UNMAPPED, "free-vertex map")?;
        for (local, &vertex) in active_free.iter().enumerate() {
            active_mapping[vertex as usize] = local;
        }
        let mut handle_vertices = Vec::new();
        let mut handle_targets = Vec::new();
        try_reserve_exact(&mut handle_vertices, handles.len(), "handle provenance")?;
        try_reserve_exact(&mut handle_targets, handles.len(), "handle targets")?;
        for handle in handles {
            handle_vertices.push(handle.vertex);
            handle_targets.push(handle.target);
        }
        Ok(Self {
            handle_vertices,
            handle_targets,
            roles,
            active_free,
            active_mapping,
            requested_free_count,
        })
    }

    fn fixed_displacement(&self, mesh: &Mesh, vertex: usize) -> [f64; 3] {
        if self.roles[vertex] != VertexRole::Handle {
            return [0.0; 3];
        }
        let handle = self
            .handle_vertices
            .binary_search(&(vertex as u32))
            .expect("handle roles and sorted handle provenance agree");
        let source = mesh.vertices()[vertex];
        let target = self.handle_targets[handle];
        [
            f64::from(target[0]) - f64::from(source[0]),
            f64::from(target[1]) - f64::from(source[1]),
            f64::from(target[2]) - f64::from(source[2]),
        ]
    }
}

#[derive(Debug)]
struct SolveResult {
    displacements: Vec<[f64; 3]>,
    iterations: u32,
    converged: bool,
    initial_residual: f64,
    final_residual: f64,
}

fn solve_displacements(
    mesh: &Mesh,
    graph: &EdgeGraph,
    selection: &Selection,
    maximum_iterations: u32,
    relative_tolerance: f64,
    absolute_tolerance: f64,
) -> Result<SolveResult, DeformationError> {
    // Keep the same serial accumulation order and f64 mul_add semantics. On
    // x86_64, a baseline build can lower millions of hot-loop mul_add calls to
    // a software/library route even when the running CPU supports hardware FMA.
    // Select that instruction set once per substantial solve, not per edge.
    #[cfg(target_arch = "x86_64")]
    if selection.active_free.len() >= 256
        && std::arch::is_x86_feature_detected!("avx")
        && std::arch::is_x86_feature_detected!("fma")
    {
        // SAFETY: detection checks CPU support and the OS-enabled AVX state.
        // The wrapper uses the same checked slices and arithmetic as fallback.
        return unsafe {
            solve_displacements_fma(
                mesh, graph, selection, maximum_iterations,
                relative_tolerance, absolute_tolerance,
            )
        };
    }
    solve_displacements_impl(
        mesh, graph, selection, maximum_iterations,
        relative_tolerance, absolute_tolerance,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
unsafe fn solve_displacements_fma(
    mesh: &Mesh,
    graph: &EdgeGraph,
    selection: &Selection,
    maximum_iterations: u32,
    relative_tolerance: f64,
    absolute_tolerance: f64,
) -> Result<SolveResult, DeformationError> {
    solve_displacements_impl(
        mesh, graph, selection, maximum_iterations,
        relative_tolerance, absolute_tolerance,
    )
}

#[inline(always)]
fn solve_displacements_impl(
    mesh: &Mesh,
    graph: &EdgeGraph,
    selection: &Selection,
    maximum_iterations: u32,
    relative_tolerance: f64,
    absolute_tolerance: f64,
) -> Result<SolveResult, DeformationError> {
    let count = selection.active_free.len();
    let mut diagonal = zeroed_f64_vec(count, "solver diagonal")?;
    let mut right_hand_side = filled_vec(count, [0.0; 3], "solver right-hand side")?;
    for (local, &vertex) in selection.active_free.iter().enumerate() {
        for neighbor in graph.neighbors(vertex as usize) {
            diagonal[local] += neighbor.weight;
            if selection.active_mapping[neighbor.vertex as usize] == UNMAPPED {
                add_scaled(
                    &mut right_hand_side[local],
                    selection.fixed_displacement(mesh, neighbor.vertex as usize),
                    neighbor.weight,
                );
            }
        }
    }
    let mut displacement = filled_vec(count, [0.0; 3], "solver output")?;
    let mut residual = right_hand_side;
    let initial_residual = vector_norm(&residual);
    let tolerance = absolute_tolerance.max(relative_tolerance * initial_residual);
    if initial_residual <= tolerance || count == 0 {
        return Ok(SolveResult {
            displacements: displacement,
            iterations: 0,
            converged: true,
            initial_residual,
            final_residual: initial_residual,
        });
    }
    let mut preconditioned = filled_vec(count, [0.0; 3], "preconditioned residual")?;
    for index in 0..count {
        if !diagonal[index].is_finite() || diagonal[index] <= 0.0 {
            return Err(DeformationError::SolverBreakdown);
        }
        preconditioned[index] = scale(residual[index], 1.0 / diagonal[index]);
    }
    let mut direction = try_clone_slice(&preconditioned, "solver direction")?;
    let mut matrix_direction = filled_vec(count, [0.0; 3], "matrix product")?;
    let mut residual_preconditioned = dot_vectors(&residual, &preconditioned);
    if !residual_preconditioned.is_finite() || residual_preconditioned <= 0.0 {
        return Err(DeformationError::SolverBreakdown);
    }
    let mut final_residual = initial_residual;
    let mut completed = 0;
    let mut converged = false;
    for iteration in 0..maximum_iterations {
        let denominator = apply_matrix_and_dot(
            graph,
            selection,
            &diagonal,
            &direction,
            &mut matrix_direction,
        );
        if !denominator.is_finite() || denominator <= 0.0 {
            return Err(DeformationError::SolverBreakdown);
        }
        let alpha = residual_preconditioned / denominator;
        if !alpha.is_finite() {
            return Err(DeformationError::SolverBreakdown);
        }
        // Reduce each new row in the same order as the original dot products,
        // while its components are still resident after the update.
        let mut residual_squared = 0.0;
        for index in 0..count {
            add_scaled(&mut displacement[index], direction[index], alpha);
            add_scaled(&mut residual[index], matrix_direction[index], -alpha);
            residual_squared += solver_dot(residual[index], residual[index]);
        }
        completed = iteration + 1;
        final_residual = residual_squared.sqrt();
        if !final_residual.is_finite() {
            return Err(DeformationError::SolverBreakdown);
        }
        if final_residual <= tolerance {
            converged = true;
            break;
        }
        let mut next_residual_preconditioned = 0.0;
        for index in 0..count {
            preconditioned[index] = scale(residual[index], 1.0 / diagonal[index]);
            next_residual_preconditioned += solver_dot(residual[index], preconditioned[index]);
        }
        if !next_residual_preconditioned.is_finite() || next_residual_preconditioned <= 0.0 {
            return Err(DeformationError::SolverBreakdown);
        }
        let beta = next_residual_preconditioned / residual_preconditioned;
        for index in 0..count {
            direction[index] = add(preconditioned[index], scale(direction[index], beta));
        }
        residual_preconditioned = next_residual_preconditioned;
    }
    Ok(SolveResult {
        displacements: displacement,
        iterations: completed,
        converged,
        initial_residual,
        final_residual,
    })
}

/// The constrained harmonic system of one deformation, for the GPU solver
/// (`gpu_deformation`): rows are the active free vertices in solve order.
/// (`tests/mesh_deformation.rs` compiles this file standalone, without it.)
#[cfg(feature = "gpu-core")]
#[cfg_attr(test, allow(dead_code))]
pub(crate) struct GpuDeformationSystem {
    selection: Selection,
    pub(crate) row_offsets: Vec<u32>,
    /// Active-free local column and weight of every off-diagonal entry.
    pub(crate) columns: Vec<u32>,
    pub(crate) weights: Vec<f64>,
    pub(crate) diagonal: Vec<f64>,
    pub(crate) right_hand_side: Vec<[f64; 3]>,
    pub(crate) initial_residual: f64,
    pub(crate) tolerance: f64,
}

#[cfg(feature = "gpu-core")]
impl GpuDeformationSystem {
    pub(crate) fn active_vertices(&self) -> &[u32] {
        &self.selection.active_free
    }
}

#[cfg(feature = "gpu-core")]
#[cfg_attr(test, allow(dead_code))]
impl PreparedMeshDeformation {
    pub(crate) fn maximum_iterations(&self) -> u32 {
        self.options.maximum_iterations
    }

    /// Builds the system `solve_displacements_impl` iterates on, with the
    /// same diagonal, right-hand side, tolerance and breakdown checks.
    pub(crate) fn gpu_system(
        &self,
        constraints: DeformationConstraints<'_>,
    ) -> Result<GpuDeformationSystem, DeformationError> {
        let selection = Selection::build(&self.mesh, &self.graph, constraints)?;
        self.gpu_system_from_selection(selection)
    }

    pub(crate) fn small_gpu_system(
        &self,
        constraints: DeformationConstraints<'_>,
        max_rows: usize,
    ) -> Result<Option<GpuDeformationSystem>, DeformationError> {
        let selection = Selection::build(&self.mesh, &self.graph, constraints)?;
        if selection.active_free.len() > max_rows {
            return Ok(None);
        }
        self.gpu_system_from_selection(selection).map(Some)
    }

    fn gpu_system_from_selection(
        &self,
        selection: Selection,
    ) -> Result<GpuDeformationSystem, DeformationError> {
        let count = selection.active_free.len();
        let mut row_offsets = Vec::with_capacity(count + 1);
        row_offsets.push(0u32);
        let mut columns = Vec::new();
        let mut weights = Vec::new();
        let mut diagonal = zeroed_f64_vec(count, "solver diagonal")?;
        let mut right_hand_side = filled_vec(count, [0.0; 3], "solver right-hand side")?;
        for (local, &vertex) in selection.active_free.iter().enumerate() {
            for neighbor in self.graph.neighbors(vertex as usize) {
                diagonal[local] += neighbor.weight;
                let neighbor_local = selection.active_mapping[neighbor.vertex as usize];
                if neighbor_local == UNMAPPED {
                    add_scaled(
                        &mut right_hand_side[local],
                        selection.fixed_displacement(&self.mesh, neighbor.vertex as usize),
                        neighbor.weight,
                    );
                } else {
                    columns.push(neighbor_local as u32);
                    weights.push(neighbor.weight);
                }
            }
            row_offsets.push(columns.len() as u32);
        }
        let initial_residual = vector_norm(&right_hand_side);
        let tolerance = self
            .options
            .absolute_tolerance
            .max(self.options.relative_tolerance * initial_residual);
        if initial_residual > tolerance
            && count != 0
            && diagonal.iter().any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err(DeformationError::SolverBreakdown);
        }
        Ok(GpuDeformationSystem {
            selection,
            row_offsets,
            columns,
            weights,
            diagonal,
            right_hand_side,
            initial_residual,
            tolerance,
        })
    }

    /// The CPU result from a GPU solve of `system`.
    pub(crate) fn gpu_finish(
        &self,
        system: GpuDeformationSystem,
        displacements: Vec<[f64; 3]>,
        iterations: u32,
        converged: bool,
        final_residual: f64,
    ) -> Result<MeshDeformationResult, DeformationError> {
        let initial_residual = system.initial_residual;
        self.assemble(
            system.selection,
            SolveResult {
                displacements,
                iterations,
                converged,
                initial_residual,
                final_residual,
            },
        )
    }
}

#[inline(always)]
fn apply_matrix_and_dot(
    graph: &EdgeGraph,
    selection: &Selection,
    diagonal: &[f64],
    input: &[[f64; 3]],
    output: &mut [[f64; 3]],
) -> f64 {
    let mut product = 0.0;
    for (local, &vertex) in selection.active_free.iter().enumerate() {
        let mut value = scale(input[local], diagonal[local]);
        for neighbor in graph.neighbors(vertex as usize) {
            let neighbor_local = selection.active_mapping[neighbor.vertex as usize];
            if neighbor_local != UNMAPPED {
                add_scaled(&mut value, input[neighbor_local], -neighbor.weight);
            }
        }
        output[local] = value;
        product += solver_dot(input[local], value);
    }
    product
}

fn validate_vertex(
    kind: &'static str,
    vertex: u32,
    vertex_count: usize,
) -> Result<(), DeformationError> {
    if vertex as usize >= vertex_count {
        Err(DeformationError::InvalidVertex {
            kind,
            vertex,
            vertex_count,
        })
    } else {
        Ok(())
    }
}

#[inline(always)]
fn solver_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    fma(a[0], b[0], fma(a[1], b[1], a[2] * b[2]))
}

#[inline(always)]
fn dot_vectors(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    a.iter().zip(b).fold(0.0, |sum, (&a, &b)| sum + solver_dot(a, b))
}

#[inline(always)]
fn vector_norm(values: &[[f64; 3]]) -> f64 {
    dot_vectors(values, values).sqrt()
}

#[inline(always)]
fn scale(value: [f64; 3], factor: f64) -> [f64; 3] {
    [value[0] * factor, value[1] * factor, value[2] * factor]
}

#[inline(always)]
fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline(always)]
fn add_scaled(target: &mut [f64; 3], value: [f64; 3], factor: f64) {
    target[0] = fma(value[0], factor, target[0]);
    target[1] = fma(value[1], factor, target[1]);
    target[2] = fma(value[2], factor, target[2]);
}

fn position_bits_equal(a: [f32; 3], b: [f32; 3]) -> bool {
    a[0].to_bits() == b[0].to_bits()
        && a[1].to_bits() == b[1].to_bits()
        && a[2].to_bits() == b[2].to_bits()
}

fn try_reserve_exact<T>(
    values: &mut Vec<T>,
    additional: usize,
    resource: &'static str,
) -> Result<(), DeformationError> {
    values
        .try_reserve_exact(additional)
        .map_err(|source| DeformationError::AllocationFailed { resource, source })
}

fn filled_vec<T: Clone>(
    len: usize,
    value: T,
    resource: &'static str,
) -> Result<Vec<T>, DeformationError> {
    let mut output = Vec::new();
    try_reserve_exact(&mut output, len, resource)?;
    output.resize(len, value);
    Ok(output)
}

fn zeroed_vec(len: usize, resource: &'static str) -> Result<Vec<usize>, DeformationError> {
    filled_vec(len, 0_usize, resource)
}

fn zeroed_f64_vec(len: usize, resource: &'static str) -> Result<Vec<f64>, DeformationError> {
    filled_vec(len, 0.0_f64, resource)
}

fn try_clone_slice<T: Clone>(
    source: &[T],
    resource: &'static str,
) -> Result<Vec<T>, DeformationError> {
    let mut output = Vec::new();
    try_reserve_exact(&mut output, source.len(), resource)?;
    output.extend_from_slice(source);
    Ok(output)
}

fn try_clone_attributes(source: &MeshAttributes) -> Result<MeshAttributes, DeformationError> {
    Ok(MeshAttributes {
        normals: source
            .normals
            .as_deref()
            .map(|values| try_clone_slice(values, "normal attributes"))
            .transpose()?,
        tangents: source
            .tangents
            .as_deref()
            .map(|values| try_clone_slice(values, "tangent attributes"))
            .transpose()?,
        tex_coords_0: source
            .tex_coords_0
            .as_deref()
            .map(|values| try_clone_slice(values, "texture-coordinate attributes"))
            .transpose()?,
        colors_0: source
            .colors_0
            .as_deref()
            .map(|values| try_clone_slice(values, "color attributes"))
            .transpose()?,
    })
}
