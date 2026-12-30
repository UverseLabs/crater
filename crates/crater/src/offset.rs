//! Deterministic, topology-explicit vertex-normal offsets and sheet shells.
//!
//! A surface offset moves existing indexed vertices along deterministic `f64`
//! area-vector normals and preserves every triangle. It is a polygonal
//! approximation, not the exact Euclidean offset of the piecewise-linear
//! surface. Open boundaries, non-manifold edges, orientation conflicts,
//! duplicate facets, degenerates, disconnected vertex fans, and unreferenced
//! vertices are independently rejected or preserved by policy. Preserving an
//! irregular condition never repairs, welds, splits, or reorients it.
//!
//! Open-sheet thickening creates positive and negative layers and closes every
//! ordinary boundary with walls. It deliberately requires consistently
//! oriented two-manifold sheet components and rejects ambiguous topology even
//! when the corresponding surface-offset policy is `Preserve`. Indexed seams
//! remain distinct. Boundary-wall vertices may be shared with the layers or
//! duplicated to form a hard attribute seam. Duplication is a geometric seam
//! and is therefore reported as open indexed incidence; sharing is the default
//! and produces an indexed-watertight shell.
//!
//! Offsetting can create global self-intersections without changing indexed
//! incidence. Therefore every result carries an embedding diagnostic. The
//! default check is exact: every pair of output triangles that could meet
//! (index-adjacent pairs, and index-disjoint pairs whose boxes overlap) is
//! decided with exact orientation predicates, with no tolerance. A clear
//! result proves that the output surface is embedded: triangles meet only in
//! their shared corner points and edges, and no triangle is degenerate.
//! Vertices with identical coordinates count as one point, so exact
//! attribute seams and duplicated wall rails are not contacts. Every other
//! contact, including touching and coplanar overlap, is reported with its
//! exact class. The legacy box screen (`DiagnosePotential` /
//! `RejectPotential`) remains available: it only reports index-disjoint
//! pairs whose boxes overlap and skips index-adjacent pairs, so it proves
//! nothing about folds and over-reports near contacts.
//!
//! The offset geometry itself is the vertex-normal offset described above;
//! "exact" refers to the embedding decision, not to a Euclidean offset.

use std::collections::TryReserveError;
use std::sync::{Arc, OnceLock};

use glam::DVec3;
use thiserror::Error;

use crate::offset_exact::{ExactTriangles, TriangleAdjacency, index_disjoint_box_pairs};
use crate::{Mesh, MeshAttributes, TopologyReport};
use crate::topology::{
    triangle_is_degenerate, triangle_is_degenerate_in, triangle_volume_term,
    triangle_volume_term_in,
};

/// Handling for a diagnosed input condition during a surface offset.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OffsetTopologyHandling {
    /// Retain indexed incidence and use the deterministic sum of incident
    /// oriented area vectors at each vertex.
    #[default]
    Preserve,
    /// Reject the operation before output allocation.
    Reject,
}

/// Independent topology policies for surface offset.
///
/// Open-sheet thickening has a stronger, fixed topology contract documented
/// by [`OffsetOperation::ThickenOpenSheets`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OffsetTopologyPolicy {
    pub open_boundaries: OffsetTopologyHandling,
    pub non_manifold_edges: OffsetTopologyHandling,
    pub orientation_conflicts: OffsetTopologyHandling,
    pub degenerate_triangles: OffsetTopologyHandling,
    pub duplicate_facets: OffsetTopologyHandling,
    pub disconnected_vertex_fans: OffsetTopologyHandling,
    pub unreferenced_vertices: OffsetTopologyHandling,
}

impl Default for OffsetTopologyPolicy {
    fn default() -> Self {
        Self {
            open_boundaries: OffsetTopologyHandling::Preserve,
            non_manifold_edges: OffsetTopologyHandling::Reject,
            orientation_conflicts: OffsetTopologyHandling::Reject,
            degenerate_triangles: OffsetTopologyHandling::Reject,
            duplicate_facets: OffsetTopologyHandling::Reject,
            disconnected_vertex_fans: OffsetTopologyHandling::Reject,
            unreferenced_vertices: OffsetTopologyHandling::Preserve,
        }
    }
}

/// Handling for a referenced vertex whose incident oriented area vectors sum
/// to zero, so a displacement direction is undefined.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AmbiguousOffsetNormalPolicy {
    /// Reject a non-zero operation.
    #[default]
    Reject,
    /// Keep the vertex fixed and list it in the report.
    KeepVertex,
}

/// Placement of the two layers of an open-sheet shell.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ShellPlacement {
    /// Put half the thickness on each side of the oriented source surface.
    #[default]
    Centered,
    /// Keep the negative layer at the source and move the positive layer.
    Positive,
    /// Keep the positive layer at the source and move the negative layer.
    Negative,
}

/// Geometry operation performed by [`offset_mesh`] or a prepared source.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OffsetOperation {
    /// Move every referenced vertex along its oriented area-vector normal.
    /// Connectivity and indexed identity are preserved.
    Surface { distance: f64 },
    /// Build a closed two-layer shell around every open sheet component.
    ///
    /// `thickness` must be finite and strictly positive. Every referenced
    /// component must have a boundary, every boundary vertex must have one
    /// incoming and one outgoing boundary edge, and the source must have no
    /// non-manifold edges, orientation conflicts, degenerate triangles,
    /// exact-coordinate duplicate facets, or disconnected indexed vertex
    /// fans. These requirements cannot be weakened by topology policy.
    ThickenOpenSheets {
        thickness: f64,
        placement: ShellPlacement,
    },
}

/// Treatment of directional and interpolable source attributes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OffsetAttributePolicy {
    /// Copy every source channel byte-for-byte to each descendant vertex.
    PreserveSource,
    /// Copy UVs and colors. On a shell, negate normals and tangent handedness
    /// on the negative layer and generate geometric normals/tangents for a
    /// duplicated boundary wall. Surface-offset descendants retain source
    /// values. This policy never invents a channel absent in the source.
    #[default]
    LayerAware,
    /// Preserve UVs and colors but omit normals and tangents.
    DropDirectional,
}

/// Whether boundary walls reuse layer vertices or create an attribute seam.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BoundaryWallSeamPolicy {
    /// Reuse layer indices. This minimizes output size but the wall cannot
    /// carry normals distinct from its adjacent layers.
    ShareLayerVertices,
    /// Duplicate every boundary vertex on both wall rails. Coordinate seams
    /// are exact and provenance remains source-index based. Because attributes
    /// are vertex-domain, this intentionally leaves indexed boundary edges at
    /// the coincident layer/wall seam.
    #[default]
    DuplicateBoundaryVertices,
}

/// Material assignment for generated boundary-wall triangles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BoundaryWallMaterialPolicy {
    /// Copy the material of the boundary edge's unique incident triangle. If
    /// the source has no material channel, the output has none.
    #[default]
    InheritBoundaryTriangle,
    /// Use `wall` on generated walls. If the source had no material channel,
    /// use `layers_when_missing` on both source-derived layers so the output
    /// channel remains complete.
    Fixed { wall: u32, layers_when_missing: u32 },
}

/// Global embedding check performed after materializing output geometry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OffsetIntersectionPolicy {
    /// Return an explicitly unchecked embedding status.
    Unchecked,
    /// Legacy box screen: retain index-disjoint `f64` AABB-overlap pairs.
    /// Index-adjacent pairs are skipped, so folds are not detected, and a
    /// box overlap is only a potential intersection.
    DiagnosePotential,
    /// Legacy box screen: reject on the first box overlap in sweep order.
    /// This can reject a valid mesh.
    RejectPotential,
    /// Exact check: decide every candidate pair with exact predicates and
    /// report every contact and every degenerate output triangle.
    #[default]
    DiagnoseExact,
    /// Exact check: reject when the output is not embedded, naming the
    /// lowest degenerate triangle, or else the lowest intersecting pair.
    RejectExact,
}

impl OffsetIntersectionPolicy {
    /// Whether the policy runs the exact check.
    pub fn is_exact(self) -> bool {
        matches!(self, Self::DiagnoseExact | Self::RejectExact)
    }
}

/// Hard bounds on preparation, output, and conservative embedding work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OffsetResourceLimits {
    pub maximum_vertices: usize,
    pub maximum_triangles: usize,
    pub maximum_edge_events: usize,
    pub maximum_provenance_entries: usize,
    /// Box screen: maximum X-active pairs inspected by the sweep. Exact
    /// check: maximum exact pair tests (index-adjacent pairs plus
    /// index-disjoint box-overlap pairs).
    pub maximum_candidate_pair_tests: usize,
    /// Box screen: maximum retained potential pairs. Exact check: maximum
    /// retained intersecting pairs.
    pub maximum_retained_potential_pairs: usize,
}

impl Default for OffsetResourceLimits {
    fn default() -> Self {
        Self {
            maximum_vertices: 20_000_000,
            maximum_triangles: 20_000_000,
            maximum_edge_events: 60_000_000,
            maximum_provenance_entries: 80_000_000,
            maximum_candidate_pair_tests: 100_000_000,
            maximum_retained_potential_pairs: 1_000_000,
        }
    }
}

/// Complete deterministic offset configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshOffsetOptions {
    pub topology: OffsetTopologyPolicy,
    pub ambiguous_normals: AmbiguousOffsetNormalPolicy,
    pub attributes: OffsetAttributePolicy,
    pub boundary_wall_seams: BoundaryWallSeamPolicy,
    pub boundary_wall_material: BoundaryWallMaterialPolicy,
    pub intersections: OffsetIntersectionPolicy,
    pub limits: OffsetResourceLimits,
}

impl Default for MeshOffsetOptions {
    fn default() -> Self {
        Self {
            topology: OffsetTopologyPolicy::default(),
            ambiguous_normals: AmbiguousOffsetNormalPolicy::Reject,
            attributes: OffsetAttributePolicy::LayerAware,
            // Vertex-domain attributes cannot express a hard shading seam
            // without duplicating indices, so indexed watertightness is the
            // least surprising shell default.
            boundary_wall_seams: BoundaryWallSeamPolicy::ShareLayerVertices,
            boundary_wall_material: BoundaryWallMaterialPolicy::InheritBoundaryTriangle,
            intersections: OffsetIntersectionPolicy::DiagnoseExact,
            limits: OffsetResourceLimits::default(),
        }
    }
}

/// Operation-specific failures with no implicit repair or topology downgrade.
#[derive(Debug, Error)]
pub enum OffsetError {
    #[error("{stage} mesh must contain at least one vertex and one triangle")]
    EmptyMesh { stage: &'static str },
    #[error("surface distance must be finite")]
    NonFiniteDistance,
    #[error("shell thickness must be finite and strictly positive")]
    InvalidThickness,
    #[error("all offset resource limits must be non-zero")]
    InvalidResourceLimit,
    #[error("mesh has {actual} {resource}, exceeding configured limit {limit}")]
    ResourceLimit {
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
    #[error("topology policy rejects {kind}; mesh contains {count}")]
    TopologyRejected { kind: &'static str, count: usize },
    #[error("open-sheet thickening requires at least one boundary edge")]
    ThickeningRequiresOpenSheet,
    #[error("open-sheet thickening rejects {kind}; mesh contains {count}")]
    ThickeningTopologyRejected { kind: &'static str, count: usize },
    #[error("open-sheet thickening found {count} closed referenced components")]
    ClosedSheetComponents { count: usize },
    #[error("{count} vertices have no deterministic offset normal")]
    AmbiguousNormals { count: usize },
    #[error("output position for source vertex {vertex} is not representable as finite f32")]
    OutputCoordinateOverflow { vertex: u32 },
    #[error("output exceeds 32-bit mesh indexing")]
    IndexCapacity,
    #[error(
        "conservative embedding policy rejects potential overlap between triangles {triangle_a} and {triangle_b}"
    )]
    PotentialSelfIntersection { triangle_a: u32, triangle_b: u32 },
    #[error("exact embedding check: triangles {triangle_a} and {triangle_b} intersect ({kind:?})")]
    SelfIntersection {
        triangle_a: u32,
        triangle_b: u32,
        kind: OffsetIntersectionKind,
    },
    #[error("exact embedding check: output triangle {triangle} is degenerate")]
    DegenerateOutputTriangle { triangle: u32 },
    #[error("offset produced invalid mesh data: {0}")]
    InvalidOutput(String),
}

/// Structural preparation diagnostics, independent of offset distance.
#[derive(Clone, Debug, PartialEq)]
pub struct OffsetInputDiagnostics {
    pub topology: TopologyReport,
    /// Repeated-index or zero-`f64`-area source triangles used by offset
    /// policy. This remains separate from the library-wide `TopologyReport`
    /// because its `f32` diagnostic can conservatively classify microscopic
    /// geometry as degenerate.
    pub f64_degenerate_triangles: usize,
    pub exact_coordinate_duplicate_facets: usize,
    pub disconnected_vertex_fans: usize,
    pub ambiguous_normal_vertices: Vec<u32>,
    pub boundary_vertices: usize,
    pub boundary_junction_vertices: usize,
    pub referenced_components: usize,
    pub closed_referenced_components: usize,
}

/// How one output vertex descends from source indexed data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OffsetVertexRole {
    Surface,
    PositiveLayer,
    NegativeLayer,
    PositiveWallRail,
    NegativeWallRail,
}

/// Exact source-index provenance for one output vertex.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OffsetVertexProvenance {
    pub output_vertex: u32,
    pub source_vertex: u32,
    pub role: OffsetVertexRole,
}

/// How one output triangle was generated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OffsetTriangleRole {
    Surface,
    PositiveLayer,
    NegativeLayer,
    BoundaryWallFirst { source_edge: [u32; 2] },
    BoundaryWallSecond { source_edge: [u32; 2] },
}

/// Exact source-triangle provenance for one output facet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OffsetTriangleProvenance {
    pub output_triangle: u32,
    /// The source triangle, or the unique incident source triangle of a
    /// generated boundary wall.
    pub source_triangle: u32,
    pub role: OffsetTriangleRole,
}

/// One conservative non-adjacent triangle-box overlap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PotentialOffsetIntersection {
    pub triangle_a: u32,
    pub triangle_b: u32,
}

/// Exact class of a contact between two output triangles. Corner points
/// are compared by exact coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OffsetIntersectionKind {
    /// No shared corner; an edge of one triangle passes strictly through the
    /// interior of the other, from strictly one side of its plane to the
    /// other.
    Crossing,
    /// No shared corner; every common point found lies on a zero
    /// orientation: a vertex or edge touching the other triangle, an edge
    /// crossing an edge, or a coplanar overlap.
    DegenerateContact,
    /// One shared corner point, and another common point besides it.
    SharedCornerOverlap,
    /// A shared edge with both triangles coplanar and on the same side of
    /// it (a fold).
    SharedEdgeFold,
    /// The same three corner points.
    CoincidentFacets,
}

/// One exactly decided contact between output triangles `triangle_a <
/// triangle_b`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OffsetTriangleIntersection {
    pub triangle_a: u32,
    pub triangle_b: u32,
    pub kind: OffsetIntersectionKind,
}

/// Meaning of the output embedding evidence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OffsetEmbeddingStatus {
    /// No global pair test was requested.
    Unchecked,
    /// Box screen: every non-adjacent triangle pair had disjoint `f64`
    /// AABBs. Index-adjacent pairs were not checked.
    NonAdjacentAabbsDisjoint,
    /// Box screen: at least one pair had overlapping AABBs. This does not
    /// prove that the triangles themselves intersect.
    PotentialNonAdjacentIntersections,
    /// Exact check: no degenerate triangle, and triangles meet only in
    /// their shared corner points and edges.
    ExactlyEmbedded,
    /// Exact check: at least one intersecting pair or degenerate triangle,
    /// all of them listed.
    NotEmbedded,
}

/// Complete embedding diagnostic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OffsetEmbeddingDiagnostics {
    pub status: OffsetEmbeddingStatus,
    /// Box screen: X-active pairs visited by the sweep. Exact check: exact
    /// pair tests (index-adjacent plus index-disjoint box-overlap pairs).
    pub candidate_pair_tests: usize,
    /// Box screen: X-active pairs skipped because their facets share an
    /// indexed vertex. Such local pairs are not covered by the AABB-disjoint
    /// certificate. Always zero for the exact check, which tests them.
    pub ignored_index_adjacent_pairs: usize,
    /// Box screen only: index-disjoint box-overlap pairs.
    pub potential_pairs: Vec<PotentialOffsetIntersection>,
    /// Exact check only: index-adjacent pairs among `candidate_pair_tests`.
    pub index_adjacent_pair_tests: usize,
    /// Exact check only: every intersecting pair, ascending.
    pub intersections: Vec<OffsetTriangleIntersection>,
    /// Exact check only: exactly degenerate output triangles, ascending.
    /// They are excluded from the pair tests.
    pub degenerate_triangles: Vec<u32>,
}

/// Auditable topology, provenance, and embedding record.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshOffsetReport {
    pub operation: OffsetOperation,
    pub topology_before: TopologyReport,
    pub topology_after: TopologyReport,
    pub input: OffsetInputDiagnostics,
    pub vertex_provenance: Vec<OffsetVertexProvenance>,
    pub triangle_provenance: Vec<OffsetTriangleProvenance>,
    pub embedding: OffsetEmbeddingDiagnostics,
    pub moved_vertices: usize,
    pub fixed_ambiguous_vertices: Vec<u32>,
    /// True only for the identity-connectivity surface-offset operation. It
    /// says nothing about global geometric embedding.
    pub indexed_topology_preserved: bool,
}

/// Offset mesh and its complete report.
#[derive(Clone, Debug)]
pub struct MeshOffsetResult {
    pub mesh: Mesh,
    pub report: MeshOffsetReport,
}

#[derive(Clone, Copy, Debug)]
struct EdgeEvent {
    low: u32,
    high: u32,
    triangle: u32,
    from: u32,
    to: u32,
    low_corner: usize,
    high_corner: usize,
    area: DVec3,
}

#[derive(Clone, Copy, Debug)]
struct BoundaryEdge {
    from: u32,
    to: u32,
    triangle: u32,
}

#[derive(Clone, Debug)]
struct WallVertexFrames {
    normals: Vec<[f32; 3]>,
    tangents: Vec<[f32; 3]>,
}

#[derive(Clone, Debug)]
struct PreparedTopology {
    boundary_edges: Vec<BoundaryEdge>,
    boundary_vertex_list: Vec<u32>,
    normals: Vec<DVec3>,
    input: OffsetInputDiagnostics,
}

/// Receives blocks of output positions while they are computed: `(index of
/// the block's first vertex, positions)`; see
/// [`PreparedMeshOffset::surface_mesh_with`].
pub(crate) type PositionSink<'a> = dyn Fn(usize, &[[f32; 3]]) + Sync + 'a;

/// The vertex count from which a surface offset's positions are computed in
/// parallel blocks (each handed to the sink when written) and, with a sink,
/// the table copies run beside the caller's work.
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
pub(crate) const STREAMED_SURFACE_VERTICES: usize = 1 << 15;

/// A surface offset's vertex and triangle provenance tables.
pub(crate) type SurfaceProvenance = (Vec<OffsetVertexProvenance>, Vec<OffsetTriangleProvenance>);

/// Reusable topology and area-normal preparation for changing distances.
///
/// Preparation is a structural cache, not an exact-result cache. Applying a
/// new distance always materializes and validates a new mesh.
#[derive(Clone, Debug)]
pub struct PreparedMeshOffset {
    mesh: Mesh,
    options: MeshOffsetOptions,
    prepared: PreparedTopology,
    /// Output-topology incidence for the exact check, built on first use:
    /// surface offsets, then shells (each topology is fixed per source).
    adjacency: [OnceLock<Arc<TriangleAdjacency>>; 2],
}

impl PreparedMeshOffset {
    pub fn new(mesh: &Mesh, options: MeshOffsetOptions) -> Result<Self, OffsetError> {
        validate_options(options)?;
        preflight_input(mesh, options.limits)?;
        let prepared = prepare_topology(mesh, options.limits)?;
        Ok(Self {
            mesh: mesh.clone(),
            options,
            prepared,
            adjacency: Default::default(),
        })
    }

    pub fn source_mesh(&self) -> &Mesh {
        &self.mesh
    }

    pub fn input_diagnostics(&self) -> &OffsetInputDiagnostics {
        &self.prepared.input
    }

    pub fn apply(&self, operation: OffsetOperation) -> Result<MeshOffsetResult, OffsetError> {
        self.apply_checked(operation, true)
    }

    /// The offset and report without the embedding check (an `Unchecked`
    /// embedding), for a GPU check of the configured policy afterwards.
    #[cfg(feature = "gpu-core")]
    pub(crate) fn apply_without_embedding(
        &self,
        operation: OffsetOperation,
    ) -> Result<MeshOffsetResult, OffsetError> {
        self.apply_checked(operation, false)
    }

    #[cfg(feature = "gpu-core")]
    pub(crate) fn options(&self) -> MeshOffsetOptions {
        self.options
    }

    #[cfg(feature = "gpu-core")]
    pub(crate) fn resident_surface_normals(&self) -> Option<&[DVec3]> {
        validate_surface_topology(&self.prepared.input, self.options.topology).ok()?;
        preflight_output(self.mesh.vertex_count(), self.mesh.triangle_count(), self.options.limits).ok()?;
        self.prepared.input.ambiguous_normal_vertices.is_empty().then_some(&self.prepared.normals)
    }

    fn apply_checked(
        &self,
        operation: OffsetOperation,
        check: bool,
    ) -> Result<MeshOffsetResult, OffsetError> {
        match operation {
            OffsetOperation::Surface { distance } => self.surface(distance, check),
            OffsetOperation::ThickenOpenSheets {
                thickness,
                placement,
            } => self.thicken(thickness, placement, check),
        }
    }

    fn surface(&self, distance: f64, check: bool) -> Result<MeshOffsetResult, OffsetError> {
        let (output, moved_vertices) = self.surface_mesh(distance)?;
        let mut trace = PhaseTrace::new("surface");
        let report =
            self.surface_report(&output, distance, moved_vertices, check, None, None)?;
        trace.mark("report");
        Ok(MeshOffsetResult {
            mesh: output,
            report,
        })
    }

    /// The validated surface-offset mesh and its moved-vertex count. Its
    /// topology, attributes and materials are the source's (already
    /// validated), and every position is finite (`surface_vertices` fails
    /// otherwise), so the mesh skips the public constructor's validation and
    /// its eager content hash. Large tables copy in parallel.
    pub(crate) fn surface_mesh(&self, distance: f64) -> Result<(Mesh, usize), OffsetError> {
        self.surface_mesh_with(distance, None, |_| ())
            .map(|(output, moved_vertices, ())| (output, moved_vertices))
    }

    /// [`Self::surface_mesh`] that hands each block of output positions to
    /// `sink` (as `(first vertex, positions)`, disjoint blocks covering every
    /// vertex once, from several threads) as soon as it is computed, and runs
    /// `beside` on all output positions beside the table copies (the GPU check
    /// writes and submits its upload there). The output triangles are the
    /// source's. `beside` runs only when the positions are valid; its result
    /// is returned with the mesh unless a later step fails.
    pub(crate) fn surface_mesh_with<R: Send>(
        &self,
        distance: f64,
        sink: Option<&PositionSink<'_>>,
        beside: impl FnOnce(&[[f32; 3]]) -> R + Send,
    ) -> Result<(Mesh, usize, R), OffsetError> {
        if !distance.is_finite() {
            return Err(OffsetError::NonFiniteDistance);
        }
        validate_surface_topology(&self.prepared.input, self.options.topology)?;
        let ambiguous = &self.prepared.input.ambiguous_normal_vertices;
        if distance != 0.0
            && !ambiguous.is_empty()
            && self.options.ambiguous_normals == AmbiguousOffsetNormalPolicy::Reject
        {
            return Err(OffsetError::AmbiguousNormals {
                count: ambiguous.len(),
            });
        }

        preflight_output(
            self.mesh.vertex_count(),
            self.mesh.triangle_count(),
            self.options.limits,
        )?;
        let mut trace = PhaseTrace::new("surface");
        let (vertices, moved_vertices) = self.surface_vertices(distance, sink)?;
        trace.mark("vertices");

        let copies = || -> Result<_, OffsetError> {
            let triangles = try_clone_slice(self.mesh.triangles(), "surface triangles")?;
            let attributes =
                copy_surface_attributes(self.mesh.attributes(), self.options.attributes)?;
            let materials = self
                .mesh
                .triangle_materials()
                .map(|values| try_clone_slice(values, "surface materials"))
                .transpose()?;
            Ok((triangles, attributes, materials))
        };
        // Small meshes: handing the copies to the thread pool costs more.
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        let (beside, copied) = if sink.is_some() && vertices.len() >= STREAMED_SURFACE_VERTICES {
            rayon::join(|| beside(&vertices), copies)
        } else {
            (beside(&vertices), copies())
        };
        #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
        let (beside, copied) = (beside(&vertices), copies());
        let (triangles, attributes, materials) = copied?;
        trace.mark("copies");
        let output = Mesh::from_boolean_output(vertices, triangles, attributes, materials);
        trace.mark("mesh");
        Ok((output, moved_vertices, beside))
    }

    /// The vertex and triangle provenance of a surface offset (identity
    /// tables, independent of the distance).
    pub(crate) fn surface_provenance(&self) -> Result<SurfaceProvenance, OffsetError> {
        Ok((
            surface_vertex_provenance(self.mesh.vertex_count())?,
            surface_triangle_provenance(self.mesh.triangle_count())?,
        ))
    }

    /// The report of the surface offset `output` (from [`Self::surface_mesh`]),
    /// with the configured embedding check when `check`, else `Unchecked`.
    ///
    /// `provenance`: [`Self::surface_provenance`] when the caller already
    /// built it (its error is reported here, in the same order).
    pub(crate) fn surface_report(
        &self,
        output: &Mesh,
        distance: f64,
        moved_vertices: usize,
        check: bool,
        provenance: Option<Result<SurfaceProvenance, OffsetError>>,
        coordinates: Option<(usize, f64)>,
    ) -> Result<MeshOffsetReport, OffsetError> {
        let mut trace = PhaseTrace::new("surface");
        let (vertex_provenance, triangle_provenance) = match provenance {
            Some(provenance) => provenance?,
            None => self.surface_provenance()?,
        };
        trace.mark("provenance");
        let fixed_ambiguous_vertices = if distance == 0.0 {
            Vec::new()
        } else {
            try_clone_slice(
                &self.prepared.input.ambiguous_normal_vertices,
                "fixed ambiguous vertices",
            )?
        };
        let _trace = trace.on_drop("finish");
        self.report(
            output,
            OffsetOperation::Surface { distance },
            vertex_provenance,
            triangle_provenance,
            moved_vertices,
            fixed_ambiguous_vertices,
            true,
            check,
            coordinates,
        )
    }

    /// Surface-offset positions and the moved-vertex count. The first
    /// (lowest) overflowing vertex is reported, as in a serial pass. Large
    /// meshes write the positions in parallel straight into the output, then
    /// count the moved vertices and find the lowest overflow in a second
    /// parallel pass: a converted position is non-finite exactly when
    /// `convert_position` fails, and unconverted positions are the finite
    /// source positions.
    fn surface_vertices(
        &self,
        distance: f64,
        sink: Option<&PositionSink<'_>>,
    ) -> Result<(Vec<[f32; 3]>, usize), OffsetError> {
        let position = |source: [f32; 3], normal: &DVec3| {
            if distance == 0.0 || normal.length_squared() == 0.0 {
                source
            } else {
                let position = DVec3::new(
                    f64::from(source[0]),
                    f64::from(source[1]),
                    f64::from(source[2]),
                ) + *normal * distance;
                [position.x as f32, position.y as f32, position.z as f32]
            }
        };
        let count = self.mesh.vertex_count();
        let mut vertices = try_vec_with_capacity(count, "surface vertices")?;
        let sources = self.mesh.vertices();
        let normals = &self.prepared.normals;
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if count >= STREAMED_SURFACE_VERTICES {
            use rayon::prelude::*;
            const GRAIN: usize = 1 << 12;
            match sink {
                None => vertices.par_extend(
                    sources
                        .par_iter()
                        .zip(normals.par_iter())
                        .with_min_len(GRAIN)
                        .map(|(&source, normal)| position(source, normal)),
                ),
                Some(sink) => {
                    // Blocks of GRAIN positions, each handed to `sink` right
                    // after it is written.
                    vertices
                        .spare_capacity_mut()
                        .get_mut(..count)
                        .expect("reserved for every vertex")
                        .par_chunks_mut(GRAIN)
                        .zip(sources.par_chunks(GRAIN).zip(normals.par_chunks(GRAIN)))
                        .enumerate()
                        .for_each(|(block, (output, (sources, normals)))| {
                            let inputs = sources.iter().zip(normals);
                            for (slot, (&source, normal)) in output.iter_mut().zip(inputs) {
                                slot.write(position(source, normal));
                            }
                            // SAFETY: every element of `output` was just
                            // initialized, and `MaybeUninit<T>` has `T`'s layout.
                            let written = unsafe {
                                &*(output as *const [std::mem::MaybeUninit<[f32; 3]>]
                                    as *const [[f32; 3]])
                            };
                            sink(block * GRAIN, written);
                        });
                    // SAFETY: the blocks above initialized the first `count`
                    // elements (the capacity is at least `count`).
                    unsafe { vertices.set_len(count) };
                }
            }
            // (lowest overflowing vertex, moved count) per range, combined
            // with min / sum, which are order-independent.
            let (overflow, moved_vertices) = sources
                .par_iter()
                .zip(vertices.par_iter())
                .enumerate()
                .with_min_len(GRAIN)
                .fold(
                    || (usize::MAX, 0_usize),
                    |(overflow, moved), (vertex, (&source, &output))| {
                        let finite = output.iter().all(|value| value.is_finite());
                        (
                            if finite { overflow } else { overflow.min(vertex) },
                            moved + usize::from(!position_bits_equal(source, output)),
                        )
                    },
                )
                .reduce(
                    || (usize::MAX, 0),
                    |left, right| (left.0.min(right.0), left.1 + right.1),
                );
            if overflow != usize::MAX {
                return Err(OffsetError::OutputCoordinateOverflow {
                    vertex: overflow as u32,
                });
            }
            return Ok((vertices, moved_vertices));
        }
        let mut moved_vertices = 0_usize;
        for (vertex, (&source, normal)) in sources.iter().zip(normals).enumerate() {
            let output = position(source, normal);
            if !output.iter().all(|value| value.is_finite()) {
                return Err(OffsetError::OutputCoordinateOverflow {
                    vertex: vertex as u32,
                });
            }
            moved_vertices += usize::from(!position_bits_equal(source, output));
            vertices.push(output);
        }
        if let Some(sink) = sink {
            sink(0, &vertices);
        }
        Ok((vertices, moved_vertices))
    }

    fn thicken(
        &self,
        thickness: f64,
        placement: ShellPlacement,
        check: bool,
    ) -> Result<MeshOffsetResult, OffsetError> {
        if !thickness.is_finite() || thickness <= 0.0 {
            return Err(OffsetError::InvalidThickness);
        }
        validate_thickening_topology(&self.prepared.input)?;
        if !self.prepared.input.ambiguous_normal_vertices.is_empty() {
            return Err(OffsetError::AmbiguousNormals {
                count: self.prepared.input.ambiguous_normal_vertices.len(),
            });
        }

        let source_vertices = self.mesh.vertex_count();
        let source_triangles = self.mesh.triangle_count();
        let boundary_vertices = self.prepared.input.boundary_vertices;
        let extra_wall_vertices = if self.options.boundary_wall_seams
            == BoundaryWallSeamPolicy::DuplicateBoundaryVertices
        {
            boundary_vertices
                .checked_mul(2)
                .ok_or(OffsetError::IndexCapacity)?
        } else {
            0
        };
        let output_vertices = source_vertices
            .checked_mul(2)
            .and_then(|count| count.checked_add(extra_wall_vertices))
            .ok_or(OffsetError::IndexCapacity)?;
        let output_triangles = source_triangles
            .checked_mul(2)
            .and_then(|count| {
                self.prepared
                    .boundary_edges
                    .len()
                    .checked_mul(2)
                    .and_then(|walls| count.checked_add(walls))
            })
            .ok_or(OffsetError::IndexCapacity)?;
        preflight_output(output_vertices, output_triangles, self.options.limits)?;

        let (positive_distance, negative_distance) = match placement {
            ShellPlacement::Centered => (thickness * 0.5, -thickness * 0.5),
            ShellPlacement::Positive => (thickness, 0.0),
            ShellPlacement::Negative => (0.0, -thickness),
        };

        let mut vertices = try_vec_with_capacity(output_vertices, "shell vertices")?;
        for (&source, normal) in self.mesh.vertices().iter().zip(&self.prepared.normals) {
            vertices.push(convert_position(
                source_position(source) + *normal * positive_distance,
                vertices.len() as u32,
            )?);
        }
        for (source_vertex, (&source, normal)) in self
            .mesh
            .vertices()
            .iter()
            .zip(&self.prepared.normals)
            .enumerate()
        {
            vertices.push(convert_position(
                source_position(source) + *normal * negative_distance,
                source_vertex as u32,
            )?);
        }

        let mut wall_positive = try_vec_filled(source_vertices, u32::MAX, "wall vertex map")?;
        let mut wall_negative = try_vec_filled(source_vertices, u32::MAX, "wall vertex map")?;
        if self.options.boundary_wall_seams == BoundaryWallSeamPolicy::DuplicateBoundaryVertices {
            for &source_vertex in &self.prepared.boundary_vertex_list {
                let source_index = source_vertex as usize;
                wall_positive[source_index] =
                    u32::try_from(vertices.len()).map_err(|_| OffsetError::IndexCapacity)?;
                vertices.push(vertices[source_index]);
                wall_negative[source_index] =
                    u32::try_from(vertices.len()).map_err(|_| OffsetError::IndexCapacity)?;
                vertices.push(vertices[source_vertices + source_index]);
            }
        }

        let source_vertices_u32 =
            u32::try_from(source_vertices).map_err(|_| OffsetError::IndexCapacity)?;
        let mut triangles = try_vec_with_capacity(output_triangles, "shell triangles")?;
        let mut triangle_provenance =
            try_vec_with_capacity(output_triangles, "shell triangle provenance")?;
        let mut materials = shell_material_buffer(
            self.mesh.triangle_materials(),
            self.options.boundary_wall_material,
            output_triangles,
        )?;

        for (source_triangle, &[a, b, c]) in self.mesh.triangles().iter().enumerate() {
            push_shell_triangle(
                &mut triangles,
                &mut triangle_provenance,
                &mut materials,
                [a, b, c],
                source_triangle as u32,
                OffsetTriangleRole::PositiveLayer,
                source_material(
                    self.mesh.triangle_materials(),
                    source_triangle,
                    self.options,
                ),
            );
        }
        for (source_triangle, &[a, b, c]) in self.mesh.triangles().iter().enumerate() {
            push_shell_triangle(
                &mut triangles,
                &mut triangle_provenance,
                &mut materials,
                [
                    c + source_vertices_u32,
                    b + source_vertices_u32,
                    a + source_vertices_u32,
                ],
                source_triangle as u32,
                OffsetTriangleRole::NegativeLayer,
                source_material(
                    self.mesh.triangle_materials(),
                    source_triangle,
                    self.options,
                ),
            );
        }
        for edge in &self.prepared.boundary_edges {
            let positive_from = wall_index(
                edge.from,
                false,
                source_vertices_u32,
                &wall_positive,
                &wall_negative,
            );
            let positive_to = wall_index(
                edge.to,
                false,
                source_vertices_u32,
                &wall_positive,
                &wall_negative,
            );
            let negative_from = wall_index(
                edge.from,
                true,
                source_vertices_u32,
                &wall_positive,
                &wall_negative,
            );
            let negative_to = wall_index(
                edge.to,
                true,
                source_vertices_u32,
                &wall_positive,
                &wall_negative,
            );
            let source_edge = [edge.from, edge.to];
            let material = wall_material(
                self.mesh.triangle_materials(),
                edge.triangle as usize,
                self.options.boundary_wall_material,
            );
            push_shell_triangle(
                &mut triangles,
                &mut triangle_provenance,
                &mut materials,
                [positive_from, negative_from, negative_to],
                edge.triangle,
                OffsetTriangleRole::BoundaryWallFirst { source_edge },
                material,
            );
            push_shell_triangle(
                &mut triangles,
                &mut triangle_provenance,
                &mut materials,
                [positive_from, negative_to, positive_to],
                edge.triangle,
                OffsetTriangleRole::BoundaryWallSecond { source_edge },
                material,
            );
        }

        let vertex_provenance = shell_vertex_provenance(
            source_vertices,
            &wall_positive,
            &wall_negative,
            self.options.boundary_wall_seams,
        )?;
        let attributes = shell_attributes(
            &self.mesh,
            &vertex_provenance,
            &self.prepared.boundary_edges,
            self.options.attributes,
        )?;
        let output = Mesh::new_with_attributes(vertices, triangles, attributes, materials)
            .map_err(|error| OffsetError::InvalidOutput(error.to_string()))?;
        let moved_vertices = output
            .vertices()
            .iter()
            .zip(vertex_provenance.iter())
            .filter(|(output_position, provenance)| {
                !position_bits_equal(
                    **output_position,
                    self.mesh.vertices()[provenance.source_vertex as usize],
                )
            })
            .count();

        self.finish(
            output,
            OffsetOperation::ThickenOpenSheets {
                thickness,
                placement,
            },
            vertex_provenance,
            triangle_provenance,
            moved_vertices,
            Vec::new(),
            false,
            check,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish(
        &self,
        output: Mesh,
        operation: OffsetOperation,
        vertex_provenance: Vec<OffsetVertexProvenance>,
        triangle_provenance: Vec<OffsetTriangleProvenance>,
        moved_vertices: usize,
        fixed_ambiguous_vertices: Vec<u32>,
        indexed_topology_preserved: bool,
        check: bool,
    ) -> Result<MeshOffsetResult, OffsetError> {
        let report = self.report(
            &output,
            operation,
            vertex_provenance,
            triangle_provenance,
            moved_vertices,
            fixed_ambiguous_vertices,
            indexed_topology_preserved,
            check,
            None,
        )?;
        Ok(MeshOffsetResult {
            report,
            mesh: output,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn report(
        &self,
        output: &Mesh,
        operation: OffsetOperation,
        vertex_provenance: Vec<OffsetVertexProvenance>,
        triangle_provenance: Vec<OffsetTriangleProvenance>,
        moved_vertices: usize,
        fixed_ambiguous_vertices: Vec<u32>,
        indexed_topology_preserved: bool,
        check: bool,
        coordinates: Option<(usize, f64)>,
    ) -> Result<MeshOffsetReport, OffsetError> {
        let policy = if check {
            self.options.intersections
        } else {
            OffsetIntersectionPolicy::Unchecked
        };
        let embedding = if policy.is_exact() {
            let adjacency = self.output_adjacency(output, operation);
            diagnose_exact_embedding(output, policy, self.options.limits, &adjacency, None, None)?
        } else {
            diagnose_embedding(output, policy, self.options.limits)?
        };
        let topology_after = self.output_topology(output, operation, coordinates);
        Ok(MeshOffsetReport {
            operation,
            topology_before: self.prepared.input.topology.clone(),
            topology_after,
            input: self.prepared.input.clone(),
            vertex_provenance,
            triangle_provenance,
            embedding,
            moved_vertices,
            fixed_ambiguous_vertices,
            indexed_topology_preserved,
        })
    }

    /// The cached incidence of `output`'s topology (fixed per source and
    /// operation kind), rebuilt if it differs.
    pub(crate) fn output_adjacency(
        &self,
        output: &Mesh,
        operation: OffsetOperation,
    ) -> Arc<TriangleAdjacency> {
        let slot = &self.adjacency[usize::from(matches!(
            operation,
            OffsetOperation::ThickenOpenSheets { .. }
        ))];
        let adjacency = slot.get_or_init(|| Arc::new(TriangleAdjacency::new(output)));
        if adjacency.matches(output) {
            Arc::clone(adjacency)
        } else {
            Arc::new(TriangleAdjacency::new(output))
        }
    }

    /// `coordinates`: [`coordinate_topology_of`] of `output`'s positions and
    /// triangles when the caller already computed it.
    fn output_topology(
        &self,
        output: &Mesh,
        operation: OffsetOperation,
        coordinates: Option<(usize, f64)>,
    ) -> TopologyReport {
        let mut report = match operation {
            // Surface offsets retain every indexed vertex and triangle. Moving
            // coordinates cannot change directed edge incidence or references.
            OffsetOperation::Surface { .. } => self.prepared.input.topology.clone(),
            OffsetOperation::ThickenOpenSheets { .. } => {
                // thicken() admits only ordinary oriented manifold sheets with
                // non-junction boundaries. It copies both layers, reverses the
                // negative layer and adds two triangles per boundary edge.
                // Shared walls pair all open layer edges. Duplicated wall seams
                // instead retain four open indexed edges per source boundary
                // edge (two on the layers and two on the wall cylinder).
                TopologyReport {
                    vertex_count: output.vertex_count(),
                    triangle_count: output.triangle_count(),
                    boundary_edges: if self.options.boundary_wall_seams
                        == BoundaryWallSeamPolicy::DuplicateBoundaryVertices {
                        self.prepared.boundary_edges.len() * 4
                    } else {
                        0
                    },
                    unreferenced_vertices: self.prepared.input.topology.unreferenced_vertices * 2,
                    ..TopologyReport::default()
                }
            }
        };
        // Incidence is structural, not a certificate of valid embedding or
        // non-collapsed geometry. Re-evaluate both coordinate-dependent fields
        // with the public predicates and its original source-order reduction.
        // The per-triangle terms are independent; the volume is still summed
        // in source order, so the result is bit-identical to a serial loop.
        let (degenerate_triangles, signed_volume) =
            coordinates.unwrap_or_else(|| coordinate_topology(output));
        report.degenerate_triangles = degenerate_triangles;
        report.signed_volume = signed_volume;
        report
    }
}

/// Degenerate triangle count and signed volume of `mesh`, with the volume
/// terms summed in source triangle order. Large meshes evaluate the terms in
/// parallel blocks and then add them serially, which keeps the bits of
/// `for triangle { volume += term }`.
fn coordinate_topology(mesh: &Mesh) -> (usize, f64) {
    coordinate_topology_of(mesh.vertices(), mesh.triangles())
}

/// [`coordinate_topology`] of the mesh with these positions and triangles
/// (every index in range).
pub(crate) fn coordinate_topology_of(vertices: &[[f32; 3]], triangles: &[[u32; 3]]) -> (usize, f64) {
    let term = |&[a, b, c]: &[u32; 3]| {
        (
            usize::from(triangle_is_degenerate_in(vertices, [a, b, c])),
            triangle_volume_term_in(vertices, a, b, c),
        )
    };
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if triangles.len() >= 1 << 15 {
        use rayon::prelude::*;
        const BLOCK: usize = 1 << 14;
        // Terms of one block at a time keep the buffer small.
        let mut degenerate = 0;
        let mut volume = 0.0;
        let mut terms = Vec::with_capacity(BLOCK * rayon::current_num_threads());
        for blocks in triangles.chunks(BLOCK * rayon::current_num_threads())
        {
            blocks.par_iter().map(term).collect_into_vec(&mut terms);
            for &(flag, value) in &terms {
                degenerate += flag;
                volume += value;
            }
        }
        return (degenerate, volume);
    }
    let mut degenerate = 0;
    let mut volume = 0.0;
    for triangle in triangles {
        let (flag, value) = term(triangle);
        degenerate += flag;
        volume += value;
    }
    (degenerate, volume)
}

/// Prepares and applies one topology-explicit mesh offset.
pub fn offset_mesh(
    mesh: &Mesh,
    operation: OffsetOperation,
    options: MeshOffsetOptions,
) -> Result<MeshOffsetResult, OffsetError> {
    PreparedMeshOffset::new(mesh, options)?.apply(operation)
}

fn validate_options(options: MeshOffsetOptions) -> Result<(), OffsetError> {
    let limits = options.limits;
    if limits.maximum_vertices == 0
        || limits.maximum_triangles == 0
        || limits.maximum_edge_events == 0
        || limits.maximum_provenance_entries == 0
        || limits.maximum_candidate_pair_tests == 0
        || limits.maximum_retained_potential_pairs == 0
    {
        return Err(OffsetError::InvalidResourceLimit);
    }
    Ok(())
}

fn preflight_input(mesh: &Mesh, limits: OffsetResourceLimits) -> Result<(), OffsetError> {
    preflight_input_counts(mesh.vertex_count(), mesh.triangle_count(), limits)
}

fn preflight_input_counts(
    vertex_count: usize,
    triangle_count: usize,
    limits: OffsetResourceLimits,
) -> Result<(), OffsetError> {
    if vertex_count == 0 || triangle_count == 0 {
        return Err(OffsetError::EmptyMesh { stage: "input" });
    }
    check_limit("vertices", vertex_count, limits.maximum_vertices)?;
    check_limit("triangles", triangle_count, limits.maximum_triangles)?;
    let edge_events = triangle_count
        .checked_mul(3)
        .ok_or(OffsetError::IndexCapacity)?;
    check_limit(
        "triangle edge events",
        edge_events,
        limits.maximum_edge_events,
    )?;
    if u32::try_from(vertex_count - 1).is_err() || u32::try_from(triangle_count - 1).is_err() {
        return Err(OffsetError::IndexCapacity);
    }
    Ok(())
}

fn preflight_output(
    vertices: usize,
    triangles: usize,
    limits: OffsetResourceLimits,
) -> Result<(), OffsetError> {
    if vertices == 0 || triangles == 0 {
        return Err(OffsetError::EmptyMesh { stage: "output" });
    }
    check_limit("output vertices", vertices, limits.maximum_vertices)?;
    check_limit("output triangles", triangles, limits.maximum_triangles)?;
    let provenance = vertices
        .checked_add(triangles)
        .ok_or(OffsetError::IndexCapacity)?;
    check_limit(
        "output provenance entries",
        provenance,
        limits.maximum_provenance_entries,
    )?;
    if u32::try_from(vertices - 1).is_err() || u32::try_from(triangles - 1).is_err() {
        return Err(OffsetError::IndexCapacity);
    }
    Ok(())
}

fn check_limit(resource: &'static str, actual: usize, limit: usize) -> Result<(), OffsetError> {
    if actual > limit {
        return Err(OffsetError::ResourceLimit {
            resource,
            actual,
            limit,
        });
    }
    Ok(())
}

fn prepare_topology(
    mesh: &Mesh,
    limits: OffsetResourceLimits,
) -> Result<PreparedTopology, OffsetError> {
    let triangle_count = mesh.triangle_count();
    let event_count = triangle_count
        .checked_mul(3)
        .ok_or(OffsetError::IndexCapacity)?;
    let mut edge_events = try_vec_with_capacity(event_count, "edge events")?;
    let mut referenced = try_vec_filled(mesh.vertex_count(), false, "referenced vertices")?;
    let mut f64_degenerate_triangles = 0_usize;
    // The fan/component preparation already sorts every directed edge. Derive
    // the public topology diagnostics from that same incidence stream instead
    // of allocating and traversing a separate edge map. Keep the public
    // degeneracy predicate and source-order volume arithmetic unchanged.
    let mut topology = TopologyReport {
        vertex_count: mesh.vertex_count(),
        triangle_count,
        ..TopologyReport::default()
    };

    for (triangle_index, &[a, b, c]) in mesh.triangles().iter().enumerate() {
        topology.degenerate_triangles += usize::from(triangle_is_degenerate(mesh, [a, b, c]));
        topology.signed_volume += triangle_volume_term(mesh, a, b, c);
        let positions = [
            source_position(mesh.vertices()[a as usize]),
            source_position(mesh.vertices()[b as usize]),
            source_position(mesh.vertices()[c as usize]),
        ];
        let area = (positions[1] - positions[0]).cross(positions[2] - positions[0]);
        f64_degenerate_triangles += usize::from(a == b || b == c || c == a || area == DVec3::ZERO);
        for vertex in [a, b, c] {
            referenced[vertex as usize] = true;
        }
        for (slot, (from, to)) in [(a, b), (b, c), (c, a)].into_iter().enumerate() {
            let (low, high, low_corner, high_corner) = if from <= to {
                (
                    from,
                    to,
                    triangle_index * 3 + slot,
                    triangle_index * 3 + (slot + 1) % 3,
                )
            } else {
                (
                    to,
                    from,
                    triangle_index * 3 + (slot + 1) % 3,
                    triangle_index * 3 + slot,
                )
            };
            edge_events.push(EdgeEvent {
                low,
                high,
                triangle: triangle_index as u32,
                from,
                to,
                low_corner,
                high_corner,
                area,
            });
        }
    }
    edge_events.sort_unstable_by_key(|event| {
        (event.low, event.high, event.triangle, event.from, event.to)
    });

    let mut boundary_edges = try_vec_with_capacity(event_count, "boundary edges")?;
    let mut corner_dsu = DisjointSet::new(event_count, "vertex fan connectivity")?;
    let mut triangle_dsu = DisjointSet::new(triangle_count, "component connectivity")?;
    let mut offset = 0_usize;
    while offset < edge_events.len() {
        let low = edge_events[offset].low;
        let high = edge_events[offset].high;
        let mut end = offset + 1;
        while end < edge_events.len()
            && edge_events[end].low == low
            && edge_events[end].high == high
        {
            end += 1;
        }
        match end - offset {
            1 => topology.boundary_edges += 1,
            2 => {
                let first = edge_events[offset];
                let second = edge_events[offset + 1];
                if (first.from < first.to) == (second.from < second.to) {
                    topology.orientation_conflicts += 1;
                }
            }
            _ => topology.non_manifold_edges += 1,
        }
        if low != high {
            let first = edge_events[offset];
            for event in &edge_events[offset + 1..end] {
                corner_dsu.union(first.low_corner, event.low_corner);
                corner_dsu.union(first.high_corner, event.high_corner);
                triangle_dsu.union(first.triangle as usize, event.triangle as usize);
            }
            if end - offset == 1 {
                boundary_edges.push(BoundaryEdge {
                    from: first.from,
                    to: first.to,
                    triangle: first.triangle,
                });
            }
        }
        offset = end;
    }

    let normals = reproducible_vertex_normals(&mut edge_events, mesh.vertex_count())?;

    boundary_edges.sort_unstable_by_key(|edge| (edge.from, edge.to, edge.triangle));
    let (boundary_vertex_list, boundary_junction_vertices) =
        boundary_vertex_diagnostics(mesh.vertex_count(), &boundary_edges)?;
    let boundary_vertices = boundary_vertex_list.len();
    let disconnected_vertex_fans = count_disconnected_vertex_fans(mesh, &mut corner_dsu, limits)?;
    let exact_coordinate_duplicate_facets = count_duplicate_facets(mesh)?;
    let (referenced_components, closed_referenced_components) =
        component_diagnostics(mesh, &boundary_edges, &mut triangle_dsu)?;
    let mut ambiguous_normal_vertices =
        try_vec_with_capacity(mesh.vertex_count(), "ambiguous normal vertices")?;
    for (vertex, (&is_referenced, normal)) in referenced.iter().zip(&normals).enumerate() {
        if is_referenced && normal.length_squared() == 0.0 {
            ambiguous_normal_vertices.push(vertex as u32);
        }
    }
    topology.unreferenced_vertices = referenced.iter().filter(|&&used| !used).count();
    Ok(PreparedTopology {
        boundary_edges,
        boundary_vertex_list,
        normals,
        input: OffsetInputDiagnostics {
            topology,
            f64_degenerate_triangles,
            exact_coordinate_duplicate_facets,
            disconnected_vertex_fans,
            ambiguous_normal_vertices,
            boundary_vertices,
            boundary_junction_vertices,
            referenced_components,
            closed_referenced_components,
        },
    })
}

#[derive(Clone, Copy, Debug, Default)]
struct CompensatedSum {
    sum: f64,
    correction: f64,
}

impl CompensatedSum {
    fn add(&mut self, value: f64) {
        let next = self.sum + value;
        self.correction += if self.sum.abs() >= value.abs() {
            (self.sum - next) + value
        } else {
            (value - next) + self.sum
        };
        self.sum = next;
    }

    fn total(self) -> f64 {
        self.sum + self.correction
    }
}

fn reproducible_vertex_normals(
    edge_events: &mut [EdgeEvent],
    vertex_count: usize,
) -> Result<Vec<DVec3>, OffsetError> {
    // Each directed triangle edge starts at one corner, so these events also
    // form exactly one area-vector contribution per corner. Sorting by source
    // vertex and value makes summation independent of source-triangle order;
    // compensated accumulation retains low-order residuals after cancellation.
    edge_events.sort_unstable_by(|left, right| {
        left.from
            .cmp(&right.from)
            .then_with(|| left.area.x.total_cmp(&right.area.x))
            .then_with(|| left.area.y.total_cmp(&right.area.y))
            .then_with(|| left.area.z.total_cmp(&right.area.z))
    });
    let mut normals = try_vec_filled(vertex_count, DVec3::ZERO, "vertex normals")?;
    let mut offset = 0_usize;
    while offset < edge_events.len() {
        let vertex = edge_events[offset].from;
        let mut x = CompensatedSum::default();
        let mut y = CompensatedSum::default();
        let mut z = CompensatedSum::default();
        let mut end = offset;
        while end < edge_events.len() && edge_events[end].from == vertex {
            let area = edge_events[end].area;
            x.add(area.x);
            y.add(area.y);
            z.add(area.z);
            end += 1;
        }
        let normal = DVec3::new(x.total(), y.total(), z.total());
        let length = normal.length();
        normals[vertex as usize] = if length.is_finite() && length > 0.0 {
            normal / length
        } else {
            DVec3::ZERO
        };
        offset = end;
    }
    Ok(normals)
}

fn validate_surface_topology(
    input: &OffsetInputDiagnostics,
    policy: OffsetTopologyPolicy,
) -> Result<(), OffsetError> {
    for (handling, kind, count) in [
        (
            policy.open_boundaries,
            "open boundary edges",
            input.topology.boundary_edges,
        ),
        (
            policy.non_manifold_edges,
            "non-manifold edges",
            input.topology.non_manifold_edges,
        ),
        (
            policy.orientation_conflicts,
            "orientation-conflict edges",
            input.topology.orientation_conflicts,
        ),
        (
            policy.degenerate_triangles,
            "degenerate triangles",
            input.f64_degenerate_triangles,
        ),
        (
            policy.duplicate_facets,
            "exact-coordinate duplicate facets",
            input.exact_coordinate_duplicate_facets,
        ),
        (
            policy.disconnected_vertex_fans,
            "disconnected vertex fans",
            input.disconnected_vertex_fans,
        ),
        (
            policy.unreferenced_vertices,
            "unreferenced vertices",
            input.topology.unreferenced_vertices,
        ),
    ] {
        if handling == OffsetTopologyHandling::Reject && count != 0 {
            return Err(OffsetError::TopologyRejected { kind, count });
        }
    }
    Ok(())
}

fn validate_thickening_topology(input: &OffsetInputDiagnostics) -> Result<(), OffsetError> {
    if input.topology.boundary_edges == 0 {
        return Err(OffsetError::ThickeningRequiresOpenSheet);
    }
    for (kind, count) in [
        ("non-manifold edges", input.topology.non_manifold_edges),
        (
            "orientation-conflict edges",
            input.topology.orientation_conflicts,
        ),
        ("degenerate triangles", input.f64_degenerate_triangles),
        (
            "exact-coordinate duplicate facets",
            input.exact_coordinate_duplicate_facets,
        ),
        ("disconnected vertex fans", input.disconnected_vertex_fans),
        (
            "boundary junction vertices",
            input.boundary_junction_vertices,
        ),
    ] {
        if count != 0 {
            return Err(OffsetError::ThickeningTopologyRejected { kind, count });
        }
    }
    if input.closed_referenced_components != 0 {
        return Err(OffsetError::ClosedSheetComponents {
            count: input.closed_referenced_components,
        });
    }
    Ok(())
}

fn source_position(value: [f32; 3]) -> DVec3 {
    DVec3::new(
        f64::from(value[0]),
        f64::from(value[1]),
        f64::from(value[2]),
    )
}

fn convert_position(position: DVec3, vertex: u32) -> Result<[f32; 3], OffsetError> {
    let converted = [position.x as f32, position.y as f32, position.z as f32];
    if converted.iter().all(|value| value.is_finite()) {
        Ok(converted)
    } else {
        Err(OffsetError::OutputCoordinateOverflow { vertex })
    }
}

fn position_bits_equal(left: [f32; 3], right: [f32; 3]) -> bool {
    left.into_iter()
        .zip(right)
        .all(|(a, b)| a.to_bits() == b.to_bits())
}

fn canonical_bits(value: f32) -> u32 {
    if value == 0.0 { 0 } else { value.to_bits() }
}

fn count_duplicate_facets(mesh: &Mesh) -> Result<usize, OffsetError> {
    let mut keys = try_vec_with_capacity(mesh.triangle_count(), "duplicate facet keys")?;
    for triangle in mesh.triangles() {
        let mut vertices = triangle.map(|vertex| {
            let position = mesh.vertices()[vertex as usize];
            [
                canonical_bits(position[0]),
                canonical_bits(position[1]),
                canonical_bits(position[2]),
            ]
        });
        vertices.sort_unstable();
        keys.push(vertices);
    }
    keys.sort_unstable();
    let mut duplicates = 0_usize;
    let mut offset = 0_usize;
    while offset < keys.len() {
        let mut end = offset + 1;
        while end < keys.len() && keys[end] == keys[offset] {
            end += 1;
        }
        duplicates += end - offset - 1;
        offset = end;
    }
    Ok(duplicates)
}

fn boundary_vertex_diagnostics(
    vertex_count: usize,
    boundary_edges: &[BoundaryEdge],
) -> Result<(Vec<u32>, usize), OffsetError> {
    let mut incoming = try_vec_filled(vertex_count, 0_u32, "boundary degrees")?;
    let mut outgoing = try_vec_filled(vertex_count, 0_u32, "boundary degrees")?;
    for edge in boundary_edges {
        outgoing[edge.from as usize] = outgoing[edge.from as usize].saturating_add(1);
        incoming[edge.to as usize] = incoming[edge.to as usize].saturating_add(1);
    }
    let mut vertices = try_vec_with_capacity(vertex_count, "boundary vertices")?;
    let mut junctions = 0_usize;
    for (vertex, (&incoming, &outgoing)) in incoming.iter().zip(&outgoing).enumerate() {
        if incoming != 0 || outgoing != 0 {
            vertices.push(vertex as u32);
            junctions += usize::from(incoming != 1 || outgoing != 1);
        }
    }
    Ok((vertices, junctions))
}

fn count_disconnected_vertex_fans(
    mesh: &Mesh,
    dsu: &mut DisjointSet,
    limits: OffsetResourceLimits,
) -> Result<usize, OffsetError> {
    let event_count = mesh
        .triangle_count()
        .checked_mul(3)
        .ok_or(OffsetError::IndexCapacity)?;
    check_limit("vertex fan events", event_count, limits.maximum_edge_events)?;
    let mut events = try_vec_with_capacity(event_count, "vertex fan events")?;
    for (triangle, indices) in mesh.triangles().iter().enumerate() {
        for (corner, &vertex) in indices.iter().enumerate() {
            let corner_id = triangle * 3 + corner;
            events.push((vertex, dsu.find(corner_id)));
        }
    }
    events.sort_unstable();
    events.dedup();
    let mut disconnected = 0_usize;
    let mut offset = 0_usize;
    while offset < events.len() {
        let vertex = events[offset].0;
        let mut end = offset + 1;
        while end < events.len() && events[end].0 == vertex {
            end += 1;
        }
        disconnected += usize::from(end - offset > 1);
        offset = end;
    }
    Ok(disconnected)
}

fn component_diagnostics(
    mesh: &Mesh,
    boundary_edges: &[BoundaryEdge],
    triangle_dsu: &mut DisjointSet,
) -> Result<(usize, usize), OffsetError> {
    let mut roots = try_vec_with_capacity(mesh.triangle_count(), "component roots")?;
    for triangle in 0..mesh.triangle_count() {
        roots.push(triangle_dsu.find(triangle));
    }
    roots.sort_unstable();
    roots.dedup();
    let mut boundary_roots = try_vec_with_capacity(boundary_edges.len(), "boundary components")?;
    for edge in boundary_edges {
        boundary_roots.push(triangle_dsu.find(edge.triangle as usize));
    }
    boundary_roots.sort_unstable();
    boundary_roots.dedup();
    let closed = roots
        .iter()
        .filter(|root| boundary_roots.binary_search(root).is_err())
        .count();
    Ok((roots.len(), closed))
}

#[derive(Clone, Debug)]
struct DisjointSet {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl DisjointSet {
    fn new(count: usize, resource: &'static str) -> Result<Self, OffsetError> {
        let mut parent = try_vec_with_capacity(count, resource)?;
        parent.extend(0..count);
        Ok(Self {
            parent,
            rank: try_vec_filled(count, 0, resource)?,
        })
    }

    fn find(&mut self, value: usize) -> usize {
        let mut root = value;
        while self.parent[root] != root {
            root = self.parent[root];
        }
        let mut cursor = value;
        while self.parent[cursor] != cursor {
            let next = self.parent[cursor];
            self.parent[cursor] = root;
            cursor = next;
        }
        root
    }

    fn union(&mut self, left: usize, right: usize) {
        let mut left = self.find(left);
        let mut right = self.find(right);
        if left == right {
            return;
        }
        if self.rank[left] < self.rank[right] {
            std::mem::swap(&mut left, &mut right);
        }
        self.parent[right] = left;
        if self.rank[left] == self.rank[right] {
            self.rank[left] = self.rank[left].saturating_add(1);
        }
    }
}

fn copy_surface_attributes(
    source: &MeshAttributes,
    policy: OffsetAttributePolicy,
) -> Result<MeshAttributes, OffsetError> {
    Ok(MeshAttributes {
        normals: match policy {
            OffsetAttributePolicy::DropDirectional => None,
            OffsetAttributePolicy::PreserveSource | OffsetAttributePolicy::LayerAware => source
                .normals
                .as_ref()
                .map(|values| try_clone_slice(values, "normal attributes"))
                .transpose()?,
        },
        tangents: match policy {
            OffsetAttributePolicy::DropDirectional => None,
            OffsetAttributePolicy::PreserveSource | OffsetAttributePolicy::LayerAware => source
                .tangents
                .as_ref()
                .map(|values| try_clone_slice(values, "tangent attributes"))
                .transpose()?,
        },
        tex_coords_0: source
            .tex_coords_0
            .as_ref()
            .map(|values| try_clone_slice(values, "texture attributes"))
            .transpose()?,
        colors_0: source
            .colors_0
            .as_ref()
            .map(|values| try_clone_slice(values, "color attributes"))
            .transpose()?,
    })
}

fn shell_attributes(
    source: &Mesh,
    provenance: &[OffsetVertexProvenance],
    boundary_edges: &[BoundaryEdge],
    policy: OffsetAttributePolicy,
) -> Result<MeshAttributes, OffsetError> {
    let source_attributes = source.attributes();
    let wall_frames = if policy == OffsetAttributePolicy::LayerAware
        && (source_attributes.normals.is_some() || source_attributes.tangents.is_some())
        && provenance.iter().any(|item| {
            matches!(
                item.role,
                OffsetVertexRole::PositiveWallRail | OffsetVertexRole::NegativeWallRail
            )
        }) {
        Some(wall_vertex_frames(source, boundary_edges)?)
    } else {
        None
    };
    let normals = if policy == OffsetAttributePolicy::DropDirectional {
        None
    } else if let Some(values) = &source_attributes.normals {
        let mut output = try_vec_with_capacity(provenance.len(), "shell normal attributes")?;
        for item in provenance {
            let source_normal = values[item.source_vertex as usize];
            let value = match (policy, item.role) {
                (OffsetAttributePolicy::LayerAware, OffsetVertexRole::NegativeLayer) => {
                    [-source_normal[0], -source_normal[1], -source_normal[2]]
                }
                (OffsetAttributePolicy::LayerAware, OffsetVertexRole::PositiveWallRail)
                | (OffsetAttributePolicy::LayerAware, OffsetVertexRole::NegativeWallRail) => {
                    wall_frames.as_ref().unwrap().normals[item.source_vertex as usize]
                }
                _ => source_normal,
            };
            output.push(value);
        }
        Some(output)
    } else {
        None
    };
    let tangents = if policy == OffsetAttributePolicy::DropDirectional {
        None
    } else if let Some(values) = &source_attributes.tangents {
        let mut output = try_vec_with_capacity(provenance.len(), "shell tangent attributes")?;
        for item in provenance {
            let source_tangent = values[item.source_vertex as usize];
            let value = match (policy, item.role) {
                (OffsetAttributePolicy::LayerAware, OffsetVertexRole::NegativeLayer) => [
                    source_tangent[0],
                    source_tangent[1],
                    source_tangent[2],
                    -source_tangent[3],
                ],
                (OffsetAttributePolicy::LayerAware, OffsetVertexRole::PositiveWallRail)
                | (OffsetAttributePolicy::LayerAware, OffsetVertexRole::NegativeWallRail) => {
                    let direction =
                        wall_frames.as_ref().unwrap().tangents[item.source_vertex as usize];
                    [direction[0], direction[1], direction[2], source_tangent[3]]
                }
                _ => source_tangent,
            };
            output.push(value);
        }
        Some(output)
    } else {
        None
    };
    Ok(MeshAttributes {
        normals,
        tangents,
        tex_coords_0: duplicate_attribute_channel(
            source_attributes.tex_coords_0.as_deref(),
            provenance,
            "shell texture attributes",
        )?,
        colors_0: duplicate_attribute_channel(
            source_attributes.colors_0.as_deref(),
            provenance,
            "shell color attributes",
        )?,
    })
}

fn duplicate_attribute_channel<const N: usize>(
    source: Option<&[[f32; N]]>,
    provenance: &[OffsetVertexProvenance],
    resource: &'static str,
) -> Result<Option<Vec<[f32; N]>>, OffsetError> {
    source
        .map(|values| {
            let mut output = try_vec_with_capacity(provenance.len(), resource)?;
            for item in provenance {
                output.push(values[item.source_vertex as usize]);
            }
            Ok(output)
        })
        .transpose()
}

fn wall_vertex_frames(
    source: &Mesh,
    boundary_edges: &[BoundaryEdge],
) -> Result<WallVertexFrames, OffsetError> {
    let mut normal_sums = try_vec_filled(
        source.vertex_count(),
        DVec3::ZERO,
        "wall normal accumulators",
    )?;
    let mut tangent_sums = try_vec_filled(
        source.vertex_count(),
        DVec3::ZERO,
        "wall tangent accumulators",
    )?;
    for edge in boundary_edges {
        let [a, b, c] = source.triangles()[edge.triangle as usize];
        let triangle_normal = (source_position(source.vertices()[b as usize])
            - source_position(source.vertices()[a as usize]))
        .cross(
            source_position(source.vertices()[c as usize])
                - source_position(source.vertices()[a as usize]),
        )
        .normalize_or_zero();
        let directed = source_position(source.vertices()[edge.to as usize])
            - source_position(source.vertices()[edge.from as usize]);
        let outward = directed.cross(triangle_normal).normalize_or_zero();
        let tangent = directed.normalize_or_zero();
        for vertex in [edge.from, edge.to] {
            normal_sums[vertex as usize] += outward;
            tangent_sums[vertex as usize] += tangent;
        }
    }
    let mut normals = try_vec_with_capacity(source.vertex_count(), "wall normal attributes")?;
    let mut tangents = try_vec_with_capacity(source.vertex_count(), "wall tangent attributes")?;
    for (normal, tangent) in normal_sums.into_iter().zip(tangent_sums) {
        normals.push(normal.normalize_or_zero().as_vec3().to_array());
        tangents.push(tangent.normalize_or_zero().as_vec3().to_array());
    }
    Ok(WallVertexFrames { normals, tangents })
}

fn surface_vertex_provenance(
    vertex_count: usize,
) -> Result<Vec<OffsetVertexProvenance>, OffsetError> {
    let mut output = try_vec_with_capacity(vertex_count, "surface vertex provenance")?;
    let entry = |vertex: usize| OffsetVertexProvenance {
        output_vertex: vertex as u32,
        source_vertex: vertex as u32,
        role: OffsetVertexRole::Surface,
    };
    // Large tables fill in parallel into the reserved storage (no realloc).
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if vertex_count >= 1 << 16 {
        use rayon::prelude::*;
        output.par_extend((0..vertex_count).into_par_iter().map(entry));
        return Ok(output);
    }
    output.extend((0..vertex_count).map(entry));
    Ok(output)
}

fn surface_triangle_provenance(
    triangle_count: usize,
) -> Result<Vec<OffsetTriangleProvenance>, OffsetError> {
    let mut output = try_vec_with_capacity(triangle_count, "surface triangle provenance")?;
    let entry = |triangle: usize| OffsetTriangleProvenance {
        output_triangle: triangle as u32,
        source_triangle: triangle as u32,
        role: OffsetTriangleRole::Surface,
    };
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if triangle_count >= 1 << 16 {
        use rayon::prelude::*;
        output.par_extend((0..triangle_count).into_par_iter().map(entry));
        return Ok(output);
    }
    output.extend((0..triangle_count).map(entry));
    Ok(output)
}

fn shell_vertex_provenance(
    source_vertices: usize,
    wall_positive: &[u32],
    wall_negative: &[u32],
    seam_policy: BoundaryWallSeamPolicy,
) -> Result<Vec<OffsetVertexProvenance>, OffsetError> {
    let wall_vertices = if seam_policy == BoundaryWallSeamPolicy::DuplicateBoundaryVertices {
        wall_positive
            .iter()
            .filter(|value| **value != u32::MAX)
            .count()
            * 2
    } else {
        0
    };
    let count = source_vertices
        .checked_mul(2)
        .and_then(|value| value.checked_add(wall_vertices))
        .ok_or(OffsetError::IndexCapacity)?;
    let mut output = try_vec_with_capacity(count, "shell vertex provenance")?;
    for source_vertex in 0..source_vertices {
        output.push(OffsetVertexProvenance {
            output_vertex: output.len() as u32,
            source_vertex: source_vertex as u32,
            role: OffsetVertexRole::PositiveLayer,
        });
    }
    for source_vertex in 0..source_vertices {
        output.push(OffsetVertexProvenance {
            output_vertex: output.len() as u32,
            source_vertex: source_vertex as u32,
            role: OffsetVertexRole::NegativeLayer,
        });
    }
    if seam_policy == BoundaryWallSeamPolicy::DuplicateBoundaryVertices {
        for source_vertex in 0..source_vertices {
            if wall_positive[source_vertex] != u32::MAX {
                debug_assert_eq!(wall_positive[source_vertex], output.len() as u32);
                output.push(OffsetVertexProvenance {
                    output_vertex: output.len() as u32,
                    source_vertex: source_vertex as u32,
                    role: OffsetVertexRole::PositiveWallRail,
                });
                debug_assert_eq!(wall_negative[source_vertex], output.len() as u32);
                output.push(OffsetVertexProvenance {
                    output_vertex: output.len() as u32,
                    source_vertex: source_vertex as u32,
                    role: OffsetVertexRole::NegativeWallRail,
                });
            }
        }
    }
    Ok(output)
}

fn wall_index(
    source_vertex: u32,
    negative: bool,
    source_vertex_count: u32,
    wall_positive: &[u32],
    wall_negative: &[u32],
) -> u32 {
    let duplicate = if negative {
        wall_negative[source_vertex as usize]
    } else {
        wall_positive[source_vertex as usize]
    };
    if duplicate == u32::MAX {
        source_vertex + if negative { source_vertex_count } else { 0 }
    } else {
        duplicate
    }
}

fn shell_material_buffer(
    source: Option<&[u32]>,
    policy: BoundaryWallMaterialPolicy,
    capacity: usize,
) -> Result<Option<Vec<u32>>, OffsetError> {
    if source.is_some() || matches!(policy, BoundaryWallMaterialPolicy::Fixed { .. }) {
        Ok(Some(try_vec_with_capacity(capacity, "shell materials")?))
    } else {
        Ok(None)
    }
}

fn source_material(source: Option<&[u32]>, triangle: usize, options: MeshOffsetOptions) -> u32 {
    source.map_or_else(
        || match options.boundary_wall_material {
            BoundaryWallMaterialPolicy::InheritBoundaryTriangle => 0,
            BoundaryWallMaterialPolicy::Fixed {
                layers_when_missing,
                ..
            } => layers_when_missing,
        },
        |materials| materials[triangle],
    )
}

fn wall_material(
    source: Option<&[u32]>,
    triangle: usize,
    policy: BoundaryWallMaterialPolicy,
) -> u32 {
    match policy {
        BoundaryWallMaterialPolicy::InheritBoundaryTriangle => {
            source.map_or(0, |materials| materials[triangle])
        }
        BoundaryWallMaterialPolicy::Fixed { wall, .. } => wall,
    }
}

fn push_shell_triangle(
    triangles: &mut Vec<[u32; 3]>,
    provenance: &mut Vec<OffsetTriangleProvenance>,
    materials: &mut Option<Vec<u32>>,
    triangle: [u32; 3],
    source_triangle: u32,
    role: OffsetTriangleRole,
    material: u32,
) {
    provenance.push(OffsetTriangleProvenance {
        output_triangle: triangles.len() as u32,
        source_triangle,
        role,
    });
    triangles.push(triangle);
    if let Some(materials) = materials {
        materials.push(material);
    }
}

#[derive(Clone, Copy, Debug)]
struct TriangleBounds {
    min: DVec3,
    max: DVec3,
    triangle: u32,
    indices: [u32; 3],
}

pub(crate) fn diagnose_embedding(
    mesh: &Mesh,
    policy: OffsetIntersectionPolicy,
    limits: OffsetResourceLimits,
) -> Result<OffsetEmbeddingDiagnostics, OffsetError> {
    if policy == OffsetIntersectionPolicy::Unchecked {
        return Ok(OffsetEmbeddingDiagnostics {
            status: OffsetEmbeddingStatus::Unchecked,
            candidate_pair_tests: 0,
            ignored_index_adjacent_pairs: 0,
            potential_pairs: Vec::new(),
            index_adjacent_pair_tests: 0,
            intersections: Vec::new(),
            degenerate_triangles: Vec::new(),
        });
    }
    let mut bounds = try_vec_with_capacity(mesh.triangle_count(), "triangle bounds")?;
    for (triangle, &indices) in mesh.triangles().iter().enumerate() {
        let positions = indices.map(|index| source_position(mesh.vertices()[index as usize]));
        bounds.push(TriangleBounds {
            min: positions[0].min(positions[1]).min(positions[2]),
            max: positions[0].max(positions[1]).max(positions[2]),
            triangle: triangle as u32,
            indices,
        });
    }
    bounds.sort_unstable_by(|left, right| {
        left.min
            .x
            .total_cmp(&right.min.x)
            .then_with(|| left.triangle.cmp(&right.triangle))
    });
    let mut candidate_pair_tests = 0_usize;
    let mut ignored_index_adjacent_pairs = 0_usize;
    let mut potential_pairs = try_vec_with_capacity(
        mesh.triangle_count()
            .min(64)
            .min(limits.maximum_retained_potential_pairs),
        "potential intersection pairs",
    )?;
    let mut active = try_vec_with_capacity(bounds.len(), "embedding sweep active set")?;
    for current in bounds {
        active.retain(|other: &TriangleBounds| other.max.x >= current.min.x);
        for &other in &active {
            candidate_pair_tests = candidate_pair_tests
                .checked_add(1)
                .ok_or(OffsetError::IndexCapacity)?;
            check_limit(
                "embedding candidate pair tests",
                candidate_pair_tests,
                limits.maximum_candidate_pair_tests,
            )?;
            if share_index(current.indices, other.indices) {
                ignored_index_adjacent_pairs = ignored_index_adjacent_pairs
                    .checked_add(1)
                    .ok_or(OffsetError::IndexCapacity)?;
                continue;
            }
            if other.max.y < current.min.y
                || current.max.y < other.min.y
                || other.max.z < current.min.z
                || current.max.z < other.min.z
            {
                continue;
            }
            let (triangle_a, triangle_b) = if current.triangle < other.triangle {
                (current.triangle, other.triangle)
            } else {
                (other.triangle, current.triangle)
            };
            if policy == OffsetIntersectionPolicy::RejectPotential {
                return Err(OffsetError::PotentialSelfIntersection {
                    triangle_a,
                    triangle_b,
                });
            }
            try_push_bounded(
                &mut potential_pairs,
                PotentialOffsetIntersection {
                    triangle_a,
                    triangle_b,
                },
                limits.maximum_retained_potential_pairs,
                "retained potential intersection pairs",
                "potential intersection pairs",
            )?;
        }
        active.push(current);
    }
    potential_pairs.sort_unstable_by_key(|pair| (pair.triangle_a, pair.triangle_b));
    potential_pairs.dedup();
    Ok(OffsetEmbeddingDiagnostics {
        status: if potential_pairs.is_empty() {
            OffsetEmbeddingStatus::NonAdjacentAabbsDisjoint
        } else {
            OffsetEmbeddingStatus::PotentialNonAdjacentIntersections
        },
        candidate_pair_tests,
        ignored_index_adjacent_pairs,
        potential_pairs,
        index_adjacent_pair_tests: 0,
        intersections: Vec::new(),
        degenerate_triangles: Vec::new(),
    })
}

/// The topology-only half of the exact check: per-triangle degeneracy and
/// the contacts among index-adjacent pairs. It needs no broad phase, so a
/// GPU caller computes it while the GPU searches the box pairs.
pub(crate) struct LocalExactContacts<'a> {
    triangles: ExactTriangles<'a>,
    contacts: Vec<OffsetTriangleIntersection>,
}

impl<'a> LocalExactContacts<'a> {
    pub(crate) fn new(mesh: &'a Mesh, adjacency: &TriangleAdjacency) -> Self {
        let triangles = ExactTriangles::new(mesh);
        let contacts = triangles.adjacent_contacts(adjacency);
        Self {
            triangles,
            contacts,
        }
    }
}

/// The exact embedding check of `mesh` with `policy` (exact). `adjacency`
/// is the incidence of `mesh`'s topology; `disjoint_pairs` are the
/// index-disjoint box-overlap pairs (`a < b`, each once) when a GPU search
/// found them, or `None` to search on the CPU.
///
/// Order of failures: the pair-test budget (index-adjacent pairs plus
/// index-disjoint box pairs), then for `RejectExact` the lowest degenerate
/// triangle or else the lowest intersecting pair, then for `DiagnoseExact`
/// the retained-intersection budget.
pub(crate) fn diagnose_exact_embedding(
    mesh: &Mesh,
    policy: OffsetIntersectionPolicy,
    limits: OffsetResourceLimits,
    adjacency: &TriangleAdjacency,
    disjoint_pairs: Option<Vec<[u32; 2]>>,
    local: Option<LocalExactContacts<'_>>,
) -> Result<OffsetEmbeddingDiagnostics, OffsetError> {
    debug_assert!(policy.is_exact());
    let budget = limits.maximum_candidate_pair_tests;
    let over_budget = || OffsetError::ResourceLimit {
        resource: "exact embedding pair tests",
        actual: budget.saturating_add(1),
        limit: budget,
    };
    let adjacent = adjacency.pair_count();
    let room = budget.checked_sub(adjacent).ok_or_else(over_budget)?;
    let pairs = match disjoint_pairs {
        Some(pairs) => pairs,
        None => index_disjoint_box_pairs(mesh, room).map_err(|()| over_budget())?,
    };
    if pairs.len() > room {
        return Err(over_budget());
    }
    let LocalExactContacts {
        triangles,
        contacts: mut intersections,
    } = local.unwrap_or_else(|| LocalExactContacts::new(mesh, adjacency));
    intersections.extend(triangles.pair_contacts(&pairs));
    finish_exact_embedding(policy, limits, adjacent, pairs.len(), &triangles, intersections)
}

/// [`diagnose_exact_embedding`] after the GPU pair screen. `box_pairs` is
/// the count of all index-disjoint box-overlap pairs and `uncertain` holds
/// the index-adjacent and box pairs (`a < b`, each once) that the screen
/// could not certify. Every other candidate pair is certified to be an exact
/// `None`, so the contacts, budgets and report equal the unscreened check's.
#[cfg(feature = "gpu-core")]
pub(crate) fn diagnose_screened_exact_embedding(
    policy: OffsetIntersectionPolicy,
    limits: OffsetResourceLimits,
    adjacency: &TriangleAdjacency,
    box_pairs: usize,
    uncertain: &[[u32; 2]],
    triangles: &ExactTriangles<'_>,
) -> Result<OffsetEmbeddingDiagnostics, OffsetError> {
    debug_assert!(policy.is_exact());
    let budget = limits.maximum_candidate_pair_tests;
    let adjacent = adjacency.pair_count();
    if adjacent > budget || box_pairs > budget - adjacent {
        return Err(OffsetError::ResourceLimit {
            resource: "exact embedding pair tests",
            actual: budget.saturating_add(1),
            limit: budget,
        });
    }
    let intersections = triangles.pair_contacts(uncertain);
    finish_exact_embedding(policy, limits, adjacent, box_pairs, triangles, intersections)
}

/// The shared end of the exact check: sorted contacts, the `RejectExact`
/// failures and the retained-contact budget.
fn finish_exact_embedding(
    policy: OffsetIntersectionPolicy,
    limits: OffsetResourceLimits,
    adjacent: usize,
    box_pairs: usize,
    triangles: &ExactTriangles<'_>,
    mut intersections: Vec<OffsetTriangleIntersection>,
) -> Result<OffsetEmbeddingDiagnostics, OffsetError> {
    let degenerate_triangles = triangles.degenerate();
    intersections.sort_unstable();
    if policy == OffsetIntersectionPolicy::RejectExact {
        if let Some(&triangle) = degenerate_triangles.first() {
            return Err(OffsetError::DegenerateOutputTriangle { triangle });
        }
        if let Some(first) = intersections.first() {
            return Err(OffsetError::SelfIntersection {
                triangle_a: first.triangle_a,
                triangle_b: first.triangle_b,
                kind: first.kind,
            });
        }
    }
    if intersections.len() > limits.maximum_retained_potential_pairs {
        return Err(OffsetError::ResourceLimit {
            resource: "retained exact intersections",
            actual: intersections.len(),
            limit: limits.maximum_retained_potential_pairs,
        });
    }
    Ok(OffsetEmbeddingDiagnostics {
        status: if intersections.is_empty() && degenerate_triangles.is_empty() {
            OffsetEmbeddingStatus::ExactlyEmbedded
        } else {
            OffsetEmbeddingStatus::NotEmbedded
        },
        candidate_pair_tests: adjacent + box_pairs,
        ignored_index_adjacent_pairs: 0,
        potential_pairs: Vec::new(),
        index_adjacent_pair_tests: adjacent,
        intersections,
        degenerate_triangles,
    })
}

/// Order-preserving u32 key of an f32 under `total_cmp`.
#[cfg(feature = "gpu-core")]
fn total_order_key(value: f32) -> u32 {
    let bits = value.to_bits();
    if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits | 0x8000_0000
    }
}

/// The f32 of a [`total_order_key`].
#[cfg(feature = "gpu-core")]
fn from_total_order_key(key: u32) -> f32 {
    f32::from_bits(if key & 0x8000_0000 != 0 {
        key & 0x7fff_ffff
    } else {
        !key
    })
}

/// Sweep positions per parallel block of the active-set sizes.
#[cfg(feature = "gpu-core")]
const SWEEP_BLOCK: usize = 1 << 14;

/// The x-sweep of [`diagnose_embedding`] summarized from sorted intervals:
/// the sweep's min.x values, active-set sizes and the total test count, so
/// its counts and first failure can be replayed from the non-adjacent
/// overlapping pairs without visiting every x-active pair. Only the
/// endpoints are sorted (as 32-bit `total_cmp` keys); the sweep order of the
/// triangles themselves is built only when a critical pair needs it.
#[cfg(feature = "gpu-core")]
pub(crate) struct EmbeddingSweep {
    extents: Vec<(f32, f32)>,
    /// `total_cmp` keys of every min.x, ascending: the sweep positions'
    /// values (the sweep orders equal minima by triangle).
    minima: Vec<u32>,
    /// Active-set size at each sweep position.
    active_sizes: Vec<u32>,
    total_tests: u64,
}

#[cfg(feature = "gpu-core")]
impl EmbeddingSweep {
    pub(crate) fn new(mesh: &Mesh) -> Self {
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        use rayon::prelude::*;
        let count = mesh.triangle_count();
        let extent = |index: usize| {
            let [a, b, c] = mesh.triangles()[index].map(|v| mesh.vertices()[v as usize][0]);
            (a.min(b).min(c), a.max(b).max(c))
        };
        // Active-set size at each position of a block: the earlier triangles
        // whose max.x reaches its min.x; every triangle ending below it is
        // earlier. Minima ascend, so the count of maxima below advances.
        let block_sizes = |maxima: &[u32], first: usize, minima: &[u32], sizes: &mut [u32]| {
            let Some(&lowest) = minima.first() else {
                return;
            };
            let lowest = from_total_order_key(lowest);
            let mut below = maxima.partition_point(|&max| from_total_order_key(max) < lowest);
            for (offset, (&min, size)) in minima.iter().zip(sizes).enumerate() {
                let min = from_total_order_key(min);
                while below < maxima.len() && from_total_order_key(maxima[below]) < min {
                    below += 1;
                }
                *size = (first + offset - below) as u32;
            }
        };
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        let (extents, minima, active_sizes) = {
            let extents: Vec<(f32, f32)> = (0..count).into_par_iter().map(extent).collect();
            let (mut minima, mut maxima): (Vec<u32>, Vec<u32>) = rayon::join(
                || extents.par_iter().map(|&(min, _)| total_order_key(min)).collect(),
                || extents.par_iter().map(|&(_, max)| total_order_key(max)).collect(),
            );
            rayon::join(|| minima.par_sort_unstable(), || maxima.par_sort_unstable());
            let mut active_sizes = vec![0u32; count];
            active_sizes
                .par_chunks_mut(SWEEP_BLOCK)
                .zip(minima.par_chunks(SWEEP_BLOCK))
                .enumerate()
                .for_each(|(block, (sizes, minima))| {
                    block_sizes(&maxima, block * SWEEP_BLOCK, minima, sizes)
                });
            (extents, minima, active_sizes)
        };
        #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
        let (extents, minima, active_sizes) = {
            let extents: Vec<(f32, f32)> = (0..count).map(extent).collect();
            let mut minima: Vec<u32> =
                extents.iter().map(|&(min, _)| total_order_key(min)).collect();
            let mut maxima: Vec<u32> =
                extents.iter().map(|&(_, max)| total_order_key(max)).collect();
            minima.sort_unstable();
            maxima.sort_unstable();
            let mut active_sizes = vec![0u32; count];
            block_sizes(&maxima, 0, &minima, &mut active_sizes);
            (extents, minima, active_sizes)
        };
        let total_tests = active_sizes.iter().map(|&size| u64::from(size)).sum();
        Self {
            extents,
            minima,
            active_sizes,
            total_tests,
        }
    }

    /// When the sweep exceeds the test limit: min.x of the failing test's
    /// sweep position. Pairs whose later triangle starts beyond it cannot
    /// change the outcome, so the pair search may skip them (a superset of
    /// the remaining pairs is harmless).
    pub(crate) fn pair_cutoff(&self, limits: OffsetResourceLimits) -> Option<f32> {
        let limit = limits.maximum_candidate_pair_tests as u64;
        if self.total_tests <= limit {
            return None;
        }
        let mut tests = 0u64;
        for (position, &size) in self.active_sizes.iter().enumerate() {
            tests += u64::from(size);
            if tests > limit {
                return Some(from_total_order_key(self.minima[position]));
            }
        }
        None
    }

    /// The sweep order: (`total_cmp` key of min.x) << 32 | triangle,
    /// ascending.
    fn order(&self) -> Vec<u64> {
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        use rayon::prelude::*;
        let key = |(index, &(min, _)): (usize, &(f32, f32))| {
            (u64::from(total_order_key(min)) << 32) | index as u64
        };
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        let order = {
            let mut order: Vec<u64> = self.extents.par_iter().enumerate().map(key).collect();
            order.par_sort_unstable();
            order
        };
        #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
        let order = {
            let mut order: Vec<u64> = self.extents.iter().enumerate().map(key).collect();
            order.sort_unstable();
            order
        };
        order
    }

    /// Test number of the pair event (later, earlier sweep positions).
    fn test_number(&self, order: &[u64], later: usize, earlier: usize) -> u64 {
        let before: u64 = self.active_sizes[..later]
            .iter()
            .map(|&size| u64::from(size))
            .sum();
        let min = from_total_order_key(self.minima[later]);
        let within = (0..=earlier)
            .filter(|&position| self.extents[(order[position] & 0xffff_ffff) as usize].1 >= min)
            .count() as u64;
        before + within
    }

    /// [`diagnose_embedding`] from the non-adjacent AABB-overlapping pairs
    /// (each once, any order; all of them, or every pair up to
    /// [`Self::pair_cutoff`]) and the topology's [`index_adjacent_pair_count`].
    pub(crate) fn diagnose(
        &self,
        policy: OffsetIntersectionPolicy,
        limits: OffsetResourceLimits,
        adjacent_pairs: usize,
        mut pairs: Vec<PotentialOffsetIntersection>,
    ) -> Result<OffsetEmbeddingDiagnostics, OffsetError> {
        if policy == OffsetIntersectionPolicy::Unchecked {
            return Ok(OffsetEmbeddingDiagnostics {
                status: OffsetEmbeddingStatus::Unchecked,
                candidate_pair_tests: 0,
                ignored_index_adjacent_pairs: 0,
                potential_pairs: Vec::new(),
                index_adjacent_pair_tests: 0,
                intersections: Vec::new(),
                degenerate_triangles: Vec::new(),
            });
        }
        let test_limit = limits.maximum_candidate_pair_tests as u64;
        let first_failure_test = (self.total_tests > test_limit).then_some(test_limit + 1);
        let critical = if policy == OffsetIntersectionPolicy::RejectPotential {
            Some(0)
        } else if pairs.len() > limits.maximum_retained_potential_pairs {
            Some(limits.maximum_retained_potential_pairs)
        } else {
            None
        };
        if let Some(critical) = critical
            && critical < pairs.len()
        {
            // Sweep order and position of every triangle, only needed here.
            let order = self.order();
            let mut rank = vec![0u32; order.len()];
            for (position, &key) in order.iter().enumerate() {
                rank[(key & 0xffff_ffff) as usize] = position as u32;
            }
            // Pair events in sweep order: (later position, earlier position).
            let mut events: Vec<(u32, u32, usize)> = pairs
                .iter()
                .enumerate()
                .map(|(index, pair)| {
                    let a = rank[pair.triangle_a as usize];
                    let b = rank[pair.triangle_b as usize];
                    (a.max(b), a.min(b), index)
                })
                .collect();
            events.select_nth_unstable(critical);
            let (later, earlier, index) = events[critical];
            let number = self.test_number(&order, later as usize, earlier as usize);
            if first_failure_test.is_none_or(|limit| number < limit) {
                let pair = pairs[index];
                return Err(if policy == OffsetIntersectionPolicy::RejectPotential {
                    OffsetError::PotentialSelfIntersection {
                        triangle_a: pair.triangle_a,
                        triangle_b: pair.triangle_b,
                    }
                } else {
                    OffsetError::ResourceLimit {
                        resource: "retained potential intersection pairs",
                        actual: critical + 1,
                        limit: limits.maximum_retained_potential_pairs,
                    }
                });
            }
        }
        if let Some(actual) = first_failure_test {
            return Err(OffsetError::ResourceLimit {
                resource: "embedding candidate pair tests",
                actual: actual as usize,
                limit: limits.maximum_candidate_pair_tests,
            });
        }
        pairs.sort_unstable_by_key(|pair| (pair.triangle_a, pair.triangle_b));
        pairs.dedup();
        Ok(OffsetEmbeddingDiagnostics {
            status: if pairs.is_empty() {
                OffsetEmbeddingStatus::NonAdjacentAabbsDisjoint
            } else {
                OffsetEmbeddingStatus::PotentialNonAdjacentIntersections
            },
            candidate_pair_tests: self.total_tests as usize,
            ignored_index_adjacent_pairs: adjacent_pairs,
            potential_pairs: pairs,
            index_adjacent_pair_tests: 0,
            intersections: Vec::new(),
            degenerate_triangles: Vec::new(),
        })
    }
}

fn share_index(left: [u32; 3], right: [u32; 3]) -> bool {
    left.into_iter().any(|a| right.contains(&a))
}

fn try_vec_with_capacity<T>(
    capacity: usize,
    resource: &'static str,
) -> Result<Vec<T>, OffsetError> {
    let mut output = Vec::new();
    output
        .try_reserve_exact(capacity)
        .map_err(|source| OffsetError::AllocationFailed { resource, source })?;
    Ok(output)
}

fn try_vec_filled<T: Clone>(
    count: usize,
    value: T,
    resource: &'static str,
) -> Result<Vec<T>, OffsetError> {
    let mut output = try_vec_with_capacity(count, resource)?;
    output.resize(count, value);
    Ok(output)
}

fn try_push_bounded<T>(
    output: &mut Vec<T>,
    value: T,
    maximum_len: usize,
    limit_resource: &'static str,
    allocation_resource: &'static str,
) -> Result<(), OffsetError> {
    let required = output
        .len()
        .checked_add(1)
        .ok_or(OffsetError::IndexCapacity)?;
    check_limit(limit_resource, required, maximum_len)?;
    if output.len() == output.capacity() {
        let remaining = maximum_len - output.len();
        let additional = output.len().max(1).min(remaining);
        output
            .try_reserve_exact(additional)
            .map_err(|source| OffsetError::AllocationFailed {
                resource: allocation_resource,
                source,
            })?;
    }
    output.push(value);
    Ok(())
}

/// `CRATER_TRACE_OFFSET=1` prints per-phase wall times of an offset on
/// stderr (native only; read once per process). Measurement aid, no effect
/// on results.
pub(crate) struct PhaseTrace {
    #[cfg(not(target_arch = "wasm32"))]
    state: Option<(&'static str, std::time::Instant, &'static str)>,
}

impl PhaseTrace {
    pub(crate) fn new(scope: &'static str) -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            static ENABLED: OnceLock<bool> = OnceLock::new();
            let enabled = *ENABLED.get_or_init(|| {
                crate::screen_env::var("CRATER_TRACE_OFFSET").is_some_and(|value| value != "0")
            });
            Self {
                state: enabled.then(|| (scope, std::time::Instant::now(), "")),
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = scope;
            Self {}
        }
    }

    /// `CRATER_TRACE_OFFSET=2` (`screen` feature): the GPU phases also wait for the GPU,
    /// which serializes them (per-stage GPU times, not the overlapped call).
    #[cfg(all(feature = "gpu-core", not(target_arch = "wasm32")))]
    pub(crate) fn gpu_waits() -> bool {
        static WAITS: OnceLock<bool> = OnceLock::new();
        *WAITS.get_or_init(|| {
            crate::screen_env::var("CRATER_TRACE_OFFSET").is_some_and(|value| value == "2")
        })
    }

    /// Ends the current phase as `phase`.
    pub(crate) fn mark(&mut self, phase: &'static str) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some((scope, last, _)) = &mut self.state {
            let now = std::time::Instant::now();
            eprintln!(
                "offset-trace {scope} {phase} {:.3} ms",
                (now - *last).as_secs_f64() * 1e3
            );
            *last = now;
        }
        #[cfg(target_arch = "wasm32")]
        let _ = phase;
    }

    /// Ends the remaining work as `phase` when dropped.
    #[cfg_attr(target_arch = "wasm32", allow(unused_mut))]
    pub(crate) fn on_drop(mut self, phase: &'static str) -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some((_, _, pending)) = &mut self.state {
            *pending = phase;
        }
        #[cfg(target_arch = "wasm32")]
        let _ = phase;
        self
    }
}

impl Drop for PhaseTrace {
    fn drop(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some((_, _, pending)) = self.state {
            if !pending.is_empty() {
                self.mark(pending);
            }
        }
    }
}

fn try_clone_slice<T: Clone + Send + Sync>(
    source_values: &[T],
    resource: &'static str,
) -> Result<Vec<T>, OffsetError> {
    let mut output = try_vec_with_capacity(source_values.len(), resource)?;
    // Large tables copy in parallel into the reserved storage (no realloc).
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if source_values.len() >= 1 << 16 {
        use rayon::prelude::*;
        output.par_extend(source_values.par_iter().with_min_len(1 << 14).cloned());
        return Ok(output);
    }
    output.extend_from_slice(source_values);
    Ok(output)
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    /// The previous summary (sorted (min key, triangle) order and f32
    /// maxima), kept as the reference of [`EmbeddingSweep`].
    #[cfg(feature = "gpu-core")]
    fn reference_sweep(mesh: &Mesh) -> (Vec<u64>, Vec<(f32, f32)>, Vec<u64>) {
        use rayon::prelude::*;
        let extents: Vec<(f32, f32)> = mesh
            .triangles()
            .par_iter()
            .map(|t| {
                let [a, b, c] = t.map(|v| mesh.vertices()[v as usize][0]);
                (a.min(b).min(c), a.max(b).max(c))
            })
            .collect();
        let (mut order, mut maxima): (Vec<u64>, Vec<f32>) = rayon::join(
            || {
                extents
                    .par_iter()
                    .enumerate()
                    .map(|(index, &(min, _))| {
                        (u64::from(total_order_key(min)) << 32) | index as u64
                    })
                    .collect()
            },
            || extents.par_iter().map(|&(_, max)| max).collect(),
        );
        rayon::join(
            || order.par_sort_unstable(),
            || maxima.par_sort_unstable_by(f32::total_cmp),
        );
        let active = (0..order.len())
            .into_par_iter()
            .map(|position| {
                let min = extents[(order[position] & 0xffff_ffff) as usize].0;
                (position - maxima.partition_point(|&max| max < min)) as u64
            })
            .collect();
        (order, extents, active)
    }

    #[cfg(feature = "gpu-core")]
    #[test]
    fn embedding_sweep_matches_the_sorted_order_reference() {
        let sphere = crate::primitives::deformed_sphere(1.0, 192, 128).unwrap();
        // Signed zeros and repeated extents in the x-intervals.
        let mut vertices = sphere.vertices().to_vec();
        for vertex in vertices.iter_mut().step_by(7) {
            vertex[0] = if vertex[0] < 0.0 { -0.0 } else { 0.0 };
        }
        let mesh = Mesh::new(vertices, sphere.triangles().to_vec()).unwrap();
        for mesh in [&sphere, &mesh] {
            let sweep = EmbeddingSweep::new(mesh);
            let (order, extents, active) = reference_sweep(mesh);
            assert_eq!(sweep.order(), order);
            assert_eq!(sweep.extents, extents);
            let sizes: Vec<u64> = sweep.active_sizes.iter().map(|&s| u64::from(s)).collect();
            assert_eq!(sizes, active);
            assert_eq!(sweep.total_tests, active.iter().sum::<u64>());
            for limit in [0, 1000, 123_456, sweep.total_tests as usize / 2, usize::MAX] {
                let limits = OffsetResourceLimits {
                    maximum_candidate_pair_tests: limit,
                    ..OffsetResourceLimits::default()
                };
                // The reference cutoff: min.x of the failing position.
                let mut tests = 0u64;
                let expected = active.iter().enumerate().find_map(|(position, &size)| {
                    tests += size;
                    (tests > limit as u64)
                        .then(|| extents[(order[position] & 0xffff_ffff) as usize].0)
                });
                let cutoff = sweep.pair_cutoff(limits);
                assert_eq!(cutoff.map(f32::to_bits), expected.map(f32::to_bits), "{limit}");
            }
        }
    }

    /// Timing of the summary against the reference (manual: `--ignored`).
    #[cfg(feature = "gpu-core")]
    #[test]
    #[ignore]
    fn embedding_sweep_timing() {
        let mesh = crate::primitives::deformed_sphere(1.0, 1152, 1152).unwrap();
        for round in 0..5 {
            let start = std::time::Instant::now();
            let sweep = EmbeddingSweep::new(&mesh);
            let new = start.elapsed();
            let start = std::time::Instant::now();
            let reference = reference_sweep(&mesh);
            let old = start.elapsed();
            assert_eq!(sweep.total_tests, reference.2.iter().sum::<u64>());
            eprintln!("round {round}: summary {new:?}, reference {old:?}");
        }
    }

    #[test]
    fn blocked_coordinate_topology_matches_serial_sum() {
        // Above the parallel threshold, with a degenerate triangle in the
        // second block.
        let sphere = crate::primitives::deformed_sphere(1.0, 192, 128).unwrap();
        let mut triangles = sphere.triangles().to_vec();
        triangles[20_000] = [5, 5, 6];
        let mesh = Mesh::new(sphere.vertices().to_vec(), triangles).unwrap();
        assert!(mesh.triangle_count() >= 1 << 15);
        let mut degenerate = 0;
        let mut volume = 0.0_f64;
        for &[a, b, c] in mesh.triangles() {
            degenerate += usize::from(triangle_is_degenerate(&mesh, [a, b, c]));
            volume += triangle_volume_term(&mesh, a, b, c);
        }
        let (blocked_degenerate, blocked_volume) = coordinate_topology(&mesh);
        assert_eq!(blocked_degenerate, degenerate);
        assert!(degenerate >= 1);
        assert_eq!(blocked_volume.to_bits(), volume.to_bits());
    }

    #[test]
    fn blocked_surface_vertices_match_serial_offset() {
        let mesh = crate::primitives::deformed_sphere(1.0, 256, 160).unwrap();
        assert!(mesh.vertex_count() >= 1 << 15);
        let prepared = PreparedMeshOffset::new(&mesh, MeshOffsetOptions::default()).unwrap();
        // The positions a sink receives (each vertex exactly once).
        let streamed = |distance: f64| {
            let seen = std::sync::Mutex::new(vec![None; mesh.vertex_count()]);
            let sink = |first: usize, block: &[[f32; 3]]| {
                let mut seen = seen.lock().unwrap();
                for (offset, &position) in block.iter().enumerate() {
                    assert!(seen[first + offset].replace(position).is_none());
                }
            };
            let result = prepared.surface_vertices(distance, Some(&sink));
            (result, seen.into_inner().unwrap())
        };
        for distance in [0.0, 0.01, -0.3] {
            let (vertices, moved) = prepared.surface_vertices(distance, None).unwrap();
            let (with_sink, seen) = streamed(distance);
            let (with_sink, sink_moved) = with_sink.unwrap();
            assert_eq!(sink_moved, moved);
            assert!(vertices.iter().zip(&with_sink).all(|(&a, &b)| position_bits_equal(a, b)));
            assert!(
                vertices
                    .iter()
                    .zip(&seen)
                    .all(|(&a, b)| b.is_some_and(|b| position_bits_equal(a, b)))
            );
            let mut expected_moved = 0;
            for (index, (&source, normal)) in
                mesh.vertices().iter().zip(&prepared.prepared.normals).enumerate()
            {
                let expected = if distance == 0.0 || normal.length_squared() == 0.0 {
                    source
                } else {
                    let position = DVec3::new(
                        f64::from(source[0]),
                        f64::from(source[1]),
                        f64::from(source[2]),
                    ) + *normal * distance;
                    convert_position(position, index as u32).unwrap()
                };
                expected_moved += usize::from(!position_bits_equal(source, expected));
                assert!(position_bits_equal(vertices[index], expected));
            }
            assert_eq!(moved, expected_moved);
        }
        // Overflow: the lowest overflowing vertex, as in a serial pass, also
        // when only vertices far into the mesh overflow.
        for distance in [1.0e300, -1.0e300, 3.45e38, -3.45e38] {
            let expected = mesh
                .vertices()
                .iter()
                .zip(&prepared.prepared.normals)
                .enumerate()
                .find_map(|(index, (&source, normal))| {
                    if normal.length_squared() == 0.0 {
                        return None;
                    }
                    convert_position(source_position(source) + *normal * distance, index as u32)
                        .err()
                });
            if distance.abs() > 1.0e300 * 0.5 {
                assert!(expected.is_some(), "{distance}");
            }
            let (with_sink, _) = streamed(distance);
            assert_eq!(
                format!("{:?}", with_sink.map(|(_, moved)| moved)),
                format!("{:?}", prepared.surface_vertices(distance, None).map(|(_, moved)| moved)),
            );
            match (prepared.surface_vertices(distance, None), expected) {
                (Err(error), Some(expected)) => {
                    assert_eq!(format!("{error:?}"), format!("{expected:?}"), "{distance}")
                }
                (Ok(_), None) => {}
                (actual, expected) => {
                    panic!("{distance}: {:?} vs {expected:?}", actual.map(|(_, moved)| moved))
                }
            }
        }
        // The surface mesh equals the publicly constructed one.
        let (output, moved) = prepared.surface_mesh(0.01).unwrap();
        let (vertices, expected_moved) = prepared.surface_vertices(0.01, None).unwrap();
        assert_eq!(moved, expected_moved);
        let public = Mesh::new(vertices, mesh.triangles().to_vec()).unwrap();
        assert_eq!(output, public);
        assert_eq!(output.fingerprint(), public.fingerprint());
    }

    #[test]
    fn constructed_output_incidence_matches_fresh_public_analysis() {
        let mut sources = Vec::new();
        for scale in [0.01_f32, 1.0, 1e15] {
            let mut vertices = vec![[0.0, 0.0, 0.0], [scale, 0.0, 0.0],
                [scale, scale, scale * 0.125], [0.0, scale, 0.0]];
            // Unreferenced vertices stay present in both layers, including
            // coincident coordinates; they must not become "referenced".
            vertices.push(vertices[0]);
            sources.push(Mesh::new(vertices, vec![[0,1,2], [0,2,3]]).unwrap());
        }
        sources.push(Mesh::new(vec![[0.0,0.0,0.0], [1.0,0.0,0.0],
            [0.0,1.0,0.0]], vec![[0,1,2], [0,1,2], [0,0,0]]).unwrap());
        for source in sources {
            for seams in [BoundaryWallSeamPolicy::ShareLayerVertices,
                BoundaryWallSeamPolicy::DuplicateBoundaryVertices] {
                let prepared = PreparedMeshOffset::new(&source, MeshOffsetOptions {
                    boundary_wall_seams: seams,
                    intersections: OffsetIntersectionPolicy::Unchecked,
                    ambiguous_normals: AmbiguousOffsetNormalPolicy::KeepVertex,
                    topology: OffsetTopologyPolicy {
                        open_boundaries: OffsetTopologyHandling::Preserve,
                        non_manifold_edges: OffsetTopologyHandling::Preserve,
                        orientation_conflicts: OffsetTopologyHandling::Preserve,
                        degenerate_triangles: OffsetTopologyHandling::Preserve,
                        duplicate_facets: OffsetTopologyHandling::Preserve,
                        disconnected_vertex_fans: OffsetTopologyHandling::Preserve,
                        unreferenced_vertices: OffsetTopologyHandling::Preserve,
                    },
                    ..MeshOffsetOptions::default()
                }).unwrap();
                let mut operations = vec![OffsetOperation::Surface { distance: 0.0 },
                    OffsetOperation::Surface { distance: -0.125 }];
                if source.triangle_count() == 2 {
                    for thickness in [0.125, f64::from(f32::from_bits(1))] {
                        for placement in [ShellPlacement::Centered,
                            ShellPlacement::Positive, ShellPlacement::Negative] {
                            operations.push(OffsetOperation::ThickenOpenSheets { thickness, placement });
                        }
                    }
                }
                for operation in operations {
                    let result = prepared.apply(operation).unwrap();
                    let expected = result.mesh.topology_report();
                    assert_eq!(result.report.topology_after, expected);
                    assert_eq!(result.report.topology_after.signed_volume.to_bits(),
                        expected.signed_volume.to_bits());
                }
            }
        }
    }

    #[test]
    fn reused_edge_incidence_matches_public_topology_report_bitwise() {
        let mut state = 0x0452_f96a_9016_4b81_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as u32
        };
        for scale in [f32::from_bits(1), 1.0, f32::MAX / 32.0] {
            for _ in 0..32 {
                let vertices = (0..17)
                    .map(|_| std::array::from_fn(|_| (next() % 9) as f32 * scale))
                    .collect();
                let triangles = (0..64)
                    .map(|_| std::array::from_fn(|_| next() % 16))
                    .collect();
                let mesh = Mesh::new(vertices, triangles).unwrap();
                let prepared = prepare_topology(&mesh, OffsetResourceLimits::default()).unwrap();
                let expected = mesh.topology_report();
                assert_eq!(prepared.input.topology, expected);
                assert_eq!(prepared.input.topology.signed_volume.to_bits(),
                    expected.signed_volume.to_bits());
            }
        }
        for triangles in [vec![[0,0,0]], vec![[0,1,0]],
            vec![[0,1,2], [0,1,2]], vec![[0,1,2], [2,1,0]]] {
            let mesh = Mesh::new(vec![[0.0, -0.0, 0.0], [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], triangles).unwrap();
            let prepared = prepare_topology(&mesh, OffsetResourceLimits::default()).unwrap();
            let expected = mesh.topology_report();
            assert_eq!(prepared.input.topology, expected);
            assert_eq!(prepared.input.topology.signed_volume.to_bits(),
                expected.signed_volume.to_bits());
        }
    }

    #[test]
    fn zero_count_preflights_fail_without_subtraction_underflow() {
        let limits = OffsetResourceLimits::default();
        assert!(matches!(
            preflight_input_counts(0, 1, limits),
            Err(OffsetError::EmptyMesh { stage: "input" })
        ));
        assert!(matches!(
            preflight_input_counts(1, 0, limits),
            Err(OffsetError::EmptyMesh { stage: "input" })
        ));
        assert!(matches!(
            preflight_output(0, 1, limits),
            Err(OffsetError::EmptyMesh { stage: "output" })
        ));
        assert!(matches!(
            preflight_output(1, 0, limits),
            Err(OffsetError::EmptyMesh { stage: "output" })
        ));
    }
}
