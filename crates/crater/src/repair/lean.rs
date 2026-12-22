// Lean exact repair: exact cleanup, then the boundary of the result.

use super::{
    BoundaryAnalysis, EdgeEvent, RepairError, RepairResourceLimits, boundary_uses_sorted, limit,
    trace_boundary_uses,
};
use crate::{
    DegenerateFacePolicy, DuplicateFacePolicy, Mesh, MeshCleanupOptions, VertexWeld,
    WeldAttributePolicy,
};

/// Options of [`lean_repair_mesh`]: an exact [`crate::cleanup_mesh_geometry`]
/// followed by the boundary edges and loops of the cleaned mesh. There is no
/// stitching, hole filling, provenance or report.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LeanRepairOptions {
    pub cleanup: MeshCleanupOptions,
    pub limits: RepairResourceLimits,
}

impl LeanRepairOptions {
    /// The steps of Trueform's `cleaned` + `boundary_paths` repair: exact
    /// position weld (channels of the lowest source vertex), removal of
    /// facets with a repeated welded index (and exact zero-area facets),
    /// removal of any-winding duplicate facets keeping the first, compaction
    /// of unreferenced vertices, then the boundary edges and boundary loops
    /// of the cleaned mesh.
    pub fn trueform_equivalent() -> Self {
        Self {
            cleanup: MeshCleanupOptions {
                weld: VertexWeld::Exact,
                weld_attributes: WeldAttributePolicy::KeepRepresentative,
                degenerate_faces: DegenerateFacePolicy::Remove { minimum_area: 0.0 },
                duplicate_faces: DuplicateFacePolicy::AnyWinding,
                compact_unreferenced_vertices: true,
            },
            limits: RepairResourceLimits::default(),
        }
    }
}

impl Default for LeanRepairOptions {
    fn default() -> Self {
        Self::trueform_equivalent()
    }
}

/// Result of [`lean_repair_mesh`].
#[derive(Clone, Debug, PartialEq)]
pub struct LeanRepairResult {
    /// The cleaned mesh ([`crate::cleanup_mesh_geometry`]).
    pub mesh: Mesh,
    /// Edges of the cleaned mesh used by exactly one triangle.
    pub boundary_edges: usize,
    /// Closed boundary loops (vertex cycles of the cleaned mesh, in the
    /// deterministic order of the repair diagnosis).
    pub boundary_loops: Vec<Vec<u32>>,
    /// Boundary trails that do not close (at non-manifold boundary vertices).
    pub open_boundary_trails: usize,
}

/// Exact cleanup plus boundary analysis, the like-for-like counterpart of
/// cleaning and boundary-path libraries: see [`LeanRepairOptions`].
pub fn lean_repair_mesh(
    mesh: &Mesh,
    options: LeanRepairOptions,
) -> Result<LeanRepairResult, RepairError> {
    lean_limits(mesh, options.limits)?;
    let cleaned =
        crate::cleanup_mesh_geometry(mesh, options.cleanup).map_err(cleanup_error)?;
    let uses = boundary_uses_sorted(cleaned.triangles())?;
    lean_result(cleaned, uses, options.limits)
}

pub(crate) fn lean_limits(mesh: &Mesh, limits: RepairResourceLimits) -> Result<(), RepairError> {
    limit("vertices", mesh.vertex_count(), limits.max_vertices)?;
    limit("triangles", mesh.triangle_count(), limits.max_triangles)
}

pub(crate) fn cleanup_error(error: crate::Error) -> RepairError {
    RepairError::InvalidOutput(error.to_string())
}

/// The result from the cleaned mesh and its boundary uses (edges with one
/// use), after the boundary-edge limit.
pub(crate) fn lean_result(
    mesh: Mesh,
    uses: Vec<EdgeEvent>,
    limits: RepairResourceLimits,
) -> Result<LeanRepairResult, RepairError> {
    let boundary_edges = uses.len();
    limit("boundary edges", boundary_edges, limits.max_boundary_edges)?;
    let BoundaryAnalysis { loops, open_trails } = trace_boundary_uses(uses)?;
    Ok(LeanRepairResult {
        mesh,
        boundary_edges,
        boundary_loops: loops.into_iter().map(|boundary| boundary.vertices).collect(),
        open_boundary_trails: open_trails,
    })
}
