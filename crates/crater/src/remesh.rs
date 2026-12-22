//! Deterministic, topology-explicit isotropic triangle remeshing.
//!
//! Remeshing is intentionally not a repair operation. Boundary, feature,
//! material-seam, non-manifold, and orientation-conflict loci are classified
//! before every mutation stage. The selected policies either preserve those
//! loci as barriers, explicitly allow the geometrically well-defined subset of
//! operations, or reject the input. No facet is silently reoriented, welded,
//! or manifoldized.
//!
//! The mutation guards are local certificates: they protect affected links,
//! facet orientation, and classified topology loci. They are not a global
//! self-intersection, Hausdorff-distance, aspect-ratio, or convergence
//! certificate for the complete output.
//! Diagonal-flip fidelity additionally uses a sampled local source-distance
//! heuristic, not a continuous surface-distance certificate.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use glam::Vec3;

use crate::topology::triangle_unit_normal_coordinates;
use crate::{Error, Mesh, MeshAttributes, Result, TopologyReport};

const MAX_REMESH_ITERATIONS: u32 = 1_024;
const U32_INDEX_DOMAIN_COUNT: u64 = u32::MAX as u64 + 1;

/// Treatment of ordinary one-manifold boundary polylines.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RemeshBoundaryPolicy {
    /// Split long boundary edges, but never collapse them, flip them, or move
    /// their vertices. Splitting inserts a point on the same source surface.
    #[default]
    Preserve,
    /// Permit boundary-edge collapse and projected boundary relaxation.
    /// Interior edges touching a boundary vertex remain protected.
    /// Duplicated-index seam sides are separate topological boundaries and
    /// may therefore evolve independently; use [`Self::Preserve`] when such a
    /// seam must remain locked.
    Remesh,
    /// Reject every open input before producing output.
    Reject,
}

/// Treatment of geometric creases detected from adjacent face normals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RemeshFeaturePolicy {
    /// Split long crease edges, while protecting their incident vertices from
    /// collapse, flip, and relaxation.
    #[default]
    Preserve,
    /// Treat detected creases like ordinary interior geometry.
    Ignore,
    /// Reject an input containing a crease at or above the configured angle.
    Reject,
}

/// Treatment of edges separating unequal per-triangle material IDs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RemeshMaterialPolicy {
    /// Split material boundaries but otherwise retain them as immutable
    /// barriers. This avoids inventing a material for a flipped region.
    #[default]
    Preserve,
    /// Reject any input containing an edge-adjacent material transition.
    Reject,
}

/// Treatment of non-manifold edges and disconnected vertex fans.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RemeshNonManifoldPolicy {
    /// Preserve the locus as a barrier. Long non-manifold edges may be split
    /// across every incident facet using one shared midpoint, retaining their
    /// exact incidence rather than healing them.
    #[default]
    Preserve,
    /// Reject edge- or vertex-non-manifold input.
    Reject,
}

/// Treatment of pairs of facets using a two-incident edge in the same
/// direction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RemeshOrientationPolicy {
    /// Retain conflicts as protected barriers and reject every local operation
    /// that would invert a nondegenerate source facet.
    #[default]
    Preserve,
    /// Reject an input containing any directed-edge orientation conflict.
    RejectConflicts,
}

/// Fidelity policy for diagonal flips during isotropic remeshing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RemeshFlipSurfacePolicy {
    /// Reject flips that increase sampled deviation from immutable source
    /// ancestry. This is a local heuristic, not a Hausdorff certificate.
    #[default]
    PreserveSampled,
    /// Permit the historical valence/normal/topology-guarded curved flips.
    /// Vertex projection does not imply preservation of triangle interiors.
    Unrestricted,
}

/// Controls deterministic split/collapse/flip/relax remeshing cycles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IsotropicRemeshOptions {
    /// Desired edge length in mesh coordinate units.
    pub target_edge_length: f32,
    /// Number of complete split/collapse/flip/relax cycles.
    ///
    /// The implementation rejects values above 1,024, but that cap is not an
    /// output-size or memory budget. Topology growth still depends on the
    /// input and target length, and callers should impose their own resource
    /// limits for untrusted workloads.
    pub iterations: u32,
    /// Edges longer than `target_edge_length * split_threshold` are split.
    pub split_threshold: f32,
    /// Edges shorter than `target_edge_length * collapse_threshold` are
    /// considered for topology-safe collapse.
    pub collapse_threshold: f32,
    /// Fraction of the projected Laplacian proposal applied per cycle.
    pub relaxation: f32,
    /// Minimum dot product between an affected facet's old and proposed unit
    /// normals. `0` forbids flips of 90 degrees or more.
    pub minimum_normal_cosine: f32,
    /// Interior edges with face-normal angle at least this many radians are
    /// feature edges. Must be in `0..=PI`.
    pub feature_angle_radians: f32,
    pub boundary: RemeshBoundaryPolicy,
    pub features: RemeshFeaturePolicy,
    pub materials: RemeshMaterialPolicy,
    pub non_manifold: RemeshNonManifoldPolicy,
    pub orientation: RemeshOrientationPolicy,
    /// Immutable-source fidelity heuristic applied in addition to flip
    /// topology, normal-orientation, material and valence guards.
    pub flip_surface: RemeshFlipSurfacePolicy,
}

/// Caller-defined constraints for topology-preserving isotropic remeshing.
///
/// Both slices are borrowed for the duration of the call. An empty slice
/// disables that constraint class; a nonempty slice must contain exactly one
/// entry per input vertex or triangle, respectively.
///
/// Protected input vertices retain their exact position and cannot be removed
/// or have their incident diagonal flipped. Splitting an incident edge is
/// still permitted because it neither moves nor removes the protected vertex.
/// Face-region labels are semantic rather than output attributes: edges whose
/// incident faces have unequal labels are preserved as barriers, including on
/// open and non-manifold inputs. Generated facets retain the region ancestry
/// of their source facets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IsotropicRemeshConstraints<'a> {
    /// One protection bit per input vertex, or an empty slice.
    pub protected_vertices: &'a [bool],
    /// One caller-defined region ID per input triangle, or an empty slice.
    pub face_regions: &'a [u32],
    /// Maximum logical workspace used to propagate active protection and
    /// region metadata through live mutation snapshots.
    ///
    /// Immutable caller slices, geometric/topological workspace already used
    /// by unconstrained remeshing, and the returned mesh are excluded. The
    /// implementation checks growth before allocating generated constrained
    /// vertices or facets.
    pub max_workspace_bytes: usize,
}

impl Default for IsotropicRemeshConstraints<'_> {
    fn default() -> Self {
        Self {
            protected_vertices: &[],
            face_regions: &[],
            #[cfg(target_pointer_width = "32")]
            max_workspace_bytes: 512 * 1024 * 1024,
            #[cfg(not(target_pointer_width = "32"))]
            max_workspace_bytes: 4 * 1024 * 1024 * 1024,
        }
    }
}

/// Audit summary for caller-defined remeshing constraints.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RemeshConstraintSummary {
    pub protected_source_vertices: usize,
    pub initial_region_boundary_edges: usize,
    /// Maximum conservative logical constraint workspace observed during the
    /// call. This is zero when both constraint slices are empty.
    pub peak_workspace_bytes: usize,
}

impl Default for IsotropicRemeshOptions {
    fn default() -> Self {
        Self {
            target_edge_length: 1.0,
            iterations: 5,
            split_threshold: 4.0 / 3.0,
            collapse_threshold: 4.0 / 5.0,
            relaxation: 0.2,
            minimum_normal_cosine: 0.0,
            feature_angle_radians: std::f32::consts::FRAC_PI_6,
            boundary: RemeshBoundaryPolicy::Preserve,
            features: RemeshFeaturePolicy::Preserve,
            materials: RemeshMaterialPolicy::Preserve,
            non_manifold: RemeshNonManifoldPolicy::Preserve,
            orientation: RemeshOrientationPolicy::Preserve,
            flip_surface: RemeshFlipSurfacePolicy::PreserveSampled,
        }
    }
}

/// One weighted source vertex contributing to an output vertex.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RemeshVertexContribution {
    pub source_vertex: u32,
    pub weight: f32,
}

/// Exact linear source provenance for one final output vertex.
#[derive(Clone, Debug, PartialEq)]
pub struct RemeshVertexProvenance {
    pub output_vertex: u32,
    /// Source weights reconstructing the output position.
    pub contributions: Vec<RemeshVertexContribution>,
}

/// Source facets contributing to a final output facet.
///
/// Splits retain one source. An edge flip takes the sorted union of the two
/// participating facets' ancestry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemeshTriangleProvenance {
    pub output_triangle: u32,
    pub source_triangles: Vec<u32>,
}

/// Counts of deterministic candidate rejections during one cycle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RemeshRejectionCounts {
    pub protected_vertex: usize,
    pub protected_region: usize,
    pub protected_boundary: usize,
    pub protected_feature: usize,
    pub protected_material: usize,
    pub protected_non_manifold: usize,
    pub protected_orientation: usize,
    pub invalid_link: usize,
    pub geometric_inversion: usize,
    /// Flips rejected by a sampled immutable-source fidelity check. This is
    /// not a complete Hausdorff-distance or self-intersection certificate.
    pub flip_surface_deviation: usize,
    pub existing_flip_diagonal: usize,
    pub no_quality_improvement: usize,
    pub independent_set_conflict: usize,
    pub split_hysteresis: usize,
    pub topology_contract: usize,
}

impl RemeshRejectionCounts {
    fn add(&mut self, other: Self) {
        self.protected_vertex += other.protected_vertex;
        self.protected_region += other.protected_region;
        self.protected_boundary += other.protected_boundary;
        self.protected_feature += other.protected_feature;
        self.protected_material += other.protected_material;
        self.protected_non_manifold += other.protected_non_manifold;
        self.protected_orientation += other.protected_orientation;
        self.invalid_link += other.invalid_link;
        self.geometric_inversion += other.geometric_inversion;
        self.flip_surface_deviation += other.flip_surface_deviation;
        self.existing_flip_diagonal += other.existing_flip_diagonal;
        self.no_quality_improvement += other.no_quality_improvement;
        self.independent_set_conflict += other.independent_set_conflict;
        self.split_hysteresis += other.split_hysteresis;
        self.topology_contract += other.topology_contract;
    }
}

/// Per-cycle operation and quality diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct RemeshIterationReport {
    pub iteration: u32,
    pub split_edges: usize,
    pub collapsed_edges: usize,
    pub flipped_edges: usize,
    pub relaxed_vertices: usize,
    pub minimum_edge_length_before: f32,
    pub maximum_edge_length_before: f32,
    pub minimum_edge_length_after: f32,
    pub maximum_edge_length_after: f32,
    pub rejections: RemeshRejectionCounts,
}

/// Complete audit record for [`isotropic_remesh`].
#[derive(Clone, Debug, PartialEq)]
pub struct IsotropicRemeshReport {
    pub options: IsotropicRemeshOptions,
    pub topology_before: TopologyReport,
    pub topology_after: TopologyReport,
    pub iterations: Vec<RemeshIterationReport>,
    pub vertex_provenance: Vec<RemeshVertexProvenance>,
    pub triangle_provenance: Vec<RemeshTriangleProvenance>,
    /// Final output triangle indices for every source triangle. Edge flips can
    /// make one output facet appear in more than one source list.
    pub source_triangle_outputs: Vec<Vec<u32>>,
    pub constraints: RemeshConstraintSummary,
    pub initial_boundary_edges: usize,
    pub initial_feature_edges: usize,
    pub initial_material_boundary_edges: usize,
    pub initial_non_manifold_edges: usize,
    pub initial_non_manifold_vertices: usize,
    pub initial_orientation_conflicts: usize,
}

/// Mesh and provenance returned by [`isotropic_remesh`].
#[derive(Clone, Debug)]
pub struct IsotropicRemeshResult {
    pub mesh: Mesh,
    pub report: IsotropicRemeshReport,
}

impl Mesh {
    /// Runs topology-explicit isotropic remeshing on this immutable mesh.
    pub fn isotropically_remeshed(
        &self,
        options: IsotropicRemeshOptions,
    ) -> Result<IsotropicRemeshResult> {
        isotropic_remesh(self, options)
    }

    /// Runs isotropic remeshing with caller-defined protected vertices and
    /// semantic face regions.
    pub fn isotropically_remeshed_with_constraints(
        &self,
        options: IsotropicRemeshOptions,
        constraints: IsotropicRemeshConstraints<'_>,
    ) -> Result<IsotropicRemeshResult> {
        isotropic_remesh_with_constraints(self, options, constraints)
    }
}

/// Runs deterministic split, collapse, flip, and projected-relaxation cycles.
///
/// Every moved vertex is projected onto the immutable input triangle surface.
/// Its final source barycentric coordinates are also used to interpolate every
/// present vertex channel. Normal and tangent directions are normalized, UVs
/// and colors remain linear, and material IDs follow facet provenance.
pub fn isotropic_remesh(
    mesh: &Mesh,
    options: IsotropicRemeshOptions,
) -> Result<IsotropicRemeshResult> {
    // Preserve the historical entry point exactly: with no caller metadata,
    // logical constraint workspace is zero regardless of the nominal limit.
    isotropic_remesh_with_constraints(mesh, options, IsotropicRemeshConstraints::default())
}

/// Runs deterministic isotropic remeshing with caller-defined constraints.
pub fn isotropic_remesh_with_constraints(
    mesh: &Mesh,
    options: IsotropicRemeshOptions,
    constraints: IsotropicRemeshConstraints<'_>,
) -> Result<IsotropicRemeshResult> {
    remesh_impl(
        mesh,
        options,
        constraints,
        #[cfg(target_arch = "wasm32")]
        None,
    )
}

#[cfg(target_arch = "wasm32")]
impl Mesh {
    /// Prepare all but the final simultaneous rollback for the viewer.
    /// The pre-relaxation output takes the ordinary validation path. Moving
    /// vertices cannot change incidence. The GPU may only select triples
    /// passing the same relative-area and winding predicates as the CPU.
    #[doc(hidden)]
    pub fn preview_remesh_plan(&self, options: IsotropicRemeshOptions) -> Result<Vec<u32>> {
        let mut plan = Vec::new();
        remesh_impl(self, options, IsotropicRemeshConstraints::default(), Some(&mut plan))?;
        Ok(plan)
    }
}

fn remesh_impl(
    mesh: &Mesh,
    options: IsotropicRemeshOptions,
    constraints: IsotropicRemeshConstraints<'_>,
    #[cfg(target_arch = "wasm32")] mut preview: Option<&mut Vec<u32>>,
) -> Result<IsotropicRemeshResult> {
    validate_options(options)?;
    validate_constraints(mesh, constraints)?;
    ensure_index_domain("input vertices", mesh.vertex_count())?;
    ensure_index_domain("input triangles", mesh.triangle_count())?;
    let topology_before = mesh.topology_report();
    if topology_before.degenerate_triangles != 0 {
        return Err(Error::InvalidOutput(format!(
            "isotropic remeshing refuses {} degenerate input triangles",
            topology_before.degenerate_triangles
        )));
    }

    let mut constraint_runtime = ConstraintRuntime::new(mesh, constraints)?;
    let mut work = WorkMesh::from_mesh(
        mesh,
        constraints,
        constraint_runtime.protected_active,
        constraint_runtime.regions_active,
    )?;
    constraint_runtime.check(work.vertices.len(), work.triangles.len())?;
    let mut topology = WorkTopology::build(&work, options.feature_angle_radians)?;
    let initial_summary = InitialSummary::from_topology(&topology);
    validate_input_policies(initial_summary, options)?;
    let source_projector = SourceProjector::new(mesh, &topology.edges)?;
    let contract = TopologyContract::from_topology(&topology);
    let mut iteration_reports = Vec::new();
    iteration_reports
        .try_reserve_exact(options.iterations as usize)
        .map_err(|_| Error::InvalidOutput("remesh iteration-report allocation failed".into()))?;

    for iteration in 0..options.iterations {
        let (minimum_edge_length_before, maximum_edge_length_before) = topology.edge_range(&work);
        let split = split_long_edges(
            &mut work,
            &topology,
            &source_projector,
            options,
            &mut constraint_runtime,
        )?;

        if split.edge_count != 0 {
            topology = WorkTopology::build(&work, options.feature_angle_radians)?;
        }

        let mut rejections = RemeshRejectionCounts::default();
        rejections.geometric_inversion += split.geometric_rejections;
        let (collapsed_edges, collapse_rejections) = collapse_short_edges(
            &mut work,
            &mut topology,
            &source_projector,
            options,
            contract,
            &split.generated_vertices,
            &mut constraint_runtime,
        )?;
        rejections.add(collapse_rejections);

        let (flipped_edges, flip_rejections) = flip_edges(
            &mut work,
            &mut topology,
            &source_projector,
            options,
            contract,
            &mut constraint_runtime,
        )?;
        rejections.add(flip_rejections);

        let (relaxed_vertices, relax_rejections) = relax_vertices(
            &mut work,
            &topology,
            &source_projector,
            options,
            &mut constraint_runtime,
            #[cfg(target_arch = "wasm32")]
            if iteration + 1 == options.iterations { preview.take() } else { None },
        )?;
        rejections.add(relax_rejections);

        if relaxed_vertices != 0 {
            topology = WorkTopology::build(&work, options.feature_angle_radians)?;
        }
        contract.validate(&topology, options)?;
        let (minimum_edge_length_after, maximum_edge_length_after) = topology.edge_range(&work);
        iteration_reports.push(RemeshIterationReport {
            iteration,
            split_edges: split.edge_count,
            collapsed_edges,
            flipped_edges,
            relaxed_vertices,
            minimum_edge_length_before,
            maximum_edge_length_before,
            minimum_edge_length_after,
            maximum_edge_length_after,
            rejections,
        });
    }

    drop(topology);
    let (output, vertex_provenance, triangle_provenance, source_triangle_outputs) =
        work.finish(mesh)?;
    validate_constraint_output(
        mesh,
        &output,
        &vertex_provenance,
        &triangle_provenance,
        constraints,
        constraint_runtime.protected_active,
        constraint_runtime.regions_active,
    )?;
    let topology_after = output.topology_report();
    validate_final_topology(&topology_before, &topology_after, options)?;

    Ok(IsotropicRemeshResult {
        mesh: output,
        report: IsotropicRemeshReport {
            options,
            topology_before,
            topology_after,
            iterations: iteration_reports,
            vertex_provenance,
            triangle_provenance,
            source_triangle_outputs,
            constraints: RemeshConstraintSummary {
                protected_source_vertices: constraint_runtime.protected_source_vertices,
                initial_region_boundary_edges: initial_summary.region_boundary_edges,
                peak_workspace_bytes: constraint_runtime.peak_workspace_bytes,
            },
            initial_boundary_edges: initial_summary.boundary_edges,
            initial_feature_edges: initial_summary.feature_edges,
            initial_material_boundary_edges: initial_summary.material_boundary_edges,
            initial_non_manifold_edges: initial_summary.non_manifold_edges,
            initial_non_manifold_vertices: initial_summary.non_manifold_vertices,
            initial_orientation_conflicts: initial_summary.orientation_conflicts,
        },
    })
}

fn validate_constraint_output(
    source: &Mesh,
    output: &Mesh,
    vertex_provenance: &[RemeshVertexProvenance],
    triangle_provenance: &[RemeshTriangleProvenance],
    constraints: IsotropicRemeshConstraints<'_>,
    protected_active: bool,
    regions_active: bool,
) -> Result<()> {
    if protected_active {
        let mut found = Vec::new();
        found
            .try_reserve_exact(source.vertex_count())
            .map_err(|_| {
                Error::InvalidOutput("remesh protected-vertex audit allocation failed".into())
            })?;
        found.resize(source.vertex_count(), false);
        for entry in vertex_provenance {
            let [contribution] = entry.contributions.as_slice() else {
                continue;
            };
            if contribution.weight == 1.0
                && constraints.protected_vertices[contribution.source_vertex as usize]
                && position_bits_equal(
                    output.vertices()[entry.output_vertex as usize],
                    source.vertices()[contribution.source_vertex as usize],
                )
            {
                found[contribution.source_vertex as usize] = true;
            }
        }
        if let Some(missing) = constraints
            .protected_vertices
            .iter()
            .enumerate()
            .find_map(|(vertex, &protected)| (protected && !found[vertex]).then_some(vertex))
        {
            return Err(Error::InvalidOutput(format!(
                "remeshing failed to preserve protected source vertex {missing}"
            )));
        }
    }

    if regions_active {
        for entry in triangle_provenance {
            let Some((&first, remaining)) = entry.source_triangles.split_first() else {
                return Err(Error::InvalidOutput(format!(
                    "remesh output triangle {} has no source-region ancestry",
                    entry.output_triangle
                )));
            };
            let expected = constraints.face_regions[first as usize];
            if remaining.iter().any(|&source_triangle| {
                constraints.face_regions[source_triangle as usize] != expected
            }) {
                return Err(Error::InvalidOutput(format!(
                    "remesh output triangle {} crosses protected face regions",
                    entry.output_triangle
                )));
            }
        }
    }
    Ok(())
}

fn position_bits_equal(left: [f32; 3], right: [f32; 3]) -> bool {
    left.into_iter()
        .zip(right)
        .all(|(left, right)| left.to_bits() == right.to_bits())
}

fn validate_options(options: IsotropicRemeshOptions) -> Result<()> {
    if !options.target_edge_length.is_finite() || options.target_edge_length <= 0.0 {
        return Err(Error::InvalidOutput(format!(
            "remesh target edge length must be finite and positive, got {}",
            options.target_edge_length
        )));
    }
    if options.iterations > MAX_REMESH_ITERATIONS {
        return Err(Error::InvalidOutput(format!(
            "remesh iterations {} exceed the supported maximum {MAX_REMESH_ITERATIONS}",
            options.iterations
        )));
    }
    if !options.split_threshold.is_finite() || options.split_threshold <= 1.0 {
        return Err(Error::InvalidOutput(format!(
            "remesh split threshold must be finite and greater than one, got {}",
            options.split_threshold
        )));
    }
    if !options.collapse_threshold.is_finite()
        || options.collapse_threshold <= 0.0
        || options.collapse_threshold >= 1.0
        || options.collapse_threshold >= options.split_threshold
    {
        return Err(Error::InvalidOutput(format!(
            "remesh collapse threshold must be finite, positive, below one, and below the split threshold, got {}",
            options.collapse_threshold
        )));
    }
    if !options.relaxation.is_finite() || !(0.0..=1.0).contains(&options.relaxation) {
        return Err(Error::InvalidOutput(format!(
            "remesh relaxation must be finite and in 0..=1, got {}",
            options.relaxation
        )));
    }
    if !options.minimum_normal_cosine.is_finite()
        || !(0.0..=1.0).contains(&options.minimum_normal_cosine)
    {
        return Err(Error::InvalidOutput(format!(
            "remesh minimum normal cosine must be finite and in 0..=1, got {}",
            options.minimum_normal_cosine
        )));
    }
    if !options.feature_angle_radians.is_finite()
        || !(0.0..=std::f32::consts::PI).contains(&options.feature_angle_radians)
    {
        return Err(Error::InvalidOutput(format!(
            "remesh feature angle must be finite and in 0..=PI, got {}",
            options.feature_angle_radians
        )));
    }
    Ok(())
}

fn validate_constraints(mesh: &Mesh, constraints: IsotropicRemeshConstraints<'_>) -> Result<()> {
    if !constraints.protected_vertices.is_empty()
        && constraints.protected_vertices.len() != mesh.vertex_count()
    {
        return Err(Error::InvalidOutput(format!(
            "remesh protected-vertex mask has length {}, expected 0 or {}",
            constraints.protected_vertices.len(),
            mesh.vertex_count()
        )));
    }
    if !constraints.face_regions.is_empty()
        && constraints.face_regions.len() != mesh.triangle_count()
    {
        return Err(Error::InvalidOutput(format!(
            "remesh face-region labels have length {}, expected 0 or {}",
            constraints.face_regions.len(),
            mesh.triangle_count()
        )));
    }
    Ok(())
}

struct ConstraintRuntime {
    protected_active: bool,
    regions_active: bool,
    limit: usize,
    peak_workspace_bytes: usize,
    protected_source_vertices: usize,
}

impl ConstraintRuntime {
    fn new(mesh: &Mesh, constraints: IsotropicRemeshConstraints<'_>) -> Result<Self> {
        let protected_source_vertices = constraints
            .protected_vertices
            .iter()
            .filter(|&&protected| protected)
            .count();
        let protected_active = protected_source_vertices != 0;
        let regions_active = constraints.face_regions.first().is_some_and(|first| {
            constraints
                .face_regions
                .iter()
                .skip(1)
                .any(|region| region != first)
        });
        let mut runtime = Self {
            protected_active,
            regions_active,
            limit: constraints.max_workspace_bytes,
            peak_workspace_bytes: 0,
            protected_source_vertices,
        };
        runtime.check(mesh.vertex_count(), mesh.triangle_count())?;
        Ok(runtime)
    }

    fn check(&mut self, vertices: usize, triangles: usize) -> Result<()> {
        // Work, mutation backup, and proposal/output storage can coexist. This
        // deliberately counts three live copies of every active constraint
        // label, while leaving the caller-owned input slices out of scope.
        let vertex_bytes = if self.protected_active {
            vertices.checked_mul(std::mem::size_of::<bool>())
        } else {
            Some(0)
        };
        let triangle_bytes = if self.regions_active {
            triangles.checked_mul(std::mem::size_of::<Option<u32>>())
        } else {
            Some(0)
        };
        let required = vertex_bytes
            .and_then(|vertices| {
                triangle_bytes.and_then(|triangles| vertices.checked_add(triangles))
            })
            .and_then(|bytes| bytes.checked_mul(3))
            .ok_or_else(|| {
                Error::InvalidOutput(
                    "remesh constraint workspace accounting overflowed usize".into(),
                )
            })?;
        if required > self.limit {
            return Err(Error::InvalidOutput(format!(
                "remesh constraint workspace requires {required} bytes, exceeding limit {}",
                self.limit
            )));
        }
        self.peak_workspace_bytes = self.peak_workspace_bytes.max(required);
        Ok(())
    }
}

fn ensure_index_domain(label: &'static str, count: usize) -> Result<()> {
    let count = u64::try_from(count).map_err(|_| {
        Error::InvalidOutput(format!(
            "{label} count cannot be represented for validation"
        ))
    })?;
    ensure_index_domain_u64(label, count)
}

fn ensure_index_domain_u64(label: &'static str, count: u64) -> Result<()> {
    if count > U32_INDEX_DOMAIN_COUNT {
        return Err(Error::InvalidOutput(format!(
            "{label} count {count} exceeds the complete u32 index domain {U32_INDEX_DOMAIN_COUNT}"
        )));
    }
    Ok(())
}

fn usize_to_u32(label: &'static str, value: usize) -> Result<u32> {
    u32::try_from(value).map_err(|_| {
        Error::InvalidOutput(format!(
            "{label} index {value} exceeds the u32 identifier domain"
        ))
    })
}

#[derive(Clone)]
struct WorkVertex {
    position: Vec3,
    provenance: Vec<RemeshVertexContribution>,
}

struct SourceProjector<'a> {
    mesh: &'a Mesh,
    boundary_edges_by_triangle: Vec<Vec<[u32; 2]>>,
}

impl<'a> SourceProjector<'a> {
    fn new(mesh: &'a Mesh, edges: &WorkEdges) -> Result<Self> {
        ensure_index_domain("source-projector triangles", mesh.triangle_count())?;
        let mut boundary_edges_by_triangle = vec![Vec::new(); mesh.triangle_count()];
        // Initial topology retains the source face IDs and canonical edge order.
        for edge in edges.values().filter(|edge| edge.boundary) {
            let triangle = edges.uses(edge)[0].triangle as usize;
            boundary_edges_by_triangle[triangle].push(edge.vertices);
        }
        Ok(Self {
            mesh,
            boundary_edges_by_triangle,
        })
    }

    fn project(
        &self,
        proposal: Vec3,
        source_triangles: &[u32],
        constrain_to_boundary: bool,
    ) -> Result<WorkVertex> {
        if source_triangles.is_empty() {
            return Err(Error::InvalidOutput(
                "remesh local projection has no source-triangle support".into(),
            ));
        }
        let provenance = if constrain_to_boundary {
            self.project_boundary(proposal, source_triangles)?
        } else {
            self.project_triangles(proposal, source_triangles)
        };
        let position = Vec3::from(weighted_array(self.mesh.vertices(), &provenance));
        Ok(WorkVertex {
            position,
            provenance,
        })
    }

    fn project_triangles(
        &self,
        proposal: Vec3,
        source_triangles: &[u32],
    ) -> Vec<RemeshVertexContribution> {
        let mut best = None::<(f64, u32, Vec3)>;
        for &source_triangle in source_triangles {
            let [a, b, c] = self.mesh.triangle_vertices(source_triangle);
            let barycentric = closest_source_barycentric(proposal, a, b, c);
            let position = affine_triangle_position([a, b, c], barycentric);
            let distance_squared = proposal.as_dvec3().distance_squared(position);
            let replace = best.is_none_or(|(best_distance, best_triangle, _)| {
                distance_squared < best_distance
                    || (distance_squared == best_distance && source_triangle < best_triangle)
            });
            if replace {
                best = Some((distance_squared, source_triangle, barycentric));
            }
        }
        let (_, triangle, barycentric) = best.expect("nonempty support has one candidate");
        let indices = self.mesh.triangles()[triangle as usize];
        consolidate_contributions([
            (indices[0], barycentric.x),
            (indices[1], barycentric.y),
            (indices[2], barycentric.z),
        ])
    }

    fn project_boundary(
        &self,
        proposal: Vec3,
        source_triangles: &[u32],
    ) -> Result<Vec<RemeshVertexContribution>> {
        let mut edges = source_triangles
            .iter()
            .flat_map(|&triangle| {
                self.boundary_edges_by_triangle[triangle as usize]
                    .iter()
                    .copied()
            })
            .collect::<Vec<_>>();
        edges.sort_unstable();
        edges.dedup();
        if edges.is_empty() {
            return Err(Error::InvalidOutput(
                "remesh boundary projection has no source-boundary support".into(),
            ));
        }
        let mut best = None::<(f64, [u32; 2], f32)>;
        for edge in edges {
            let a = self.mesh.vertex(edge[0]).as_dvec3();
            let b = self.mesh.vertex(edge[1]).as_dvec3();
            let direction = b - a;
            let denominator = direction.length_squared();
            let interpolation = if denominator == 0.0 {
                0.0
            } else {
                ((proposal.as_dvec3() - a).dot(direction) / denominator).clamp(0.0, 1.0)
            };
            let position = a.lerp(b, interpolation);
            let distance_squared = proposal.as_dvec3().distance_squared(position);
            let replace = best.is_none_or(|(best_distance, best_edge, _)| {
                distance_squared < best_distance
                    || (distance_squared == best_distance && edge < best_edge)
            });
            if replace {
                best = Some((distance_squared, edge, interpolation as f32));
            }
        }
        let (_, edge, interpolation) = best.expect("nonempty boundary support has one candidate");
        Ok(consolidate_contributions([
            (edge[0], 1.0 - interpolation),
            (edge[1], interpolation),
        ]))
    }
}

#[derive(Clone)]
struct WorkTriangle {
    vertices: [u32; 3],
    material: Option<u32>,
    sources: Vec<u32>,
}

#[derive(Clone)]
struct WorkMesh {
    vertices: Vec<WorkVertex>,
    triangles: Vec<WorkTriangle>,
    protected_vertices: Option<Vec<bool>>,
    triangle_regions: Option<Vec<u32>>,
}

type FinishedWork = (
    Mesh,
    Vec<RemeshVertexProvenance>,
    Vec<RemeshTriangleProvenance>,
    Vec<Vec<u32>>,
);

impl WorkMesh {
    fn from_mesh(
        mesh: &Mesh,
        constraints: IsotropicRemeshConstraints<'_>,
        protected_active: bool,
        regions_active: bool,
    ) -> Result<Self> {
        ensure_index_domain("work vertices", mesh.vertex_count())?;
        ensure_index_domain("work triangles", mesh.triangle_count())?;
        let mut vertices = Vec::with_capacity(mesh.vertex_count());
        for source_vertex in 0..mesh.vertex_count() {
            let source_vertex = usize_to_u32("source vertex", source_vertex)?;
            vertices.push(WorkVertex {
                position: mesh.vertex(source_vertex),
                provenance: vec![RemeshVertexContribution {
                    source_vertex,
                    weight: 1.0,
                }],
            });
        }
        let mut triangles = Vec::with_capacity(mesh.triangle_count());
        for (source_triangle, &vertices) in mesh.triangles().iter().enumerate() {
            triangles.push(WorkTriangle {
                vertices,
                material: mesh
                    .triangle_materials()
                    .map(|materials| materials[source_triangle]),
                sources: vec![usize_to_u32("source triangle", source_triangle)?],
            });
        }
        let protected_vertices = if !protected_active {
            None
        } else {
            let mut protected = Vec::new();
            protected
                .try_reserve_exact(constraints.protected_vertices.len())
                .map_err(|_| {
                    Error::InvalidOutput("remesh protected-vertex allocation failed".into())
                })?;
            protected.extend_from_slice(constraints.protected_vertices);
            Some(protected)
        };
        let triangle_regions = if !regions_active {
            None
        } else {
            let mut regions = Vec::new();
            regions
                .try_reserve_exact(constraints.face_regions.len())
                .map_err(|_| Error::InvalidOutput("remesh face-region allocation failed".into()))?;
            regions.extend_from_slice(constraints.face_regions);
            Some(regions)
        };
        Ok(Self {
            vertices,
            triangles,
            protected_vertices,
            triangle_regions,
        })
    }

    fn finish(self, source: &Mesh) -> Result<FinishedWork> {
        ensure_index_domain("output vertices", self.vertices.len())?;
        ensure_index_domain("output triangles", self.triangles.len())?;
        if self.triangles.is_empty() {
            return Err(Error::InvalidOutput(
                "isotropic remeshing removed every triangle".into(),
            ));
        }
        let positions = self
            .vertices
            .iter()
            .map(|vertex| vertex.position.to_array())
            .collect::<Vec<_>>();
        let vertex_provenance = self
            .vertices
            .iter()
            .enumerate()
            .map(|(output_vertex, vertex)| {
                Ok(RemeshVertexProvenance {
                    output_vertex: usize_to_u32("output vertex provenance", output_vertex)?,
                    contributions: vertex.provenance.clone(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let attributes = evaluate_attributes(source.attributes(), &vertex_provenance);
        let triangles = self
            .triangles
            .iter()
            .map(|triangle| triangle.vertices)
            .collect::<Vec<_>>();
        let materials = source.triangle_materials().map(|_| {
            self.triangles
                .iter()
                .map(|triangle| {
                    triangle
                        .material
                        .expect("material-bearing input retains every material")
                })
                .collect::<Vec<_>>()
        });
        let triangle_provenance = self
            .triangles
            .iter()
            .enumerate()
            .map(|(output_triangle, triangle)| {
                Ok(RemeshTriangleProvenance {
                    output_triangle: usize_to_u32("output triangle provenance", output_triangle)?,
                    source_triangles: triangle.sources.clone(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut source_triangle_outputs = vec![Vec::new(); source.triangle_count()];
        for entry in &triangle_provenance {
            for &source_triangle in &entry.source_triangles {
                source_triangle_outputs[source_triangle as usize].push(entry.output_triangle);
            }
        }
        let mesh = Mesh::new_with_attributes(positions, triangles, attributes, materials)?;
        Ok((
            mesh,
            vertex_provenance,
            triangle_provenance,
            source_triangle_outputs,
        ))
    }
}

#[derive(Clone, Copy, Default)]
struct EdgeUse {
    triangle: u32,
    from: u32,
    to: u32,
    opposite: u32,
}

struct WorkEdge {
    vertices: [u32; 2],
    uses: std::ops::Range<usize>,
    boundary: bool,
    non_manifold: bool,
    orientation_conflict: bool,
    feature: bool,
    material_boundary: bool,
    region_boundary: bool,
}

// Edges are visited in (lower endpoint, upper endpoint) order. Each
// vertex owns a contiguous row, searched only for a specific neighbor.
#[derive(Default)]
struct WorkEdges {
    ordered: Vec<WorkEdge>,
    occurrences: Vec<EdgeUse>,
    row_ends: Vec<usize>,
}

impl WorkEdges {
    fn uses(&self, edge: &WorkEdge) -> &[EdgeUse] {
        &self.occurrences[edge.uses.clone()]
    }

    fn values(&self) -> std::slice::Iter<'_, WorkEdge> {
        self.ordered.iter()
    }

    fn get(&self, vertices: &[u32; 2]) -> Option<&WorkEdge> {
        let [low, high] = *vertices;
        let low = low as usize;
        let end = *self.row_ends.get(low)?;
        let start = if low == 0 { 0 } else { self.row_ends[low - 1] };
        let row = &self.ordered[start..end];
        let index = row.binary_search_by_key(&high, |edge| edge.vertices[1]).ok()?;
        Some(&row[index])
    }
}

impl std::ops::Index<&[u32; 2]> for WorkEdges {
    type Output = WorkEdge;

    fn index(&self, vertices: &[u32; 2]) -> &Self::Output {
        self.get(vertices).expect("selected remesh edge is present")
    }
}

struct WorkTopology {
    edges: WorkEdges,
    neighbors: Vec<Vec<u32>>,
    incident_triangles: Vec<Vec<u32>>,
    boundary_neighbors: Vec<Vec<u32>>,
    boundary_vertices: Vec<bool>,
    non_manifold_vertices: Vec<bool>,
    face_component_sizes: Vec<usize>,
}

impl WorkTopology {
    fn build(work: &WorkMesh, feature_angle_radians: f32) -> Result<Self> {
        ensure_index_domain("work-topology vertices", work.vertices.len())?;
        ensure_index_domain("work-topology triangles", work.triangles.len())?;
        if work
            .protected_vertices
            .as_ref()
            .is_some_and(|protected| protected.len() != work.vertices.len())
        {
            return Err(Error::InvalidOutput(
                "remesh protected-vertex state is out of sync with work vertices".into(),
            ));
        }
        if work
            .triangle_regions
            .as_ref()
            .is_some_and(|regions| regions.len() != work.triangles.len())
        {
            return Err(Error::InvalidOutput(
                "remesh face-region state is out of sync with work triangles".into(),
            ));
        }
        let mut face_normals = Vec::with_capacity(work.triangles.len());
        for (triangle_index, triangle) in work.triangles.iter().enumerate() {
            let [a, b, c] = triangle.vertices;
            if a == b || b == c || c == a {
                return Err(Error::InvalidOutput(format!(
                    "remesh work triangle {triangle_index} has repeated indices"
                )));
            }
            let positions =
                [a, b, c].map(|vertex| work.vertices[vertex as usize].position.to_array());
            let Some(normal) = triangle_unit_normal_coordinates(positions) else {
                return Err(Error::InvalidOutput(format!(
                    "remesh work triangle {triangle_index} became degenerate"
                )));
            };
            face_normals.push(normal);
        }

        let mut occurrence_ends = vec![0usize; work.vertices.len()];
        for triangle in &work.triangles {
            let [a, b, c] = triangle.vertices;
            for low in [a.min(b), b.min(c), c.min(a)] {
                occurrence_ends[low as usize] += 1;
            }
        }
        // Prefix starts become exclusive row ends as the occurrences are written.
        let mut count = 0;
        for offset in &mut occurrence_ends {
            let width = *offset;
            *offset = count;
            count += width;
        }
        let mut occurrences = vec![EdgeUse::default(); count];
        let mut neighbors = vec![Vec::new(); work.vertices.len()];
        let mut incident_triangles = vec![Vec::new(); work.vertices.len()];
        for (triangle_index, triangle) in work.triangles.iter().enumerate() {
            let triangle_index_u32 = usize_to_u32("topology triangle", triangle_index)?;
            let [a, b, c] = triangle.vertices;
            for vertex in [a, b, c] {
                incident_triangles[vertex as usize].push(triangle_index_u32);
            }
            for (from, to, opposite) in [(a, b, c), (b, c, a), (c, a, b)] {
                let next = &mut occurrence_ends[from.min(to) as usize];
                occurrences[*next] = EdgeUse {
                    triangle: triangle_index_u32,
                    from,
                    to,
                    opposite,
                };
                *next += 1;
            }
        }

        let feature_cosine = feature_angle_radians.cos();
        let mut edges = WorkEdges {
            ordered: Vec::new(),
            occurrences,
            row_ends: Vec::with_capacity(work.vertices.len()),
        };
        let mut boundary_neighbors = vec![Vec::new(); work.vertices.len()];
        let mut fan_links = vec![Vec::new(); work.vertices.len()];
        let mut non_manifold_vertices = vec![false; work.vertices.len()];
        let mut start = 0;
        for (low, end) in occurrence_ends.into_iter().enumerate() {
            let row = &mut edges.occurrences[start..end];
            row.sort_unstable_by_key(|usage| (usage.from.max(usage.to), usage.triangle));
            for uses in row.chunk_by(|a, b| a.from.max(a.to) == b.from.max(b.to)) {
                let vertices = [low as u32, uses[0].from.max(uses[0].to)];
                let range = start..start + uses.len();
                start = range.end;
                let boundary = uses.len() == 1;
                let non_manifold = uses.len() > 2;
                let orientation_conflict =
                    uses.len() == 2 && (uses[0].from < uses[0].to) == (uses[1].from < uses[1].to);
                let feature = uses.len() == 2
                    && face_normals[uses[0].triangle as usize]
                        .dot(face_normals[uses[1].triangle as usize])
                        <= f64::from(feature_cosine);
                let first_material = work.triangles[uses[0].triangle as usize].material;
                let material_boundary = uses
                    .iter()
                    .skip(1)
                    .any(|usage| work.triangles[usage.triangle as usize].material != first_material);
                let region_boundary = work.triangle_regions.as_ref().is_some_and(|regions| {
                    let first_region = regions[uses[0].triangle as usize];
                    uses.iter()
                        .skip(1)
                        .any(|usage| regions[usage.triangle as usize] != first_region)
                });

                let [low, high] = vertices;
                neighbors[low as usize].push(high);
                neighbors[high as usize].push(low);
                if boundary {
                    boundary_neighbors[low as usize].push(high);
                    boundary_neighbors[high as usize].push(low);
                }
                if non_manifold {
                    non_manifold_vertices[low as usize] = true;
                    non_manifold_vertices[high as usize] = true;
                } else if uses.len() == 2 && uses[0].triangle != uses[1].triangle {
                    let link = (uses[0].triangle, uses[1].triangle);
                    fan_links[low as usize].push(link);
                    fan_links[high as usize].push(link);
                }
                edges.ordered.push(WorkEdge {
                    vertices,
                    uses: range,
                    boundary,
                    non_manifold,
                    orientation_conflict,
                    feature,
                    material_boundary,
                    region_boundary,
                });
            }
            edges.row_ends.push(edges.ordered.len());
        }

        let mut boundary_vertices = vec![false; work.vertices.len()];
        for vertex in 0..work.vertices.len() {
            // Edges (low, high) were visited in key order. For each vertex
            // the smaller neighbors arrive first, then the larger ones,
            // both strictly increasing. Face incidence is in input order.
            boundary_vertices[vertex] = !boundary_neighbors[vertex].is_empty();
            if !boundary_neighbors[vertex].is_empty() && boundary_neighbors[vertex].len() != 2 {
                non_manifold_vertices[vertex] = true;
            }
            if !fan_is_connected(&incident_triangles[vertex], &fan_links[vertex]) {
                non_manifold_vertices[vertex] = true;
            }
        }

        let mut face_parent = (0..work.triangles.len()).collect::<Vec<_>>();
        for edge in edges.values() {
            let uses = edges.uses(edge);
            if let Some(first) = uses.first() {
                for usage in uses.iter().skip(1) {
                    union(
                        &mut face_parent,
                        first.triangle as usize,
                        usage.triangle as usize,
                    );
                }
            }
        }
        let mut component_sizes = vec![0_usize; work.triangles.len()];
        for triangle in 0..work.triangles.len() {
            let root = find(&mut face_parent, triangle);
            component_sizes[root] += 1;
        }
        let face_component_sizes = (0..work.triangles.len())
            .map(|triangle| {
                let root = find(&mut face_parent, triangle);
                component_sizes[root]
            })
            .collect();

        Ok(Self {
            edges,
            neighbors,
            incident_triangles,
            boundary_neighbors,
            boundary_vertices,
            non_manifold_vertices,
            face_component_sizes,
        })
    }

    fn edge_range(&self, work: &WorkMesh) -> (f32, f32) {
        let mut minimum = f64::INFINITY;
        let mut maximum = 0.0_f64;
        for edge in self.edges.values() {
            let length = edge_length(work, edge.vertices);
            minimum = minimum.min(length);
            maximum = maximum.max(length);
        }
        if self.edges.ordered.is_empty() {
            (0.0, 0.0)
        } else {
            (minimum as f32, maximum as f32)
        }
    }

    fn protected_vertices(
        &self,
        work: &WorkMesh,
        options: IsotropicRemeshOptions,
    ) -> Result<ProtectedVertices> {
        let mut result = ProtectedVertices::new(
            self.neighbors.len(),
            work.protected_vertices.is_some(),
            work.triangle_regions.is_some(),
        )?;
        if let (Some(output), Some(protected)) = (&mut result.caller, &work.protected_vertices) {
            output.copy_from_slice(protected);
        }
        for edge in self.edges.values() {
            let [a, b] = edge.vertices;
            if edge.boundary && options.boundary == RemeshBoundaryPolicy::Preserve {
                result.boundary[a as usize] = true;
                result.boundary[b as usize] = true;
            }
            if edge.feature && options.features == RemeshFeaturePolicy::Preserve {
                result.feature[a as usize] = true;
                result.feature[b as usize] = true;
            }
            if edge.material_boundary {
                result.material[a as usize] = true;
                result.material[b as usize] = true;
            }
            if edge.region_boundary {
                let region = result
                    .region
                    .as_mut()
                    .expect("region boundaries require active face-region labels");
                region[a as usize] = true;
                region[b as usize] = true;
            }
            if edge.non_manifold
                || self.non_manifold_vertices[a as usize]
                || self.non_manifold_vertices[b as usize]
            {
                result.non_manifold[a as usize] = true;
                result.non_manifold[b as usize] = true;
            }
            if edge.orientation_conflict {
                result.orientation[a as usize] = true;
                result.orientation[b as usize] = true;
            }
        }
        Ok(result)
    }

    fn counts(&self) -> TopologyCounts {
        let mut counts = TopologyCounts {
            boundary_edges: 0,
            non_manifold_edges: 0,
            orientation_conflicts: 0,
            non_manifold_vertices: self.non_manifold_vertices.iter().filter(|&&flag| flag).count(),
        };
        for edge in self.edges.values() {
            counts.boundary_edges += usize::from(edge.boundary);
            counts.non_manifold_edges += usize::from(edge.non_manifold);
            counts.orientation_conflicts += usize::from(edge.orientation_conflict);
        }
        counts
    }
}

struct ProtectedVertices {
    caller: Option<Vec<bool>>,
    region: Option<Vec<bool>>,
    boundary: Vec<bool>,
    feature: Vec<bool>,
    material: Vec<bool>,
    non_manifold: Vec<bool>,
    orientation: Vec<bool>,
}

impl ProtectedVertices {
    fn new(count: usize, caller_active: bool, region_active: bool) -> Result<Self> {
        Ok(Self {
            caller: caller_active.then(|| try_false_flags(count)).transpose()?,
            region: region_active.then(|| try_false_flags(count)).transpose()?,
            boundary: try_false_flags(count)?,
            feature: try_false_flags(count)?,
            material: try_false_flags(count)?,
            non_manifold: try_false_flags(count)?,
            orientation: try_false_flags(count)?,
        })
    }

    fn rejection_for_edge(&self, [a, b]: [u32; 2]) -> Option<ProtectionKind> {
        let a = a as usize;
        let b = b as usize;
        if self
            .caller
            .as_ref()
            .is_some_and(|caller| caller[a] || caller[b])
        {
            Some(ProtectionKind::CallerVertex)
        } else if self
            .region
            .as_ref()
            .is_some_and(|region| region[a] || region[b])
        {
            Some(ProtectionKind::Region)
        } else if self.boundary[a] || self.boundary[b] {
            Some(ProtectionKind::Boundary)
        } else if self.feature[a] || self.feature[b] {
            Some(ProtectionKind::Feature)
        } else if self.material[a] || self.material[b] {
            Some(ProtectionKind::Material)
        } else if self.non_manifold[a] || self.non_manifold[b] {
            Some(ProtectionKind::NonManifold)
        } else if self.orientation[a] || self.orientation[b] {
            Some(ProtectionKind::Orientation)
        } else {
            None
        }
    }

    fn vertex_is_protected(&self, vertex: usize) -> bool {
        self.caller.as_ref().is_some_and(|caller| caller[vertex])
            || self.region.as_ref().is_some_and(|region| region[vertex])
            || self.boundary[vertex]
            || self.feature[vertex]
            || self.material[vertex]
            || self.non_manifold[vertex]
            || self.orientation[vertex]
    }
}

fn try_false_flags(count: usize) -> Result<Vec<bool>> {
    let mut flags = Vec::new();
    flags
        .try_reserve_exact(count)
        .map_err(|_| Error::InvalidOutput("remesh protection-state allocation failed".into()))?;
    flags.resize(count, false);
    Ok(flags)
}

#[derive(Clone, Copy)]
enum ProtectionKind {
    CallerVertex,
    Region,
    Boundary,
    Feature,
    Material,
    NonManifold,
    Orientation,
}

fn count_protection(rejections: &mut RemeshRejectionCounts, kind: ProtectionKind) {
    match kind {
        ProtectionKind::CallerVertex => rejections.protected_vertex += 1,
        ProtectionKind::Region => rejections.protected_region += 1,
        ProtectionKind::Boundary => rejections.protected_boundary += 1,
        ProtectionKind::Feature => rejections.protected_feature += 1,
        ProtectionKind::Material => rejections.protected_material += 1,
        ProtectionKind::NonManifold => rejections.protected_non_manifold += 1,
        ProtectionKind::Orientation => rejections.protected_orientation += 1,
    }
}

#[derive(Clone, Copy)]
struct TopologyCounts {
    boundary_edges: usize,
    non_manifold_edges: usize,
    orientation_conflicts: usize,
    non_manifold_vertices: usize,
}

#[derive(Clone, Copy)]
struct TopologyContract(TopologyCounts);

impl TopologyContract {
    fn from_topology(topology: &WorkTopology) -> Self {
        Self(topology.counts())
    }

    fn validate(&self, topology: &WorkTopology, options: IsotropicRemeshOptions) -> Result<()> {
        let after = topology.counts();
        if self.0.boundary_edges == 0 && after.boundary_edges != 0 {
            return Err(Error::InvalidOutput(
                "remeshing would open a closed surface".into(),
            ));
        }
        if self.0.non_manifold_edges == 0 && after.non_manifold_edges != 0 {
            return Err(Error::InvalidOutput(
                "remeshing would create a non-manifold edge".into(),
            ));
        }
        if self.0.non_manifold_vertices == 0 && after.non_manifold_vertices != 0 {
            return Err(Error::InvalidOutput(
                "remeshing would create a disconnected or irregular vertex fan".into(),
            ));
        }
        if self.0.orientation_conflicts == 0 && after.orientation_conflicts != 0 {
            return Err(Error::InvalidOutput(
                "remeshing would create a directed-edge orientation conflict".into(),
            ));
        }
        if self.0.boundary_edges != 0
            && options.boundary == RemeshBoundaryPolicy::Preserve
            && after.boundary_edges == 0
        {
            return Err(Error::InvalidOutput(
                "remeshing would silently close a preserved open boundary".into(),
            ));
        }
        if self.0.non_manifold_edges != 0
            && options.non_manifold == RemeshNonManifoldPolicy::Preserve
            && after.non_manifold_edges == 0
        {
            return Err(Error::InvalidOutput(
                "remeshing would silently manifoldize a preserved non-manifold edge".into(),
            ));
        }
        if self.0.orientation_conflicts != 0
            && options.orientation == RemeshOrientationPolicy::Preserve
            && after.orientation_conflicts == 0
        {
            return Err(Error::InvalidOutput(
                "remeshing would silently erase a preserved orientation conflict".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct InitialSummary {
    boundary_edges: usize,
    feature_edges: usize,
    material_boundary_edges: usize,
    region_boundary_edges: usize,
    non_manifold_edges: usize,
    non_manifold_vertices: usize,
    orientation_conflicts: usize,
}

impl InitialSummary {
    fn from_topology(topology: &WorkTopology) -> Self {
        let mut summary = Self {
            boundary_edges: 0,
            feature_edges: 0,
            material_boundary_edges: 0,
            region_boundary_edges: 0,
            non_manifold_edges: 0,
            non_manifold_vertices: topology.non_manifold_vertices.iter().filter(|&&flag| flag).count(),
            orientation_conflicts: 0,
        };
        for edge in topology.edges.values() {
            summary.boundary_edges += usize::from(edge.boundary);
            summary.feature_edges += usize::from(edge.feature);
            summary.material_boundary_edges += usize::from(edge.material_boundary);
            summary.region_boundary_edges += usize::from(edge.region_boundary);
            summary.non_manifold_edges += usize::from(edge.non_manifold);
            summary.orientation_conflicts += usize::from(edge.orientation_conflict);
        }
        summary
    }
}

fn validate_input_policies(summary: InitialSummary, options: IsotropicRemeshOptions) -> Result<()> {
    if options.boundary == RemeshBoundaryPolicy::Reject && summary.boundary_edges != 0 {
        return Err(Error::InvalidOutput(format!(
            "remesh boundary policy rejects {} open boundary edges",
            summary.boundary_edges
        )));
    }
    if options.features == RemeshFeaturePolicy::Reject && summary.feature_edges != 0 {
        return Err(Error::InvalidOutput(format!(
            "remesh feature policy rejects {} crease edges",
            summary.feature_edges
        )));
    }
    if options.materials == RemeshMaterialPolicy::Reject && summary.material_boundary_edges != 0 {
        return Err(Error::InvalidOutput(format!(
            "remesh material policy rejects {} material-boundary edges",
            summary.material_boundary_edges
        )));
    }
    if options.non_manifold == RemeshNonManifoldPolicy::Reject
        && (summary.non_manifold_edges != 0 || summary.non_manifold_vertices != 0)
    {
        return Err(Error::InvalidOutput(format!(
            "remesh non-manifold policy rejects {} edges and {} vertices",
            summary.non_manifold_edges, summary.non_manifold_vertices
        )));
    }
    if options.orientation == RemeshOrientationPolicy::RejectConflicts
        && summary.orientation_conflicts != 0
    {
        return Err(Error::InvalidOutput(format!(
            "remesh orientation policy rejects {} directed-edge conflicts",
            summary.orientation_conflicts
        )));
    }
    Ok(())
}

fn validate_final_topology(
    before: &TopologyReport,
    after: &TopologyReport,
    options: IsotropicRemeshOptions,
) -> Result<()> {
    if after.degenerate_triangles != 0 {
        return Err(Error::InvalidOutput(format!(
            "remeshing produced {} degenerate triangles",
            after.degenerate_triangles
        )));
    }
    if before.boundary_edges == 0 && after.boundary_edges != 0 {
        return Err(Error::InvalidOutput(
            "remeshing opened a closed input".into(),
        ));
    }
    if before.non_manifold_edges == 0 && after.non_manifold_edges != 0 {
        return Err(Error::InvalidOutput(
            "remeshing introduced non-manifold incidence".into(),
        ));
    }
    if before.orientation_conflicts == 0 && after.orientation_conflicts != 0 {
        return Err(Error::InvalidOutput(
            "remeshing introduced an orientation conflict".into(),
        ));
    }
    if before.boundary_edges != 0
        && options.boundary == RemeshBoundaryPolicy::Preserve
        && after.boundary_edges == 0
    {
        return Err(Error::InvalidOutput(
            "remeshing silently closed a preserved boundary".into(),
        ));
    }
    if before.non_manifold_edges != 0
        && options.non_manifold == RemeshNonManifoldPolicy::Preserve
        && after.non_manifold_edges == 0
    {
        return Err(Error::InvalidOutput(
            "remeshing silently healed a non-manifold input".into(),
        ));
    }
    Ok(())
}

struct SplitStageResult {
    edge_count: usize,
    generated_vertices: Vec<u32>,
    geometric_rejections: usize,
}

fn split_long_edges(
    work: &mut WorkMesh,
    topology: &WorkTopology,
    source_projector: &SourceProjector<'_>,
    options: IsotropicRemeshOptions,
    constraint_runtime: &mut ConstraintRuntime,
) -> Result<SplitStageResult> {
    let threshold = f64::from(options.target_edge_length) * f64::from(options.split_threshold);
    let selected = topology
        .edges
        .values()
        .filter(|edge| edge_length(work, edge.vertices) > threshold)
        .map(|edge| edge.vertices)
        .collect::<Vec<_>>();
    if selected.is_empty() {
        return Ok(SplitStageResult {
            edge_count: 0,
            generated_vertices: Vec::new(),
            geometric_rejections: 0,
        });
    }

    let mut projected_by_edge = BTreeMap::new();
    for &edge in &selected {
        let proposal = robust_midpoint(
            work.vertices[edge[0] as usize].position,
            work.vertices[edge[1] as usize].position,
        );
        let source_triangles = edge_source_triangles(work, topology.edges.uses(&topology.edges[&edge]));
        let midpoint = source_projector.project(
            proposal,
            &source_triangles,
            topology.edges[&edge].boundary,
        )?;
        projected_by_edge.insert(edge, midpoint);
    }

    // A local projection is deliberately constrained to the ancestry patch,
    // but a strongly folded or self-overlapping patch can still put a midpoint
    // on the wrong side of its current parent. Remove every split touching an
    // invalid child and recompute until the retained batch is mutually safe.
    let tentative_vertex_count = work
        .vertices
        .len()
        .checked_add(selected.len())
        .ok_or_else(|| Error::InvalidOutput("remesh split vertex count overflow".into()))?;
    ensure_index_domain("split output vertices", tentative_vertex_count)?;
    constraint_runtime.check(tentative_vertex_count, work.triangles.len())?;
    let base_vertex = usize_to_u32("split base vertex", work.vertices.len())?;
    let mut active = selected;
    let mut geometric_rejections = 0;
    loop {
        let mut midpoint_by_edge = BTreeMap::new();
        for (index, &edge) in active.iter().enumerate() {
            let index = usize_to_u32("split candidate offset", index)?;
            let output = base_vertex.checked_add(index).ok_or_else(|| {
                Error::InvalidOutput("split candidate vertex index overflow".into())
            })?;
            midpoint_by_edge.insert(edge, output);
        }
        let candidate_positions = active
            .iter()
            .map(|edge| projected_by_edge[edge].position)
            .collect::<Vec<_>>();
        let mut rejected = BTreeSet::new();
        for triangle in &work.triangles {
            let [a, b, c] = triangle.vertices;
            let triangle_edges = [sorted_edge(a, b), sorted_edge(b, c), sorted_edge(c, a)];
            let midpoints = triangle_edges.map(|edge| midpoint_by_edge.get(&edge).copied());
            let parent = triangle_positions(work, triangle.vertices);
            let children = split_triangle(triangle.vertices, midpoints);
            let valid = children.iter().all(|&child| {
                let positions = child.map(|vertex| {
                    if vertex < base_vertex {
                        work.vertices[vertex as usize].position
                    } else {
                        candidate_positions[(vertex - base_vertex) as usize]
                    }
                });
                child_preserves_parent(parent, positions, options.minimum_normal_cosine)
            });
            if !valid {
                for edge in triangle_edges {
                    if midpoint_by_edge.contains_key(&edge) {
                        rejected.insert(edge);
                    }
                }
            }
        }
        if rejected.is_empty() {
            break;
        }
        geometric_rejections += rejected.len();
        active.retain(|edge| !rejected.contains(edge));
        if active.is_empty() {
            return Ok(SplitStageResult {
                edge_count: 0,
                generated_vertices: Vec::new(),
                geometric_rejections,
            });
        }
    }

    let mut midpoint_by_edge = BTreeMap::new();
    let mut generated_vertices = Vec::with_capacity(active.len());
    let output_vertex_count = work
        .vertices
        .len()
        .checked_add(active.len())
        .ok_or_else(|| Error::InvalidOutput("remesh split vertex count overflow".into()))?;
    ensure_index_domain("split output vertices", output_vertex_count)?;
    let additional_triangles = active.iter().try_fold(0_usize, |sum, edge| {
        sum.checked_add(topology.edges[edge].uses.len())
            .ok_or_else(|| Error::InvalidOutput("remesh split triangle count overflow".into()))
    })?;
    let output_triangle_count = work
        .triangles
        .len()
        .checked_add(additional_triangles)
        .ok_or_else(|| Error::InvalidOutput("remesh split triangle count overflow".into()))?;
    ensure_index_domain("split output triangles", output_triangle_count)?;
    constraint_runtime.check(output_vertex_count, output_triangle_count)?;
    if let Some(protected) = &mut work.protected_vertices {
        protected.try_reserve_exact(active.len()).map_err(|_| {
            Error::InvalidOutput("remesh split protected-vertex allocation failed".into())
        })?;
    }
    for edge in &active {
        let output_vertex = u32::try_from(work.vertices.len()).map_err(|_| {
            Error::InvalidOutput("remesh split exceeds the u32 vertex index range".into())
        })?;
        work.vertices.push(projected_by_edge[edge].clone());
        if let Some(protected) = &mut work.protected_vertices {
            protected.push(false);
        }
        midpoint_by_edge.insert(*edge, output_vertex);
        generated_vertices.push(output_vertex);
    }

    let output_triangle_capacity = work
        .triangles
        .len()
        .checked_mul(4)
        .ok_or_else(|| Error::InvalidOutput("remesh split triangle count overflow".into()))?;
    let mut output = Vec::with_capacity(
        output_triangle_capacity.min(
            work.triangles
                .len()
                .saturating_add(active.len().saturating_mul(2)),
        ),
    );
    let mut output_regions = if work.triangle_regions.is_some() {
        let mut regions = Vec::new();
        regions
            .try_reserve_exact(output_triangle_count)
            .map_err(|_| {
                Error::InvalidOutput("remesh split face-region allocation failed".into())
            })?;
        Some(regions)
    } else {
        None
    };
    for (triangle_index, triangle) in work.triangles.iter().enumerate() {
        let [a, b, c] = triangle.vertices;
        let midpoints = [
            midpoint_by_edge.get(&sorted_edge(a, b)).copied(),
            midpoint_by_edge.get(&sorted_edge(b, c)).copied(),
            midpoint_by_edge.get(&sorted_edge(c, a)).copied(),
        ];
        for child in split_triangle(triangle.vertices, midpoints) {
            output.push(WorkTriangle {
                vertices: child,
                material: triangle.material,
                sources: triangle.sources.clone(),
            });
            if let (Some(output_regions), Some(input_regions)) =
                (&mut output_regions, &work.triangle_regions)
            {
                output_regions.push(input_regions[triangle_index]);
            }
        }
    }
    work.triangles = output;
    work.triangle_regions = output_regions;
    Ok(SplitStageResult {
        edge_count: active.len(),
        generated_vertices,
        geometric_rejections,
    })
}

fn split_triangle([a, b, c]: [u32; 3], [ab, bc, ca]: [Option<u32>; 3]) -> Vec<[u32; 3]> {
    match (ab, bc, ca) {
        (None, None, None) => vec![[a, b, c]],
        (Some(ab), None, None) => vec![[a, ab, c], [ab, b, c]],
        (None, Some(bc), None) => vec![[b, bc, a], [bc, c, a]],
        (None, None, Some(ca)) => vec![[c, ca, b], [ca, a, b]],
        (Some(ab), Some(bc), None) => {
            vec![[ab, b, bc], [a, ab, bc], [a, bc, c]]
        }
        (None, Some(bc), Some(ca)) => {
            vec![[bc, c, ca], [b, bc, ca], [b, ca, a]]
        }
        (Some(ab), None, Some(ca)) => {
            vec![[ca, a, ab], [c, ca, ab], [c, ab, b]]
        }
        (Some(ab), Some(bc), Some(ca)) => vec![[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]],
    }
}

#[derive(Clone)]
struct CollapseCandidate {
    edge: [u32; 2],
    keep: u32,
    remove: u32,
    vertex: WorkVertex,
    collapsed_sources: Vec<u32>,
}

fn collapse_short_edges(
    work: &mut WorkMesh,
    topology: &mut WorkTopology,
    source_projector: &SourceProjector<'_>,
    options: IsotropicRemeshOptions,
    contract: TopologyContract,
    split_generated_vertices: &[u32],
    constraint_runtime: &mut ConstraintRuntime,
) -> Result<(usize, RemeshRejectionCounts)> {
    let protected = topology.protected_vertices(work, options)?;
    constraint_runtime.check(work.vertices.len(), work.triangles.len())?;
    let threshold = f64::from(options.target_edge_length) * f64::from(options.collapse_threshold);
    let mut candidates = topology
        .edges
        .values()
        .filter_map(|edge| {
            let length = edge_length(work, edge.vertices);
            (length < threshold).then_some((length, edge.vertices))
        })
        .collect::<Vec<_>>();
    candidates.sort_by(|left, right| {
        left.0
            .total_cmp(&right.0)
            .then_with(|| left.1.cmp(&right.1))
    });

    let mut rejections = RemeshRejectionCounts::default();
    let mut generated_this_cycle = vec![false; work.vertices.len()];
    for &vertex in split_generated_vertices {
        generated_this_cycle[vertex as usize] = true;
    }
    let mut claimed = vec![false; work.vertices.len()];
    let mut selected = Vec::new();
    for (_, edge_vertices) in candidates {
        let edge = topology
            .edges
            .get(&edge_vertices)
            .expect("candidate originated from this topology");
        if generated_this_cycle[edge_vertices[0] as usize]
            || generated_this_cycle[edge_vertices[1] as usize]
        {
            rejections.split_hysteresis += 1;
            continue;
        }
        if let Some(kind) = collapse_protection(edge, topology, &protected, options) {
            count_protection(&mut rejections, kind);
            continue;
        }
        if !collapse_link_is_valid(edge, topology) {
            rejections.invalid_link += 1;
            continue;
        }
        let affected = collapse_exclusion_vertices(edge_vertices, topology);
        if affected.iter().any(|&vertex| claimed[vertex as usize]) {
            rejections.independent_set_conflict += 1;
            continue;
        }
        let proposal = robust_midpoint(
            work.vertices[edge_vertices[0] as usize].position,
            work.vertices[edge_vertices[1] as usize].position,
        );
        let source_triangles = edge_source_triangles(work, topology.edges.uses(edge));
        let candidate = source_projector.project(proposal, &source_triangles, edge.boundary)?;
        if !collapse_geometry_is_valid(
            work,
            topology,
            edge_vertices,
            candidate.position,
            options.minimum_normal_cosine,
        ) {
            rejections.geometric_inversion += 1;
            continue;
        }
        for vertex in affected {
            claimed[vertex as usize] = true;
        }
        selected.push(CollapseCandidate {
            edge: edge_vertices,
            keep: edge_vertices[0],
            remove: edge_vertices[1],
            vertex: candidate,
            collapsed_sources: source_triangles,
        });
    }

    if selected.is_empty() {
        return Ok((0, rejections));
    }
    let backup = work.clone();
    apply_collapses(work, &selected)?;
    let after = match WorkTopology::build(work, options.feature_angle_radians) {
        Ok(topology) => topology,
        Err(_) => {
            *work = backup;
            rejections.topology_contract += selected.len();
            return Ok((0, rejections));
        }
    };
    if contract.validate(&after, options).is_err() {
        *work = backup;
        rejections.topology_contract += selected.len();
        return Ok((0, rejections));
    }
    *topology = after;
    Ok((selected.len(), rejections))
}

fn collapse_protection(
    edge: &WorkEdge,
    topology: &WorkTopology,
    protected: &ProtectedVertices,
    options: IsotropicRemeshOptions,
) -> Option<ProtectionKind> {
    if edge.non_manifold
        || topology.non_manifold_vertices[edge.vertices[0] as usize]
        || topology.non_manifold_vertices[edge.vertices[1] as usize]
    {
        return Some(ProtectionKind::NonManifold);
    }
    if edge.orientation_conflict {
        return Some(ProtectionKind::Orientation);
    }
    if edge.region_boundary {
        return Some(ProtectionKind::Region);
    }
    if edge.material_boundary {
        return Some(ProtectionKind::Material);
    }
    if edge.feature && options.features == RemeshFeaturePolicy::Preserve {
        return Some(ProtectionKind::Feature);
    }
    if edge.boundary {
        if options.boundary != RemeshBoundaryPolicy::Remesh {
            return Some(ProtectionKind::Boundary);
        }
        if topology.boundary_neighbors[edge.vertices[0] as usize].len() != 2
            || topology.boundary_neighbors[edge.vertices[1] as usize].len() != 2
        {
            return Some(ProtectionKind::NonManifold);
        }
    } else if topology.boundary_vertices[edge.vertices[0] as usize]
        || topology.boundary_vertices[edge.vertices[1] as usize]
    {
        return Some(ProtectionKind::Boundary);
    }
    protected.rejection_for_edge(edge.vertices)
}

fn collapse_exclusion_vertices(edge: [u32; 2], topology: &WorkTopology) -> Vec<u32> {
    let mut vertices = vec![edge[0], edge[1]];
    vertices.extend_from_slice(&topology.neighbors[edge[0] as usize]);
    vertices.extend_from_slice(&topology.neighbors[edge[1] as usize]);
    vertices.sort_unstable();
    vertices.dedup();
    vertices
}

fn collapse_link_is_valid(edge: &WorkEdge, topology: &WorkTopology) -> bool {
    let uses = topology.edges.uses(edge);
    if uses.len() != 1 && uses.len() != 2 {
        return false;
    }
    if topology.face_component_sizes[uses[0].triangle as usize] <= uses.len() {
        return false;
    }
    let left = &topology.neighbors[edge.vertices[0] as usize];
    let right = &topology.neighbors[edge.vertices[1] as usize];
    let shared = sorted_intersection(left, right);
    let mut opposites = uses
        .iter()
        .map(|usage| usage.opposite)
        .collect::<Vec<_>>();
    opposites.sort_unstable();
    opposites.dedup();
    if shared != opposites {
        return false;
    }
    // In a tetrahedral boundary the two opposite vertices already share an
    // edge. Collapsing the queried edge would produce two coincident facets;
    // the vertex-only link test above cannot see that one-dimensional link.
    !(opposites.len() == 2
        && topology
            .edges
            .get(&sorted_edge(opposites[0], opposites[1])).is_some())
}

fn collapse_geometry_is_valid(
    work: &WorkMesh,
    topology: &WorkTopology,
    edge: [u32; 2],
    proposed: Vec3,
    minimum_normal_cosine: f32,
) -> bool {
    let mut incident = topology.incident_triangles[edge[0] as usize].clone();
    incident.extend_from_slice(&topology.incident_triangles[edge[1] as usize]);
    incident.sort_unstable();
    incident.dedup();
    for triangle_index in incident {
        let triangle = &work.triangles[triangle_index as usize];
        if triangle.vertices.contains(&edge[0]) && triangle.vertices.contains(&edge[1]) {
            continue;
        }
        let proposed_vertices = triangle.vertices.map(|vertex| {
            if vertex == edge[0] || vertex == edge[1] {
                proposed
            } else {
                work.vertices[vertex as usize].position
            }
        });
        if !triangle_change_is_valid(
            triangle_positions(work, triangle.vertices),
            proposed_vertices,
            minimum_normal_cosine,
        ) {
            return false;
        }
    }
    true
}

fn apply_collapses(work: &mut WorkMesh, selected: &[CollapseCandidate]) -> Result<()> {
    ensure_index_domain("collapse input vertices", work.vertices.len())?;
    let mut replacement = (0..work.vertices.len())
        .map(|vertex| usize_to_u32("collapse identity vertex", vertex))
        .collect::<Result<Vec<_>>>()?;
    let mut removed = vec![false; work.vertices.len()];
    let mut collapsed_sources_by_vertex = vec![None::<Vec<u32>>; work.vertices.len()];
    for collapse in selected {
        debug_assert_eq!(collapse.edge, [collapse.keep, collapse.remove]);
        replacement[collapse.remove as usize] = collapse.keep;
        removed[collapse.remove as usize] = true;
        work.vertices[collapse.keep as usize] = collapse.vertex.clone();
        collapsed_sources_by_vertex[collapse.keep as usize] =
            Some(collapse.collapsed_sources.clone());
    }

    let mut triangles = Vec::with_capacity(work.triangles.len());
    let mut triangle_regions = if work.triangle_regions.is_some() {
        let mut regions = Vec::new();
        regions
            .try_reserve_exact(work.triangles.len())
            .map_err(|_| {
                Error::InvalidOutput("remesh collapse face-region allocation failed".into())
            })?;
        Some(regions)
    } else {
        None
    };
    for (triangle_index, triangle) in work.triangles.iter().enumerate() {
        let vertices = triangle.vertices.map(|vertex| replacement[vertex as usize]);
        if vertices[0] == vertices[1] || vertices[1] == vertices[2] || vertices[2] == vertices[0] {
            continue;
        }
        let mut sources = triangle.sources.clone();
        for vertex in vertices {
            if let Some(collapsed_sources) = &collapsed_sources_by_vertex[vertex as usize] {
                sources = sorted_union(&sources, collapsed_sources);
            }
        }
        triangles.push(WorkTriangle {
            vertices,
            material: triangle.material,
            sources,
        });
        if let (Some(output_regions), Some(input_regions)) =
            (&mut triangle_regions, &work.triangle_regions)
        {
            output_regions.push(input_regions[triangle_index]);
        }
    }
    if triangles.is_empty() {
        return Err(Error::InvalidOutput(
            "remesh collapse would remove every triangle".into(),
        ));
    }

    let mut old_to_new = vec![u32::MAX; work.vertices.len()];
    let mut vertices =
        Vec::with_capacity(work.vertices.len() - removed.iter().filter(|&&v| v).count());
    let mut protected_vertices = if work.protected_vertices.is_some() {
        let mut protected = Vec::new();
        protected
            .try_reserve_exact(vertices.capacity())
            .map_err(|_| {
                Error::InvalidOutput("remesh collapse protected-vertex allocation failed".into())
            })?;
        Some(protected)
    } else {
        None
    };
    for (old, vertex) in work.vertices.iter().enumerate() {
        if removed[old] {
            continue;
        }
        old_to_new[old] = usize_to_u32("collapse output vertex", vertices.len())?;
        vertices.push(vertex.clone());
        if let (Some(output_protected), Some(input_protected)) =
            (&mut protected_vertices, &work.protected_vertices)
        {
            output_protected.push(input_protected[old]);
        }
    }
    for triangle in &mut triangles {
        triangle.vertices = triangle.vertices.map(|vertex| old_to_new[vertex as usize]);
        if triangle.vertices.contains(&u32::MAX) {
            return Err(Error::InvalidOutput(
                "remesh collapse retained a removed vertex reference".into(),
            ));
        }
    }
    work.vertices = vertices;
    work.triangles = triangles;
    work.protected_vertices = protected_vertices;
    work.triangle_regions = triangle_regions;
    Ok(())
}

#[derive(Clone)]
struct FlipCandidate {
    edge: [u32; 2],
    triangles: [u32; 2],
    replacement: [[u32; 3]; 2],
    sources: Vec<u32>,
    material: Option<u32>,
}

fn flip_edges(
    work: &mut WorkMesh,
    topology: &mut WorkTopology,
    source_projector: &SourceProjector<'_>,
    options: IsotropicRemeshOptions,
    contract: TopologyContract,
    constraint_runtime: &mut ConstraintRuntime,
) -> Result<(usize, RemeshRejectionCounts)> {
    let protected = topology.protected_vertices(work, options)?;
    constraint_runtime.check(work.vertices.len(), work.triangles.len())?;
    let mut rejections = RemeshRejectionCounts::default();
    let mut claimed = vec![false; work.vertices.len()];
    let mut selected = Vec::new();

    for edge in topology.edges.values() {
        let uses = topology.edges.uses(edge);
        if uses.len() != 2 || edge.non_manifold || edge.boundary {
            continue;
        }
        if let Some(kind) = flip_protection(edge, topology, &protected, options) {
            count_protection(&mut rejections, kind);
            continue;
        }
        if protected.caller.as_ref().is_some_and(|caller| {
            uses.iter()
                .any(|usage| caller[usage.opposite as usize])
        }) {
            count_protection(&mut rejections, ProtectionKind::CallerVertex);
            continue;
        }
        let Some(candidate) = build_flip_candidate(work, topology, edge, options)? else {
            rejections.no_quality_improvement += 1;
            continue;
        };
        let [a, b] = [uses[0].opposite, uses[1].opposite];
        if let Some(existing) = topology.edges.get(&sorted_edge(a, b))
            && existing.vertices != edge.vertices
        {
            rejections.existing_flip_diagonal += 1;
            continue;
        }
        let vertices = [edge.vertices[0], edge.vertices[1], a, b];
        if vertices.iter().any(|&vertex| claimed[vertex as usize]) {
            rejections.independent_set_conflict += 1;
            continue;
        }
        if !flip_geometry_is_valid(work, edge, &candidate, options.minimum_normal_cosine) {
            rejections.geometric_inversion += 1;
            continue;
        }
        if options.flip_surface == RemeshFlipSurfacePolicy::PreserveSampled
            && !flip_preserves_sampled_surface(work, &candidate, source_projector)
        {
            rejections.flip_surface_deviation += 1;
            continue;
        }
        for vertex in vertices {
            claimed[vertex as usize] = true;
        }
        selected.push(candidate);
    }

    if selected.is_empty() {
        return Ok((0, rejections));
    }
    let backup = work.clone();
    for flip in &selected {
        let first = flip.triangles[0] as usize;
        let second = flip.triangles[1] as usize;
        work.triangles[first] = WorkTriangle {
            vertices: flip.replacement[0],
            material: flip.material,
            sources: flip.sources.clone(),
        };
        work.triangles[second] = WorkTriangle {
            vertices: flip.replacement[1],
            material: flip.material,
            sources: flip.sources.clone(),
        };
    }
    let after = match WorkTopology::build(work, options.feature_angle_radians) {
        Ok(topology) => topology,
        Err(_) => {
            *work = backup;
            rejections.topology_contract += selected.len();
            return Ok((0, rejections));
        }
    };
    if contract.validate(&after, options).is_err() {
        *work = backup;
        rejections.topology_contract += selected.len();
        return Ok((0, rejections));
    }
    *topology = after;
    Ok((selected.len(), rejections))
}

fn flip_protection(
    edge: &WorkEdge,
    topology: &WorkTopology,
    protected: &ProtectedVertices,
    options: IsotropicRemeshOptions,
) -> Option<ProtectionKind> {
    if edge.non_manifold
        || topology.non_manifold_vertices[edge.vertices[0] as usize]
        || topology.non_manifold_vertices[edge.vertices[1] as usize]
    {
        return Some(ProtectionKind::NonManifold);
    }
    if edge.orientation_conflict {
        return Some(ProtectionKind::Orientation);
    }
    if edge.region_boundary {
        return Some(ProtectionKind::Region);
    }
    if edge.material_boundary {
        return Some(ProtectionKind::Material);
    }
    if edge.feature && options.features == RemeshFeaturePolicy::Preserve {
        return Some(ProtectionKind::Feature);
    }
    protected.rejection_for_edge(edge.vertices)
}

fn build_flip_candidate(
    work: &WorkMesh,
    topology: &WorkTopology,
    edge: &WorkEdge,
    options: IsotropicRemeshOptions,
) -> Result<Option<FlipCandidate>> {
    let uses = topology.edges.uses(edge);
    let first = uses[0];
    let second = uses[1];
    if (first.from < first.to) == (second.from < second.to) {
        return Ok(None);
    }

    let (forward, reverse) = if first.from == edge.vertices[0] {
        (first, second)
    } else {
        (second, first)
    };
    if forward.from != edge.vertices[0]
        || forward.to != edge.vertices[1]
        || reverse.from != edge.vertices[1]
        || reverse.to != edge.vertices[0]
    {
        return Err(Error::InvalidOutput(
            "remesh flip could not resolve opposed directed edge uses".into(),
        ));
    }
    let u = edge.vertices[0];
    let v = edge.vertices[1];
    let a = forward.opposite;
    let b = reverse.opposite;
    if a == b || [u, v].contains(&a) || [u, v].contains(&b) {
        return Ok(None);
    }
    let before = valence_energy(topology, [u, v, a, b]);
    let after = valence_energy_after_flip(topology, [u, v, a, b]);
    if after >= before {
        return Ok(None);
    }
    let new_length = work.vertices[a as usize]
        .position
        .as_dvec3()
        .distance(work.vertices[b as usize].position.as_dvec3());
    if new_length > f64::from(options.target_edge_length) * f64::from(options.split_threshold) {
        return Ok(None);
    }
    let first_triangle = &work.triangles[forward.triangle as usize];
    let second_triangle = &work.triangles[reverse.triangle as usize];
    if first_triangle.material != second_triangle.material {
        return Ok(None);
    }
    if let Some(regions) = &work.triangle_regions
        && regions[forward.triangle as usize] != regions[reverse.triangle as usize]
    {
        return Ok(None);
    }
    let sources = sorted_union(&first_triangle.sources, &second_triangle.sources);
    Ok(Some(FlipCandidate {
        edge: edge.vertices,
        triangles: [forward.triangle, reverse.triangle],
        replacement: [[a, b, v], [b, a, u]],
        sources,
        material: first_triangle.material,
    }))
}

fn valence_energy(topology: &WorkTopology, vertices: [u32; 4]) -> i64 {
    vertices
        .into_iter()
        .map(|vertex| {
            let valence = topology.neighbors[vertex as usize].len() as i64;
            let target = if topology.boundary_vertices[vertex as usize] {
                4_i64
            } else {
                6_i64
            };
            (valence - target).pow(2)
        })
        .sum()
}

fn valence_energy_after_flip(topology: &WorkTopology, [u, v, a, b]: [u32; 4]) -> i64 {
    [(u, -1_i64), (v, -1), (a, 1), (b, 1)]
        .into_iter()
        .map(|(vertex, delta)| {
            let valence = topology.neighbors[vertex as usize].len() as i64 + delta;
            let target = if topology.boundary_vertices[vertex as usize] {
                4_i64
            } else {
                6_i64
            };
            (valence - target).pow(2)
        })
        .sum()
}

fn flip_geometry_is_valid(
    work: &WorkMesh,
    edge: &WorkEdge,
    candidate: &FlipCandidate,
    minimum_normal_cosine: f32,
) -> bool {
    let first_old = triangle_positions(
        work,
        work.triangles[candidate.triangles[0] as usize].vertices,
    );
    let second_old = triangle_positions(
        work,
        work.triangles[candidate.triangles[1] as usize].vertices,
    );
    let first_new = triangle_positions(work, candidate.replacement[0]);
    let second_new = triangle_positions(work, candidate.replacement[1]);
    let Some(first_old_normal) = robust_triangle_normal(first_old) else {
        return false;
    };
    let Some(second_old_normal) = robust_triangle_normal(second_old) else {
        return false;
    };
    let old_normals = [first_old_normal, second_old_normal];
    for proposed in [first_new, second_new] {
        let Some(normal) = robust_triangle_normal(proposed) else {
            return false;
        };
        if old_normals
            .iter()
            .any(|old_normal| normal.dot(*old_normal) < f64::from(minimum_normal_cosine))
        {
            return false;
        }
    }
    debug_assert_eq!(candidate.edge, edge.vertices);
    true
}

/// Compare the same deterministic sampling rule on the old and proposed local
/// patches. Projected vertices alone do not protect the interior of a new
/// noncoplanar diagonal. Midpoints and centroids catch that common failure, but
/// this deliberately does not claim a continuous surface-distance certificate.
fn flip_preserves_sampled_surface(
    work: &WorkMesh,
    candidate: &FlipCandidate,
    source: &SourceProjector<'_>,
) -> bool {
    let old = candidate
        .triangles
        .map(|i| triangle_positions(work, work.triangles[i as usize].vertices));
    let proposed = candidate.replacement.map(|t| triangle_positions(work, t));
    let anchor = old[0][0].as_dvec3();
    let scale = old
        .iter()
        .flatten()
        .map(|p| (p.as_dvec3() - anchor).length())
        .fold(0.0_f64, f64::max);
    // Sample and measure in a local f64 frame, without rounding sample points
    // or barycentrics to f32. Translation must not enlarge the allowance.
    let allowance = 128.0 * f64::EPSILON * scale;
    let deviation = |patch: [[Vec3; 3]; 2]| {
        let mut maximum = 0.0_f64;
        for [a, b, c] in patch {
            let [a, b, c] = [a, b, c].map(|p| p.as_dvec3() - anchor);
            let samples = [
                (a + b) * 0.5,
                (b + c) * 0.5,
                (c + a) * 0.5,
                (a + b + c) / 3.0,
            ];
            for point in samples {
                let mut nearest = f64::INFINITY;
                for &index in &candidate.sources {
                    let [x, y, z] = source
                        .mesh
                        .triangle_vertices(index)
                        .map(|p| p.as_dvec3() - anchor);
                    nearest = nearest.min(sample_triangle_distance(point, x, y, z));
                }
                maximum = maximum.max(nearest);
            }
        }
        maximum
    };
    let before = deviation(old);
    let after = deviation(proposed);
    before.is_finite() && after.is_finite() && after <= before + allowance
}

fn sample_triangle_distance(p: glam::DVec3, a: glam::DVec3, b: glam::DVec3, c: glam::DVec3) -> f64 {
    let u = b - a;
    let v = c - a;
    let w = p - a;
    let n = u.cross(v);
    let nn = n.length_squared();
    if nn > 0.0 {
        let s = w.cross(v).dot(n) / nn;
        let t = u.cross(w).dot(n) / nn;
        if s >= 0.0 && t >= 0.0 && s + t <= 1.0 {
            return w.dot(n).abs() / nn.sqrt();
        }
    }
    [[a, b], [b, c], [c, a]]
        .into_iter()
        .map(|[a, b]| {
            let edge = b - a;
            let denominator = edge.length_squared();
            let t = if denominator > 0.0 {
                ((p - a).dot(edge) / denominator).clamp(0.0, 1.0)
            } else {
                0.0
            };
            (p - a - edge * t).length()
        })
        .fold(f64::INFINITY, f64::min)
}

fn relax_vertices(
    work: &mut WorkMesh,
    topology: &WorkTopology,
    source_projector: &SourceProjector<'_>,
    options: IsotropicRemeshOptions,
    constraint_runtime: &mut ConstraintRuntime,
    #[cfg(target_arch = "wasm32")] preview: Option<&mut Vec<u32>>,
) -> Result<(usize, RemeshRejectionCounts)> {
    if options.relaxation == 0.0 {
        return Ok((0, RemeshRejectionCounts::default()));
    }
    let protected = topology.protected_vertices(work, options)?;
    constraint_runtime.check(work.vertices.len(), work.triangles.len())?;
    let old_vertices = &work.vertices;
    let mut proposals = work.vertices.clone();
    let mut proposed = vec![false; work.vertices.len()];
    let mut rejections = RemeshRejectionCounts::default();

    let evaluate = |start: usize, positions: &mut [WorkVertex], moved: &mut [bool]| -> Result<usize> {
        let mut invalid = 0;
        for (offset, (destination, moved)) in positions.iter_mut().zip(moved).enumerate() {
            let vertex = start + offset;
            if protected.vertex_is_protected(vertex) {
                continue;
            }
            let neighbors = if topology.boundary_vertices[vertex] {
                if options.boundary != RemeshBoundaryPolicy::Remesh {
                    continue;
                }
                &topology.boundary_neighbors[vertex]
            } else {
                &topology.neighbors[vertex]
            };
            if neighbors.is_empty() {
                continue;
            }
            let centroid = neighbors
                .iter()
                .map(|&neighbor| old_vertices[neighbor as usize].position.as_dvec3())
                .sum::<glam::DVec3>()
                / neighbors.len() as f64;
            let proposal = old_vertices[vertex]
                .position
                .as_dvec3()
                .lerp(centroid, f64::from(options.relaxation))
                .as_vec3();
            let vertex_u32 = usize_to_u32("relaxation vertex", vertex)?;
            let source_triangles = incident_source_triangles(work, topology, vertex_u32);
            let projected = source_projector.project(
                proposal,
                &source_triangles,
                topology.boundary_vertices[vertex],
            )?;
            if !vertex_move_is_valid(
                work,
                topology,
                vertex_u32,
                projected.position,
                options.minimum_normal_cosine,
            ) {
                invalid += 1;
                continue;
            }
            let local_scale = neighbors
                .iter()
                .map(|&neighbor| {
                    old_vertices[vertex]
                        .position
                        .as_dvec3()
                        .distance(old_vertices[neighbor as usize].position.as_dvec3())
                })
                .fold(f64::from(options.target_edge_length), f64::max);
            if move_is_scale_significant(
                old_vertices[vertex].position,
                projected.position,
                local_scale,
            ) {
                *destination = projected;
                *moved = true;
            }
        }
        Ok(invalid)
    };

    // Every proposal reads the pre-stage mesh; face validation below still
    // sees all proposals together. Report errors in ascending source order.
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    let invalid = if proposals.len() >= 8_192 && rayon::current_num_threads() > 1 {
        use rayon::prelude::*;
        let chunks: Vec<Result<usize>> = proposals
            .par_chunks_mut(256)
            .zip(proposed.par_chunks_mut(256))
            .enumerate()
            .map(|(i, (positions, moved))| evaluate(i * 256, positions, moved))
            .collect();
        chunks.into_iter().sum::<Result<usize>>()?
    } else {
        evaluate(0, &mut proposals, &mut proposed)?
    };
    #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
    let invalid = evaluate(0, &mut proposals, &mut proposed)?;
    rejections.geometric_inversion += invalid;

    #[cfg(target_arch = "wasm32")]
    if let Some(plan) = preview {
        let words = old_vertices.len().checked_mul(8)
            .and_then(|n| work.triangles.len().checked_mul(4)?.checked_add(n))
            .and_then(|n| n.checked_add(2))
            .ok_or_else(|| Error::InvalidOutput("remesh preview size overflow".into()))?;
        plan.try_reserve_exact(words)
            .map_err(|_| Error::InvalidOutput("remesh preview allocation failed".into()))?;
        plan.push(usize_to_u32("remesh preview vertices", old_vertices.len())?);
        plan.push(usize_to_u32("remesh preview triangles", work.triangles.len())?);
        for ((old, new), &moves) in old_vertices.iter().zip(&proposals).zip(&proposed) {
            plan.extend(old.position.to_array().map(f32::to_bits));
            plan.push(u32::from(moves));
            plan.extend(new.position.to_array().map(f32::to_bits));
            plan.push(0);
        }
        // The GPU resolves the fixed point over this per-face truth table.
        // No WGSL floating-point rounding enters the original f64 predicate.
        for triangle in &work.triangles {
            let ids = triangle.vertices;
            let old = triangle_positions_from_vertices(old_vertices, ids);
            let mut invalid = 0_u32;
            for mask in 0..8 {
                let new = std::array::from_fn(|i| {
                    if mask & (1 << i) != 0 { proposals[ids[i] as usize].position } else { old[i] }
                });
                if !triangle_change_is_valid(old, new, options.minimum_normal_cosine) {
                    invalid |= 1 << mask;
                }
            }
            plan.extend(ids);
            plan.push(invalid);
        }
        return Ok((0, rejections));
    }

    // Individually safe simultaneous moves can still combine into one bad
    // facet. Reverting is monotonic and deterministic: every offending face
    // pins all three of its vertices back to their pre-stage values.
    loop {
        let mut revert = vec![false; work.vertices.len()];
        for triangle in &work.triangles {
            let old = triangle_positions_from_vertices(old_vertices, triangle.vertices);
            let new = triangle_positions_from_vertices(&proposals, triangle.vertices);
            if !triangle_change_is_valid(old, new, options.minimum_normal_cosine) {
                for vertex in triangle.vertices {
                    if proposed[vertex as usize] {
                        revert[vertex as usize] = true;
                    }
                }
            }
        }
        if !revert.iter().any(|&value| value) {
            break;
        }
        let mut changed = false;
        for vertex in 0..work.vertices.len() {
            if revert[vertex] && proposed[vertex] {
                proposals[vertex] = old_vertices[vertex].clone();
                proposed[vertex] = false;
                rejections.geometric_inversion += 1;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let moved = proposed.iter().filter(|&&value| value).count();
    work.vertices = proposals;
    Ok((moved, rejections))
}

fn vertex_move_is_valid(
    work: &WorkMesh,
    topology: &WorkTopology,
    vertex: u32,
    proposed: Vec3,
    minimum_normal_cosine: f32,
) -> bool {
    topology.incident_triangles[vertex as usize]
        .iter()
        .all(|&triangle_index| {
            let triangle = &work.triangles[triangle_index as usize];
            let old = triangle_positions(work, triangle.vertices);
            let new = triangle.vertices.map(|candidate| {
                if candidate == vertex {
                    proposed
                } else {
                    work.vertices[candidate as usize].position
                }
            });
            triangle_change_is_valid(old, new, minimum_normal_cosine)
        })
}

fn edge_source_triangles(work: &WorkMesh, uses: &[EdgeUse]) -> Vec<u32> {
    let mut sources = Vec::new();
    for usage in uses {
        sources = sorted_union(&sources, &work.triangles[usage.triangle as usize].sources);
    }
    sources
}

fn incident_source_triangles(work: &WorkMesh, topology: &WorkTopology, vertex: u32) -> Vec<u32> {
    let mut sources = Vec::new();
    for &triangle in &topology.incident_triangles[vertex as usize] {
        sources = sorted_union(&sources, &work.triangles[triangle as usize].sources);
    }
    sources
}

fn child_preserves_parent(parent: [Vec3; 3], child: [Vec3; 3], minimum_normal_cosine: f32) -> bool {
    let Some(parent_normal) = robust_triangle_normal(parent) else {
        return false;
    };
    let Some(child_normal) = robust_triangle_normal(child) else {
        return false;
    };
    parent_normal.dot(child_normal) >= f64::from(minimum_normal_cosine)
}

fn move_is_scale_significant(old: Vec3, new: Vec3, local_scale: f64) -> bool {
    let scale = local_scale.max(f64::from(f32::MIN_POSITIVE));
    let threshold = scale * (8.0 * f64::from(f32::EPSILON));
    old.as_dvec3().distance_squared(new.as_dvec3()) > threshold * threshold
}

// SourceProjector only projects onto immutable input faces that passed the
// relative-area test before any remeshing stages.
fn closest_source_barycentric(point: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let [point, a, b, c] = [point, a, b, c].map(Vec3::as_dvec3);
    let ab = b - a;
    let ac = c - a;
    let ap = point - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return Vec3::X;
    }
    let bp = point - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return Vec3::Y;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return close_barycentric(glam::DVec3::new(1.0 - v, v, 0.0));
    }
    let cp = point - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return Vec3::Z;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return close_barycentric(glam::DVec3::new(1.0 - w, 0.0, w));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return close_barycentric(glam::DVec3::new(0.0, 1.0 - w, w));
    }
    let denominator = va + vb + vc;
    if denominator == 0.0 || !denominator.is_finite() {
        let distances = [
            point.distance_squared(a),
            point.distance_squared(b),
            point.distance_squared(c),
        ];
        return if distances[0] <= distances[1] && distances[0] <= distances[2] {
            Vec3::X
        } else if distances[1] <= distances[2] {
            Vec3::Y
        } else {
            Vec3::Z
        };
    }
    let inverse = denominator.recip();
    let v = vb * inverse;
    let w = vc * inverse;
    close_barycentric(glam::DVec3::new(1.0 - v - w, v, w))
}

fn close_barycentric(weights: glam::DVec3) -> Vec3 {
    let weights = weights.max(glam::DVec3::ZERO);
    let total = weights.element_sum();
    if !total.is_finite() || total == 0.0 {
        return Vec3::X;
    }
    let mut first = (weights.x / total) as f32;
    let mut second = (weights.y / total) as f32;
    if first == 1.0 && second > 0.0 {
        second = 0.0;
    } else if second == 1.0 && first > 0.0 {
        first = 0.0;
    }
    if f64::from(first) + f64::from(second) > 1.0 {
        if first > 0.0 && (first <= second || second == 0.0) {
            first = downward_f32((1.0 - f64::from(second)).max(0.0));
        } else {
            second = downward_f32((1.0 - f64::from(first)).max(0.0));
        }
    }
    let prefix = first + second;
    let result = Vec3::new(first, second, 1.0 - prefix);
    debug_assert!(result.cmpge(Vec3::ZERO).all());
    debug_assert_eq!(result.x + result.y + result.z, 1.0);
    result
}

fn affine_triangle_position(positions: [Vec3; 3], barycentric: Vec3) -> glam::DVec3 {
    let [first, second, anchor] = positions.map(Vec3::as_dvec3);
    anchor
        + (first - anchor) * f64::from(barycentric.x)
        + (second - anchor) * f64::from(barycentric.y)
}

fn evaluate_attributes(
    attributes: &MeshAttributes,
    provenance: &[RemeshVertexProvenance],
) -> MeshAttributes {
    MeshAttributes {
        normals: attributes.normals.as_ref().map(|values| {
            provenance
                .iter()
                .map(|entry| weighted_direction(values, &entry.contributions))
                .collect()
        }),
        tangents: attributes.tangents.as_ref().map(|values| {
            provenance
                .iter()
                .map(|entry| weighted_tangent(values, &entry.contributions))
                .collect()
        }),
        tex_coords_0: attributes.tex_coords_0.as_ref().map(|values| {
            provenance
                .iter()
                .map(|entry| weighted_array(values, &entry.contributions))
                .collect()
        }),
        colors_0: attributes.colors_0.as_ref().map(|values| {
            provenance
                .iter()
                .map(|entry| weighted_array(values, &entry.contributions))
                .collect()
        }),
    }
}

fn weighted_array<const N: usize>(
    values: &[[f32; N]],
    contributions: &[RemeshVertexContribution],
) -> [f32; N] {
    if let [only] = contributions
        && only.weight == 1.0
    {
        return values[only.source_vertex as usize];
    }
    let anchor = contributions
        .last()
        .expect("every generated remesh vertex has source provenance");
    std::array::from_fn(|component| {
        let anchor_value = f64::from(values[anchor.source_vertex as usize][component]);
        let offset = contributions[..contributions.len() - 1]
            .iter()
            .map(|entry| {
                (f64::from(values[entry.source_vertex as usize][component]) - anchor_value)
                    * f64::from(entry.weight)
            })
            .sum::<f64>();
        (anchor_value + offset) as f32
    })
}

fn weighted_direction(values: &[[f32; 3]], contributions: &[RemeshVertexContribution]) -> [f32; 3] {
    Vec3::from(weighted_array(values, contributions))
        .normalize_or_zero()
        .to_array()
}

fn weighted_tangent(values: &[[f32; 4]], contributions: &[RemeshVertexContribution]) -> [f32; 4] {
    let weighted = weighted_array(values, contributions);
    let direction = Vec3::new(weighted[0], weighted[1], weighted[2]).normalize_or_zero();
    let representative = values[contributions[0].source_vertex as usize][3];
    let handedness = if weighted[3] == 0.0 {
        if representative == 0.0 {
            1.0
        } else {
            representative.signum()
        }
    } else {
        weighted[3].signum()
    };
    [direction.x, direction.y, direction.z, handedness]
}

fn consolidate_contributions(
    contributions: impl IntoIterator<Item = (u32, f32)>,
) -> Vec<RemeshVertexContribution> {
    let mut contributions = contributions
        .into_iter()
        .filter(|&(_, weight)| weight > 0.0)
        .collect::<Vec<_>>();
    contributions.sort_unstable_by_key(|&(source, _)| source);
    let mut consolidated = Vec::<(u32, f64)>::new();
    for (source_vertex, weight) in contributions {
        if let Some(last) = consolidated.last_mut()
            && last.0 == source_vertex
        {
            last.1 += f64::from(weight);
        } else {
            consolidated.push((source_vertex, f64::from(weight)));
        }
    }
    let total = consolidated.iter().map(|&(_, weight)| weight).sum::<f64>();
    debug_assert!(total.is_finite() && total > 0.0);
    if consolidated.len() == 1 {
        return vec![RemeshVertexContribution {
            source_vertex: consolidated[0].0,
            weight: 1.0,
        }];
    }

    let closing = consolidated.len() - 1;
    let mut result = consolidated
        .iter()
        .map(|&(source_vertex, weight)| RemeshVertexContribution {
            source_vertex,
            weight: (weight / total) as f32,
        })
        .collect::<Vec<_>>();

    // The final, highest-source contribution closes the public f32 partition.
    // Keep the exact f64 prefix at or below one as well, because geometry and
    // attributes are reconstructed by an affine formula anchored at that last
    // source. This makes the generated value a convex combination even when
    // independently rounded f32 barycentrics would sum slightly above one.
    for _ in 0..closing {
        let prefix_sum = result[..closing]
            .iter()
            .map(|entry| f64::from(entry.weight))
            .sum::<f64>();
        if prefix_sum <= 1.0 {
            break;
        }
        let adjust = result[..closing]
            .iter()
            .enumerate()
            .filter(|(_, entry)| entry.weight > 0.0)
            .min_by(|left, right| left.1.weight.total_cmp(&right.1.weight))
            .map(|(index, _)| index)
            .expect("a multi-source partition has a prefix");
        let current = result[adjust].weight;
        let reduced = downward_f32((f64::from(current) - (prefix_sum - 1.0)).max(0.0));
        result[adjust].weight = if reduced < current {
            reduced
        } else {
            next_down_nonnegative(current)
        };
    }
    debug_assert!(
        result[..closing]
            .iter()
            .map(|entry| f64::from(entry.weight))
            .sum::<f64>()
            <= 1.0
    );
    let prefix = result[..closing]
        .iter()
        .fold(0.0_f32, |sum, entry| sum + entry.weight);
    result[closing].weight = 1.0 - prefix;
    debug_assert!(result.iter().all(|entry| entry.weight >= 0.0));
    debug_assert_eq!(
        result.iter().fold(0.0_f32, |sum, entry| sum + entry.weight),
        1.0
    );
    result
}

fn next_down_nonnegative(value: f32) -> f32 {
    if value > 0.0 {
        f32::from_bits(value.to_bits() - 1)
    } else {
        0.0
    }
}

fn downward_f32(value: f64) -> f32 {
    let rounded = value as f32;
    if f64::from(rounded) > value {
        next_down_nonnegative(rounded)
    } else {
        rounded
    }
}

fn sorted_edge(first: u32, second: u32) -> [u32; 2] {
    if first <= second {
        [first, second]
    } else {
        [second, first]
    }
}

fn edge_length(work: &WorkMesh, [first, second]: [u32; 2]) -> f64 {
    work.vertices[first as usize]
        .position
        .as_dvec3()
        .distance(work.vertices[second as usize].position.as_dvec3())
}

fn robust_midpoint(first: Vec3, second: Vec3) -> Vec3 {
    ((first.as_dvec3() + second.as_dvec3()) * 0.5).as_vec3()
}

fn triangle_positions(work: &WorkMesh, triangle: [u32; 3]) -> [Vec3; 3] {
    triangle.map(|vertex| work.vertices[vertex as usize].position)
}

fn triangle_positions_from_vertices(vertices: &[WorkVertex], triangle: [u32; 3]) -> [Vec3; 3] {
    triangle.map(|vertex| vertices[vertex as usize].position)
}

fn robust_triangle_normal(positions: [Vec3; 3]) -> Option<glam::DVec3> {
    triangle_unit_normal_coordinates(positions.map(|position| position.to_array()))
}

fn triangle_change_is_valid(
    old: [Vec3; 3],
    proposed: [Vec3; 3],
    minimum_normal_cosine: f32,
) -> bool {
    let Some(old_normal) = robust_triangle_normal(old) else {
        return false;
    };
    let Some(proposed_normal) = robust_triangle_normal(proposed) else {
        return false;
    };
    old_normal.dot(proposed_normal) >= f64::from(minimum_normal_cosine)
}

fn sorted_intersection(left: &[u32], right: &[u32]) -> Vec<u32> {
    let mut result = Vec::new();
    let (mut left_index, mut right_index) = (0, 0);
    while left_index < left.len() && right_index < right.len() {
        match left[left_index].cmp(&right[right_index]) {
            Ordering::Less => left_index += 1,
            Ordering::Greater => right_index += 1,
            Ordering::Equal => {
                result.push(left[left_index]);
                left_index += 1;
                right_index += 1;
            }
        }
    }
    result
}

fn sorted_union(left: &[u32], right: &[u32]) -> Vec<u32> {
    let mut result = left.to_vec();
    result.extend_from_slice(right);
    result.sort_unstable();
    result.dedup();
    result
}

fn fan_is_connected(incident: &[u32], links: &[(u32, u32)]) -> bool {
    if incident.len() <= 1 {
        return true;
    }
    let mut parent = (0..incident.len()).collect::<Vec<_>>();
    for &(first, second) in links {
        let Ok(first) = incident.binary_search(&first) else {
            continue;
        };
        let Ok(second) = incident.binary_search(&second) else {
            continue;
        };
        union(&mut parent, first, second);
    }
    let root = find(&mut parent, 0);
    (1..incident.len()).all(|index| find(&mut parent, index) == root)
}

fn find(parent: &mut [usize], mut index: usize) -> usize {
    while parent[index] != index {
        parent[index] = parent[parent[index]];
        index = parent[index];
    }
    index
}

fn union(parent: &mut [usize], first: usize, second: usize) {
    let first = find(parent, first);
    let second = find(parent, second);
    if first != second {
        parent[second] = first;
    }
}

#[cfg(test)]
mod capacity_tests {
    use super::*;

    #[test]
    fn flip_fidelity_guard_is_translation_and_power_of_two_scale_equivariant() {
        for height in [0.0_f32, 1.0] {
            for scale in [
                // In f64: on macOS and Linux f32 `powi` gives zero below 2^-127.
                2.0_f64.powi(-145) as f32,
                2.0_f32.powi(-120),
                1.0,
                2.0_f32.powi(120),
            ] {
                for offset in [0.0_f32, scale * 32.0] {
                    let positions = [
                        [0.0, 0.0, 0.0],
                        [1.0, 0.0, 0.0],
                        [1.0, 1.0, height],
                        [0.0, 1.0, 0.0],
                    ]
                    .map(|p| p.map(|x| x * scale + offset));
                    assert!(positions.iter().flatten().all(|x| x.is_finite()));
                    let mesh = Mesh::new(positions.to_vec(), vec![[0, 1, 2], [0, 2, 3]]).unwrap();
                    let work = WorkMesh::from_mesh(
                        &mesh,
                        IsotropicRemeshConstraints::default(),
                        false,
                        false,
                    )
                    .unwrap();
                    let topology = WorkTopology::build(&work, 0.0).unwrap();
                    let source = SourceProjector::new(&mesh, &topology.edges).unwrap();
                    let mut candidate = FlipCandidate {
                        edge: [0, 2],
                        triangles: [0, 1],
                        replacement: [[1, 3, 2], [3, 1, 0]],
                        sources: vec![0, 1],
                        material: None,
                    };
                    assert_eq!(
                        flip_preserves_sampled_surface(&work, &candidate, &source),
                        height == 0.0,
                        "height={height}, scale={scale}, offset={offset}"
                    );
                    candidate.sources.clear();
                    assert!(!flip_preserves_sampled_surface(&work, &candidate, &source));
                }
            }
        }
    }

    #[test]
    fn fidelity_point_triangle_distance_handles_face_edge_corner_and_flat_targets() {
        use glam::DVec3;
        let a = DVec3::ZERO;
        let b = DVec3::X;
        let c = DVec3::Y;
        assert_eq!(
            sample_triangle_distance(DVec3::new(0.25, 0.25, 2.0), a, b, c),
            2.0
        );
        assert_eq!(sample_triangle_distance(-DVec3::X, a, b, c), 1.0);
        assert!(
            (sample_triangle_distance(DVec3::new(1.0, 1.0, 0.0), a, b, c) - 0.5_f64.sqrt()).abs()
                < 1e-14
        );
        assert_eq!(
            sample_triangle_distance(DVec3::new(1.0, 1.0, 0.0), a, b, 2.0 * b),
            1.0
        );
        assert_eq!(sample_triangle_distance(2.0 * DVec3::Z, a, a, a), 2.0);
    }

    const PERMUTATIONS: [[u32; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];

    #[test]
    fn maximum_translation_projection_closes_rounded_barycentrics_affinely() {
        let positions = vec![
            [f32::MAX, 0.0, 0.0],
            [f32::MAX, 1.0, 0.0],
            [f32::MAX, 0.0, 1.0],
        ];
        let proposal = Vec3::new(f32::MAX, 0.530_159_8, 0.159_926_19);
        for triangle in PERMUTATIONS {
            let mesh = Mesh::new(positions.clone(), vec![triangle]).unwrap();
            let work = WorkMesh::from_mesh(
                &mesh,
                IsotropicRemeshConstraints::default(),
                false,
                false,
            )
            .unwrap();
            let topology = WorkTopology::build(&work, 0.0).unwrap();
            let projected = SourceProjector::new(&mesh, &topology.edges)
                .unwrap()
                .project(proposal, &[0], false)
                .unwrap();
            assert!(projected.position.is_finite());
            assert_eq!(projected.position.x, f32::MAX);
            assert_eq!(
                projected
                    .provenance
                    .iter()
                    .fold(0.0_f32, |sum, entry| sum + entry.weight),
                1.0
            );
            assert!(projected.provenance.iter().all(|entry| entry.weight >= 0.0));
            let prefix = &projected.provenance[..projected.provenance.len() - 1];
            assert!(
                prefix
                    .iter()
                    .map(|entry| f64::from(entry.weight))
                    .sum::<f64>()
                    <= 1.0
            );
            assert_eq!(
                weighted_array(&positions, &projected.provenance),
                projected.position.to_array()
            );
            assert_eq!(
                weighted_array(&[[f32::MAX; 4]; 3], &projected.provenance),
                [f32::MAX; 4]
            );
        }

        let adversarial =
            consolidate_contributions([(0, 0.309_914_08), (1, 0.530_159_8), (2, 0.159_926_19)]);
        assert_eq!(
            adversarial
                .iter()
                .fold(0.0_f32, |sum, entry| sum + entry.weight),
            1.0
        );
        assert_eq!(
            weighted_array(&[[f32::MAX; 3]; 3], &adversarial),
            [f32::MAX; 3]
        );

        let near_vertex_delta = std::hint::black_box(2.0_f64.powi(-25));
        let near_vertex = close_barycentric(glam::DVec3::new(
            1.0 - near_vertex_delta,
            near_vertex_delta,
            0.0,
        ));
        assert_eq!(near_vertex, Vec3::X);
        assert_eq!(
            affine_triangle_position(
                [
                    Vec3::new(f32::MAX, 0.0, 0.0),
                    Vec3::new(-f32::MAX, 0.0, 0.0),
                    Vec3::ZERO,
                ],
                near_vertex,
            )
            .as_vec3(),
            Vec3::new(f32::MAX, 0.0, 0.0)
        );

        let minimum_subnormal = std::hint::black_box(f64::from(f32::from_bits(1)));
        let minimum_subnormal_near_vertex = close_barycentric(glam::DVec3::new(
            1.0 - minimum_subnormal,
            minimum_subnormal,
            0.0,
        ));
        assert_eq!(minimum_subnormal_near_vertex, Vec3::X);
    }

    #[test]
    fn complete_u32_index_domain_is_accepted_but_the_next_count_is_rejected() {
        assert!(ensure_index_domain_u64("test", U32_INDEX_DOMAIN_COUNT).is_ok());
        assert!(ensure_index_domain_u64("test", U32_INDEX_DOMAIN_COUNT + 1).is_err());
    }

    #[test]
    fn checked_identifier_conversion_rejects_the_first_unrepresentable_index() {
        assert_eq!(usize_to_u32("test", u32::MAX as usize).unwrap(), u32::MAX);
        #[cfg(target_pointer_width = "64")]
        assert!(usize_to_u32("test", u32::MAX as usize + 1).is_err());
    }
}
