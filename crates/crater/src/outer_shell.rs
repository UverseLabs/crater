//! Arrangement-backed regularized outer-shell extraction.
//!
//! This module treats a triangle soup as an integer or mod-2 surface chain.
//! It never caps an open chain, repairs source winding implicitly, or hides a
//! failed topology certificate.  The first retained implementation supports
//! the complete regularized boundary.  Exterior-connected boundary selection
//! remains a typed unsupported request until complement-cell connectivity is
//! available.

use std::collections::HashMap;
use std::mem::size_of;

use glam::{DVec3, Mat4};
use smallvec::SmallVec;
use thiserror::Error;

use crate::bvh::Bvh;
use crate::{
    AdjacencyBuildError, ArrangementError, ArrangementOptions, ArrangementVertexOccurrence, Bounds,
    ComponentConnectivity, EulerValidity, IntersectionError, Mesh, MeshAdjacency, MeshAttributes,
    MeshCollider, SelfMeshArrangement, TopologyReport,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OuterShellFillRule {
    Parity,
    NonZeroWinding,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OuterShellBoundarySelection {
    RegularizedBoundary,
    ExteriorConnectedBoundary,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OuterShellSemantics {
    pub fill_rule: OuterShellFillRule,
    pub boundary: OuterShellBoundarySelection,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum OuterShellClassificationStrategy {
    /// Classifies one representative per untouched consistently oriented
    /// component and falls back to exact per-facet classification otherwise.
    #[default]
    Auto,
    /// Exact same-result control path used for profiling and A/B validation.
    PerFacet,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OuterShellResource {
    CandidatePairs,
    IntersectionContacts,
    IntersectionGraphPoints,
    IntersectionGraphSegments,
    IntersectionCoplanarPolygonVertices,
    ArrangedVertices,
    ArrangedTriangles,
    ClassificationQueries,
    OutputVertices,
    OutputTriangles,
    ProvenanceRecords,
    WorkspaceBytes,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OuterShellResourceLimits {
    pub max_candidate_pairs: usize,
    pub max_arranged_vertices: usize,
    pub max_arranged_triangles: usize,
    pub max_classification_queries: usize,
    pub max_output_vertices: usize,
    pub max_output_triangles: usize,
    pub max_provenance_records: usize,
    pub max_workspace_bytes: usize,
}

impl Default for OuterShellResourceLimits {
    fn default() -> Self {
        Self {
            max_candidate_pairs: 8_000_000,
            max_arranged_vertices: 32_000_000,
            max_arranged_triangles: 64_000_000,
            max_classification_queries: 128_000_000,
            max_output_vertices: 32_000_000,
            max_output_triangles: 64_000_000,
            max_provenance_records: 128_000_000,
            #[cfg(any(target_arch = "wasm32", target_pointer_width = "32"))]
            max_workspace_bytes: 512 * 1024 * 1024,
            #[cfg(all(not(target_arch = "wasm32"), target_pointer_width = "64"))]
            max_workspace_bytes: 4 * 1024 * 1024 * 1024,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OuterShellOptions {
    pub arrangement: ArrangementOptions,
    pub classification_strategy: OuterShellClassificationStrategy,
    pub limits: OuterShellResourceLimits,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShellFacetContribution {
    pub source_triangle: u32,
    /// Signed orientation of this source contribution relative to the atomic
    /// facet owner. The emitted facet may subsequently reverse as recorded by
    /// [`ShellTriangleProvenance::output_reversed_from_owner`].
    pub coefficient: i32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShellTriangleProvenance {
    pub owner: u32,
    pub contributors: Vec<ShellFacetContribution>,
    pub output_reversed_from_owner: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OuterShellCertification {
    pub arrangement_complete: bool,
    pub fill_cycle_certified: bool,
    pub regularized_boundary_certified: bool,
    pub unbounded_cell_certified: bool,
    pub materialization_certified: bool,
    pub closed_oriented_two_manifold: bool,
    pub globally_self_intersection_free: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OuterShellReport {
    pub semantics: OuterShellSemantics,
    pub arranged_topology: TopologyReport,
    pub output_topology: TopologyReport,
    pub arranged_boundary_edges: usize,
    pub selected_atomic_facets: usize,
    pub discarded_atomic_facets: usize,
    pub classification_queries: usize,
    pub vertex_provenance: Vec<Vec<ArrangementVertexOccurrence>>,
    pub triangle_provenance: Vec<ShellTriangleProvenance>,
    pub source_triangle_outputs: Vec<Vec<u32>>,
    pub certification: OuterShellCertification,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OuterShellResult {
    pub mesh: Mesh,
    pub report: OuterShellReport,
}

#[derive(Debug, Error)]
pub enum OuterShellError {
    #[error(transparent)]
    Arrangement(#[from] ArrangementError),
    #[error("outer-shell input contains {count} degenerate arranged triangles")]
    DegenerateTriangles { count: usize },
    #[error(
        "the {fill_rule:?} arranged surface chain is not closed ({arranged_boundary_edges} boundary edges)"
    )]
    FillCycleNotClosed {
        fill_rule: OuterShellFillRule,
        arranged_boundary_edges: usize,
    },
    #[error("outer-shell resource {resource:?} requires {required}, exceeding limit {limit}")]
    ResourceLimit {
        resource: OuterShellResource,
        required: usize,
        limit: usize,
    },
    #[error("exterior-connected boundary selection requires complement-cell labeling")]
    ExteriorConnectedUnavailable,
    #[error("could not classify the two sides of arranged triangle {triangle}")]
    AmbiguousSideClassification { triangle: u32 },
    #[error("coincident arranged triangle {triangle} has a conflicting material")]
    MaterialConflict { triangle: u32 },
    #[error("exactly welded output vertex has conflicting {channel} values")]
    AttributeConflict { channel: &'static str },
    #[error(
        "outer-shell output is not a closed oriented two-manifold: boundary={boundary_edges}, non_manifold_edges={non_manifold_edges}, non_manifold_vertices={non_manifold_vertices}, orientation_conflicts={orientation_conflicts}, degenerates={degenerate_triangles}"
    )]
    InvalidOutputTopology {
        boundary_edges: usize,
        non_manifold_edges: usize,
        non_manifold_vertices: usize,
        orientation_conflicts: usize,
        degenerate_triangles: usize,
    },
    #[error("outer-shell output still contains an actionable self-contact")]
    OutputSelfIntersection,
    #[error("outer-shell allocation failed")]
    AllocationFailed,
    #[error(transparent)]
    Adjacency(#[from] AdjacencyBuildError),
    #[error(transparent)]
    Mesh(#[from] crate::Error),
}

type PositionKey = [u32; 3];
type TriangleGeometryKey = [PositionKey; 3];
type EdgeGeometryKey = [PositionKey; 2];

#[derive(Clone)]
struct AtomicFacetGroup {
    triangles: Vec<u32>,
}

#[derive(Clone)]
struct SelectedFacet {
    owner: u32,
    reversed: bool,
    contributors: Vec<ShellFacetContribution>,
}

pub(crate) struct CertifiedBoundaryMaterialization {
    pub mesh: Mesh,
    pub output_topology: TopologyReport,
    pub vertex_provenance: Vec<Vec<ArrangementVertexOccurrence>>,
    pub triangle_provenance: Vec<ShellTriangleProvenance>,
    pub source_triangle_outputs: Vec<Vec<u32>>,
}

pub(crate) struct BooleanProgramBoundary {
    pub materialization: CertifiedBoundaryMaterialization,
    pub arranged_topology: TopologyReport,
    pub arranged_boundary_edges: usize,
    pub selected_atomic_facets: usize,
    pub discarded_atomic_facets: usize,
    pub classification_queries: usize,
}

/// Extracts the strict regularized boundary of a triangle soup.
pub fn extract_outer_shell(
    mesh: &Mesh,
    semantics: OuterShellSemantics,
    options: OuterShellOptions,
) -> Result<OuterShellResult, OuterShellError> {
    MeshCollider::new(mesh).extract_outer_shell(semantics, options)
}

impl MeshCollider {
    /// Extracts an outer shell while reusing this collider's source BVH.
    pub fn extract_outer_shell(
        &self,
        semantics: OuterShellSemantics,
        options: OuterShellOptions,
    ) -> Result<OuterShellResult, OuterShellError> {
        if semantics.boundary == OuterShellBoundarySelection::ExteriorConnectedBoundary {
            return Err(OuterShellError::ExteriorConnectedUnavailable);
        }
        let options = strict_arrangement_options(options);
        let arrangement = self
            .arrange_self_intersection(Mat4::IDENTITY, options.arrangement)
            .map_err(map_arrangement_error)?;
        extract_arranged_outer_shell(self.mesh(), arrangement, semantics, options)
    }
}

fn strict_arrangement_options(mut options: OuterShellOptions) -> OuterShellOptions {
    options.arrangement.intersection.limits.max_candidate_pairs = options
        .arrangement
        .intersection
        .limits
        .max_candidate_pairs
        .min(options.limits.max_candidate_pairs);
    options.arrangement.intersection.coplanar = crate::IntersectionCoplanarPolicy::PairPolygons;
    options.arrangement.intersection.self_collision = crate::SelfCollisionFilter::DistinctTriangles;
    options.arrangement.intersection.absolute_tolerance = 0.0;
    options.arrangement.intersection.relative_tolerance = 0.0;
    options.arrangement.intersection.limits.max_workspace_bytes = options
        .arrangement
        .intersection
        .limits
        .max_workspace_bytes
        .min(options.limits.max_workspace_bytes);
    options.arrangement.limits.max_output_vertices_per_operand = options
        .arrangement
        .limits
        .max_output_vertices_per_operand
        .min(options.limits.max_arranged_vertices);
    options.arrangement.limits.max_output_triangles_per_operand = options
        .arrangement
        .limits
        .max_output_triangles_per_operand
        .min(options.limits.max_arranged_triangles);
    options
        .arrangement
        .limits
        .max_provenance_records_per_operand = options
        .arrangement
        .limits
        .max_provenance_records_per_operand
        .min(options.limits.max_provenance_records);
    options.arrangement.limits.max_workspace_bytes_per_operand = options
        .arrangement
        .limits
        .max_workspace_bytes_per_operand
        .min(options.limits.max_workspace_bytes);
    options
}

pub(crate) fn extract_boolean_program_boundary(
    source: &Mesh,
    inputs: &[Mesh],
    input_classification_indices: &[u32],
    source_triangle_inputs: &[u32],
    operations: &[crate::BooleanOperation],
    options: OuterShellOptions,
) -> Result<BooleanProgramBoundary, OuterShellError> {
    debug_assert_eq!(
        input_classification_indices.len(),
        operations.len().saturating_add(1)
    );
    debug_assert_eq!(source.triangle_count(), source_triangle_inputs.len());
    let options = strict_arrangement_options(options);
    let SelfMeshArrangement {
        arranged,
        contact_vertex_equivalence,
        ..
    } = MeshCollider::new(source)
        .arrange_self_intersection(Mat4::IDENTITY, options.arrangement)
        .map_err(map_arrangement_error)?;
    check_limit(
        OuterShellResource::ArrangedVertices,
        arranged.mesh.vertex_count(),
        options.limits.max_arranged_vertices,
    )?;
    check_limit(
        OuterShellResource::ArrangedTriangles,
        arranged.mesh.triangle_count(),
        options.limits.max_arranged_triangles,
    )?;
    let base_workspace = outer_workspace_bytes(&arranged.mesh)?;
    check_limit(
        OuterShellResource::WorkspaceBytes,
        base_workspace,
        options.limits.max_workspace_bytes,
    )?;
    let canonical_vertices =
        contact_vertex_canonical_map(arranged.mesh.vertex_count(), &contact_vertex_equivalence)?;
    let arranged_topology = arranged.mesh.topology_report();
    if arranged_topology.degenerate_triangles != 0 {
        return Err(OuterShellError::DegenerateTriangles {
            count: arranged_topology.degenerate_triangles,
        });
    }
    // Every eligible operand is independently a parity cycle. Their combined
    // arrangement must therefore remain a parity cycle as well. This catches
    // incomplete intersection embedding before expression evaluation.
    let arranged_boundary_edges = fill_boundary_edges(
        &arranged.mesh,
        &canonical_vertices,
        OuterShellFillRule::Parity,
    )?;
    if arranged_boundary_edges != 0 {
        return Err(OuterShellError::FillCycleNotClosed {
            fill_rule: OuterShellFillRule::Parity,
            arranged_boundary_edges,
        });
    }
    let groups = atomic_facet_groups(&arranged.mesh, &canonical_vertices, options.limits)?;
    let mut classification_bvhs = Vec::new();
    classification_bvhs
        .try_reserve_exact(inputs.len())
        .map_err(|_| OuterShellError::AllocationFailed)?;
    let mut bvh_bytes = 0_usize;
    for input in inputs {
        let bvh = Bvh::build_for_queries(input);
        bvh_bytes = bvh_bytes
            .checked_add(bvh.byte_size())
            .ok_or(OuterShellError::AllocationFailed)?;
        let combined_workspace = base_workspace
            .checked_add(bvh_bytes)
            .ok_or(OuterShellError::AllocationFailed)?;
        check_limit(
            OuterShellResource::WorkspaceBytes,
            combined_workspace,
            options.limits.max_workspace_bytes,
        )?;
        classification_bvhs.push(bvh);
    }
    let mut classification_queries = 0;
    let mut classification_scratch =
        BooleanProgramClassificationScratch::new(input_classification_indices.len(), inputs.len())?;
    let mut selected = Vec::new();
    selected
        .try_reserve_exact(groups.len())
        .map_err(|_| OuterShellError::AllocationFailed)?;
    for group in &groups {
        if let Some(facet) = classify_boolean_program_group(
            &arranged,
            &canonical_vertices,
            group,
            source,
            inputs,
            &classification_bvhs,
            input_classification_indices,
            source_triangle_inputs,
            operations,
            &mut classification_scratch,
            &mut classification_queries,
            options.limits,
        )? {
            selected.push(facet);
        }
    }
    check_limit(
        OuterShellResource::OutputTriangles,
        selected.len(),
        options.limits.max_output_triangles,
    )?;
    let materialization = certify_selected_boundary(
        &arranged,
        &contact_vertex_equivalence,
        &selected,
        source,
        options,
        false,
    )?;
    Ok(BooleanProgramBoundary {
        materialization,
        arranged_topology,
        arranged_boundary_edges,
        selected_atomic_facets: selected.len(),
        discarded_atomic_facets: groups.len().saturating_sub(selected.len()),
        classification_queries,
    })
}

fn extract_arranged_outer_shell(
    source: &Mesh,
    arrangement: SelfMeshArrangement,
    semantics: OuterShellSemantics,
    options: OuterShellOptions,
) -> Result<OuterShellResult, OuterShellError> {
    let SelfMeshArrangement {
        arranged,
        contact_vertex_equivalence,
        diagnostics,
    } = arrangement;
    check_limit(
        OuterShellResource::ArrangedVertices,
        arranged.mesh.vertex_count(),
        options.limits.max_arranged_vertices,
    )?;
    check_limit(
        OuterShellResource::ArrangedTriangles,
        arranged.mesh.triangle_count(),
        options.limits.max_arranged_triangles,
    )?;
    preflight_outer_workspace(&arranged.mesh, options.limits)?;
    let canonical_vertices =
        contact_vertex_canonical_map(arranged.mesh.vertex_count(), &contact_vertex_equivalence)?;
    let arranged_topology = arranged.mesh.topology_report();
    if arranged_topology.degenerate_triangles != 0 {
        return Err(OuterShellError::DegenerateTriangles {
            count: arranged_topology.degenerate_triangles,
        });
    }
    let arranged_boundary_edges =
        fill_boundary_edges(&arranged.mesh, &canonical_vertices, semantics.fill_rule)?;
    if arranged_boundary_edges != 0 {
        return Err(OuterShellError::FillCycleNotClosed {
            fill_rule: semantics.fill_rule,
            arranged_boundary_edges,
        });
    }

    let groups = atomic_facet_groups(&arranged.mesh, &canonical_vertices, options.limits)?;
    let classification_bvh = Bvh::build_for_queries(&arranged.mesh);
    check_limit(
        OuterShellResource::WorkspaceBytes,
        classification_bvh.byte_size(),
        options.limits.max_workspace_bytes,
    )?;
    let component_fast_path = options.classification_strategy
        == OuterShellClassificationStrategy::Auto
        && diagnostics.split_source_triangles_a == 0
        && contact_vertex_equivalence.is_empty()
        && arranged_topology.boundary_edges == 0
        && arranged_topology.non_manifold_edges == 0
        && arranged_topology.orientation_conflicts == 0
        && groups.iter().all(|group| group.triangles.len() == 1);
    let components = component_fast_path.then(|| {
        arranged
            .mesh
            .connected_components(ComponentConnectivity::Edge)
    });
    let mut classification_queries = 0;
    let mut selected = Vec::new();
    selected
        .try_reserve_exact(groups.len())
        .map_err(|_| OuterShellError::AllocationFailed)?;
    if let Some(components) = components {
        let mut representative_groups = Vec::new();
        representative_groups
            .try_reserve_exact(components.component_count())
            .map_err(|_| OuterShellError::AllocationFailed)?;
        representative_groups.resize(components.component_count(), usize::MAX);
        for (group_index, group) in groups.iter().enumerate() {
            let triangle = group.triangles[0] as usize;
            let component = components.triangle_components()[triangle] as usize;
            representative_groups[component] = representative_groups[component].min(group_index);
        }
        let mut component_selection = Vec::new();
        component_selection
            .try_reserve_exact(components.component_count())
            .map_err(|_| OuterShellError::AllocationFailed)?;
        for group_index in representative_groups {
            let selection = classify_group(
                &arranged,
                &canonical_vertices,
                &classification_bvh,
                &groups[group_index],
                semantics.fill_rule,
                &mut classification_queries,
                options.limits,
            )?;
            component_selection.push(selection.map(|facet| facet.reversed));
        }
        for group in &groups {
            let component = components.triangle_components()[group.triangles[0] as usize] as usize;
            if let Some(reversed) = component_selection[component] {
                validate_selected_group(&arranged, &canonical_vertices, group)?;
                selected.push(select_group(
                    &arranged,
                    &canonical_vertices,
                    group,
                    reversed,
                )?);
            }
        }
    } else {
        for group in &groups {
            if let Some(facet) = classify_group(
                &arranged,
                &canonical_vertices,
                &classification_bvh,
                group,
                semantics.fill_rule,
                &mut classification_queries,
                options.limits,
            )? {
                selected.push(facet);
            }
        }
    }
    check_limit(
        OuterShellResource::OutputTriangles,
        selected.len(),
        options.limits.max_output_triangles,
    )?;
    let materialization = certify_selected_boundary(
        &arranged,
        &contact_vertex_equivalence,
        &selected,
        source,
        options,
        component_fast_path,
    )?;
    let report = OuterShellReport {
        semantics,
        arranged_topology,
        output_topology: materialization.output_topology,
        arranged_boundary_edges,
        selected_atomic_facets: selected.len(),
        discarded_atomic_facets: groups.len().saturating_sub(selected.len()),
        classification_queries,
        vertex_provenance: materialization.vertex_provenance,
        triangle_provenance: materialization.triangle_provenance,
        source_triangle_outputs: materialization.source_triangle_outputs,
        certification: OuterShellCertification {
            arrangement_complete: true,
            fill_cycle_certified: true,
            regularized_boundary_certified: true,
            unbounded_cell_certified: false,
            materialization_certified: true,
            closed_oriented_two_manifold: true,
            globally_self_intersection_free: true,
        },
    };
    Ok(OuterShellResult {
        mesh: materialization.mesh,
        report,
    })
}

fn certify_selected_boundary(
    arranged: &crate::ArrangedMesh,
    contact_vertex_equivalence: &[Vec<u32>],
    selected: &[SelectedFacet],
    source: &Mesh,
    options: OuterShellOptions,
    skip_self_intersection_audit: bool,
) -> Result<CertifiedBoundaryMaterialization, OuterShellError> {
    let provenance_upper_bound = arranged
        .vertex_provenance
        .iter()
        .try_fold(arranged.mesh.triangle_count(), |total, occurrences| {
            total.checked_add(occurrences.len())
        })
        .ok_or(OuterShellError::AllocationFailed)?;
    check_limit(
        OuterShellResource::ProvenanceRecords,
        provenance_upper_bound,
        options.limits.max_provenance_records,
    )?;

    let (mesh, triangle_provenance, source_triangle_outputs, vertex_provenance) =
        materialize_selected(
            arranged,
            contact_vertex_equivalence,
            selected,
            source,
            options.limits,
        )?;
    let provenance_records = triangle_provenance
        .iter()
        .map(|entry| entry.contributors.len())
        .sum::<usize>()
        .checked_add(vertex_provenance.iter().map(Vec::len).sum::<usize>())
        .ok_or(OuterShellError::AllocationFailed)?;
    check_limit(
        OuterShellResource::ProvenanceRecords,
        provenance_records,
        options.limits.max_provenance_records,
    )?;

    let output_topology = mesh.topology_report();
    let output_adjacency = MeshAdjacency::build(&mesh)?;
    let output_euler = output_adjacency.euler_characteristic();
    let non_manifold_vertices = output_adjacency.non_manifold_vertices().len();
    let closed = mesh.triangle_count() == 0
        || matches!(output_euler.validity, EulerValidity::ClosedManifold);
    if !closed {
        return Err(OuterShellError::InvalidOutputTopology {
            boundary_edges: output_topology.boundary_edges,
            non_manifold_edges: output_topology.non_manifold_edges,
            non_manifold_vertices,
            orientation_conflicts: output_topology.orientation_conflicts,
            degenerate_triangles: output_topology.degenerate_triangles,
        });
    }
    let self_intersection_free = if mesh.triangle_count() == 0 || skip_self_intersection_audit {
        true
    } else {
        let mut audit_options = options.arrangement.intersection;
        audit_options.coplanar = crate::IntersectionCoplanarPolicy::PairPolygonsAndBoundary;
        audit_options.self_collision = crate::SelfCollisionFilter::ExcludeSharedVertex;
        MeshCollider::new(&mesh)
            .trace_self_intersection(Mat4::IDENTITY, audit_options)
            .map_err(|error| map_arrangement_error(ArrangementError::Intersection(error)))?
            .is_empty()
    };
    if !self_intersection_free {
        return Err(OuterShellError::OutputSelfIntersection);
    }
    Ok(CertifiedBoundaryMaterialization {
        mesh,
        output_topology,
        vertex_provenance,
        triangle_provenance,
        source_triangle_outputs,
    })
}

impl From<IntersectionError> for OuterShellError {
    fn from(error: IntersectionError) -> Self {
        OuterShellError::Arrangement(ArrangementError::Intersection(error))
    }
}

fn map_arrangement_error(error: ArrangementError) -> OuterShellError {
    match error {
        ArrangementError::Intersection(IntersectionError::LimitExceeded {
            resource: "candidate pairs",
            required,
            limit,
        }) => OuterShellError::ResourceLimit {
            resource: OuterShellResource::CandidatePairs,
            required,
            limit,
        },
        ArrangementError::Intersection(IntersectionError::LimitExceeded {
            resource: "triangle contacts",
            required,
            limit,
        }) => OuterShellError::ResourceLimit {
            resource: OuterShellResource::IntersectionContacts,
            required,
            limit,
        },
        ArrangementError::Intersection(IntersectionError::LimitExceeded {
            resource: "graph points",
            required,
            limit,
        }) => OuterShellError::ResourceLimit {
            resource: OuterShellResource::IntersectionGraphPoints,
            required,
            limit,
        },
        ArrangementError::Intersection(IntersectionError::LimitExceeded {
            resource: "graph segments" | "graph paths",
            required,
            limit,
        }) => OuterShellError::ResourceLimit {
            resource: OuterShellResource::IntersectionGraphSegments,
            required,
            limit,
        },
        ArrangementError::Intersection(IntersectionError::LimitExceeded {
            resource: "coplanar polygon vertices",
            required,
            limit,
        }) => OuterShellError::ResourceLimit {
            resource: OuterShellResource::IntersectionCoplanarPolygonVertices,
            required,
            limit,
        },
        ArrangementError::Intersection(IntersectionError::LimitExceeded {
            resource: "provenance records",
            required,
            limit,
        }) => OuterShellError::ResourceLimit {
            resource: OuterShellResource::ProvenanceRecords,
            required,
            limit,
        },
        ArrangementError::Intersection(IntersectionError::LimitExceeded {
            resource: "workspace bytes",
            required,
            limit,
        })
        | ArrangementError::LimitExceeded {
            resource: "workspace bytes per operand",
            required,
            limit,
        } => OuterShellError::ResourceLimit {
            resource: OuterShellResource::WorkspaceBytes,
            required,
            limit,
        },
        ArrangementError::LimitExceeded {
            resource: "output vertices per operand",
            required,
            limit,
        } => OuterShellError::ResourceLimit {
            resource: OuterShellResource::ArrangedVertices,
            required,
            limit,
        },
        ArrangementError::LimitExceeded {
            resource: "output triangles per operand",
            required,
            limit,
        } => OuterShellError::ResourceLimit {
            resource: OuterShellResource::ArrangedTriangles,
            required,
            limit,
        },
        ArrangementError::LimitExceeded {
            resource:
                "provenance records per operand" | "contact vertex equivalence records per operand",
            required,
            limit,
        } => OuterShellError::ResourceLimit {
            resource: OuterShellResource::ProvenanceRecords,
            required,
            limit,
        },
        error => OuterShellError::Arrangement(error),
    }
}

fn check_limit(
    resource: OuterShellResource,
    required: usize,
    limit: usize,
) -> Result<(), OuterShellError> {
    if required > limit {
        Err(OuterShellError::ResourceLimit {
            resource,
            required,
            limit,
        })
    } else {
        Ok(())
    }
}

fn preflight_outer_workspace(
    mesh: &Mesh,
    limits: OuterShellResourceLimits,
) -> Result<(), OuterShellError> {
    let required = outer_workspace_bytes(mesh)?;
    check_limit(
        OuterShellResource::WorkspaceBytes,
        required,
        limits.max_workspace_bytes,
    )
}

fn outer_workspace_bytes(mesh: &Mesh) -> Result<usize, OuterShellError> {
    // Conservative peak covering canonical maps, edge/facet hash tables,
    // classification acceleration, component labels, materialization maps,
    // provenance scratch, and the final adjacency audit. Lower-level
    // arrangement workspace is independently clamped to the same limit.
    let triangle_bytes = mesh
        .triangle_count()
        .checked_mul(1_024)
        .ok_or(OuterShellError::AllocationFailed)?;
    let vertex_bytes = mesh
        .vertex_count()
        .checked_mul(512)
        .ok_or(OuterShellError::AllocationFailed)?;
    triangle_bytes
        .checked_add(vertex_bytes)
        .ok_or(OuterShellError::AllocationFailed)
}

fn contact_vertex_canonical_map(
    vertex_count: usize,
    equivalence: &[Vec<u32>],
) -> Result<Vec<u32>, OuterShellError> {
    let mut canonical = Vec::new();
    canonical
        .try_reserve_exact(vertex_count)
        .map_err(|_| OuterShellError::AllocationFailed)?;
    canonical.extend(
        0..u32::try_from(vertex_count).map_err(|_| OuterShellError::ResourceLimit {
            resource: OuterShellResource::ArrangedVertices,
            required: vertex_count,
            limit: u32::MAX as usize,
        })?,
    );
    for group in equivalence {
        let Some(&representative) = group.first() else {
            continue;
        };
        for &vertex in group {
            canonical[vertex as usize] = representative;
        }
    }
    Ok(canonical)
}

fn fill_boundary_edges(
    mesh: &Mesh,
    canonical_vertices: &[u32],
    fill_rule: OuterShellFillRule,
) -> Result<usize, OuterShellError> {
    let capacity = mesh
        .triangle_count()
        .checked_mul(3)
        .ok_or(OuterShellError::AllocationFailed)?;
    let mut edges = HashMap::<EdgeGeometryKey, (u32, i32)>::new();
    edges
        .try_reserve(capacity)
        .map_err(|_| OuterShellError::AllocationFailed)?;
    for triangle in mesh.triangles() {
        for (from, to) in [
            (triangle[0], triangle[1]),
            (triangle[1], triangle[2]),
            (triangle[2], triangle[0]),
        ] {
            let from = canonical_position_key(mesh, canonical_vertices, from);
            let to = canonical_position_key(mesh, canonical_vertices, to);
            let (key, direction) = if from <= to {
                ([from, to], 1)
            } else {
                ([to, from], -1)
            };
            let entry = edges.entry(key).or_default();
            entry.0 = entry.0.saturating_add(1);
            entry.1 = entry.1.saturating_add(direction);
        }
    }
    Ok(edges
        .values()
        .filter(|&&(count, balance)| match fill_rule {
            OuterShellFillRule::Parity => count % 2 != 0,
            OuterShellFillRule::NonZeroWinding => balance != 0,
        })
        .count())
}

fn atomic_facet_groups(
    mesh: &Mesh,
    canonical_vertices: &[u32],
    limits: OuterShellResourceLimits,
) -> Result<Vec<AtomicFacetGroup>, OuterShellError> {
    let mut group_ids = HashMap::<TriangleGeometryKey, usize>::new();
    group_ids
        .try_reserve(mesh.triangle_count())
        .map_err(|_| OuterShellError::AllocationFailed)?;
    let mut groups = Vec::<AtomicFacetGroup>::new();
    groups
        .try_reserve(mesh.triangle_count())
        .map_err(|_| OuterShellError::AllocationFailed)?;
    for (triangle, &indices) in mesh.triangles().iter().enumerate() {
        let key = triangle_geometry_key_canonical(mesh, canonical_vertices, indices);
        let group = if let Some(&group) = group_ids.get(&key) {
            group
        } else {
            let group = groups.len();
            groups.push(AtomicFacetGroup {
                triangles: Vec::new(),
            });
            group_ids.insert(key, group);
            group
        };
        groups[group]
            .triangles
            .try_reserve(1)
            .map_err(|_| OuterShellError::AllocationFailed)?;
        groups[group]
            .triangles
            .push(
                u32::try_from(triangle).map_err(|_| OuterShellError::ResourceLimit {
                    resource: OuterShellResource::ArrangedTriangles,
                    required: triangle.saturating_add(1),
                    limit: u32::MAX as usize,
                })?,
            );
    }
    groups.sort_unstable_by_key(|group| group.triangles[0]);
    let logical_bytes = group_ids
        .len()
        .checked_mul(size_of::<TriangleGeometryKey>() + size_of::<usize>() + 2 * size_of::<usize>())
        .and_then(|bytes| {
            bytes.checked_add(groups.len().checked_mul(size_of::<AtomicFacetGroup>())?)
        })
        .and_then(|bytes| bytes.checked_add(mesh.triangle_count().checked_mul(size_of::<u32>())?))
        .ok_or(OuterShellError::AllocationFailed)?;
    check_limit(
        OuterShellResource::WorkspaceBytes,
        logical_bytes,
        limits.max_workspace_bytes,
    )?;
    Ok(groups)
}

fn classify_group(
    arranged: &crate::ArrangedMesh,
    canonical_vertices: &[u32],
    classification_bvh: &Bvh,
    group: &AtomicFacetGroup,
    fill_rule: OuterShellFillRule,
    classification_queries: &mut usize,
    limits: OuterShellResourceLimits,
) -> Result<Option<SelectedFacet>, OuterShellError> {
    let owner = group.triangles[0];
    let owner_indices = arranged.mesh.triangles()[owner as usize];
    let positions = owner_indices.map(|vertex| arranged.mesh.vertices()[vertex as usize]);
    let mut selected = select_group(arranged, canonical_vertices, group, false)?;
    let signed_multiplicity = selected
        .contributors
        .iter()
        .map(|entry| i64::from(entry.coefficient))
        .sum::<i64>();
    for multiplier in [1.0, 8.0, 64.0, 512.0, 4_096.0] {
        let Some((minus, plus)) = side_points(positions, multiplier) else {
            continue;
        };
        let required = classification_queries
            .checked_add(2)
            .ok_or(OuterShellError::AllocationFailed)?;
        check_limit(
            OuterShellResource::ClassificationQueries,
            required,
            limits.max_classification_queries,
        )?;
        *classification_queries = required;
        let Some(minus_crossings) =
            classification_crossings(&arranged.mesh, classification_bvh, minus)
        else {
            continue;
        };
        let Some(plus_crossings) =
            classification_crossings(&arranged.mesh, classification_bvh, plus)
        else {
            continue;
        };
        let (minus_inside, plus_inside) = match fill_rule {
            OuterShellFillRule::Parity => {
                let observed_delta = (minus_crossings.total ^ plus_crossings.total) & 1;
                let expected_delta = group.triangles.len() as u64 & 1;
                if observed_delta != expected_delta {
                    continue;
                }
                (
                    minus_crossings.total & 1 == 1,
                    plus_crossings.total & 1 == 1,
                )
            }
            OuterShellFillRule::NonZeroWinding => {
                if plus_crossings.signed - minus_crossings.signed != -signed_multiplicity {
                    continue;
                }
                (minus_crossings.signed != 0, plus_crossings.signed != 0)
            }
        };
        if minus_inside == plus_inside {
            return Ok(None);
        }
        validate_selected_group(arranged, canonical_vertices, group)?;
        selected.reversed = !minus_inside && plus_inside;
        return Ok(Some(selected));
    }
    Err(OuterShellError::AmbiguousSideClassification { triangle: owner })
}

struct BooleanProgramClassificationScratch {
    operand_toggles: Vec<bool>,
    minus_inside: Vec<bool>,
    plus_inside: Vec<bool>,
    unique_occupancy: Vec<Option<(bool, bool)>>,
}

impl BooleanProgramClassificationScratch {
    fn new(operand_count: usize, unique_input_count: usize) -> Result<Self, OuterShellError> {
        let allocate_bools = |count| {
            let mut values = Vec::new();
            values
                .try_reserve_exact(count)
                .map_err(|_| OuterShellError::AllocationFailed)?;
            Ok::<_, OuterShellError>(values)
        };
        let mut operand_toggles = allocate_bools(operand_count)?;
        operand_toggles.resize(operand_count, false);
        let mut unique_occupancy = Vec::new();
        unique_occupancy
            .try_reserve_exact(unique_input_count)
            .map_err(|_| OuterShellError::AllocationFailed)?;
        unique_occupancy.resize(unique_input_count, None);
        Ok(Self {
            operand_toggles,
            minus_inside: allocate_bools(operand_count)?,
            plus_inside: allocate_bools(operand_count)?,
            unique_occupancy,
        })
    }

    fn begin_group(&mut self) {
        self.operand_toggles.fill(false);
    }

    fn begin_attempt(&mut self) {
        self.minus_inside.clear();
        self.plus_inside.clear();
        self.unique_occupancy.fill(None);
    }
}

#[allow(clippy::too_many_arguments)]
fn classify_boolean_program_group(
    arranged: &crate::ArrangedMesh,
    canonical_vertices: &[u32],
    group: &AtomicFacetGroup,
    source: &Mesh,
    inputs: &[Mesh],
    classification_bvhs: &[Bvh],
    input_classification_indices: &[u32],
    source_triangle_inputs: &[u32],
    operations: &[crate::BooleanOperation],
    scratch: &mut BooleanProgramClassificationScratch,
    classification_queries: &mut usize,
    limits: OuterShellResourceLimits,
) -> Result<Option<SelectedFacet>, OuterShellError> {
    let owner = group.triangles[0];
    let owner_indices = arranged.mesh.triangles()[owner as usize];
    let source_triangle = arranged.triangle_provenance[owner as usize].source_triangle;
    let Some(classification_points) =
        source_relative_triangle_points(arranged, owner_indices, source, source_triangle)
    else {
        return Err(OuterShellError::AmbiguousSideClassification { triangle: owner });
    };
    scratch.begin_group();
    for &triangle in &group.triangles {
        let source_triangle =
            arranged.triangle_provenance[triangle as usize].source_triangle as usize;
        let input = source_triangle_inputs[source_triangle] as usize;
        scratch.operand_toggles[input] = !scratch.operand_toggles[input];
    }
    for multiplier in [1.0, 8.0, 64.0, 512.0, 4_096.0] {
        let Some((minus, plus)) = side_points_f64(classification_points, multiplier) else {
            continue;
        };
        let query_increment = inputs
            .len()
            .checked_mul(2)
            .ok_or(OuterShellError::AllocationFailed)?;
        let required = classification_queries
            .checked_add(query_increment)
            .ok_or(OuterShellError::AllocationFailed)?;
        check_limit(
            OuterShellResource::ClassificationQueries,
            required,
            limits.max_classification_queries,
        )?;
        *classification_queries = required;
        scratch.begin_attempt();
        let mut certified = true;
        for (input_index, &expected_toggle) in scratch.operand_toggles.iter().enumerate() {
            let unique_input = input_classification_indices[input_index] as usize;
            let (minus_value, plus_value) =
                if let Some(values) = scratch.unique_occupancy[unique_input] {
                    values
                } else {
                    let Some(minus_crossings) = classification_crossings(
                        &inputs[unique_input],
                        &classification_bvhs[unique_input],
                        minus,
                    ) else {
                        certified = false;
                        break;
                    };
                    let Some(plus_crossings) = classification_crossings(
                        &inputs[unique_input],
                        &classification_bvhs[unique_input],
                        plus,
                    ) else {
                        certified = false;
                        break;
                    };
                    let values = (
                        minus_crossings.total & 1 == 1,
                        plus_crossings.total & 1 == 1,
                    );
                    scratch.unique_occupancy[unique_input] = Some(values);
                    values
                };
            if minus_value ^ plus_value != expected_toggle {
                certified = false;
                break;
            }
            scratch.minus_inside.push(minus_value);
            scratch.plus_inside.push(plus_value);
        }
        if !certified {
            continue;
        }
        let (minus_result, plus_result, owner_input) = evaluate_boolean_program_boundary(
            &scratch.minus_inside,
            &scratch.plus_inside,
            operations,
        );
        if minus_result == plus_result {
            return Ok(None);
        }
        let owner_input =
            owner_input.ok_or(OuterShellError::AmbiguousSideClassification { triangle: owner })?;
        let selected_owner = group
            .triangles
            .iter()
            .copied()
            .find(|&triangle| {
                let source_triangle =
                    arranged.triangle_provenance[triangle as usize].source_triangle as usize;
                source_triangle_inputs[source_triangle] as usize == owner_input
            })
            .ok_or(OuterShellError::AmbiguousSideClassification { triangle: owner })?;
        validate_boolean_program_selected_group(
            arranged,
            canonical_vertices,
            group,
            selected_owner,
            owner_input,
            source_triangle_inputs,
        )?;
        let mut selected =
            select_group_with_owner(arranged, canonical_vertices, group, selected_owner, false)?;
        selected.reversed = !minus_result && plus_result;
        return Ok(Some(selected));
    }
    Err(OuterShellError::AmbiguousSideClassification { triangle: owner })
}

fn evaluate_boolean_program_boundary(
    minus: &[bool],
    plus: &[bool],
    operations: &[crate::BooleanOperation],
) -> (bool, bool, Option<usize>) {
    let mut minus_result = minus[0];
    let mut plus_result = plus[0];
    let mut owner = (minus_result != plus_result).then_some(0);
    for (operation_index, &operation) in operations.iter().enumerate() {
        let input = operation_index + 1;
        let right_minus = minus[input];
        let right_plus = plus[input];
        let left_changed = minus_result != plus_result;
        let (next_minus, next_plus) = match operation {
            crate::BooleanOperation::Union => {
                (minus_result || right_minus, plus_result || right_plus)
            }
            crate::BooleanOperation::Difference => {
                (minus_result && !right_minus, plus_result && !right_plus)
            }
            crate::BooleanOperation::Intersection => {
                (minus_result && right_minus, plus_result && right_plus)
            }
        };
        owner = if next_minus != next_plus {
            if left_changed {
                owner
            } else if right_minus != right_plus {
                Some(input)
            } else {
                None
            }
        } else {
            None
        };
        minus_result = next_minus;
        plus_result = next_plus;
    }
    (minus_result, plus_result, owner)
}

fn select_group(
    arranged: &crate::ArrangedMesh,
    canonical_vertices: &[u32],
    group: &AtomicFacetGroup,
    reversed: bool,
) -> Result<SelectedFacet, OuterShellError> {
    let owner = group.triangles[0];
    select_group_with_owner(arranged, canonical_vertices, group, owner, reversed)
}

fn select_group_with_owner(
    arranged: &crate::ArrangedMesh,
    canonical_vertices: &[u32],
    group: &AtomicFacetGroup,
    owner: u32,
    reversed: bool,
) -> Result<SelectedFacet, OuterShellError> {
    let owner_indices = arranged.mesh.triangles()[owner as usize];
    let owner_oriented =
        oriented_canonical_position_keys(&arranged.mesh, canonical_vertices, owner_indices);
    let mut contributors = Vec::new();
    contributors
        .try_reserve_exact(group.triangles.len())
        .map_err(|_| OuterShellError::AllocationFailed)?;
    for &triangle in &group.triangles {
        let oriented = oriented_canonical_position_keys(
            &arranged.mesh,
            canonical_vertices,
            arranged.mesh.triangles()[triangle as usize],
        );
        let coefficient = if cyclic_equal(owner_oriented, oriented) {
            1
        } else {
            -1
        };
        contributors.push(ShellFacetContribution {
            source_triangle: arranged.triangle_provenance[triangle as usize].source_triangle,
            coefficient,
        });
    }
    contributors.sort_unstable_by_key(|entry| (entry.source_triangle, entry.coefficient));
    Ok(SelectedFacet {
        owner,
        reversed,
        contributors,
    })
}

fn validate_boolean_program_selected_group(
    arranged: &crate::ArrangedMesh,
    canonical_vertices: &[u32],
    group: &AtomicFacetGroup,
    owner: u32,
    owner_input: usize,
    source_triangle_inputs: &[u32],
) -> Result<(), OuterShellError> {
    let owner_indices = arranged.mesh.triangles()[owner as usize];
    let owner_material = arranged
        .mesh
        .triangle_materials()
        .map(|materials| materials[owner as usize]);
    for &triangle in &group.triangles {
        if triangle == owner {
            continue;
        }
        let source_triangle =
            arranged.triangle_provenance[triangle as usize].source_triangle as usize;
        if source_triangle_inputs[source_triangle] as usize != owner_input {
            continue;
        }
        let material = arranged
            .mesh
            .triangle_materials()
            .map(|materials| materials[triangle as usize]);
        if material != owner_material {
            return Err(OuterShellError::MaterialConflict { triangle });
        }
        validate_coincident_attributes(
            &arranged.mesh,
            canonical_vertices,
            owner_indices,
            triangle,
        )?;
    }
    Ok(())
}

fn validate_selected_group(
    arranged: &crate::ArrangedMesh,
    canonical_vertices: &[u32],
    group: &AtomicFacetGroup,
) -> Result<(), OuterShellError> {
    let owner = group.triangles[0];
    let owner_indices = arranged.mesh.triangles()[owner as usize];
    let owner_material = arranged
        .mesh
        .triangle_materials()
        .map(|materials| materials[owner as usize]);
    for &triangle in group.triangles.iter().skip(1) {
        let material = arranged
            .mesh
            .triangle_materials()
            .map(|materials| materials[triangle as usize]);
        if material != owner_material {
            return Err(OuterShellError::MaterialConflict { triangle });
        }
        validate_coincident_attributes(
            &arranged.mesh,
            canonical_vertices,
            owner_indices,
            triangle,
        )?;
    }
    Ok(())
}

fn validate_coincident_attributes(
    mesh: &Mesh,
    canonical_vertices: &[u32],
    owner: [u32; 3],
    triangle: u32,
) -> Result<(), OuterShellError> {
    let other = mesh.triangles()[triangle as usize];
    let channels = mesh.attributes();
    for (channel, matches) in [
        (
            "normal",
            coincident_channel_matches(
                mesh,
                canonical_vertices,
                owner,
                other,
                channels.normals.as_deref(),
            ),
        ),
        (
            "tangent",
            coincident_channel_matches(
                mesh,
                canonical_vertices,
                owner,
                other,
                channels.tangents.as_deref(),
            ),
        ),
        (
            "tex_coords_0",
            coincident_channel_matches(
                mesh,
                canonical_vertices,
                owner,
                other,
                channels.tex_coords_0.as_deref(),
            ),
        ),
        (
            "color_0",
            coincident_channel_matches(
                mesh,
                canonical_vertices,
                owner,
                other,
                channels.colors_0.as_deref(),
            ),
        ),
    ] {
        if !matches {
            return Err(OuterShellError::AttributeConflict { channel });
        }
    }
    Ok(())
}

fn coincident_channel_matches<T: PartialEq>(
    mesh: &Mesh,
    canonical_vertices: &[u32],
    owner: [u32; 3],
    other: [u32; 3],
    channel: Option<&[T]>,
) -> bool {
    let Some(channel) = channel else {
        return true;
    };
    owner.into_iter().all(|owner_vertex| {
        let owner_position = canonical_position_key(mesh, canonical_vertices, owner_vertex);
        other.into_iter().any(|other_vertex| {
            canonical_position_key(mesh, canonical_vertices, other_vertex) == owner_position
                && channel[other_vertex as usize] == channel[owner_vertex as usize]
        })
    })
}

fn side_points(triangle: [[f32; 3]; 3], multiplier: f64) -> Option<(DVec3, DVec3)> {
    let points = triangle.map(|point| DVec3::from_array(point.map(f64::from)));
    side_points_f64(points, multiplier)
}

fn side_points_f64(points: [DVec3; 3], multiplier: f64) -> Option<(DVec3, DVec3)> {
    let edge_a = points[1] - points[0];
    let edge_b = points[2] - points[0];
    let normal = edge_a.cross(edge_b).try_normalize()?;
    let centroid = points.into_iter().sum::<DVec3>() / 3.0;
    separated_side_points(points, centroid, normal, multiplier)
}

fn source_relative_triangle_points(
    arranged: &crate::ArrangedMesh,
    triangle: [u32; 3],
    source: &Mesh,
    source_triangle: u32,
) -> Option<[DVec3; 3]> {
    let source_indices = source.triangles()[source_triangle as usize];
    let source_points = source_indices
        .map(|vertex| DVec3::from_array(source.vertices()[vertex as usize].map(f64::from)));
    let mut points = [DVec3::ZERO; 3];
    for (corner, vertex) in triangle.into_iter().enumerate() {
        let mut point = None;
        for occurrence in &arranged.vertex_provenance[vertex as usize] {
            match *occurrence {
                ArrangementVertexOccurrence::SourceVertex { vertex } => {
                    if let Some(source_corner) = source_indices
                        .iter()
                        .position(|&source_vertex| source_vertex == vertex)
                    {
                        point = Some(source_points[source_corner]);
                        break;
                    }
                }
                ArrangementVertexOccurrence::SourceTriangle {
                    triangle,
                    barycentric,
                } if triangle == source_triangle => {
                    let sum = barycentric.into_iter().sum::<f64>();
                    if !sum.is_finite() || sum == 0.0 {
                        continue;
                    }
                    let barycentric = barycentric.map(|weight| weight / sum);
                    point = Some(
                        source_points[0] * barycentric[0]
                            + source_points[1] * barycentric[1]
                            + source_points[2] * barycentric[2],
                    );
                    break;
                }
                _ => {}
            }
        }
        points[corner] = point?;
    }
    points
        .iter()
        .all(|point| point.is_finite())
        .then_some(points)
}

fn separated_side_points(
    points: [DVec3; 3],
    centroid: DVec3,
    normal: DVec3,
    multiplier: f64,
) -> Option<(DVec3, DVec3)> {
    let edge_a = points[1] - points[0];
    let edge_b = points[2] - points[0];
    let local_scale = [
        edge_a.length(),
        edge_b.length(),
        (points[2] - points[1]).length(),
    ]
    .into_iter()
    .fold(f64::INFINITY, f64::min);
    if !local_scale.is_finite() || local_scale == 0.0 {
        return None;
    }
    // Classification remains in promoted f64, so there is no reason to move
    // by multiple f32 ULPs. A small f64-scale separation avoids skipping a
    // thin cell between nearby representable sheets.
    let coordinate_step = centroid.abs().max_element() * f64::EPSILON * 512.0;
    let minimum_step = f64::MIN_POSITIVE * 512.0;
    let initial = coordinate_step.max(local_scale * 1.0e-10).max(minimum_step);
    let step = initial * multiplier;
    if step >= local_scale * 0.125 {
        return None;
    }
    let minus = centroid - normal * step;
    let plus = centroid + normal * step;
    if minus.is_finite() && plus.is_finite() && minus != plus {
        Some((minus, plus))
    } else {
        None
    }
}

#[derive(Clone, Copy)]
struct CrossingCount {
    total: u64,
    signed: i64,
}

fn classification_crossings(mesh: &Mesh, bvh: &Bvh, origin: DVec3) -> Option<CrossingCount> {
    let bounds = bvh.nodes.first()?.bounds();
    let minimum = DVec3::from_array(bounds.min.to_array().map(f64::from));
    let maximum = DVec3::from_array(bounds.max.to_array().map(f64::from));
    if (0..3).any(|axis| origin[axis] < minimum[axis] || origin[axis] > maximum[axis]) {
        return Some(CrossingCount {
            total: 0,
            signed: 0,
        });
    }
    let extent = maximum - minimum;
    let fallback_extent = extent.max_element().max(f64::MIN_POSITIVE);
    let axis_scale = DVec3::new(
        if extent.x > 0.0 {
            extent.x
        } else {
            fallback_extent
        },
        if extent.y > 0.0 {
            extent.y
        } else {
            fallback_extent
        },
        if extent.z > 0.0 {
            extent.z
        } else {
            fallback_extent
        },
    );
    [
        DVec3::new(0.770_154_06, 0.449_256_54, 0.451_771_05),
        DVec3::new(0.319_395_25, 0.812_498_57, 0.487_932_11),
        DVec3::new(0.593_781_42, 0.231_496_17, 0.770_037_89),
    ]
    .into_iter()
    .find_map(|direction| ray_intersection_count(mesh, bvh, origin, direction * axis_scale))
}

fn ray_intersection_count(
    mesh: &Mesh,
    bvh: &Bvh,
    origin: DVec3,
    direction: DVec3,
) -> Option<CrossingCount> {
    let inverse_direction = direction.recip();
    let mut total = 0_u64;
    let mut signed = 0_i64;
    let mut stack = SmallVec::<[u32; 64]>::new();
    stack.push(0);
    while let Some(index) = stack.pop() {
        let node = bvh.nodes[index as usize];
        if !ray_intersects_bounds(origin, inverse_direction, node.bounds()) {
            continue;
        }
        if !node.is_leaf() {
            stack.push(node.left_or_first);
            stack.push(node.right_or_count);
            continue;
        }
        let first = node.left_or_first as usize;
        let end = first + node.count() as usize;
        for &triangle in &bvh.triangle_order[first..end] {
            let indices = mesh.triangles()[triangle as usize];
            let [a, b, c] = indices
                .map(|vertex| DVec3::from_array(mesh.vertices()[vertex as usize].map(f64::from)));
            let edge_1 = b - a;
            let edge_2 = c - a;
            let normal = edge_1.cross(edge_2);
            let p = direction.cross(edge_2);
            let determinant = -direction.dot(normal);
            let parallel_tolerance = direction.abs().dot(normal.abs()) * (64.0 * f64::EPSILON);
            if determinant.abs() <= parallel_tolerance {
                continue;
            }
            let inverse_determinant = determinant.recip();
            let offset = origin - a;
            let u = offset.dot(p) * inverse_determinant;
            if !(0.0..=1.0).contains(&u) {
                continue;
            }
            let q = offset.cross(edge_1);
            let v = direction.dot(q) * inverse_determinant;
            if v < 0.0 || u + v > 1.0 {
                continue;
            }
            let distance = edge_2.dot(q) * inverse_determinant;
            if distance <= 0.0 {
                continue;
            }
            let edge_tolerance = 256.0 * f64::EPSILON;
            if u.min(v).min(1.0 - u - v) <= edge_tolerance {
                return None;
            }
            total = total.checked_add(1)?;
            signed = signed.checked_add(if determinant < 0.0 { 1 } else { -1 })?;
        }
    }
    Some(CrossingCount { total, signed })
}

fn ray_intersects_bounds(origin: DVec3, inverse_direction: DVec3, bounds: Bounds) -> bool {
    let minimum = DVec3::from_array(bounds.min.to_array().map(f64::from));
    let maximum = DVec3::from_array(bounds.max.to_array().map(f64::from));
    let t0 = (minimum - origin) * inverse_direction;
    let t1 = (maximum - origin) * inverse_direction;
    let near = t0.min(t1).max_element().max(0.0);
    let far = t0.max(t1).min_element();
    far >= near
}

type Materialization = (
    Mesh,
    Vec<ShellTriangleProvenance>,
    Vec<Vec<u32>>,
    Vec<Vec<ArrangementVertexOccurrence>>,
);

fn materialize_selected(
    arranged: &crate::ArrangedMesh,
    contact_vertex_equivalence: &[Vec<u32>],
    selected: &[SelectedFacet],
    source: &Mesh,
    limits: OuterShellResourceLimits,
) -> Result<Materialization, OuterShellError> {
    if selected.is_empty() {
        let mut source_triangle_outputs = Vec::new();
        source_triangle_outputs
            .try_reserve_exact(source.triangle_count())
            .map_err(|_| OuterShellError::AllocationFailed)?;
        source_triangle_outputs.resize_with(source.triangle_count(), Vec::new);
        return Ok((
            Mesh::empty_internal(),
            Vec::new(),
            source_triangle_outputs,
            Vec::new(),
        ));
    }
    let mut used = Vec::new();
    used.try_reserve_exact(arranged.mesh.vertex_count())
        .map_err(|_| OuterShellError::AllocationFailed)?;
    used.resize(arranged.mesh.vertex_count(), false);
    for facet in selected {
        for vertex in arranged.mesh.triangles()[facet.owner as usize] {
            used[vertex as usize] = true;
        }
    }
    let mut representative = Vec::new();
    representative
        .try_reserve_exact(arranged.mesh.vertex_count())
        .map_err(|_| OuterShellError::AllocationFailed)?;
    representative.extend(0..arranged.mesh.vertex_count() as u32);
    for group in contact_vertex_equivalence {
        let canonical = group
            .iter()
            .copied()
            .filter(|&vertex| used[vertex as usize])
            .min();
        let Some(canonical) = canonical else {
            continue;
        };
        for &vertex in group {
            if used[vertex as usize] {
                representative[vertex as usize] = canonical;
            }
        }
    }
    let output_vertex_count = used
        .iter()
        .enumerate()
        .filter(|&(vertex, &is_used)| is_used && representative[vertex] == vertex as u32)
        .count();
    check_limit(
        OuterShellResource::OutputVertices,
        output_vertex_count,
        limits.max_output_vertices,
    )?;
    let mut representative_to_output = Vec::new();
    representative_to_output
        .try_reserve_exact(arranged.mesh.vertex_count())
        .map_err(|_| OuterShellError::AllocationFailed)?;
    representative_to_output.resize(arranged.mesh.vertex_count(), u32::MAX);
    let mut vertices = Vec::new();
    let mut output_vertex_sources = Vec::<Vec<u32>>::new();
    vertices
        .try_reserve_exact(output_vertex_count)
        .map_err(|_| OuterShellError::AllocationFailed)?;
    output_vertex_sources
        .try_reserve_exact(output_vertex_count)
        .map_err(|_| OuterShellError::AllocationFailed)?;
    for (vertex, &is_used) in used.iter().enumerate() {
        if !is_used || representative[vertex] != vertex as u32 {
            continue;
        }
        representative_to_output[vertex] = vertices.len() as u32;
        vertices.push(arranged.mesh.vertices()[vertex]);
        output_vertex_sources.push(Vec::new());
    }
    for (vertex, &is_used) in used.iter().enumerate() {
        if !is_used {
            continue;
        }
        let output = representative_to_output[representative[vertex] as usize];
        representative_to_output[vertex] = output;
        output_vertex_sources[output as usize]
            .try_reserve(1)
            .map_err(|_| OuterShellError::AllocationFailed)?;
        output_vertex_sources[output as usize].push(vertex as u32);
    }
    let mut orientation_signs = Vec::new();
    orientation_signs
        .try_reserve_exact(output_vertex_sources.len())
        .map_err(|_| OuterShellError::AllocationFailed)?;
    orientation_signs.resize(output_vertex_sources.len(), 0_i8);
    let orientation_sensitive = arranged.mesh.attributes().normals.is_some()
        || arranged.mesh.attributes().tangents.is_some();
    for facet in selected {
        let sign = if facet.reversed { -1 } else { 1 };
        for vertex in arranged.mesh.triangles()[facet.owner as usize] {
            let output = representative_to_output[vertex as usize] as usize;
            if orientation_sensitive
                && orientation_signs[output] != 0
                && orientation_signs[output] != sign
            {
                return Err(OuterShellError::AttributeConflict {
                    channel: "orientation-sensitive attributes",
                });
            }
            orientation_signs[output] = sign;
        }
    }
    let attributes = materialize_attributes(arranged, &output_vertex_sources, &orientation_signs)?;
    let mut triangles = Vec::new();
    let mut provenance = Vec::new();
    let mut materials = arranged
        .mesh
        .triangle_materials()
        .map(|_| Vec::<u32>::new());
    triangles
        .try_reserve_exact(selected.len())
        .map_err(|_| OuterShellError::AllocationFailed)?;
    provenance
        .try_reserve_exact(selected.len())
        .map_err(|_| OuterShellError::AllocationFailed)?;
    if let Some(materials) = &mut materials {
        materials
            .try_reserve_exact(selected.len())
            .map_err(|_| OuterShellError::AllocationFailed)?;
    }
    let mut source_triangle_outputs = Vec::new();
    source_triangle_outputs
        .try_reserve_exact(source.triangle_count())
        .map_err(|_| OuterShellError::AllocationFailed)?;
    source_triangle_outputs.resize_with(source.triangle_count(), Vec::new);
    for facet in selected {
        let source_triangle = arranged.triangle_provenance[facet.owner as usize].source_triangle;
        let arranged_indices = arranged.mesh.triangles()[facet.owner as usize];
        let source_indices = source.triangles()[source_triangle as usize];
        let exact_source_geometry = triangle_geometry_key(&arranged.mesh, arranged_indices)
            == triangle_geometry_key(source, source_indices);
        let mut triangle = if exact_source_geometry {
            source_indices.map(|source_vertex| {
                let source_position = position_key(source.vertices()[source_vertex as usize]);
                let arranged_vertex = arranged_indices
                    .into_iter()
                    .find(|&vertex| {
                        position_key(arranged.mesh.vertices()[vertex as usize]) == source_position
                    })
                    .expect("equal nondegenerate triangle geometry retains every source corner");
                representative_to_output[arranged_vertex as usize]
            })
        } else {
            arranged_indices.map(|vertex| representative_to_output[vertex as usize])
        };
        if facet.reversed {
            triangle.swap(1, 2);
        }
        let output_triangle = triangles.len() as u32;
        triangles.push(triangle);
        if let Some(materials) = &mut materials {
            materials.push(
                arranged.mesh.triangle_materials().expect("channel exists")[facet.owner as usize],
            );
        }
        for contribution in &facet.contributors {
            source_triangle_outputs[contribution.source_triangle as usize]
                .try_reserve(1)
                .map_err(|_| OuterShellError::AllocationFailed)?;
            source_triangle_outputs[contribution.source_triangle as usize].push(output_triangle);
        }
        provenance.push(ShellTriangleProvenance {
            owner: arranged.triangle_provenance[facet.owner as usize].source_triangle,
            contributors: facet.contributors.clone(),
            output_reversed_from_owner: facet.reversed,
        });
    }
    let mut vertex_provenance = Vec::new();
    vertex_provenance
        .try_reserve_exact(output_vertex_sources.len())
        .map_err(|_| OuterShellError::AllocationFailed)?;
    for sources in output_vertex_sources {
        let mut occurrences = Vec::new();
        for source in sources {
            for occurrence in &arranged.vertex_provenance[source as usize] {
                if !occurrences.contains(occurrence) {
                    occurrences
                        .try_reserve(1)
                        .map_err(|_| OuterShellError::AllocationFailed)?;
                    occurrences.push(*occurrence);
                }
            }
        }
        vertex_provenance.push(occurrences);
    }
    let mesh = Mesh::new_with_attributes(vertices, triangles, attributes, materials)?;
    Ok((mesh, provenance, source_triangle_outputs, vertex_provenance))
}

fn materialize_attributes(
    arranged: &crate::ArrangedMesh,
    output_sources: &[Vec<u32>],
    orientation_signs: &[i8],
) -> Result<MeshAttributes, OuterShellError> {
    let mut normals = materialize_channel(
        arranged.mesh.attributes().normals.as_deref(),
        output_sources,
        "normal",
    )?;
    if let Some(normals) = &mut normals {
        for (normal, &sign) in normals.iter_mut().zip(orientation_signs) {
            if sign < 0 {
                for component in normal {
                    *component = -*component;
                }
            }
        }
    }
    let mut tangents = materialize_channel(
        arranged.mesh.attributes().tangents.as_deref(),
        output_sources,
        "tangent",
    )?;
    if let Some(tangents) = &mut tangents {
        for (tangent, &sign) in tangents.iter_mut().zip(orientation_signs) {
            if sign < 0 {
                tangent[3] = -tangent[3];
            }
        }
    }
    Ok(MeshAttributes {
        normals,
        tangents,
        tex_coords_0: materialize_channel(
            arranged.mesh.attributes().tex_coords_0.as_deref(),
            output_sources,
            "tex_coords_0",
        )?,
        colors_0: materialize_channel(
            arranged.mesh.attributes().colors_0.as_deref(),
            output_sources,
            "color_0",
        )?,
    })
}

fn materialize_channel<T: Copy + PartialEq>(
    source: Option<&[T]>,
    output_sources: &[Vec<u32>],
    channel: &'static str,
) -> Result<Option<Vec<T>>, OuterShellError> {
    let Some(source) = source else {
        return Ok(None);
    };
    let mut output = Vec::new();
    output
        .try_reserve_exact(output_sources.len())
        .map_err(|_| OuterShellError::AllocationFailed)?;
    for sources in output_sources {
        let value = source[sources[0] as usize];
        if sources
            .iter()
            .skip(1)
            .any(|&vertex| source[vertex as usize] != value)
        {
            return Err(OuterShellError::AttributeConflict { channel });
        }
        output.push(value);
    }
    Ok(Some(output))
}

fn triangle_geometry_key(mesh: &Mesh, triangle: [u32; 3]) -> TriangleGeometryKey {
    let mut key = triangle.map(|vertex| position_key(mesh.vertices()[vertex as usize]));
    key.sort_unstable();
    key
}

fn triangle_geometry_key_canonical(
    mesh: &Mesh,
    canonical_vertices: &[u32],
    triangle: [u32; 3],
) -> TriangleGeometryKey {
    let mut key = triangle.map(|vertex| canonical_position_key(mesh, canonical_vertices, vertex));
    key.sort_unstable();
    key
}

fn canonical_position_key(mesh: &Mesh, canonical_vertices: &[u32], vertex: u32) -> PositionKey {
    position_key(mesh.vertices()[canonical_vertices[vertex as usize] as usize])
}

fn oriented_canonical_position_keys(
    mesh: &Mesh,
    canonical_vertices: &[u32],
    triangle: [u32; 3],
) -> [PositionKey; 3] {
    triangle.map(|vertex| canonical_position_key(mesh, canonical_vertices, vertex))
}

fn cyclic_equal(left: [PositionKey; 3], right: [PositionKey; 3]) -> bool {
    (0..3).any(|offset| (0..3).all(|index| left[index] == right[(index + offset) % 3]))
}

fn position_key(position: [f32; 3]) -> PositionKey {
    position.map(|value| if value == 0.0 { 0 } else { value.to_bits() })
}
