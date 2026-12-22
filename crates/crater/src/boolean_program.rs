//! Opt-in exact arrangement evaluation for left-associative Boolean programs.
//!
//! Unlike [`Engine::boolean_chain`](crate::Engine::boolean_chain), this path
//! concatenates every source operand, constructs one global arrangement,
//! evaluates the complete expression on the two sides of each atomic facet,
//! and materializes only the final boundary. The sequential API remains the
//! compatibility default while this stricter path has explicit eligibility.

use std::collections::HashSet;

use thiserror::Error;

use crate::outer_shell::{BooleanProgramBoundary, extract_boolean_program_boundary};
use crate::{
    ArrangementVertexOccurrence, Backend, BooleanAlgorithm, BooleanRequest, BooleanStage, Engine,
    FillRule, Mesh, MeshConcatenationMaps, MeshConcatenationOptions, MeshElementSource,
    MeshInstance, MeshOpsError, OuterShellCertification, OuterShellError, OuterShellOptions,
    ShellFacetContribution, ShellTriangleProvenance, TopologyReport, concatenate_mesh_instances,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArrangedBooleanChainOptions {
    pub outer_shell: OuterShellOptions,
    pub concatenation: MeshConcatenationOptions,
    pub max_operands: usize,
    /// Logical peak bytes owned by the fused-chain orchestration layer and
    /// the arrangement workspace. Immutable caller meshes are excluded.
    pub max_workspace_bytes: usize,
}

impl Default for ArrangedBooleanChainOptions {
    fn default() -> Self {
        Self {
            outer_shell: OuterShellOptions::default(),
            concatenation: MeshConcatenationOptions::default(),
            max_operands: 256,
            #[cfg(any(target_arch = "wasm32", target_pointer_width = "32"))]
            max_workspace_bytes: 512 * 1024 * 1024,
            #[cfg(all(not(target_arch = "wasm32"), target_pointer_width = "64"))]
            max_workspace_bytes: 4 * 1024 * 1024 * 1024,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BooleanChainSourceTriangle {
    /// Zero is the base; stage `i` is input `i + 1`.
    pub input: u32,
    pub triangle: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BooleanChainVertexOccurrence {
    SourceVertex {
        input: u32,
        vertex: u32,
    },
    SourceTriangle {
        source: BooleanChainSourceTriangle,
        barycentric: [f64; 3],
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BooleanChainFacetContribution {
    pub source: BooleanChainSourceTriangle,
    pub coefficient: i32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BooleanChainTriangleProvenance {
    pub owner: BooleanChainSourceTriangle,
    pub contributors: Vec<BooleanChainFacetContribution>,
    /// Whether the output facet reverses the transformed/world-space owner
    /// facet, rather than the owner's original local-space index order.
    pub output_reversed_from_owner: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ArrangedBooleanChainReport {
    pub input_topologies: Vec<TopologyReport>,
    pub arranged_topology: TopologyReport,
    pub output_topology: TopologyReport,
    pub arranged_boundary_edges: usize,
    pub selected_atomic_facets: usize,
    pub discarded_atomic_facets: usize,
    pub classification_queries: usize,
    pub vertex_provenance: Vec<Vec<BooleanChainVertexOccurrence>>,
    pub triangle_provenance: Vec<BooleanChainTriangleProvenance>,
    /// Indexed first by original input, then by its local triangle ID.
    pub source_triangle_outputs: Vec<Vec<Vec<u32>>>,
    pub certification: OuterShellCertification,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ArrangedBooleanChainResult {
    pub mesh: Mesh,
    pub report: ArrangedBooleanChainReport,
}

#[derive(Debug, Error)]
pub enum ArrangedBooleanChainError {
    #[error("an arranged Boolean chain requires at least one stage")]
    EmptyStages,
    #[error("arranged Boolean chain has {operands} operands, exceeding limit {limit}")]
    OperandLimit { operands: usize, limit: usize },
    #[error("arranged Boolean chains require Surface, not {algorithm:?}")]
    UnsupportedAlgorithm { algorithm: BooleanAlgorithm },
    #[error("arranged Boolean chains run on CPU; backend {backend:?} is not eligible")]
    UnsupportedBackend { backend: Backend },
    #[error("arranged Boolean input {input} uses unsupported fill rule {fill_rule:?}")]
    UnsupportedFillRule { input: usize, fill_rule: FillRule },
    #[error(
        "arranged Boolean input {input} is not a closed mod-2 surface cycle (odd_boundary_edges={odd_boundary_edges}, degenerates={degenerate_triangles})"
    )]
    InputNotClosedParityCycle {
        input: usize,
        odd_boundary_edges: usize,
        degenerate_triangles: usize,
    },
    #[error("arranged Boolean input {input} is empty")]
    EmptyInput { input: usize },
    #[error("arranged Boolean chain workspace requires {required} bytes, exceeding limit {limit}")]
    WorkspaceLimit { required: usize, limit: usize },
    #[error("arranged Boolean chain workspace accounting overflowed usize")]
    WorkspaceOverflow,
    #[error("arranged Boolean chain could not allocate {requested_bytes} bytes for {resource}")]
    AllocationFailed {
        resource: &'static str,
        requested_bytes: usize,
    },
    #[error(transparent)]
    MeshOps(#[from] MeshOpsError),
    #[error(transparent)]
    OuterShell(#[from] OuterShellError),
    #[error(transparent)]
    Mesh(#[from] crate::Error),
}

impl Engine {
    pub fn boolean_chain_arranged(
        &self,
        base: &Mesh,
        stages: &[BooleanStage<'_>],
        request: BooleanRequest,
        options: ArrangedBooleanChainOptions,
    ) -> Result<ArrangedBooleanChainResult, ArrangedBooleanChainError> {
        self.boolean_chain_arranged_instances(MeshInstance::new(base), stages, request, options)
    }

    pub fn boolean_chain_arranged_instances(
        &self,
        base: MeshInstance<'_>,
        stages: &[BooleanStage<'_>],
        request: BooleanRequest,
        options: ArrangedBooleanChainOptions,
    ) -> Result<ArrangedBooleanChainResult, ArrangedBooleanChainError> {
        if stages.is_empty() {
            return Err(ArrangedBooleanChainError::EmptyStages);
        }
        if request.algorithm != BooleanAlgorithm::Surface {
            return Err(ArrangedBooleanChainError::UnsupportedAlgorithm {
                algorithm: request.algorithm,
            });
        }
        if request.backend == Backend::Gpu {
            return Err(ArrangedBooleanChainError::UnsupportedBackend {
                backend: request.backend,
            });
        }
        if request.fill_rule_a != FillRule::EvenOdd {
            return Err(ArrangedBooleanChainError::UnsupportedFillRule {
                input: 0,
                fill_rule: request.fill_rule_a,
            });
        }
        let operand_count =
            stages
                .len()
                .checked_add(1)
                .ok_or(ArrangedBooleanChainError::OperandLimit {
                    operands: usize::MAX,
                    limit: options.max_operands,
                })?;
        if operand_count > options.max_operands {
            return Err(ArrangedBooleanChainError::OperandLimit {
                operands: operand_count,
                limit: options.max_operands,
            });
        }

        let input_meshes =
            std::iter::once(base.mesh).chain(stages.iter().map(|stage| stage.operand.mesh));
        let mut total_vertices = 0_usize;
        let mut total_triangles = 0_usize;
        let mut input_mesh_bytes = 0_usize;
        let mut max_input_vertices = 0_usize;
        let mut max_input_triangles = 0_usize;
        for mesh in input_meshes {
            total_vertices = checked_add(total_vertices, mesh.vertex_count())?;
            total_triangles = checked_add(total_triangles, mesh.triangle_count())?;
            input_mesh_bytes = checked_add(input_mesh_bytes, mesh.byte_size())?;
            max_input_vertices = max_input_vertices.max(mesh.vertex_count());
            max_input_triangles = max_input_triangles.max(mesh.triangle_count());
        }
        let persistent_workspace = preflight_persistent_workspace(
            operand_count,
            stages.len(),
            total_vertices,
            total_triangles,
            input_mesh_bytes,
            max_input_vertices,
            max_input_triangles,
        )?;
        check_workspace(persistent_workspace, options.max_workspace_bytes)?;

        let mut instances = Vec::new();
        try_reserve_exact(&mut instances, operand_count, "Boolean input instances")?;
        instances.push(base);
        for (stage_index, stage) in stages.iter().enumerate() {
            if stage.fill_rule != FillRule::EvenOdd {
                return Err(ArrangedBooleanChainError::UnsupportedFillRule {
                    input: stage_index + 1,
                    fill_rule: stage.fill_rule,
                });
            }
            instances.push(stage.operand);
        }

        let mut input_topologies = Vec::new();
        try_reserve_exact(
            &mut input_topologies,
            operand_count,
            "Boolean input topology reports",
        )?;
        for (input, instance) in instances.iter().enumerate() {
            let topology = instance.mesh.topology_report();
            if instance.mesh.triangle_count() == 0 {
                return Err(ArrangedBooleanChainError::EmptyInput { input });
            }
            let odd_boundary_edges =
                mod2_boundary_edge_count(instance.mesh, options.max_workspace_bytes)?;
            if topology.degenerate_triangles != 0 || odd_boundary_edges != 0 {
                return Err(ArrangedBooleanChainError::InputNotClosedParityCycle {
                    input,
                    odd_boundary_edges,
                    degenerate_triangles: topology.degenerate_triangles,
                });
            }
            input_topologies.push(topology);
        }

        let mut concatenation = options.concatenation;
        concatenation.limits.max_workspace_bytes = concatenation
            .limits
            .max_workspace_bytes
            .min(options.max_workspace_bytes);
        let concatenated = concatenate_mesh_instances(&instances, concatenation)?;
        let mut world_inputs = Vec::new();
        try_reserve_exact(
            &mut world_inputs,
            operand_count,
            "world-space Boolean inputs",
        )?;
        let mut world_input_fingerprints = Vec::new();
        try_reserve_exact(
            &mut world_input_fingerprints,
            operand_count,
            "world-space Boolean input fingerprints",
        )?;
        let mut input_classification_indices = Vec::new();
        try_reserve_exact(
            &mut input_classification_indices,
            operand_count,
            "Boolean input classification indices",
        )?;
        for instance in &instances {
            let world =
                concatenate_mesh_instances(std::slice::from_ref(instance), concatenation)?.mesh;
            let fingerprint = world.fingerprint();
            let classification_index = world_input_fingerprints
                .iter()
                .zip(&world_inputs)
                .position(|(&candidate_fingerprint, candidate): (_, &Mesh)| {
                    candidate_fingerprint == fingerprint
                        && candidate.vertices() == world.vertices()
                        && candidate.triangles() == world.triangles()
                })
                .unwrap_or_else(|| {
                    world_input_fingerprints.push(fingerprint);
                    world_inputs.push(world);
                    world_inputs.len() - 1
                });
            input_classification_indices.push(u32::try_from(classification_index).map_err(
                |_| ArrangedBooleanChainError::OperandLimit {
                    operands: operand_count,
                    limit: u32::MAX as usize,
                },
            )?);
        }
        let mut source_triangle_inputs = Vec::new();
        try_reserve_exact(
            &mut source_triangle_inputs,
            total_triangles,
            "source-triangle input sidecar",
        )?;
        source_triangle_inputs.extend(
            concatenated
                .maps
                .output_triangle_sources
                .iter()
                .map(|source| source.input),
        );
        let mut operations = Vec::new();
        try_reserve_exact(&mut operations, stages.len(), "Boolean operations")?;
        operations.extend(stages.iter().map(|stage| stage.operation));
        let mut outer_shell = options.outer_shell;
        outer_shell.limits.max_workspace_bytes = outer_shell
            .limits
            .max_workspace_bytes
            .min(options.max_workspace_bytes - persistent_workspace);
        let boundary = extract_boolean_program_boundary(
            &concatenated.mesh,
            &world_inputs,
            &input_classification_indices,
            &source_triangle_inputs,
            &operations,
            outer_shell,
        )?;
        drop(world_inputs);
        drop(input_classification_indices);
        drop(source_triangle_inputs);
        drop(operations);
        drop(instances);
        let maps = concatenated.maps;
        // The final provenance remap no longer needs the concatenated source
        // geometry. Release it before enforcing the separate final-mapping
        // peak budget.
        drop(concatenated.mesh);
        build_result(
            boundary,
            input_topologies,
            maps,
            options.max_workspace_bytes,
        )
    }
}

fn build_result(
    boundary: BooleanProgramBoundary,
    input_topologies: Vec<TopologyReport>,
    maps: MeshConcatenationMaps,
    max_workspace_bytes: usize,
) -> Result<ArrangedBooleanChainResult, ArrangedBooleanChainError> {
    let required_workspace = final_mapping_workspace(&boundary, &input_topologies, &maps)?;
    check_workspace(required_workspace, max_workspace_bytes)?;
    let materialization = boundary.materialization;
    let vertex_sources = &maps.output_vertex_sources;
    let triangle_sources = &maps.output_triangle_sources;
    let mut vertex_provenance = Vec::new();
    try_reserve_exact(
        &mut vertex_provenance,
        materialization.vertex_provenance.len(),
        "mapped vertex-provenance rows",
    )?;
    for occurrences in materialization.vertex_provenance {
        let mut mapped = Vec::new();
        try_reserve_exact(
            &mut mapped,
            occurrences.len(),
            "mapped vertex-provenance occurrences",
        )?;
        for occurrence in occurrences {
            let occurrence = match occurrence {
                ArrangementVertexOccurrence::SourceVertex { vertex } => {
                    let source = vertex_sources[vertex as usize];
                    BooleanChainVertexOccurrence::SourceVertex {
                        input: source.input,
                        vertex: source.element,
                    }
                }
                ArrangementVertexOccurrence::SourceTriangle {
                    triangle,
                    barycentric,
                } => BooleanChainVertexOccurrence::SourceTriangle {
                    source: source_triangle(triangle_sources, triangle),
                    barycentric,
                },
            };
            if !mapped.contains(&occurrence) {
                mapped.push(occurrence);
            }
        }
        vertex_provenance.push(mapped);
    }
    let mut triangle_provenance = Vec::new();
    try_reserve_exact(
        &mut triangle_provenance,
        materialization.triangle_provenance.len(),
        "mapped triangle provenance",
    )?;
    for entry in materialization.triangle_provenance {
        let mut contributors = Vec::new();
        try_reserve_exact(
            &mut contributors,
            entry.contributors.len(),
            "mapped facet contributors",
        )?;
        contributors.extend(entry.contributors.into_iter().map(|contribution| {
            BooleanChainFacetContribution {
                source: source_triangle(triangle_sources, contribution.source_triangle),
                coefficient: contribution.coefficient,
            }
        }));
        triangle_provenance.push(BooleanChainTriangleProvenance {
            owner: source_triangle(triangle_sources, entry.owner),
            contributors,
            output_reversed_from_owner: entry.output_reversed_from_owner,
        });
    }
    let mut source_triangle_outputs = Vec::new();
    let input_count = maps.triangle_offsets.len().saturating_sub(1);
    try_reserve_exact(
        &mut source_triangle_outputs,
        input_count,
        "source-triangle output input rows",
    )?;
    for offsets in maps.triangle_offsets.windows(2) {
        let triangle_count = offsets[1] - offsets[0];
        let mut rows = Vec::new();
        try_reserve_exact(&mut rows, triangle_count, "source-triangle output rows")?;
        rows.resize_with(triangle_count, Vec::new);
        source_triangle_outputs.push(rows);
    }
    for (global, outputs) in materialization
        .source_triangle_outputs
        .into_iter()
        .enumerate()
    {
        let source = triangle_sources[global];
        source_triangle_outputs[source.input as usize][source.element as usize] = outputs;
    }
    let report = ArrangedBooleanChainReport {
        input_topologies,
        arranged_topology: boundary.arranged_topology,
        output_topology: materialization.output_topology,
        arranged_boundary_edges: boundary.arranged_boundary_edges,
        selected_atomic_facets: boundary.selected_atomic_facets,
        discarded_atomic_facets: boundary.discarded_atomic_facets,
        classification_queries: boundary.classification_queries,
        vertex_provenance,
        triangle_provenance,
        source_triangle_outputs,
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
    Ok(ArrangedBooleanChainResult {
        mesh: materialization.mesh,
        report,
    })
}

fn source_triangle(
    triangle_sources: &[MeshElementSource],
    global_triangle: u32,
) -> BooleanChainSourceTriangle {
    let source = triangle_sources[global_triangle as usize];
    BooleanChainSourceTriangle {
        input: source.input,
        triangle: source.element,
    }
}

fn preflight_persistent_workspace(
    operands: usize,
    operations: usize,
    vertices: usize,
    triangles: usize,
    input_mesh_bytes: usize,
    max_input_vertices: usize,
    max_input_triangles: usize,
) -> Result<usize, ArrangedBooleanChainError> {
    let offsets = operands
        .checked_add(1)
        .ok_or(ArrangedBooleanChainError::WorkspaceOverflow)?;
    let mut bytes = 0_usize;
    // Concatenated source plus one transformed classification mesh per input.
    add_workspace_bytes(&mut bytes, checked_mul(input_mesh_bytes, 2)?)?;
    add_workspace_bytes(&mut bytes, checked_bytes::<MeshInstance<'_>>(operands)?)?;
    add_workspace_bytes(&mut bytes, checked_bytes::<TopologyReport>(operands)?)?;
    add_workspace_bytes(&mut bytes, checked_bytes::<Mesh>(operands)?)?;
    add_workspace_bytes(
        &mut bytes,
        checked_bytes::<crate::MeshFingerprint>(operands)?,
    )?;
    add_workspace_bytes(&mut bytes, checked_bytes::<u32>(operands)?)?;
    add_workspace_bytes(&mut bytes, checked_bytes::<usize>(offsets)?)?;
    add_workspace_bytes(&mut bytes, checked_bytes::<usize>(offsets)?)?;
    add_workspace_bytes(&mut bytes, checked_bytes::<MeshElementSource>(vertices)?)?;
    add_workspace_bytes(&mut bytes, checked_bytes::<MeshElementSource>(triangles)?)?;
    add_workspace_bytes(&mut bytes, checked_bytes::<u32>(triangles)?)?;
    add_workspace_bytes(
        &mut bytes,
        checked_bytes::<crate::BooleanOperation>(operations)?,
    )?;
    // Each fallible one-input concatenation briefly owns its source maps
    // beside the retained transformed meshes.
    add_workspace_bytes(&mut bytes, checked_bytes::<usize>(2)?)?;
    add_workspace_bytes(&mut bytes, checked_bytes::<usize>(2)?)?;
    add_workspace_bytes(
        &mut bytes,
        checked_bytes::<MeshElementSource>(max_input_vertices)?,
    )?;
    add_workspace_bytes(
        &mut bytes,
        checked_bytes::<MeshElementSource>(max_input_triangles)?,
    )?;
    Ok(bytes)
}

fn final_mapping_workspace(
    boundary: &BooleanProgramBoundary,
    input_topologies: &[TopologyReport],
    maps: &MeshConcatenationMaps,
) -> Result<usize, ArrangedBooleanChainError> {
    let materialization = &boundary.materialization;
    let mut bytes = materialization.mesh.byte_size();
    add_workspace_bytes(&mut bytes, std::mem::size_of::<BooleanProgramBoundary>())?;
    add_workspace_bytes(
        &mut bytes,
        checked_bytes::<TopologyReport>(input_topologies.len())?,
    )?;
    add_workspace_bytes(
        &mut bytes,
        checked_bytes::<usize>(maps.vertex_offsets.len())?,
    )?;
    add_workspace_bytes(
        &mut bytes,
        checked_bytes::<usize>(maps.triangle_offsets.len())?,
    )?;
    add_workspace_bytes(
        &mut bytes,
        checked_bytes::<MeshElementSource>(maps.output_vertex_sources.len())?,
    )?;
    add_workspace_bytes(
        &mut bytes,
        checked_bytes::<MeshElementSource>(maps.output_triangle_sources.len())?,
    )?;

    add_workspace_bytes(
        &mut bytes,
        nested_vec_bytes::<ArrangementVertexOccurrence>(&materialization.vertex_provenance)?,
    )?;
    add_workspace_bytes(
        &mut bytes,
        checked_bytes::<ShellTriangleProvenance>(materialization.triangle_provenance.len())?,
    )?;
    let shell_contributors = materialization
        .triangle_provenance
        .iter()
        .try_fold(0_usize, |total, entry| {
            total.checked_add(entry.contributors.len())
        })
        .ok_or(ArrangedBooleanChainError::WorkspaceOverflow)?;
    add_workspace_bytes(
        &mut bytes,
        checked_bytes::<ShellFacetContribution>(shell_contributors)?,
    )?;
    add_workspace_bytes(
        &mut bytes,
        nested_vec_bytes::<u32>(&materialization.source_triangle_outputs)?,
    )?;

    // Mapped provenance is built beside the arrangement provenance before
    // the latter is released. Contributor/occurrence counts cannot increase.
    add_workspace_bytes(
        &mut bytes,
        checked_bytes::<Vec<BooleanChainVertexOccurrence>>(
            materialization.vertex_provenance.len(),
        )?,
    )?;
    let vertex_occurrences = materialization
        .vertex_provenance
        .iter()
        .try_fold(0_usize, |total, row| total.checked_add(row.len()))
        .ok_or(ArrangedBooleanChainError::WorkspaceOverflow)?;
    add_workspace_bytes(
        &mut bytes,
        checked_bytes::<BooleanChainVertexOccurrence>(vertex_occurrences)?,
    )?;
    add_workspace_bytes(
        &mut bytes,
        checked_bytes::<BooleanChainTriangleProvenance>(materialization.triangle_provenance.len())?,
    )?;
    add_workspace_bytes(
        &mut bytes,
        checked_bytes::<BooleanChainFacetContribution>(shell_contributors)?,
    )?;
    let input_count = maps.triangle_offsets.len().saturating_sub(1);
    add_workspace_bytes(&mut bytes, checked_bytes::<Vec<Vec<u32>>>(input_count)?)?;
    add_workspace_bytes(
        &mut bytes,
        checked_bytes::<Vec<u32>>(maps.output_triangle_sources.len())?,
    )?;
    Ok(bytes)
}

fn nested_vec_bytes<T>(rows: &[Vec<T>]) -> Result<usize, ArrangedBooleanChainError> {
    let elements = rows
        .iter()
        .try_fold(0_usize, |total, row| total.checked_add(row.len()))
        .ok_or(ArrangedBooleanChainError::WorkspaceOverflow)?;
    checked_add(
        checked_bytes::<Vec<T>>(rows.len())?,
        checked_bytes::<T>(elements)?,
    )
}

fn checked_bytes<T>(count: usize) -> Result<usize, ArrangedBooleanChainError> {
    checked_mul(count, std::mem::size_of::<T>())
}

fn checked_mul(left: usize, right: usize) -> Result<usize, ArrangedBooleanChainError> {
    left.checked_mul(right)
        .ok_or(ArrangedBooleanChainError::WorkspaceOverflow)
}

fn checked_add(left: usize, right: usize) -> Result<usize, ArrangedBooleanChainError> {
    left.checked_add(right)
        .ok_or(ArrangedBooleanChainError::WorkspaceOverflow)
}

fn add_workspace_bytes(
    total: &mut usize,
    additional: usize,
) -> Result<(), ArrangedBooleanChainError> {
    *total = checked_add(*total, additional)?;
    Ok(())
}

fn check_workspace(required: usize, limit: usize) -> Result<(), ArrangedBooleanChainError> {
    if required > limit {
        Err(ArrangedBooleanChainError::WorkspaceLimit { required, limit })
    } else {
        Ok(())
    }
}

fn try_reserve_exact<T>(
    values: &mut Vec<T>,
    count: usize,
    resource: &'static str,
) -> Result<(), ArrangedBooleanChainError> {
    values
        .try_reserve_exact(count)
        .map_err(|_| ArrangedBooleanChainError::AllocationFailed {
            resource,
            requested_bytes: count.saturating_mul(std::mem::size_of::<T>()),
        })
}

type PositionKey = [u32; 3];
type EdgeGeometryKey = [PositionKey; 2];

fn mod2_boundary_edge_count(
    mesh: &Mesh,
    max_workspace_bytes: usize,
) -> Result<usize, MeshOpsError> {
    let capacity = mesh
        .triangle_count()
        .checked_mul(3)
        .ok_or(MeshOpsError::CountOverflow {
            resource: "parity-cycle edges",
        })?;
    let required_bytes = capacity
        .checked_mul(std::mem::size_of::<EdgeGeometryKey>() + 2 * std::mem::size_of::<usize>())
        .ok_or(MeshOpsError::CountOverflow {
            resource: "parity-cycle workspace bytes",
        })?;
    if required_bytes > max_workspace_bytes {
        return Err(MeshOpsError::ResourceLimit {
            resource: "parity-cycle workspace bytes",
            required: required_bytes,
            limit: max_workspace_bytes,
        });
    }
    let mut odd_edges = HashSet::<EdgeGeometryKey>::new();
    odd_edges
        .try_reserve(capacity)
        .map_err(|_| MeshOpsError::AllocationFailed {
            resource: "parity-cycle edges",
            requested_bytes: capacity.saturating_mul(std::mem::size_of::<EdgeGeometryKey>()),
        })?;
    for triangle in mesh.triangles() {
        for (from, to) in [
            (triangle[0], triangle[1]),
            (triangle[1], triangle[2]),
            (triangle[2], triangle[0]),
        ] {
            let from = position_key(mesh.vertices()[from as usize]);
            let to = position_key(mesh.vertices()[to as usize]);
            let edge = if from <= to { [from, to] } else { [to, from] };
            if !odd_edges.insert(edge) {
                odd_edges.remove(&edge);
            }
        }
    }
    Ok(odd_edges.len())
}

fn position_key(position: [f32; 3]) -> PositionKey {
    position.map(|value| if value == 0.0 { 0 } else { value.to_bits() })
}
