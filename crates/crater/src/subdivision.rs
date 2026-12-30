use glam::Vec3;
use smallvec::SmallVec;

use crate::fast_hash::{U64Map, u64_map_with_capacity, unordered_edge_key};
use crate::topology::triangle_is_degenerate;
use crate::{Error, Mesh, MeshAttributes, Result, TopologyReport};

#[cfg(feature = "gpu-core")]
#[path = "subdivision_plan.rs"]
pub(crate) mod plan;

/// Geometry rule used for one deterministic triangle-refinement step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SubdivisionScheme {
    /// Split every indexed edge at its midpoint without moving source vertices.
    ///
    /// One midpoint is shared by every use of an indexed edge, including an
    /// edge with more than two incident facets. Every source triangle becomes
    /// four children with the same winding. This preserves the indexed surface
    /// incidence rather than trying to repair, orient, or manifoldize it.
    #[default]
    Midpoint,
    /// Apply the Loop subdivision masks described by [`LoopBoundaryRule`] and
    /// [`LoopIrregularRule`]. Connectivity is refined exactly as in `Midpoint`.
    Loop,
}

/// Source-vertex rule on an ordinary open manifold boundary in Loop mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LoopBoundaryRule {
    /// Use `3/4` of the source vertex and `1/8` of each of its two boundary
    /// neighbors. Boundary edge points are always ordinary midpoints.
    #[default]
    Smooth,
    /// Keep source boundary vertices fixed. Boundary edge points are still
    /// ordinary midpoints, so the boundary polyline is refined but not moved.
    Preserve,
}

/// Loop behavior where the classical two-manifold stencil is undefined.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LoopIrregularRule {
    /// Preserve every source vertex on an irregular locus and put edge points
    /// at endpoint midpoints.
    ///
    /// This is the topology-explicit default. It covers edges with incidence
    /// above two, disconnected vertex fans, boundary junctions whose boundary
    /// degree is not two, and vertices of degenerate source facets. No facet is
    /// dropped and no manifold repair is attempted.
    #[default]
    Preserve,
    /// Reject Loop subdivision when any such locus is observed. Midpoint mode
    /// never rejects these inputs.
    Reject,
}

/// Options for one subdivision step.
///
/// Repeated application is intentionally explicit: call [`subdivide_mesh`]
/// again on the returned mesh when more than one level is required. This keeps
/// each report's source-to-output provenance exact and bounded to one step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshSubdivisionOptions {
    pub scheme: SubdivisionScheme,
    pub loop_boundary: LoopBoundaryRule,
    pub loop_irregular: LoopIrregularRule,
}

impl Default for MeshSubdivisionOptions {
    fn default() -> Self {
        Self {
            scheme: SubdivisionScheme::Midpoint,
            loop_boundary: LoopBoundaryRule::Smooth,
            loop_irregular: LoopIrregularRule::Preserve,
        }
    }
}

/// One weighted source vertex used to construct an output vertex.
///
/// Contributions are sorted by source index, consolidated, and sum to one
/// apart from floating-point roundoff.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubdivisionVertexContribution {
    pub source_vertex: u32,
    pub weight: f32,
}

/// The indexed element whose refinement created an output vertex.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubdivisionVertexOrigin {
    /// A retained source-vertex slot. Loop mode may move its value using the
    /// contribution stencil recorded alongside this origin.
    SourceVertex(u32),
    /// A new vertex created for a sorted, undirected source edge.
    SourceEdge([u32; 2]),
}

/// Complete source-weight provenance for one output vertex.
#[derive(Clone, Debug, PartialEq)]
pub struct SubdivisionVertexProvenance {
    pub output_vertex: u32,
    pub origin: SubdivisionVertexOrigin,
    pub contributions: Vec<SubdivisionVertexContribution>,
}

/// Incidence class of a source edge before refinement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubdivisionEdgeClass {
    /// One incident, nondegenerate source triangle.
    Boundary,
    /// Two incident, nondegenerate source triangles. Directed orientation does
    /// not affect the Loop geometric stencil and remains visible in topology.
    Interior,
    /// More than two incident source triangles.
    NonManifold { incidence: u32 },
    /// A self-edge or an edge touching a repeated-index/collinear triangle.
    Degenerate { incidence: u32 },
}

/// Edge-to-vertex provenance retained for every unique indexed source edge.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubdivisionEdgeProvenance {
    pub source_edge: [u32; 2],
    pub output_vertex: u32,
    pub class: SubdivisionEdgeClass,
    /// Sorted source-triangle indices. A degenerate triangle can appear twice
    /// when two of its directed edge slots represent the same indexed edge.
    pub incident_triangles: Vec<u32>,
}

/// One of the four deterministic children of a source triangle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubdivisionTriangleProvenance {
    pub output_triangle: u32,
    pub source_triangle: u32,
    /// `0..=2` identifies the child at that source corner; `3` is the central
    /// child connecting the three edge vertices.
    pub child: u8,
}

/// Auditable structural and source-to-output record for one refinement step.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshSubdivisionReport {
    pub topology_before: TopologyReport,
    pub topology_after: TopologyReport,
    pub vertex_provenance: Vec<SubdivisionVertexProvenance>,
    pub edge_provenance: Vec<SubdivisionEdgeProvenance>,
    pub triangle_provenance: Vec<SubdivisionTriangleProvenance>,
    /// Four output-triangle indices per source triangle, ordered by child.
    pub source_triangle_children: Vec<[u32; 4]>,
    /// Source vertices conservatively held fixed because a classical Loop
    /// stencil was not well-defined. Empty in midpoint mode.
    pub preserved_irregular_source_vertices: Vec<u32>,
}

/// Mesh and report produced by [`subdivide_mesh`].
#[derive(Clone, Debug)]
pub struct MeshSubdivisionResult {
    pub mesh: Mesh,
    pub report: MeshSubdivisionReport,
}

impl Mesh {
    /// Performs one topology-explicit subdivision step.
    pub fn subdivided(&self, options: MeshSubdivisionOptions) -> Result<MeshSubdivisionResult> {
        subdivide_mesh(self, options)
    }
}

/// Refines every source triangle into four indexed children.
///
/// Positions and all present vertex channels use the same recorded linear
/// stencil. Generated normals and tangent directions are normalized; tangent
/// handedness is selected from the weighted sign (with the lowest source index
/// as a deterministic zero-sum tie-break). UVs and colors remain linear.
/// Every child copies its source triangle's material ID.
pub fn subdivide_mesh(
    mesh: &Mesh,
    options: MeshSubdivisionOptions,
) -> Result<MeshSubdivisionResult> {
    let topology_before = mesh.topology_report();
    let degenerate_triangles = source_degenerate_triangles(mesh);
    let mut build = build_edges(
        mesh,
        &degenerate_triangles,
        options.scheme == SubdivisionScheme::Loop,
    )?;
    let vertex_stencils = source_vertex_stencils(mesh, options, &build, &degenerate_triangles)?;

    let output_vertex_count = mesh
        .vertex_count()
        .checked_add(build.edges.len())
        .ok_or_else(|| Error::InvalidOutput("subdivision vertex count overflow".into()))?;
    if u32::try_from(output_vertex_count - 1).is_err() {
        return Err(Error::InvalidOutput(format!(
            "subdivision requires {output_vertex_count} vertices, beyond u32 indexing"
        )));
    }
    let output_triangle_count = mesh
        .triangle_count()
        .checked_mul(4)
        .ok_or_else(|| Error::InvalidOutput("subdivision triangle count overflow".into()))?;
    if u32::try_from(output_triangle_count - 1).is_err() {
        return Err(Error::InvalidOutput(format!(
            "subdivision requires {output_triangle_count} triangles, beyond u32 provenance"
        )));
    }

    let mut vertex_provenance = Vec::with_capacity(output_vertex_count);
    for (source_vertex, contributions) in vertex_stencils.contributions.into_iter().enumerate() {
        vertex_provenance.push(SubdivisionVertexProvenance {
            output_vertex: source_vertex as u32,
            origin: SubdivisionVertexOrigin::SourceVertex(source_vertex as u32),
            contributions,
        });
    }

    let source_vertex_count = u32::try_from(mesh.vertex_count()).map_err(|_| {
        Error::InvalidOutput("subdivision source-vertex count leaves no u32 edge index".into())
    })?;
    let mut edge_provenance = Vec::with_capacity(build.edges.len());
    for (edge_index, edge) in build.edges.iter_mut().enumerate() {
        let output_vertex = source_vertex_count + edge_index as u32;
        edge.output_vertex = output_vertex;
        let contributions = edge_stencil(options.scheme, edge);
        vertex_provenance.push(SubdivisionVertexProvenance {
            output_vertex,
            origin: SubdivisionVertexOrigin::SourceEdge([edge.low, edge.high]),
            contributions,
        });
        edge_provenance.push(SubdivisionEdgeProvenance {
            source_edge: [edge.low, edge.high],
            output_vertex,
            class: edge.class,
            incident_triangles: edge.uses.iter().map(|usage| usage.triangle).collect(),
        });
    }

    debug_assert_eq!(vertex_provenance.len(), output_vertex_count);
    let vertices = evaluate_positions(mesh, &vertex_provenance);
    let attributes = evaluate_attributes(mesh.attributes(), &vertex_provenance);

    let mut triangles = Vec::with_capacity(output_triangle_count);
    let mut triangle_provenance = Vec::with_capacity(output_triangle_count);
    let mut source_triangle_children = Vec::with_capacity(mesh.triangle_count());
    let mut triangle_materials = mesh
        .triangle_materials()
        .map(|_| Vec::with_capacity(output_triangle_count));

    for (source_triangle, &[a, b, c]) in mesh.triangles().iter().enumerate() {
        let [ab_edge, bc_edge, ca_edge] = build.triangle_edges[source_triangle];
        let ab = build.edges[ab_edge as usize].output_vertex;
        let bc = build.edges[bc_edge as usize].output_vertex;
        let ca = build.edges[ca_edge as usize].output_vertex;
        let children = [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]];
        let first_child = triangles.len() as u32;
        source_triangle_children.push([
            first_child,
            first_child + 1,
            first_child + 2,
            first_child + 3,
        ]);
        for (child, triangle) in children.into_iter().enumerate() {
            let output_triangle = triangles.len() as u32;
            triangles.push(triangle);
            triangle_provenance.push(SubdivisionTriangleProvenance {
                output_triangle,
                source_triangle: source_triangle as u32,
                child: child as u8,
            });
            if let (Some(output), Some(source)) =
                (&mut triangle_materials, mesh.triangle_materials())
            {
                output.push(source[source_triangle]);
            }
        }
    }

    let output = Mesh::new_with_attributes(vertices, triangles, attributes, triangle_materials)?;
    let topology_after = output.topology_report();
    Ok(MeshSubdivisionResult {
        mesh: output,
        report: MeshSubdivisionReport {
            topology_before,
            topology_after,
            vertex_provenance,
            edge_provenance,
            triangle_provenance,
            source_triangle_children,
            preserved_irregular_source_vertices: vertex_stencils.preserved_irregular,
        },
    })
}

#[derive(Clone, Copy)]
struct EdgeUse {
    triangle: u32,
    opposite: u32,
}

struct EdgeBuild {
    low: u32,
    high: u32,
    uses: SmallVec<[EdgeUse; 2]>,
    class: SubdivisionEdgeClass,
    output_vertex: u32,
}

struct EdgeBuildResult {
    edges: Vec<EdgeBuild>,
    triangle_edges: Vec<[u32; 3]>,
    neighbors: Vec<Vec<u32>>,
    boundary_neighbors: Vec<Vec<u32>>,
    irregular_vertices: Vec<bool>,
}

fn build_edges(
    mesh: &Mesh,
    degenerate_triangles: &[bool],
    build_loop_adjacency: bool,
) -> Result<EdgeBuildResult> {
    let edge_capacity = mesh.triangle_count().saturating_mul(3) / 2;
    let mut edge_by_key: U64Map<u32> = u64_map_with_capacity(edge_capacity);
    let mut edges: Vec<EdgeBuild> = Vec::with_capacity(edge_capacity);
    let mut triangle_edges = vec![[0_u32; 3]; mesh.triangle_count()];
    let mut incident_triangles = if build_loop_adjacency {
        vec![Vec::new(); mesh.vertex_count()]
    } else {
        Vec::new()
    };

    for (triangle_index, &[a, b, c]) in mesh.triangles().iter().enumerate() {
        if build_loop_adjacency {
            let mut incident = [a, b, c];
            incident.sort_unstable();
            let mut previous = None;
            for source_vertex in incident {
                if previous != Some(source_vertex) {
                    incident_triangles[source_vertex as usize].push(triangle_index as u32);
                    previous = Some(source_vertex);
                }
            }
        }

        for (slot, (from, to, opposite)) in
            [(a, b, c), (b, c, a), (c, a, b)].into_iter().enumerate()
        {
            let key = unordered_edge_key(from, to);
            let edge_index = if let Some(&existing) = edge_by_key.get(&key) {
                existing
            } else {
                let next = u32::try_from(edges.len()).map_err(|_| {
                    Error::InvalidOutput("subdivision unique-edge count exceeds u32".into())
                })?;
                let (low, high) = if from <= to { (from, to) } else { (to, from) };
                edges.push(EdgeBuild {
                    low,
                    high,
                    uses: SmallVec::new(),
                    class: SubdivisionEdgeClass::Boundary,
                    output_vertex: 0,
                });
                edge_by_key.insert(key, next);
                next
            };
            edges[edge_index as usize].uses.push(EdgeUse {
                triangle: triangle_index as u32,
                opposite,
            });
            triangle_edges[triangle_index][slot] = edge_index;
        }
    }

    let mut neighbors = if build_loop_adjacency {
        vec![Vec::new(); mesh.vertex_count()]
    } else {
        Vec::new()
    };
    let mut boundary_neighbors = if build_loop_adjacency {
        vec![Vec::new(); mesh.vertex_count()]
    } else {
        Vec::new()
    };
    let mut fan_links = if build_loop_adjacency {
        vec![Vec::new(); mesh.vertex_count()]
    } else {
        Vec::new()
    };
    let mut irregular_vertices = if build_loop_adjacency {
        vec![false; mesh.vertex_count()]
    } else {
        Vec::new()
    };
    if build_loop_adjacency {
        for (triangle_index, &is_degenerate) in degenerate_triangles.iter().enumerate() {
            if is_degenerate {
                for &vertex in &mesh.triangles()[triangle_index] {
                    irregular_vertices[vertex as usize] = true;
                }
            }
        }
    }

    for edge in &mut edges {
        edge.uses
            .sort_unstable_by_key(|usage| (usage.triangle, usage.opposite));
        let touches_degenerate = edge
            .uses
            .iter()
            .any(|usage| degenerate_triangles[usage.triangle as usize]);
        edge.class = if edge.low == edge.high || touches_degenerate {
            SubdivisionEdgeClass::Degenerate {
                incidence: edge.uses.len() as u32,
            }
        } else {
            match edge.uses.len() {
                1 => SubdivisionEdgeClass::Boundary,
                2 => SubdivisionEdgeClass::Interior,
                incidence => SubdivisionEdgeClass::NonManifold {
                    incidence: incidence as u32,
                },
            }
        };

        if !build_loop_adjacency {
            continue;
        }

        if edge.low == edge.high {
            irregular_vertices[edge.low as usize] = true;
            continue;
        }
        neighbors[edge.low as usize].push(edge.high);
        neighbors[edge.high as usize].push(edge.low);
        match edge.class {
            SubdivisionEdgeClass::Boundary => {
                boundary_neighbors[edge.low as usize].push(edge.high);
                boundary_neighbors[edge.high as usize].push(edge.low);
            }
            SubdivisionEdgeClass::Interior => {
                let first = edge.uses[0].triangle;
                let second = edge.uses[1].triangle;
                if first != second {
                    fan_links[edge.low as usize].push((first, second));
                    fan_links[edge.high as usize].push((first, second));
                }
            }
            SubdivisionEdgeClass::NonManifold { .. } | SubdivisionEdgeClass::Degenerate { .. } => {
                irregular_vertices[edge.low as usize] = true;
                irregular_vertices[edge.high as usize] = true;
            }
        }
    }

    if build_loop_adjacency {
        for vertex in 0..mesh.vertex_count() {
            neighbors[vertex].sort_unstable();
            neighbors[vertex].dedup();
            boundary_neighbors[vertex].sort_unstable();
            boundary_neighbors[vertex].dedup();
            if !boundary_neighbors[vertex].is_empty() && boundary_neighbors[vertex].len() != 2 {
                irregular_vertices[vertex] = true;
            }
            if !fan_is_connected(&incident_triangles[vertex], &fan_links[vertex]) {
                irregular_vertices[vertex] = true;
            }
        }
    }

    Ok(EdgeBuildResult {
        edges,
        triangle_edges,
        neighbors,
        boundary_neighbors,
        irregular_vertices,
    })
}

struct SourceVertexStencils {
    contributions: Vec<Vec<SubdivisionVertexContribution>>,
    preserved_irregular: Vec<u32>,
}

fn source_vertex_stencils(
    mesh: &Mesh,
    options: MeshSubdivisionOptions,
    build: &EdgeBuildResult,
    _degenerate_triangles: &[bool],
) -> Result<SourceVertexStencils> {
    if options.scheme == SubdivisionScheme::Loop
        && options.loop_irregular == LoopIrregularRule::Reject
        && let Some(vertex) = build.irregular_vertices.iter().position(|&value| value)
    {
        return Err(Error::InvalidOutput(format!(
            "Loop subdivision encountered an irregular locus at source vertex {vertex}"
        )));
    }

    let mut contributions = Vec::with_capacity(mesh.vertex_count());
    let mut preserved_irregular = Vec::new();
    for source_vertex in 0..mesh.vertex_count() {
        let source = source_vertex as u32;
        if options.scheme == SubdivisionScheme::Midpoint {
            contributions.push(single_contribution(source));
            continue;
        }
        if build.irregular_vertices[source_vertex] {
            preserved_irregular.push(source);
            contributions.push(single_contribution(source));
            continue;
        }

        let boundary = &build.boundary_neighbors[source_vertex];
        if !boundary.is_empty() {
            contributions.push(match options.loop_boundary {
                LoopBoundaryRule::Preserve => single_contribution(source),
                LoopBoundaryRule::Smooth => consolidate_contributions([
                    (source, 0.75),
                    (boundary[0], 0.125),
                    (boundary[1], 0.125),
                ]),
            });
            continue;
        }

        let neighbors = &build.neighbors[source_vertex];
        if neighbors.is_empty() {
            contributions.push(single_contribution(source));
            continue;
        }
        let valence = neighbors.len() as f32;
        let beta = if neighbors.len() == 3 {
            3.0 / 16.0
        } else {
            3.0 / (8.0 * valence)
        };
        let mut stencil = Vec::with_capacity(neighbors.len() + 1);
        stencil.push((source, 1.0 - valence * beta));
        stencil.extend(neighbors.iter().map(|&neighbor| (neighbor, beta)));
        contributions.push(consolidate_contributions(stencil));
    }

    Ok(SourceVertexStencils {
        contributions,
        preserved_irregular,
    })
}

fn edge_stencil(scheme: SubdivisionScheme, edge: &EdgeBuild) -> Vec<SubdivisionVertexContribution> {
    if scheme == SubdivisionScheme::Loop
        && edge.class == SubdivisionEdgeClass::Interior
        && edge.uses.len() == 2
    {
        consolidate_contributions([
            (edge.low, 3.0 / 8.0),
            (edge.high, 3.0 / 8.0),
            (edge.uses[0].opposite, 1.0 / 8.0),
            (edge.uses[1].opposite, 1.0 / 8.0),
        ])
    } else {
        consolidate_contributions([(edge.low, 0.5), (edge.high, 0.5)])
    }
}

fn single_contribution(source_vertex: u32) -> Vec<SubdivisionVertexContribution> {
    vec![SubdivisionVertexContribution {
        source_vertex,
        weight: 1.0,
    }]
}

fn consolidate_contributions(
    contributions: impl IntoIterator<Item = (u32, f32)>,
) -> Vec<SubdivisionVertexContribution> {
    let mut contributions = contributions.into_iter().collect::<Vec<_>>();
    contributions.sort_unstable_by_key(|&(source, _)| source);
    let mut consolidated: Vec<SubdivisionVertexContribution> = Vec::new();
    for (source_vertex, weight) in contributions {
        if let Some(last) = consolidated.last_mut()
            && last.source_vertex == source_vertex
        {
            last.weight += weight;
        } else {
            consolidated.push(SubdivisionVertexContribution {
                source_vertex,
                weight,
            });
        }
    }
    consolidated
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

fn source_degenerate_triangles(mesh: &Mesh) -> Vec<bool> {
    mesh.triangles()
        .iter()
        .map(|&triangle| triangle_is_degenerate(mesh, triangle))
        .collect()
}

fn evaluate_positions(mesh: &Mesh, provenance: &[SubdivisionVertexProvenance]) -> Vec<[f32; 3]> {
    provenance
        .iter()
        .map(|entry| weighted_array(mesh.vertices(), &entry.contributions))
        .collect()
}

fn evaluate_attributes(
    attributes: &MeshAttributes,
    provenance: &[SubdivisionVertexProvenance],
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
    contributions: &[SubdivisionVertexContribution],
) -> [f32; N] {
    if let [only] = contributions
        && only.weight == 1.0
    {
        return values[only.source_vertex as usize];
    }
    std::array::from_fn(|component| {
        contributions
            .iter()
            .map(|entry| {
                f64::from(values[entry.source_vertex as usize][component]) * f64::from(entry.weight)
            })
            .sum::<f64>() as f32
    })
}

fn weighted_direction(
    values: &[[f32; 3]],
    contributions: &[SubdivisionVertexContribution],
) -> [f32; 3] {
    if let [only] = contributions
        && only.weight == 1.0
    {
        return values[only.source_vertex as usize];
    }
    let value = Vec3::from(weighted_array(values, contributions)).normalize_or_zero();
    value.to_array()
}

fn weighted_tangent(
    values: &[[f32; 4]],
    contributions: &[SubdivisionVertexContribution],
) -> [f32; 4] {
    if let [only] = contributions
        && only.weight == 1.0
    {
        return values[only.source_vertex as usize];
    }
    let weighted = weighted_array(values, contributions);
    let direction = Vec3::new(weighted[0], weighted[1], weighted[2]).normalize_or_zero();
    let representative = values[contributions[0].source_vertex as usize][3];
    let handedness = if weighted[3] == 0.0 {
        representative
    } else {
        weighted[3].signum()
    };
    [direction.x, direction.y, direction.z, handedness]
}

/// Every output vertex's stencil (source vertices, then edge points in
/// first-occurrence edge order) as CSR offsets and `[source, weight bits]`
/// entries, with the unique-edge count: the reference for the parallel GPU
/// plan of [`plan`]. Errors exactly where [`subdivide_mesh`] rejects.
#[cfg(all(test, feature = "gpu-core"))]
pub(crate) fn stencil_plan(
    mesh: &Mesh,
    options: MeshSubdivisionOptions,
) -> Result<(Vec<u32>, Vec<[u32; 2]>, usize)> {
    let degenerate_triangles = source_degenerate_triangles(mesh);
    let build = build_edges(
        mesh,
        &degenerate_triangles,
        options.scheme == SubdivisionScheme::Loop,
    )?;
    let vertex_stencils = source_vertex_stencils(mesh, options, &build, &degenerate_triangles)?;
    let mut offsets = Vec::with_capacity(mesh.vertex_count() + build.edges.len() + 1);
    let mut entries = Vec::new();
    offsets.push(0);
    let edge_stencils = build.edges.iter().map(|edge| edge_stencil(options.scheme, edge));
    for stencil in vertex_stencils.contributions.into_iter().chain(edge_stencils) {
        entries.extend(
            stencil
                .iter()
                .map(|entry| [entry.source_vertex, entry.weight.to_bits()]),
        );
        let end = u32::try_from(entries.len())
            .map_err(|_| Error::InvalidOutput("subdivision stencil exceeds u32".into()))?;
        offsets.push(end);
    }
    Ok((offsets, entries, build.edges.len()))
}
