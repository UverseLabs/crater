//! Connected intersection graphs for two or more triangle-mesh instances.
//!
//! Unlike independent pairwise queries, this path constructs one conforming
//! self-arrangement of the geometry-only concatenation.  Pairwise curves are
//! consequently split at certified transverse triple events and share one
//! graph vertex there.  Contacts belonging wholly to one input are discarded.

use std::collections::{BTreeMap, BTreeSet};

use glam::{DMat4, DVec3, Mat4, Vec3};
use thiserror::Error;

use crate::arrangement::{
    ArrangementError, ArrangementLimits, ArrangementOptions, ArrangementVertexOccurrence,
    EmbeddedIntersectionSource,
};
use crate::similarity::decompose_uniform_similarity;
use crate::{
    IntersectionError, IntersectionJunction, IntersectionLimits, IntersectionOptions,
    IntersectionPath, IntersectionSegmentKind, Mesh, MeshCollider, MeshInstance,
    SelfCollisionFilter, TriangleContactKind, TrianglePair, trace_mesh_intersection,
};

/// One source triangle in an N-input query.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NaryTriangle {
    pub input: u32,
    pub triangle: u32,
}

/// Canonical source pair. `a.input` is always smaller than `b.input`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NaryTrianglePair {
    pub a: NaryTriangle,
    pub b: NaryTriangle,
}

/// Provenance for one N-input embedded point or atomic edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum NaryIntersectionSource {
    Contact {
        pair: NaryTrianglePair,
        kind: TriangleContactKind,
    },
    CoplanarOverlapVertex {
        pair: NaryTrianglePair,
        vertex: u32,
    },
    CoplanarOverlapEdge {
        pair: NaryTrianglePair,
        edge: u32,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct NaryIntersectionPoint {
    pub position: [f64; 3],
    pub sources: Vec<NaryIntersectionSource>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NaryIntersectionSegment {
    pub points: [u32; 2],
    pub kind: IntersectionSegmentKind,
    pub sources: Vec<NaryIntersectionSource>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NaryIntersectionPointContact {
    pub point: u32,
    pub pair: NaryTrianglePair,
    pub kind: TriangleContactKind,
}

/// One ordered pairwise coplanar-overlap polygon referencing global graph
/// points. Positive-area overlaps remain two-dimensional output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NaryCoplanarOverlap {
    pub pair: NaryTrianglePair,
    pub points: Vec<u32>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NaryIntersectionDiagnostics {
    pub inputs: usize,
    pub source_vertices: usize,
    pub source_triangles: usize,
    pub arranged_vertices: usize,
    pub arranged_triangles: usize,
    pub graph_points: usize,
    pub graph_segments: usize,
    pub graph_paths: usize,
    pub graph_junctions: usize,
    pub point_contacts: usize,
    pub coplanar_overlap_polygons: usize,
    pub maximum_equivalent_position_distance: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NaryMeshIntersection {
    pub points: Vec<NaryIntersectionPoint>,
    pub segments: Vec<NaryIntersectionSegment>,
    pub paths: Vec<IntersectionPath>,
    pub junctions: Vec<IntersectionJunction>,
    pub point_contacts: Vec<NaryIntersectionPointContact>,
    pub coplanar_overlaps: Vec<NaryCoplanarOverlap>,
    pub diagnostics: NaryIntersectionDiagnostics,
}

impl NaryMeshIntersection {
    pub fn is_empty(&self) -> bool {
        self.segments.is_empty()
            && self.point_contacts.is_empty()
            && self.coplanar_overlaps.is_empty()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NaryIntersectionOptions {
    pub intersection: IntersectionOptions,
    pub arrangement_limits: ArrangementLimits,
}

#[derive(Debug, Error)]
pub enum NaryIntersectionError {
    #[error("an N-mesh intersection requires at least two inputs, received {0}")]
    TooFewInputs(usize),
    #[error("N-mesh intersection {entity} count {count} cannot be represented by 32-bit IDs")]
    IndexOverflow { entity: &'static str, count: usize },
    #[error(
        "N-mesh intersection {resource} requires {required}, exceeding its configured limit {limit}"
    )]
    LimitExceeded {
        resource: &'static str,
        required: usize,
        limit: usize,
    },
    #[error("N-mesh intersection allocation failed")]
    AllocationFailed,
    #[error("the conforming arrangement returned inconsistent embedded provenance: {0}")]
    InconsistentArrangement(&'static str),
    #[error(transparent)]
    Arrangement(#[from] ArrangementError),
    #[error(transparent)]
    Intersection(#[from] IntersectionError),
    #[error(transparent)]
    Source(#[from] crate::Error),
}

pub type NaryIntersectionResult<T> = Result<T, NaryIntersectionError>;

#[derive(Clone, Copy)]
struct SourceElement {
    input: u32,
    element: u32,
}

struct ConcatenatedGeometry {
    mesh: Mesh,
    vertices: Vec<SourceElement>,
    triangles: Vec<SourceElement>,
}

/// Compute one globally connected intersection graph for all input instances.
///
/// The query supports open, manifold, and non-manifold triangle soups. Input
/// attributes and materials are intentionally not copied because this is a
/// geometry query; provenance always refers back to the original inputs.
pub fn trace_nary_mesh_intersection(
    inputs: &[MeshInstance<'_>],
    options: NaryIntersectionOptions,
) -> NaryIntersectionResult<NaryMeshIntersection> {
    trace_nary(inputs, options, false)
}

/// Like [`trace_nary_mesh_intersection`], but points that become one place in
/// `f32` may be one point of the graph; see
/// [`MeshColliderInstance::arrange_intersection_rounded`](crate::MeshColliderInstance::arrange_intersection_rounded).
pub fn trace_nary_mesh_intersection_rounded(
    inputs: &[MeshInstance<'_>],
    options: NaryIntersectionOptions,
) -> NaryIntersectionResult<NaryMeshIntersection> {
    trace_nary(inputs, options, true)
}

fn trace_nary(
    inputs: &[MeshInstance<'_>],
    mut options: NaryIntersectionOptions,
    rounded: bool,
) -> NaryIntersectionResult<NaryMeshIntersection> {
    if inputs.len() < 2 {
        return Err(NaryIntersectionError::TooFewInputs(inputs.len()));
    }
    u32::try_from(inputs.len()).map_err(|_| NaryIntersectionError::IndexOverflow {
        entity: "inputs",
        count: inputs.len(),
    })?;
    if let [a, b] = inputs {
        return trace_binary_fast_path(*a, *b, options.intersection);
    }
    let concatenated = concatenate_geometry(inputs, options.arrangement_limits)?;
    options.intersection.self_collision = SelfCollisionFilter::DistinctTriangles;
    let collider = MeshCollider::new(&concatenated.mesh);
    let arrangement_options = ArrangementOptions {
        intersection: options.intersection,
        limits: options.arrangement_limits,
    };
    let arrangement = if rounded {
        collider.arrange_self_intersection_rounded(Mat4::IDENTITY, arrangement_options)?
    } else {
        collider.arrange_self_intersection(Mat4::IDENTITY, arrangement_options)?
    };
    assemble_nary_graph(
        inputs,
        concatenated,
        arrangement,
        options.intersection.limits,
    )
}

fn trace_binary_fast_path(
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
    options: IntersectionOptions,
) -> NaryIntersectionResult<NaryMeshIntersection> {
    let binary = trace_mesh_intersection(a, b, options)?;
    let pair = |pair: TrianglePair| NaryTrianglePair {
        a: NaryTriangle {
            input: 0,
            triangle: pair.triangle_a,
        },
        b: NaryTriangle {
            input: 1,
            triangle: pair.triangle_b,
        },
    };
    let point_capacity = binary
        .points
        .len()
        .checked_add(binary.diagnostics.coplanar_overlap_vertices)
        .ok_or(NaryIntersectionError::AllocationFailed)?;
    check_limit(
        "graph points",
        point_capacity,
        options.limits.max_graph_points,
    )?;
    let mut points = try_vec_capacity(point_capacity)?;
    points.extend(binary.points.iter().map(|point| NaryIntersectionPoint {
        position: point.position,
        sources: Vec::new(),
    }));
    let mut segments = try_vec_capacity(binary.segments.len())?;
    for segment in &binary.segments {
        let contact_kind = match segment.kind {
            IntersectionSegmentKind::Transverse => TriangleContactKind::Segment,
            IntersectionSegmentKind::CoplanarBoundary => TriangleContactKind::CoplanarTouch,
        };
        let sources = segment
            .source_pairs
            .iter()
            .copied()
            .map(|source_pair| NaryIntersectionSource::Contact {
                pair: pair(source_pair),
                kind: contact_kind,
            })
            .collect::<Vec<_>>();
        for point in segment.points {
            points[point as usize].sources.extend_from_slice(&sources);
        }
        segments.push(NaryIntersectionSegment {
            points: segment.points,
            kind: segment.kind,
            sources,
        });
    }
    let mut point_contacts = try_vec_capacity(binary.point_contacts.len())?;
    for contact in &binary.point_contacts {
        let pair = pair(contact.pair);
        points[contact.point as usize]
            .sources
            .push(NaryIntersectionSource::Contact {
                pair,
                kind: contact.kind,
            });
        point_contacts.push(NaryIntersectionPointContact {
            point: contact.point,
            pair,
            kind: contact.kind,
        });
    }
    let mut coplanar_overlaps = try_vec_capacity(binary.coplanar_overlaps.len())?;
    for overlap in &binary.coplanar_overlaps {
        let pair = pair(overlap.pair);
        let mut polygon = try_vec_capacity(overlap.points.len())?;
        for (vertex, occurrence) in overlap.points.iter().enumerate() {
            let point = checked_u32(points.len(), "graph points")?;
            let vertex = checked_u32(vertex, "coplanar polygon vertices")?;
            points.push(NaryIntersectionPoint {
                position: occurrence.position,
                sources: vec![NaryIntersectionSource::CoplanarOverlapVertex { pair, vertex }],
            });
            polygon.push(point);
        }
        coplanar_overlaps.push(NaryCoplanarOverlap {
            pair,
            points: polygon,
        });
    }
    for point in &mut points {
        point.sources.sort_unstable();
        point.sources.dedup();
    }
    let source_vertices = a
        .mesh
        .vertex_count()
        .checked_add(b.mesh.vertex_count())
        .ok_or(NaryIntersectionError::AllocationFailed)?;
    let source_triangles = a
        .mesh
        .triangle_count()
        .checked_add(b.mesh.triangle_count())
        .ok_or(NaryIntersectionError::AllocationFailed)?;
    let diagnostics = NaryIntersectionDiagnostics {
        inputs: 2,
        source_vertices,
        source_triangles,
        arranged_vertices: source_vertices,
        arranged_triangles: source_triangles,
        graph_points: points.len(),
        graph_segments: segments.len(),
        graph_paths: binary.paths.len(),
        graph_junctions: binary.junctions.len(),
        point_contacts: point_contacts.len(),
        coplanar_overlap_polygons: coplanar_overlaps.len(),
        maximum_equivalent_position_distance: binary.diagnostics.maximum_join_distance,
    };
    Ok(NaryMeshIntersection {
        points,
        segments,
        paths: binary.paths,
        junctions: binary.junctions,
        point_contacts,
        coplanar_overlaps,
        diagnostics,
    })
}

fn concatenate_geometry(
    inputs: &[MeshInstance<'_>],
    limits: ArrangementLimits,
) -> NaryIntersectionResult<ConcatenatedGeometry> {
    let source_vertices = inputs.iter().try_fold(0usize, |total, input| {
        total
            .checked_add(input.mesh.vertex_count())
            .ok_or(NaryIntersectionError::AllocationFailed)
    })?;
    let source_triangles = inputs.iter().try_fold(0usize, |total, input| {
        total
            .checked_add(input.mesh.triangle_count())
            .ok_or(NaryIntersectionError::AllocationFailed)
    })?;
    check_limit(
        "source vertices",
        source_vertices,
        limits.max_output_vertices_per_operand,
    )?;
    check_limit(
        "source triangles",
        source_triangles,
        limits.max_output_triangles_per_operand,
    )?;
    checked_u32(source_vertices, "source vertices")?;
    checked_u32(source_triangles, "source triangles")?;

    let mut vertices = try_vec_capacity(source_vertices)?;
    let mut triangles = try_vec_capacity(source_triangles)?;
    let mut vertex_sources = try_vec_capacity(source_vertices)?;
    let mut triangle_sources = try_vec_capacity(source_triangles)?;
    for (input_index, instance) in inputs.iter().copied().enumerate() {
        decompose_uniform_similarity(instance.transform)?;
        let input_id = checked_u32(input_index, "inputs")?;
        let vertex_offset = checked_u32(vertices.len(), "source vertices")?;
        for (vertex, &position) in instance.mesh.vertices().iter().enumerate() {
            let world = instance.transform.transform_point3(Vec3::from(position));
            if !world.is_finite() {
                return Err(crate::Error::UnsupportedTransform.into());
            }
            vertices.push(world.to_array());
            vertex_sources.push(SourceElement {
                input: input_id,
                element: checked_u32(vertex, "input vertices")?,
            });
        }
        for (triangle, &indices) in instance.mesh.triangles().iter().enumerate() {
            let offset = |vertex: u32| {
                vertex
                    .checked_add(vertex_offset)
                    .ok_or(NaryIntersectionError::IndexOverflow {
                        entity: "source vertices",
                        count: source_vertices,
                    })
            };
            triangles.push([
                offset(indices[0])?,
                offset(indices[1])?,
                offset(indices[2])?,
            ]);
            triangle_sources.push(SourceElement {
                input: input_id,
                element: checked_u32(triangle, "input triangles")?,
            });
        }
    }
    let mesh = Mesh::new(vertices, triangles)?;
    Ok(ConcatenatedGeometry {
        mesh,
        vertices: vertex_sources,
        triangles: triangle_sources,
    })
}

fn assemble_nary_graph(
    inputs: &[MeshInstance<'_>],
    concatenated: ConcatenatedGeometry,
    arrangement: crate::SelfMeshArrangement,
    limits: IntersectionLimits,
) -> NaryIntersectionResult<NaryMeshIntersection> {
    let arranged = &arrangement.arranged;
    let mut union = VertexUnion::new(arranged.mesh.vertex_count())?;
    for group in &arrangement.contact_vertex_equivalence {
        let Some((&first, rest)) = group.split_first() else {
            continue;
        };
        for &vertex in rest {
            union.join(first, vertex)?;
        }
    }
    let mut equivalent_members = BTreeMap::<u32, Vec<u32>>::new();
    for group in &arrangement.contact_vertex_equivalence {
        for &vertex in group {
            let root = union.root(vertex)?;
            equivalent_members.entry(root).or_default().push(vertex);
        }
    }
    for members in equivalent_members.values_mut() {
        members.sort_unstable();
        members.dedup();
    }

    let mut point_sources = BTreeMap::<u32, BTreeSet<NaryIntersectionSource>>::new();
    let mut segment_sources =
        BTreeMap::<([u32; 2], IntersectionSegmentKind), BTreeSet<NaryIntersectionSource>>::new();
    let mut coplanar_vertices = BTreeMap::<NaryTrianglePair, BTreeMap<u32, u32>>::new();

    for point in &arranged.intersection_points {
        let vertex = union.root(point.vertex)?;
        for &source in &point.sources {
            let Some(source) = translate_source(source, &concatenated.triangles)? else {
                continue;
            };
            point_sources.entry(vertex).or_default().insert(source);
            if let NaryIntersectionSource::CoplanarOverlapVertex {
                pair,
                vertex: polygon_vertex,
            } = source
            {
                let previous = coplanar_vertices
                    .entry(pair)
                    .or_default()
                    .insert(polygon_vertex, vertex);
                if previous.is_some_and(|previous| previous != vertex) {
                    return Err(NaryIntersectionError::InconsistentArrangement(
                        "one coplanar polygon vertex has multiple graph vertices",
                    ));
                }
            }
        }
    }

    for edge in &arranged.intersection_edges {
        let mut endpoints = [union.root(edge.vertices[0])?, union.root(edge.vertices[1])?];
        endpoints.sort_unstable();
        for &source in &edge.sources {
            let Some(source) = translate_source(source, &concatenated.triangles)? else {
                continue;
            };
            point_sources
                .entry(endpoints[0])
                .or_default()
                .insert(source);
            point_sources
                .entry(endpoints[1])
                .or_default()
                .insert(source);
            let kind = match source {
                NaryIntersectionSource::Contact {
                    kind: TriangleContactKind::Segment,
                    ..
                } => Some(IntersectionSegmentKind::Transverse),
                NaryIntersectionSource::Contact {
                    kind: TriangleContactKind::CoplanarTouch,
                    ..
                } => Some(IntersectionSegmentKind::CoplanarBoundary),
                _ => None,
            };
            if endpoints[0] != endpoints[1]
                && let Some(kind) = kind
            {
                segment_sources
                    .entry((endpoints, kind))
                    .or_default()
                    .insert(source);
            }
        }
    }

    check_limit("graph points", point_sources.len(), limits.max_graph_points)?;
    check_limit(
        "graph segments",
        segment_sources.len(),
        limits.max_graph_segments,
    )?;
    let mut canonical_to_point = BTreeMap::<u32, u32>::new();
    let mut points = try_vec_capacity(point_sources.len())?;
    let mut maximum_equivalent_position_distance = 0.0f64;
    for (vertex, sources) in point_sources {
        let point = checked_u32(points.len(), "graph points")?;
        let position = reconstructed_position(vertex, inputs, &concatenated, arranged)?;
        for &equivalent in equivalent_members
            .get(&vertex)
            .map_or(&[vertex][..], Vec::as_slice)
        {
            let candidate = reconstructed_position(equivalent, inputs, &concatenated, arranged)?;
            maximum_equivalent_position_distance = maximum_equivalent_position_distance
                .max(DVec3::from_array(position).distance(DVec3::from_array(candidate)));
        }
        canonical_to_point.insert(vertex, point);
        points.push(NaryIntersectionPoint {
            position,
            sources: sources.into_iter().collect(),
        });
    }

    let mut segments = try_vec_capacity(segment_sources.len())?;
    for ((vertices, kind), sources) in segment_sources {
        let points = [
            *canonical_to_point.get(&vertices[0]).ok_or(
                NaryIntersectionError::InconsistentArrangement(
                    "segment endpoint is absent from the point table",
                ),
            )?,
            *canonical_to_point.get(&vertices[1]).ok_or(
                NaryIntersectionError::InconsistentArrangement(
                    "segment endpoint is absent from the point table",
                ),
            )?,
        ];
        segments.push(NaryIntersectionSegment {
            points,
            kind,
            sources: sources.into_iter().collect(),
        });
    }
    segments.sort_unstable_by(|left, right| {
        left.points
            .cmp(&right.points)
            .then_with(|| left.kind.cmp(&right.kind))
            .then_with(|| left.sources.cmp(&right.sources))
    });

    let mut overlaps = try_vec_capacity(coplanar_vertices.len())?;
    for (pair, polygon) in coplanar_vertices {
        let mut points_in_polygon = try_vec_capacity(polygon.len())?;
        for (expected, (vertex, canonical)) in polygon.into_iter().enumerate() {
            if vertex as usize != expected {
                return Err(NaryIntersectionError::InconsistentArrangement(
                    "coplanar polygon vertex IDs are not contiguous",
                ));
            }
            points_in_polygon.push(*canonical_to_point.get(&canonical).ok_or(
                NaryIntersectionError::InconsistentArrangement(
                    "coplanar polygon vertex is absent from the point table",
                ),
            )?);
        }
        overlaps.push(NaryCoplanarOverlap {
            pair,
            points: points_in_polygon,
        });
    }

    let point_contacts = assemble_point_contacts(&points, &segments)?;
    let (paths, junctions) = assemble_paths(points.len(), &segments, limits)?;
    let diagnostics = NaryIntersectionDiagnostics {
        inputs: inputs.len(),
        source_vertices: concatenated.mesh.vertex_count(),
        source_triangles: concatenated.mesh.triangle_count(),
        arranged_vertices: arranged.mesh.vertex_count(),
        arranged_triangles: arranged.mesh.triangle_count(),
        graph_points: points.len(),
        graph_segments: segments.len(),
        graph_paths: paths.len(),
        graph_junctions: junctions.len(),
        point_contacts: point_contacts.len(),
        coplanar_overlap_polygons: overlaps.len(),
        maximum_equivalent_position_distance,
    };
    Ok(NaryMeshIntersection {
        points,
        segments,
        paths,
        junctions,
        point_contacts,
        coplanar_overlaps: overlaps,
        diagnostics,
    })
}

fn translate_source(
    source: EmbeddedIntersectionSource,
    triangles: &[SourceElement],
) -> NaryIntersectionResult<Option<NaryIntersectionSource>> {
    let pair = match source {
        EmbeddedIntersectionSource::Contact { pair, .. }
        | EmbeddedIntersectionSource::CoplanarOverlapVertex { pair, .. }
        | EmbeddedIntersectionSource::CoplanarOverlapEdge { pair, .. } => pair,
    };
    let a = *triangles.get(pair.triangle_a as usize).ok_or(
        NaryIntersectionError::InconsistentArrangement("source triangle A is out of range"),
    )?;
    let b = *triangles.get(pair.triangle_b as usize).ok_or(
        NaryIntersectionError::InconsistentArrangement("source triangle B is out of range"),
    )?;
    if a.input == b.input {
        return Ok(None);
    }
    let pair = if a.input < b.input {
        NaryTrianglePair {
            a: NaryTriangle {
                input: a.input,
                triangle: a.element,
            },
            b: NaryTriangle {
                input: b.input,
                triangle: b.element,
            },
        }
    } else {
        NaryTrianglePair {
            a: NaryTriangle {
                input: b.input,
                triangle: b.element,
            },
            b: NaryTriangle {
                input: a.input,
                triangle: a.element,
            },
        }
    };
    Ok(Some(match source {
        EmbeddedIntersectionSource::Contact { kind, .. } => {
            NaryIntersectionSource::Contact { pair, kind }
        }
        EmbeddedIntersectionSource::CoplanarOverlapVertex { vertex, .. } => {
            NaryIntersectionSource::CoplanarOverlapVertex { pair, vertex }
        }
        EmbeddedIntersectionSource::CoplanarOverlapEdge { edge, .. } => {
            NaryIntersectionSource::CoplanarOverlapEdge { pair, edge }
        }
    }))
}

fn reconstructed_position(
    vertex: u32,
    inputs: &[MeshInstance<'_>],
    concatenated: &ConcatenatedGeometry,
    arranged: &crate::ArrangedMesh,
) -> NaryIntersectionResult<[f64; 3]> {
    let provenance = arranged
        .vertex_provenance
        .get(vertex as usize)
        .and_then(|records| records.first())
        .ok_or(NaryIntersectionError::InconsistentArrangement(
            "graph point has no vertex provenance",
        ))?;
    let position = match *provenance {
        ArrangementVertexOccurrence::SourceVertex { vertex } => {
            let source = *concatenated.vertices.get(vertex as usize).ok_or(
                NaryIntersectionError::InconsistentArrangement("source vertex is out of range"),
            )?;
            DVec3::from_array(transform_point_f64(
                inputs[source.input as usize],
                source.element,
            )?)
        }
        ArrangementVertexOccurrence::SourceTriangle {
            triangle,
            barycentric,
        } => {
            let source = *concatenated.triangles.get(triangle as usize).ok_or(
                NaryIntersectionError::InconsistentArrangement("source triangle is out of range"),
            )?;
            let instance = inputs[source.input as usize];
            let indices = instance.mesh.triangles()[source.element as usize];
            let a = DVec3::from_array(transform_point_f64(instance, indices[0])?);
            let b = DVec3::from_array(transform_point_f64(instance, indices[1])?);
            let c = DVec3::from_array(transform_point_f64(instance, indices[2])?);
            a * barycentric[0] + b * barycentric[1] + c * barycentric[2]
        }
    };
    if !position.is_finite() {
        return Err(NaryIntersectionError::InconsistentArrangement(
            "reconstructed graph position is non-finite",
        ));
    }
    Ok(position.to_array())
}

fn transform_point_f64(
    instance: MeshInstance<'_>,
    vertex: u32,
) -> NaryIntersectionResult<[f64; 3]> {
    let local = instance.mesh.vertices().get(vertex as usize).ok_or(
        NaryIntersectionError::InconsistentArrangement("input vertex is out of range"),
    )?;
    let transform = DMat4::from_cols_array(&instance.transform.to_cols_array().map(f64::from));
    Ok(transform
        .transform_point3(DVec3::from_array(local.map(f64::from)))
        .to_array())
}

fn assemble_point_contacts(
    points: &[NaryIntersectionPoint],
    segments: &[NaryIntersectionSegment],
) -> NaryIntersectionResult<Vec<NaryIntersectionPointContact>> {
    let mut incident = BTreeSet::new();
    for segment in segments {
        for source in &segment.sources {
            let NaryIntersectionSource::Contact { pair, kind } = *source else {
                continue;
            };
            incident.insert((segment.points[0], pair, kind));
            incident.insert((segment.points[1], pair, kind));
        }
    }
    let mut output = Vec::new();
    for (point, value) in points.iter().enumerate() {
        let point = checked_u32(point, "graph points")?;
        for source in &value.sources {
            let NaryIntersectionSource::Contact { pair, kind } = *source else {
                continue;
            };
            if kind != TriangleContactKind::Segment && !incident.contains(&(point, pair, kind)) {
                output.push(NaryIntersectionPointContact { point, pair, kind });
            }
        }
    }
    output.sort_unstable_by_key(|contact| (contact.point, contact.pair, contact.kind));
    output.dedup();
    Ok(output)
}

fn assemble_paths(
    point_count: usize,
    segments: &[NaryIntersectionSegment],
    limits: IntersectionLimits,
) -> NaryIntersectionResult<(Vec<IntersectionPath>, Vec<IntersectionJunction>)> {
    let mut incident = Vec::new();
    incident
        .try_reserve_exact(point_count)
        .map_err(|_| NaryIntersectionError::AllocationFailed)?;
    incident.resize_with(point_count, Vec::<u32>::new);
    for (segment, value) in segments.iter().enumerate() {
        let segment = checked_u32(segment, "graph segments")?;
        for point in value.points {
            incident[point as usize]
                .try_reserve(1)
                .map_err(|_| NaryIntersectionError::AllocationFailed)?;
            incident[point as usize].push(segment);
        }
    }
    let mut junctions = Vec::new();
    for (point, entries) in incident.iter().enumerate() {
        if entries.len() > 2 {
            junctions.push(IntersectionJunction {
                point: checked_u32(point, "graph points")?,
                incident_segments: entries.clone(),
            });
        }
    }
    let mut visited = Vec::new();
    visited
        .try_reserve_exact(segments.len())
        .map_err(|_| NaryIntersectionError::AllocationFailed)?;
    visited.resize(segments.len(), false);
    let mut paths = Vec::new();
    for (point, entries) in incident.iter().enumerate() {
        if entries.len() == 2 {
            continue;
        }
        for &segment in entries {
            if !visited[segment as usize] {
                paths.push(walk_path(
                    checked_u32(point, "graph points")?,
                    segment,
                    segments,
                    &incident,
                    &mut visited,
                )?);
            }
        }
    }
    for segment in 0..segments.len() {
        if !visited[segment] {
            paths.push(walk_path(
                segments[segment].points[0],
                checked_u32(segment, "graph segments")?,
                segments,
                &incident,
                &mut visited,
            )?);
        }
    }
    for path in &mut paths {
        canonicalize_path(path);
    }
    paths.sort_unstable_by(|left, right| {
        left.points
            .cmp(&right.points)
            .then_with(|| left.segments.cmp(&right.segments))
    });
    check_limit("graph paths", paths.len(), limits.max_graph_segments)?;
    Ok((paths, junctions))
}

fn walk_path(
    start: u32,
    first_segment: u32,
    segments: &[NaryIntersectionSegment],
    incident: &[Vec<u32>],
    visited: &mut [bool],
) -> NaryIntersectionResult<IntersectionPath> {
    let mut points = Vec::new();
    let mut trail = Vec::new();
    points.push(start);
    let mut current_point = start;
    let mut current_segment = first_segment;
    loop {
        if visited[current_segment as usize] {
            break;
        }
        visited[current_segment as usize] = true;
        trail.push(current_segment);
        let endpoints = segments[current_segment as usize].points;
        let next_point = if endpoints[0] == current_point {
            endpoints[1]
        } else {
            endpoints[0]
        };
        points.push(next_point);
        if next_point == start || incident[next_point as usize].len() != 2 {
            break;
        }
        let Some(next_segment) = incident[next_point as usize]
            .iter()
            .copied()
            .find(|candidate| !visited[*candidate as usize])
        else {
            break;
        };
        current_point = next_point;
        current_segment = next_segment;
    }
    let closed = points.len() > 2 && points.first() == points.last();
    Ok(IntersectionPath {
        points,
        segments: trail,
        closed,
    })
}

fn canonicalize_path(path: &mut IntersectionPath) {
    if path.closed {
        let unique_count = path.points.len() - 1;
        let minimum = path.points[..unique_count]
            .iter()
            .enumerate()
            .min_by_key(|(_, point)| **point)
            .map_or(0, |(index, _)| index);
        path.points.truncate(unique_count);
        path.points.rotate_left(minimum);
        path.segments.rotate_left(minimum);
        let reverse = path
            .points
            .iter()
            .copied()
            .rev()
            .cycle()
            .skip(unique_count - 1)
            .take(unique_count)
            .cmp(path.points.iter().copied())
            .is_lt();
        if reverse {
            path.points[1..].reverse();
            path.segments.reverse();
        }
        path.points.push(path.points[0]);
    } else if path.points.iter().rev().cmp(path.points.iter()).is_lt() {
        path.points.reverse();
        path.segments.reverse();
    }
}

struct VertexUnion {
    parent: Vec<u32>,
}

impl VertexUnion {
    fn new(count: usize) -> NaryIntersectionResult<Self> {
        let mut parent = try_vec_capacity(count)?;
        for vertex in 0..count {
            parent.push(checked_u32(vertex, "arranged vertices")?);
        }
        Ok(Self { parent })
    }

    fn root(&self, mut vertex: u32) -> NaryIntersectionResult<u32> {
        loop {
            let parent = *self.parent.get(vertex as usize).ok_or(
                NaryIntersectionError::InconsistentArrangement("equivalent vertex is out of range"),
            )?;
            if parent == vertex {
                return Ok(vertex);
            }
            vertex = parent;
        }
    }

    fn join(&mut self, left: u32, right: u32) -> NaryIntersectionResult<()> {
        let left = self.root(left)?;
        let right = self.root(right)?;
        let root = left.min(right);
        let other = left.max(right);
        self.parent[other as usize] = root;
        Ok(())
    }
}

fn check_limit(
    resource: &'static str,
    required: usize,
    limit: usize,
) -> NaryIntersectionResult<()> {
    if required > limit {
        Err(NaryIntersectionError::LimitExceeded {
            resource,
            required,
            limit,
        })
    } else {
        Ok(())
    }
}

fn checked_u32(value: usize, entity: &'static str) -> NaryIntersectionResult<u32> {
    u32::try_from(value).map_err(|_| NaryIntersectionError::IndexOverflow {
        entity,
        count: value,
    })
}

fn try_vec_capacity<T>(capacity: usize) -> NaryIntersectionResult<Vec<T>> {
    let mut output = Vec::new();
    output
        .try_reserve_exact(capacity)
        .map_err(|_| NaryIntersectionError::AllocationFailed)?;
    Ok(output)
}
