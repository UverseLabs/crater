//! Loss-audited double-precision geometry ingestion.
//!
//! [`PolygonSoup64`] and [`TriangleSoup64`] are CPU/document geometry types.
//! They do not replace [`crate::Mesh`], whose compact `f32` storage remains the
//! runtime and WebGPU contract.  A [`FramedMesh`] is the explicit bridge: it
//! retains a double-precision origin and scale, measures every narrowing error,
//! and can reject aliases, newly degenerate triangles, or winding changes.
//!
//! Polygon faces are independent rings.  They may form an open, disconnected,
//! duplicate, or non-manifold soup.  N-gons use the crate's existing adaptive
//! exact-predicate planar triangulator after a scale-conditioned projection;
//! the triangulator never welds vertices or changes indexed incidence.

use std::collections::HashMap;
use std::mem::size_of;
use std::sync::Arc;

use thiserror::Error;

use crate::triangulation::{
    PlanarPolygon, PlanarTriangulationError, PlanarTriangulationOptions, SimpleRingScratch,
    SIMPLE_RING_FAST_MAX, triangulate_planar_polygon_with_options, triangulate_simple_ring_canonical,
};
use crate::{Mesh, MeshAttributes};

const MAX_U32_ITEMS: u64 = u32::MAX as u64 + 1;

/// Count, work, and logical-memory ceilings for f64 geometry ingestion.
///
/// `max_workspace_bytes` covers storage owned by the operation, including
/// outputs and explicit scratch. It excludes caller-owned input vectors and
/// allocator bookkeeping inside the constrained-Delaunay dependency.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry64Limits {
    pub max_vertices: usize,
    pub max_faces: usize,
    pub max_face_corners: usize,
    pub max_vertices_per_face: usize,
    pub max_output_triangles: usize,
    pub max_polygon_pair_tests: usize,
    pub max_curve_points: usize,
    pub max_curve_segments: usize,
    pub max_curve_polylines: usize,
    pub max_polyline_references: usize,
    pub max_workspace_bytes: usize,
}

impl Default for Geometry64Limits {
    fn default() -> Self {
        #[cfg(target_arch = "wasm32")]
        let limits = Self {
            max_vertices: 2_000_000,
            max_faces: 2_000_000,
            max_face_corners: 6_000_000,
            max_vertices_per_face: 128,
            max_output_triangles: 2_000_000,
            max_polygon_pair_tests: 250_000,
            max_curve_points: 2_000_000,
            max_curve_segments: 2_000_000,
            max_curve_polylines: 1_000_000,
            max_polyline_references: 6_000_000,
            max_workspace_bytes: 384 * 1024 * 1024,
        };
        #[cfg(not(target_arch = "wasm32"))]
        let limits = Self {
            max_vertices: 16_000_000,
            max_faces: 16_000_000,
            max_face_corners: 64_000_000,
            max_vertices_per_face: 512,
            max_output_triangles: 32_000_000,
            max_polygon_pair_tests: 2_000_000,
            max_curve_points: 16_000_000,
            max_curve_segments: 32_000_000,
            max_curve_polylines: 8_000_000,
            max_polyline_references: 64_000_000,
            max_workspace_bytes: 2 * 1024 * 1024 * 1024,
        };
        limits
    }
}

/// A bounded f64-ingestion or precision-conversion failure.
#[derive(Debug, Error)]
pub enum Geometry64Error {
    #[error("f64 geometry contains no positions")]
    EmptyPositions,
    #[error("polygon soup contains no faces")]
    EmptyFaces,
    #[error("triangle soup contains no triangles")]
    EmptyTriangles,
    #[error("{resource} count {requested} exceeds its configured limit {limit}")]
    LimitExceeded {
        resource: &'static str,
        requested: usize,
        limit: usize,
    },
    #[error("{resource} count {count} exceeds the u32 index capacity")]
    IndexCapacityExceeded {
        resource: &'static str,
        count: usize,
    },
    #[error("count arithmetic overflow while sizing {resource}")]
    CountOverflow { resource: &'static str },
    #[error("could not allocate f64 geometry {resource}")]
    AllocationFailed { resource: &'static str },
    #[error("logical workspace requires {required} bytes, exceeding its limit {limit}")]
    WorkspaceExceeded { required: usize, limit: usize },
    #[error("position {index} contains a non-finite coordinate")]
    NonFinitePosition { index: usize },
    #[error(
        "vertex attribute {attribute} has {count} values, but the geometry has {vertex_count} vertices"
    )]
    InvalidVertexAttributeCount {
        attribute: &'static str,
        count: usize,
        vertex_count: usize,
    },
    #[error("vertex attribute {attribute} contains a non-finite value at index {index}")]
    NonFiniteVertexAttribute {
        attribute: &'static str,
        index: usize,
    },
    #[error("geometry has {count} material IDs, but {element_count} {element_name}")]
    InvalidMaterialCount {
        count: usize,
        element_count: usize,
        element_name: &'static str,
    },
    #[error("face offsets must start at zero, be monotone, and end at the corner count")]
    InvalidFaceOffsets,
    #[error("face {face} contains {vertices} corners; at least three are required")]
    FaceTooShort { face: usize, vertices: usize },
    #[error("face {face} contains {vertices} corners, exceeding its limit {limit}")]
    FaceTooLarge {
        face: usize,
        vertices: usize,
        limit: usize,
    },
    #[error(
        "face {face} corner {corner} references vertex {vertex}, but only {vertex_count} exist"
    )]
    InvalidFaceIndex {
        face: usize,
        corner: usize,
        vertex: u32,
        vertex_count: usize,
    },
    #[error(
        "triangle {triangle} references vertex {vertex}, but only {vertex_count} vertices exist"
    )]
    InvalidTriangleIndex {
        triangle: usize,
        vertex: u32,
        vertex_count: usize,
    },
    #[error("face {face} is an n-gon rejected by the selected triangulation policy")]
    NgonRejected { face: usize },
    #[error("face {face} is collinear or has no stable supporting plane")]
    DegenerateFace { face: usize },
    #[error(
        "face {face} deviates {maximum_distance} from its supporting plane, above tolerance {tolerance}"
    )]
    NonPlanarFace {
        face: usize,
        maximum_distance: f64,
        tolerance: f64,
    },
    #[error("failed to triangulate face {face}: {source}")]
    PolygonTriangulation {
        face: usize,
        #[source]
        source: PlanarTriangulationError,
    },
    #[error("polygon triangulation options contain a non-finite or negative tolerance")]
    InvalidTriangulationTolerance,
    #[error("mesh frame origin {origin:?} and scale {scale} must be finite, with positive scale")]
    InvalidFrame { origin: [f64; 3], scale: f64 },
    #[error("local mesh position contains a non-finite coordinate")]
    NonFiniteLocalPosition,
    #[error(
        "position-loss bounds must be finite and non-negative, got absolute {max_absolute_error} and relative {max_relative_error}"
    )]
    InvalidPositionLossBounds {
        max_absolute_error: f64,
        max_relative_error: f64,
    },
    #[error(
        "conditioning position {vertex} incurs absolute component error {absolute_error} and extent-relative error {relative_error}"
    )]
    PositionPrecisionLoss {
        vertex: usize,
        source_position: [f64; 3],
        decoded_position: [f64; 3],
        absolute_error: f64,
        relative_error: f64,
    },
    #[error(
        "conditioning aliases distinct positions {first_vertex} and {second_vertex} at one local f32 position"
    )]
    NewVertexAlias {
        first_vertex: usize,
        second_vertex: usize,
    },
    #[error("conditioning makes nondegenerate source triangle {triangle} degenerate")]
    NewDegenerateTriangle { triangle: usize },
    #[error("conditioning reverses source triangle {triangle}")]
    NewWindingFlip { triangle: usize },
    #[error("curve network contains no points")]
    EmptyCurvePoints,
    #[error("curve point {index} contains a non-finite coordinate")]
    NonFiniteCurvePoint { index: usize },
    #[error(
        "curve segment {segment} references point {point}, but only {point_count} points exist"
    )]
    InvalidCurveSegmentIndex {
        segment: usize,
        point: u32,
        point_count: usize,
    },
    #[error("curve segment {segment} has zero geometric length")]
    ZeroLengthCurveSegment { segment: usize },
    #[error("curve provenance has {count} entries for {segment_count} segments")]
    InvalidCurveProvenanceCount { count: usize, segment_count: usize },
    #[error(
        "polyline offsets must start at zero, be monotone, and end at the point-reference count"
    )]
    InvalidPolylineOffsets,
    #[error("there are {count} closure flags for {polyline_count} polylines")]
    InvalidPolylineClosedCount { count: usize, polyline_count: usize },
    #[error("polyline {polyline} contains {points} points; at least {minimum} are required")]
    PolylineTooShort {
        polyline: usize,
        points: usize,
        minimum: usize,
    },
    #[error("polyline {polyline} references point {point}, but only {point_count} points exist")]
    InvalidPolylinePoint {
        polyline: usize,
        point: u32,
        point_count: usize,
    },
    #[error("generated polyline references point {point}, but only {point_count} points exist")]
    InvalidGeneratedPolylinePoint { point: u32, point_count: usize },
    #[error("polyline {polyline} has inconsistent point/segment counts or closure")]
    InvalidPolylineTopology { polyline: usize },
    #[error("polyline {polyline} references invalid segment {segment}")]
    InvalidPolylineSegment { polyline: usize, segment: u32 },
    #[error("polyline {polyline} segment {segment} does not join its adjacent path points")]
    DisconnectedPolylineSegment { polyline: usize, segment: u32 },
    #[error(transparent)]
    Mesh(#[from] crate::Error),
}

pub type Geometry64Result<T> = Result<T, Geometry64Error>;

#[derive(Clone, Debug, PartialEq)]
struct VertexData64 {
    positions: Box<[[f64; 3]]>,
    attributes: MeshAttributes,
}

/// Indexed f64 polygon rings. Faces do not repeat their first corner at the end.
#[derive(Clone, Debug, PartialEq)]
pub struct PolygonSoup64 {
    vertices: Arc<VertexData64>,
    face_offsets: Box<[u32]>,
    corner_vertices: Box<[u32]>,
    face_materials: Option<Box<[u32]>>,
}

/// Indexed f64 triangle soup. No manifold or orientation assumption is made.
#[derive(Clone, Debug, PartialEq)]
pub struct TriangleSoup64 {
    vertices: Arc<VertexData64>,
    triangles: Box<[[u32; 3]]>,
    triangle_materials: Option<Box<[u32]>>,
}

impl PolygonSoup64 {
    pub fn new(
        positions: Vec<[f64; 3]>,
        face_offsets: Vec<u32>,
        corner_vertices: Vec<u32>,
        attributes: MeshAttributes,
        face_materials: Option<Vec<u32>>,
        limits: Geometry64Limits,
    ) -> Geometry64Result<Self> {
        validate_positions_and_attributes(&positions, &attributes, limits)?;
        if face_offsets.len() < 2 {
            return Err(Geometry64Error::EmptyFaces);
        }
        let face_count = face_offsets.len() - 1;
        enforce_limit("faces", face_count, limits.max_faces)?;
        enforce_u32_count("faces", face_count)?;
        enforce_limit(
            "face corners",
            corner_vertices.len(),
            limits.max_face_corners,
        )?;
        enforce_u32_count("face corners", corner_vertices.len())?;
        if face_offsets[0] != 0
            || face_offsets
                .windows(2)
                .any(|offsets| offsets[0] > offsets[1])
            || face_offsets.last().copied().map(|value| value as usize)
                != Some(corner_vertices.len())
        {
            return Err(Geometry64Error::InvalidFaceOffsets);
        }
        for face in 0..face_count {
            let start = face_offsets[face] as usize;
            let end = face_offsets[face + 1] as usize;
            let count = end - start;
            if count < 3 {
                return Err(Geometry64Error::FaceTooShort {
                    face,
                    vertices: count,
                });
            }
            if count > limits.max_vertices_per_face {
                return Err(Geometry64Error::FaceTooLarge {
                    face,
                    vertices: count,
                    limit: limits.max_vertices_per_face,
                });
            }
            for (local_corner, &vertex) in corner_vertices[start..end].iter().enumerate() {
                if vertex as usize >= positions.len() {
                    return Err(Geometry64Error::InvalidFaceIndex {
                        face,
                        corner: local_corner,
                        vertex,
                        vertex_count: positions.len(),
                    });
                }
            }
        }
        validate_material_count(face_materials.as_deref(), face_count, "faces")?;
        let owned = polygon_owned_bytes(
            positions.len(),
            face_offsets.len(),
            corner_vertices.len(),
            &attributes,
            face_materials.as_deref(),
        )?;
        enforce_workspace(owned, limits)?;
        Ok(Self {
            vertices: Arc::new(VertexData64 {
                positions: positions.into_boxed_slice(),
                attributes,
            }),
            face_offsets: face_offsets.into_boxed_slice(),
            corner_vertices: corner_vertices.into_boxed_slice(),
            face_materials: face_materials.map(Vec::into_boxed_slice),
        })
    }

    pub fn positions(&self) -> &[[f64; 3]] {
        &self.vertices.positions
    }

    pub fn attributes(&self) -> &MeshAttributes {
        &self.vertices.attributes
    }

    pub fn face_offsets(&self) -> &[u32] {
        &self.face_offsets
    }

    pub fn corner_vertices(&self) -> &[u32] {
        &self.corner_vertices
    }

    pub fn face_materials(&self) -> Option<&[u32]> {
        self.face_materials.as_deref()
    }

    pub fn vertex_count(&self) -> usize {
        self.vertices.positions.len()
    }

    pub fn face_count(&self) -> usize {
        self.face_offsets.len() - 1
    }

    pub fn face_vertices(&self, face: u32) -> Option<&[u32]> {
        let face = face as usize;
        let start = *self.face_offsets.get(face)? as usize;
        let end = *self.face_offsets.get(face + 1)? as usize;
        self.corner_vertices.get(start..end)
    }
}

impl TriangleSoup64 {
    pub fn new(
        positions: Vec<[f64; 3]>,
        triangles: Vec<[u32; 3]>,
        limits: Geometry64Limits,
    ) -> Geometry64Result<Self> {
        Self::new_with_attributes(
            positions,
            triangles,
            MeshAttributes::default(),
            None,
            limits,
        )
    }

    pub fn new_with_attributes(
        positions: Vec<[f64; 3]>,
        triangles: Vec<[u32; 3]>,
        attributes: MeshAttributes,
        triangle_materials: Option<Vec<u32>>,
        limits: Geometry64Limits,
    ) -> Geometry64Result<Self> {
        validate_positions_and_attributes(&positions, &attributes, limits)?;
        if triangles.is_empty() {
            return Err(Geometry64Error::EmptyTriangles);
        }
        enforce_limit("triangles", triangles.len(), limits.max_output_triangles)?;
        enforce_u32_count("triangles", triangles.len())?;
        for (triangle, indices) in triangles.iter().enumerate() {
            for &vertex in indices {
                if vertex as usize >= positions.len() {
                    return Err(Geometry64Error::InvalidTriangleIndex {
                        triangle,
                        vertex,
                        vertex_count: positions.len(),
                    });
                }
            }
        }
        validate_material_count(triangle_materials.as_deref(), triangles.len(), "triangles")?;
        let owned = triangle_owned_bytes(
            positions.len(),
            triangles.len(),
            &attributes,
            triangle_materials.as_deref(),
        )?;
        enforce_workspace(owned, limits)?;
        Ok(Self {
            vertices: Arc::new(VertexData64 {
                positions: positions.into_boxed_slice(),
                attributes,
            }),
            triangles: triangles.into_boxed_slice(),
            triangle_materials: triangle_materials.map(Vec::into_boxed_slice),
        })
    }

    pub fn positions(&self) -> &[[f64; 3]] {
        &self.vertices.positions
    }

    pub fn triangles(&self) -> &[[u32; 3]] {
        &self.triangles
    }

    pub fn attributes(&self) -> &MeshAttributes {
        &self.vertices.attributes
    }

    pub fn triangle_materials(&self) -> Option<&[u32]> {
        self.triangle_materials.as_deref()
    }

    pub fn vertex_count(&self) -> usize {
        self.vertices.positions.len()
    }

    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }
}

fn validate_positions_and_attributes(
    positions: &[[f64; 3]],
    attributes: &MeshAttributes,
    limits: Geometry64Limits,
) -> Geometry64Result<()> {
    if positions.is_empty() {
        return Err(Geometry64Error::EmptyPositions);
    }
    enforce_limit("vertices", positions.len(), limits.max_vertices)?;
    enforce_u32_count("vertices", positions.len())?;
    if let Some((index, _)) = positions
        .iter()
        .enumerate()
        .find(|(_, position)| position.iter().any(|value| !value.is_finite()))
    {
        return Err(Geometry64Error::NonFinitePosition { index });
    }
    validate_attribute("normal", attributes.normals.as_deref(), positions.len())?;
    validate_attribute("tangent", attributes.tangents.as_deref(), positions.len())?;
    validate_attribute(
        "tex_coords_0",
        attributes.tex_coords_0.as_deref(),
        positions.len(),
    )?;
    validate_attribute("color_0", attributes.colors_0.as_deref(), positions.len())?;
    Ok(())
}

fn validate_attribute<const N: usize>(
    name: &'static str,
    values: Option<&[[f32; N]]>,
    vertex_count: usize,
) -> Geometry64Result<()> {
    let Some(values) = values else {
        return Ok(());
    };
    if values.len() != vertex_count {
        return Err(Geometry64Error::InvalidVertexAttributeCount {
            attribute: name,
            count: values.len(),
            vertex_count,
        });
    }
    if let Some((index, _)) = values
        .iter()
        .enumerate()
        .find(|(_, value)| value.iter().any(|component| !component.is_finite()))
    {
        return Err(Geometry64Error::NonFiniteVertexAttribute {
            attribute: name,
            index,
        });
    }
    Ok(())
}

fn validate_material_count(
    materials: Option<&[u32]>,
    element_count: usize,
    element_name: &'static str,
) -> Geometry64Result<()> {
    if let Some(materials) = materials
        && materials.len() != element_count
    {
        return Err(Geometry64Error::InvalidMaterialCount {
            count: materials.len(),
            element_count,
            element_name,
        });
    }
    Ok(())
}

fn enforce_limit(resource: &'static str, requested: usize, limit: usize) -> Geometry64Result<()> {
    if requested > limit {
        Err(Geometry64Error::LimitExceeded {
            resource,
            requested,
            limit,
        })
    } else {
        Ok(())
    }
}

fn enforce_u32_count(resource: &'static str, count: usize) -> Geometry64Result<()> {
    if count as u64 > MAX_U32_ITEMS {
        Err(Geometry64Error::IndexCapacityExceeded { resource, count })
    } else {
        Ok(())
    }
}

fn enforce_workspace(required: usize, limits: Geometry64Limits) -> Geometry64Result<()> {
    if required > limits.max_workspace_bytes {
        Err(Geometry64Error::WorkspaceExceeded {
            required,
            limit: limits.max_workspace_bytes,
        })
    } else {
        Ok(())
    }
}

fn checked_bytes<T>(count: usize, resource: &'static str) -> Geometry64Result<usize> {
    count
        .checked_mul(size_of::<T>())
        .ok_or(Geometry64Error::CountOverflow { resource })
}

fn checked_add_bytes(
    total: &mut usize,
    amount: usize,
    resource: &'static str,
) -> Geometry64Result<()> {
    *total = total
        .checked_add(amount)
        .ok_or(Geometry64Error::CountOverflow { resource })?;
    Ok(())
}

fn attribute_bytes(attributes: &MeshAttributes) -> Geometry64Result<usize> {
    let mut total = 0;
    if let Some(values) = &attributes.normals {
        checked_add_bytes(
            &mut total,
            checked_bytes::<[f32; 3]>(values.len(), "normal bytes")?,
            "attribute bytes",
        )?;
    }
    if let Some(values) = &attributes.tangents {
        checked_add_bytes(
            &mut total,
            checked_bytes::<[f32; 4]>(values.len(), "tangent bytes")?,
            "attribute bytes",
        )?;
    }
    if let Some(values) = &attributes.tex_coords_0 {
        checked_add_bytes(
            &mut total,
            checked_bytes::<[f32; 2]>(values.len(), "texture-coordinate bytes")?,
            "attribute bytes",
        )?;
    }
    if let Some(values) = &attributes.colors_0 {
        checked_add_bytes(
            &mut total,
            checked_bytes::<[f32; 4]>(values.len(), "color bytes")?,
            "attribute bytes",
        )?;
    }
    Ok(total)
}

fn polygon_owned_bytes(
    vertices: usize,
    offsets: usize,
    corners: usize,
    attributes: &MeshAttributes,
    materials: Option<&[u32]>,
) -> Geometry64Result<usize> {
    let mut total = checked_bytes::<[f64; 3]>(vertices, "polygon positions")?;
    checked_add_bytes(
        &mut total,
        checked_bytes::<u32>(offsets, "face offsets")?,
        "polygon bytes",
    )?;
    checked_add_bytes(
        &mut total,
        checked_bytes::<u32>(corners, "face corners")?,
        "polygon bytes",
    )?;
    checked_add_bytes(&mut total, attribute_bytes(attributes)?, "polygon bytes")?;
    if let Some(materials) = materials {
        checked_add_bytes(
            &mut total,
            checked_bytes::<u32>(materials.len(), "face materials")?,
            "polygon bytes",
        )?;
    }
    Ok(total)
}

fn triangle_owned_bytes(
    vertices: usize,
    triangles: usize,
    attributes: &MeshAttributes,
    materials: Option<&[u32]>,
) -> Geometry64Result<usize> {
    let mut total = checked_bytes::<[f64; 3]>(vertices, "triangle positions")?;
    checked_add_bytes(
        &mut total,
        checked_bytes::<[u32; 3]>(triangles, "triangle indices")?,
        "triangle bytes",
    )?;
    checked_add_bytes(&mut total, attribute_bytes(attributes)?, "triangle bytes")?;
    if let Some(materials) = materials {
        checked_add_bytes(
            &mut total,
            checked_bytes::<u32>(materials.len(), "triangle materials")?,
            "triangle bytes",
        )?;
    }
    Ok(total)
}

/// Triangulation policy for faces with more than three corners.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PolygonTriangulation3d {
    RejectNgons,
    /// Explicitly triangulate `(0, i, i + 1)`. This preserves the supplied
    /// ring order but does not claim that a concave polygon is covered without
    /// overlap.
    Fan,
    /// Scale-conditioned projection followed by the existing adaptive
    /// exact-predicate constrained-Delaunay polygon kernel.
    #[default]
    ConstrainedDelaunay,
}

/// Whether a bounded deviation from one supporting plane may be projected for
/// triangulation. Original f64 vertex positions are never changed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NonPlanarFacePolicy {
    #[default]
    Reject,
    Project,
}

/// Controls deterministic 3D polygon-ring triangulation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PolygonTriangulation3dOptions {
    pub algorithm: PolygonTriangulation3d,
    pub non_planar: NonPlanarFacePolicy,
    /// World-space maximum plane deviation accepted for an n-gon.
    pub absolute_planarity_tolerance: f64,
    /// Maximum deviation relative to the face's largest anchor-relative
    /// coordinate. The small non-zero default covers only f64 plane arithmetic.
    pub relative_planarity_tolerance: f64,
    pub limits: Geometry64Limits,
}

impl Default for PolygonTriangulation3dOptions {
    fn default() -> Self {
        Self {
            algorithm: PolygonTriangulation3d::ConstrainedDelaunay,
            non_planar: NonPlanarFacePolicy::Reject,
            absolute_planarity_tolerance: 0.0,
            relative_planarity_tolerance: 256.0 * f64::EPSILON,
            limits: Geometry64Limits::default(),
        }
    }
}

/// Complete source identity for one emitted triangle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PolygonTriangleProvenance {
    pub source_face: u32,
    pub triangle_in_source_face: u32,
    /// Global indices into [`PolygonSoup64::corner_vertices`].
    pub source_corners: [u32; 3],
    /// Source f64 position indices in emitted winding order.
    pub source_vertices: [u32; 3],
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PolygonTriangulation3dReport {
    pub source_faces: usize,
    pub source_triangles: usize,
    pub source_ngons: usize,
    pub emitted_triangles: usize,
    pub projected_non_planar_faces: usize,
    pub maximum_planarity_deviation: f64,
    pub polygon_pair_tests_preflight: usize,
}

/// One exact f64 triangle soup plus aligned source-face provenance.
#[derive(Clone, Debug, PartialEq)]
pub struct TriangulatedSoup64 {
    pub mesh: TriangleSoup64,
    pub triangle_provenance: Vec<PolygonTriangleProvenance>,
    pub report: PolygonTriangulation3dReport,
}

impl PolygonSoup64 {
    pub fn triangulate(
        &self,
        options: PolygonTriangulation3dOptions,
    ) -> Geometry64Result<TriangulatedSoup64> {
        validate_polygon_options(options)?;
        let mut output_triangle_count = 0_usize;
        let mut polygon_pair_tests = 0_usize;
        let mut source_triangles = 0_usize;
        let mut source_ngons = 0_usize;
        for face in 0..self.face_count() {
            let count = self.face_offsets[face + 1] as usize - self.face_offsets[face] as usize;
            output_triangle_count = output_triangle_count.checked_add(count - 2).ok_or(
                Geometry64Error::CountOverflow {
                    resource: "triangulated faces",
                },
            )?;
            if count == 3 {
                source_triangles += 1;
            } else {
                source_ngons += 1;
                if options.algorithm == PolygonTriangulation3d::RejectNgons {
                    return Err(Geometry64Error::NgonRejected { face });
                }
                if options.algorithm == PolygonTriangulation3d::ConstrainedDelaunay {
                    let face_work = count.checked_mul(count.saturating_sub(1)).ok_or(
                        Geometry64Error::CountOverflow {
                            resource: "polygon pair work",
                        },
                    )? / 2;
                    polygon_pair_tests = polygon_pair_tests.checked_add(face_work).ok_or(
                        Geometry64Error::CountOverflow {
                            resource: "polygon pair work",
                        },
                    )?;
                }
            }
        }
        enforce_limit(
            "output triangles",
            output_triangle_count,
            options.limits.max_output_triangles,
        )?;
        enforce_u32_count("output triangles", output_triangle_count)?;
        enforce_limit(
            "polygon pair tests",
            polygon_pair_tests,
            options.limits.max_polygon_pair_tests,
        )?;
        let scratch_vertices = self
            .face_offsets
            .windows(2)
            .map(|offsets| offsets[1] as usize - offsets[0] as usize)
            .max()
            .unwrap_or(0);
        let mut workspace =
            checked_bytes::<[u32; 3]>(output_triangle_count, "triangulated output indices")?;
        checked_add_bytes(
            &mut workspace,
            checked_bytes::<PolygonTriangleProvenance>(
                output_triangle_count,
                "polygon provenance",
            )?,
            "polygon triangulation workspace",
        )?;
        if self.face_materials.is_some() {
            checked_add_bytes(
                &mut workspace,
                checked_bytes::<u32>(output_triangle_count, "triangle materials")?,
                "polygon triangulation workspace",
            )?;
        }
        // Each concurrently processed face needs its own projection, ID maps
        // and exact-predicate/triangulation scratch. One worker must fit.
        let face_workspace = scratch_vertices
            .checked_mul(256)
            .ok_or(Geometry64Error::CountOverflow {
                resource: "polygon scratch",
            })?;
        checked_add_bytes(&mut workspace, face_workspace, "polygon triangulation workspace")?;
        enforce_workspace(workspace, options.limits)?;

        let mut triangles =
            try_vec_with_capacity(output_triangle_count, "triangulated triangle indices")?;
        let mut provenance =
            try_vec_with_capacity(output_triangle_count, "polygon triangle provenance")?;
        let mut triangle_materials = if self.face_materials.is_some() {
            Some(try_vec_with_capacity(
                output_triangle_count,
                "triangulated materials",
            )?)
        } else {
            None
        };
        let mut report = PolygonTriangulation3dReport {
            source_faces: self.face_count(),
            source_triangles,
            source_ngons,
            emitted_triangles: output_triangle_count,
            polygon_pair_tests_preflight: polygon_pair_tests,
            ..PolygonTriangulation3dReport::default()
        };

        triangles.resize(output_triangle_count, [0; 3]);
        provenance.resize(
            output_triangle_count,
            PolygonTriangleProvenance {
                source_face: 0,
                triangle_in_source_face: 0,
                source_corners: [0; 3],
                source_vertices: [0; 3],
            },
        );
        if let Some(materials) = &mut triangle_materials {
            materials.resize(output_triangle_count, 0);
        }
        let output = FaceBlockOutput {
            triangles: &mut triangles,
            provenance: &mut provenance,
            materials: triangle_materials.as_deref_mut(),
        };
        // Charge each accelerated worker for retained buffers as well as the
        // legacy one-face allowance. Each of two area buffers can hold up to
        // 16 f64 terms per ring corner (and Vec growth can double capacity).
        // 1024 bytes/corner also covers the ring, links, triangles and edges.
        // The oriented output may outlive a larger previous face in this worker.
        // Larger rings always take the general CDT, whose workspace exceeds
        // the small-ring allowance. Preserve the serial allocation pattern
        // for such soups instead of running several general CDTs together.
        let accelerated_workers = if scratch_vertices <= SIMPLE_RING_FAST_MAX {
            let worker_bytes = face_workspace
                + scratch_vertices * (1024 + 2 * size_of::<[u32; 3]>());
            let available = options.limits.max_workspace_bytes - (workspace - face_workspace);
            available / worker_bytes
        } else {
            0
        };
        let accelerated = accelerated_workers != 0;
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        let outcome = if self.face_count() <= TRIANGULATE_FACE_BLOCK || accelerated_workers < 2 {
            self.triangulate_face_block(0..self.face_count(), options, output, accelerated)
        } else {
            let workers = accelerated_workers.min(rayon::current_num_threads());
            self.triangulate_face_range(0..self.face_count(), options, output, workers)
        };
        #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
        let outcome = self.triangulate_face_block(0..self.face_count(), options, output, accelerated);
        (report.maximum_planarity_deviation, report.projected_non_planar_faces) = outcome?;
        debug_assert_eq!(triangles.len(), output_triangle_count);
        debug_assert_eq!(provenance.len(), output_triangle_count);
        let mesh = TriangleSoup64 {
            vertices: self.vertices.clone(),
            triangles: triangles.into_boxed_slice(),
            triangle_materials: triangle_materials.map(Vec::into_boxed_slice),
        };
        Ok(TriangulatedSoup64 {
            mesh,
            triangle_provenance: provenance,
            report,
        })
    }
}

/// Face count below which a sequential block avoids scheduling overhead.
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const TRIANGULATE_FACE_BLOCK: usize = 256;

struct FaceTriangulationScratch {
    ring: Option<SimpleRingScratch>,
    local: Vec<[u32; 3]>,
}

struct FaceBlockOutput<'a> {
    triangles: &'a mut [[u32; 3]],
    provenance: &'a mut [PolygonTriangleProvenance],
    materials: Option<&'a mut [u32]>,
}

impl PolygonSoup64 {
    /// Divide the caller-provided output ranges without allocating per-block
    /// descriptors. The two branches share the scratch budget and report
    /// errors in source-face order regardless of scheduling.
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    fn triangulate_face_range(
        &self,
        faces: std::ops::Range<usize>,
        options: PolygonTriangulation3dOptions,
        output: FaceBlockOutput<'_>,
        workers: usize,
    ) -> Geometry64Result<(f64, usize)> {
        if workers == 1 || faces.len() <= TRIANGULATE_FACE_BLOCK {
            return self.triangulate_face_block(faces, options, output, true);
        }
        let mid = faces.start + faces.len() / 2;
        let left_count = (self.face_offsets[mid] - self.face_offsets[faces.start]) as usize
            - 2 * (mid - faces.start);
        let (left_triangles, right_triangles) = output.triangles.split_at_mut(left_count);
        let (left_provenance, right_provenance) = output.provenance.split_at_mut(left_count);
        let (left_materials, right_materials) = match output.materials {
            Some(materials) => {
                let (left, right) = materials.split_at_mut(left_count);
                (Some(left), Some(right))
            }
            None => (None, None),
        };
        let left_output = FaceBlockOutput {
            triangles: left_triangles,
            provenance: left_provenance,
            materials: left_materials,
        };
        let right_output = FaceBlockOutput {
            triangles: right_triangles,
            provenance: right_provenance,
            materials: right_materials,
        };
        let (left, right) = rayon::join(
            || self.triangulate_face_range(faces.start..mid, options, left_output, workers / 2),
            || self.triangulate_face_range(mid..faces.end, options, right_output, workers - workers / 2),
        );
        let (left_deviation, left_projected) = left?;
        let (right_deviation, right_projected) = right?;
        Ok((left_deviation.max(right_deviation), left_projected + right_projected))
    }

    /// One block of [`Self::triangulate`]: the face-by-face loop over
    /// `faces`, writing exactly the block's triangles. Returns the block's
    /// largest planarity deviation and projected-face count.
    fn triangulate_face_block(
        &self,
        faces: std::ops::Range<usize>,
        options: PolygonTriangulation3dOptions,
        output: FaceBlockOutput<'_>,
        accelerated: bool,
    ) -> Geometry64Result<(f64, usize)> {
        let FaceBlockOutput { triangles, provenance, mut materials } = output;
        let mut scratch = FaceTriangulationScratch {
            ring: accelerated.then(SimpleRingScratch::default),
            local: Vec::new(),
        };
        let mut maximum_deviation = 0.0_f64;
        let mut projected_faces = 0_usize;
        let mut cursor = 0_usize;
        for face in faces {
            let start = self.face_offsets[face] as usize;
            let end = self.face_offsets[face + 1] as usize;
            let corners = &self.corner_vertices[start..end];
            if accelerated {
                scratch.local.clear();
            } else {
                // Release the previous face's buffer before preparing this face,
                // preserving the serial path's peak storage at a tight limit.
                scratch.local = Vec::new();
            }
            let local_triangles = match corners.len() {
                3 => &[[0_u32, 1, 2]][..],
                count if options.algorithm == PolygonTriangulation3d::Fan => {
                    scratch
                        .local
                        .try_reserve_exact(count - 2)
                        .map_err(|_| Geometry64Error::AllocationFailed {
                            resource: "fan triangles",
                        })?;
                    scratch
                        .local
                        .extend((1..count - 1).map(|index| [0, index as u32, index as u32 + 1]));
                    &scratch.local
                }
                _ => {
                    let face_geometry =
                        prepare_planar_face(face, corners, self.positions(), options)?;
                    maximum_deviation = maximum_deviation.max(face_geometry.maximum_deviation);
                    if options.non_planar == NonPlanarFacePolicy::Project
                        && face_geometry.maximum_deviation > 0.0
                    {
                        projected_faces += 1;
                    }
                    triangulate_prepared_face(face, face_geometry, &mut scratch)?;
                    &scratch.local
                }
            };
            let face_id =
                u32::try_from(face).map_err(|_| Geometry64Error::IndexCapacityExceeded {
                    resource: "faces",
                    count: self.face_count(),
                })?;
            for (triangle_in_source_face, local) in local_triangles.iter().enumerate() {
                let local_usize = local.map(|corner| corner as usize);
                let source_corners = local_usize.map(|corner| (start + corner) as u32);
                let source_vertices = local_usize.map(|corner| corners[corner]);
                triangles[cursor] = source_vertices;
                provenance[cursor] = PolygonTriangleProvenance {
                    source_face: face_id,
                    triangle_in_source_face: u32::try_from(triangle_in_source_face).map_err(
                        |_| Geometry64Error::IndexCapacityExceeded {
                            resource: "triangles in one face",
                            count: triangle_in_source_face + 1,
                        },
                    )?,
                    source_corners,
                    source_vertices,
                };
                if let (Some(materials), Some(face_materials)) =
                    (materials.as_deref_mut(), &self.face_materials)
                {
                    materials[cursor] = face_materials[face];
                }
                cursor += 1;
            }
        }
        debug_assert_eq!(cursor, triangles.len());
        Ok((maximum_deviation, projected_faces))
    }
}

struct PreparedFace {
    projected: Vec<[f64; 2]>,
    normal: [f64; 3],
    normalized_positions: Vec<[f64; 3]>,
    maximum_deviation: f64,
}

fn validate_polygon_options(options: PolygonTriangulation3dOptions) -> Geometry64Result<()> {
    if !options.absolute_planarity_tolerance.is_finite()
        || options.absolute_planarity_tolerance < 0.0
        || !options.relative_planarity_tolerance.is_finite()
        || options.relative_planarity_tolerance < 0.0
    {
        return Err(Geometry64Error::InvalidTriangulationTolerance);
    }
    Ok(())
}

fn prepare_planar_face(
    face: usize,
    corners: &[u32],
    positions: &[[f64; 3]],
    options: PolygonTriangulation3dOptions,
) -> Geometry64Result<PreparedFace> {
    let anchor = positions[corners[0] as usize];
    let mut deltas = try_vec_with_capacity(corners.len(), "normalized polygon positions")?;
    let mut scale = 0.0_f64;
    for &vertex in corners {
        let point = positions[vertex as usize];
        let delta = subtract3(point, anchor);
        if delta.iter().any(|value| !value.is_finite()) {
            return prepare_scaled_face(face, corners, positions, options);
        }
        scale = scale.max(max_abs3(delta));
        deltas.push(delta);
    }
    if scale == 0.0 {
        return Err(Geometry64Error::DegenerateFace { face });
    }
    for point in &mut deltas {
        for component in point {
            *component /= scale;
        }
    }
    finish_prepared_face(face, deltas, scale, options)
}

fn prepare_scaled_face(
    face: usize,
    corners: &[u32],
    positions: &[[f64; 3]],
    options: PolygonTriangulation3dOptions,
) -> Geometry64Result<PreparedFace> {
    let coordinate_scale = corners
        .iter()
        .flat_map(|&vertex| positions[vertex as usize])
        .map(f64::abs)
        .fold(0.0_f64, f64::max);
    if coordinate_scale == 0.0 || !coordinate_scale.is_finite() {
        return Err(Geometry64Error::DegenerateFace { face });
    }
    let anchor = positions[corners[0] as usize].map(|value| value / coordinate_scale);
    let mut deltas = try_vec_with_capacity(corners.len(), "scaled polygon positions")?;
    let mut local_scale = 0.0_f64;
    for &vertex in corners {
        let scaled = positions[vertex as usize].map(|value| value / coordinate_scale);
        let delta = subtract3(scaled, anchor);
        local_scale = local_scale.max(max_abs3(delta));
        deltas.push(delta);
    }
    if local_scale == 0.0 {
        return Err(Geometry64Error::DegenerateFace { face });
    }
    for point in &mut deltas {
        for component in point {
            *component /= local_scale;
        }
    }
    let world_scale = coordinate_scale * local_scale;
    if !world_scale.is_finite() || world_scale <= 0.0 {
        return Err(Geometry64Error::DegenerateFace { face });
    }
    finish_prepared_face(face, deltas, world_scale, options)
}

fn finish_prepared_face(
    face: usize,
    normalized_positions: Vec<[f64; 3]>,
    world_scale: f64,
    options: PolygonTriangulation3dOptions,
) -> Geometry64Result<PreparedFace> {
    let mut normal = [0.0_f64; 3];
    for index in 0..normalized_positions.len() {
        let current = normalized_positions[index];
        let next = normalized_positions[(index + 1) % normalized_positions.len()];
        let contribution = cross3(current, next);
        for axis in 0..3 {
            normal[axis] += contribution[axis];
        }
    }
    let normal_length = stable_length3(normal);
    if normal_length == 0.0 || !normal_length.is_finite() {
        return Err(Geometry64Error::DegenerateFace { face });
    }
    for component in &mut normal {
        *component /= normal_length;
    }
    let maximum_normalized_deviation = normalized_positions
        .iter()
        .map(|&point| dot3(normal, point).abs())
        .fold(0.0_f64, f64::max);
    let maximum_deviation = maximum_normalized_deviation * world_scale;
    let tolerance =
        options.absolute_planarity_tolerance + options.relative_planarity_tolerance * world_scale;
    if !maximum_deviation.is_finite() || !tolerance.is_finite() || maximum_deviation > tolerance {
        return Err(Geometry64Error::NonPlanarFace {
            face,
            maximum_distance: maximum_deviation,
            tolerance,
        });
    }
    let dropped_axis = if normal[0].abs() >= normal[1].abs() && normal[0].abs() >= normal[2].abs() {
        0
    } else if normal[1].abs() >= normal[2].abs() {
        1
    } else {
        2
    };
    let mut projected = try_vec_with_capacity(normalized_positions.len(), "polygon projection")?;
    projected.extend(normalized_positions.iter().map(|point| match dropped_axis {
        0 => [point[1], point[2]],
        1 => [point[0], point[2]],
        _ => [point[0], point[1]],
    }));
    Ok(PreparedFace {
        projected,
        normal,
        normalized_positions,
        maximum_deviation,
    })
}

fn triangulate_prepared_face(
    face: usize,
    prepared: PreparedFace,
    scratch: &mut FaceTriangulationScratch,
) -> Geometry64Result<()> {
    let count = prepared.projected.len();
    let work = count.saturating_mul(count).max(1);
    let planar_options = PlanarTriangulationOptions {
        max_vertices: count,
        max_holes: 0,
        max_segments: count,
        max_output_triangles: count - 2,
        max_segment_pair_tests: work,
        max_hole_pair_tests: 0,
        max_point_in_ring_edge_tests: work,
    };
    // A simple ring whose constrained Delaunay triangulation is provably
    // unique takes the exact small-ring kernel; it returns the general
    // triangulator's triangles in the general triangulator's order.
    let accepted = scratch.ring.as_mut().is_some_and(|ring| {
        triangulate_simple_ring_canonical(
            &prepared.projected,
            &planar_options,
            ring,
            &mut scratch.local,
        )
    });
    if !accepted {
        // A degenerate or co-circular ring may reach the general CDT after
        // allocating every fast buffer. Give that memory back before Spade
        // starts. The bounded path never allocates fast-ring scratch.
        if let Some(ring) = &mut scratch.ring {
            *ring = SimpleRingScratch::default();
        }
        scratch.local = Vec::new();
        let polygon = PlanarPolygon {
            vertices: prepared.projected,
            outer: (0..count as u32).collect(),
            holes: Vec::new(),
            constraints: Vec::new(),
        };
        let result = triangulate_planar_polygon_with_options(&polygon, &planar_options)
            .map_err(|source| Geometry64Error::PolygonTriangulation { face, source })?;
        scratch.local = try_vec_with_capacity(result.triangles.len(), "oriented polygon output")?;
        scratch.local.extend(
            result.triangle_provenance.into_iter().map(|source| source.input_vertices),
        );
    }
    for triangle in &mut scratch.local {
        let [a, b, c] = triangle.map(|vertex| prepared.normalized_positions[vertex as usize]);
        if dot3(cross3(subtract3(b, a), subtract3(c, a)), prepared.normal) < 0.0 {
            triangle.swap(1, 2);
        }
    }
    Ok(())
}

fn try_vec_with_capacity<T>(capacity: usize, resource: &'static str) -> Geometry64Result<Vec<T>> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(capacity)
        .map_err(|_| Geometry64Error::AllocationFailed { resource })?;
    Ok(result)
}

fn subtract3(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [left[0] - right[0], left[1] - right[1], left[2] - right[2]]
}

fn cross3(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

fn dot3(left: [f64; 3], right: [f64; 3]) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

fn max_abs3(value: [f64; 3]) -> f64 {
    value[0].abs().max(value[1].abs()).max(value[2].abs())
}

fn stable_length3(value: [f64; 3]) -> f64 {
    let scale = max_abs3(value);
    if scale == 0.0 {
        return 0.0;
    }
    let normalized = value.map(|component| component / scale);
    scale * dot3(normalized, normalized).sqrt()
}

/// A uniform, invertible world-to-local frame used to condition `f64`
/// positions before entering BoolCompute's existing `f32` mesh kernels.
///
/// A single frame must be shared by every operand participating in an
/// operation. Per-operand frames would make their local coordinates
/// incomparable and are therefore deliberately not exposed by the bridge.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshFrame64 {
    origin: [f64; 3],
    scale: f64,
}

impl MeshFrame64 {
    pub const fn identity() -> Self {
        Self {
            origin: [0.0; 3],
            scale: 1.0,
        }
    }

    pub fn new(origin: [f64; 3], scale: f64) -> Geometry64Result<Self> {
        if origin.iter().any(|component| !component.is_finite())
            || !scale.is_finite()
            || scale <= 0.0
        {
            return Err(Geometry64Error::InvalidFrame { origin, scale });
        }
        Ok(Self { origin, scale })
    }

    pub const fn origin(&self) -> [f64; 3] {
        self.origin
    }

    pub const fn scale(&self) -> f64 {
        self.scale
    }

    /// Fits a frame to one or more position arrays. The scale is an exact
    /// power of two, so scaling itself does not introduce an additional
    /// rounding step in binary floating point while keeping local magnitudes
    /// in a compact range.
    pub fn fit_positions<'a, I>(position_sets: I) -> Geometry64Result<Self>
    where
        I: IntoIterator<Item = &'a [[f64; 3]]>,
    {
        let mut minimum = [f64::INFINITY; 3];
        let mut maximum = [f64::NEG_INFINITY; 3];
        let mut count = 0usize;
        for positions in position_sets {
            for (index, &position) in positions.iter().enumerate() {
                if position.iter().any(|component| !component.is_finite()) {
                    return Err(Geometry64Error::NonFinitePosition { index });
                }
                for axis in 0..3 {
                    minimum[axis] = minimum[axis].min(position[axis]);
                    maximum[axis] = maximum[axis].max(position[axis]);
                }
                count = count.checked_add(1).ok_or(Geometry64Error::CountOverflow {
                    resource: "frame positions",
                })?;
            }
        }
        if count == 0 {
            return Err(Geometry64Error::EmptyPositions);
        }

        let origin = std::array::from_fn(|axis| stable_midpoint(minimum[axis], maximum[axis]));
        let mut radius = 0.0_f64;
        for axis in 0..3 {
            radius = radius
                .max((minimum[axis] - origin[axis]).abs())
                .max((maximum[axis] - origin[axis]).abs());
        }
        let scale = if radius == 0.0 {
            1.0
        } else {
            power_of_two_at_most(radius)
        };
        Self::new(origin, scale)
    }

    pub fn fit_triangle_soups(soups: &[&TriangleSoup64]) -> Geometry64Result<Self> {
        Self::fit_positions(soups.iter().map(|soup| soup.positions()))
    }

    pub fn encode_position(&self, position: [f64; 3]) -> Geometry64Result<[f32; 3]> {
        if position.iter().any(|component| !component.is_finite()) {
            return Err(Geometry64Error::NonFinitePosition { index: 0 });
        }
        let local = std::array::from_fn(|axis| (position[axis] - self.origin[axis]) / self.scale);
        let encoded = local.map(|component| component as f32);
        if encoded.iter().any(|component| !component.is_finite()) {
            return Err(Geometry64Error::InvalidFrame {
                origin: self.origin,
                scale: self.scale,
            });
        }
        Ok(encoded)
    }

    pub fn decode_position(&self, position: [f32; 3]) -> Geometry64Result<[f64; 3]> {
        if position.iter().any(|component| !component.is_finite()) {
            return Err(Geometry64Error::NonFiniteLocalPosition);
        }
        let decoded = [
            self.origin[0] + position[0] as f64 * self.scale,
            self.origin[1] + position[1] as f64 * self.scale,
            self.origin[2] + position[2] as f64 * self.scale,
        ];
        if decoded.iter().any(|component| !component.is_finite()) {
            return Err(Geometry64Error::InvalidFrame {
                origin: self.origin,
                scale: self.scale,
            });
        }
        Ok(decoded)
    }
}

impl Default for MeshFrame64 {
    fn default() -> Self {
        Self::identity()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum FrameSelection64 {
    #[default]
    Automatic,
    Explicit(MeshFrame64),
}

/// Conversion is exact by default. Callers must explicitly select and bound
/// any permitted loss before an f64 document can enter the f32 kernels.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum PositionLossPolicy64 {
    #[default]
    Exact,
    Bounded {
        max_absolute_error: f64,
        max_relative_error: f64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshConditioningOptions64 {
    pub frame: FrameSelection64,
    pub position_loss: PositionLossPolicy64,
    pub reject_new_vertex_aliases: bool,
    pub reject_new_degenerate_triangles: bool,
    pub reject_winding_flips: bool,
    pub limits: Geometry64Limits,
}

impl Default for MeshConditioningOptions64 {
    fn default() -> Self {
        Self {
            frame: FrameSelection64::Automatic,
            position_loss: PositionLossPolicy64::Exact,
            reject_new_vertex_aliases: true,
            reject_new_degenerate_triangles: true,
            reject_winding_flips: true,
            limits: Geometry64Limits::default(),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeshConditioningReport64 {
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub exact_vertex_count: usize,
    pub lossy_vertex_count: usize,
    pub newly_aliased_vertex_count: usize,
    pub newly_degenerate_triangle_count: usize,
    pub winding_flip_count: usize,
    pub source_extent: f64,
    pub maximum_absolute_error: f64,
    pub maximum_relative_error: f64,
}

/// Existing-kernel mesh plus the mandatory frame needed to interpret its
/// positions. Keeping these together prevents accidentally treating local
/// coordinates as world coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct FramedMesh {
    mesh: Mesh,
    frame: MeshFrame64,
    report: MeshConditioningReport64,
}

impl FramedMesh {
    pub fn mesh(&self) -> &Mesh {
        &self.mesh
    }

    pub const fn frame(&self) -> MeshFrame64 {
        self.frame
    }

    pub fn report(&self) -> &MeshConditioningReport64 {
        &self.report
    }

    pub fn into_parts(self) -> (Mesh, MeshFrame64, MeshConditioningReport64) {
        (self.mesh, self.frame, self.report)
    }

    pub fn decode_positions(&self, limits: Geometry64Limits) -> Geometry64Result<Vec<[f64; 3]>> {
        enforce_limit(
            "decoded vertices",
            self.mesh.vertex_count(),
            limits.max_vertices,
        )?;
        let bytes = checked_bytes::<[f64; 3]>(self.mesh.vertex_count(), "decoded positions")?;
        enforce_workspace(bytes, limits)?;
        let mut positions = try_vec_with_capacity(self.mesh.vertex_count(), "decoded positions")?;
        for &position in self.mesh.vertices() {
            positions.push(self.frame.decode_position(position)?);
        }
        Ok(positions)
    }

    pub fn decode_triangle_soup(
        &self,
        limits: Geometry64Limits,
    ) -> Geometry64Result<TriangleSoup64> {
        TriangleSoup64::new_with_attributes(
            self.decode_positions(limits)?,
            try_clone_slice(self.mesh.triangles(), "decoded triangle indices")?,
            try_clone_attributes(self.mesh.attributes())?,
            self.mesh
                .triangle_materials()
                .map(|values| try_clone_slice(values, "decoded triangle materials"))
                .transpose()?,
            limits,
        )
    }
}

impl TriangleSoup64 {
    /// Conditions this soup into the existing f32 kernels. Source topology is
    /// not repaired or deduplicated: open, non-manifold, and duplicate
    /// triangles remain represented exactly as supplied.
    pub fn condition(&self, options: MeshConditioningOptions64) -> Geometry64Result<FramedMesh> {
        validate_position_loss_policy(options.position_loss)?;
        enforce_limit("vertices", self.vertex_count(), options.limits.max_vertices)?;
        enforce_limit(
            "triangles",
            self.triangle_count(),
            options.limits.max_output_triangles,
        )?;
        let frame = match options.frame {
            FrameSelection64::Automatic => MeshFrame64::fit_positions([self.positions()])?,
            FrameSelection64::Explicit(frame) => MeshFrame64::new(frame.origin, frame.scale)?,
        };
        let output_bytes = triangle_local_bytes(self)?;
        let audit_bytes = checked_bytes::<([u32; 3], (usize, [u64; 3]))>(
            self.vertex_count(),
            "conditioning alias audit",
        )?;
        let mut workspace = output_bytes;
        checked_add_bytes(&mut workspace, audit_bytes, "conditioning workspace")?;
        enforce_workspace(workspace, options.limits)?;

        let source_extent = position_extent(self.positions());
        let mut report = MeshConditioningReport64 {
            vertex_count: self.vertex_count(),
            triangle_count: self.triangle_count(),
            source_extent,
            ..MeshConditioningReport64::default()
        };
        let mut local_positions =
            try_vec_with_capacity(self.vertex_count(), "conditioned positions")?;
        let mut aliases = HashMap::<[u32; 3], (usize, [u64; 3])>::new();
        aliases.try_reserve(self.vertex_count()).map_err(|_| {
            Geometry64Error::AllocationFailed {
                resource: "conditioning alias audit",
            }
        })?;

        for (index, &position) in self.positions().iter().enumerate() {
            let local = frame.encode_position(position)?;
            let decoded = frame.decode_position(local)?;
            let absolute_error = max_abs3(subtract3(decoded, position));
            let relative_error = if source_extent > 0.0 {
                absolute_error / source_extent
            } else if absolute_error == 0.0 {
                0.0
            } else {
                f64::INFINITY
            };
            report.maximum_absolute_error = report.maximum_absolute_error.max(absolute_error);
            report.maximum_relative_error = report.maximum_relative_error.max(relative_error);
            if decoded == position {
                report.exact_vertex_count += 1;
            } else {
                report.lossy_vertex_count += 1;
            }
            enforce_position_loss(
                index,
                position,
                decoded,
                absolute_error,
                relative_error,
                options.position_loss,
            )?;

            let local_key = local.map(canonical_f32_bits);
            let source_key = position.map(canonical_f64_bits);
            if let Some(&(first_vertex, first_source_key)) = aliases.get(&local_key) {
                if first_source_key != source_key {
                    report.newly_aliased_vertex_count += 1;
                    if options.reject_new_vertex_aliases {
                        return Err(Geometry64Error::NewVertexAlias {
                            first_vertex,
                            second_vertex: index,
                        });
                    }
                }
            } else {
                aliases.insert(local_key, (index, source_key));
            }
            local_positions.push(local);
        }

        for (triangle_index, &triangle) in self.triangles.iter().enumerate() {
            let source = triangle.map(|index| self.positions()[index as usize]);
            let local = triangle
                .map(|index| local_positions[index as usize].map(|component| component as f64));
            let source_normal = stable_triangle_normal(source);
            let local_normal = stable_triangle_normal(local);
            match (source_normal, local_normal) {
                (Some(_), None) => {
                    report.newly_degenerate_triangle_count += 1;
                    if options.reject_new_degenerate_triangles {
                        return Err(Geometry64Error::NewDegenerateTriangle {
                            triangle: triangle_index,
                        });
                    }
                }
                (Some(source_normal), Some(local_normal))
                    if dot3(source_normal, local_normal) < 0.0 =>
                {
                    report.winding_flip_count += 1;
                    if options.reject_winding_flips {
                        return Err(Geometry64Error::NewWindingFlip {
                            triangle: triangle_index,
                        });
                    }
                }
                _ => {}
            }
        }

        let mesh = Mesh::new_with_attributes(
            local_positions,
            try_clone_slice(&self.triangles, "conditioned triangle indices")?,
            try_clone_attributes(&self.vertices.attributes)?,
            self.triangle_materials
                .as_deref()
                .map(|values| try_clone_slice(values, "conditioned triangle materials"))
                .transpose()?,
        )?;
        Ok(FramedMesh {
            mesh,
            frame,
            report,
        })
    }
}

fn validate_position_loss_policy(policy: PositionLossPolicy64) -> Geometry64Result<()> {
    if let PositionLossPolicy64::Bounded {
        max_absolute_error,
        max_relative_error,
    } = policy
        && (!max_absolute_error.is_finite()
            || max_absolute_error < 0.0
            || !max_relative_error.is_finite()
            || max_relative_error < 0.0)
    {
        return Err(Geometry64Error::InvalidPositionLossBounds {
            max_absolute_error,
            max_relative_error,
        });
    }
    Ok(())
}

fn enforce_position_loss(
    vertex: usize,
    source: [f64; 3],
    decoded: [f64; 3],
    absolute_error: f64,
    relative_error: f64,
    policy: PositionLossPolicy64,
) -> Geometry64Result<()> {
    let accepted = match policy {
        PositionLossPolicy64::Exact => decoded == source,
        PositionLossPolicy64::Bounded {
            max_absolute_error,
            max_relative_error,
        } => absolute_error <= max_absolute_error && relative_error <= max_relative_error,
    };
    if accepted {
        Ok(())
    } else {
        Err(Geometry64Error::PositionPrecisionLoss {
            vertex,
            source_position: source,
            decoded_position: decoded,
            absolute_error,
            relative_error,
        })
    }
}

fn triangle_local_bytes(soup: &TriangleSoup64) -> Geometry64Result<usize> {
    let mut bytes = checked_bytes::<[f32; 3]>(soup.vertex_count(), "conditioned positions")?;
    checked_add_bytes(
        &mut bytes,
        checked_bytes::<[u32; 3]>(soup.triangle_count(), "conditioned triangles")?,
        "conditioned mesh",
    )?;
    checked_add_bytes(
        &mut bytes,
        attribute_bytes(&soup.vertices.attributes)?,
        "conditioned mesh",
    )?;
    if let Some(materials) = &soup.triangle_materials {
        checked_add_bytes(
            &mut bytes,
            checked_bytes::<u32>(materials.len(), "conditioned materials")?,
            "conditioned mesh",
        )?;
    }
    Ok(bytes)
}

fn position_extent(positions: &[[f64; 3]]) -> f64 {
    let mut minimum = [f64::INFINITY; 3];
    let mut maximum = [f64::NEG_INFINITY; 3];
    for position in positions {
        for axis in 0..3 {
            minimum[axis] = minimum[axis].min(position[axis]);
            maximum[axis] = maximum[axis].max(position[axis]);
        }
    }
    let center: [f64; 3] =
        std::array::from_fn(|axis| stable_midpoint(minimum[axis], maximum[axis]));
    let mut radius = 0.0_f64;
    for axis in 0..3 {
        radius = radius
            .max((minimum[axis] - center[axis]).abs())
            .max((maximum[axis] - center[axis]).abs());
    }
    (radius * 2.0).min(f64::MAX)
}

fn stable_midpoint(left: f64, right: f64) -> f64 {
    let midpoint = left * 0.5 + right * 0.5;
    if midpoint.is_finite() {
        midpoint
    } else {
        left + (right - left) * 0.5
    }
}

fn power_of_two_at_most(value: f64) -> f64 {
    debug_assert!(value.is_finite() && value > 0.0);
    let bits = value.to_bits();
    let exponent = bits & 0x7ff0_0000_0000_0000;
    if exponent != 0 {
        f64::from_bits(exponent)
    } else {
        let highest_bit = 63 - bits.leading_zeros();
        f64::from_bits(1_u64 << highest_bit)
    }
}

fn canonical_f32_bits(value: f32) -> u32 {
    if value == 0.0 { 0 } else { value.to_bits() }
}

fn canonical_f64_bits(value: f64) -> u64 {
    if value == 0.0 { 0 } else { value.to_bits() }
}

fn stable_triangle_normal(triangle: [[f64; 3]; 3]) -> Option<[f64; 3]> {
    let ab = subtract3(triangle[1], triangle[0]);
    let ac = subtract3(triangle[2], triangle[0]);
    let scale = max_abs3(ab).max(max_abs3(ac));
    if scale == 0.0 || !scale.is_finite() {
        return None;
    }
    let normal = cross3(
        ab.map(|component| component / scale),
        ac.map(|component| component / scale),
    );
    let length = stable_length3(normal);
    (length > 0.0 && length.is_finite()).then(|| normal.map(|component| component / length))
}

/// Policy for source curve segments whose endpoint positions coincide.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DegenerateCurvePolicy64 {
    #[default]
    Reject,
    Preserve,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CurveNetworkOptions64 {
    pub degenerate_segments: DegenerateCurvePolicy64,
    pub limits: Geometry64Limits,
}

impl Default for CurveNetworkOptions64 {
    fn default() -> Self {
        Self {
            degenerate_segments: DegenerateCurvePolicy64::Reject,
            limits: Geometry64Limits::default(),
        }
    }
}

/// One ordered path through a curve network. Point indices do not repeat the
/// first point at the end: a closed path has exactly one segment per point;
/// an open path has one fewer segment than points.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CurvePolyline64 {
    point_indices: Box<[u32]>,
    segment_indices: Box<[u32]>,
    closed: bool,
}

impl CurvePolyline64 {
    pub fn new(point_indices: Vec<u32>, segment_indices: Vec<u32>, closed: bool) -> Self {
        Self {
            point_indices: point_indices.into_boxed_slice(),
            segment_indices: segment_indices.into_boxed_slice(),
            closed,
        }
    }

    pub fn point_indices(&self) -> &[u32] {
        &self.point_indices
    }

    pub fn segment_indices(&self) -> &[u32] {
        &self.segment_indices
    }

    pub const fn is_closed(&self) -> bool {
        self.closed
    }
}

/// Identifies whether a stored segment came directly from the segment input
/// or was generated for an edge of an indexed polyline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CurveSegmentProvenance64 {
    Explicit {
        source_segment: u32,
    },
    PolylineEdge {
        source_polyline: u32,
        source_edge: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CurveJunction64 {
    pub point: u32,
    pub degree: u32,
}

/// Indexed double-precision curve data. This is a source/document type: it
/// preserves duplicate segments, isolated points, open paths, disconnected
/// components, and junctions of any degree.
#[derive(Clone, Debug, PartialEq)]
pub struct CurveNetwork64 {
    points: Box<[[f64; 3]]>,
    segments: Box<[[u32; 2]]>,
    polylines: Box<[CurvePolyline64]>,
    segment_provenance: Box<[CurveSegmentProvenance64]>,
    junctions: Box<[CurveJunction64]>,
}

impl CurveNetwork64 {
    pub fn new(
        points: Vec<[f64; 3]>,
        segments: Vec<[u32; 2]>,
        polylines: Vec<CurvePolyline64>,
        options: CurveNetworkOptions64,
    ) -> Geometry64Result<Self> {
        validate_curve_counts(
            points.len(),
            segments.len(),
            polylines.len(),
            options.limits,
        )?;
        let mut provenance = try_vec_with_capacity(segments.len(), "curve segment provenance")?;
        for source_segment in 0..segments.len() {
            provenance.push(CurveSegmentProvenance64::Explicit {
                source_segment: u32::try_from(source_segment).map_err(|_| {
                    Geometry64Error::IndexCapacityExceeded {
                        resource: "curve segments",
                        count: segments.len(),
                    }
                })?,
            });
        }
        Self::new_with_provenance(points, segments, polylines, provenance, options)
    }

    pub fn new_with_provenance(
        points: Vec<[f64; 3]>,
        segments: Vec<[u32; 2]>,
        polylines: Vec<CurvePolyline64>,
        segment_provenance: Vec<CurveSegmentProvenance64>,
        options: CurveNetworkOptions64,
    ) -> Geometry64Result<Self> {
        validate_curve_counts(
            points.len(),
            segments.len(),
            polylines.len(),
            options.limits,
        )?;
        if segment_provenance.len() != segments.len() {
            return Err(Geometry64Error::InvalidCurveProvenanceCount {
                count: segment_provenance.len(),
                segment_count: segments.len(),
            });
        }
        for (index, point) in points.iter().enumerate() {
            if point.iter().any(|component| !component.is_finite()) {
                return Err(Geometry64Error::NonFiniteCurvePoint { index });
            }
        }
        for (segment, &[start, end]) in segments.iter().enumerate() {
            for point in [start, end] {
                if point as usize >= points.len() {
                    return Err(Geometry64Error::InvalidCurveSegmentIndex {
                        segment,
                        point,
                        point_count: points.len(),
                    });
                }
            }
            if points[start as usize] == points[end as usize]
                && options.degenerate_segments == DegenerateCurvePolicy64::Reject
            {
                return Err(Geometry64Error::ZeroLengthCurveSegment { segment });
            }
        }

        let mut reference_count = 0usize;
        for (polyline_index, polyline) in polylines.iter().enumerate() {
            validate_polyline(polyline_index, polyline, &segments, points.len())?;
            reference_count = reference_count
                .checked_add(polyline.point_indices.len())
                .and_then(|count| count.checked_add(polyline.segment_indices.len()))
                .ok_or(Geometry64Error::CountOverflow {
                    resource: "polyline references",
                })?;
        }
        enforce_limit(
            "polyline references",
            reference_count,
            options.limits.max_polyline_references,
        )?;

        let workspace = curve_network_workspace_bytes(
            points.len(),
            segments.len(),
            polylines.len(),
            reference_count,
        )?;
        enforce_workspace(workspace, options.limits)?;

        let mut degrees = try_zeroed_usize_vec(points.len(), "curve degree audit")?;
        for &[start, end] in &segments {
            degrees[start as usize] =
                degrees[start as usize]
                    .checked_add(1)
                    .ok_or(Geometry64Error::CountOverflow {
                        resource: "curve point degree",
                    })?;
            degrees[end as usize] =
                degrees[end as usize]
                    .checked_add(1)
                    .ok_or(Geometry64Error::CountOverflow {
                        resource: "curve point degree",
                    })?;
        }
        let junction_count = degrees.iter().filter(|&&degree| degree > 2).count();
        let mut junctions = try_vec_with_capacity(junction_count, "curve junctions")?;
        for (point, &degree) in degrees.iter().enumerate() {
            if degree > 2 {
                junctions.push(CurveJunction64 {
                    point: u32::try_from(point).map_err(|_| {
                        Geometry64Error::IndexCapacityExceeded {
                            resource: "curve points",
                            count: points.len(),
                        }
                    })?,
                    degree: u32::try_from(degree).map_err(|_| {
                        Geometry64Error::IndexCapacityExceeded {
                            resource: "curve point degree",
                            count: degree,
                        }
                    })?,
                });
            }
        }

        Ok(Self {
            points: points.into_boxed_slice(),
            segments: segments.into_boxed_slice(),
            polylines: polylines.into_boxed_slice(),
            segment_provenance: segment_provenance.into_boxed_slice(),
            junctions: junctions.into_boxed_slice(),
        })
    }

    /// Builds independent source segments for every edge of every CSR
    /// polyline. Duplicate geometric edges remain duplicate indexed segments.
    pub fn from_indexed_polylines(
        points: Vec<[f64; 3]>,
        polyline_offsets: Vec<u32>,
        polyline_points: Vec<u32>,
        polyline_closed: Vec<bool>,
        options: CurveNetworkOptions64,
    ) -> Geometry64Result<Self> {
        if polyline_offsets.len() < 2
            || polyline_offsets[0] != 0
            || polyline_offsets.windows(2).any(|pair| pair[0] > pair[1])
            || polyline_offsets
                .last()
                .copied()
                .map(|offset| offset as usize)
                != Some(polyline_points.len())
        {
            return Err(Geometry64Error::InvalidPolylineOffsets);
        }
        let polyline_count = polyline_offsets.len() - 1;
        if polyline_closed.len() != polyline_count {
            return Err(Geometry64Error::InvalidPolylineClosedCount {
                count: polyline_closed.len(),
                polyline_count,
            });
        }
        validate_curve_counts(points.len(), 0, polyline_count, options.limits)?;
        enforce_limit(
            "polyline point references",
            polyline_points.len(),
            options.limits.max_polyline_references,
        )?;

        let mut segment_count = 0usize;
        for polyline in 0..polyline_count {
            let start = polyline_offsets[polyline] as usize;
            let end = polyline_offsets[polyline + 1] as usize;
            let point_count = end - start;
            let minimum = if polyline_closed[polyline] { 3 } else { 2 };
            if point_count < minimum {
                return Err(Geometry64Error::PolylineTooShort {
                    polyline,
                    points: point_count,
                    minimum,
                });
            }
            let edges = if polyline_closed[polyline] {
                point_count
            } else {
                point_count - 1
            };
            segment_count =
                segment_count
                    .checked_add(edges)
                    .ok_or(Geometry64Error::CountOverflow {
                        resource: "generated curve segments",
                    })?;
        }
        enforce_limit(
            "curve segments",
            segment_count,
            options.limits.max_curve_segments,
        )?;
        enforce_u32_count("curve segments", segment_count)?;
        for &point in &polyline_points {
            if point as usize >= points.len() {
                return Err(Geometry64Error::InvalidGeneratedPolylinePoint {
                    point,
                    point_count: points.len(),
                });
            }
        }
        let reference_count = polyline_points.len().checked_add(segment_count).ok_or(
            Geometry64Error::CountOverflow {
                resource: "polyline references",
            },
        )?;
        enforce_limit(
            "polyline references",
            reference_count,
            options.limits.max_polyline_references,
        )?;
        enforce_workspace(
            curve_network_workspace_bytes(
                points.len(),
                segment_count,
                polyline_count,
                reference_count,
            )?,
            options.limits,
        )?;

        let mut segments = try_vec_with_capacity(segment_count, "generated curve segments")?;
        let mut provenance = try_vec_with_capacity(segment_count, "generated segment provenance")?;
        let mut polylines = try_vec_with_capacity(polyline_count, "curve polylines")?;
        for polyline in 0..polyline_count {
            let start = polyline_offsets[polyline] as usize;
            let end = polyline_offsets[polyline + 1] as usize;
            let path_points = &polyline_points[start..end];
            let edge_count = if polyline_closed[polyline] {
                path_points.len()
            } else {
                path_points.len() - 1
            };
            let mut path_segments = try_vec_with_capacity(edge_count, "polyline segments")?;
            for edge in 0..edge_count {
                let next = (edge + 1) % path_points.len();
                let segment_index = u32::try_from(segments.len()).map_err(|_| {
                    Geometry64Error::IndexCapacityExceeded {
                        resource: "curve segments",
                        count: segments.len() + 1,
                    }
                })?;
                segments.push([path_points[edge], path_points[next]]);
                provenance.push(CurveSegmentProvenance64::PolylineEdge {
                    source_polyline: u32::try_from(polyline).map_err(|_| {
                        Geometry64Error::IndexCapacityExceeded {
                            resource: "curve polylines",
                            count: polyline_count,
                        }
                    })?,
                    source_edge: u32::try_from(edge).map_err(|_| {
                        Geometry64Error::IndexCapacityExceeded {
                            resource: "polyline edges",
                            count: edge_count,
                        }
                    })?,
                });
                path_segments.push(segment_index);
            }
            polylines.push(CurvePolyline64::new(
                path_points.to_vec(),
                path_segments,
                polyline_closed[polyline],
            ));
        }
        Self::new_with_provenance(points, segments, polylines, provenance, options)
    }

    pub fn points(&self) -> &[[f64; 3]] {
        &self.points
    }

    pub fn segments(&self) -> &[[u32; 2]] {
        &self.segments
    }

    pub fn polylines(&self) -> &[CurvePolyline64] {
        &self.polylines
    }

    pub fn segment_provenance(&self) -> &[CurveSegmentProvenance64] {
        &self.segment_provenance
    }

    pub fn junctions(&self) -> &[CurveJunction64] {
        &self.junctions
    }

    pub fn point_count(&self) -> usize {
        self.points.len()
    }

    pub fn segment_count(&self) -> usize {
        self.segments.len()
    }

    pub fn polyline_count(&self) -> usize {
        self.polylines.len()
    }
}

fn validate_curve_counts(
    point_count: usize,
    segment_count: usize,
    polyline_count: usize,
    limits: Geometry64Limits,
) -> Geometry64Result<()> {
    if point_count == 0 {
        return Err(Geometry64Error::EmptyCurvePoints);
    }
    enforce_limit("curve points", point_count, limits.max_curve_points)?;
    enforce_limit("curve segments", segment_count, limits.max_curve_segments)?;
    enforce_limit(
        "curve polylines",
        polyline_count,
        limits.max_curve_polylines,
    )?;
    enforce_u32_count("curve points", point_count)?;
    enforce_u32_count("curve segments", segment_count)?;
    enforce_u32_count("curve polylines", polyline_count)?;
    Ok(())
}

fn validate_polyline(
    polyline_index: usize,
    polyline: &CurvePolyline64,
    segments: &[[u32; 2]],
    point_count: usize,
) -> Geometry64Result<()> {
    let minimum = if polyline.closed { 3 } else { 2 };
    if polyline.point_indices.len() < minimum {
        return Err(Geometry64Error::PolylineTooShort {
            polyline: polyline_index,
            points: polyline.point_indices.len(),
            minimum,
        });
    }
    let expected_segments = if polyline.closed {
        polyline.point_indices.len()
    } else {
        polyline.point_indices.len() - 1
    };
    if polyline.segment_indices.len() != expected_segments {
        return Err(Geometry64Error::InvalidPolylineTopology {
            polyline: polyline_index,
        });
    }
    for &point in &polyline.point_indices {
        if point as usize >= point_count {
            return Err(Geometry64Error::InvalidPolylinePoint {
                polyline: polyline_index,
                point,
                point_count,
            });
        }
    }
    for edge in 0..expected_segments {
        let segment_index = polyline.segment_indices[edge];
        let Some(&segment) = segments.get(segment_index as usize) else {
            return Err(Geometry64Error::InvalidPolylineSegment {
                polyline: polyline_index,
                segment: segment_index,
            });
        };
        let start = polyline.point_indices[edge];
        let end = polyline.point_indices[(edge + 1) % polyline.point_indices.len()];
        if segment != [start, end] && segment != [end, start] {
            return Err(Geometry64Error::DisconnectedPolylineSegment {
                polyline: polyline_index,
                segment: segment_index,
            });
        }
    }
    Ok(())
}

fn curve_network_owned_bytes(
    points: usize,
    segments: usize,
    polylines: usize,
    references: usize,
) -> Geometry64Result<usize> {
    let mut bytes = checked_bytes::<[f64; 3]>(points, "curve points")?;
    checked_add_bytes(
        &mut bytes,
        checked_bytes::<[u32; 2]>(segments, "curve segments")?,
        "curve network",
    )?;
    checked_add_bytes(
        &mut bytes,
        checked_bytes::<CurveSegmentProvenance64>(segments, "curve provenance")?,
        "curve network",
    )?;
    checked_add_bytes(
        &mut bytes,
        checked_bytes::<CurvePolyline64>(polylines, "curve polylines")?,
        "curve network",
    )?;
    checked_add_bytes(
        &mut bytes,
        checked_bytes::<u32>(references, "polyline references")?,
        "curve network",
    )?;
    Ok(bytes)
}

fn curve_network_workspace_bytes(
    points: usize,
    segments: usize,
    polylines: usize,
    references: usize,
) -> Geometry64Result<usize> {
    let mut bytes = curve_network_owned_bytes(points, segments, polylines, references)?;
    checked_add_bytes(
        &mut bytes,
        checked_bytes::<usize>(points, "curve degree audit")?,
        "curve network workspace",
    )?;
    checked_add_bytes(
        &mut bytes,
        checked_bytes::<CurveJunction64>(points, "curve junctions")?,
        "curve network workspace",
    )?;
    Ok(bytes)
}

fn try_zeroed_usize_vec(length: usize, resource: &'static str) -> Geometry64Result<Vec<usize>> {
    let mut result = try_vec_with_capacity(length, resource)?;
    result.resize(length, 0);
    Ok(result)
}

fn try_clone_slice<T: Copy>(source: &[T], resource: &'static str) -> Geometry64Result<Vec<T>> {
    let mut output = try_vec_with_capacity(source.len(), resource)?;
    output.extend_from_slice(source);
    Ok(output)
}

fn try_clone_attributes(attributes: &MeshAttributes) -> Geometry64Result<MeshAttributes> {
    Ok(MeshAttributes {
        normals: attributes
            .normals
            .as_deref()
            .map(|values| try_clone_slice(values, "conditioned normals"))
            .transpose()?,
        tangents: attributes
            .tangents
            .as_deref()
            .map(|values| try_clone_slice(values, "conditioned tangents"))
            .transpose()?,
        tex_coords_0: attributes
            .tex_coords_0
            .as_deref()
            .map(|values| try_clone_slice(values, "conditioned texture coordinates"))
            .transpose()?,
        colors_0: attributes
            .colors_0
            .as_deref()
            .map(|values| try_clone_slice(values, "conditioned colors"))
            .transpose()?,
    })
}
