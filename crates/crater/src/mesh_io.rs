//! Bounded, deterministic mesh interchange for engine and tooling boundaries.
//!
//! Import never assumes that the input is a closed manifold. Open surfaces,
//! duplicate facets, and edges with arbitrary incidence are retained and are
//! described by [`MeshImportReport::topology`]. OBJ, PLY, and STL are intentionally
//! strict about malformed numbers and references; callers must explicitly opt
//! into every lossy choice (partial OBJ/PLY channels, polygon triangulation,
//! three-component OBJ `vt` values, and STL vertex welding).

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::hash::Hash;
use std::mem::size_of;

use crate::{Mesh, MeshAttributes, TopologyReport};

const CRATER_MAGIC_PREFIX: &[u8; 6] = b"BCMESH";
const CRATER_MAGIC_V1: &[u8; 8] = b"BCMESH01";
const CRATER_MAGIC_V2: &[u8; 8] = b"BCMESH02";
const CRATER_HEADER_BYTES: usize = 44;
const CHANNEL_NORMALS: u32 = 1 << 0;
const CHANNEL_TANGENTS: u32 = 1 << 1;
const CHANNEL_TEX_COORDS: u32 = 1 << 2;
const CHANNEL_COLORS: u32 = 1 << 3;
const CHANNEL_MATERIALS: u32 = 1 << 4;
const KNOWN_CHANNELS: u32 =
    CHANNEL_NORMALS | CHANNEL_TANGENTS | CHANNEL_TEX_COORDS | CHANNEL_COLORS | CHANNEL_MATERIALS;

/// An on-disk representation accepted by the mesh importer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshFileFormat {
    Obj,
    /// PLY 1.0 with whitespace-delimited ASCII scalar data.
    PlyAscii,
    /// PLY 1.0 with little-endian binary scalar data.
    PlyBinaryLittleEndian,
    /// PLY 1.0 with big-endian binary scalar data.
    PlyBinaryBigEndian,
    StlAscii,
    StlBinary,
    /// Crater's little-endian, checksummed, lossless mesh container.
    /// Exports use `BCMESH02`, whose CRC protects semantic headers and payload;
    /// exact `BCMESH01` inputs remain readable with their legacy payload CRC.
    CraterBinary,
}

/// Hard resource limits checked before input-derived allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshIoLimits {
    pub max_input_bytes: usize,
    pub max_output_bytes: usize,
    /// Maximum importer/exporter-owned memory, excluding the caller-owned
    /// input byte slice and source [`Mesh`]. Conservative estimates include
    /// output mesh vectors, provenance, temporary maps, and topology analysis.
    pub max_working_bytes: usize,
    pub max_vertices: usize,
    pub max_triangles: usize,
    /// Maximum vertices in one OBJ or PLY polygon/list property.
    pub max_obj_face_vertices: usize,
    /// Maximum aggregate predicate/candidate operations spent triangulating
    /// OBJ or PLY polygons in one import.
    pub max_obj_polygon_work: usize,
    /// Maximum bytes in one OBJ/PLY keyword, number, index, or reference token.
    pub max_obj_token_bytes: usize,
    pub max_line_bytes: usize,
}

impl Default for MeshIoLimits {
    fn default() -> Self {
        #[cfg(target_arch = "wasm32")]
        let limits = Self {
            max_input_bytes: 64 * 1024 * 1024,
            max_output_bytes: 128 * 1024 * 1024,
            max_working_bytes: 128 * 1024 * 1024,
            max_vertices: 2_000_000,
            max_triangles: 2_000_000,
            max_obj_face_vertices: 128,
            max_obj_polygon_work: 250_000,
            max_obj_token_bytes: 1_024,
            max_line_bytes: 1024 * 1024,
        };
        #[cfg(not(target_arch = "wasm32"))]
        let limits = Self {
            max_input_bytes: 512 * 1024 * 1024,
            max_output_bytes: 1024 * 1024 * 1024,
            max_working_bytes: 1024 * 1024 * 1024,
            max_vertices: 16_000_000,
            max_triangles: 16_000_000,
            // Ear clipping is cubic in the worst case. Keep the default
            // comfortably useful while the independent work meter provides a
            // hard bound for pathological polygons and many-face inputs.
            max_obj_face_vertices: 512,
            max_obj_polygon_work: 2_000_000,
            max_obj_token_bytes: 4_096,
            max_line_bytes: 4 * 1024 * 1024,
        };
        limits
    }
}

/// Policy for OBJ polygons containing more than three vertices.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ObjPolygonPolicy {
    Reject,
    Fan,
    /// Project to the dominant plane, reject self-intersection, then ear-clip.
    #[default]
    EarClip,
}

/// Policy for PLY faces containing more than three vertex indices.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(test, allow(dead_code))]
pub enum PlyPolygonPolicy {
    Reject,
    Fan,
    /// Project to the dominant plane, reject self-intersection, then ear-clip.
    #[default]
    EarClip,
}

/// How an incomplete OBJ or PLY vertex channel is handled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PartialAttributePolicy {
    /// Mixed present/missing normal, UV, or color references are invalid.
    #[default]
    Reject,
    /// Drop only the incomplete channel and record an import warning.
    DropIncomplete,
}

/// How the third component of a three-component OBJ `vt` statement is handled.
/// BoolCompute stores two-component UVs, so retaining it is not representable.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ObjTextureCoordinatePolicy {
    /// Reject rather than silently discard the third component.
    #[default]
    RejectThirdComponent,
    /// Drop the third component and record an import warning.
    DropThirdComponent,
}

/// STL has no index buffer; the importer must make this topology choice explicit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StlVertexPolicy {
    /// Retain three distinct vertices and the supplied face normal per facet.
    #[default]
    TriangleSoup,
    /// Merge only vertices whose three IEEE-754 coordinate bit patterns match.
    WeldExact,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshImportOptions {
    pub limits: MeshIoLimits,
    pub obj_polygons: ObjPolygonPolicy,
    pub ply_polygons: PlyPolygonPolicy,
    pub partial_attributes: PartialAttributePolicy,
    pub obj_texture_coordinates: ObjTextureCoordinatePolicy,
    pub stl_vertices: StlVertexPolicy,
    pub reject_trailing_data: bool,
}

impl Default for MeshImportOptions {
    fn default() -> Self {
        Self {
            limits: MeshIoLimits::default(),
            obj_polygons: ObjPolygonPolicy::EarClip,
            ply_polygons: PlyPolygonPolicy::EarClip,
            partial_attributes: PartialAttributePolicy::Reject,
            obj_texture_coordinates: ObjTextureCoordinatePolicy::RejectThirdComponent,
            stl_vertices: StlVertexPolicy::TriangleSoup,
            reject_trailing_data: true,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshExportOptions {
    pub limits: MeshIoLimits,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AttributeChannels {
    pub normals: bool,
    pub tangents: bool,
    pub tex_coords_0: bool,
    pub colors_0: bool,
    pub triangle_materials: bool,
}

impl AttributeChannels {
    fn from_mesh(mesh: &Mesh) -> Self {
        Self {
            normals: mesh.attributes().normals.is_some(),
            tangents: mesh.attributes().tangents.is_some(),
            tex_coords_0: mesh.attributes().tex_coords_0.is_some(),
            colors_0: mesh.attributes().colors_0.is_some(),
            triangle_materials: mesh.triangle_materials().is_some(),
        }
    }

    fn difference(self, preserved: Self) -> Self {
        Self {
            normals: self.normals && !preserved.normals,
            tangents: self.tangents && !preserved.tangents,
            tex_coords_0: self.tex_coords_0 && !preserved.tex_coords_0,
            colors_0: self.colors_0 && !preserved.colors_0,
            triangle_materials: self.triangle_materials && !preserved.triangle_materials,
        }
    }
}

/// The original tuple represented by one output vertex.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VertexProvenance {
    pub source_position: u64,
    pub source_tex_coord: Option<u64>,
    pub source_normal: Option<u64>,
    pub first_source_corner: Option<u64>,
}

/// The source polygon/facet represented by one output triangle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TriangleProvenance {
    pub source_face: u64,
    pub triangle_in_source_face: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaterialMapping {
    pub id: u32,
    pub name: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MeshIoWarning {
    IncompleteNormalsDropped,
    IncompleteTexCoordsDropped,
    IncompleteColorsDropped,
    ObjTextureCoordinateThirdComponentDropped,
    StlFacetNormalsDroppedByWeld,
    ObjStatementIgnored(String),
    PlyElementIgnored(String),
    PlyPropertyIgnored { element: String, property: String },
}

#[derive(Clone, Debug, PartialEq)]
pub struct MeshImportReport {
    pub format: MeshFileFormat,
    pub input_bytes: usize,
    pub source_positions: usize,
    pub source_faces: usize,
    pub output_vertices: usize,
    pub output_triangles: usize,
    pub preserved_channels: AttributeChannels,
    pub topology: TopologyReport,
    /// In source-corner order, the output vertex used by each face corner.
    pub source_corner_to_output_vertex: Vec<u32>,
    pub output_vertex_sources: Vec<VertexProvenance>,
    pub output_triangle_sources: Vec<TriangleProvenance>,
    pub materials: Vec<MaterialMapping>,
    /// The collision-free ID used for faces preceding the first OBJ `usemtl`,
    /// if such faces coexist with assigned materials. It is never a material
    /// mapping ID. `None` means no sentinel was needed.
    pub unassigned_material_id: Option<u32>,
    pub warnings: Vec<MeshIoWarning>,
}

#[derive(Clone, Debug)]
pub struct MeshImport {
    pub mesh: Mesh,
    pub report: MeshImportReport,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeshExportReport {
    pub format: MeshFileFormat,
    pub output_bytes: usize,
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub preserved_channels: AttributeChannels,
    pub dropped_channels: AttributeChannels,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeshExport {
    pub bytes: Vec<u8>,
    pub report: MeshExportReport,
}

/// A parse, validation, or resource-boundary failure.
#[derive(Debug)]
pub enum MeshIoError {
    InputTooLarge {
        bytes: usize,
        limit: usize,
    },
    OutputTooLarge {
        bytes: usize,
        limit: usize,
    },
    ResourceLimit {
        resource: &'static str,
        requested: usize,
        limit: usize,
    },
    AllocationFailed {
        resource: &'static str,
        requested_bytes: usize,
    },
    UnknownFormat,
    InvalidUtf8,
    InvalidData {
        format: MeshFileFormat,
        line: Option<usize>,
        message: Cow<'static, str>,
    },
    MeshConstruction(String),
}

impl fmt::Display for MeshIoError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InputTooLarge { bytes, limit } => {
                write!(
                    formatter,
                    "mesh input has {bytes} bytes, above limit {limit}"
                )
            }
            Self::OutputTooLarge { bytes, limit } => {
                write!(
                    formatter,
                    "mesh output needs {bytes} bytes, above limit {limit}"
                )
            }
            Self::ResourceLimit {
                resource,
                requested,
                limit,
            } => write!(
                formatter,
                "mesh operation requests {requested} {resource}, above limit {limit}"
            ),
            Self::AllocationFailed {
                resource,
                requested_bytes,
            } => write!(
                formatter,
                "could not allocate {requested_bytes} bytes for mesh {resource}"
            ),
            Self::UnknownFormat => write!(formatter, "mesh format could not be detected"),
            Self::InvalidUtf8 => write!(formatter, "text mesh input is not valid UTF-8"),
            Self::InvalidData {
                format,
                line,
                message,
            } => {
                if let Some(line) = line {
                    write!(
                        formatter,
                        "invalid {format:?} data on line {line}: {message}"
                    )
                } else {
                    write!(formatter, "invalid {format:?} data: {message}")
                }
            }
            Self::MeshConstruction(message) => {
                write!(formatter, "imported mesh failed validation: {message}")
            }
        }
    }
}

impl std::error::Error for MeshIoError {}

pub type MeshIoResult<T> = std::result::Result<T, MeshIoError>;

/// Detects the lossless container, PLY, binary/ASCII STL, or OBJ without allocating.
pub fn detect_mesh_format(bytes: &[u8]) -> MeshIoResult<MeshFileFormat> {
    detect_mesh_format_for_import(bytes, true)
}

fn detect_mesh_format_for_import(
    bytes: &[u8],
    reject_trailing_data: bool,
) -> MeshIoResult<MeshFileFormat> {
    // Treat a versioned BoolCompute signature as this format even when the
    // version is unsupported, so import can report that precise error instead
    // of mis-detecting the payload as STL or OBJ.
    if bytes.starts_with(CRATER_MAGIC_PREFIX)
        && bytes
            .get(6..8)
            .is_some_and(|version| version.iter().all(u8::is_ascii_digit))
    {
        return Ok(MeshFileFormat::CraterBinary);
    }
    if bytes.starts_with(b"ply\n") || bytes.starts_with(b"ply\r\n") {
        return detect_ply_encoding(bytes);
    }
    if let Some((facet_count, expected)) = binary_stl_layout(bytes)
        && (expected == bytes.len()
            || (!reject_trailing_data
                && expected < bytes.len()
                && binary_stl_prefix_is_finite(bytes, facet_count, expected)))
    {
        return Ok(MeshFileFormat::StlBinary);
    }
    if let Ok(text) = std::str::from_utf8(bytes) {
        let first = text.trim_start();
        if first
            .get(..5)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("solid"))
        {
            return Ok(MeshFileFormat::StlAscii);
        }
        if text.lines().any(|line| {
            let line = line.trim_start();
            line.starts_with('#')
                || matches!(
                    line.split_whitespace().next(),
                    Some("v" | "vt" | "vn" | "f")
                )
        }) {
            return Ok(MeshFileFormat::Obj);
        }
    } else if bytes.len() >= 84 {
        return Ok(MeshFileFormat::StlBinary);
    }
    Err(MeshIoError::UnknownFormat)
}

fn binary_stl_layout(bytes: &[u8]) -> Option<(usize, usize)> {
    if bytes.len() < 84 {
        return None;
    }
    let count = u32::from_le_bytes(bytes[80..84].try_into().expect("fixed slice")) as usize;
    count
        .checked_mul(50)
        .and_then(|payload| payload.checked_add(84))
        .map(|expected| (count, expected))
}

fn binary_stl_prefix_is_finite(bytes: &[u8], facet_count: usize, expected: usize) -> bool {
    if bytes.len() < expected {
        return false;
    }
    (0..facet_count).all(|facet| {
        let base = 84 + facet * 50;
        (0..12).all(|component| {
            let offset = base + component * 4;
            f32::from_le_bytes(
                bytes[offset..offset + 4]
                    .try_into()
                    .expect("validated STL layout"),
            )
            .is_finite()
        })
    })
}

fn detect_ply_encoding(bytes: &[u8]) -> MeshIoResult<MeshFileFormat> {
    let mut cursor = 0_usize;
    while cursor < bytes.len() {
        let remaining = &bytes[cursor..];
        let Some(newline) = remaining.iter().position(|&byte| byte == b'\n') else {
            break;
        };
        let raw = &remaining[..newline];
        cursor += newline + 1;
        let raw = raw.strip_suffix(b"\r").unwrap_or(raw);
        let Ok(line) = std::str::from_utf8(raw) else {
            return Err(MeshIoError::UnknownFormat);
        };
        let mut fields = line.split_whitespace();
        if fields.next() != Some("format") {
            continue;
        }
        let encoding = fields.next();
        let version = fields.next();
        if version != Some("1.0") || fields.next().is_some() {
            return Err(MeshIoError::UnknownFormat);
        }
        return match encoding {
            Some("ascii") => Ok(MeshFileFormat::PlyAscii),
            Some("binary_little_endian") => Ok(MeshFileFormat::PlyBinaryLittleEndian),
            Some("binary_big_endian") => Ok(MeshFileFormat::PlyBinaryBigEndian),
            _ => Err(MeshIoError::UnknownFormat),
        };
    }
    Err(MeshIoError::UnknownFormat)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlyScalarType {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl PlyScalarType {
    fn parse(name: &str) -> Option<Self> {
        match name {
            "char" | "int8" => Some(Self::I8),
            "uchar" | "uint8" => Some(Self::U8),
            "short" | "int16" => Some(Self::I16),
            "ushort" | "uint16" => Some(Self::U16),
            "int" | "int32" => Some(Self::I32),
            "uint" | "uint32" => Some(Self::U32),
            "float" | "float32" => Some(Self::F32),
            "double" | "float64" => Some(Self::F64),
            _ => None,
        }
    }

    fn is_integer(self) -> bool {
        !matches!(self, Self::F32 | Self::F64)
    }
}

#[derive(Clone, Copy, Debug)]
enum PlyPropertyKind {
    Scalar(PlyScalarType),
    List {
        count: PlyScalarType,
        item: PlyScalarType,
    },
}

#[derive(Clone, Copy, Debug)]
struct PlyProperty<'a> {
    name: &'a str,
    kind: PlyPropertyKind,
}

#[derive(Clone, Copy, Debug)]
struct PlyElement<'a> {
    name: &'a str,
    count: usize,
    property_start: usize,
    property_count: usize,
}

struct PlyHeader<'a> {
    elements: Vec<PlyElement<'a>>,
    properties: Vec<PlyProperty<'a>>,
    body_offset: usize,
    body_line: usize,
}

struct PlyHeaderLines<'a> {
    bytes: &'a [u8],
    cursor: usize,
    line: usize,
    max_line_bytes: usize,
    format: MeshFileFormat,
}

impl<'a> PlyHeaderLines<'a> {
    fn new(bytes: &'a [u8], limits: MeshIoLimits, format: MeshFileFormat) -> Self {
        Self {
            bytes,
            cursor: 0,
            line: 0,
            max_line_bytes: limits.max_line_bytes,
            format,
        }
    }

    fn next(&mut self) -> MeshIoResult<Option<(&'a str, usize, usize)>> {
        if self.cursor == self.bytes.len() {
            return Ok(None);
        }
        let start = self.cursor;
        let Some(relative_end) = self.bytes[start..].iter().position(|&byte| byte == b'\n') else {
            return Err(invalid(
                self.format,
                None,
                "PLY header is not newline-terminated",
            ));
        };
        let next = start + relative_end + 1;
        let mut raw = &self.bytes[start..start + relative_end];
        if raw.ends_with(b"\r") {
            raw = &raw[..raw.len() - 1];
        }
        self.line += 1;
        if raw.len() > self.max_line_bytes {
            return Err(MeshIoError::ResourceLimit {
                resource: "bytes in PLY line",
                requested: raw.len(),
                limit: self.max_line_bytes,
            });
        }
        let line = std::str::from_utf8(raw).map_err(|_| {
            invalid(
                self.format,
                Some(self.line),
                "PLY header is not valid ASCII/UTF-8",
            )
        })?;
        if !line.is_ascii() {
            return Err(invalid(
                self.format,
                Some(self.line),
                "PLY header must be ASCII",
            ));
        }
        self.cursor = next;
        Ok(Some((line, self.line, next)))
    }
}

fn check_ply_header_token(token: &str, limits: MeshIoLimits) -> MeshIoResult<()> {
    if token.len() > limits.max_obj_token_bytes {
        return Err(MeshIoError::ResourceLimit {
            resource: "bytes in PLY token",
            requested: token.len(),
            limit: limits.max_obj_token_bytes,
        });
    }
    Ok(())
}

fn parse_ply_header<'a>(
    bytes: &'a [u8],
    expected_format: MeshFileFormat,
    limits: MeshIoLimits,
) -> MeshIoResult<PlyHeader<'a>> {
    let mut lines = PlyHeaderLines::new(bytes, limits, expected_format);
    let Some((first, _, _)) = lines.next()? else {
        return Err(invalid(expected_format, None, "empty PLY input"));
    };
    if first != "ply" {
        return Err(invalid(expected_format, Some(1), "missing PLY magic"));
    }
    let mut element_count = 0_usize;
    let mut property_count = 0_usize;
    let mut saw_format = false;
    let (body_offset, body_line) = loop {
        let Some((line, line_number, next)) = lines.next()? else {
            return Err(invalid(expected_format, None, "missing end_header"));
        };
        let mut fields = line.split_whitespace();
        let Some(keyword) = fields.next() else {
            return Err(invalid(
                expected_format,
                Some(line_number),
                "blank PLY header line",
            ));
        };
        check_ply_header_token(keyword, limits)?;
        match keyword {
            "format" => {
                if saw_format || element_count != 0 {
                    return Err(invalid(
                        expected_format,
                        Some(line_number),
                        "format must appear exactly once before elements",
                    ));
                }
                let encoding = fields.next().unwrap_or_default();
                let version = fields.next().unwrap_or_default();
                if fields.next().is_some() || version != "1.0" {
                    return Err(invalid(
                        expected_format,
                        Some(line_number),
                        "only PLY format version 1.0 is supported",
                    ));
                }
                let declared = match encoding {
                    "ascii" => MeshFileFormat::PlyAscii,
                    "binary_little_endian" => MeshFileFormat::PlyBinaryLittleEndian,
                    "binary_big_endian" => MeshFileFormat::PlyBinaryBigEndian,
                    _ => {
                        return Err(invalid(
                            expected_format,
                            Some(line_number),
                            "unsupported PLY encoding",
                        ));
                    }
                };
                if declared != expected_format {
                    return Err(invalid(
                        expected_format,
                        Some(line_number),
                        format!("header declares {declared:?}, not requested {expected_format:?}"),
                    ));
                }
                saw_format = true;
            }
            "comment" | "obj_info" => {}
            "element" => {
                if !saw_format {
                    return Err(invalid(
                        expected_format,
                        Some(line_number),
                        "element appears before format",
                    ));
                }
                let name = fields.next().unwrap_or_default();
                let count = fields.next().unwrap_or_default();
                check_ply_header_token(name, limits)?;
                check_ply_header_token(count, limits)?;
                if name.is_empty() || count.is_empty() || fields.next().is_some() {
                    return Err(invalid(
                        expected_format,
                        Some(line_number),
                        "invalid element",
                    ));
                }
                count.parse::<usize>().map_err(|_| {
                    invalid(expected_format, Some(line_number), "invalid element count")
                })?;
                element_count = element_count
                    .checked_add(1)
                    .ok_or(MeshIoError::ResourceLimit {
                        resource: "PLY header elements",
                        requested: usize::MAX,
                        limit: bytes.len(),
                    })?;
            }
            "property" => {
                if element_count == 0 {
                    return Err(invalid(
                        expected_format,
                        Some(line_number),
                        "property appears before an element",
                    ));
                }
                property_count =
                    property_count
                        .checked_add(1)
                        .ok_or(MeshIoError::ResourceLimit {
                            resource: "PLY header properties",
                            requested: usize::MAX,
                            limit: bytes.len(),
                        })?;
            }
            "end_header" => {
                if fields.next().is_some() || !saw_format {
                    return Err(invalid(
                        expected_format,
                        Some(line_number),
                        "invalid end_header",
                    ));
                }
                break (next, line_number + 1);
            }
            _ => {
                return Err(invalid(
                    expected_format,
                    Some(line_number),
                    format!("unknown PLY header directive {keyword:?}"),
                ));
            }
        }
    };
    let mut descriptor_bytes = 0_usize;
    add_vec_bytes::<PlyElement<'_>>(&mut descriptor_bytes, element_count, limits)?;
    add_vec_bytes::<PlyProperty<'_>>(&mut descriptor_bytes, property_count, limits)?;
    let mut elements = vec_with_capacity::<PlyElement<'_>>(element_count, "PLY elements")?;
    let mut properties = vec_with_capacity::<PlyProperty<'_>>(property_count, "PLY properties")?;
    let mut lines = PlyHeaderLines::new(bytes, limits, expected_format);
    lines.next()?;
    let mut current_element = None;
    loop {
        let (line, line_number, _) = lines.next()?.expect("preflight found end_header");
        let mut fields = line.split_whitespace();
        match fields.next().expect("preflight rejected blank line") {
            "format" | "comment" | "obj_info" => {}
            "element" => {
                let name = fields.next().expect("preflight validated name");
                let count = fields
                    .next()
                    .expect("preflight validated count")
                    .parse::<usize>()
                    .expect("preflight parsed count");
                let index = elements.len();
                elements.push(PlyElement {
                    name,
                    count,
                    property_start: properties.len(),
                    property_count: 0,
                });
                current_element = Some(index);
            }
            "property" => {
                let first = fields.next().unwrap_or_default();
                check_ply_header_token(first, limits)?;
                let (kind, name) = if first == "list" {
                    let count_name = fields.next().unwrap_or_default();
                    let item_name = fields.next().unwrap_or_default();
                    let name = fields.next().unwrap_or_default();
                    for token in [count_name, item_name, name] {
                        check_ply_header_token(token, limits)?;
                    }
                    if name.is_empty() || fields.next().is_some() {
                        return Err(invalid(
                            expected_format,
                            Some(line_number),
                            "invalid list property",
                        ));
                    }
                    let count = PlyScalarType::parse(count_name).ok_or_else(|| {
                        invalid(
                            expected_format,
                            Some(line_number),
                            "unknown list count type",
                        )
                    })?;
                    let item = PlyScalarType::parse(item_name).ok_or_else(|| {
                        invalid(expected_format, Some(line_number), "unknown list item type")
                    })?;
                    if !count.is_integer() {
                        return Err(invalid(
                            expected_format,
                            Some(line_number),
                            "list count type must be integral",
                        ));
                    }
                    (PlyPropertyKind::List { count, item }, name)
                } else {
                    let name = fields.next().unwrap_or_default();
                    check_ply_header_token(name, limits)?;
                    if name.is_empty() || fields.next().is_some() {
                        return Err(invalid(
                            expected_format,
                            Some(line_number),
                            "invalid scalar property",
                        ));
                    }
                    let scalar = PlyScalarType::parse(first).ok_or_else(|| {
                        invalid(expected_format, Some(line_number), "unknown scalar type")
                    })?;
                    (PlyPropertyKind::Scalar(scalar), name)
                };
                let element = current_element.expect("preflight required an element");
                properties.push(PlyProperty { name, kind });
                elements[element].property_count += 1;
            }
            "end_header" => break,
            _ => unreachable!("preflight validated header directives"),
        }
    }
    let record_limit = limits.max_vertices.saturating_add(limits.max_triangles);
    let mut records = 0_usize;
    for element in &elements {
        records = records
            .checked_add(element.count)
            .ok_or(MeshIoError::ResourceLimit {
                resource: "PLY element records",
                requested: usize::MAX,
                limit: record_limit,
            })?;
        check_resource("PLY element records", records, record_limit)?;
    }
    Ok(PlyHeader {
        elements,
        properties,
        body_offset,
        body_line,
    })
}

#[derive(Clone, Copy, Debug)]
enum PlyValue {
    Signed(i64),
    Unsigned(u64),
    Float(f64),
}

impl PlyValue {
    fn to_f32(self, format: MeshFileFormat, line: Option<usize>) -> MeshIoResult<f32> {
        let value = match self {
            Self::Signed(value) => value as f64,
            Self::Unsigned(value) => value as f64,
            Self::Float(value) => value,
        };
        let narrowed = value as f32;
        if !value.is_finite() || !narrowed.is_finite() {
            return Err(invalid(
                format,
                line,
                "PLY value is non-finite or outside f32 range",
            ));
        }
        Ok(narrowed)
    }

    fn to_usize(self, format: MeshFileFormat, line: Option<usize>) -> MeshIoResult<usize> {
        match self {
            Self::Signed(value) => usize::try_from(value),
            Self::Unsigned(value) => usize::try_from(value),
            Self::Float(_) => {
                return Err(invalid(format, line, "PLY integer value has floating type"));
            }
        }
        .map_err(|_| {
            invalid(
                format,
                line,
                "PLY integer is negative or exceeds address space",
            )
        })
    }

    fn normalized_color(
        self,
        scalar: PlyScalarType,
        format: MeshFileFormat,
        line: Option<usize>,
    ) -> MeshIoResult<f32> {
        match scalar {
            PlyScalarType::F32 | PlyScalarType::F64 => self.to_f32(format, line),
            _ => {
                let value = self.to_usize(format, line)? as f64;
                let maximum = match scalar {
                    PlyScalarType::I8 => i8::MAX as f64,
                    PlyScalarType::U8 => u8::MAX as f64,
                    PlyScalarType::I16 => i16::MAX as f64,
                    PlyScalarType::U16 => u16::MAX as f64,
                    PlyScalarType::I32 => i32::MAX as f64,
                    PlyScalarType::U32 => u32::MAX as f64,
                    PlyScalarType::F32 | PlyScalarType::F64 => unreachable!(),
                };
                if value > maximum {
                    return Err(invalid(
                        format,
                        line,
                        "PLY color is outside its normalized range",
                    ));
                }
                Ok((value / maximum) as f32)
            }
        }
    }
}

struct PlyBodyReader<'a> {
    bytes: &'a [u8],
    cursor: usize,
    line: usize,
    format: MeshFileFormat,
    limits: MeshIoLimits,
}

impl<'a> PlyBodyReader<'a> {
    fn new(
        bytes: &'a [u8],
        body_offset: usize,
        body_line: usize,
        format: MeshFileFormat,
        limits: MeshIoLimits,
    ) -> MeshIoResult<Self> {
        if format == MeshFileFormat::PlyAscii {
            let mut line_bytes = 0_usize;
            for &byte in &bytes[body_offset..] {
                if byte == b'\n' {
                    line_bytes = 0;
                } else {
                    line_bytes = line_bytes
                        .checked_add(1)
                        .ok_or(MeshIoError::ResourceLimit {
                            resource: "bytes in PLY line",
                            requested: usize::MAX,
                            limit: limits.max_line_bytes,
                        })?;
                    if line_bytes > limits.max_line_bytes {
                        return Err(MeshIoError::ResourceLimit {
                            resource: "bytes in PLY line",
                            requested: line_bytes,
                            limit: limits.max_line_bytes,
                        });
                    }
                }
            }
        }
        Ok(Self {
            bytes,
            cursor: body_offset,
            line: body_line,
            format,
            limits,
        })
    }

    fn line(&self) -> Option<usize> {
        (self.format == MeshFileFormat::PlyAscii).then_some(self.line)
    }

    fn next_ascii_token(&mut self) -> MeshIoResult<&'a str> {
        while let Some(&byte) = self.bytes.get(self.cursor) {
            if !byte.is_ascii_whitespace() {
                break;
            }
            if byte == b'\n' {
                self.line += 1;
            }
            self.cursor += 1;
        }
        let start = self.cursor;
        while self
            .bytes
            .get(self.cursor)
            .is_some_and(|byte| !byte.is_ascii_whitespace())
        {
            self.cursor += 1;
        }
        if start == self.cursor {
            return Err(invalid(
                self.format,
                Some(self.line),
                "PLY body is truncated",
            ));
        }
        let raw = &self.bytes[start..self.cursor];
        if raw.len() > self.limits.max_obj_token_bytes {
            return Err(MeshIoError::ResourceLimit {
                resource: "bytes in PLY token",
                requested: raw.len(),
                limit: self.limits.max_obj_token_bytes,
            });
        }
        std::str::from_utf8(raw)
            .map_err(|_| invalid(self.format, Some(self.line), "invalid ASCII PLY token"))
    }

    fn take_binary<const N: usize>(&mut self) -> MeshIoResult<[u8; N]> {
        let end = self
            .cursor
            .checked_add(N)
            .ok_or_else(|| invalid(self.format, None, "PLY binary cursor overflow"))?;
        let slice = self
            .bytes
            .get(self.cursor..end)
            .ok_or_else(|| invalid(self.format, None, "binary PLY body is truncated"))?;
        self.cursor = end;
        Ok(slice.try_into().expect("fixed-length checked slice"))
    }

    fn read(&mut self, scalar: PlyScalarType) -> MeshIoResult<PlyValue> {
        if self.format == MeshFileFormat::PlyAscii {
            let line = self.line;
            let token = self.next_ascii_token()?;
            let parse_error = || {
                invalid(
                    self.format,
                    Some(line),
                    format!("invalid PLY {scalar:?} value"),
                )
            };
            let value = match scalar {
                PlyScalarType::I8 => {
                    PlyValue::Signed(i64::from(token.parse::<i8>().map_err(|_| parse_error())?))
                }
                PlyScalarType::U8 => {
                    PlyValue::Unsigned(u64::from(token.parse::<u8>().map_err(|_| parse_error())?))
                }
                PlyScalarType::I16 => {
                    PlyValue::Signed(i64::from(token.parse::<i16>().map_err(|_| parse_error())?))
                }
                PlyScalarType::U16 => {
                    PlyValue::Unsigned(u64::from(token.parse::<u16>().map_err(|_| parse_error())?))
                }
                PlyScalarType::I32 => {
                    PlyValue::Signed(i64::from(token.parse::<i32>().map_err(|_| parse_error())?))
                }
                PlyScalarType::U32 => {
                    PlyValue::Unsigned(u64::from(token.parse::<u32>().map_err(|_| parse_error())?))
                }
                PlyScalarType::F32 => {
                    PlyValue::Float(f64::from(token.parse::<f32>().map_err(|_| parse_error())?))
                }
                PlyScalarType::F64 => {
                    PlyValue::Float(token.parse::<f64>().map_err(|_| parse_error())?)
                }
            };
            return match value {
                PlyValue::Float(number) if !number.is_finite() => {
                    Err(invalid(self.format, Some(line), "non-finite PLY number"))
                }
                _ => Ok(value),
            };
        }
        let little = self.format == MeshFileFormat::PlyBinaryLittleEndian;
        let value = match scalar {
            PlyScalarType::I8 => {
                PlyValue::Signed(i64::from(i8::from_ne_bytes(self.take_binary()?)))
            }
            PlyScalarType::U8 => {
                PlyValue::Unsigned(u64::from(u8::from_ne_bytes(self.take_binary()?)))
            }
            PlyScalarType::I16 => {
                let bytes = self.take_binary()?;
                PlyValue::Signed(i64::from(if little {
                    i16::from_le_bytes(bytes)
                } else {
                    i16::from_be_bytes(bytes)
                }))
            }
            PlyScalarType::U16 => {
                let bytes = self.take_binary()?;
                PlyValue::Unsigned(u64::from(if little {
                    u16::from_le_bytes(bytes)
                } else {
                    u16::from_be_bytes(bytes)
                }))
            }
            PlyScalarType::I32 => {
                let bytes = self.take_binary()?;
                PlyValue::Signed(i64::from(if little {
                    i32::from_le_bytes(bytes)
                } else {
                    i32::from_be_bytes(bytes)
                }))
            }
            PlyScalarType::U32 => {
                let bytes = self.take_binary()?;
                PlyValue::Unsigned(u64::from(if little {
                    u32::from_le_bytes(bytes)
                } else {
                    u32::from_be_bytes(bytes)
                }))
            }
            PlyScalarType::F32 => {
                let bytes = self.take_binary()?;
                PlyValue::Float(f64::from(if little {
                    f32::from_le_bytes(bytes)
                } else {
                    f32::from_be_bytes(bytes)
                }))
            }
            PlyScalarType::F64 => {
                let bytes = self.take_binary()?;
                PlyValue::Float(if little {
                    f64::from_le_bytes(bytes)
                } else {
                    f64::from_be_bytes(bytes)
                })
            }
        };
        if matches!(value, PlyValue::Float(number) if !number.is_finite()) {
            return Err(invalid(self.format, None, "non-finite PLY number"));
        }
        Ok(value)
    }

    fn read_list_count(&mut self, scalar: PlyScalarType) -> MeshIoResult<usize> {
        let line = self.line();
        let count = self.read(scalar)?.to_usize(self.format, line)?;
        check_resource(
            "vertices in one PLY list",
            count,
            self.limits.max_obj_face_vertices,
        )?;
        Ok(count)
    }

    fn skip_property(&mut self, property: PlyPropertyKind) -> MeshIoResult<()> {
        match property {
            PlyPropertyKind::Scalar(scalar) => {
                self.read(scalar)?;
            }
            PlyPropertyKind::List { count, item } => {
                let count = self.read_list_count(count)?;
                for _ in 0..count {
                    self.read(item)?;
                }
            }
        }
        Ok(())
    }

    fn finish(&mut self, reject_trailing_data: bool) -> MeshIoResult<()> {
        if self.format == MeshFileFormat::PlyAscii {
            while let Some(&byte) = self.bytes.get(self.cursor) {
                if !byte.is_ascii_whitespace() {
                    break;
                }
                self.cursor += 1;
            }
        }
        if reject_trailing_data && self.cursor != self.bytes.len() {
            return Err(invalid(
                self.format,
                self.line(),
                format!("{} trailing PLY bytes", self.bytes.len() - self.cursor),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlyVertexRole {
    X,
    Y,
    Z,
    Nx,
    Ny,
    Nz,
    U,
    V,
    R,
    G,
    B,
    A,
}

fn ply_vertex_role(name: &str) -> Option<PlyVertexRole> {
    match name {
        "x" => Some(PlyVertexRole::X),
        "y" => Some(PlyVertexRole::Y),
        "z" => Some(PlyVertexRole::Z),
        "nx" => Some(PlyVertexRole::Nx),
        "ny" => Some(PlyVertexRole::Ny),
        "nz" => Some(PlyVertexRole::Nz),
        "u" | "s" | "texture_u" | "texture_s" => Some(PlyVertexRole::U),
        "v" | "t" | "texture_v" | "texture_t" => Some(PlyVertexRole::V),
        "red" | "r" => Some(PlyVertexRole::R),
        "green" | "g" => Some(PlyVertexRole::G),
        "blue" | "b" => Some(PlyVertexRole::B),
        "alpha" | "a" => Some(PlyVertexRole::A),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug)]
struct PlyFace {
    corner_start: u32,
    corner_count: u32,
    material: Option<u32>,
    source_line: Option<usize>,
}

fn import_ply(
    bytes: &[u8],
    format: MeshFileFormat,
    options: MeshImportOptions,
) -> MeshIoResult<MeshImport> {
    import_ply_with_corner_growth(bytes, format, options, true)
}

/// `reserve_corners == false` is the previous allocation behaviour, one
/// exact reservation per face, kept for the test that compares the two.
fn import_ply_with_corner_growth(
    bytes: &[u8],
    format: MeshFileFormat,
    options: MeshImportOptions,
    reserve_corners: bool,
) -> MeshIoResult<MeshImport> {
    let header = parse_ply_header(bytes, format, options.limits)?;
    let mut vertex_element = None;
    let mut face_element = None;
    for (index, element) in header.elements.iter().enumerate() {
        match element.name {
            "vertex" => {
                if vertex_element.replace(index).is_some() {
                    return Err(invalid(format, None, "duplicate PLY vertex element"));
                }
                check_resource("vertices", element.count, options.limits.max_vertices)?;
                check_resource(
                    "vertices addressable by u32",
                    element.count,
                    u32::MAX as usize,
                )?;
            }
            "face" => {
                if face_element.replace(index).is_some() {
                    return Err(invalid(format, None, "duplicate PLY face element"));
                }
                check_resource(
                    "PLY source faces",
                    element.count,
                    options.limits.max_triangles,
                )?;
            }
            _ => {}
        }
    }
    let vertex_element =
        vertex_element.ok_or_else(|| invalid(format, None, "missing vertex element"))?;
    let face_element = face_element.ok_or_else(|| invalid(format, None, "missing face element"))?;
    let vertex_count = header.elements[vertex_element].count;
    let source_face_count = header.elements[face_element].count;

    let mut vertex_roles = [None; 12];
    let vertex = header.elements[vertex_element];
    for (offset, property) in header.properties
        [vertex.property_start..vertex.property_start + vertex.property_count]
        .iter()
        .enumerate()
    {
        if let Some(role) = ply_vertex_role(property.name) {
            let PlyPropertyKind::Scalar(scalar) = property.kind else {
                return Err(invalid(
                    format,
                    None,
                    format!("vertex property {:?} must be scalar", property.name),
                ));
            };
            let slot = &mut vertex_roles[role as usize];
            if slot
                .replace((vertex.property_start + offset, scalar))
                .is_some()
            {
                return Err(invalid(
                    format,
                    None,
                    format!("duplicate PLY vertex role {role:?}"),
                ));
            }
        }
    }
    for role in [PlyVertexRole::X, PlyVertexRole::Y, PlyVertexRole::Z] {
        if vertex_roles[role as usize].is_none() {
            return Err(invalid(
                format,
                None,
                format!("missing PLY position property {role:?}"),
            ));
        }
    }
    let normal_count = [PlyVertexRole::Nx, PlyVertexRole::Ny, PlyVertexRole::Nz]
        .iter()
        .filter(|&&role| vertex_roles[role as usize].is_some())
        .count();
    let uv_count = [PlyVertexRole::U, PlyVertexRole::V]
        .iter()
        .filter(|&&role| vertex_roles[role as usize].is_some())
        .count();
    let color_count = [PlyVertexRole::R, PlyVertexRole::G, PlyVertexRole::B]
        .iter()
        .filter(|&&role| vertex_roles[role as usize].is_some())
        .count();
    let alpha_present = vertex_roles[PlyVertexRole::A as usize].is_some();
    let warning_capacity = header
        .properties
        .len()
        .saturating_add(header.elements.len())
        .saturating_add(3);
    check_ply_warning_preflight(&header, warning_capacity, options.limits)?;
    let mut warnings = vec_with_capacity::<MeshIoWarning>(warning_capacity, "PLY warnings")?;
    let preserve_normals = ply_channel_decision(
        normal_count,
        3,
        options.partial_attributes,
        MeshIoWarning::IncompleteNormalsDropped,
        "normals",
        format,
        &mut warnings,
    )?;
    let preserve_uv = ply_channel_decision(
        uv_count,
        2,
        options.partial_attributes,
        MeshIoWarning::IncompleteTexCoordsDropped,
        "texture coordinates",
        format,
        &mut warnings,
    )?;
    let preserve_colors = if color_count == 3 {
        true
    } else if color_count == 0 && !alpha_present {
        false
    } else {
        ply_channel_decision(
            color_count + usize::from(alpha_present),
            3 + usize::from(alpha_present),
            options.partial_attributes,
            MeshIoWarning::IncompleteColorsDropped,
            "colors",
            format,
            &mut warnings,
        )?
    };

    let face = header.elements[face_element];
    let mut face_indices_property = None;
    let mut face_material_property = None;
    for (offset, property) in header.properties
        [face.property_start..face.property_start + face.property_count]
        .iter()
        .enumerate()
    {
        let absolute = face.property_start + offset;
        match property.name {
            "vertex_indices" | "vertex_index" => {
                let PlyPropertyKind::List { count, item } = property.kind else {
                    return Err(invalid(format, None, "face vertex_indices must be a list"));
                };
                if !item.is_integer() {
                    return Err(invalid(
                        format,
                        None,
                        "face vertex indices must be integral",
                    ));
                }
                if face_indices_property
                    .replace((absolute, count, item))
                    .is_some()
                {
                    return Err(invalid(
                        format,
                        None,
                        "duplicate face vertex-index property",
                    ));
                }
            }
            "material_index" | "material_id" => {
                let PlyPropertyKind::Scalar(scalar) = property.kind else {
                    return Err(invalid(
                        format,
                        None,
                        "face material property must be scalar",
                    ));
                };
                if !scalar.is_integer() {
                    return Err(invalid(
                        format,
                        None,
                        "face material property must be integral",
                    ));
                }
                if face_material_property.replace((absolute, scalar)).is_some() {
                    return Err(invalid(format, None, "duplicate face material property"));
                }
            }
            _ => {}
        }
    }
    let face_indices_property = face_indices_property
        .ok_or_else(|| invalid(format, None, "face element lacks vertex_indices list"))?;

    for (element_index, element) in header.elements.iter().enumerate() {
        let properties = &header.properties
            [element.property_start..element.property_start + element.property_count];
        if element_index != vertex_element && element_index != face_element {
            warnings.push(MeshIoWarning::PlyElementIgnored(owned_ply_token(
                element.name,
            )?));
            for property in properties {
                warnings.push(MeshIoWarning::PlyPropertyIgnored {
                    element: owned_ply_token(element.name)?,
                    property: owned_ply_token(property.name)?,
                });
            }
            continue;
        }
        for (offset, property) in properties.iter().enumerate() {
            let absolute = element.property_start + offset;
            let recognized = if element_index == vertex_element {
                ply_vertex_role(property.name).is_some()
            } else {
                absolute == face_indices_property.0
                    || face_material_property.is_some_and(|value| value.0 == absolute)
            };
            if !recognized {
                warnings.push(MeshIoWarning::PlyPropertyIgnored {
                    element: owned_ply_token(element.name)?,
                    property: owned_ply_token(property.name)?,
                });
            }
        }
    }
    check_ply_working_set(
        vertex_count,
        source_face_count,
        0,
        source_face_count,
        preserve_normals,
        preserve_uv,
        preserve_colors,
        face_material_property.is_some(),
        header.elements.len(),
        header.properties.len(),
        warning_capacity,
        &warnings,
        options.limits,
    )?;
    let mut vertices = vec_with_capacity::<[f32; 3]>(vertex_count, "PLY vertices")?;
    let mut normals = preserve_normals
        .then(|| vec_with_capacity::<[f32; 3]>(vertex_count, "PLY normals"))
        .transpose()?;
    let mut tex_coords = preserve_uv
        .then(|| vec_with_capacity::<[f32; 2]>(vertex_count, "PLY texture coordinates"))
        .transpose()?;
    let mut colors = preserve_colors
        .then(|| vec_with_capacity::<[f32; 4]>(vertex_count, "PLY colors"))
        .transpose()?;
    let mut faces = vec_with_capacity::<PlyFace>(source_face_count, "PLY faces")?;
    let mut corners = Vec::<u32>::new();
    // Every face has at least three corners, so a file of triangles needs
    // exactly this many. Reserve them once when the working-set limit admits
    // them, as it admitted `faces` above; otherwise, and for any polygon's
    // extra corners, the vector grows in the face loop.
    let prechecked_triangles = if reserve_corners
        && let Some(minimum_corners) = source_face_count.checked_mul(3)
        && minimum_corners <= u32::MAX as usize
        && check_ply_working_set(
            vertex_count,
            source_face_count,
            minimum_corners,
            source_face_count,
            preserve_normals,
            preserve_uv,
            preserve_colors,
            face_material_property.is_some(),
            header.elements.len(),
            header.properties.len(),
            warning_capacity,
            &warnings,
            options.limits,
        )
        .is_ok()
    {
        // A failure here is not an error: the face loop reserves again.
        let _ = corners.try_reserve_exact(minimum_corners);
        source_face_count
    } else {
        0
    };
    let mut output_triangle_count = 0_usize;
    let mut reader = PlyBodyReader::new(
        bytes,
        header.body_offset,
        header.body_line,
        format,
        options.limits,
    )?;
    for (element_index, element) in header.elements.iter().enumerate() {
        let properties = &header.properties
            [element.property_start..element.property_start + element.property_count];
        for _record in 0..element.count {
            let record_line = reader.line();
            if element_index == vertex_element {
                let mut position = [0.0_f32; 3];
                let mut normal = [0.0_f32; 3];
                let mut uv = [0.0_f32; 2];
                let mut color = [0.0_f32, 0.0, 0.0, 1.0];
                for property in properties {
                    let role = ply_vertex_role(property.name);
                    let PlyPropertyKind::Scalar(scalar) = property.kind else {
                        reader.skip_property(property.kind)?;
                        continue;
                    };
                    let value = reader.read(scalar)?;
                    let line = reader.line();
                    match role {
                        Some(PlyVertexRole::X) => position[0] = value.to_f32(format, line)?,
                        Some(PlyVertexRole::Y) => position[1] = value.to_f32(format, line)?,
                        Some(PlyVertexRole::Z) => position[2] = value.to_f32(format, line)?,
                        Some(PlyVertexRole::Nx) if preserve_normals => {
                            normal[0] = value.to_f32(format, line)?
                        }
                        Some(PlyVertexRole::Ny) if preserve_normals => {
                            normal[1] = value.to_f32(format, line)?
                        }
                        Some(PlyVertexRole::Nz) if preserve_normals => {
                            normal[2] = value.to_f32(format, line)?
                        }
                        Some(PlyVertexRole::U) if preserve_uv => {
                            uv[0] = value.to_f32(format, line)?
                        }
                        Some(PlyVertexRole::V) if preserve_uv => {
                            uv[1] = value.to_f32(format, line)?
                        }
                        Some(PlyVertexRole::R) if preserve_colors => {
                            color[0] = value.normalized_color(scalar, format, line)?
                        }
                        Some(PlyVertexRole::G) if preserve_colors => {
                            color[1] = value.normalized_color(scalar, format, line)?
                        }
                        Some(PlyVertexRole::B) if preserve_colors => {
                            color[2] = value.normalized_color(scalar, format, line)?
                        }
                        Some(PlyVertexRole::A) if preserve_colors => {
                            color[3] = value.normalized_color(scalar, format, line)?
                        }
                        _ => {}
                    }
                }
                vertices.push(position);
                if let Some(values) = normals.as_mut() {
                    values.push(normal);
                }
                if let Some(values) = tex_coords.as_mut() {
                    values.push(uv);
                }
                if let Some(values) = colors.as_mut() {
                    values.push(color);
                }
            } else if element_index == face_element {
                let corner_start = corners.len();
                let mut corner_count = None;
                let mut material = None;
                for (offset, property) in properties.iter().enumerate() {
                    let absolute = element.property_start + offset;
                    if absolute == face_indices_property.0 {
                        let count = reader.read_list_count(face_indices_property.1)?;
                        if count < 3 {
                            return Err(invalid(
                                format,
                                reader.line(),
                                "PLY face has fewer than three vertices",
                            ));
                        }
                        if count > 3 && options.ply_polygons == PlyPolygonPolicy::Reject {
                            return Err(invalid(
                                format,
                                reader.line(),
                                format!("{count}-gon rejected by PLY polygon policy"),
                            ));
                        }
                        let generated = count - 2;
                        output_triangle_count = output_triangle_count
                            .checked_add(generated)
                            .ok_or(MeshIoError::ResourceLimit {
                                resource: "triangles",
                                requested: usize::MAX,
                                limit: options.limits.max_triangles,
                            })?;
                        check_resource(
                            "triangles",
                            output_triangle_count,
                            options.limits.max_triangles,
                        )?;
                        let next_corner_count =
                            corners
                                .len()
                                .checked_add(count)
                                .ok_or(MeshIoError::ResourceLimit {
                                    resource: "PLY face corners",
                                    requested: usize::MAX,
                                    limit: u32::MAX as usize,
                                })?;
                        check_resource(
                            "PLY face corners addressable by u32",
                            next_corner_count,
                            u32::MAX as usize,
                        )?;
                        // Each accepted n-gon adds n corners and n - 2 triangles.
                        // At most source_face_count faces can have been read, so
                        // this triangle budget also covers the 3 * face count
                        // corner budget checked before the body.
                        if output_triangle_count > prechecked_triangles {
                            check_ply_working_set(
                                vertex_count,
                                source_face_count,
                                next_corner_count,
                                output_triangle_count,
                                preserve_normals,
                                preserve_uv,
                                preserve_colors,
                                face_material_property.is_some(),
                                header.elements.len(),
                                header.properties.len(),
                                warning_capacity,
                                &warnings,
                                options.limits,
                            )?;
                        }
                        if next_corner_count > corners.capacity() {
                            // Reserving exactly one face at a time moved the
                            // whole vector again and again. Double instead
                            // while the working-set limit admits the doubled
                            // capacity; otherwise reserve this face exactly,
                            // as before.
                            let doubled = corners
                                .capacity()
                                .saturating_mul(2)
                                .min(u32::MAX as usize);
                            let grown = reserve_corners
                                && doubled > next_corner_count
                                && check_ply_working_set(
                                    vertex_count,
                                    source_face_count,
                                    doubled,
                                    output_triangle_count,
                                    preserve_normals,
                                    preserve_uv,
                                    preserve_colors,
                                    face_material_property.is_some(),
                                    header.elements.len(),
                                    header.properties.len(),
                                    warning_capacity,
                                    &warnings,
                                    options.limits,
                                )
                                .is_ok()
                                && corners
                                    .try_reserve_exact(doubled - corners.len())
                                    .is_ok();
                            if !grown {
                                corners.try_reserve_exact(count).map_err(|_| {
                                    MeshIoError::AllocationFailed {
                                        resource: "PLY face corners",
                                        requested_bytes: count.saturating_mul(size_of::<u32>()),
                                    }
                                })?;
                            }
                        }
                        for _ in 0..count {
                            let index = reader
                                .read(face_indices_property.2)?
                                .to_usize(format, reader.line())?;
                            if index >= vertex_count {
                                return Err(invalid(
                                    format,
                                    reader.line(),
                                    format!(
                                        "PLY vertex index {index} is out of range for {vertex_count} vertices"
                                    ),
                                ));
                            }
                            corners.push(index as u32);
                        }
                        corner_count = Some(count);
                    } else if face_material_property.is_some_and(|value| value.0 == absolute) {
                        let scalar = face_material_property.expect("matched material property").1;
                        let value = reader.read(scalar)?.to_usize(format, reader.line())?;
                        material = Some(u32::try_from(value).map_err(|_| {
                            invalid(format, reader.line(), "PLY material ID exceeds u32")
                        })?);
                    } else {
                        reader.skip_property(property.kind)?;
                    }
                }
                let corner_count = corner_count.expect("validated face index property exists");
                faces.push(PlyFace {
                    corner_start: corner_start as u32,
                    corner_count: corner_count as u32,
                    material,
                    source_line: record_line,
                });
            } else {
                for property in properties {
                    reader.skip_property(property.kind)?;
                }
            }
        }
    }
    reader.finish(options.reject_trailing_data)?;
    if vertices.len() != vertex_count || faces.len() != source_face_count {
        return Err(invalid(
            format,
            None,
            "PLY element counts did not match body",
        ));
    }
    // The report keeps this vector: give back what doubling left unused.
    if corners.capacity() > corners.len() {
        corners.shrink_to_fit();
    }
    let mut triangles = vec_with_capacity::<[u32; 3]>(output_triangle_count, "PLY triangles")?;
    let mut triangle_sources =
        vec_with_capacity::<TriangleProvenance>(output_triangle_count, "PLY triangle provenance")?;
    let mut triangle_materials = face_material_property
        .is_some()
        .then(|| vec_with_capacity::<u32>(output_triangle_count, "PLY triangle materials"))
        .transpose()?;
    let mut polygon_work = 0_usize;
    let mut points = vec_with_capacity::<[f32; 3]>(
        options.limits.max_obj_face_vertices.min(corners.len()),
        "PLY polygon points",
    )?;
    for (source_face, face) in faces.iter().enumerate() {
        let start = face.corner_start as usize;
        let end = start + face.corner_count as usize;
        let indices = &corners[start..end];
        if indices.len() == 3 {
            triangles.push([indices[0], indices[1], indices[2]]);
            triangle_sources.push(TriangleProvenance {
                source_face: source_face as u64,
                triangle_in_source_face: 0,
            });
            if let Some(materials) = triangle_materials.as_mut() {
                materials.push(face.material.expect("material schema supplies each record"));
            }
            continue;
        }
        points.clear();
        points.extend(indices.iter().map(|&index| vertices[index as usize]));
        let local = triangulate_polygon(
            &points,
            match options.ply_polygons {
                PlyPolygonPolicy::Reject => PolygonPolicy::Reject,
                PlyPolygonPolicy::Fan => PolygonPolicy::Fan,
                PlyPolygonPolicy::EarClip => PolygonPolicy::EarClip,
            },
            format,
            face.source_line,
            &mut polygon_work,
            options.limits,
            "PLY polygon triangulation operations",
            "PLY",
        )?;
        for (triangle_in_face, [a, b, c]) in local.into_iter().enumerate() {
            triangles.push([indices[a], indices[b], indices[c]]);
            triangle_sources.push(TriangleProvenance {
                source_face: source_face as u64,
                triangle_in_source_face: u32::try_from(triangle_in_face).map_err(|_| {
                    MeshIoError::ResourceLimit {
                        resource: "triangles from one PLY face",
                        requested: triangle_in_face,
                        limit: u32::MAX as usize,
                    }
                })?,
            });
            if let Some(materials) = triangle_materials.as_mut() {
                materials.push(face.material.expect("material schema supplies each record"));
            }
        }
    }
    let mut first_corners =
        vec_with_capacity::<Option<u64>>(vertex_count, "PLY first-corner provenance")?;
    first_corners.resize(vertex_count, None);
    for (corner, &vertex) in corners.iter().enumerate() {
        first_corners[vertex as usize].get_or_insert(corner as u64);
    }
    let mut vertex_sources =
        vec_with_capacity::<VertexProvenance>(vertex_count, "PLY vertex provenance")?;
    vertex_sources.extend((0..vertex_count).map(|index| VertexProvenance {
        source_position: index as u64,
        source_tex_coord: preserve_uv.then_some(index as u64),
        source_normal: preserve_normals.then_some(index as u64),
        first_source_corner: first_corners[index],
    }));
    let mesh = Mesh::new_with_attributes(
        vertices,
        triangles,
        MeshAttributes {
            normals,
            tangents: None,
            tex_coords_0: tex_coords,
            colors_0: colors,
        },
        triangle_materials,
    )
    .map_err(|error| MeshIoError::MeshConstruction(error.to_string()))?;
    drop(faces);
    drop(first_corners);
    drop(header);
    finish_import(
        mesh,
        format,
        bytes.len(),
        vertex_count,
        source_face_count,
        corners,
        vertex_sources,
        triangle_sources,
        Vec::new(),
        None,
        warnings,
        options.limits,
    )
}

fn ply_channel_decision(
    present: usize,
    expected: usize,
    policy: PartialAttributePolicy,
    warning: MeshIoWarning,
    channel: &str,
    format: MeshFileFormat,
    warnings: &mut Vec<MeshIoWarning>,
) -> MeshIoResult<bool> {
    if present == 0 {
        return Ok(false);
    }
    if present == expected {
        return Ok(true);
    }
    match policy {
        PartialAttributePolicy::Reject => Err(invalid(
            format,
            None,
            format!("PLY has incomplete {channel} properties ({present}/{expected})"),
        )),
        PartialAttributePolicy::DropIncomplete => {
            warnings.push(warning);
            Ok(false)
        }
    }
}

fn owned_ply_token(token: &str) -> MeshIoResult<String> {
    let mut owned = string_with_capacity(token.len(), "PLY report token")?;
    owned.push_str(token);
    Ok(owned)
}

fn check_ply_warning_preflight(
    header: &PlyHeader<'_>,
    warning_capacity: usize,
    limits: MeshIoLimits,
) -> MeshIoResult<()> {
    let mut total = 0_usize;
    add_vec_bytes::<PlyElement<'_>>(&mut total, header.elements.len(), limits)?;
    add_vec_bytes::<PlyProperty<'_>>(&mut total, header.properties.len(), limits)?;
    add_vec_bytes::<MeshIoWarning>(&mut total, warning_capacity, limits)?;
    // Conservative: assume every element name and every (element, property)
    // pair is copied into the report. Recognized descriptors use less.
    for element in &header.elements {
        checked_add_bytes(&mut total, element.name.len(), limits)?;
        for property in &header.properties
            [element.property_start..element.property_start + element.property_count]
        {
            let pair = element.name.len().checked_add(property.name.len()).ok_or(
                MeshIoError::ResourceLimit {
                    resource: "working bytes",
                    requested: usize::MAX,
                    limit: limits.max_working_bytes,
                },
            )?;
            checked_add_bytes(&mut total, pair, limits)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn check_ply_working_set(
    vertices: usize,
    source_faces: usize,
    corners: usize,
    triangles: usize,
    normals: bool,
    tex_coords: bool,
    colors: bool,
    materials: bool,
    elements: usize,
    properties: usize,
    warning_capacity: usize,
    warnings: &[MeshIoWarning],
    limits: MeshIoLimits,
) -> MeshIoResult<()> {
    let mut total = 0_usize;
    add_vec_bytes::<PlyElement<'_>>(&mut total, elements, limits)?;
    add_vec_bytes::<PlyProperty<'_>>(&mut total, properties, limits)?;
    add_vec_bytes::<[f32; 3]>(&mut total, vertices, limits)?;
    if normals {
        add_vec_bytes::<[f32; 3]>(&mut total, vertices, limits)?;
    }
    if tex_coords {
        add_vec_bytes::<[f32; 2]>(&mut total, vertices, limits)?;
    }
    if colors {
        add_vec_bytes::<[f32; 4]>(&mut total, vertices, limits)?;
    }
    add_vec_bytes::<PlyFace>(&mut total, source_faces, limits)?;
    add_vec_bytes::<u32>(&mut total, corners, limits)?;
    add_vec_bytes::<[u32; 3]>(&mut total, triangles, limits)?;
    if materials {
        add_vec_bytes::<u32>(&mut total, triangles, limits)?;
    }
    add_vec_bytes::<VertexProvenance>(&mut total, vertices, limits)?;
    add_vec_bytes::<TriangleProvenance>(&mut total, triangles, limits)?;
    add_vec_bytes::<Option<u64>>(&mut total, vertices, limits)?;
    add_vec_bytes::<TopologyEdgeEvent>(&mut total, triangles.saturating_mul(3), limits)?;
    add_vec_bytes::<u8>(&mut total, vertices, limits)?;
    add_vec_bytes::<MeshIoWarning>(&mut total, warning_capacity, limits)?;
    let warning_strings = warnings
        .iter()
        .try_fold(0_usize, |sum, warning| {
            let bytes = match warning {
                MeshIoWarning::PlyElementIgnored(name) => name.len(),
                MeshIoWarning::PlyPropertyIgnored { element, property } => {
                    element.len().checked_add(property.len())?
                }
                MeshIoWarning::ObjStatementIgnored(name) => name.len(),
                _ => 0,
            };
            sum.checked_add(bytes)
        })
        .ok_or(MeshIoError::ResourceLimit {
            resource: "working bytes",
            requested: usize::MAX,
            limit: limits.max_working_bytes,
        })?;
    checked_add_bytes(&mut total, warning_strings, limits)?;
    let scratch = limits.max_obj_face_vertices.min(corners);
    add_vec_bytes::<[f32; 3]>(&mut total, scratch, limits)?;
    add_vec_bytes::<[f64; 2]>(&mut total, scratch, limits)?;
    add_vec_bytes::<usize>(&mut total, scratch, limits)?;
    add_vec_bytes::<[usize; 3]>(&mut total, scratch.saturating_sub(2), limits)
}

#[cfg(feature = "gpu-core")]
pub(crate) fn position_binary_ply_layout(
    mesh: &Mesh, options: MeshExportOptions,
) -> MeshIoResult<Option<(Vec<u8>, usize)>> {
    check_mesh_export_limits(mesh, options.limits)?;
    if AttributeChannels::from_mesh(mesh) != AttributeChannels::default() {
        return Ok(None);
    }
    let header = ply_header(mesh, MeshFileFormat::PlyBinaryLittleEndian, options.limits)?.into_bytes();
    let size = binary_ply_size(mesh, header.len(), options.limits)?;
    Ok(Some((header, size)))
}

fn ply_header(mesh: &Mesh, format: MeshFileFormat, limits: MeshIoLimits) -> MeshIoResult<BoundedTextOutput> {
    let attributes = mesh.attributes();
    let encoding = match format {
        MeshFileFormat::PlyAscii => "ascii",
        MeshFileFormat::PlyBinaryLittleEndian => "binary_little_endian",
        MeshFileFormat::PlyBinaryBigEndian => "binary_big_endian",
        _ => return Err(invalid(format, None, "requested format is not PLY")),
    };
    let mut header = BoundedTextOutput::new(limits);
    header.push_arguments(format_args!(
        "ply\nformat {encoding} 1.0\ncomment BoolCompute deterministic PLY\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\n",
        mesh.vertex_count()
    ))?;
    if attributes.normals.is_some() {
        header.push_str("property float nx\nproperty float ny\nproperty float nz\n")?;
    }
    if attributes.tex_coords_0.is_some() {
        header.push_str("property float texture_u\nproperty float texture_v\n")?;
    }
    if attributes.colors_0.is_some() {
        header.push_str(
            "property float red\nproperty float green\nproperty float blue\nproperty float alpha\n",
        )?;
    }
    header.push_arguments(format_args!(
        "element face {}\nproperty list uchar uint vertex_indices\n",
        mesh.triangle_count()
    ))?;
    if mesh.triangle_materials().is_some() {
        header.push_str("property uint material_index\n")?;
    }
    header.push_str("end_header\n")?;
    Ok(header)
}

fn binary_ply_size(mesh: &Mesh, header_len: usize, limits: MeshIoLimits) -> MeshIoResult<usize> {
    let attributes = mesh.attributes();
    let vertex_stride = 12_usize
        .checked_add(usize::from(attributes.normals.is_some()) * 12)
        .and_then(|stride| stride.checked_add(usize::from(attributes.tex_coords_0.is_some()) * 8))
        .and_then(|stride| stride.checked_add(usize::from(attributes.colors_0.is_some()) * 16))
        .ok_or(MeshIoError::OutputTooLarge {
            bytes: usize::MAX,
            limit: limits.max_output_bytes,
        })?;
    let face_stride = 13_usize
        .checked_add(usize::from(mesh.triangle_materials().is_some()) * 4)
        .ok_or(MeshIoError::OutputTooLarge {
            bytes: usize::MAX,
            limit: limits.max_output_bytes,
        })?;
    let output_size = mesh
        .vertex_count()
        .checked_mul(vertex_stride)
        .and_then(|bytes| {
            mesh.triangle_count()
                .checked_mul(face_stride)
                .and_then(|faces| bytes.checked_add(faces))
        })
        .and_then(|body| body.checked_add(header_len))
        .ok_or(MeshIoError::OutputTooLarge {
            bytes: usize::MAX,
            limit: limits.max_output_bytes,
        })?;
    if output_size > limits.max_output_bytes {
        return Err(MeshIoError::OutputTooLarge {
            bytes: output_size,
            limit: limits.max_output_bytes,
        });
    }
    check_working_bytes(output_size, limits)?;
    Ok(output_size)
}

fn export_ply(mesh: &Mesh, format: MeshFileFormat, limits: MeshIoLimits) -> MeshIoResult<Vec<u8>> {
    let attributes = mesh.attributes();
    let mut header = ply_header(mesh, format, limits)?;
    if format == MeshFileFormat::PlyAscii {
        for index in 0..mesh.vertex_count() {
            let [x, y, z] = mesh.vertices()[index];
            header.push_arguments(format_args!("{x} {y} {z}"))?;
            if let Some(normals) = &attributes.normals {
                let [nx, ny, nz] = normals[index];
                header.push_arguments(format_args!(" {nx} {ny} {nz}"))?;
            }
            if let Some(tex_coords) = &attributes.tex_coords_0 {
                let [u, v] = tex_coords[index];
                header.push_arguments(format_args!(" {u} {v}"))?;
            }
            if let Some(colors) = &attributes.colors_0 {
                let [r, g, b, a] = colors[index];
                header.push_arguments(format_args!(" {r} {g} {b} {a}"))?;
            }
            header.push_str("\n")?;
        }
        for (index, &[a, b, c]) in mesh.triangles().iter().enumerate() {
            header.push_arguments(format_args!("3 {a} {b} {c}"))?;
            if let Some(materials) = mesh.triangle_materials() {
                header.push_arguments(format_args!(" {}", materials[index]))?;
            }
            header.push_str("\n")?;
        }
        return Ok(header.into_bytes());
    }
    let mut output = header.into_bytes();
    let output_size = binary_ply_size(mesh, output.len(), limits)?;
    output
        .try_reserve_exact(output_size - output.len())
        .map_err(|_| MeshIoError::AllocationFailed {
            resource: "binary PLY output",
            requested_bytes: output_size,
        })?;
    let little = format == MeshFileFormat::PlyBinaryLittleEndian;
    for index in 0..mesh.vertex_count() {
        for value in mesh.vertices()[index] {
            append_ply_f32(&mut output, value, little);
        }
        if let Some(normals) = &attributes.normals {
            for value in normals[index] {
                append_ply_f32(&mut output, value, little);
            }
        }
        if let Some(tex_coords) = &attributes.tex_coords_0 {
            for value in tex_coords[index] {
                append_ply_f32(&mut output, value, little);
            }
        }
        if let Some(colors) = &attributes.colors_0 {
            for value in colors[index] {
                append_ply_f32(&mut output, value, little);
            }
        }
    }
    for (index, triangle) in mesh.triangles().iter().enumerate() {
        output.push(3);
        for &value in triangle {
            append_ply_u32(&mut output, value, little);
        }
        if let Some(materials) = mesh.triangle_materials() {
            append_ply_u32(&mut output, materials[index], little);
        }
    }
    debug_assert_eq!(output.len(), output_size);
    Ok(output)
}

fn append_ply_f32(output: &mut Vec<u8>, value: f32, little: bool) {
    let bytes = if little {
        value.to_le_bytes()
    } else {
        value.to_be_bytes()
    };
    output.extend_from_slice(&bytes);
}

fn append_ply_u32(output: &mut Vec<u8>, value: u32, little: bool) {
    let bytes = if little {
        value.to_le_bytes()
    } else {
        value.to_be_bytes()
    };
    output.extend_from_slice(&bytes);
}

/// Imports a mesh while retaining non-manifold and open triangle incidence.
/// Fully aligned OBJ position/UV/normal streams retain even unreferenced source
/// vertices. General split-index OBJ has no unambiguous vertex tuple for an
/// unreferenced stream entry, so only tuples named by face corners are emitted.
pub fn import_mesh(
    bytes: &[u8],
    format: Option<MeshFileFormat>,
    options: MeshImportOptions,
) -> MeshIoResult<MeshImport> {
    check_input_size(bytes, options.limits)?;
    let format = match format {
        Some(format) => format,
        None => detect_mesh_format_for_import(bytes, options.reject_trailing_data)?,
    };
    match format {
        MeshFileFormat::Obj => import_obj(bytes, options),
        MeshFileFormat::PlyAscii
        | MeshFileFormat::PlyBinaryLittleEndian
        | MeshFileFormat::PlyBinaryBigEndian => import_ply(bytes, format, options),
        MeshFileFormat::StlAscii => import_stl_ascii(bytes, options),
        MeshFileFormat::StlBinary => import_stl_binary(bytes, options),
        MeshFileFormat::CraterBinary => import_boolcompute_binary(bytes, options),
    }
}

/// Exports deterministically. [`MeshFileFormat::CraterBinary`] is the only
/// representation that preserves every Crater channel without loss.
pub fn export_mesh(
    mesh: &Mesh,
    format: MeshFileFormat,
    options: MeshExportOptions,
) -> MeshIoResult<MeshExport> {
    check_mesh_export_limits(mesh, options.limits)?;
    let input_channels = AttributeChannels::from_mesh(mesh);
    let (bytes, preserved_channels) = match format {
        MeshFileFormat::Obj => (
            export_obj(mesh, options.limits)?,
            AttributeChannels {
                normals: input_channels.normals,
                tangents: false,
                tex_coords_0: input_channels.tex_coords_0,
                colors_0: input_channels.colors_0,
                triangle_materials: input_channels.triangle_materials,
            },
        ),
        MeshFileFormat::PlyAscii
        | MeshFileFormat::PlyBinaryLittleEndian
        | MeshFileFormat::PlyBinaryBigEndian => (
            export_ply(mesh, format, options.limits)?,
            AttributeChannels {
                normals: input_channels.normals,
                tangents: false,
                tex_coords_0: input_channels.tex_coords_0,
                colors_0: input_channels.colors_0,
                triangle_materials: input_channels.triangle_materials,
            },
        ),
        MeshFileFormat::StlAscii => (
            export_stl_ascii(mesh, options.limits)?,
            AttributeChannels::default(),
        ),
        MeshFileFormat::StlBinary => (
            export_stl_binary(mesh, options.limits)?,
            AttributeChannels::default(),
        ),
        MeshFileFormat::CraterBinary => (
            export_boolcompute_binary(mesh, options.limits)?,
            input_channels,
        ),
    };
    let report = MeshExportReport {
        format,
        output_bytes: bytes.len(),
        vertex_count: mesh.vertex_count(),
        triangle_count: mesh.triangle_count(),
        preserved_channels,
        dropped_channels: input_channels.difference(preserved_channels),
    };
    Ok(MeshExport { bytes, report })
}

fn check_input_size(bytes: &[u8], limits: MeshIoLimits) -> MeshIoResult<()> {
    if bytes.len() > limits.max_input_bytes {
        return Err(MeshIoError::InputTooLarge {
            bytes: bytes.len(),
            limit: limits.max_input_bytes,
        });
    }
    Ok(())
}

fn check_mesh_export_limits(mesh: &Mesh, limits: MeshIoLimits) -> MeshIoResult<()> {
    check_resource("vertices", mesh.vertex_count(), limits.max_vertices)?;
    check_resource("triangles", mesh.triangle_count(), limits.max_triangles)
}

fn check_working_bytes(requested: usize, limits: MeshIoLimits) -> MeshIoResult<()> {
    check_resource("working bytes", requested, limits.max_working_bytes)
}

fn checked_mul_size<T>(count: usize) -> MeshIoResult<usize> {
    count
        .checked_mul(size_of::<T>())
        .ok_or(MeshIoError::ResourceLimit {
            resource: "working bytes",
            requested: usize::MAX,
            limit: usize::MAX,
        })
}

fn checked_add_bytes(total: &mut usize, bytes: usize, limits: MeshIoLimits) -> MeshIoResult<()> {
    *total = total.checked_add(bytes).ok_or(MeshIoError::ResourceLimit {
        resource: "working bytes",
        requested: usize::MAX,
        limit: limits.max_working_bytes,
    })?;
    check_working_bytes(*total, limits)
}

fn add_vec_bytes<T>(total: &mut usize, count: usize, limits: MeshIoLimits) -> MeshIoResult<()> {
    checked_add_bytes(total, checked_mul_size::<T>(count)?, limits)
}

fn vec_with_capacity<T>(count: usize, resource: &'static str) -> MeshIoResult<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| MeshIoError::AllocationFailed {
            resource,
            requested_bytes: count.saturating_mul(size_of::<T>()),
        })?;
    Ok(values)
}

fn hash_map_with_capacity<K: Eq + Hash, V>(
    count: usize,
    resource: &'static str,
) -> MeshIoResult<HashMap<K, V>> {
    let mut values = HashMap::new();
    values
        .try_reserve(count)
        .map_err(|_| MeshIoError::AllocationFailed {
            resource,
            // Hash-table control bytes and load-factor slack are implementation
            // details. Two payload slots per entry is a conservative estimate.
            requested_bytes: count.saturating_mul(size_of::<(K, V)>()).saturating_mul(2),
        })?;
    Ok(values)
}

fn hash_set_with_capacity<T: Eq + Hash>(
    count: usize,
    resource: &'static str,
) -> MeshIoResult<HashSet<T>> {
    let mut values = HashSet::new();
    values
        .try_reserve(count)
        .map_err(|_| MeshIoError::AllocationFailed {
            resource,
            requested_bytes: count.saturating_mul(size_of::<T>()).saturating_mul(2),
        })?;
    Ok(values)
}

fn string_with_capacity(count: usize, resource: &'static str) -> MeshIoResult<String> {
    let mut value = String::new();
    value
        .try_reserve_exact(count)
        .map_err(|_| MeshIoError::AllocationFailed {
            resource,
            requested_bytes: count,
        })?;
    Ok(value)
}

fn check_resource(resource: &'static str, requested: usize, limit: usize) -> MeshIoResult<()> {
    if requested > limit {
        return Err(MeshIoError::ResourceLimit {
            resource,
            requested,
            limit,
        });
    }
    Ok(())
}

pub(super) fn checked_obj_triangle_provenance(index: usize) -> MeshIoResult<u32> {
    u32::try_from(index).map_err(|_| MeshIoError::ResourceLimit {
        resource: "OBJ per-face triangle provenance indices addressable by u32",
        requested: index,
        limit: u32::MAX as usize,
    })
}

/// OBJ is one-based and can therefore spell the largest valid u32 vertex index
/// as 4294967296. Keep the addition in the wider output domain.
pub(super) fn checked_obj_one_based_index(index: u32) -> MeshIoResult<u64> {
    u64::from(index)
        .checked_add(1)
        .ok_or(MeshIoError::OutputTooLarge {
            bytes: usize::MAX,
            limit: usize::MAX,
        })
}

fn invalid(
    format: MeshFileFormat,
    line: Option<usize>,
    message: impl Into<Cow<'static, str>>,
) -> MeshIoError {
    MeshIoError::InvalidData {
        format,
        line,
        message: message.into(),
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq, PartialOrd, Ord)]
struct ObjVertexKey {
    position: usize,
    tex_coord: Option<usize>,
    normal: Option<usize>,
}

#[derive(Clone, Copy)]
struct ObjRef {
    key: ObjVertexKey,
    source_corner: u64,
}

#[derive(Clone, Copy, Default)]
struct ObjPreflight {
    positions: usize,
    tex_coords: usize,
    normals: usize,
    face_corners: usize,
    max_face_corners: usize,
    triangles: usize,
    usemtl_statements: usize,
    other_statements: usize,
}

fn check_obj_token(token: &str, limits: MeshIoLimits) -> MeshIoResult<()> {
    check_resource(
        "bytes in one OBJ token",
        token.len(),
        limits.max_obj_token_bytes,
    )
}

fn preflight_obj(text: &str, limits: MeshIoLimits) -> MeshIoResult<ObjPreflight> {
    let mut counts = ObjPreflight::default();
    for (line_index, raw_line) in text.lines().enumerate() {
        let line_number = line_index + 1;
        check_resource("bytes in one line", raw_line.len(), limits.max_line_bytes)?;
        let line = raw_line
            .split_once('#')
            .map_or(raw_line, |(prefix, _)| prefix)
            .trim();
        if line.is_empty() {
            continue;
        }
        let mut fields = line.split_whitespace();
        let keyword = fields.next().expect("nonempty line");
        check_obj_token(keyword, limits)?;
        match keyword {
            "v" => {
                for token in fields {
                    check_obj_token(token, limits)?;
                }
                counts.positions = counts.positions.saturating_add(1);
                check_resource("OBJ positions", counts.positions, limits.max_vertices)?;
            }
            "vt" => {
                for token in fields {
                    check_obj_token(token, limits)?;
                }
                counts.tex_coords = counts.tex_coords.saturating_add(1);
                check_resource(
                    "OBJ texture coordinates",
                    counts.tex_coords,
                    limits.max_vertices,
                )?;
            }
            "vn" => {
                for token in fields {
                    check_obj_token(token, limits)?;
                }
                counts.normals = counts.normals.saturating_add(1);
                check_resource("OBJ normals", counts.normals, limits.max_vertices)?;
            }
            "f" => {
                let mut corners = 0_usize;
                for token in fields {
                    check_obj_token(token, limits)?;
                    corners = corners.saturating_add(1);
                    check_resource(
                        "vertices in one OBJ face",
                        corners,
                        limits.max_obj_face_vertices,
                    )?;
                }
                if corners < 3 {
                    return Err(invalid(
                        MeshFileFormat::Obj,
                        Some(line_number),
                        "face needs at least 3 vertices",
                    ));
                }
                // `triangle_in_source_face` stores a zero-based u32. Check the
                // largest generated index during allocation-free preflight,
                // even when callers raise every other limit.
                checked_obj_triangle_provenance(corners - 3)?;
                counts.max_face_corners = counts.max_face_corners.max(corners);
                counts.face_corners =
                    counts
                        .face_corners
                        .checked_add(corners)
                        .ok_or(MeshIoError::ResourceLimit {
                            resource: "OBJ face corners",
                            requested: usize::MAX,
                            limit: limits.max_vertices,
                        })?;
                counts.triangles = counts.triangles.checked_add(corners - 2).ok_or(
                    MeshIoError::ResourceLimit {
                        resource: "triangles",
                        requested: usize::MAX,
                        limit: limits.max_triangles,
                    },
                )?;
                check_resource("triangles", counts.triangles, limits.max_triangles)?;
            }
            "usemtl" => {
                let mut has_name = false;
                for token in fields {
                    check_obj_token(token, limits)?;
                    has_name = true;
                }
                if !has_name {
                    return Err(invalid(
                        MeshFileFormat::Obj,
                        Some(line_number),
                        "usemtl needs a name",
                    ));
                }
                counts.usemtl_statements = counts.usemtl_statements.saturating_add(1);
            }
            _ => counts.other_statements = counts.other_statements.saturating_add(1),
        }
    }
    Ok(counts)
}

fn obj_output_vertex_capacity(counts: ObjPreflight, limits: MeshIoLimits) -> MeshIoResult<usize> {
    // General split-index OBJ can create one tuple per face corner. Fully
    // aligned streams additionally retain source positions that no face uses.
    Ok(counts
        .face_corners
        .checked_add(counts.positions)
        .ok_or(MeshIoError::ResourceLimit {
            resource: "OBJ output vertex capacity",
            requested: usize::MAX,
            limit: limits.max_vertices,
        })?
        .min(limits.max_vertices))
}

fn check_obj_working_set(
    input_bytes: usize,
    counts: ObjPreflight,
    limits: MeshIoLimits,
) -> MeshIoResult<()> {
    let mut total = 0_usize;
    let output_vertices = obj_output_vertex_capacity(counts, limits)?;
    add_vec_bytes::<[f32; 3]>(&mut total, counts.positions, limits)?;
    add_vec_bytes::<Option<[f32; 4]>>(&mut total, counts.positions, limits)?;
    add_vec_bytes::<[f32; 2]>(&mut total, counts.tex_coords, limits)?;
    add_vec_bytes::<[f32; 3]>(&mut total, counts.normals, limits)?;

    // Worst case: every face corner names a different OBJ tuple. Include both
    // the live arrays and the temporary canonicalized copies.
    for _ in 0..2 {
        add_vec_bytes::<[f32; 3]>(&mut total, output_vertices, limits)?;
        add_vec_bytes::<Option<[f32; 3]>>(&mut total, output_vertices, limits)?;
        add_vec_bytes::<Option<[f32; 2]>>(&mut total, output_vertices, limits)?;
        add_vec_bytes::<Option<[f32; 4]>>(&mut total, output_vertices, limits)?;
        add_vec_bytes::<VertexProvenance>(&mut total, output_vertices, limits)?;
    }
    // Hash-table payload plus load-factor/control slack.
    checked_add_bytes(
        &mut total,
        checked_mul_size::<(ObjVertexKey, u32)>(output_vertices)?.saturating_mul(2),
        limits,
    )?;
    add_vec_bytes::<u32>(&mut total, counts.face_corners, limits)?;
    add_vec_bytes::<(ObjVertexKey, u32)>(&mut total, output_vertices, limits)?;
    add_vec_bytes::<u32>(&mut total, output_vertices.saturating_mul(2), limits)?;

    add_vec_bytes::<[u32; 3]>(&mut total, counts.triangles, limits)?;
    add_vec_bytes::<Option<u32>>(&mut total, counts.triangles, limits)?;
    add_vec_bytes::<u32>(&mut total, counts.triangles, limits)?;
    add_vec_bytes::<TriangleProvenance>(&mut total, counts.triangles, limits)?;

    // Names and ignored keywords are disjoint slices of the input after they
    // become owned strings; table slack is charged separately.
    checked_add_bytes(&mut total, input_bytes, limits)?;
    let named_statements = counts
        .usemtl_statements
        .saturating_add(counts.other_statements);
    checked_add_bytes(
        &mut total,
        checked_mul_size::<(String, u32)>(named_statements)?.saturating_mul(2),
        limits,
    )?;
    checked_add_bytes(
        &mut total,
        checked_mul_size::<String>(counts.other_statements)?.saturating_mul(2),
        limits,
    )?;
    checked_add_bytes(
        &mut total,
        checked_mul_size::<u32>(counts.usemtl_statements)?.saturating_mul(2),
        limits,
    )?;
    add_vec_bytes::<MaterialMapping>(&mut total, counts.usemtl_statements, limits)?;
    add_vec_bytes::<MeshIoWarning>(
        &mut total,
        counts.other_statements.saturating_add(4),
        limits,
    )?;

    // Peak per-polygon scratch: refs, positions, projection, remaining indices,
    // and local triangles. The configured operation budget bounds CPU work.
    let face = counts.max_face_corners;
    add_vec_bytes::<ObjRef>(&mut total, face, limits)?;
    add_vec_bytes::<[f32; 3]>(&mut total, face, limits)?;
    add_vec_bytes::<[f64; 2]>(&mut total, face, limits)?;
    add_vec_bytes::<usize>(&mut total, face, limits)?;
    add_vec_bytes::<[usize; 3]>(&mut total, face.saturating_sub(2), limits)?;
    add_vec_bytes::<u32>(&mut total, face, limits)?;

    // Bounded topology analysis sorts three packed edge events and marks each
    // output vertex. Both allocations coexist with the imported mesh/report.
    add_vec_bytes::<TopologyEdgeEvent>(&mut total, counts.triangles.saturating_mul(3), limits)?;
    add_vec_bytes::<u8>(&mut total, output_vertices, limits)
}

fn parse_obj_numbers<'a, const N: usize>(
    fields: impl Iterator<Item = &'a str>,
    format: MeshFileFormat,
    line: usize,
    limits: MeshIoLimits,
) -> MeshIoResult<([f32; N], usize)> {
    let mut values = [0.0_f32; N];
    let mut count = 0_usize;
    for value in fields {
        check_obj_token(value, limits)?;
        if count == N {
            return Err(invalid(format, Some(line), "too many numeric fields"));
        }
        values[count] = parse_f32(value, format, line)?;
        count += 1;
    }
    Ok((values, count))
}

fn normalized_obj_name<'a>(
    fields: std::str::SplitWhitespace<'a>,
    limits: MeshIoLimits,
) -> MeshIoResult<String> {
    let mut bytes = 0_usize;
    for (field_count, field) in fields.clone().enumerate() {
        check_obj_token(field, limits)?;
        bytes = bytes
            .checked_add(field.len() + usize::from(field_count != 0))
            .ok_or(MeshIoError::ResourceLimit {
                resource: "bytes in OBJ material name",
                requested: usize::MAX,
                limit: limits.max_line_bytes,
            })?;
    }
    let mut name = string_with_capacity(bytes, "OBJ material name")?;
    for (index, field) in fields.enumerate() {
        if index != 0 {
            name.push(' ');
        }
        name.push_str(field);
    }
    Ok(name)
}

/// Returns the three values of a plain XYZ or position-index triangle record.
/// Other OBJ spellings are handled by the general reader.
fn obj_three_fields(line: &str) -> Option<[&str; 3]> {
    let mut fields = line[2..].split_ascii_whitespace();
    let triple = [fields.next()?, fields.next()?, fields.next()?];
    fields.next().is_none().then_some(triple)
}

const OBJ_READ_BLOCK: usize = 1024;

fn decode_obj_rows<T: Copy + Default + Send>(
    text: &str,
    count: usize,
    decode: impl Fn(&str) -> Option<T> + Sync,
) -> Option<Vec<T>> {
    let mut values = Vec::new();
    values.try_reserve_exact(count).ok()?;
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if count >= 32 * OBJ_READ_BLOCK && rayon::current_num_threads() > 1 {
        use rayon::prelude::*;
        // Each row writes one independent element at its input index.
        let fill = |rows: &str, dst: &mut [T]| {
            rows.lines().zip(dst).all(|(row, slot)| {
                if let Some(value) = decode(row) {
                    *slot = value;
                    true
                } else {
                    false
                }
            })
        };

        let mut starts = Vec::new();
        starts
            .try_reserve_exact(count.div_ceil(OBJ_READ_BLOCK) + 1)
            .ok()?;
        starts.extend(
            text.lines()
                .step_by(OBJ_READ_BLOCK)
                .map(|line| line.as_ptr() as usize - text.as_ptr() as usize),
        );
        starts.push(text.len());
        values.resize(count, T::default());
        return values
            .par_chunks_mut(OBJ_READ_BLOCK)
            .zip(starts.par_windows(2))
            .all(|(dst, span)| fill(&text[span[0]..span[1]], dst))
            .then_some(values);
    }
    for row in text.lines() {
        values.push(decode(row)?);
    }
    Some(values)
}

/// Returns the number and byte extent of a verified prefix of plain triangular
/// face rows. The ordinary preflight continues at the first unverified row,
/// including comments, unusual spacing, CRLF or an unterminated final line.
#[cfg(target_arch = "x86_64")]
fn plain_obj_face_prefix(text: &str, max_line: usize) -> (usize, usize) {
    use std::arch::x86_64::*;

    fn delimiters(chunk: &[u8; 16]) -> Option<(u32, u32)> {
        // SSE2 is guaranteed on x86_64. loadu reads precisely one complete
        // 16-byte array and does not require aligned input.
        unsafe {
            let data = _mm_loadu_si128(chunk.as_ptr().cast());
            let spaces = _mm_cmpeq_epi8(data, _mm_set1_epi8(b' ' as i8));
            let lines = _mm_cmpeq_epi8(data, _mm_set1_epi8(b'\n' as i8));
            let control = _mm_cmplt_epi8(data, _mm_set1_epi8(33));
            let other = _mm_andnot_si128(_mm_or_si128(spaces, lines), control);
            let comments = _mm_cmpeq_epi8(data, _mm_set1_epi8(b'#' as i8));
            if _mm_movemask_epi8(_mm_or_si128(other, comments)) != 0 {
                return None;
            }
            Some((_mm_movemask_epi8(spaces) as u32, _mm_movemask_epi8(lines) as u32))
        }
    }

    let bytes = text.as_bytes();
    if bytes.len() < 2048 {
        return (0, 0);
    }
    let mut line_start = 0;
    let mut count = 0;
    let mut fields = 0;
    let mut previous_space = 0;
    'scan: for (block, chunk) in bytes.chunks(16).enumerate() {
        let mut tail = [b'x'; 16];
        let chunk = if let Ok(full) = <&[u8; 16]>::try_from(chunk) {
            full
        } else {
            tail[..chunk.len()].copy_from_slice(chunk);
            &tail
        };
        let Some((mut spaces, mut lines)) = delimiters(chunk) else {
            break;
        };
        // Every single space must precede a field on the same line.
        if ((spaces << 1) | previous_space) & (spaces | lines) != 0 {
            break 'scan;
        }
        previous_space = spaces >> 15;
        while lines != 0 {
            let bit = lines.trailing_zeros();
            let prefix = (1_u32 << bit) - 1;
            let line_end = block * 16 + bit as usize;
            if fields + (spaces & prefix).count_ones() != 3
                || line_end - line_start > max_line
                || !bytes[line_start..line_end].starts_with(b"f ")
            {
                break 'scan;
            }
            count += 1;
            line_start = line_end + 1;
            fields = 0;
            spaces &= !prefix;
            lines &= lines - 1;
        }
        fields += spaces.count_ones();
        if fields > 3 {
            break 'scan;
        }
    }
    (count, line_start)
}

/// Common position-only OBJ layout: one contiguous block of XYZ records,
/// followed by one contiguous block of triangular faces. Declining a record
/// lets the general parser determine its exact meaning, diagnostics and limits.
fn try_grouped_obj(text: &str, options: MeshImportOptions) -> Option<MeshImport> {
    let limits = options.limits;
    let mut vertex_start = None;
    let mut face_start = None;
    let mut counts = ObjPreflight::default();
    let mut lines = text.lines();
    while let Some(line) = lines.next() {
        if line.len() > limits.max_line_bytes {
            return None;
        }
        if vertex_start.is_none() && (line.is_empty() || line.starts_with('#')) {
            continue;
        }
        // This sufficient bound covers every token without scanning it twice.
        if line.len() > limits.max_obj_token_bytes {
            return None;
        }
        let offset = || line.as_ptr() as usize - text.as_ptr() as usize;
        match line.as_bytes() {
            [b'v', b' ' | b'\t', ..] if face_start.is_none() => {
                vertex_start.get_or_insert_with(offset);
                counts.positions += 1;
            }
            [b'f', b' ' | b'\t', ..] if vertex_start.is_some() => {
                #[cfg(target_arch = "x86_64")]
                if face_start.is_none() {
                    let start = offset();
                    let max_line = limits.max_line_bytes.min(limits.max_obj_token_bytes);
                    let (count, verified_bytes) = plain_obj_face_prefix(&text[start..], max_line);
                    if count != 0 {
                        counts.triangles = count;
                        face_start = Some(start);
                        lines = text[start + verified_bytes..].lines();
                        continue;
                    }
                }
                // Preflight rejects short faces and excessive corner counts before allocating.
                let face = line.split_once('#').map_or(line, |(prefix, _)| prefix);
                obj_three_fields(face)?;
                face_start.get_or_insert_with(offset);
                counts.triangles += 1;
            }
            _ => return None,
        }
    }
    let (vertex_start, face_start) = (vertex_start?, face_start?);
    if counts.positions > limits.max_vertices
        || counts.triangles > limits.max_triangles
        || limits.max_obj_face_vertices < 3
        || u32::try_from(counts.positions).is_err()
    {
        return None;
    }
    counts.face_corners = counts.triangles.checked_mul(3)?;
    counts.max_face_corners = 3;
    // Keep the pre-existing conservative reservation check, including room
    // for the larger of the two temporary tables of row-block offsets.
    let offsets = counts
        .positions
        .max(counts.triangles)
        .div_ceil(OBJ_READ_BLOCK)
        + 1;
    let mut bounded = limits;
    bounded.max_working_bytes = bounded
        .max_working_bytes
        .checked_sub(offsets.checked_mul(size_of::<usize>())?)?;
    check_obj_working_set(text.len(), counts, bounded).ok()?;
    let vertices = decode_obj_rows(&text[vertex_start..face_start], counts.positions, |row| {
        let [x, y, z] = obj_three_fields(row)?;
        let p = [
            x.parse::<f32>().ok()?,
            y.parse::<f32>().ok()?,
            z.parse::<f32>().ok()?,
        ];
        p.iter().all(|x| x.is_finite()).then_some(p)
    })?;
    let triangles = decode_obj_rows(&text[face_start..], counts.triangles, |row| {
        let [a, b, c] = obj_three_fields(row)?;
        let index = |field: &str| {
            resolve_obj_index(field, vertices.len(), "position", MeshFileFormat::Obj, 0)
                .ok()
                .map(|i| i as u32)
        };
        let tri = [index(a)?, index(b)?, index(c)?];
        validate_obj_triangle(tri.map(|index| vertices[index as usize]), 0).ok()?;
        Some(tri)
    })?;
    let mut vertex_sources = vec_with_capacity(counts.positions, "OBJ vertex provenance").ok()?;
    vertex_sources.extend((0..counts.positions).map(|i| VertexProvenance {
        source_position: i as u64,
        source_tex_coord: None,
        source_normal: None,
        first_source_corner: None,
    }));
    let mut corners = vec_with_capacity(counts.face_corners, "OBJ corner provenance").ok()?;
    let mut face_sources = vec_with_capacity(counts.triangles, "OBJ triangle provenance").ok()?;
    for (i, tri) in triangles.iter().enumerate() {
        for &index in tri {
            vertex_sources[index as usize]
                .first_source_corner
                .get_or_insert(corners.len() as u64);
            corners.push(index);
        }
        face_sources.push(TriangleProvenance {
            source_face: i as u64,
            triangle_in_source_face: 0,
        });
    }
    let mesh = Mesh::new(vertices, triangles).ok()?;
    finish_import(
        mesh,
        MeshFileFormat::Obj,
        text.len(),
        counts.positions,
        counts.triangles,
        corners,
        vertex_sources,
        face_sources,
        Vec::new(),
        None,
        Vec::new(),
        limits,
    )
    .ok()
}

fn import_obj(bytes: &[u8], options: MeshImportOptions) -> MeshIoResult<MeshImport> {
    let text = std::str::from_utf8(bytes).map_err(|_| MeshIoError::InvalidUtf8)?;
    let format = MeshFileFormat::Obj;
    if let Some(import) = try_grouped_obj(text, options) {
        return Ok(import);
    }
    let preflight = preflight_obj(text, options.limits)?;
    check_obj_working_set(bytes.len(), preflight, options.limits)?;
    let mut source_positions = vec_with_capacity::<[f32; 3]>(preflight.positions, "OBJ positions")?;
    let mut source_colors =
        vec_with_capacity::<Option<[f32; 4]>>(preflight.positions, "OBJ colors")?;
    let mut source_tex_coords =
        vec_with_capacity::<[f32; 2]>(preflight.tex_coords, "OBJ texture coordinates")?;
    let mut source_normals = vec_with_capacity::<[f32; 3]>(preflight.normals, "OBJ normals")?;
    // Without UV or normal streams every valid corner names a single position.
    // Its canonical output index is known before any faces have been visited.
    let direct_triangles = preflight.max_face_corners == 3
        && preflight.tex_coords == 0 && preflight.normals == 0
        && u32::try_from(preflight.positions).is_ok();
    let output_vertex_capacity = if direct_triangles {
        0
    } else {
        obj_output_vertex_capacity(preflight, options.limits)?
    };
    let mut vertices =
        vec_with_capacity::<[f32; 3]>(output_vertex_capacity, "OBJ output vertices")?;
    let mut vertex_normals =
        vec_with_capacity::<Option<[f32; 3]>>(output_vertex_capacity, "OBJ output normals")?;
    let mut vertex_tex_coords = vec_with_capacity::<Option<[f32; 2]>>(
        output_vertex_capacity,
        "OBJ output texture coordinates",
    )?;
    let mut vertex_colors =
        vec_with_capacity::<Option<[f32; 4]>>(output_vertex_capacity, "OBJ output colors")?;
    let mut vertex_map =
        hash_map_with_capacity::<ObjVertexKey, u32>(output_vertex_capacity, "OBJ vertex map")?;
    let mut triangles = vec_with_capacity::<[u32; 3]>(preflight.triangles, "OBJ triangles")?;
    let mut triangle_materials =
        vec_with_capacity::<Option<u32>>(preflight.triangles, "OBJ materials")?;
    let mut any_material = false;
    let mut current_material = None;
    let mut material_ids =
        hash_map_with_capacity::<String, u32>(preflight.usemtl_statements, "OBJ material map")?;
    let mut used_material_ids =
        hash_set_with_capacity::<u32>(preflight.usemtl_statements, "OBJ material IDs")?;
    let mut next_generated_material_id = 0_u32;
    let mut source_corner_to_output_vertex =
        vec_with_capacity::<u32>(preflight.face_corners, "OBJ corner provenance")?;
    let mut output_vertex_sources =
        vec_with_capacity::<VertexProvenance>(
            if direct_triangles { preflight.positions } else { output_vertex_capacity },
            "OBJ vertex provenance",
        )?;
    let mut output_triangle_sources =
        vec_with_capacity::<TriangleProvenance>(preflight.triangles, "OBJ triangle provenance")?;
    let mut source_faces = 0_usize;
    let mut source_corners = 0_u64;
    let mut ignored =
        hash_set_with_capacity::<String>(preflight.other_statements, "OBJ ignored keywords")?;
    let mut polygon_work = 0_usize;
    let mut dropped_third_tex_coord = false;
    let mut refs = Vec::<ObjRef>::new();

    for (line_index, raw_line) in text.lines().enumerate() {
        let line_number = line_index + 1;
        if raw_line.len() > options.limits.max_line_bytes {
            return Err(MeshIoError::ResourceLimit {
                resource: "bytes in one line",
                requested: raw_line.len(),
                limit: options.limits.max_line_bytes,
            });
        }
        let line = raw_line.split('#').next().unwrap_or_default().trim();
        if line.is_empty() {
            continue;
        }
        if line.ends_with('\\') {
            return Err(invalid(
                format,
                Some(line_number),
                "line continuation is unsupported",
            ));
        }
        let mut fields = line.split_whitespace();
        let keyword = fields.next().expect("nonempty line");
        check_obj_token(keyword, options.limits)?;
        match keyword {
            "v" => {
                check_resource(
                    "OBJ positions",
                    source_positions.len().saturating_add(1),
                    options.limits.max_vertices,
                )?;
                let (values, value_count) =
                    parse_obj_numbers::<8>(fields, format, line_number, options.limits)?;
                if !matches!(value_count, 3 | 4 | 6 | 7 | 8) {
                    return Err(invalid(
                        format,
                        Some(line_number),
                        "vertex needs xyz, optional w, and optional rgb/rgba",
                    ));
                }
                let (w, color_offset) = match value_count {
                    4 => (values[3], None),
                    6 | 7 => (1.0, Some(3)),
                    8 => (values[3], Some(4)),
                    _ => (1.0, None),
                };
                if w == 0.0 {
                    return Err(invalid(
                        format,
                        Some(line_number),
                        "vertex w must be non-zero",
                    ));
                }
                let position = [values[0] / w, values[1] / w, values[2] / w];
                if position.iter().any(|value| !value.is_finite()) {
                    return Err(invalid(
                        format,
                        Some(line_number),
                        "homogeneous vertex division produced a non-finite position",
                    ));
                }
                if direct_triangles {
                    output_vertex_sources.push(VertexProvenance {
                        source_position: source_positions.len() as u64,
                        source_tex_coord: None,
                        source_normal: None,
                        first_source_corner: None,
                    });
                }
                source_positions.push(position);
                let color = color_offset.map(|offset| {
                    [
                        values[offset],
                        values[offset + 1],
                        values[offset + 2],
                        if value_count > offset + 3 {
                            values[offset + 3]
                        } else {
                            1.0
                        },
                    ]
                });
                source_colors.push(color);
            }
            "vt" => {
                check_resource(
                    "OBJ texture coordinates",
                    source_tex_coords.len().saturating_add(1),
                    options.limits.max_vertices,
                )?;
                let (values, value_count) =
                    parse_obj_numbers::<3>(fields, format, line_number, options.limits)?;
                if !(2..=3).contains(&value_count) {
                    return Err(invalid(
                        format,
                        Some(line_number),
                        "texture coordinate needs two or three components",
                    ));
                }
                if value_count == 3 {
                    match options.obj_texture_coordinates {
                        ObjTextureCoordinatePolicy::RejectThirdComponent => {
                            return Err(invalid(
                                format,
                                Some(line_number),
                                "three-component texture coordinate would lose its third component",
                            ));
                        }
                        ObjTextureCoordinatePolicy::DropThirdComponent => {
                            dropped_third_tex_coord = true;
                        }
                    }
                }
                source_tex_coords.push([values[0], values[1]]);
            }
            "vn" => {
                check_resource(
                    "OBJ normals",
                    source_normals.len().saturating_add(1),
                    options.limits.max_vertices,
                )?;
                let (values, value_count) =
                    parse_obj_numbers::<3>(fields, format, line_number, options.limits)?;
                if value_count != 3 {
                    return Err(invalid(
                        format,
                        Some(line_number),
                        "normal needs exactly three components",
                    ));
                }
                source_normals.push([values[0], values[1], values[2]]);
            }
            "usemtl" => {
                let name = normalized_obj_name(fields, options.limits)?;
                if name.is_empty() {
                    return Err(invalid(format, Some(line_number), "usemtl needs a name"));
                }
                let id = if let Some(id) = material_ids.get(&name) {
                    *id
                } else {
                    let id = allocate_material_id(
                        &name,
                        &used_material_ids,
                        &mut next_generated_material_id,
                        format,
                        line_number,
                    )?;
                    used_material_ids.insert(id);
                    material_ids.insert(name, id);
                    id
                };
                current_material = Some(id);
            }
            "f" => {
                refs.clear();
                if refs.capacity() < preflight.max_face_corners {
                    refs = vec_with_capacity(preflight.max_face_corners, "OBJ face references")?;
                }
                for token in fields {
                    check_obj_token(token, options.limits)?;
                    check_resource(
                        "vertices in one OBJ face",
                        refs.len().saturating_add(1),
                        options.limits.max_obj_face_vertices,
                    )?;
                    let key = parse_obj_ref(
                        token,
                        source_positions.len(),
                        source_tex_coords.len(),
                        source_normals.len(),
                        format,
                        line_number,
                        options.limits,
                    )?;
                    refs.push(ObjRef {
                        key,
                        source_corner: source_corners,
                    });
                    source_corners =
                        source_corners
                            .checked_add(1)
                            .ok_or(MeshIoError::ResourceLimit {
                                resource: "OBJ source corners",
                                requested: usize::MAX,
                                limit: options.limits.max_vertices,
                            })?;
                }
                if refs.len() < 3 {
                    return Err(invalid(
                        format,
                        Some(line_number),
                        "face needs at least 3 vertices",
                    ));
                }
                check_resource(
                    "vertices in one OBJ face",
                    refs.len(),
                    options.limits.max_obj_face_vertices,
                )?;
                let generated_triangles = refs.len() - 2;
                check_resource(
                    "triangles",
                    triangles.len().saturating_add(generated_triangles),
                    options.limits.max_triangles,
                )?;
                if direct_triangles {
                    let triangle = [refs[0].key.position, refs[1].key.position, refs[2].key.position];
                    validate_obj_triangle(triangle.map(|i| source_positions[i]), line_number)?;
                    for reference in &refs {
                        output_vertex_sources[reference.key.position].first_source_corner
                            .get_or_insert(reference.source_corner);
                    }
                    let triangle = triangle.map(|i| i as u32);
                    triangles.push(triangle);
                    source_corner_to_output_vertex.extend_from_slice(&triangle);
                    triangle_materials.push(current_material);
                    any_material |= current_material.is_some();
                    output_triangle_sources.push(TriangleProvenance {
                        source_face: source_faces as u64,
                        triangle_in_source_face: 0,
                    });
                    source_faces += 1;
                    continue;
                }
                let mut polygon =
                    vec_with_capacity::<[f32; 3]>(refs.len(), "OBJ polygon positions")?;
                polygon.extend(
                    refs.iter()
                        .map(|reference| source_positions[reference.key.position]),
                );
                let local_triangles = triangulate_obj_polygon(
                    &polygon,
                    options.obj_polygons,
                    format,
                    line_number,
                    &mut polygon_work,
                    options.limits,
                )?;
                let mut local_output =
                    vec_with_capacity::<u32>(refs.len(), "OBJ polygon output vertices")?;
                for reference in &refs {
                    let output = if let Some(output) = vertex_map.get(&reference.key) {
                        *output
                    } else {
                        check_resource(
                            "vertices",
                            vertices.len().saturating_add(1),
                            options.limits.max_vertices,
                        )?;
                        let output = u32::try_from(vertices.len()).map_err(|_| {
                            MeshIoError::ResourceLimit {
                                resource: "vertices addressable by u32",
                                requested: vertices.len().saturating_add(1),
                                limit: u32::MAX as usize,
                            }
                        })?;
                        vertices.push(source_positions[reference.key.position]);
                        vertex_normals
                            .push(reference.key.normal.map(|index| source_normals[index]));
                        vertex_tex_coords.push(
                            reference
                                .key
                                .tex_coord
                                .map(|index| source_tex_coords[index]),
                        );
                        vertex_colors.push(source_colors[reference.key.position]);
                        output_vertex_sources.push(VertexProvenance {
                            source_position: reference.key.position as u64,
                            source_tex_coord: reference.key.tex_coord.map(|index| index as u64),
                            source_normal: reference.key.normal.map(|index| index as u64),
                            first_source_corner: Some(reference.source_corner),
                        });
                        vertex_map.insert(reference.key, output);
                        output
                    };
                    local_output.push(output);
                    source_corner_to_output_vertex.push(output);
                }
                let source_face = source_faces as u64;
                if current_material.is_some() {
                    any_material = true;
                }
                for (triangle_in_face, [a, b, c]) in local_triangles.into_iter().enumerate() {
                    let triangle_in_source_face =
                        checked_obj_triangle_provenance(triangle_in_face)?;
                    triangles.push([local_output[a], local_output[b], local_output[c]]);
                    triangle_materials.push(current_material);
                    output_triangle_sources.push(TriangleProvenance {
                        source_face,
                        triangle_in_source_face,
                    });
                }
                source_faces += 1;
            }
            "o" | "g" | "s" | "mtllib" | "vp" | "l" | "p" => {
                ignored.insert(owned_obj_token(keyword)?);
            }
            _ => {
                ignored.insert(owned_obj_token(keyword)?);
            }
        }
    }

    // BoolCompute's OBJ exporter writes aligned v/vt/vn streams. In that
    // representation an unreferenced position has an unambiguous vertex tuple,
    // so retain it (and its aligned attributes) instead of silently losing it.
    // A general split-index file can name multiple tuples for one position and
    // provides no such mapping for unused stream entries; those remain
    // intentionally face-driven as documented on `import_mesh`.
    let aligned_tex_coords = source_tex_coords.is_empty()
        || (source_tex_coords.len() == source_positions.len()
            && vertex_map
                .keys()
                .all(|key| key.tex_coord == Some(key.position)));
    let aligned_normals = source_normals.is_empty()
        || (source_normals.len() == source_positions.len()
            && vertex_map
                .keys()
                .all(|key| key.normal == Some(key.position)));
    let source_position_count = source_positions.len();
    if direct_triangles {
        vertices = std::mem::take(&mut source_positions);
        vertex_colors = std::mem::take(&mut source_colors);
    } else if aligned_tex_coords && aligned_normals {
        let has_tex_coords = !source_tex_coords.is_empty();
        let has_normals = !source_normals.is_empty();
        for position in 0..source_positions.len() {
            let key = ObjVertexKey {
                position,
                tex_coord: has_tex_coords.then_some(position),
                normal: has_normals.then_some(position),
            };
            if vertex_map.contains_key(&key) {
                continue;
            }
            check_resource(
                "vertices",
                vertices.len().saturating_add(1),
                options.limits.max_vertices,
            )?;
            let output = u32::try_from(vertices.len()).map_err(|_| MeshIoError::ResourceLimit {
                resource: "vertices addressable by u32",
                requested: vertices.len().saturating_add(1),
                limit: u32::MAX as usize,
            })?;
            vertices.push(source_positions[position]);
            vertex_normals.push(key.normal.map(|index| source_normals[index]));
            vertex_tex_coords.push(key.tex_coord.map(|index| source_tex_coords[index]));
            vertex_colors.push(source_colors[position]);
            output_vertex_sources.push(VertexProvenance {
                source_position: position as u64,
                source_tex_coord: key.tex_coord.map(|index| index as u64),
                source_normal: key.normal.map(|index| index as u64),
                first_source_corner: None,
            });
            vertex_map.insert(key, output);
        }
    }

    // Face traversal order must not perturb the indexed result. Canonicalize
    // unified OBJ tuples lexicographically by their source indices; aligned
    // OBJ exported by BoolCompute consequently round-trips byte-identically.
    let mut ordered_vertices =
        vec_with_capacity::<(ObjVertexKey, u32)>(vertex_map.len(), "OBJ canonical vertex order")?;
    ordered_vertices.extend(vertex_map.iter().map(|(&key, &old)| (key, old)));
    ordered_vertices.sort_unstable_by_key(|&(key, _)| key);
    let mut ordered_old_indices =
        vec_with_capacity::<u32>(ordered_vertices.len(), "OBJ canonical vertex indices")?;
    ordered_old_indices.extend(ordered_vertices.into_iter().map(|(_, old)| old));
    if ordered_old_indices
        .iter()
        .enumerate()
        .any(|(new, &old)| old as usize != new)
    {
        let mut old_to_new = vec_with_capacity::<u32>(vertices.len(), "OBJ vertex remapping")?;
        old_to_new.resize(vertices.len(), 0);
        for (new, &old) in ordered_old_indices.iter().enumerate() {
            old_to_new[old as usize] = new as u32;
        }
        let mut canonical_vertices =
            vec_with_capacity::<[f32; 3]>(vertices.len(), "canonical OBJ vertices")?;
        let mut canonical_normals =
            vec_with_capacity::<Option<[f32; 3]>>(vertex_normals.len(), "canonical OBJ normals")?;
        let mut canonical_tex_coords = vec_with_capacity::<Option<[f32; 2]>>(
            vertex_tex_coords.len(),
            "canonical OBJ texture coordinates",
        )?;
        let mut canonical_colors =
            vec_with_capacity::<Option<[f32; 4]>>(vertex_colors.len(), "canonical OBJ colors")?;
        let mut canonical_sources = vec_with_capacity::<VertexProvenance>(
            output_vertex_sources.len(),
            "canonical OBJ provenance",
        )?;
        for &old in &ordered_old_indices {
            let old = old as usize;
            canonical_vertices.push(vertices[old]);
            canonical_normals.push(vertex_normals[old]);
            canonical_tex_coords.push(vertex_tex_coords[old]);
            canonical_colors.push(vertex_colors[old]);
            canonical_sources.push(output_vertex_sources[old].clone());
        }
        vertices = canonical_vertices;
        vertex_normals = canonical_normals;
        vertex_tex_coords = canonical_tex_coords;
        vertex_colors = canonical_colors;
        output_vertex_sources = canonical_sources;
        for triangle in &mut triangles {
            *triangle = triangle.map(|old| old_to_new[old as usize]);
        }
        for output in &mut source_corner_to_output_vertex {
            *output = old_to_new[*output as usize];
        }
    }

    let mut ignored_names =
        vec_with_capacity::<String>(ignored.len(), "OBJ ignored keyword report")?;
    ignored_names.extend(ignored);
    let mut ignored = ignored_names;
    ignored.sort_unstable();
    let mut warnings =
        vec_with_capacity::<MeshIoWarning>(ignored.len().saturating_add(4), "mesh I/O warnings")?;
    warnings.extend(ignored.into_iter().map(MeshIoWarning::ObjStatementIgnored));
    if dropped_third_tex_coord {
        warnings.push(MeshIoWarning::ObjTextureCoordinateThirdComponentDropped);
    }
    let normals = finish_optional_channel(
        vertex_normals,
        options.partial_attributes,
        MeshIoWarning::IncompleteNormalsDropped,
        "normal",
        &mut warnings,
        format,
    )?;
    let tex_coords_0 = finish_optional_channel(
        vertex_tex_coords,
        options.partial_attributes,
        MeshIoWarning::IncompleteTexCoordsDropped,
        "texture coordinate",
        &mut warnings,
        format,
    )?;
    let colors_0 = finish_optional_channel(
        vertex_colors,
        options.partial_attributes,
        MeshIoWarning::IncompleteColorsDropped,
        "color",
        &mut warnings,
        format,
    )?;
    let attributes = MeshAttributes {
        normals,
        tangents: None,
        tex_coords_0,
        colors_0,
    };
    let unassigned_material_id = if any_material && triangle_materials.iter().any(Option::is_none) {
        Some(first_available_material_id(
            &used_material_ids,
            format,
            None,
        )?)
    } else {
        None
    };
    let triangle_materials = if any_material {
        let mut resolved =
            vec_with_capacity::<u32>(triangle_materials.len(), "OBJ resolved materials")?;
        resolved.extend(triangle_materials.into_iter().map(|material| {
            material
                .or(unassigned_material_id)
                .expect("sentinel selected")
        }));
        Some(resolved)
    } else {
        None
    };
    let mesh = Mesh::new_with_attributes(vertices, triangles, attributes, triangle_materials)
        .map_err(|error| MeshIoError::MeshConstruction(error.to_string()))?;
    let mut materials =
        vec_with_capacity::<MaterialMapping>(material_ids.len(), "OBJ material report")?;
    materials.extend(
        material_ids
            .into_iter()
            .map(|(name, id)| MaterialMapping { id, name }),
    );
    materials.sort_by(|left, right| left.id.cmp(&right.id).then(left.name.cmp(&right.name)));
    // Parser-only storage is not part of the topology-analysis peak.
    drop(source_positions);
    drop(source_colors);
    drop(refs);
    drop(source_tex_coords);
    drop(source_normals);
    drop(vertex_map);
    drop(used_material_ids);
    drop(ordered_old_indices);
    finish_import(
        mesh,
        format,
        bytes.len(),
        source_position_count,
        source_faces,
        source_corner_to_output_vertex,
        output_vertex_sources,
        output_triangle_sources,
        materials,
        unassigned_material_id,
        warnings,
        options.limits,
    )
}

fn parse_f32(value: &str, format: MeshFileFormat, line: usize) -> MeshIoResult<f32> {
    let parsed = value
        .parse::<f32>()
        .map_err(|_| invalid(format, Some(line), format!("invalid number {value:?}")))?;
    if !parsed.is_finite() {
        return Err(invalid(format, Some(line), "non-finite number"));
    }
    Ok(parsed)
}

fn parse_obj_ref(
    token: &str,
    positions: usize,
    tex_coords: usize,
    normals: usize,
    format: MeshFileFormat,
    line: usize,
    limits: MeshIoLimits,
) -> MeshIoResult<ObjVertexKey> {
    check_obj_token(token, limits)?;
    let mut fields = token.split('/');
    let position_text = fields.next().unwrap_or_default();
    let tex_coord_text = fields.next();
    let normal_text = fields.next();
    if position_text.is_empty() || fields.next().is_some() {
        return Err(invalid(
            format,
            Some(line),
            format!("invalid face reference {token:?}"),
        ));
    }
    let position = resolve_obj_index(position_text, positions, "position", format, line)?;
    let tex_coord = if let Some(text) = tex_coord_text.filter(|text| !text.is_empty()) {
        Some(resolve_obj_index(
            text,
            tex_coords,
            "texture coordinate",
            format,
            line,
        )?)
    } else {
        None
    };
    let normal = if let Some(text) = normal_text.filter(|text| !text.is_empty()) {
        Some(resolve_obj_index(text, normals, "normal", format, line)?)
    } else {
        None
    };
    Ok(ObjVertexKey {
        position,
        tex_coord,
        normal,
    })
}

fn resolve_obj_index(
    text: &str,
    count: usize,
    kind: &str,
    format: MeshFileFormat,
    line: usize,
) -> MeshIoResult<usize> {
    let value = text
        .parse::<i64>()
        .map_err(|_| invalid(format, Some(line), format!("invalid {kind} index {text:?}")))?;
    if value == 0 {
        return Err(invalid(format, Some(line), "OBJ indices are never zero"));
    }
    let resolved = if value > 0 {
        usize::try_from(value - 1).ok()
    } else {
        let count = i64::try_from(count).unwrap_or(i64::MAX);
        count
            .checked_add(value)
            .and_then(|index| usize::try_from(index).ok())
    };
    resolved.filter(|&index| index < count).ok_or_else(|| {
        invalid(
            format,
            Some(line),
            format!("{kind} index {value} is out of range for {count} values"),
        )
    })
}

fn finish_optional_channel<T>(
    values: Vec<Option<T>>,
    policy: PartialAttributePolicy,
    warning: MeshIoWarning,
    channel: &str,
    warnings: &mut Vec<MeshIoWarning>,
    format: MeshFileFormat,
) -> MeshIoResult<Option<Vec<T>>> {
    let present = values.iter().filter(|value| value.is_some()).count();
    if present == 0 {
        return Ok(None);
    }
    if present == values.len() {
        let mut complete = vec_with_capacity::<T>(values.len(), "OBJ attribute channel")?;
        complete.extend(values.into_iter().map(Option::unwrap));
        return Ok(Some(complete));
    }
    match policy {
        PartialAttributePolicy::Reject => Err(invalid(
            format,
            None,
            format!(
                "OBJ has incomplete {channel} references ({present}/{})",
                values.len()
            ),
        )),
        PartialAttributePolicy::DropIncomplete => {
            warnings.push(warning);
            Ok(None)
        }
    }
}

fn encoded_material_id(name: &str) -> Option<u32> {
    name.strip_prefix("boolcompute_material_")
        .or_else(|| name.strip_prefix("material_"))
        .and_then(|value| value.parse().ok())
}

fn first_available_material_id(
    used: &HashSet<u32>,
    format: MeshFileFormat,
    line: Option<usize>,
) -> MeshIoResult<u32> {
    let mut candidate = 0_u32;
    loop {
        if !used.contains(&candidate) {
            return Ok(candidate);
        }
        candidate = candidate.checked_add(1).ok_or_else(|| {
            invalid(
                format,
                line,
                "OBJ material ID space is exhausted; cannot choose a collision-free ID",
            )
        })?;
    }
}

fn allocate_material_id(
    name: &str,
    used: &HashSet<u32>,
    next_generated: &mut u32,
    format: MeshFileFormat,
    line: usize,
) -> MeshIoResult<u32> {
    if let Some(preferred) = encoded_material_id(name)
        && !used.contains(&preferred)
    {
        return Ok(preferred);
    }
    loop {
        if !used.contains(next_generated) {
            let selected = *next_generated;
            if selected != u32::MAX {
                *next_generated += 1;
            }
            return Ok(selected);
        }
        *next_generated = next_generated.checked_add(1).ok_or_else(|| {
            invalid(
                format,
                Some(line),
                "OBJ material ID space is exhausted; cannot choose a collision-free ID",
            )
        })?;
    }
}

fn owned_obj_token(token: &str) -> MeshIoResult<String> {
    let mut owned = string_with_capacity(token.len(), "OBJ keyword")?;
    owned.push_str(token);
    Ok(owned)
}

fn validate_obj_triangle([a, b, c]: [[f32; 3]; 3], line: usize) -> MeshIoResult<()> {
    if triangle_area_squared(a, b, c) == 0.0 {
        return Err(invalid(MeshFileFormat::Obj, Some(line), "face triangle is collinear"));
    }
    Ok(())
}

fn triangulate_obj_polygon(
    points: &[[f32; 3]],
    policy: ObjPolygonPolicy,
    format: MeshFileFormat,
    line: usize,
    work: &mut usize,
    limits: MeshIoLimits,
) -> MeshIoResult<Vec<[usize; 3]>> {
    if points.len() == 3 {
        validate_obj_triangle([points[0], points[1], points[2]], line)?;
        let mut triangles = vec_with_capacity::<[usize; 3]>(1, "OBJ triangulation")?;
        triangles.push([0, 1, 2]);
        return Ok(triangles);
    }
    triangulate_polygon(
        points,
        match policy {
            ObjPolygonPolicy::Reject => PolygonPolicy::Reject,
            ObjPolygonPolicy::Fan => PolygonPolicy::Fan,
            ObjPolygonPolicy::EarClip => PolygonPolicy::EarClip,
        },
        format,
        Some(line),
        work,
        limits,
        "OBJ polygon triangulation operations",
        "OBJ",
    )
}

#[derive(Clone, Copy)]
enum PolygonPolicy {
    Reject,
    Fan,
    EarClip,
}

#[allow(clippy::too_many_arguments)]
fn triangulate_polygon(
    points: &[[f32; 3]],
    policy: PolygonPolicy,
    format: MeshFileFormat,
    line: Option<usize>,
    work: &mut usize,
    limits: MeshIoLimits,
    work_resource: &'static str,
    allocation_label: &'static str,
) -> MeshIoResult<Vec<[usize; 3]>> {
    match policy {
        PolygonPolicy::Reject => Err(invalid(
            format,
            line,
            format!("{}-gon rejected by polygon policy", points.len()),
        )),
        PolygonPolicy::Fan => {
            charge_polygon_work(work, points.len() - 2, limits, work_resource)?;
            let mut triangles = vec_with_capacity::<[usize; 3]>(
                points.len() - 2,
                if allocation_label == "OBJ" {
                    "OBJ fan triangulation"
                } else {
                    "PLY fan triangulation"
                },
            )?;
            triangles.extend((1..points.len() - 1).map(|index| [0, index, index + 1]));
            Ok(triangles)
        }
        PolygonPolicy::EarClip => ear_clip(
            points,
            format,
            line,
            work,
            limits,
            work_resource,
            allocation_label,
        ),
    }
}

fn charge_polygon_work(
    used: &mut usize,
    amount: usize,
    limits: MeshIoLimits,
    resource: &'static str,
) -> MeshIoResult<()> {
    *used = used.checked_add(amount).ok_or(MeshIoError::ResourceLimit {
        resource,
        requested: usize::MAX,
        limit: limits.max_obj_polygon_work,
    })?;
    check_resource(resource, *used, limits.max_obj_polygon_work)
}

fn triangle_area_squared(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f64 {
    let ab = [
        f64::from(b[0]) - f64::from(a[0]),
        f64::from(b[1]) - f64::from(a[1]),
        f64::from(b[2]) - f64::from(a[2]),
    ];
    let ac = [
        f64::from(c[0]) - f64::from(a[0]),
        f64::from(c[1]) - f64::from(a[1]),
        f64::from(c[2]) - f64::from(a[2]),
    ];
    let cross = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    cross.iter().map(|value| value * value).sum()
}

fn ear_clip(
    points: &[[f32; 3]],
    format: MeshFileFormat,
    line: Option<usize>,
    work: &mut usize,
    limits: MeshIoLimits,
    work_resource: &'static str,
    allocation_label: &'static str,
) -> MeshIoResult<Vec<[usize; 3]>> {
    let origin = points[0].map(f64::from);
    let mut normal = [0.0_f64; 3];
    for index in 0..points.len() {
        charge_polygon_work(work, 1, limits, work_resource)?;
        let current = points[index].map(f64::from);
        let next = points[(index + 1) % points.len()].map(f64::from);
        let a = [
            current[0] - origin[0],
            current[1] - origin[1],
            current[2] - origin[2],
        ];
        let b = [
            next[0] - origin[0],
            next[1] - origin[1],
            next[2] - origin[2],
        ];
        normal[0] += a[1] * b[2] - a[2] * b[1];
        normal[1] += a[2] * b[0] - a[0] * b[2];
        normal[2] += a[0] * b[1] - a[1] * b[0];
    }
    let axis = normal
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.abs().total_cmp(&right.abs()))
        .map(|(index, _)| index)
        .expect("three axes");
    if normal[axis] == 0.0 {
        return Err(invalid(format, line, "polygon has zero projected area"));
    }
    let mut projected = vec_with_capacity::<[f64; 2]>(
        points.len(),
        if allocation_label == "OBJ" {
            "OBJ projection"
        } else {
            "PLY projection"
        },
    )?;
    projected.extend(points.iter().map(|point| match axis {
        0 => [f64::from(point[1]), f64::from(point[2])],
        1 => [f64::from(point[0]), f64::from(point[2])],
        _ => [f64::from(point[0]), f64::from(point[1])],
    }));
    let mut minimum = [f64::INFINITY; 2];
    let mut maximum = [f64::NEG_INFINITY; 2];
    for point in &projected {
        for axis in 0..2 {
            minimum[axis] = minimum[axis].min(point[axis]);
            maximum[axis] = maximum[axis].max(point[axis]);
        }
    }
    let scale = (maximum[0] - minimum[0]).max(maximum[1] - minimum[1]);
    if !(scale > 0.0 && scale.is_finite()) {
        return Err(invalid(format, line, "polygon has zero projected extent"));
    }
    for point in &mut projected {
        point[0] = (point[0] - minimum[0]) / scale;
        point[1] = (point[1] - minimum[1]) / scale;
    }
    // Predicates operate in a unit-scale, translated coordinate frame. This
    // makes their tolerance independent of world translation and uniform scale.
    let epsilon = 128.0 * f64::EPSILON;
    for a in 0..projected.len() {
        let a_next = (a + 1) % projected.len();
        for b in a + 1..projected.len() {
            let b_next = (b + 1) % projected.len();
            if a == b || a_next == b || b_next == a {
                continue;
            }
            charge_polygon_work(work, 1, limits, work_resource)?;
            if segments_intersect(
                projected[a],
                projected[a_next],
                projected[b],
                projected[b_next],
                epsilon,
            ) {
                return Err(invalid(format, line, "polygon is self-intersecting"));
            }
        }
    }
    let mut twice_area = 0.0_f64;
    for index in 0..projected.len() {
        charge_polygon_work(work, 1, limits, work_resource)?;
        let next = (index + 1) % projected.len();
        twice_area +=
            projected[index][0] * projected[next][1] - projected[next][0] * projected[index][1];
    }
    if twice_area.abs() <= epsilon {
        return Err(invalid(format, line, "polygon has zero area"));
    }
    let winding = twice_area.signum();
    let mut remaining = vec_with_capacity::<usize>(
        points.len(),
        if allocation_label == "OBJ" {
            "OBJ ear indices"
        } else {
            "PLY ear indices"
        },
    )?;
    remaining.extend(0..points.len());
    let mut triangles = vec_with_capacity::<[usize; 3]>(
        points.len() - 2,
        if allocation_label == "OBJ" {
            "OBJ ear triangulation"
        } else {
            "PLY ear triangulation"
        },
    )?;
    while remaining.len() > 3 {
        let mut ear = None;
        for local in 0..remaining.len() {
            charge_polygon_work(work, 1, limits, work_resource)?;
            let previous = remaining[(local + remaining.len() - 1) % remaining.len()];
            let current = remaining[local];
            let next = remaining[(local + 1) % remaining.len()];
            let turn = orient2d(projected[previous], projected[current], projected[next]);
            if turn * winding <= epsilon {
                continue;
            }
            let mut contains_vertex = false;
            for candidate in remaining.iter().copied() {
                if candidate == previous || candidate == current || candidate == next {
                    continue;
                }
                charge_polygon_work(work, 1, limits, work_resource)?;
                if point_in_triangle(
                    projected[candidate],
                    projected[previous],
                    projected[current],
                    projected[next],
                    winding,
                    epsilon,
                ) {
                    contains_vertex = true;
                    break;
                }
            }
            if !contains_vertex {
                ear = Some((local, [previous, current, next]));
                break;
            }
        }
        let Some((local, triangle)) = ear else {
            return Err(invalid(
                format,
                line,
                "polygon could not be triangulated without overlap",
            ));
        };
        triangles.push(triangle);
        charge_polygon_work(work, remaining.len() - local, limits, work_resource)?;
        remaining.remove(local);
    }
    triangles.push([remaining[0], remaining[1], remaining[2]]);
    Ok(triangles)
}

fn orient2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn point_in_triangle(
    point: [f64; 2],
    a: [f64; 2],
    b: [f64; 2],
    c: [f64; 2],
    winding: f64,
    epsilon: f64,
) -> bool {
    orient2d(a, b, point) * winding >= -epsilon
        && orient2d(b, c, point) * winding >= -epsilon
        && orient2d(c, a, point) * winding >= -epsilon
}

fn segments_intersect(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2], epsilon: f64) -> bool {
    let ab_c = orient2d(a, b, c);
    let ab_d = orient2d(a, b, d);
    let cd_a = orient2d(c, d, a);
    let cd_b = orient2d(c, d, b);
    if ((ab_c > epsilon && ab_d < -epsilon) || (ab_c < -epsilon && ab_d > epsilon))
        && ((cd_a > epsilon && cd_b < -epsilon) || (cd_a < -epsilon && cd_b > epsilon))
    {
        return true;
    }
    (ab_c.abs() <= epsilon && on_segment(a, b, c, epsilon))
        || (ab_d.abs() <= epsilon && on_segment(a, b, d, epsilon))
        || (cd_a.abs() <= epsilon && on_segment(c, d, a, epsilon))
        || (cd_b.abs() <= epsilon && on_segment(c, d, b, epsilon))
}

fn on_segment(a: [f64; 2], b: [f64; 2], point: [f64; 2], epsilon: f64) -> bool {
    point[0] >= a[0].min(b[0]) - epsilon
        && point[0] <= a[0].max(b[0]) + epsilon
        && point[1] >= a[1].min(b[1]) - epsilon
        && point[1] <= a[1].max(b[1]) + epsilon
}

fn export_obj(mesh: &Mesh, limits: MeshIoLimits) -> MeshIoResult<Vec<u8>> {
    let mut output = BoundedTextOutput::new(limits);
    output.push_str("# BoolCompute deterministic OBJ\n")?;
    let colors = mesh.attributes().colors_0.as_deref();
    for (index, vertex) in mesh.vertices().iter().enumerate() {
        if let Some(colors) = colors {
            let color = colors[index];
            output.push_arguments(format_args!(
                "v {} {} {} {} {} {} {}\n",
                vertex[0], vertex[1], vertex[2], color[0], color[1], color[2], color[3]
            ))?;
        } else {
            output.push_arguments(format_args!(
                "v {} {} {}\n",
                vertex[0], vertex[1], vertex[2]
            ))?;
        }
    }
    if let Some(tex_coords) = &mesh.attributes().tex_coords_0 {
        for tex_coord in tex_coords {
            output.push_arguments(format_args!("vt {} {}\n", tex_coord[0], tex_coord[1]))?;
        }
    }
    if let Some(normals) = &mesh.attributes().normals {
        for normal in normals {
            output.push_arguments(format_args!(
                "vn {} {} {}\n",
                normal[0], normal[1], normal[2]
            ))?;
        }
    }
    let has_uv = mesh.attributes().tex_coords_0.is_some();
    let has_normal = mesh.attributes().normals.is_some();
    let materials = mesh.triangle_materials();
    let mut active_material = None;
    for (triangle_index, triangle) in mesh.triangles().iter().enumerate() {
        if let Some(materials) = materials {
            let material = materials[triangle_index];
            if active_material != Some(material) {
                output.push_arguments(format_args!("usemtl boolcompute_material_{material}\n"))?;
                active_material = Some(material);
            }
        }
        output.push_str("f")?;
        for &index in triangle {
            let index = checked_obj_one_based_index(index)?;
            match (has_uv, has_normal) {
                (true, true) => {
                    output.push_arguments(format_args!(" {index}/{index}/{index}"))?;
                }
                (true, false) => output.push_arguments(format_args!(" {index}/{index}"))?,
                (false, true) => output.push_arguments(format_args!(" {index}//{index}"))?,
                (false, false) => output.push_arguments(format_args!(" {index}"))?,
            }
        }
        output.push_str("\n")?;
    }
    Ok(output.into_bytes())
}

/// A streaming formatter whose only heap storage is the returned output. It
/// checks both output and working-set limits before every growth and uses only
/// fallible reservation; primitive `Display` implementations write directly
/// into it, so OBJ/ASCII-STL export never constructs per-line `String`s.
struct BoundedTextOutput {
    output: String,
    limits: MeshIoLimits,
    error: Option<MeshIoError>,
}

impl BoundedTextOutput {
    fn new(limits: MeshIoLimits) -> Self {
        Self {
            output: String::new(),
            limits,
            error: None,
        }
    }

    fn push_arguments(&mut self, arguments: fmt::Arguments<'_>) -> MeshIoResult<()> {
        if fmt::write(self, arguments).is_ok() {
            return Ok(());
        }
        Err(self.error.take().unwrap_or(MeshIoError::AllocationFailed {
            resource: "text mesh formatting",
            requested_bytes: self.output.len(),
        }))
    }

    fn push_str(&mut self, text: &str) -> MeshIoResult<()> {
        self.append_str(text)
    }

    fn append_str(&mut self, text: &str) -> MeshIoResult<()> {
        let next =
            self.output
                .len()
                .checked_add(text.len())
                .ok_or(MeshIoError::OutputTooLarge {
                    bytes: usize::MAX,
                    limit: self.limits.max_output_bytes,
                })?;
        if next > self.limits.max_output_bytes {
            return Err(MeshIoError::OutputTooLarge {
                bytes: next,
                limit: self.limits.max_output_bytes,
            });
        }
        check_working_bytes(next, self.limits)?;

        if next > self.output.capacity() {
            // Geometric, explicitly bounded growth avoids one allocation per
            // formatted component without hiding an uncharged line buffer.
            let maximum_capacity = self
                .limits
                .max_output_bytes
                .min(self.limits.max_working_bytes);
            let desired = next
                .max(self.output.capacity().saturating_mul(2).max(256))
                .min(maximum_capacity);
            check_working_bytes(desired, self.limits)?;
            self.output
                .try_reserve_exact(desired - self.output.len())
                .map_err(|_| MeshIoError::AllocationFailed {
                    resource: "text mesh output",
                    requested_bytes: desired,
                })?;
        }
        self.output.push_str(text);
        Ok(())
    }

    fn into_bytes(self) -> Vec<u8> {
        self.output.into_bytes()
    }
}

impl fmt::Write for BoundedTextOutput {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        if self.error.is_some() {
            return Err(fmt::Error);
        }
        if let Err(error) = self.append_str(text) {
            self.error = Some(error);
            return Err(fmt::Error);
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct StlFacet {
    normal: [f32; 3],
    vertices: [[f32; 3]; 3],
}

fn stl_corner_count(facets: usize, limits: MeshIoLimits) -> MeshIoResult<usize> {
    let corners = facets.checked_mul(3).ok_or(MeshIoError::ResourceLimit {
        resource: "STL corners",
        requested: usize::MAX,
        limit: limits.max_vertices,
    })?;
    check_resource("STL corners", corners, limits.max_vertices)?;
    Ok(corners)
}

fn check_stl_working_set(facets: usize, options: MeshImportOptions) -> MeshIoResult<usize> {
    let corners = stl_corner_count(facets, options.limits)?;
    let mut total = 0_usize;
    add_vec_bytes::<StlFacet>(&mut total, facets, options.limits)?;
    add_vec_bytes::<[f32; 3]>(&mut total, corners, options.limits)?;
    if options.stl_vertices == StlVertexPolicy::TriangleSoup {
        add_vec_bytes::<[f32; 3]>(&mut total, corners, options.limits)?;
    } else {
        checked_add_bytes(
            &mut total,
            checked_mul_size::<([u32; 3], u32)>(corners)?.saturating_mul(2),
            options.limits,
        )?;
    }
    add_vec_bytes::<[u32; 3]>(&mut total, facets, options.limits)?;
    add_vec_bytes::<u32>(&mut total, corners, options.limits)?;
    add_vec_bytes::<VertexProvenance>(&mut total, corners, options.limits)?;
    add_vec_bytes::<TriangleProvenance>(&mut total, facets, options.limits)?;
    // `finish_stl_import` retains one warning only for the explicit weld
    // policy. Triangle-soup imports keep this allocation at zero.
    add_vec_bytes::<MeshIoWarning>(
        &mut total,
        usize::from(options.stl_vertices == StlVertexPolicy::WeldExact),
        options.limits,
    )?;
    add_vec_bytes::<TopologyEdgeEvent>(&mut total, facets.saturating_mul(3), options.limits)?;
    add_vec_bytes::<u8>(&mut total, corners, options.limits)?;
    Ok(corners)
}

fn preflight_ascii_stl(text: &str, limits: MeshIoLimits) -> MeshIoResult<usize> {
    let mut facets = 0_usize;
    for raw_line in text.lines() {
        check_resource("bytes in one line", raw_line.len(), limits.max_line_bytes)?;
        if raw_line
            .split_whitespace()
            .next()
            .is_some_and(|keyword| keyword.eq_ignore_ascii_case("endfacet"))
        {
            facets = facets.saturating_add(1);
            check_resource("triangles", facets, limits.max_triangles)?;
            stl_corner_count(facets, limits)?;
        }
    }
    Ok(facets)
}

fn parse_ascii_stl_f32(value: &str, format: MeshFileFormat, line: usize) -> MeshIoResult<f32> {
    // ASCII STL tokens borrow the caller-owned input. Keep malformed-input
    // errors static too: an unknown or maximal-length token must not create an
    // input-sized `format!` allocation outside `max_working_bytes`.
    let parsed = value
        .parse::<f32>()
        .map_err(|_| invalid(format, Some(line), "invalid number"))?;
    if !parsed.is_finite() {
        return Err(invalid(format, Some(line), "non-finite number"));
    }
    Ok(parsed)
}

fn import_stl_binary(bytes: &[u8], options: MeshImportOptions) -> MeshIoResult<MeshImport> {
    let format = MeshFileFormat::StlBinary;
    if bytes.len() < 84 {
        return Err(invalid(format, None, "binary STL header is truncated"));
    }
    let count = u32::from_le_bytes(bytes[80..84].try_into().expect("fixed slice")) as usize;
    check_resource("triangles", count, options.limits.max_triangles)?;
    // The triangle-soup default emits three vertices per facet. Enforce that
    // bound, and the full working-set limit, before reserving the facet payload.
    check_stl_working_set(count, options)?;
    let expected = count
        .checked_mul(50)
        .and_then(|payload| payload.checked_add(84))
        .ok_or_else(|| invalid(format, None, "binary STL size overflows address space"))?;
    if bytes.len() < expected {
        return Err(invalid(
            format,
            None,
            format!("declares {count} facets but payload is truncated"),
        ));
    }
    if options.reject_trailing_data && bytes.len() != expected {
        return Err(invalid(
            format,
            None,
            format!("{} trailing bytes", bytes.len() - expected),
        ));
    }
    let mut facets = vec_with_capacity::<StlFacet>(count, "binary STL facets")?;
    for facet_index in 0..count {
        let base = 84 + facet_index * 50;
        let normal = read_vec3(&bytes[base..base + 12]);
        let vertices = [
            read_vec3(&bytes[base + 12..base + 24]),
            read_vec3(&bytes[base + 24..base + 36]),
            read_vec3(&bytes[base + 36..base + 48]),
        ];
        if normal
            .iter()
            .chain(vertices.iter().flatten())
            .any(|v| !v.is_finite())
        {
            return Err(invalid(
                format,
                None,
                format!("facet {facet_index} contains a non-finite number"),
            ));
        }
        facets.push(StlFacet { normal, vertices });
    }
    finish_stl_import(facets, bytes.len(), format, options)
}

fn import_stl_ascii(bytes: &[u8], options: MeshImportOptions) -> MeshIoResult<MeshImport> {
    let format = MeshFileFormat::StlAscii;
    let text = std::str::from_utf8(bytes).map_err(|_| MeshIoError::InvalidUtf8)?;
    let facet_capacity = preflight_ascii_stl(text, options.limits)?;
    check_stl_working_set(facet_capacity, options)?;
    let mut facets = vec_with_capacity::<StlFacet>(facet_capacity, "ASCII STL facets")?;
    let mut pending_normal = None;
    let mut pending_vertices = [[0.0_f32; 3]; 3];
    let mut pending_vertex_count = 0_usize;
    let mut in_loop = false;
    for (line_index, raw_line) in text.lines().enumerate() {
        let line_number = line_index + 1;
        if raw_line.len() > options.limits.max_line_bytes {
            return Err(MeshIoError::ResourceLimit {
                resource: "bytes in one line",
                requested: raw_line.len(),
                limit: options.limits.max_line_bytes,
            });
        }
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let mut fields = line.split_whitespace();
        let keyword = fields.next().expect("nonempty line");
        if keyword.eq_ignore_ascii_case("solid") || keyword.eq_ignore_ascii_case("endsolid") {
            continue;
        }
        let mut arguments = [""; 4];
        let mut argument_count = 0_usize;
        for field in fields {
            if argument_count == arguments.len() {
                return Err(invalid(
                    format,
                    Some(line_number),
                    "too many fields in ASCII STL statement",
                ));
            }
            arguments[argument_count] = field;
            argument_count += 1;
        }
        if keyword.eq_ignore_ascii_case("facet") {
            if pending_normal.is_some()
                || argument_count != 4
                || !arguments[0].eq_ignore_ascii_case("normal")
            {
                return Err(invalid(format, Some(line_number), "invalid facet normal"));
            }
            pending_normal = Some([
                parse_ascii_stl_f32(arguments[1], format, line_number)?,
                parse_ascii_stl_f32(arguments[2], format, line_number)?,
                parse_ascii_stl_f32(arguments[3], format, line_number)?,
            ]);
            pending_vertex_count = 0;
        } else if keyword.eq_ignore_ascii_case("outer") {
            if pending_normal.is_none()
                || argument_count != 1
                || !arguments[0].eq_ignore_ascii_case("loop")
                || in_loop
            {
                return Err(invalid(format, Some(line_number), "invalid outer loop"));
            }
            in_loop = true;
        } else if keyword.eq_ignore_ascii_case("vertex") {
            if !in_loop || argument_count != 3 || pending_vertex_count >= 3 {
                return Err(invalid(format, Some(line_number), "invalid facet vertex"));
            }
            pending_vertices[pending_vertex_count] = [
                parse_ascii_stl_f32(arguments[0], format, line_number)?,
                parse_ascii_stl_f32(arguments[1], format, line_number)?,
                parse_ascii_stl_f32(arguments[2], format, line_number)?,
            ];
            pending_vertex_count += 1;
        } else if keyword.eq_ignore_ascii_case("endloop") {
            if !in_loop || argument_count != 0 || pending_vertex_count != 3 {
                return Err(invalid(
                    format,
                    Some(line_number),
                    "facet loop needs 3 vertices",
                ));
            }
            in_loop = false;
        } else if keyword.eq_ignore_ascii_case("endfacet") {
            if argument_count != 0 || in_loop || pending_vertex_count != 3 {
                return Err(invalid(format, Some(line_number), "incomplete facet"));
            }
            check_resource(
                "triangles",
                facets.len().saturating_add(1),
                options.limits.max_triangles,
            )?;
            // Keep this incremental check even after the allocation-free
            // preflight so parser changes cannot reintroduce late failure.
            stl_corner_count(facets.len().saturating_add(1), options.limits)?;
            let normal = pending_normal.take().ok_or_else(|| {
                invalid(format, Some(line_number), "endfacet without facet normal")
            })?;
            facets.push(StlFacet {
                normal,
                vertices: pending_vertices,
            });
            pending_vertex_count = 0;
        } else {
            return Err(invalid(
                format,
                Some(line_number),
                "unexpected ASCII STL keyword",
            ));
        }
    }
    if pending_normal.is_some() || in_loop || pending_vertex_count != 0 {
        return Err(invalid(format, None, "ASCII STL ends inside a facet"));
    }
    finish_stl_import(facets, bytes.len(), format, options)
}

fn finish_stl_import(
    facets: Vec<StlFacet>,
    input_bytes: usize,
    format: MeshFileFormat,
    options: MeshImportOptions,
) -> MeshIoResult<MeshImport> {
    let facet_count = facets.len();
    let max_source_vertices = check_stl_working_set(facet_count, options)?;
    let mut vertices = vec_with_capacity::<[f32; 3]>(max_source_vertices, "STL output vertices")?;
    let normal_capacity = if options.stl_vertices == StlVertexPolicy::TriangleSoup {
        max_source_vertices
    } else {
        0
    };
    let mut normals = vec_with_capacity::<[f32; 3]>(normal_capacity, "STL output normals")?;
    let mut triangles = vec_with_capacity::<[u32; 3]>(facet_count, "STL triangles")?;
    let mut source_corner_to_output_vertex =
        vec_with_capacity::<u32>(max_source_vertices, "STL corner provenance")?;
    let mut output_vertex_sources =
        vec_with_capacity::<VertexProvenance>(max_source_vertices, "STL vertex provenance")?;
    let mut output_triangle_sources =
        vec_with_capacity::<TriangleProvenance>(facet_count, "STL triangle provenance")?;
    let exact_capacity = if options.stl_vertices == StlVertexPolicy::WeldExact {
        max_source_vertices
    } else {
        0
    };
    let mut exact_map = hash_map_with_capacity::<[u32; 3], u32>(exact_capacity, "STL weld map")?;
    for (facet_index, facet) in facets.iter().enumerate() {
        let mut triangle = [0_u32; 3];
        for (corner, vertex) in facet.vertices.iter().enumerate() {
            let source_corner = facet_index * 3 + corner;
            let output = match options.stl_vertices {
                StlVertexPolicy::TriangleSoup => {
                    let output =
                        u32::try_from(vertices.len()).map_err(|_| MeshIoError::ResourceLimit {
                            resource: "vertices addressable by u32",
                            requested: vertices.len().saturating_add(1),
                            limit: u32::MAX as usize,
                        })?;
                    vertices.push(*vertex);
                    normals.push(facet.normal);
                    output_vertex_sources.push(VertexProvenance {
                        source_position: source_corner as u64,
                        source_tex_coord: None,
                        source_normal: Some(facet_index as u64),
                        first_source_corner: Some(source_corner as u64),
                    });
                    output
                }
                StlVertexPolicy::WeldExact => {
                    let key = [
                        vertex[0].to_bits(),
                        vertex[1].to_bits(),
                        vertex[2].to_bits(),
                    ];
                    if let Some(output) = exact_map.get(&key) {
                        *output
                    } else {
                        let output = u32::try_from(vertices.len()).map_err(|_| {
                            MeshIoError::ResourceLimit {
                                resource: "vertices addressable by u32",
                                requested: vertices.len().saturating_add(1),
                                limit: u32::MAX as usize,
                            }
                        })?;
                        vertices.push(*vertex);
                        output_vertex_sources.push(VertexProvenance {
                            source_position: source_corner as u64,
                            source_tex_coord: None,
                            source_normal: None,
                            first_source_corner: Some(source_corner as u64),
                        });
                        exact_map.insert(key, output);
                        output
                    }
                }
            };
            triangle[corner] = output;
            source_corner_to_output_vertex.push(output);
        }
        triangles.push(triangle);
        output_triangle_sources.push(TriangleProvenance {
            source_face: facet_index as u64,
            triangle_in_source_face: 0,
        });
    }
    let warning_capacity = usize::from(options.stl_vertices == StlVertexPolicy::WeldExact);
    let mut warnings = vec_with_capacity::<MeshIoWarning>(warning_capacity, "STL warnings")?;
    let normals = match options.stl_vertices {
        StlVertexPolicy::TriangleSoup => Some(normals),
        StlVertexPolicy::WeldExact => {
            warnings.push(MeshIoWarning::StlFacetNormalsDroppedByWeld);
            None
        }
    };
    let mesh = Mesh::new_with_attributes(
        vertices,
        triangles,
        MeshAttributes {
            normals,
            ..MeshAttributes::default()
        },
        None,
    )
    .map_err(|error| MeshIoError::MeshConstruction(error.to_string()))?;
    // Release the decoded facet payload before topology scratch is allocated.
    drop(facets);
    finish_import(
        mesh,
        format,
        input_bytes,
        max_source_vertices,
        facet_count,
        source_corner_to_output_vertex,
        output_vertex_sources,
        output_triangle_sources,
        Vec::new(),
        None,
        warnings,
        options.limits,
    )
}

fn export_stl_binary(mesh: &Mesh, limits: MeshIoLimits) -> MeshIoResult<Vec<u8>> {
    let count = u32::try_from(mesh.triangle_count()).map_err(|_| MeshIoError::ResourceLimit {
        resource: "binary STL triangles",
        requested: mesh.triangle_count(),
        limit: u32::MAX as usize,
    })?;
    let output_size = mesh
        .triangle_count()
        .checked_mul(50)
        .and_then(|payload| payload.checked_add(84))
        .ok_or(MeshIoError::OutputTooLarge {
            bytes: usize::MAX,
            limit: limits.max_output_bytes,
        })?;
    if output_size > limits.max_output_bytes {
        return Err(MeshIoError::OutputTooLarge {
            bytes: output_size,
            limit: limits.max_output_bytes,
        });
    }
    check_working_bytes(output_size, limits)?;
    let mut output = vec_with_capacity::<u8>(output_size, "binary STL output")?;
    let mut header = [0_u8; 80];
    let label = b"BoolCompute deterministic binary STL";
    header[..label.len()].copy_from_slice(label);
    output.extend_from_slice(&header);
    output.extend_from_slice(&count.to_le_bytes());
    for &triangle in mesh.triangles() {
        let vertices = triangle.map(|index| mesh.vertices()[index as usize]);
        let normal = geometric_normal(vertices);
        for value in normal.into_iter().chain(vertices.into_iter().flatten()) {
            output.extend_from_slice(&value.to_le_bytes());
        }
        output.extend_from_slice(&0_u16.to_le_bytes());
    }
    Ok(output)
}

fn export_stl_ascii(mesh: &Mesh, limits: MeshIoLimits) -> MeshIoResult<Vec<u8>> {
    let mut output = BoundedTextOutput::new(limits);
    output.push_str("solid BoolCompute\n")?;
    for &triangle in mesh.triangles() {
        let vertices = triangle.map(|index| mesh.vertices()[index as usize]);
        let normal = geometric_normal(vertices);
        output.push_arguments(format_args!(
            "  facet normal {} {} {}\n",
            normal[0], normal[1], normal[2]
        ))?;
        output.push_str("    outer loop\n")?;
        for vertex in vertices {
            output.push_arguments(format_args!(
                "      vertex {} {} {}\n",
                vertex[0], vertex[1], vertex[2]
            ))?;
        }
        output.push_str("    endloop\n  endfacet\n")?;
    }
    output.push_str("endsolid BoolCompute\n")?;
    Ok(output.into_bytes())
}

fn geometric_normal(vertices: [[f32; 3]; 3]) -> [f32; 3] {
    let a = vertices[0].map(f64::from);
    let b = vertices[1].map(f64::from);
    let c = vertices[2].map(f64::from);
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let mut normal = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    let length = normal.iter().map(|value| value * value).sum::<f64>().sqrt();
    if length > 0.0 && length.is_finite() {
        for value in &mut normal {
            *value /= length;
        }
    }
    normal.map(|value| value as f32)
}

fn read_vec3(bytes: &[u8]) -> [f32; 3] {
    [
        f32::from_le_bytes(bytes[0..4].try_into().expect("fixed slice")),
        f32::from_le_bytes(bytes[4..8].try_into().expect("fixed slice")),
        f32::from_le_bytes(bytes[8..12].try_into().expect("fixed slice")),
    ]
}

fn export_boolcompute_binary(mesh: &Mesh, limits: MeshIoLimits) -> MeshIoResult<Vec<u8>> {
    let flags = mesh_channel_flags(mesh);
    let payload_bytes = boolcompute_payload_size(mesh.vertex_count(), mesh.triangle_count(), flags)
        .ok_or(MeshIoError::OutputTooLarge {
            bytes: usize::MAX,
            limit: limits.max_output_bytes,
        })?;
    let output_bytes =
        CRATER_HEADER_BYTES
            .checked_add(payload_bytes)
            .ok_or(MeshIoError::OutputTooLarge {
                bytes: usize::MAX,
                limit: limits.max_output_bytes,
            })?;
    if output_bytes > limits.max_output_bytes {
        return Err(MeshIoError::OutputTooLarge {
            bytes: output_bytes,
            limit: limits.max_output_bytes,
        });
    }
    check_working_bytes(output_bytes, limits)?;
    let mut output = vec_with_capacity::<u8>(output_bytes, "BoolCompute binary output")?;
    // BCMESH02 changes checksum semantics: the magic/version and every semantic
    // header field (all bytes except the checksum slot itself), plus the payload,
    // are protected. BCMESH01 remains import-only compatibility below.
    output.extend_from_slice(CRATER_MAGIC_V2);
    output.extend_from_slice(&flags.to_le_bytes());
    output.extend_from_slice(&(mesh.vertex_count() as u64).to_le_bytes());
    output.extend_from_slice(&(mesh.triangle_count() as u64).to_le_bytes());
    output.extend_from_slice(&(payload_bytes as u64).to_le_bytes());
    output.extend_from_slice(&0_u32.to_le_bytes());
    output.extend_from_slice(&0_u32.to_le_bytes());
    append_vec_f32(&mut output, mesh.vertices());
    for triangle in mesh.triangles() {
        for index in triangle {
            output.extend_from_slice(&index.to_le_bytes());
        }
    }
    if let Some(values) = &mesh.attributes().normals {
        append_vec_f32(&mut output, values);
    }
    if let Some(values) = &mesh.attributes().tangents {
        append_vec_f32(&mut output, values);
    }
    if let Some(values) = &mesh.attributes().tex_coords_0 {
        append_vec_f32(&mut output, values);
    }
    if let Some(values) = &mesh.attributes().colors_0 {
        append_vec_f32(&mut output, values);
    }
    if let Some(materials) = mesh.triangle_materials() {
        for material in materials {
            output.extend_from_slice(&material.to_le_bytes());
        }
    }
    debug_assert_eq!(output.len(), output_bytes);
    let checksum = boolcompute_v2_checksum(&output);
    output[36..40].copy_from_slice(&checksum.to_le_bytes());
    Ok(output)
}

fn import_boolcompute_binary(bytes: &[u8], options: MeshImportOptions) -> MeshIoResult<MeshImport> {
    let format = MeshFileFormat::CraterBinary;
    if bytes.len() < CRATER_HEADER_BYTES {
        return Err(invalid(format, None, "header is truncated"));
    }
    if !bytes.starts_with(CRATER_MAGIC_V1) && !bytes.starts_with(CRATER_MAGIC_V2) {
        if bytes.starts_with(CRATER_MAGIC_PREFIX) {
            let version = bytes.get(6..8).unwrap_or_default();
            return Err(invalid(
                format,
                None,
                format!(
                    "unsupported BoolCompute mesh format version {:?}",
                    String::from_utf8_lossy(version)
                ),
            ));
        }
        return Err(invalid(format, None, "magic is invalid"));
    }
    let flags = read_u32(bytes, 8);
    if flags & !KNOWN_CHANNELS != 0 {
        return Err(invalid(
            format,
            None,
            format!("unknown channel flags {flags:#x}"),
        ));
    }
    let vertex_count = read_count(bytes, 12, "vertices", options.limits.max_vertices)?;
    let triangle_count = read_count(bytes, 20, "triangles", options.limits.max_triangles)?;
    let declared_payload = read_usize_u64(bytes, 28, format, "payload byte count")?;
    let checksum = read_u32(bytes, 36);
    let reserved = read_u32(bytes, 40);
    if reserved != 0 {
        return Err(invalid(format, None, "reserved header field must be zero"));
    }
    let expected_payload = boolcompute_payload_size(vertex_count, triangle_count, flags)
        .ok_or_else(|| invalid(format, None, "payload size overflows address space"))?;
    if declared_payload != expected_payload {
        return Err(invalid(
            format,
            None,
            format!("declared payload {declared_payload} does not match {expected_payload}"),
        ));
    }
    let expected_total = CRATER_HEADER_BYTES
        .checked_add(expected_payload)
        .ok_or_else(|| invalid(format, None, "total size overflows address space"))?;
    if bytes.len() < expected_total {
        return Err(invalid(format, None, "payload is truncated"));
    }
    if options.reject_trailing_data && bytes.len() != expected_total {
        return Err(invalid(
            format,
            None,
            format!("{} trailing bytes", bytes.len() - expected_total),
        ));
    }
    let payload = &bytes[CRATER_HEADER_BYTES..expected_total];
    let actual_checksum = if bytes.starts_with(CRATER_MAGIC_V1) {
        // Safely detectable legacy compatibility. Version 1 protected only the
        // payload, so callers requiring authenticated counts/flags must reject
        // old containers before calling this compatibility importer.
        crc32(payload)
    } else {
        boolcompute_v2_checksum(&bytes[..expected_total])
    };
    if actual_checksum != checksum {
        return Err(invalid(format, None, "header/payload checksum mismatch"));
    }
    check_boolcompute_working_set(vertex_count, triangle_count, flags, options.limits)?;
    let mut cursor = 0_usize;
    let vertices = read_f32_arrays::<3>(payload, &mut cursor, vertex_count)?;
    let mut triangles = vec_with_capacity::<[u32; 3]>(triangle_count, "BoolCompute triangles")?;
    for _ in 0..triangle_count {
        triangles.push([
            read_payload_u32(payload, &mut cursor),
            read_payload_u32(payload, &mut cursor),
            read_payload_u32(payload, &mut cursor),
        ]);
    }
    let normals = (flags & CHANNEL_NORMALS != 0)
        .then(|| read_f32_arrays::<3>(payload, &mut cursor, vertex_count))
        .transpose()?;
    let tangents = (flags & CHANNEL_TANGENTS != 0)
        .then(|| read_f32_arrays::<4>(payload, &mut cursor, vertex_count))
        .transpose()?;
    let tex_coords_0 = (flags & CHANNEL_TEX_COORDS != 0)
        .then(|| read_f32_arrays::<2>(payload, &mut cursor, vertex_count))
        .transpose()?;
    let colors_0 = (flags & CHANNEL_COLORS != 0)
        .then(|| read_f32_arrays::<4>(payload, &mut cursor, vertex_count))
        .transpose()?;
    let triangle_materials = if flags & CHANNEL_MATERIALS != 0 {
        let mut materials = vec_with_capacity::<u32>(triangle_count, "BoolCompute materials")?;
        materials.extend((0..triangle_count).map(|_| read_payload_u32(payload, &mut cursor)));
        Some(materials)
    } else {
        None
    };
    debug_assert_eq!(cursor, payload.len());
    let mesh = Mesh::new_with_attributes(
        vertices,
        triangles,
        MeshAttributes {
            normals,
            tangents,
            tex_coords_0,
            colors_0,
        },
        triangle_materials,
    )
    .map_err(|error| MeshIoError::MeshConstruction(error.to_string()))?;
    let mut source_corner_to_output_vertex = vec_with_capacity::<u32>(
        mesh.triangle_count().saturating_mul(3),
        "BoolCompute corner provenance",
    )?;
    source_corner_to_output_vertex.extend(
        mesh.triangles()
            .iter()
            .flat_map(|triangle| triangle.iter().copied()),
    );
    let mut output_vertex_sources = vec_with_capacity::<VertexProvenance>(
        mesh.vertex_count(),
        "BoolCompute vertex provenance",
    )?;
    output_vertex_sources.extend((0..mesh.vertex_count()).map(|index| {
        VertexProvenance {
            source_position: index as u64,
            source_tex_coord: mesh
                .attributes()
                .tex_coords_0
                .as_ref()
                .map(|_| index as u64),
            source_normal: mesh.attributes().normals.as_ref().map(|_| index as u64),
            first_source_corner: None,
        }
    }));
    let mut output_triangle_sources = vec_with_capacity::<TriangleProvenance>(
        mesh.triangle_count(),
        "BoolCompute triangle provenance",
    )?;
    output_triangle_sources.extend((0..mesh.triangle_count()).map(|index| TriangleProvenance {
        source_face: index as u64,
        triangle_in_source_face: 0,
    }));
    finish_import(
        mesh,
        format,
        bytes.len(),
        vertex_count,
        triangle_count,
        source_corner_to_output_vertex,
        output_vertex_sources,
        output_triangle_sources,
        Vec::new(),
        None,
        Vec::new(),
        options.limits,
    )
}

fn mesh_channel_flags(mesh: &Mesh) -> u32 {
    let attributes = mesh.attributes();
    let mut flags = 0;
    if attributes.normals.is_some() {
        flags |= CHANNEL_NORMALS;
    }
    if attributes.tangents.is_some() {
        flags |= CHANNEL_TANGENTS;
    }
    if attributes.tex_coords_0.is_some() {
        flags |= CHANNEL_TEX_COORDS;
    }
    if attributes.colors_0.is_some() {
        flags |= CHANNEL_COLORS;
    }
    if mesh.triangle_materials().is_some() {
        flags |= CHANNEL_MATERIALS;
    }
    flags
}

fn boolcompute_payload_size(vertices: usize, triangles: usize, flags: u32) -> Option<usize> {
    let vertex_stride = 12
        + if flags & CHANNEL_NORMALS != 0 { 12 } else { 0 }
        + if flags & CHANNEL_TANGENTS != 0 { 16 } else { 0 }
        + if flags & CHANNEL_TEX_COORDS != 0 {
            8
        } else {
            0
        }
        + if flags & CHANNEL_COLORS != 0 { 16 } else { 0 };
    let triangle_stride = 12 + if flags & CHANNEL_MATERIALS != 0 { 4 } else { 0 };
    vertices
        .checked_mul(vertex_stride)?
        .checked_add(triangles.checked_mul(triangle_stride)?)
}

fn check_boolcompute_working_set(
    vertices: usize,
    triangles: usize,
    flags: u32,
    limits: MeshIoLimits,
) -> MeshIoResult<()> {
    let mut total = 0_usize;
    add_vec_bytes::<[f32; 3]>(&mut total, vertices, limits)?;
    add_vec_bytes::<[u32; 3]>(&mut total, triangles, limits)?;
    if flags & CHANNEL_NORMALS != 0 {
        add_vec_bytes::<[f32; 3]>(&mut total, vertices, limits)?;
    }
    if flags & CHANNEL_TANGENTS != 0 {
        add_vec_bytes::<[f32; 4]>(&mut total, vertices, limits)?;
    }
    if flags & CHANNEL_TEX_COORDS != 0 {
        add_vec_bytes::<[f32; 2]>(&mut total, vertices, limits)?;
    }
    if flags & CHANNEL_COLORS != 0 {
        add_vec_bytes::<[f32; 4]>(&mut total, vertices, limits)?;
    }
    if flags & CHANNEL_MATERIALS != 0 {
        add_vec_bytes::<u32>(&mut total, triangles, limits)?;
    }
    add_vec_bytes::<u32>(&mut total, triangles.saturating_mul(3), limits)?;
    add_vec_bytes::<VertexProvenance>(&mut total, vertices, limits)?;
    add_vec_bytes::<TriangleProvenance>(&mut total, triangles, limits)?;
    add_vec_bytes::<TopologyEdgeEvent>(&mut total, triangles.saturating_mul(3), limits)?;
    add_vec_bytes::<u8>(&mut total, vertices, limits)
}

fn append_vec_f32<const N: usize>(output: &mut Vec<u8>, values: &[[f32; N]]) {
    for value in values {
        for component in value {
            output.extend_from_slice(&component.to_le_bytes());
        }
    }
}

fn read_count(
    bytes: &[u8],
    offset: usize,
    resource: &'static str,
    limit: usize,
) -> MeshIoResult<usize> {
    let count = read_usize_u64(bytes, offset, MeshFileFormat::CraterBinary, resource)?;
    check_resource(resource, count, limit)?;
    Ok(count)
}

fn read_usize_u64(
    bytes: &[u8],
    offset: usize,
    format: MeshFileFormat,
    label: &str,
) -> MeshIoResult<usize> {
    let value = u64::from_le_bytes(bytes[offset..offset + 8].try_into().expect("fixed slice"));
    usize::try_from(value)
        .map_err(|_| invalid(format, None, format!("{label} exceeds address space")))
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("fixed slice"))
}

fn read_payload_u32(payload: &[u8], cursor: &mut usize) -> u32 {
    let value = u32::from_le_bytes(
        payload[*cursor..*cursor + 4]
            .try_into()
            .expect("prevalidated payload"),
    );
    *cursor += 4;
    value
}

fn read_f32_arrays<const N: usize>(
    payload: &[u8],
    cursor: &mut usize,
    count: usize,
) -> MeshIoResult<Vec<[f32; N]>> {
    let mut values = vec_with_capacity::<[f32; N]>(count, "BoolCompute float channel")?;
    values.extend(
        (0..count)
            .map(|_| std::array::from_fn(|_| f32::from_bits(read_payload_u32(payload, cursor)))),
    );
    Ok(values)
}

fn crc32(bytes: &[u8]) -> u32 {
    !crc32_update(!0_u32, bytes)
}

fn crc32_update(mut crc: u32, bytes: &[u8]) -> u32 {
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320_u32 & (0_u32.wrapping_sub(crc & 1)));
        }
    }
    crc
}

fn boolcompute_v2_checksum(bytes: &[u8]) -> u32 {
    debug_assert!(bytes.len() >= CRATER_HEADER_BYTES);
    let crc = crc32_update(!0_u32, &bytes[..36]);
    let crc = crc32_update(crc, &bytes[40..]);
    !crc
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct TopologyEdgeEvent {
    key: u64,
    forward: bool,
}

fn check_final_import_working_set(
    mesh: &Mesh,
    source_corner_to_output_vertex: &[u32],
    output_vertex_sources: &[VertexProvenance],
    output_triangle_sources: &[TriangleProvenance],
    materials: &[MaterialMapping],
    warnings: &[MeshIoWarning],
    limits: MeshIoLimits,
) -> MeshIoResult<()> {
    let mut total = 0_usize;
    add_vec_bytes::<[f32; 3]>(&mut total, mesh.vertex_count(), limits)?;
    add_vec_bytes::<[u32; 3]>(&mut total, mesh.triangle_count(), limits)?;
    if mesh.attributes().normals.is_some() {
        add_vec_bytes::<[f32; 3]>(&mut total, mesh.vertex_count(), limits)?;
    }
    if mesh.attributes().tangents.is_some() {
        add_vec_bytes::<[f32; 4]>(&mut total, mesh.vertex_count(), limits)?;
    }
    if mesh.attributes().tex_coords_0.is_some() {
        add_vec_bytes::<[f32; 2]>(&mut total, mesh.vertex_count(), limits)?;
    }
    if mesh.attributes().colors_0.is_some() {
        add_vec_bytes::<[f32; 4]>(&mut total, mesh.vertex_count(), limits)?;
    }
    if mesh.triangle_materials().is_some() {
        add_vec_bytes::<u32>(&mut total, mesh.triangle_count(), limits)?;
    }
    add_vec_bytes::<u32>(&mut total, source_corner_to_output_vertex.len(), limits)?;
    add_vec_bytes::<VertexProvenance>(&mut total, output_vertex_sources.len(), limits)?;
    add_vec_bytes::<TriangleProvenance>(&mut total, output_triangle_sources.len(), limits)?;
    add_vec_bytes::<MaterialMapping>(&mut total, materials.len(), limits)?;
    let material_name_bytes = materials.iter().try_fold(0_usize, |bytes, mapping| {
        bytes.checked_add(mapping.name.len())
    });
    checked_add_bytes(
        &mut total,
        material_name_bytes.ok_or(MeshIoError::ResourceLimit {
            resource: "working bytes",
            requested: usize::MAX,
            limit: limits.max_working_bytes,
        })?,
        limits,
    )?;
    add_vec_bytes::<MeshIoWarning>(&mut total, warnings.len(), limits)?;
    let warning_string_bytes = warnings.iter().try_fold(0_usize, |bytes, warning| {
        let additional = match warning {
            MeshIoWarning::ObjStatementIgnored(keyword) => keyword.len(),
            MeshIoWarning::PlyElementIgnored(name) => name.len(),
            MeshIoWarning::PlyPropertyIgnored { element, property } => {
                element.len().saturating_add(property.len())
            }
            _ => 0,
        };
        bytes.checked_add(additional)
    });
    checked_add_bytes(
        &mut total,
        warning_string_bytes.ok_or(MeshIoError::ResourceLimit {
            resource: "working bytes",
            requested: usize::MAX,
            limit: limits.max_working_bytes,
        })?,
        limits,
    )?;
    add_vec_bytes::<TopologyEdgeEvent>(
        &mut total,
        mesh.triangle_count().saturating_mul(3),
        limits,
    )?;
    add_vec_bytes::<u8>(&mut total, mesh.vertex_count(), limits)
}

fn bounded_topology_report(mesh: &Mesh) -> MeshIoResult<TopologyReport> {
    let mut events = vec_with_capacity::<TopologyEdgeEvent>(
        mesh.triangle_count().saturating_mul(3),
        "topology edge events",
    )?;
    let mut referenced = vec_with_capacity::<u8>(mesh.vertex_count(), "topology vertex marks")?;
    referenced.resize(mesh.vertex_count(), 0);
    let mut report = TopologyReport {
        vertex_count: mesh.vertex_count(),
        triangle_count: mesh.triangle_count(),
        ..TopologyReport::default()
    };
    for &[a, b, c] in mesh.triangles() {
        referenced[a as usize] = 1;
        referenced[b as usize] = 1;
        referenced[c as usize] = 1;
        let pa = mesh.vertices()[a as usize].map(f64::from);
        let pb = mesh.vertices()[b as usize].map(f64::from);
        let pc = mesh.vertices()[c as usize].map(f64::from);
        let ab = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let ac = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
        let cross = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        let normal_squared = cross.iter().map(|value| value * value).sum::<f64>();
        let ab_squared = ab.iter().map(|value| value * value).sum::<f64>();
        let ac_squared = ac.iter().map(|value| value * value).sum::<f64>();
        if a == b || b == c || c == a || normal_squared <= ab_squared * ac_squared * 1.0e-12 {
            report.degenerate_triangles += 1;
        }
        let [va, vb, vc] = if a <= b && a <= c {
            [pa, pb, pc]
        } else if b <= c {
            [pb, pc, pa]
        } else {
            [pc, pa, pb]
        };
        let vb_cross_vc = [
            vb[1] * vc[2] - vb[2] * vc[1],
            vb[2] * vc[0] - vb[0] * vc[2],
            vb[0] * vc[1] - vb[1] * vc[0],
        ];
        report.signed_volume +=
            (va[0] * vb_cross_vc[0] + va[1] * vb_cross_vc[1] + va[2] * vb_cross_vc[2]) / 6.0;
        for (from, to) in [(a, b), (b, c), (c, a)] {
            let (low, high) = if from < to { (from, to) } else { (to, from) };
            events.push(TopologyEdgeEvent {
                key: (u64::from(low) << 32) | u64::from(high),
                forward: from < to,
            });
        }
    }
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    {
        use rayon::prelude::*;
        if events.len() >= 128 * 1024 {
            events.par_sort_unstable_by_key(|event| event.key);
        } else {
            events.sort_unstable_by_key(|event| event.key);
        }
    }
    #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
    events.sort_unstable_by_key(|event| event.key);
    let mut start = 0_usize;
    while start < events.len() {
        let key = events[start].key;
        let mut end = start;
        let mut balance = 0_i64;
        while end < events.len() && events[end].key == key {
            balance += if events[end].forward { 1 } else { -1 };
            end += 1;
        }
        match end - start {
            1 => report.boundary_edges += 1,
            2 if balance != 0 => report.orientation_conflicts += 1,
            2 => {}
            _ => report.non_manifold_edges += 1,
        }
        start = end;
    }
    report.unreferenced_vertices = referenced.iter().filter(|&&value| value == 0).count();
    Ok(report)
}

#[allow(clippy::too_many_arguments)]
fn finish_import(
    mesh: Mesh,
    format: MeshFileFormat,
    input_bytes: usize,
    source_positions: usize,
    source_faces: usize,
    source_corner_to_output_vertex: Vec<u32>,
    output_vertex_sources: Vec<VertexProvenance>,
    output_triangle_sources: Vec<TriangleProvenance>,
    materials: Vec<MaterialMapping>,
    unassigned_material_id: Option<u32>,
    warnings: Vec<MeshIoWarning>,
    limits: MeshIoLimits,
) -> MeshIoResult<MeshImport> {
    check_final_import_working_set(
        &mesh,
        &source_corner_to_output_vertex,
        &output_vertex_sources,
        &output_triangle_sources,
        &materials,
        &warnings,
        limits,
    )?;
    let topology = bounded_topology_report(&mesh)?;
    let report = MeshImportReport {
        format,
        input_bytes,
        source_positions,
        source_faces,
        output_vertices: mesh.vertex_count(),
        output_triangles: mesh.triangle_count(),
        preserved_channels: AttributeChannels::from_mesh(&mesh),
        topology,
        source_corner_to_output_vertex,
        output_vertex_sources,
        output_triangle_sources,
        materials,
        unassigned_material_id,
        warnings,
    };
    Ok(MeshImport { mesh, report })
}

#[cfg(test)]
mod ply_corner_reservation_tests {
    use super::*;

    fn ply(format: MeshFileFormat, vertices: &[[f32; 3]], faces: &[Vec<u32>]) -> Vec<u8> {
        let encoding = match format {
            MeshFileFormat::PlyAscii => "ascii",
            MeshFileFormat::PlyBinaryLittleEndian => "binary_little_endian",
            _ => unreachable!("test writes ascii or little-endian PLY"),
        };
        let mut bytes = format!(
            "ply\nformat {encoding} 1.0\nelement vertex {}\nproperty float x\nproperty float y\n\
             property float z\nelement face {}\nproperty list uchar uint vertex_indices\nend_header\n",
            vertices.len(),
            faces.len(),
        )
        .into_bytes();
        if format == MeshFileFormat::PlyAscii {
            for vertex in vertices {
                bytes.extend(format!("{} {} {}\n", vertex[0], vertex[1], vertex[2]).bytes());
            }
            for face in faces {
                bytes.extend(face.len().to_string().bytes());
                for index in face {
                    bytes.extend(format!(" {index}").bytes());
                }
                bytes.push(b'\n');
            }
        } else {
            for vertex in vertices {
                bytes.extend(vertex.iter().flat_map(|value| value.to_le_bytes()));
            }
            for face in faces {
                bytes.push(face.len() as u8);
                bytes.extend(face.iter().flat_map(|index| index.to_le_bytes()));
            }
        }
        bytes
    }

    /// A convex planar fan of `faces` polygons around vertex 0, with the
    /// corner counts cycling through `sizes`.
    fn fan(faces: usize, sizes: &[usize]) -> (Vec<[f32; 3]>, Vec<Vec<u32>>) {
        let corners: usize = (0..faces).map(|face| sizes[face % sizes.len()] - 2).sum();
        let mut vertices = vec![[0.0, 0.0, 0.0]];
        for index in 0..=corners {
            let angle = index as f32 / (corners + 1) as f32 * 3.0;
            vertices.push([angle.cos(), angle.sin(), 0.0]);
        }
        let mut next = 1_u32;
        let polygons = (0..faces)
            .map(|face| {
                let size = sizes[face % sizes.len()] as u32;
                let mut polygon = vec![0];
                polygon.extend(next..next + size - 1);
                next += size - 2;
                polygon
            })
            .collect();
        (vertices, polygons)
    }

    #[test]
    fn reserved_corners_import_equals_per_face_growth() {
        for format in [MeshFileFormat::PlyAscii, MeshFileFormat::PlyBinaryLittleEndian] {
            for (faces, sizes) in [
                (1_usize, &[3_usize][..]),
                (700, &[3][..]),
                (700, &[4][..]),
                (1_500, &[3, 4, 5, 3, 7][..]),
                (300, &[9, 3][..]),
            ] {
                let (vertices, polygons) = fan(faces, sizes);
                let bytes = ply(format, &vertices, &polygons);
                let options = MeshImportOptions::default();
                let before = import_ply_with_corner_growth(&bytes, format, options, false).unwrap();
                let after = import_ply(&bytes, format, options).unwrap();
                assert_eq!(format!("{before:?}"), format!("{after:?}"), "{faces} {sizes:?}");
                let corners: usize = polygons.iter().map(Vec::len).sum();
                assert_eq!(after.report.source_corner_to_output_vertex.len(), corners);
                // The report's vector holds no spare capacity, as before.
                assert_eq!(
                    after.report.source_corner_to_output_vertex.capacity(),
                    before.report.source_corner_to_output_vertex.capacity(),
                );
            }
        }
    }

    #[test]
    fn reserved_corners_keep_working_set_limit_outcomes() {
        // Limits from generous down to too small: each import succeeds or
        // fails exactly as it did with one reservation per face.
        let (vertices, polygons) = fan(400, &[3, 4, 6]);
        let format = MeshFileFormat::PlyBinaryLittleEndian;
        let bytes = ply(format, &vertices, &polygons);
        let mut outcomes = [0_usize; 2];
        for max_working_bytes in (1..800).map(|step| step * 256).chain([1 << 20, 1 << 24]) {
            let mut options = MeshImportOptions::default();
            options.limits.max_working_bytes = max_working_bytes;
            let before = import_ply_with_corner_growth(&bytes, format, options, false);
            let after = import_ply(&bytes, format, options);
            assert_eq!(
                format!("{before:?}"),
                format!("{after:?}"),
                "max_working_bytes {max_working_bytes}"
            );
            outcomes[usize::from(after.is_ok())] += 1;
        }
        assert!(outcomes[0] > 0 && outcomes[1] > 0, "{outcomes:?}");
    }
}
