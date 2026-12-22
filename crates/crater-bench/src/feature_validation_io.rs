//! Exact sidecar formats used to certify cross-library feature benchmarks.

use std::error::Error;
use std::fs;
use std::path::Path;

use crater::{
    ClosestPoint, ElementReindexMap, Mesh, MeshElementSource, Ray, RayHit,
    SubdivisionTriangleProvenance, SubdivisionVertexOrigin, Vec3,
};
use sha2::{Digest, Sha256};

pub type AnyResult<T> = Result<T, Box<dyn Error>>;

pub const QUERY_COUNT: usize = 4_096;
pub const QUERY_FORMAT: &str = "raw-ordered-xyz-f32le-v1";
pub const RAY_QUERY_FORMAT: &str = "raw-ordered-origin-direction-max-f32le-v1";
pub const VALIDATION_FORMAT: &str = "BCV1-kind-u32-count-u64-payload-le-v1";
pub const INPUT_HASH_ALGORITHM: &str = "sha256-indexed-f32le-u32le-v1";
pub const QUERY_HASH_ALGORITHM: &str = "sha256-tag-count-payload-v1";
pub const RAY_QUERY_HASH_ALGORITHM: &str = "sha256-tag-count-payload-v1";
pub const OUTPUT_HASH_ALGORITHM: &str = "sha256-BCV1-file-v1";

const VALIDATION_MAGIC: [u8; 4] = *b"BCV1";
const QUERY_HASH_TAG: &[u8] = b"bc-query-grid-v1\0";
const RAY_QUERY_HASH_TAG: &[u8] = b"bc-ray-grid-v1\0";

#[derive(Clone, Debug)]
pub struct QuerySidecar {
    pub points: Vec<Vec3>,
    pub sha256: String,
}

#[derive(Clone, Copy, Debug)]
pub struct RayQuery {
    pub ray: Ray,
    pub max_distance: f32,
}

#[derive(Clone, Debug)]
pub struct RayQuerySidecar {
    pub rays: Vec<RayQuery>,
    pub sha256: String,
}

#[derive(Clone, Copy, Debug)]
#[repr(u32)]
pub enum ValidationKind {
    Nearest = 1,
    Components = 2,
    Normals = 3,
    Scalars = 4,
    CanonicalFaceSoup = 5,
    CanonicalPointSet = 6,
    RayFirstHits = 7,
    PointCloudNearest = 8,
    OrderedMeshCopyDigest = 9,
    OrderedMidpointSubdivisionDigest = 10,
    VertexNeighborhoods = 11,
    EdgeFaceIncidence = 12,
    OrderedPositions = 13,
    OrderedRigidTransform = 14,
    OrderedMeshSubsetDigest = 15,
}

impl ValidationKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Nearest => "nearest",
            Self::Components => "components",
            Self::Normals => "normals",
            Self::Scalars => "scalars",
            Self::CanonicalFaceSoup => "canonical-face-soup",
            Self::CanonicalPointSet => "canonical-point-set",
            Self::RayFirstHits => "ray-first-hits",
            Self::PointCloudNearest => "pointcloud-nearest",
            Self::OrderedMeshCopyDigest => "ordered-mesh-copy-digest",
            Self::OrderedMidpointSubdivisionDigest => "ordered-midpoint-subdivision-digest",
            Self::VertexNeighborhoods => "vertex-neighborhoods",
            Self::EdgeFaceIncidence => "edge-face-incidence",
            Self::OrderedPositions => "ordered-positions",
            Self::OrderedRigidTransform => "ordered-rigid-transform",
            Self::OrderedMeshSubsetDigest => "ordered-mesh-subset-digest",
        }
    }
}

pub struct OrderedMeshCopyValidation {
    pub mesh: Mesh,
    pub vertex_offsets: Vec<usize>,
    pub triangle_offsets: Vec<usize>,
    pub output_vertex_sources: Vec<MeshElementSource>,
    pub output_triangle_sources: Vec<MeshElementSource>,
}

pub struct OrderedMidpointSubdivisionValidation {
    pub mesh: Mesh,
    pub vertex_origins: Vec<SubdivisionVertexOrigin>,
    pub triangle_provenance: Vec<SubdivisionTriangleProvenance>,
}

pub struct OrderedMeshSubsetValidation {
    pub mesh: Mesh,
    pub source_vertex_count: usize,
    pub source_triangle_count: usize,
    pub vertex_map: ElementReindexMap,
    pub triangle_map: ElementReindexMap,
}

#[derive(Clone, Debug)]
pub struct EdgeFaceIncidenceValidation {
    pub source_vertices: u64,
    pub source_faces: u64,
    pub edges: Vec<[u32; 2]>,
    pub offsets: Vec<u64>,
    pub face_ids: Vec<u32>,
}

pub enum ValidationPayload {
    EdgeFaceIncidence(EdgeFaceIncidenceValidation),
    VertexNeighborhoods {
        offsets: Vec<u64>,
        vertices: Vec<u32>,
    },
    Nearest(Vec<ClosestPoint>),
    Components(Vec<u32>),
    Normals(Vec<[f32; 3]>),
    OrderedPositions(Vec<[f32; 3]>),
    OrderedRigidTransform([f32; 16]),
    Scalars(Vec<f64>),
    CanonicalFaceSoup(Mesh),
    CanonicalPointSet(Vec<[f32; 3]>),
    RayFirstHits(Vec<Option<RayHit>>),
    PointCloudNearest(Vec<ClosestPoint>),
    OrderedMeshCopyDigest(OrderedMeshCopyValidation),
    OrderedMidpointSubdivisionDigest(OrderedMidpointSubdivisionValidation),
    OrderedMeshSubsetDigest(OrderedMeshSubsetValidation),
}

impl ValidationPayload {
    pub fn numeric_output(&self) -> Vec<f64> {
        match self {
            Self::Scalars(values) => values.clone(),
            _ => Vec::new(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ValidationSidecarInfo {
    pub kind: ValidationKind,
    pub records: usize,
    pub sidecar_sha256: String,
    pub exact_output_sha256: String,
}

/// Reads source-order positions without sorting, welding or normalizing values.
/// Rejects other payload kinds so positions cannot masquerade as unit normals.
pub fn read_ordered_positions(bytes: &[u8]) -> AnyResult<Vec<[f32; 3]>> {
    if bytes.len() < 16 || bytes[..4] != VALIDATION_MAGIC {
        return Err("invalid ordered-position BCV1 header".into());
    }
    let kind = u32::from_le_bytes(bytes[4..8].try_into()?);
    if kind != ValidationKind::OrderedPositions as u32 {
        return Err("expected ordered-position BCV1 kind".into());
    }
    let count = usize::try_from(u64::from_le_bytes(bytes[8..16].try_into()?))?;
    let payload_size = count.checked_mul(12).ok_or("position count overflow")?;
    if bytes.len() - 16 != payload_size {
        return Err("ordered-position payload length mismatch".into());
    }
    bytes[16..]
        .chunks_exact(12)
        .map(|record| {
            let point = [
                f32::from_le_bytes(record[..4].try_into()?),
                f32::from_le_bytes(record[4..8].try_into()?),
                f32::from_le_bytes(record[8..12].try_into()?),
            ];
            if !point.iter().all(|value| value.is_finite()) {
                return Err("non-finite ordered-position payload".into());
            }
            Ok(point)
        })
        .collect()
}

/// One row-major f32 4x4 transform. Geometric validity is checked separately.
pub fn read_ordered_rigid_transform(bytes: &[u8]) -> AnyResult<[f32; 16]> {
    if bytes.len() != 80
        || bytes[..4] != VALIDATION_MAGIC
        || u32::from_le_bytes(bytes[4..8].try_into()?)
            != ValidationKind::OrderedRigidTransform as u32
        || u64::from_le_bytes(bytes[8..16].try_into()?) != 1
    {
        return Err("invalid ordered-rigid-transform BCV1 payload".into());
    }
    let matrix = std::array::from_fn(|i| {
        f32::from_le_bytes(bytes[16 + i * 4..20 + i * 4].try_into().unwrap())
    });
    if !matrix.iter().all(|v| v.is_finite()) {
        return Err("nonfinite transform payload".into());
    }
    Ok(matrix)
}

pub fn exact_input_sha256(mesh: &Mesh) -> String {
    let mut digest = Sha256::new();
    digest.update((mesh.vertex_count() as u64).to_le_bytes());
    digest.update((mesh.triangle_count() as u64).to_le_bytes());
    for vertex in mesh.vertices() {
        for component in vertex {
            digest.update(component.to_bits().to_le_bytes());
        }
    }
    for triangle in mesh.triangles() {
        for index in triangle {
            digest.update(index.to_le_bytes());
        }
    }
    format!("{:x}", digest.finalize())
}

/// Strict, attribute-free triangular OBJ fixture reader for topology contracts.
/// Unlike the general polygon importer, it retains repeated/collinear corners.
/// No welding, triangulation, repair, attribute dropping or index renumbering.
pub fn topology_fixture_obj(bytes: &[u8]) -> AnyResult<Mesh> {
    let text = std::str::from_utf8(bytes)?;
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for (line_index, line) in text.lines().enumerate() {
        let mut words = line.split('#').next().unwrap_or("").split_whitespace();
        match words.next() {
            None => continue,
            Some("v") => {
                if vertices.len() >= 4_000_000 {
                    return Err("topology fixture vertex limit exceeded".into());
                }
                let mut point = [0_f32; 3];
                for coordinate in &mut point {
                    *coordinate = words.next().ok_or("truncated fixture vertex")?.parse()?;
                    if !coordinate.is_finite() {
                        return Err("nonfinite fixture coordinate".into());
                    }
                }
                vertices.push(point);
            }
            Some("f") => {
                if triangles.len() >= 16_000_000 {
                    return Err("topology fixture face limit exceeded".into());
                }
                let mut triangle = [0_u32; 3];
                for index in &mut triangle {
                    let word = words.next().ok_or("truncated fixture triangle")?;
                    if !word.bytes().all(|b| b.is_ascii_digit()) {
                        return Err("fixture requires positive plain vertex indices".into());
                    }
                    *index = word
                        .parse::<u32>()?
                        .checked_sub(1)
                        .ok_or("zero fixture vertex index")?;
                }
                triangles.push(triangle);
            }
            Some(_) => {
                return Err(format!(
                    "unsupported topology fixture OBJ record at line {}",
                    line_index + 1
                )
                .into());
            }
        }
        if words.next().is_some() {
            return Err("extra topology fixture OBJ fields".into());
        }
    }
    Ok(Mesh::new(vertices, triangles)?)
}

pub fn canonical_face_soup_sha256(mesh: &Mesh) -> AnyResult<String> {
    let faces = canonical_face_soup(mesh)?;
    let mut digest = Sha256::new();
    digest.update((faces.len() as u64).to_le_bytes());
    for face in faces {
        for component in face {
            digest.update(component.to_le_bytes());
        }
    }
    Ok(format!("{:x}", digest.finalize()))
}

pub fn generate_query_sidecar(mesh: &Mesh) -> AnyResult<QuerySidecar> {
    if mesh.vertex_count() == 0 {
        return Err("cannot generate queries for an empty mesh".into());
    }
    const AXIS_SALTS: [u32; 3] = [0x243f_6a88, 0x85a3_08d3, 0x1319_8a2e];
    const AXIS_BASES: [i32; 3] = [73_400, -41_943, 52_429];
    let points = (0..QUERY_COUNT)
        .map(|index| {
            let schedule_index = index as u32;
            let source_index = schedule_index.wrapping_mul(104_729).wrapping_add(17) as usize
                % mesh.vertex_count();
            let source = mesh.vertices()[source_index];
            let mut query = [0.0_f32; 3];
            for axis in 0..3 {
                let mut mixed = schedule_index.wrapping_mul(0x9e37_79b9) ^ AXIS_SALTS[axis];
                mixed ^= mixed >> 16;
                mixed = mixed.wrapping_mul(0x7feb_352d);
                mixed ^= mixed >> 15;
                mixed = mixed.wrapping_mul(0x846c_a68b);
                mixed ^= mixed >> 16;
                let jitter = (mixed & 0xffff) as i32 - 32_768;
                let units = AXIS_BASES[axis] + jitter;
                let offset = units as f32 * f32::from_bits(0x3580_0000);
                query[axis] = source[axis] + offset;
            }
            Vec3::from_array(query)
        })
        .collect::<Vec<_>>();
    query_sidecar_from_points(points)
}

pub fn write_query_sidecar(path: &Path, sidecar: &QuerySidecar) -> AnyResult<()> {
    let bytes = encode_queries(&sidecar.points)?;
    if query_sha256(&bytes) != sidecar.sha256 {
        return Err("query sidecar changed after generation".into());
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, bytes)?;
    Ok(())
}

pub fn read_query_sidecar(path: &Path) -> AnyResult<QuerySidecar> {
    let bytes = fs::read(path)?;
    let points = decode_queries(&bytes)?;
    Ok(QuerySidecar {
        points,
        sha256: query_sha256(&bytes),
    })
}

pub fn generate_ray_query_sidecar(mesh: &Mesh) -> AnyResult<RayQuerySidecar> {
    let Some(first) = mesh.vertices().first().copied() else {
        return Err("cannot generate rays for an empty mesh".into());
    };
    let mut minimum = first;
    let mut maximum = first;
    for vertex in &mesh.vertices()[1..] {
        for axis in 0..3 {
            minimum[axis] = minimum[axis].min(vertex[axis]);
            maximum[axis] = maximum[axis].max(vertex[axis]);
        }
    }
    if minimum
        .iter()
        .chain(&maximum)
        .any(|value| !value.is_finite())
    {
        return Err("cannot generate rays for non-finite bounds".into());
    }
    let center = Vec3::from_array([
        (minimum[0] + maximum[0]) * 0.5,
        (minimum[1] + maximum[1]) * 0.5,
        (minimum[2] + maximum[2]) * 0.5,
    ]);
    let diagonal = Vec3::from_array(maximum).distance(Vec3::from_array(minimum));
    if !diagonal.is_finite() || diagonal <= 0.0 {
        return Err("cannot generate rays for degenerate bounds".into());
    }
    let mut rays = Vec::with_capacity(QUERY_COUNT);
    for index in 0..QUERY_COUNT {
        let radial = deterministic_unit_vector(index as u32, 0x9e37_79b9)?;
        let origin = center + radial * (diagonal * 0.8);
        let direction = if index % 4 == 0 {
            radial
        } else {
            let jitter = deterministic_unit_vector(index as u32, 0x243f_6a88)?;
            let target = center + jitter * (diagonal * 0.08);
            target - origin
        };
        rays.push(RayQuery {
            ray: Ray::new(origin, direction)?,
            max_distance: diagonal * 2.0,
        });
    }
    ray_query_sidecar_from_rays(rays)
}

pub fn write_ray_query_sidecar(path: &Path, sidecar: &RayQuerySidecar) -> AnyResult<()> {
    let bytes = encode_ray_queries(&sidecar.rays)?;
    if ray_query_sha256(&bytes) != sidecar.sha256 {
        return Err("ray query sidecar changed after generation".into());
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, bytes)?;
    Ok(())
}

pub fn read_ray_query_sidecar(path: &Path) -> AnyResult<RayQuerySidecar> {
    let bytes = fs::read(path)?;
    let rays = decode_ray_queries(&bytes)?;
    Ok(RayQuerySidecar {
        rays,
        sha256: ray_query_sha256(&bytes),
    })
}

pub fn write_validation_sidecar(
    path: &Path,
    payload: ValidationPayload,
) -> AnyResult<ValidationSidecarInfo> {
    certify_validation_payload(Some(path), payload)
}

pub fn certify_validation_payload(
    path: Option<&Path>,
    payload: ValidationPayload,
) -> AnyResult<ValidationSidecarInfo> {
    let (kind, records, bytes, exact_payload) = encode_validation(payload)?;
    if let Some(path) = path {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, &bytes)?;
    }
    Ok(ValidationSidecarInfo {
        kind,
        records,
        sidecar_sha256: sha256(&bytes),
        exact_output_sha256: sha256(&exact_payload),
    })
}

/// Writes a new evidence file without replacing any existing input or output.
pub fn create_validation_sidecar(
    path: &Path,
    payload: ValidationPayload,
) -> AnyResult<ValidationSidecarInfo> {
    use std::io::Write;
    let (kind, records, bytes, exact_payload) = encode_validation(payload)?;
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    file.write_all(&bytes)?;
    file.flush()?;
    Ok(ValidationSidecarInfo {
        kind,
        records,
        sidecar_sha256: sha256(&bytes),
        exact_output_sha256: sha256(&exact_payload),
    })
}

fn query_sidecar_from_points(points: Vec<Vec3>) -> AnyResult<QuerySidecar> {
    let bytes = encode_queries(&points)?;
    Ok(QuerySidecar {
        points,
        sha256: query_sha256(&bytes),
    })
}

fn ray_query_sidecar_from_rays(rays: Vec<RayQuery>) -> AnyResult<RayQuerySidecar> {
    let bytes = encode_ray_queries(&rays)?;
    Ok(RayQuerySidecar {
        rays,
        sha256: ray_query_sha256(&bytes),
    })
}

fn deterministic_unit_vector(index: u32, salt: u32) -> AnyResult<Vec3> {
    let component = |axis: u32| {
        let mut mixed = index
            .wrapping_mul(0x9e37_79b9)
            .wrapping_add(salt ^ axis.wrapping_mul(0x85eb_ca6b));
        mixed ^= mixed >> 16;
        mixed = mixed.wrapping_mul(0x7feb_352d);
        mixed ^= mixed >> 15;
        mixed = mixed.wrapping_mul(0x846c_a68b);
        mixed ^= mixed >> 16;
        ((mixed & 0x00ff_ffff) as f32 / 8_388_607.5) - 1.0
    };
    Ray::new(
        Vec3::ZERO,
        Vec3::new(component(0), component(1), component(2)),
    )
    .map(Ray::direction)
    .map_err(Into::into)
}

fn encode_ray_queries(rays: &[RayQuery]) -> AnyResult<Vec<u8>> {
    if rays.len() != QUERY_COUNT {
        return Err(format!(
            "ray query sidecar requires {QUERY_COUNT} rays, got {}",
            rays.len()
        )
        .into());
    }
    let mut bytes = Vec::with_capacity(rays.len().saturating_mul(28));
    for query in rays {
        if !query.ray.origin().is_finite()
            || !query.ray.direction().is_finite()
            || !query.max_distance.is_finite()
            || query.max_distance <= 0.0
        {
            return Err("ray query sidecar contains an invalid ray".into());
        }
        for component in query
            .ray
            .origin()
            .to_array()
            .into_iter()
            .chain(query.ray.direction().to_array())
            .chain([query.max_distance])
        {
            bytes.extend_from_slice(&component.to_bits().to_le_bytes());
        }
    }
    Ok(bytes)
}

fn decode_ray_queries(bytes: &[u8]) -> AnyResult<Vec<RayQuery>> {
    let expected = QUERY_COUNT
        .checked_mul(28)
        .ok_or("ray query sidecar byte size overflow")?;
    if bytes.len() != expected {
        return Err(format!(
            "ray query sidecar is {} bytes, expected {expected}",
            bytes.len()
        )
        .into());
    }
    let mut rays = Vec::with_capacity(QUERY_COUNT);
    for record in bytes.chunks_exact(28) {
        let mut values = [0.0_f32; 7];
        for (slot, chunk) in record.chunks_exact(4).enumerate() {
            values[slot] = f32::from_bits(u32::from_le_bytes(chunk.try_into()?));
        }
        rays.push(RayQuery {
            ray: Ray::from_normalized(
                Vec3::from_array(values[..3].try_into()?),
                Vec3::from_array(values[3..6].try_into()?),
            )?,
            max_distance: values[6],
        });
        if !values[6].is_finite() || values[6] <= 0.0 {
            return Err("ray query sidecar contains an invalid distance limit".into());
        }
    }
    Ok(rays)
}

fn encode_queries(points: &[Vec3]) -> AnyResult<Vec<u8>> {
    if points.len() != QUERY_COUNT {
        return Err(format!(
            "query sidecar requires {QUERY_COUNT} queries, got {}",
            points.len()
        )
        .into());
    }
    let payload_bytes = points
        .len()
        .checked_mul(12)
        .ok_or("query sidecar byte size overflow")?;
    let mut bytes = Vec::with_capacity(payload_bytes);
    for point in points {
        if !point.is_finite() {
            return Err("query sidecar contains a non-finite query".into());
        }
        for component in point.to_array() {
            bytes.extend_from_slice(&component.to_bits().to_le_bytes());
        }
    }
    Ok(bytes)
}

fn decode_queries(bytes: &[u8]) -> AnyResult<Vec<Vec3>> {
    let expected = QUERY_COUNT
        .checked_mul(12)
        .ok_or("query sidecar byte size overflow")?;
    if bytes.len() != expected {
        return Err(format!(
            "query sidecar is {} bytes, expected {expected}",
            bytes.len()
        )
        .into());
    }
    let mut points = Vec::with_capacity(QUERY_COUNT);
    for record in bytes.chunks_exact(12) {
        let mut values = [0.0_f32; 3];
        for (axis, chunk) in record.chunks_exact(4).enumerate() {
            values[axis] = f32::from_bits(u32::from_le_bytes(chunk.try_into()?));
        }
        let point = Vec3::from_array(values);
        if !point.is_finite() {
            return Err("query sidecar contains a non-finite query".into());
        }
        points.push(point);
    }
    Ok(points)
}

fn encode_validation(
    payload: ValidationPayload,
) -> AnyResult<(ValidationKind, usize, Vec<u8>, Vec<u8>)> {
    let (kind, records, payload_bytes, exact_payload) = match payload {
        ValidationPayload::EdgeFaceIncidence(result) => {
            let count = result.edges.len();
            if result.offsets.len() != count.checked_add(1).ok_or("edge count overflow")?
                || result.offsets.first() != Some(&0)
                || result.offsets.last().copied() != Some(result.face_ids.len() as u64)
                || result.source_faces.checked_mul(3) != Some(result.face_ids.len() as u64)
                || result.edges.windows(2).any(|pair| pair[0] >= pair[1])
            {
                return Err("invalid incidence CSR shape or edge order".into());
            }
            for (edge, range) in result.edges.iter().zip(result.offsets.windows(2)) {
                let ids = result
                    .face_ids
                    .get(usize::try_from(range[0])?..usize::try_from(range[1])?)
                    .ok_or("invalid incidence offset range")?;
                if edge[0] > edge[1]
                    || u64::from(edge[1]) >= result.source_vertices
                    || ids.is_empty()
                    || ids.iter().any(|&id| u64::from(id) >= result.source_faces)
                    || ids.windows(2).any(|pair| pair[0] > pair[1])
                {
                    return Err("invalid incidence edge or face IDs".into());
                }
            }
            let mut bytes = Vec::new();
            bytes.extend_from_slice(&result.source_vertices.to_le_bytes());
            bytes.extend_from_slice(&result.source_faces.to_le_bytes());
            for edge in result.edges {
                for id in edge {
                    bytes.extend_from_slice(&id.to_le_bytes());
                }
            }
            for offset in result.offsets {
                bytes.extend_from_slice(&offset.to_le_bytes());
            }
            for id in result.face_ids {
                bytes.extend_from_slice(&id.to_le_bytes());
            }
            let exact = counted_payload(count, &bytes);
            (ValidationKind::EdgeFaceIncidence, count, bytes, exact)
        }
        ValidationPayload::VertexNeighborhoods { offsets, vertices } => {
            let count = offsets
                .len()
                .checked_sub(1)
                .ok_or("missing neighborhood offsets")?;
            if offsets.first() != Some(&0) || offsets.last().copied() != Some(vertices.len() as u64)
            {
                return Err("invalid neighborhood offset endpoints".into());
            }
            for (center, range) in offsets.windows(2).enumerate() {
                let start = usize::try_from(range[0])?;
                let end = usize::try_from(range[1])?;
                let ids = vertices
                    .get(start..end)
                    .ok_or("invalid neighborhood range")?;
                if ids
                    .iter()
                    .any(|&id| id as usize >= count || id as usize == center)
                    || ids.windows(2).any(|pair| pair[0] >= pair[1])
                {
                    return Err("invalid, duplicate or unsorted neighborhood ID".into());
                }
            }
            let mut bytes = Vec::new();
            for offset in offsets {
                bytes.extend_from_slice(&offset.to_le_bytes());
            }
            for id in vertices {
                bytes.extend_from_slice(&id.to_le_bytes());
            }
            let exact = counted_payload(count, &bytes);
            (ValidationKind::VertexNeighborhoods, count, bytes, exact)
        }
        ValidationPayload::Nearest(points) => {
            encode_nearest_validation(ValidationKind::Nearest, points)?
        }
        ValidationPayload::PointCloudNearest(points) => {
            encode_nearest_validation(ValidationKind::PointCloudNearest, points)?
        }
        ValidationPayload::Components(labels) => {
            let normalized = normalize_labels(&labels);
            let mut payload = Vec::with_capacity(normalized.len().saturating_mul(4));
            for label in normalized {
                payload.extend_from_slice(&label.to_le_bytes());
            }
            let exact = counted_payload(labels.len(), &payload);
            (ValidationKind::Components, labels.len(), payload, exact)
        }
        ValidationPayload::OrderedPositions(positions) => {
            let mut payload = Vec::with_capacity(positions.len().saturating_mul(12));
            for position in &positions {
                for component in position {
                    if !component.is_finite() {
                        return Err("position validation output contains a non-finite value".into());
                    }
                    payload.extend_from_slice(&component.to_bits().to_le_bytes());
                }
            }
            let exact = counted_payload(positions.len(), &payload);
            (
                ValidationKind::OrderedPositions,
                positions.len(),
                payload,
                exact,
            )
        }
        ValidationPayload::OrderedRigidTransform(matrix) => {
            if !matrix.iter().all(|v| v.is_finite()) {
                return Err("nonfinite transform output".into());
            }
            let payload: Vec<u8> = matrix.iter().flat_map(|v| v.to_le_bytes()).collect();
            let exact = counted_payload(1, &payload);
            (ValidationKind::OrderedRigidTransform, 1, payload, exact)
        }
        ValidationPayload::Normals(normals) => {
            let mut payload = Vec::with_capacity(normals.len().saturating_mul(12));
            for normal in &normals {
                for component in normal {
                    if !component.is_finite() {
                        return Err("normal validation output contains a non-finite value".into());
                    }
                    payload.extend_from_slice(&component.to_bits().to_le_bytes());
                }
            }
            let exact = counted_payload(normals.len(), &payload);
            (ValidationKind::Normals, normals.len(), payload, exact)
        }
        ValidationPayload::Scalars(values) => {
            let mut payload = Vec::with_capacity(values.len().saturating_mul(8));
            for value in &values {
                if !value.is_finite() {
                    return Err("scalar validation output contains a non-finite value".into());
                }
                payload.extend_from_slice(&value.to_bits().to_le_bytes());
            }
            let exact = counted_payload(values.len(), &payload);
            (ValidationKind::Scalars, values.len(), payload, exact)
        }
        ValidationPayload::CanonicalFaceSoup(mesh) => {
            let faces = canonical_face_soup(&mesh)?;
            let mut payload = Vec::with_capacity(faces.len().saturating_mul(36));
            for face in &faces {
                for component in face {
                    payload.extend_from_slice(&component.to_le_bytes());
                }
            }
            let exact = counted_payload(faces.len(), &payload);
            (
                ValidationKind::CanonicalFaceSoup,
                faces.len(),
                payload,
                exact,
            )
        }
        ValidationPayload::CanonicalPointSet(points) => {
            let mut records = points
                .into_iter()
                .map(|point| {
                    if !point.iter().all(|coordinate| coordinate.is_finite()) {
                        return Err("canonical point set contains a non-finite value".into());
                    }
                    Ok(point.map(f32::to_bits))
                })
                .collect::<AnyResult<Vec<_>>>()?;
            records.sort_unstable();
            records.dedup();
            let mut payload = Vec::with_capacity(records.len().saturating_mul(12));
            for point in &records {
                for component in point {
                    payload.extend_from_slice(&component.to_le_bytes());
                }
            }
            let exact = counted_payload(records.len(), &payload);
            (
                ValidationKind::CanonicalPointSet,
                records.len(),
                payload,
                exact,
            )
        }
        ValidationPayload::RayFirstHits(hits) => {
            let mut payload = Vec::with_capacity(hits.len().saturating_mul(20));
            for hit in &hits {
                let (present, distance, position) = match hit {
                    Some(hit)
                        if hit.distance.is_finite()
                            && hit.distance >= 0.0
                            && hit.position.is_finite() =>
                    {
                        (1_u32, hit.distance, hit.position.to_array())
                    }
                    Some(_) => return Err("ray validation output contains an invalid hit".into()),
                    None => (0_u32, 0.0, [0.0; 3]),
                };
                payload.extend_from_slice(&present.to_le_bytes());
                payload.extend_from_slice(&distance.to_bits().to_le_bytes());
                for component in position {
                    payload.extend_from_slice(&component.to_bits().to_le_bytes());
                }
            }
            let exact = counted_payload(hits.len(), &payload);
            (ValidationKind::RayFirstHits, hits.len(), payload, exact)
        }
        ValidationPayload::OrderedMeshCopyDigest(copy) => encode_ordered_mesh_copy_digest(copy)?,
        ValidationPayload::OrderedMidpointSubdivisionDigest(subdivision) => {
            encode_ordered_midpoint_subdivision_digest(subdivision)?
        }
        ValidationPayload::OrderedMeshSubsetDigest(subset) => {
            encode_ordered_mesh_subset_digest(subset)?
        }
    };
    let mut bytes = Vec::with_capacity(payload_bytes.len().saturating_add(16));
    bytes.extend_from_slice(&VALIDATION_MAGIC);
    bytes.extend_from_slice(&(kind as u32).to_le_bytes());
    bytes.extend_from_slice(&(records as u64).to_le_bytes());
    bytes.extend_from_slice(&payload_bytes);
    Ok((kind, records, bytes, exact_payload))
}

fn encode_ordered_mesh_subset_digest(
    subset: OrderedMeshSubsetValidation,
) -> AnyResult<(ValidationKind, usize, Vec<u8>, Vec<u8>)> {
    let mesh = &subset.mesh;
    validate_reindex_map(
        &subset.vertex_map,
        subset.source_vertex_count,
        mesh.vertex_count(),
        "vertex",
    )?;
    validate_reindex_map(
        &subset.triangle_map,
        subset.source_triangle_count,
        mesh.triangle_count(),
        "triangle",
    )?;
    if mesh.attributes().normals.is_some()
        || mesh.attributes().tangents.is_some()
        || mesh.attributes().tex_coords_0.is_some()
        || mesh.attributes().colors_0.is_some()
        || mesh.triangle_materials().is_some()
    {
        return Err("ordered mesh-subset validation requires geometry-only output".into());
    }

    let mut digest = Sha256::new();
    digest.update(b"bc-ordered-mesh-subset-v1\0");
    for count in [
        subset.source_vertex_count,
        subset.source_triangle_count,
        mesh.vertex_count(),
        mesh.triangle_count(),
    ] {
        digest.update((count as u64).to_le_bytes());
    }
    digest.update(0_u32.to_le_bytes()); // compact vertex indexing
    digest.update(0_u32.to_le_bytes()); // geometry-only channel layout
    for vertex in mesh.vertices() {
        for component in vertex {
            if !component.is_finite() {
                return Err("ordered mesh-subset positions contain a non-finite value".into());
            }
            digest.update(component.to_bits().to_le_bytes());
        }
    }
    for triangle in mesh.triangles() {
        for index in triangle {
            digest.update(index.to_le_bytes());
        }
    }
    hash_reindex_map(&mut digest, &subset.vertex_map);
    hash_reindex_map(&mut digest, &subset.triangle_map);

    let record_count = mesh
        .vertex_count()
        .checked_add(mesh.triangle_count())
        .ok_or("ordered mesh-subset record count overflow")?;
    let mut payload = Vec::with_capacity(72);
    payload.extend_from_slice(&(subset.source_vertex_count as u64).to_le_bytes());
    payload.extend_from_slice(&(subset.source_triangle_count as u64).to_le_bytes());
    payload.extend_from_slice(&(mesh.vertex_count() as u64).to_le_bytes());
    payload.extend_from_slice(&(mesh.triangle_count() as u64).to_le_bytes());
    payload.extend_from_slice(&0_u32.to_le_bytes());
    payload.extend_from_slice(&0_u32.to_le_bytes());
    payload.extend_from_slice(&digest.finalize());
    let exact = counted_payload(record_count, &payload);
    Ok((
        ValidationKind::OrderedMeshSubsetDigest,
        record_count,
        payload,
        exact,
    ))
}

fn validate_reindex_map(
    map: &ElementReindexMap,
    source_count: usize,
    output_count: usize,
    element: &str,
) -> AnyResult<()> {
    if map.output_to_source.len() != output_count
        || map.source_to_output.len() != output_count
        || map.source_to_output_offsets.len() != source_count.saturating_add(1)
        || map.source_to_output_offsets.first() != Some(&0)
        || map.source_to_output_offsets.last() != Some(&output_count)
        || map
            .source_to_output_offsets
            .windows(2)
            .any(|pair| pair[0] > pair[1])
    {
        return Err(format!("ordered mesh-subset {element} map has an invalid shape").into());
    }
    let mut seen = vec![false; output_count];
    for (source, range) in map.source_to_output_offsets.windows(2).enumerate() {
        let outputs = map
            .source_to_output
            .get(range[0]..range[1])
            .ok_or_else(|| format!("ordered mesh-subset {element} map range is invalid"))?;
        if outputs.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(format!("ordered mesh-subset {element} map row is not ordered").into());
        }
        for &output in outputs {
            let output = output as usize;
            if output >= output_count
                || seen[output]
                || map.output_to_source[output] as usize != source
            {
                return Err(format!("ordered mesh-subset {element} maps disagree").into());
            }
            seen[output] = true;
        }
    }
    if !seen.into_iter().all(|value| value)
        || map
            .output_to_source
            .iter()
            .any(|&source| source as usize >= source_count)
    {
        return Err(format!("ordered mesh-subset {element} map is incomplete").into());
    }
    Ok(())
}

fn hash_reindex_map(digest: &mut Sha256, map: &ElementReindexMap) {
    for &source in &map.output_to_source {
        digest.update(source.to_le_bytes());
    }
    for &offset in &map.source_to_output_offsets {
        digest.update((offset as u64).to_le_bytes());
    }
    for &output in &map.source_to_output {
        digest.update(output.to_le_bytes());
    }
}

fn encode_ordered_midpoint_subdivision_digest(
    subdivision: OrderedMidpointSubdivisionValidation,
) -> AnyResult<(ValidationKind, usize, Vec<u8>, Vec<u8>)> {
    let mesh = &subdivision.mesh;
    if subdivision.vertex_origins.len() != mesh.vertex_count() {
        return Err(
            "ordered midpoint-subdivision vertex provenance count differs from the mesh".into(),
        );
    }
    if subdivision.triangle_provenance.len() != mesh.triangle_count() {
        return Err(
            "ordered midpoint-subdivision triangle provenance count differs from the mesh".into(),
        );
    }

    let attributes = mesh.attributes();
    let layout = u32::from(attributes.normals.is_some())
        | (u32::from(attributes.tangents.is_some()) << 1)
        | (u32::from(attributes.tex_coords_0.is_some()) << 2)
        | (u32::from(attributes.colors_0.is_some()) << 3)
        | (u32::from(mesh.triangle_materials().is_some()) << 4);
    let mut digest = Sha256::new();
    digest.update((mesh.vertex_count() as u64).to_le_bytes());
    digest.update((mesh.triangle_count() as u64).to_le_bytes());
    digest.update(layout.to_le_bytes());
    for vertex in mesh.vertices() {
        for component in vertex {
            if !component.is_finite() {
                return Err(
                    "ordered midpoint-subdivision positions contain a non-finite value".into(),
                );
            }
            digest.update(component.to_bits().to_le_bytes());
        }
    }
    for triangle in mesh.triangles() {
        for index in triangle {
            digest.update(index.to_le_bytes());
        }
    }
    if let Some(values) = &attributes.normals {
        hash_finite_f32_records(&mut digest, values, "midpoint-subdivision normals")?;
    }
    if let Some(values) = &attributes.tangents {
        hash_finite_f32_records(&mut digest, values, "midpoint-subdivision tangents")?;
    }
    if let Some(values) = &attributes.tex_coords_0 {
        hash_finite_f32_records(
            &mut digest,
            values,
            "midpoint-subdivision texture coordinates",
        )?;
    }
    if let Some(values) = &attributes.colors_0 {
        hash_finite_f32_records(&mut digest, values, "midpoint-subdivision colors")?;
    }
    if let Some(values) = mesh.triangle_materials() {
        for value in values {
            digest.update(value.to_le_bytes());
        }
    }
    for origin in &subdivision.vertex_origins {
        match *origin {
            SubdivisionVertexOrigin::SourceVertex(source) => {
                digest.update(0_u32.to_le_bytes());
                digest.update(source.to_le_bytes());
                digest.update(0_u32.to_le_bytes());
            }
            SubdivisionVertexOrigin::SourceEdge([low, high]) => {
                digest.update(1_u32.to_le_bytes());
                digest.update(low.to_le_bytes());
                digest.update(high.to_le_bytes());
            }
        }
    }
    for (output_triangle, provenance) in subdivision.triangle_provenance.iter().enumerate() {
        if provenance.output_triangle as usize != output_triangle || provenance.child > 3 {
            return Err("ordered midpoint-subdivision triangle provenance is invalid".into());
        }
        digest.update(provenance.output_triangle.to_le_bytes());
        digest.update(provenance.source_triangle.to_le_bytes());
        digest.update(u32::from(provenance.child).to_le_bytes());
    }

    let record_count = mesh
        .vertex_count()
        .checked_add(mesh.triangle_count())
        .ok_or("ordered midpoint-subdivision record count overflow")?;
    let mut payload = Vec::with_capacity(52);
    payload.extend_from_slice(&(mesh.vertex_count() as u64).to_le_bytes());
    payload.extend_from_slice(&(mesh.triangle_count() as u64).to_le_bytes());
    payload.extend_from_slice(&layout.to_le_bytes());
    payload.extend_from_slice(&digest.finalize());
    let exact = counted_payload(record_count, &payload);
    Ok((
        ValidationKind::OrderedMidpointSubdivisionDigest,
        record_count,
        payload,
        exact,
    ))
}

fn encode_ordered_mesh_copy_digest(
    copy: OrderedMeshCopyValidation,
) -> AnyResult<(ValidationKind, usize, Vec<u8>, Vec<u8>)> {
    let mesh = &copy.mesh;
    if copy.output_vertex_sources.len() != mesh.vertex_count() {
        return Err("ordered mesh-copy vertex provenance count differs from the mesh".into());
    }
    if copy.output_triangle_sources.len() != mesh.triangle_count() {
        return Err("ordered mesh-copy triangle provenance count differs from the mesh".into());
    }
    if copy.vertex_offsets.len() != copy.triangle_offsets.len()
        || copy.vertex_offsets.len() < 2
        || copy.vertex_offsets.first() != Some(&0)
        || copy.triangle_offsets.first() != Some(&0)
        || copy.vertex_offsets.last() != Some(&mesh.vertex_count())
        || copy.triangle_offsets.last() != Some(&mesh.triangle_count())
        || copy.vertex_offsets.windows(2).any(|pair| pair[0] > pair[1])
        || copy
            .triangle_offsets
            .windows(2)
            .any(|pair| pair[0] > pair[1])
    {
        return Err("ordered mesh-copy offsets are not a valid shared input partition".into());
    }

    let mut digest = Sha256::new();
    digest.update((mesh.vertex_count() as u64).to_le_bytes());
    digest.update((mesh.triangle_count() as u64).to_le_bytes());
    digest.update(((copy.vertex_offsets.len() - 1) as u64).to_le_bytes());
    let attributes = mesh.attributes();
    let layout = u32::from(attributes.normals.is_some())
        | (u32::from(attributes.tangents.is_some()) << 1)
        | (u32::from(attributes.tex_coords_0.is_some()) << 2)
        | (u32::from(attributes.colors_0.is_some()) << 3)
        | (u32::from(mesh.triangle_materials().is_some()) << 4);
    digest.update(layout.to_le_bytes());
    for &offset in &copy.vertex_offsets {
        digest.update((offset as u64).to_le_bytes());
    }
    for &offset in &copy.triangle_offsets {
        digest.update((offset as u64).to_le_bytes());
    }
    for vertex in mesh.vertices() {
        for component in vertex {
            if !component.is_finite() {
                return Err("ordered mesh-copy positions contain a non-finite value".into());
            }
            digest.update(component.to_bits().to_le_bytes());
        }
    }
    for triangle in mesh.triangles() {
        for index in triangle {
            digest.update(index.to_le_bytes());
        }
    }
    if let Some(values) = &attributes.normals {
        hash_finite_f32_records(&mut digest, values, "normals")?;
    }
    if let Some(values) = &attributes.tangents {
        hash_finite_f32_records(&mut digest, values, "tangents")?;
    }
    if let Some(values) = &attributes.tex_coords_0 {
        hash_finite_f32_records(&mut digest, values, "texture coordinates")?;
    }
    if let Some(values) = &attributes.colors_0 {
        hash_finite_f32_records(&mut digest, values, "colors")?;
    }
    if let Some(values) = mesh.triangle_materials() {
        for value in values {
            digest.update(value.to_le_bytes());
        }
    }
    for source in &copy.output_vertex_sources {
        digest.update(source.input.to_le_bytes());
        digest.update(source.element.to_le_bytes());
    }
    for source in &copy.output_triangle_sources {
        digest.update(source.input.to_le_bytes());
        digest.update(source.element.to_le_bytes());
    }

    let record_count = mesh
        .vertex_count()
        .checked_add(mesh.triangle_count())
        .ok_or("ordered mesh-copy record count overflow")?;
    let mut payload = Vec::with_capacity(56);
    payload.extend_from_slice(&(mesh.vertex_count() as u64).to_le_bytes());
    payload.extend_from_slice(&(mesh.triangle_count() as u64).to_le_bytes());
    payload.extend_from_slice(&((copy.vertex_offsets.len() - 1) as u64).to_le_bytes());
    payload.extend_from_slice(&layout.to_le_bytes());
    payload.extend_from_slice(&digest.finalize());
    let exact = counted_payload(record_count, &payload);
    Ok((
        ValidationKind::OrderedMeshCopyDigest,
        record_count,
        payload,
        exact,
    ))
}

fn hash_finite_f32_records<const N: usize>(
    digest: &mut Sha256,
    values: &[[f32; N]],
    channel: &str,
) -> AnyResult<()> {
    for value in values {
        for component in value {
            if !component.is_finite() {
                return Err(
                    format!("ordered mesh-copy {channel} contain a non-finite value").into(),
                );
            }
            digest.update(component.to_bits().to_le_bytes());
        }
    }
    Ok(())
}

fn encode_nearest_validation(
    kind: ValidationKind,
    points: Vec<ClosestPoint>,
) -> AnyResult<(ValidationKind, usize, Vec<u8>, Vec<u8>)> {
    let mut payload = Vec::with_capacity(points.len().saturating_mul(20));
    let mut exact = Vec::with_capacity(points.len().saturating_mul(16).saturating_add(8));
    exact.extend_from_slice(&(points.len() as u64).to_le_bytes());
    for point in &points {
        if !point.distance_squared.is_finite() || !point.position.is_finite() {
            return Err("nearest validation output contains a non-finite value".into());
        }
        payload.extend_from_slice(&point.triangle.to_le_bytes());
        let distance = point.distance_squared.to_bits().to_le_bytes();
        payload.extend_from_slice(&distance);
        exact.extend_from_slice(&distance);
        for component in point.position.to_array() {
            let coordinate = component.to_bits().to_le_bytes();
            payload.extend_from_slice(&coordinate);
            exact.extend_from_slice(&coordinate);
        }
    }
    Ok((kind, points.len(), payload, exact))
}

fn counted_payload(records: usize, payload: &[u8]) -> Vec<u8> {
    let mut exact = Vec::with_capacity(payload.len().saturating_add(8));
    exact.extend_from_slice(&(records as u64).to_le_bytes());
    exact.extend_from_slice(payload);
    exact
}

fn normalize_labels(labels: &[u32]) -> Vec<u32> {
    let mut remap = std::collections::HashMap::new();
    let mut next = 0_u32;
    labels
        .iter()
        .map(|label| {
            *remap.entry(*label).or_insert_with(|| {
                let assigned = next;
                next += 1;
                assigned
            })
        })
        .collect()
}

fn canonical_face_soup(mesh: &Mesh) -> AnyResult<Vec<[u32; 9]>> {
    let mut faces = Vec::with_capacity(mesh.triangle_count());
    for triangle in mesh.triangles() {
        let mut points = [[0_u32; 3]; 3];
        for (corner, index) in triangle.iter().enumerate() {
            let vertex = mesh
                .vertices()
                .get(*index as usize)
                .ok_or("triangle index is outside the vertex buffer")?;
            for axis in 0..3 {
                if !vertex[axis].is_finite() {
                    return Err("canonical face soup contains a non-finite value".into());
                }
                points[corner][axis] = vertex[axis].to_bits();
            }
        }
        let rotations = [
            flatten_face(points[0], points[1], points[2]),
            flatten_face(points[1], points[2], points[0]),
            flatten_face(points[2], points[0], points[1]),
        ];
        faces.push(*rotations.iter().min().expect("three face rotations"));
    }
    faces.sort_unstable();
    Ok(faces)
}

const fn flatten_face(a: [u32; 3], b: [u32; 3], c: [u32; 3]) -> [u32; 9] {
    [a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]]
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn query_sha256(payload: &[u8]) -> String {
    let mut digest = Sha256::new();
    digest.update(QUERY_HASH_TAG);
    digest.update((QUERY_COUNT as u32).to_le_bytes());
    digest.update(payload);
    format!("{:x}", digest.finalize())
}

fn ray_query_sha256(payload: &[u8]) -> String {
    let mut digest = Sha256::new();
    digest.update(RAY_QUERY_HASH_TAG);
    digest.update((QUERY_COUNT as u32).to_le_bytes());
    digest.update(payload);
    format!("{:x}", digest.finalize())
}

#[cfg(test)]
mod tests {
    #[test]
    fn ordered_rigid_transform_has_distinct_kind_and_exact_bits() {
        use super::*;
        let matrix = [
            1., -0., 0., 2., 0., 1., 0., 3., 0., 0., 1., 4., 0., 0., 0., 1.,
        ];
        let (kind, count, bytes, _) =
            encode_validation(ValidationPayload::OrderedRigidTransform(matrix)).unwrap();
        assert_eq!(kind as u32, 14);
        assert_eq!(count, 1);
        assert_eq!(bytes.len(), 80);
        assert_eq!(
            read_ordered_rigid_transform(&bytes)
                .unwrap()
                .map(f32::to_bits),
            matrix.map(f32::to_bits)
        );
        for length in 0..bytes.len() {
            assert!(read_ordered_rigid_transform(&bytes[..length]).is_err());
        }
        for offset in [4, 8] {
            let mut bad = bytes.clone();
            bad[offset] = 0;
            assert!(read_ordered_rigid_transform(&bad).is_err());
        }
        let mut bad = bytes.clone();
        bad.push(0);
        assert!(read_ordered_rigid_transform(&bad).is_err());
        let mut bad = bytes;
        bad[16..20].copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert!(read_ordered_rigid_transform(&bad).is_err());
        assert!(read_ordered_positions(&bad).is_err());
    }
    #[test]
    fn ordered_positions_preserve_bits_order_and_distinct_kind() {
        use super::*;
        let positions = vec![[2.0, -0.0, 1.0], [2.0, 0.0, 1.0]];
        let (kind, count, bytes, exact) =
            encode_validation(ValidationPayload::OrderedPositions(positions.clone())).unwrap();
        assert_eq!(kind as u32, 13);
        assert_eq!(kind.name(), "ordered-positions");
        assert_eq!(count, 2);
        let restored = read_ordered_positions(&bytes).unwrap();
        assert_eq!(
            restored
                .iter()
                .flatten()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            positions
                .iter()
                .flatten()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(exact, counted_payload(count, &bytes[16..]));
        let mut reversed = positions.clone();
        reversed.reverse();
        let (_, _, _, other) =
            encode_validation(ValidationPayload::OrderedPositions(reversed)).unwrap();
        assert_ne!(sha256(&exact), sha256(&other));
        let (_, _, normals, _) = encode_validation(ValidationPayload::Normals(positions)).unwrap();
        assert!(read_ordered_positions(&normals).is_err());
    }

    #[test]
    fn ordered_positions_reject_malformed_and_nonfinite_payloads() {
        use super::*;
        let (_, _, bytes, _) =
            encode_validation(ValidationPayload::OrderedPositions(vec![[1.0, 2.0, 3.0]])).unwrap();
        for length in [0, 3, 15, 16, 27] {
            assert!(read_ordered_positions(&bytes[..length]).is_err());
        }
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(read_ordered_positions(&trailing).is_err());
        let mut overflowing = bytes.clone();
        overflowing[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(read_ordered_positions(&overflowing).is_err());
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(
                encode_validation(ValidationPayload::OrderedPositions(vec![[bad, 0.0, 0.0]]))
                    .is_err()
            );
            let mut corrupted = bytes.clone();
            corrupted[16..20].copy_from_slice(&bad.to_le_bytes());
            assert!(read_ordered_positions(&corrupted).is_err());
        }
        let (_, _, empty, _) =
            encode_validation(ValidationPayload::OrderedPositions(vec![])).unwrap();
        assert!(read_ordered_positions(&empty).unwrap().is_empty());
    }

    #[test]
    fn topology_fixture_reader_preserves_degeneracy_isolates_and_signed_zero() {
        let mesh = super::topology_fixture_obj(
            b"# fixture\nv -0 0 0\nv 1 0 0\nv 2 0 0\nv 3 0 0\nf 1 1 2\nf 2 3 1 # collinear\n",
        )
        .unwrap();
        assert_eq!(mesh.vertex_count(), 4);
        assert_eq!(mesh.vertices()[0][0].to_bits(), (-0_f32).to_bits());
        assert_eq!(mesh.triangles(), &[[0, 0, 1], [1, 2, 0]]);
        for suffix in [
            "f 1 2 9",
            "f 0 1 2",
            "f 1/1 2 3",
            "f -1 2 3",
            "f 1 2 3 4",
            "vt 0 0",
            "v NaN 0 0",
            "v 1 2",
        ] {
            let text = format!("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n{suffix}\n");
            assert!(
                super::topology_fixture_obj(text.as_bytes()).is_err(),
                "{suffix}"
            );
        }
    }
    #[test]
    fn neighborhood_sidecar_retains_empty_centers_and_exact_offsets() {
        let (kind, count, bytes, exact) =
            super::encode_validation(super::ValidationPayload::VertexNeighborhoods {
                offsets: vec![0, 1, 2, 2],
                vertices: vec![1, 0],
            })
            .unwrap();
        assert_eq!(kind.name(), "vertex-neighborhoods");
        assert_eq!(count, 3);
        assert_eq!(&bytes[..4], b"BCV1");
        assert_eq!(&bytes[4..8], &11_u32.to_le_bytes());
        assert_eq!(bytes.len(), 16 + 4 * 8 + 2 * 4);
        assert_eq!(&exact[..8], &3_u64.to_le_bytes());
        assert_eq!(&exact[8..], &bytes[16..]);
    }

    #[test]
    fn neighborhood_sidecar_rejects_invalid_csr_and_source_ids() {
        for (offsets, vertices) in [
            (vec![], vec![]),
            (vec![1, 1], vec![]),
            (vec![0, 2, 1], vec![1]),
            (vec![0, 2, 2], vec![1]),
            (vec![0, 1, 1], vec![0]),
            (vec![0, 1, 1], vec![2]),
            (vec![0, 2, 2], vec![1, 1]),
            (vec![0, 2, 2, 2], vec![2, 1]),
            (vec![0, u64::MAX, 1], vec![1]),
        ] {
            assert!(
                super::encode_validation(super::ValidationPayload::VertexNeighborhoods {
                    offsets,
                    vertices
                })
                .is_err()
            );
        }
    }

    #[test]
    fn ordered_mesh_subset_digest_binds_geometry_and_bidirectional_maps() {
        use crater::{extract_mesh_subset, TriangleSelection};

        let source = Mesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
            ],
            vec![[0, 1, 2], [2, 1, 3]],
        )
        .unwrap();
        let make = || {
            let subset = extract_mesh_subset(
                &source,
                TriangleSelection::Mask(&[true, false]),
                Default::default(),
            )
            .unwrap();
            ValidationPayload::OrderedMeshSubsetDigest(OrderedMeshSubsetValidation {
                mesh: subset.mesh,
                source_vertex_count: source.vertex_count(),
                source_triangle_count: source.triangle_count(),
                vertex_map: subset.maps.vertices,
                triangle_map: subset.maps.triangles,
            })
        };
        let first = certify_validation_payload(None, make()).unwrap();
        let repeated = certify_validation_payload(None, make()).unwrap();
        assert_eq!(first.kind as u32, 15);
        assert_eq!(first.kind.name(), "ordered-mesh-subset-digest");
        assert_eq!(first.records, 4);
        assert_eq!(first.sidecar_sha256, repeated.sidecar_sha256);
        assert_eq!(first.exact_output_sha256, repeated.exact_output_sha256);

        let subset = extract_mesh_subset(
            &source,
            TriangleSelection::Mask(&[true, false]),
            Default::default(),
        )
        .unwrap();
        let mut invalid = OrderedMeshSubsetValidation {
            mesh: subset.mesh,
            source_vertex_count: source.vertex_count(),
            source_triangle_count: source.triangle_count(),
            vertex_map: subset.maps.vertices,
            triangle_map: subset.maps.triangles,
        };
        invalid.vertex_map.source_to_output.clear();
        assert!(certify_validation_payload(
            None,
            ValidationPayload::OrderedMeshSubsetDigest(invalid)
        )
        .is_err());
    }

    use super::*;
    use crater::primitives;

    #[test]
    fn query_sidecar_round_trips_exactly() {
        let mesh = primitives::deformed_sphere(1.0, 32, 16).unwrap();
        let sidecar = generate_query_sidecar(&mesh).unwrap();
        let bytes = encode_queries(&sidecar.points).unwrap();
        let decoded = decode_queries(&bytes).unwrap();
        assert_eq!(decoded, sidecar.points);
        assert_eq!(query_sha256(&bytes), sidecar.sha256);
        assert_eq!(bytes.len(), QUERY_COUNT * 12);
        assert_eq!(
            sidecar.sha256,
            "46ae14f52c0c96eec62695271af56cfdd710fc8c465d4dda79a768d2094ba068"
        );
    }

    #[test]
    fn canonical_face_soup_ignores_cyclic_index_rotation() {
        let first = Mesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, -0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0, 1, 2]],
        )
        .unwrap();
        let rotated = Mesh::new(first.vertices().to_vec(), vec![[1, 2, 0]]).unwrap();
        assert_eq!(
            canonical_face_soup(&first).unwrap(),
            canonical_face_soup(&rotated).unwrap()
        );
    }

    #[test]
    fn exact_input_hash_binds_ordered_indices() {
        let first = Mesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0, 1, 2]],
        )
        .unwrap();
        let reversed = Mesh::new(first.vertices().to_vec(), vec![[0, 2, 1]]).unwrap();
        assert_ne!(exact_input_sha256(&first), exact_input_sha256(&reversed));
    }

    #[test]
    fn canonical_point_set_ignores_order_and_exact_duplicates() {
        let first = certify_validation_payload(
            None,
            ValidationPayload::CanonicalPointSet(vec![
                [1.0, 2.0, 3.0],
                [-0.0, 4.0, 5.0],
                [1.0, 2.0, 3.0],
            ]),
        )
        .unwrap();
        let reordered = certify_validation_payload(
            None,
            ValidationPayload::CanonicalPointSet(vec![[-0.0, 4.0, 5.0], [1.0, 2.0, 3.0]]),
        )
        .unwrap();
        let signed_zero_changed = certify_validation_payload(
            None,
            ValidationPayload::CanonicalPointSet(vec![[0.0, 4.0, 5.0], [1.0, 2.0, 3.0]]),
        )
        .unwrap();
        assert_eq!(first.records, 2);
        assert_eq!(first.exact_output_sha256, reordered.exact_output_sha256);
        assert_eq!(first.sidecar_sha256, reordered.sidecar_sha256);
        assert_ne!(
            first.exact_output_sha256,
            signed_zero_changed.exact_output_sha256
        );
    }

    #[test]
    fn ray_query_sidecar_round_trips_exactly() {
        let mesh = primitives::deformed_sphere(1.0, 32, 16).unwrap();
        let sidecar = generate_ray_query_sidecar(&mesh).unwrap();
        let bytes = encode_ray_queries(&sidecar.rays).unwrap();
        let decoded = decode_ray_queries(&bytes).unwrap();
        assert_eq!(decoded.len(), QUERY_COUNT);
        assert_eq!(bytes, encode_ray_queries(&decoded).unwrap());
        assert_eq!(ray_query_sha256(&bytes), sidecar.sha256);
        assert_eq!(bytes.len(), QUERY_COUNT * 28);
    }

    #[test]
    fn semantic_nearest_hash_excludes_implementation_triangle_id() {
        let first = ClosestPoint {
            position: Vec3::new(1.0, 2.0, 3.0),
            barycentric: Vec3::new(0.2, 0.3, 0.5),
            geometric_normal: Vec3::Z,
            distance_squared: 4.0,
            triangle: 7,
        };
        let second = ClosestPoint {
            triangle: 99,
            ..first
        };
        let first =
            certify_validation_payload(None, ValidationPayload::Nearest(vec![first])).unwrap();
        let second =
            certify_validation_payload(None, ValidationPayload::Nearest(vec![second])).unwrap();
        assert_eq!(first.exact_output_sha256, second.exact_output_sha256);
        assert_ne!(first.sidecar_sha256, second.sidecar_sha256);
    }

    #[test]
    fn ordered_mesh_copy_digest_binds_channels_offsets_and_provenance() {
        let make = |color: f32, source_element: u32| OrderedMeshCopyValidation {
            mesh: Mesh::new_with_attributes(
                vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                vec![[0, 1, 2]],
                crater::MeshAttributes {
                    normals: Some(vec![[0.0, 0.0, 1.0]; 3]),
                    tangents: Some(vec![[1.0, 0.0, 0.0, 1.0]; 3]),
                    tex_coords_0: Some(vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
                    colors_0: Some(vec![[color, 0.0, 0.0, 1.0]; 3]),
                },
                Some(vec![7]),
            )
            .unwrap(),
            vertex_offsets: vec![0, 3],
            triangle_offsets: vec![0, 1],
            output_vertex_sources: (0..3)
                .map(|element| MeshElementSource { input: 0, element })
                .collect(),
            output_triangle_sources: vec![MeshElementSource {
                input: 0,
                element: source_element,
            }],
        };
        let first = certify_validation_payload(
            None,
            ValidationPayload::OrderedMeshCopyDigest(make(1.0, 0)),
        )
        .unwrap();
        let repeated = certify_validation_payload(
            None,
            ValidationPayload::OrderedMeshCopyDigest(make(1.0, 0)),
        )
        .unwrap();
        let changed_color = certify_validation_payload(
            None,
            ValidationPayload::OrderedMeshCopyDigest(make(0.5, 0)),
        )
        .unwrap();
        let changed_provenance = certify_validation_payload(
            None,
            ValidationPayload::OrderedMeshCopyDigest(make(1.0, 9)),
        )
        .unwrap();
        assert_eq!(first.kind.name(), "ordered-mesh-copy-digest");
        assert_eq!(first.records, 4);
        assert_eq!(first.exact_output_sha256, repeated.exact_output_sha256);
        assert_ne!(first.exact_output_sha256, changed_color.exact_output_sha256);
        assert_ne!(
            first.exact_output_sha256,
            changed_provenance.exact_output_sha256
        );
    }

    #[test]
    fn incidence_encoding_preserves_repeated_uses_and_rejects_bad_csr() {
        use super::{encode_validation, EdgeFaceIncidenceValidation};
        let source = EdgeFaceIncidenceValidation {
            source_vertices: 2,
            source_faces: 1,
            edges: vec![[0, 0], [0, 1]],
            offsets: vec![0, 1, 3],
            face_ids: vec![0, 0, 0],
        };
        let (kind, count, bytes, exact) =
            encode_validation(ValidationPayload::EdgeFaceIncidence(source.clone())).unwrap();
        assert_eq!(kind as u32, 12);
        assert_eq!(count, 2);
        assert_eq!(bytes.len(), 16 + 16 + 16 + 24 + 12);
        assert_eq!(&bytes[..4], b"BCV1");
        assert_eq!(&exact[..8], &2u64.to_le_bytes());
        assert_eq!(&exact[8..], &bytes[16..]);
        for variant in 0..7 {
            let mut bad = source.clone();
            match variant {
                0 => bad.offsets[0] = 1,
                1 => bad.offsets[1] = 4,
                2 => bad.edges[1] = [1, 0],
                3 => bad.face_ids[2] = 1,
                4 => bad.source_faces = 2,
                5 => bad.edges[1] = bad.edges[0],
                _ => bad.offsets[1] = 0,
            }
            assert!(encode_validation(ValidationPayload::EdgeFaceIncidence(bad)).is_err());
        }
        let empty = EdgeFaceIncidenceValidation {
            source_vertices: 4,
            source_faces: 0,
            edges: vec![],
            offsets: vec![0],
            face_ids: vec![],
        };
        assert!(encode_validation(ValidationPayload::EdgeFaceIncidence(empty)).is_ok());
    }

    #[test]
    fn ordered_midpoint_subdivision_digest_binds_mesh_and_provenance() {
        let source = Mesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0, 1, 2]],
        )
        .unwrap();
        let make = || {
            let result = crater::subdivide_mesh(&source, Default::default()).unwrap();
            OrderedMidpointSubdivisionValidation {
                mesh: result.mesh,
                vertex_origins: result
                    .report
                    .vertex_provenance
                    .into_iter()
                    .map(|entry| entry.origin)
                    .collect(),
                triangle_provenance: result.report.triangle_provenance,
            }
        };
        let first = certify_validation_payload(
            None,
            ValidationPayload::OrderedMidpointSubdivisionDigest(make()),
        )
        .unwrap();
        let repeated = certify_validation_payload(
            None,
            ValidationPayload::OrderedMidpointSubdivisionDigest(make()),
        )
        .unwrap();
        let mut changed = make();
        changed.vertex_origins[3] = SubdivisionVertexOrigin::SourceEdge([1, 2]);
        let changed = certify_validation_payload(
            None,
            ValidationPayload::OrderedMidpointSubdivisionDigest(changed),
        )
        .unwrap();
        assert_eq!(first.kind.name(), "ordered-midpoint-subdivision-digest");
        assert_eq!(first.records, 10);
        assert_eq!(first.exact_output_sha256, repeated.exact_output_sha256);
        assert_ne!(first.exact_output_sha256, changed.exact_output_sha256);
    }
}
