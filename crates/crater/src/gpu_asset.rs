//! Reusable GPU-resident storage for non-Boolean mesh compute.
//!
//! [`GpuMeshAsset`] uploads positions, indexed topology, optional attributes,
//! and lossless incidence metadata once. Resident operations do not download
//! their output. A CPU-visible copy is made only by an explicit asynchronous
//! download call.

#[cfg(feature = "gpu-core")]
use crate::gpu_kept::KeptDevice;
use glam::Vec3;
use thiserror::Error;

use crate::Mesh;
#[cfg(feature = "gpu-core")]
use crate::MeshAttributes;

#[cfg(feature = "gpu-core")]
use bytemuck::{Pod, Zeroable};
#[cfg(feature = "gpu-core")]
use futures_channel::oneshot;
#[cfg(feature = "gpu-core")]
use parking_lot::Mutex;
#[cfg(feature = "gpu-core")]
use std::collections::HashMap;
#[cfg(feature = "gpu-core")]
use std::sync::Arc as ErrorShared;
#[cfg(feature = "gpu-core")]
use wgpu::util::DeviceExt;

#[cfg(all(feature = "gpu-core", target_arch = "wasm32"))]
use std::rc::Rc as GpuShared;
#[cfg(all(feature = "gpu-core", not(target_arch = "wasm32")))]
use std::sync::Arc as GpuShared;

#[cfg(feature = "gpu-core")]
const NORMAL_WORKGROUP_SIZE: u32 = 128;
/// Vertices per workgroup of the exact vertex-sum pass: three threads per
/// vertex (`SUM_VERTICES_PER_GROUP` in gpu_normals_exact.wgsl).
#[cfg(feature = "gpu-core")]
const SUM_VERTICES_PER_GROUP: usize = 42;
#[cfg(feature = "gpu-core")]
const MAX_GPU_NORMAL_COORDINATE: f32 = 1.0e30;
const NORMAL_WEIGHT_BIN_COUNT: usize = 10;
const NORMAL_WEIGHT_MIN_LOG2: f32 = -320.0;
const NORMAL_WEIGHT_BIN_WIDTH: f32 = 64.0;
const NORMAL_DIRECT_WEIGHT_RATIO: f32 = 1.0e12;

/// Why there is no GPU. A build can also be the reason, not the computer.
pub(crate) fn no_adapter() -> &'static str {
    #[cfg(feature = "gpu-core")]
    if wgpu::Instance::enabled_backend_features().is_empty() {
        return "this build has no graphics system for this platform: turn on the Cargo feature \
                `dx12`, `vulkan`, `metal` or `gles` of crater-mesh, or `gpu` for all of them";
    }
    "no compatible WebGPU adapter is available"
}

/// Failure from preparing or executing a reusable mesh asset.
#[derive(Debug, Error)]
pub enum GpuMeshAssetError {
    #[error("{}", no_adapter())]
    AdapterUnavailable,
    #[error("failed to request the WebGPU device: {0}")]
    DeviceRequest(String),
    #[error("GPU execution failed: {0}")]
    Execution(String),
    #[error("GPU device is unavailable: {0}")]
    DeviceUnavailable(String),
    #[error(
        "{operation} does not support coordinate magnitude {observed:e}; maximum supported is {limit:e}"
    )]
    UnsupportedNumericRange {
        operation: &'static str,
        observed: f32,
        limit: f32,
    },
    #[error("allocation failed while preparing {resource}")]
    Allocation { resource: &'static str },
    #[error("{resource} requires {required} bytes, exceeding the device limit of {limit}")]
    DeviceLimit {
        resource: &'static str,
        required: u64,
        limit: u64,
    },
    #[error("vertex or triangle count exceeds the u32 indexing limit")]
    IndexCapacity,
    #[error(
        "GeodesicMode::Exact has no GPU implementation yet; use the CPU SurfaceGeodesic::distances (no approximate GPU substitute is offered)"
    )]
    UnsupportedExactGeodesic,
    #[error("a GPU mesh asset requires at least one triangle")]
    EmptyTopology,
    #[error("triangle {triangle} references vertex {index}, but only {vertex_count} exist")]
    InvalidIndex {
        triangle: usize,
        index: u32,
        vertex_count: usize,
    },
    #[error("position update range {start}..{end} is outside 0..{vertex_count}")]
    InvalidPositionRange {
        start: usize,
        end: usize,
        vertex_count: usize,
    },
    #[error("position update contains a non-finite value at local index {index}")]
    NonFinitePosition { index: usize },
    #[error("{channel} is absent from this asset")]
    MissingAttribute { channel: &'static str },
    #[error("{channel} update range {start}..{end} is outside 0..{vertex_count}")]
    InvalidAttributeRange {
        channel: &'static str,
        start: usize,
        end: usize,
        vertex_count: usize,
    },
    #[error(
        "resident normal upload has {provided} values, but the mesh has {vertex_count} vertices"
    )]
    InvalidNormalOutputCount {
        provided: usize,
        vertex_count: usize,
    },
    #[error("resident normal upload contains a non-finite value at index {index}")]
    NonFiniteNormalOutput { index: usize },
    #[error(
        "resident face-normal upload has {provided} values, but the mesh has {triangle_count} triangles"
    )]
    InvalidFaceNormalOutputCount {
        provided: usize,
        triangle_count: usize,
    },
    #[error("resident face-normal upload contains a non-finite value at index {index}")]
    NonFiniteFaceNormalOutput { index: usize },
    #[error("a prepared GPU closest-point batch requires at least one query point")]
    EmptyQueryBatch,
    #[error("GPU closest-point query {index} is non-finite or outside the supported numeric range")]
    InvalidQueryPoint { index: usize },
    #[error(
        "resident closest-projection upload has {provided} values, but the batch has {query_count} queries"
    )]
    InvalidClosestProjectionOutputCount { provided: usize, query_count: usize },
    #[error("resident closest-projection upload contains an invalid value at index {index}")]
    InvalidClosestProjectionOutput { index: usize },
    #[error(
        "resident point-cloud projection upload has {provided} values, but the batch has {query_count} queries"
    )]
    InvalidPointCloudProjectionOutputCount { provided: usize, query_count: usize },
    #[error("resident point-cloud projection upload contains an invalid value at index {index}")]
    InvalidPointCloudProjectionOutput { index: usize },
    #[error("a prepared GPU first-hit ray batch requires at least one ray")]
    EmptyRayBatch,
    #[error("GPU first-hit ray {index} has an origin outside the supported numeric range")]
    InvalidRayOrigin { index: usize },
    #[error(
        "resident ray-projection upload has {provided} values, but the batch has {ray_count} rays"
    )]
    InvalidRayProjectionOutputCount { provided: usize, ray_count: usize },
    #[error("resident ray-projection upload contains an invalid hit at index {index}")]
    InvalidRayProjectionOutput { index: usize },
    #[error("a resident asset group requires at least one mesh asset")]
    EmptyAssetGroup,
    #[error("resident asset group member {index} belongs to a different GPU device")]
    ForeignGroupMember { index: usize },
    #[error("resident vertex-normal group upload has {provided} fields for {member_count} assets")]
    InvalidNormalGroupFieldCount {
        provided: usize,
        member_count: usize,
    },
    #[error(
        "resident vertex-normal group member {member}: upload has {provided} values, but the mesh has {vertex_count} vertices"
    )]
    InvalidNormalGroupOutputCount {
        member: usize,
        provided: usize,
        vertex_count: usize,
    },
    #[error(
        "resident vertex-normal group member {member} contains a non-finite value at index {index}"
    )]
    NonFiniteNormalGroupOutput { member: usize, index: usize },
    #[error("resident face-normal group upload has {provided} fields for {member_count} assets")]
    InvalidFaceNormalGroupFieldCount {
        provided: usize,
        member_count: usize,
    },
    #[error(
        "resident face-normal group member {member}: upload has {provided} values, but the mesh has {triangle_count} triangles"
    )]
    InvalidFaceNormalGroupOutputCount {
        member: usize,
        provided: usize,
        triangle_count: usize,
    },
    #[error(
        "resident face-normal group member {member} contains a non-finite value at index {index}"
    )]
    NonFiniteFaceNormalGroupOutput { member: usize, index: usize },
    #[error(
        "topology replacement has {triangle_count} triangles, but the retained triangle-material channel has {material_count} entries"
    )]
    IncompatibleMaterialCount {
        triangle_count: usize,
        material_count: usize,
    },
}

pub type GpuMeshAssetResult<T> = Result<T, GpuMeshAssetError>;

/// Monotonic content generations for invalidating downstream resident work.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuMeshGenerations {
    pub positions: u64,
    pub topology: u64,
    pub attributes: u64,
}

/// A half-open dirty interval in vertex or triangle index space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuMeshDirtyRange {
    pub start: u32,
    pub end: u32,
}

/// Content changed since the last call to [`GpuMeshAsset::take_dirty_ranges`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuMeshDirtyRanges {
    pub positions: Vec<GpuMeshDirtyRange>,
    pub topology: Vec<GpuMeshDirtyRange>,
    pub attributes: Vec<GpuMeshDirtyRange>,
}

/// One undirected edge with every input edge occurrence retained.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuMeshEdge {
    pub vertices: [u32; 2],
    pub incident_offset: u32,
    pub incident_count: u32,
}

/// One directed local-edge occurrence. Duplicate and collapsed edges are not
/// deduplicated, so arbitrary polygon soups retain their exact incidence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuMeshEdgeIncident {
    pub triangle: u32,
    pub local_edge: u32,
    /// `1` follows ascending vertex order, `2` descending, and `0` denotes a
    /// collapsed edge whose two endpoint indices are equal.
    pub direction: u32,
}

/// CPU mirror of the exact incidence uploaded alongside the mesh.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuMeshIncidence {
    vertex_offsets: Vec<u32>,
    vertex_triangles: Vec<u32>,
    edges: Vec<GpuMeshEdge>,
    edge_incidents: Vec<GpuMeshEdgeIncident>,
}

impl GpuMeshIncidence {
    pub fn vertex_offsets(&self) -> &[u32] {
        &self.vertex_offsets
    }

    pub fn vertex_triangles(&self) -> &[u32] {
        &self.vertex_triangles
    }

    pub fn edges(&self) -> &[GpuMeshEdge] {
        &self.edges
    }

    pub fn edge_incidents(&self) -> &[GpuMeshEdgeIncident] {
        &self.edge_incidents
    }
}

/// The evidence-based execution destination. CPU-visible normals retain the
/// CPU path; GPU execution is recommended only when the consumer keeps the
/// output resident and can amortize upload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuNormalDestination {
    GpuResident,
    CpuVisible,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuNormalBackend {
    Cpu,
    Gpu,
}

/// Conservative policy used until a caller installs hardware-specific
/// crossover data. Cold preparation and every CPU-visible destination retain
/// the CPU path; prepared resident output alone uses the measured GPU lane.
pub fn recommended_normal_backend(
    destination: GpuNormalDestination,
    vertex_count: usize,
    asset_is_prepared: bool,
) -> GpuNormalBackend {
    if !asset_is_prepared {
        return GpuNormalBackend::Cpu;
    }
    match destination {
        // Both certified area- and uniform-weighted resident A/B lanes first
        // clear the 2x median-and-p95 gate at the 15,202-vertex Medium fixture.
        // Do not infer an unmeasured lower crossover from that result.
        GpuNormalDestination::GpuResident if vertex_count >= 15_202 => GpuNormalBackend::Gpu,
        GpuNormalDestination::GpuResident | GpuNormalDestination::CpuVisible => {
            GpuNormalBackend::Cpu
        }
    }
}

/// Evidence-based destination policy for per-face normals. CPU-visible output
/// and cold assets stay on CPU. A prepared resident destination uses GPU only
/// from the first measured fixture that cleared both the median and p95 2x
/// gate on the certified RTX 4090 / Ryzen 7950X run.
pub fn recommended_face_normal_backend(
    destination: GpuNormalDestination,
    triangle_count: usize,
    asset_is_prepared: bool,
) -> GpuNormalBackend {
    if !asset_is_prepared {
        return GpuNormalBackend::Cpu;
    }
    match destination {
        GpuNormalDestination::GpuResident if triangle_count >= 30_400 => GpuNormalBackend::Gpu,
        GpuNormalDestination::GpuResident | GpuNormalDestination::CpuVisible => {
            GpuNormalBackend::Cpu
        }
    }
}

/// Area-weighted vertex normals over the exact indexed triangle soup.
///
/// Every triangle corner is accumulated. Duplicate triangles and orientation
/// conflicts therefore remain observable; degenerate triangles add zero and
/// unreferenced vertices receive a zero normal.
pub fn cpu_vertex_normals(mesh: &Mesh) -> GpuMeshAssetResult<Vec<[f32; 3]>> {
    let incidence = build_incidence(mesh.vertices().len(), mesh.triangles())?;
    cpu_vertex_normals_from_parts(mesh.vertices(), mesh.triangles(), &incidence)
}

fn cpu_vertex_normals_from_parts(
    positions: &[[f32; 3]],
    triangles: &[[u32; 3]],
    incidence: &GpuMeshIncidence,
) -> GpuMeshAssetResult<Vec<[f32; 3]>> {
    let mut normals = Vec::new();
    normals
        .try_reserve_exact(positions.len())
        .map_err(|_| GpuMeshAssetError::Allocation {
            resource: "CPU vertex-normal output",
        })?;
    normals.resize(positions.len(), [0.0; 3]);
    for (vertex, normal) in normals.iter_mut().enumerate() {
        let start = incidence.vertex_offsets[vertex] as usize;
        let end = incidence.vertex_offsets[vertex + 1] as usize;
        let incidents = &incidence.vertex_triangles[start..end];
        let mut direct_sum = Vec3::ZERO;
        let mut minimum_cross_scale = f32::INFINITY;
        let mut maximum_cross_scale = 0.0_f32;
        let mut positive_axes = 0_u8;
        let mut negative_axes = 0_u8;
        let mut direct_safe = true;
        for &triangle_id in incidents {
            let triangle = triangles[triangle_id as usize];
            let a = Vec3::from(positions[triangle[0] as usize]);
            let b = Vec3::from(positions[triangle[1] as usize]);
            let c = Vec3::from(positions[triangle[2] as usize]);
            let ab = b - a;
            let ac = c - a;
            let edge_scale = ab.abs().max(ac.abs()).max_element();
            if !ab.is_finite() || !ac.is_finite() || !(1.0e-12..=1.0e12).contains(&edge_scale) {
                direct_safe = false;
                break;
            }
            let triangle_cross = ab.cross(ac);
            let cross_scale = triangle_cross.abs().max_element();
            if !triangle_cross.is_finite() || cross_scale == 0.0 {
                direct_safe = false;
                break;
            }
            minimum_cross_scale = minimum_cross_scale.min(cross_scale);
            maximum_cross_scale = maximum_cross_scale.max(cross_scale);
            positive_axes |= u8::from(triangle_cross.x > 0.0)
                | (u8::from(triangle_cross.y > 0.0) << 1)
                | (u8::from(triangle_cross.z > 0.0) << 2);
            negative_axes |= u8::from(triangle_cross.x < 0.0)
                | (u8::from(triangle_cross.y < 0.0) << 1)
                | (u8::from(triangle_cross.z < 0.0) << 2);
            if positive_axes & negative_axes != 0 {
                direct_safe = false;
                break;
            }
            direct_sum += triangle_cross;
        }
        direct_safe &= maximum_cross_scale <= minimum_cross_scale * NORMAL_DIRECT_WEIGHT_RATIO;
        if direct_safe {
            *normal = normalize_conditioned_sum(direct_sum);
            continue;
        }

        let mut bin_sums = [Vec3::ZERO; NORMAL_WEIGHT_BIN_COUNT];
        let mut bin_corrections = [Vec3::ZERO; NORMAL_WEIGHT_BIN_COUNT];
        for &triangle_id in incidents {
            let triangle = triangles[triangle_id as usize];
            let a = Vec3::from(positions[triangle[0] as usize]);
            let b = Vec3::from(positions[triangle[1] as usize]);
            let c = Vec3::from(positions[triangle[2] as usize]);
            let Some((cross, log_weight)) = conditioned_triangle_cross(a, b, c) else {
                continue;
            };
            let bin = normal_weight_bin(log_weight);
            let reference_log = normal_weight_bin_reference(bin);
            compensated_add(
                &mut bin_sums[bin],
                &mut bin_corrections[bin],
                cross * (log_weight - reference_log).exp2(),
            );
        }
        let mut sum = Vec3::ZERO;
        let mut maximum_log_weight = f32::NEG_INFINITY;
        for bin in 0..NORMAL_WEIGHT_BIN_COUNT {
            let total = bin_sums[bin] + bin_corrections[bin];
            let total_scale = total.abs().max_element();
            if total_scale <= 0.0 || !total_scale.is_finite() {
                continue;
            }
            let direction = total / total_scale;
            let log_weight = normal_weight_bin_reference(bin) + total_scale.log2();
            if maximum_log_weight.is_finite() {
                if log_weight > maximum_log_weight {
                    sum *= (maximum_log_weight - log_weight).exp2();
                    maximum_log_weight = log_weight;
                    sum += direction;
                } else {
                    sum += direction * (log_weight - maximum_log_weight).exp2();
                }
            } else {
                maximum_log_weight = log_weight;
                sum = direction;
            }
        }
        *normal = normalize_conditioned_sum(sum);
    }
    Ok(normals)
}

fn normal_weight_bin(log_weight: f32) -> usize {
    (((log_weight - NORMAL_WEIGHT_MIN_LOG2) / NORMAL_WEIGHT_BIN_WIDTH).floor() as isize)
        .clamp(0, NORMAL_WEIGHT_BIN_COUNT as isize - 1) as usize
}

fn normal_weight_bin_reference(bin: usize) -> f32 {
    NORMAL_WEIGHT_MIN_LOG2 + (bin + 1) as f32 * NORMAL_WEIGHT_BIN_WIDTH
}

fn compensated_add(sum: &mut Vec3, correction: &mut Vec3, value: Vec3) {
    let previous = *sum;
    let next = previous + value;
    let previous_dominates = previous.abs().cmpge(value.abs());
    let correction_delta = Vec3::select(
        previous_dominates,
        (previous - next) + value,
        (value - next) + previous,
    );
    *correction += correction_delta;
    *sum = next;
}

fn normalize_conditioned_sum(sum: Vec3) -> [f32; 3] {
    let scale = sum.abs().max_element();
    if scale > 0.0 && scale.is_finite() {
        let scaled = sum / scale;
        let length = scaled.length();
        if length > 0.0 && length.is_finite() {
            return (scaled / length).to_array();
        }
    }
    [0.0; 3]
}

/// Returns a cross direction whose components are in a finite scale together
/// with `log2(edge_scale²)`. The split representation makes valid tiny and
/// huge f32 triangles normalizable without squaring their world-space scale.
fn conditioned_triangle_cross(a: Vec3, b: Vec3, c: Vec3) -> Option<(Vec3, f32)> {
    let direct_ab = b - a;
    let direct_ac = c - a;
    let coordinate_scale = a.abs().max(b.abs()).max(c.abs()).max_element();
    let (ab, ac, base_log_scale) =
        if direct_ab.is_finite() && direct_ac.is_finite() && coordinate_scale <= 1.0e30 {
            (direct_ab, direct_ac, 0.0)
        } else {
            // Subtracting opposite finite f32 coordinates can overflow. Scale the
            // coordinates before subtraction, retaining that scale in log space.
            if coordinate_scale <= 0.0 || !coordinate_scale.is_finite() {
                return None;
            }
            (
                b / coordinate_scale - a / coordinate_scale,
                c / coordinate_scale - a / coordinate_scale,
                coordinate_scale.log2(),
            )
        };
    let edge_scale = ab.abs().max(ac.abs()).max_element();
    if edge_scale <= 0.0 || !edge_scale.is_finite() {
        return None;
    }
    let cross = (ab / edge_scale).cross(ac / edge_scale);
    let cross_scale = cross.abs().max_element();
    if cross_scale <= 0.0 || !cross_scale.is_finite() {
        return None;
    }
    // Include the cross magnitude in the external weight and retain only a
    // bounded direction in the accumulator.
    let direction = cross / cross_scale;
    let log_weight = 2.0 * (base_log_scale + edge_scale.log2()) + cross_scale.log2();
    (log_weight.is_finite() && direction.is_finite()).then_some((direction, log_weight))
}

fn build_incidence(
    vertex_count: usize,
    triangles: &[[u32; 3]],
) -> GpuMeshAssetResult<GpuMeshIncidence> {
    let _ = u32::try_from(vertex_count).map_err(|_| GpuMeshAssetError::IndexCapacity)?;
    let _ = u32::try_from(triangles.len()).map_err(|_| GpuMeshAssetError::IndexCapacity)?;
    let corner_count = triangles
        .len()
        .checked_mul(3)
        .ok_or(GpuMeshAssetError::IndexCapacity)?;
    let _ = u32::try_from(corner_count).map_err(|_| GpuMeshAssetError::IndexCapacity)?;

    let mut counts = Vec::new();
    counts
        .try_reserve_exact(vertex_count)
        .map_err(|_| GpuMeshAssetError::Allocation {
            resource: "vertex incidence counts",
        })?;
    counts.resize(vertex_count, 0_u32);
    for (triangle_id, triangle) in triangles.iter().enumerate() {
        for &index in triangle {
            let Some(count) = counts.get_mut(index as usize) else {
                return Err(GpuMeshAssetError::InvalidIndex {
                    triangle: triangle_id,
                    index,
                    vertex_count,
                });
            };
            *count = count
                .checked_add(1)
                .ok_or(GpuMeshAssetError::IndexCapacity)?;
        }
    }

    let offset_count = vertex_count
        .checked_add(1)
        .ok_or(GpuMeshAssetError::IndexCapacity)?;
    let mut vertex_offsets = Vec::new();
    vertex_offsets
        .try_reserve_exact(offset_count)
        .map_err(|_| GpuMeshAssetError::Allocation {
            resource: "vertex incidence offsets",
        })?;
    vertex_offsets.push(0_u32);
    for count in counts {
        let next = vertex_offsets
            .last()
            .copied()
            .unwrap_or(0)
            .checked_add(count)
            .ok_or(GpuMeshAssetError::IndexCapacity)?;
        vertex_offsets.push(next);
    }
    let mut cursors = try_copy_slice(&vertex_offsets[..vertex_count], "vertex incidence cursors")?;
    let mut vertex_triangles = Vec::new();
    vertex_triangles
        .try_reserve_exact(corner_count)
        .map_err(|_| GpuMeshAssetError::Allocation {
            resource: "vertex triangle incidence",
        })?;
    vertex_triangles.resize(corner_count, 0);

    let mut edge_occurrences = Vec::new();
    edge_occurrences
        .try_reserve_exact(corner_count)
        .map_err(|_| GpuMeshAssetError::Allocation {
            resource: "edge occurrences",
        })?;
    for (triangle_id, triangle) in triangles.iter().enumerate() {
        let triangle_id = triangle_id as u32;
        for &vertex in triangle {
            let cursor = &mut cursors[vertex as usize];
            vertex_triangles[*cursor as usize] = triangle_id;
            *cursor += 1;
        }
        for local_edge in 0..3 {
            let from = triangle[local_edge];
            let to = triangle[(local_edge + 1) % 3];
            let (key, direction) = if from < to {
                ([from, to], 1)
            } else if from > to {
                ([to, from], 2)
            } else {
                ([from, to], 0)
            };
            edge_occurrences.push((
                key,
                GpuMeshEdgeIncident {
                    triangle: triangle_id,
                    local_edge: local_edge as u32,
                    direction,
                },
            ));
        }
    }

    edge_occurrences.sort_unstable_by(|left, right| {
        left.0
            .cmp(&right.0)
            .then_with(|| left.1.triangle.cmp(&right.1.triangle))
            .then_with(|| left.1.local_edge.cmp(&right.1.local_edge))
    });
    let mut edges = Vec::new();
    edges
        .try_reserve_exact(edge_occurrences.len())
        .map_err(|_| GpuMeshAssetError::Allocation {
            resource: "edge records",
        })?;
    let mut edge_incidents = Vec::new();
    edge_incidents
        .try_reserve_exact(corner_count)
        .map_err(|_| GpuMeshAssetError::Allocation {
            resource: "edge incidence",
        })?;
    let mut occurrence = 0;
    while occurrence < edge_occurrences.len() {
        let vertices = edge_occurrences[occurrence].0;
        let begin = occurrence;
        while occurrence < edge_occurrences.len() && edge_occurrences[occurrence].0 == vertices {
            occurrence += 1;
        }
        let incident_offset =
            u32::try_from(edge_incidents.len()).map_err(|_| GpuMeshAssetError::IndexCapacity)?;
        let incident_count =
            u32::try_from(occurrence - begin).map_err(|_| GpuMeshAssetError::IndexCapacity)?;
        edge_incidents.extend(
            edge_occurrences[begin..occurrence]
                .iter()
                .map(|entry| entry.1),
        );
        edges.push(GpuMeshEdge {
            vertices,
            incident_offset,
            incident_count,
        });
    }

    Ok(GpuMeshIncidence {
        vertex_offsets,
        vertex_triangles,
        edges,
        edge_incidents,
    })
}

fn try_copy_slice<T: Copy>(source: &[T], resource: &'static str) -> GpuMeshAssetResult<Vec<T>> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(source.len())
        .map_err(|_| GpuMeshAssetError::Allocation { resource })?;
    result.extend_from_slice(source);
    Ok(result)
}

#[cfg(feature = "gpu-core")]
fn try_map_slice<T, U, F>(
    source: &[T],
    resource: &'static str,
    mut map: F,
) -> GpuMeshAssetResult<Vec<U>>
where
    F: FnMut(&T) -> U,
{
    let mut result = Vec::new();
    result
        .try_reserve_exact(source.len())
        .map_err(|_| GpuMeshAssetError::Allocation { resource })?;
    result.extend(source.iter().map(&mut map));
    Ok(result)
}

#[cfg(feature = "gpu-core")]
fn try_clone_attributes(attributes: &MeshAttributes) -> GpuMeshAssetResult<MeshAttributes> {
    Ok(MeshAttributes {
        normals: attributes
            .normals
            .as_deref()
            .map(|values| try_copy_slice(values, "normal attribute mirror"))
            .transpose()?,
        tangents: attributes
            .tangents
            .as_deref()
            .map(|values| try_copy_slice(values, "tangent attribute mirror"))
            .transpose()?,
        tex_coords_0: attributes
            .tex_coords_0
            .as_deref()
            .map(|values| try_copy_slice(values, "texture-coordinate attribute mirror"))
            .transpose()?,
        colors_0: attributes
            .colors_0
            .as_deref()
            .map(|values| try_copy_slice(values, "color attribute mirror"))
            .transpose()?,
    })
}

#[cfg(feature = "gpu-core")]
fn position_magnitude(position: &[f32; 3]) -> f32 {
    position[0]
        .abs()
        .max(position[1].abs())
        .max(position[2].abs())
}

#[cfg(feature = "gpu-core")]
fn maximum_referenced_position_magnitude(
    positions: &[[f32; 3]],
    incidence: &GpuMeshIncidence,
) -> (f32, usize) {
    let mut maximum = 0.0_f32;
    let mut count = 0;
    for (vertex, position) in positions.iter().enumerate() {
        if incidence.vertex_offsets[vertex] == incidence.vertex_offsets[vertex + 1] {
            continue;
        }
        let magnitude = position_magnitude(position);
        if magnitude > maximum {
            maximum = magnitude;
            count = 1;
        } else if magnitude == maximum {
            count += 1;
        }
    }
    (maximum, count)
}

#[cfg(feature = "gpu-core")]
fn push_dirty_range(
    ranges: &mut Vec<GpuMeshDirtyRange>,
    start: usize,
    end: usize,
) -> GpuMeshAssetResult<()> {
    if start == end {
        return Ok(());
    }
    let candidate = GpuMeshDirtyRange {
        start: u32::try_from(start).map_err(|_| GpuMeshAssetError::IndexCapacity)?,
        end: u32::try_from(end).map_err(|_| GpuMeshAssetError::IndexCapacity)?,
    };
    ranges
        .try_reserve(1)
        .map_err(|_| GpuMeshAssetError::Allocation {
            resource: "dirty ranges",
        })?;
    let mut merged = candidate;
    let insert_at = ranges.partition_point(|range| range.end < merged.start);
    let mut merge_end = insert_at;
    while merge_end < ranges.len() && ranges[merge_end].start <= merged.end {
        merged.start = merged.start.min(ranges[merge_end].start);
        merged.end = merged.end.max(ranges[merge_end].end);
        merge_end += 1;
    }
    if merge_end > insert_at {
        ranges[insert_at] = merged;
        ranges.drain(insert_at + 1..merge_end);
    } else {
        ranges.insert(insert_at, merged);
    }
    Ok(())
}

#[cfg(feature = "gpu-core")]
fn try_clone_dirty_ranges(source: &GpuMeshDirtyRanges) -> GpuMeshAssetResult<GpuMeshDirtyRanges> {
    Ok(GpuMeshDirtyRanges {
        positions: try_copy_slice(&source.positions, "position dirty ranges")?,
        topology: try_copy_slice(&source.topology, "topology dirty ranges")?,
        attributes: try_copy_slice(&source.attributes, "attribute dirty ranges")?,
    })
}

#[cfg(feature = "gpu-core")]
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PackedPosition([f32; 4]);

#[cfg(feature = "gpu-core")]
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PackedTriangle([u32; 4]);

#[cfg(feature = "gpu-core")]
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PackedEdge([u32; 4]);

#[cfg(feature = "gpu-core")]
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PackedEdgeIncident([u32; 4]);

#[cfg(feature = "gpu-core")]
#[derive(Clone, Copy)]
enum GpuVertexNormalKernel {
    Area,
    Uniform,
    Angle,
}

/// Where a shader's text is, its length, the entry point and its constants.
#[cfg(feature = "gpu-core")]
type KernelKey = (usize, usize, String, Vec<(String, u64)>);

#[cfg(feature = "gpu-core")]
struct GpuMeshRuntime {
    #[cfg(not(target_arch = "wasm32"))]
    waiter: crate::gpu_wait::GpuWaiter,
    device: KeptDevice,
    queue: wgpu::Queue,
    /// Explicit layouts of the exact normal kernels (face: bindings 0, 1, 4;
    /// vertex: 0-4), so prepared meshes bind them before the pipelines exist.
    face_normal_layout: wgpu::BindGroupLayout,
    vertex_normal_layout: wgpu::BindGroupLayout,
    /// The two-pass vertex kernels: the vertex bindings plus the per-triangle
    /// binary64 terms (binding 5).
    face_term_layout: wgpu::BindGroupLayout,
    /// `gpu_normals_exact.wgsl` pipelines (see [`ExactNormalKernel`]), built
    /// on first use: the software binary64 makes them slow to compile (FXC
    /// on D3D12 especially), and most devices never compute normals.
    exact_normal_pipelines: [std::sync::OnceLock<wgpu::ComputePipeline>; 10],
    exact_normal_shader: std::sync::OnceLock<wgpu::ShaderModule>,
    angle_normals_pipeline: wgpu::ComputePipeline,
    normal_pack_pipeline: wgpu::ComputePipeline,
    closest_query_pipeline: wgpu::ComputePipeline,
    closest_coop_pipeline: wgpu::ComputePipeline,
    /// `gpu_mesh_query.wgsl`, kept for pipelines built on first use.
    query_shader: wgpu::ShaderModule,
    /// SIGNED=1 split and cooperative pipelines, built on first use.
    signed_closest_pipelines: std::sync::OnceLock<[wgpu::ComputePipeline; 2]>,
    /// SOURCE_TIES variants, unsigned and signed.
    source_tie_closest_pipelines: [std::sync::OnceLock<[wgpu::ComputePipeline; 2]>; 2],
    /// Unsigned WARM_START closest-point pipelines, by SOURCE_TIES.
    warm_closest_pipelines: [std::sync::OnceLock<[wgpu::ComputePipeline; 2]>; 2],
    /// Cooperative closest-point pipelines with the even-odd sign in the
    /// same dispatch, without and with SOURCE_TIES, built on first use.
    even_odd_coop_pipelines: [std::sync::OnceLock<wgpu::ComputePipeline>; 2],
    /// `gpu_mesh_parity.wgsl`, built on first use.
    parity_pipeline: std::sync::OnceLock<wgpu::ComputePipeline>,
    winding_pipeline: std::sync::OnceLock<wgpu::ComputePipeline>,
    /// `gpu_mesh_sign_fix.wgsl`: host-decided exact signs, built on first use.
    sign_fix_pipeline: std::sync::OnceLock<wgpu::ComputePipeline>,
    distance_pack_pipeline: std::sync::OnceLock<wgpu::ComputePipeline>,
    /// `gpu_mesh_refit.wgsl`: its layout, the per-level pipeline and the
    /// single-workgroup run of small levels, built on first use.
    refit_pipeline: std::sync::OnceLock<(
        wgpu::BindGroupLayout,
        wgpu::ComputePipeline,
        wgpu::ComputePipeline,
    )>,
    /// `gpu_mesh_positions_expand.wgsl`, built on first use.
    expand_pipeline: std::sync::OnceLock<wgpu::ComputePipeline>,
    /// Plane-slice pipelines (`gpu_slice_plane.wgsl` and
    /// `gpu_slice_topology.wgsl`), shared by every slicer of this device.
    slice_pipelines: [std::sync::OnceLock<Vec<wgpu::ComputePipeline>>; 3],
    /// `gpu_oriented_bounds.wgsl` entry points, built on first use.
    oriented_bounds_pipelines: std::sync::OnceLock<Vec<wgpu::ComputePipeline>>,
    /// See [`GpuMeshDevice::kernel`].
    kernels: Mutex<HashMap<KernelKey, wgpu::ComputePipeline>>,
    kernel_shaders: Mutex<HashMap<(usize, usize), wgpu::ShaderModule>>,
    pointcloud_query_pipeline: wgpu::ComputePipeline,
    pointcloud_query_wide_pipeline: wgpu::ComputePipeline,
    pointcloud_coop_pipeline: wgpu::ComputePipeline,
    pointcloud_coop_wide_pipeline: wgpu::ComputePipeline,
    pointcloud_fallback_pipeline: wgpu::ComputePipeline,
    first_hit_raycast_pipeline: wgpu::ComputePipeline,
    first_hit_raycast_split_pipeline: wgpu::ComputePipeline,
    /// The split kernel that also writes the triangle of each hit.
    first_hit_triangle_pipeline: std::sync::OnceLock<wgpu::ComputePipeline>,
    limits: wgpu::Limits,
    adapter_name: String,
    adapter_backend: wgpu::Backend,
    device_error: ErrorShared<Mutex<Option<String>>>,
}

#[cfg(feature = "gpu-core")]
#[derive(Clone, Copy)]
enum ExactNormalKernel {
    Face = 0,
    /// One pass per vertex, every incident term recomputed (the fallback
    /// when the per-triangle term buffer does not fit).
    Area = 1,
    Uniform = 2,
    /// Per-triangle binary64 terms, then the per-vertex sums.
    AreaTerms = 3,
    UnitTerms = 4,
    SumTerms = 5,
    /// The face kernel's software f32 and f64 passes (after `Face`, the
    /// guarded hardware pass).
    FaceSoftF32 = 6,
    FaceF64 = 7,
    /// The guarded hardware vertex pass before `AreaTerms`/`UnitTerms` and
    /// `SumTerms`, which then run only for what it flagged.
    AreaGuarded = 8,
    UniformGuarded = 9,
}

/// The three face-normal passes, in dispatch order.
#[cfg(feature = "gpu-core")]
const EXACT_FACE_PASSES: [ExactNormalKernel; 3] = [
    ExactNormalKernel::Face,
    ExactNormalKernel::FaceSoftF32,
    ExactNormalKernel::FaceF64,
];

#[cfg(feature = "gpu-core")]
impl GpuMeshRuntime {
    /// Waits for a submission; device loss and recorded errors fail the wait.
    #[cfg(not(target_arch = "wasm32"))]
    async fn finish<const CHECKS: bool>(
        &self,
        submission: wgpu::SubmissionIndex,
        done: impl FnMut() -> bool,
    ) -> GpuMeshAssetResult<()> {
        self.waiter
            .wait::<CHECKS>(&self.device, &self.queue, submission, done)
            .await
            .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        self.check_device()
    }

    /// The exact face / area / uniform normal pipeline, built on first use.
    fn exact_normal_pipeline(&self, kernel: ExactNormalKernel) -> &wgpu::ComputePipeline {
        self.exact_normal_pipelines[kernel as usize].get_or_init(|| {
            let module = self.exact_normal_shader.get_or_init(|| {
                self.device
                    .kept_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("BoolCompute exact normal shader"),
                        source: wgpu::ShaderSource::Wgsl(
                            concat!(
                                include_str!("shaders/gpu_softf64.wgsl"),
                                include_str!("shaders/gpu_normals_exact.wgsl")
                            )
                            .into(),
                        ),
                    })
            });
            let (label, layout, entry_point) = match kernel {
                ExactNormalKernel::Face => (
                    "BoolCompute exact face-normal pipeline",
                    &self.face_normal_layout,
                    "face_normals_exact",
                ),
                ExactNormalKernel::Area => (
                    "BoolCompute exact area vertex-normal pipeline",
                    &self.vertex_normal_layout,
                    "vertex_normals_area_exact",
                ),
                ExactNormalKernel::Uniform => (
                    "BoolCompute exact uniform vertex-normal pipeline",
                    &self.vertex_normal_layout,
                    "vertex_normals_uniform_exact",
                ),
                ExactNormalKernel::AreaTerms => (
                    "BoolCompute exact area face-term pipeline",
                    &self.face_term_layout,
                    "face_terms_area_exact",
                ),
                ExactNormalKernel::UnitTerms => (
                    "BoolCompute exact unit face-term pipeline",
                    &self.face_term_layout,
                    "face_terms_unit_exact",
                ),
                ExactNormalKernel::SumTerms => (
                    "BoolCompute exact vertex term-sum pipeline",
                    &self.face_term_layout,
                    "vertex_normals_from_terms_exact",
                ),
                ExactNormalKernel::FaceSoftF32 => (
                    "BoolCompute exact software-f32 face-normal pipeline",
                    &self.face_normal_layout,
                    "face_normals_soft_f32_exact",
                ),
                ExactNormalKernel::FaceF64 => (
                    "BoolCompute exact f64 face-normal pipeline",
                    &self.face_normal_layout,
                    "face_normals_f64_exact",
                ),
                ExactNormalKernel::AreaGuarded => (
                    "BoolCompute guarded area vertex-normal pipeline",
                    &self.face_term_layout,
                    "vertex_normals_area_guarded",
                ),
                ExactNormalKernel::UniformGuarded => (
                    "BoolCompute guarded uniform vertex-normal pipeline",
                    &self.face_term_layout,
                    "vertex_normals_uniform_guarded",
                ),
            };
            let pipeline_layout =
                self.device
                    .kept_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some(label),
                        bind_group_layouts: &[Some(layout)],
                        immediate_size: 0,
                    });
            self.device
                .kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pipeline_layout),
                    module,
                    entry_point: Some(entry_point),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                })
        })
    }

    fn check_device(&self) -> GpuMeshAssetResult<()> {
        if let Some(message) = self.device_error.lock().as_ref() {
            Err(GpuMeshAssetError::DeviceUnavailable(message.clone()))
        } else {
            Ok(())
        }
    }
}

#[cfg(feature = "gpu-core")]
fn record_device_error(state: &Mutex<Option<String>>, message: String) {
    let mut state = state.lock();
    if state.is_none() {
        *state = Some(message);
    }
}

/// The native device-limit override: `CRATER_GPU_LIMITS`, else the
/// pre-rename `BOOLCOMPUTE_GPU_LIMITS`, so existing scripts and test
/// briefs keep working through the Crater rename. `var` reads one variable.
#[cfg(all(feature = "gpu-core", not(target_arch = "wasm32")))]
fn gpu_limits_override(var: impl Fn(&str) -> Option<String>) -> Option<String> {
    var("CRATER_GPU_LIMITS").or_else(|| var("BOOLCOMPUTE_GPU_LIMITS"))
}

#[cfg(all(test, feature = "gpu-core", not(target_arch = "wasm32")))]
mod gpu_limits_override_tests {
    use super::gpu_limits_override;

    fn read<'a>(set: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |name| {
            set.iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| (*value).to_owned())
        }
    }

    #[test]
    fn crater_name_wins_and_the_old_name_is_the_fallback() {
        assert_eq!(gpu_limits_override(read(&[])), None);
        assert_eq!(
            gpu_limits_override(read(&[("BOOLCOMPUTE_GPU_LIMITS", "webgpu-default")])).as_deref(),
            Some("webgpu-default")
        );
        assert_eq!(
            gpu_limits_override(read(&[("CRATER_GPU_LIMITS", "webgpu-default")])).as_deref(),
            Some("webgpu-default")
        );
        assert_eq!(
            gpu_limits_override(read(&[
                ("CRATER_GPU_LIMITS", "adapter"),
                ("BOOLCOMPUTE_GPU_LIMITS", "webgpu-default"),
            ]))
            .as_deref(),
            Some("adapter")
        );
    }
}

/// Shared WebGPU device and pipelines for a prepared mesh scene.
#[cfg(feature = "gpu-core")]
#[derive(Clone)]
pub struct GpuMeshDevice {
    runtime: GpuShared<GpuMeshRuntime>,
}

#[cfg(feature = "gpu-core")]
impl GpuMeshDevice {
    /// Builds the exact face and area/uniform vertex-normal pipelines now.
    /// They are otherwise built on the first normal computation, so that a
    /// device that never computes normals does not pay their compilation
    /// (seconds on D3D12's FXC for the software binary64).
    pub fn prepare_normal_pipelines(&self) {
        // The one-pass vertex kernels run only when the per-triangle terms
        // do not fit; they stay on first use.
        for kernel in [
            ExactNormalKernel::Face,
            ExactNormalKernel::FaceSoftF32,
            ExactNormalKernel::FaceF64,
            ExactNormalKernel::AreaGuarded,
            ExactNormalKernel::UniformGuarded,
            ExactNormalKernel::AreaTerms,
            ExactNormalKernel::UnitTerms,
            ExactNormalKernel::SumTerms,
        ] {
            self.runtime.exact_normal_pipeline(kernel);
        }
    }

    pub async fn request() -> GpuMeshAssetResult<Self> {
        Self::request_with_backends(wgpu::Backends::all()).await
    }

    /// [`Self::request`] restricted to `backends`, e.g. to test the D3D12
    /// path that `request` may also pick on Windows.
    #[doc(hidden)]
    pub async fn request_with_backends(backends: wgpu::Backends) -> GpuMeshAssetResult<Self> {
        let adapter = request_adapter(backends)
            .await
            .ok_or(GpuMeshAssetError::AdapterUnavailable)?;
        Self::from_adapter(adapter).await
    }

    /// The software (fallback) adapter of `backends`, e.g. D3D12's WARP,
    /// which never fuses `mad`: the strictest D3D12 arithmetic test.
    #[doc(hidden)]
    pub async fn request_fallback_with_backends(
        backends: wgpu::Backends,
    ) -> GpuMeshAssetResult<Self> {
        // wgpu panics without any graphics system.
        if wgpu::Instance::enabled_backend_features().is_empty() {
            return Err(GpuMeshAssetError::AdapterUnavailable);
        }
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = backends;
        let adapter = wgpu::Instance::new(descriptor)
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: true,
                compatible_surface: None,
                ..Default::default()
            })
            .await
            .map_err(|_| GpuMeshAssetError::AdapterUnavailable)?;
        Self::from_adapter(adapter).await
    }

    async fn from_adapter(adapter: wgpu::Adapter) -> GpuMeshAssetResult<Self> {
        let descriptor = Self::descriptor(&adapter)?;
        let (device, queue) = adapter
            .request_device(&descriptor)
            .await
            .map_err(|error| GpuMeshAssetError::DeviceRequest(error.to_string()))?;
        let info = adapter.get_info();
        let limits = descriptor.required_limits;
        Self::from_device(device, queue, limits, info.name, info.backend).await
    }

    /// What the device needs, or an error when the adapter does not have it.
    pub(crate) fn descriptor(
        adapter: &wgpu::Adapter,
    ) -> GpuMeshAssetResult<wgpu::DeviceDescriptor<'static>> {
        // Native devices use every adapter limit. Setting
        // `CRATER_GPU_LIMITS=webgpu-default` (or the pre-rename
        // `BOOLCOMPUTE_GPU_LIMITS`) caps them at the WebGPU defaults that
        // every browser guarantees, to test browser behavior natively.
        #[cfg(not(target_arch = "wasm32"))]
        let limits = match gpu_limits_override(|name| std::env::var(name).ok()).as_deref() {
            Some("webgpu-default") => wgpu::Limits::default(),
            _ => adapter.limits(),
        };
        #[cfg(target_arch = "wasm32")]
        let limits = adapter.limits();
        if limits.max_storage_buffers_per_shader_stage < 5 {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "normal-kernel storage bindings",
                required: 5,
                limit: u64::from(limits.max_storage_buffers_per_shader_stage),
            });
        }
        if limits.max_compute_workgroup_size_x < NORMAL_WORKGROUP_SIZE
            || limits.max_compute_invocations_per_workgroup < NORMAL_WORKGROUP_SIZE
        {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "normal-kernel workgroup size",
                required: u64::from(NORMAL_WORKGROUP_SIZE),
                limit: u64::from(
                    limits
                        .max_compute_workgroup_size_x
                        .min(limits.max_compute_invocations_per_workgroup),
                ),
            });
        }
        // Native only, when offered: storage buffers the host can map, so a
        // small kernel output can be written straight into host-visible
        // memory instead of being copied after the kernel. It only relaxes
        // buffer-usage validation; no existing buffer changes its memory.
        #[cfg(not(target_arch = "wasm32"))]
        let optional_features = {
            let mut supported = wgpu::Features::MAPPABLE_PRIMARY_BUFFERS;
            if adapter.get_info().backend == wgpu::Backend::Vulkan {
                supported |= wgpu::Features::SHADER_F64;
            }
            adapter.features() & supported
        };
        #[cfg(target_arch = "wasm32")]
        let optional_features = wgpu::Features::empty();
        Ok(wgpu::DeviceDescriptor {
            label: Some("BoolCompute reusable mesh device"),
            required_features: optional_features,
            required_limits: limits,
            ..Default::default()
        })
    }

    /// Builds the shared pipelines on a device that already exists.
    pub(crate) async fn from_device(
        device: wgpu::Device,
        queue: wgpu::Queue,
        limits: wgpu::Limits,
        adapter_name: String,
        adapter_backend: wgpu::Backend,
    ) -> GpuMeshAssetResult<Self> {
        let device = KeptDevice::new(device);
        let device_error = ErrorShared::new(Mutex::new(None));
        let lost_state = device_error.clone();
        device.set_device_lost_callback(move |reason, message| {
            record_device_error(&lost_state, format!("device lost ({reason:?}): {message}"));
        });
        let uncaptured_state = device_error.clone();
        device.on_uncaptured_error(ErrorShared::new(move |error| {
            record_device_error(&uncaptured_state, format!("uncaptured wgpu error: {error}"));
        }));
        let validation_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.kept_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute reusable vertex-normal shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gpu_asset_normals.wgsl").into()),
        });
        // Face normals and area/uniform vertex normals carry the CPU's bits
        // (`gpu_normals_exact.wgsl`, built on first use); angle weights use
        // the conditioned f32 kernel.
        let normal_layout = |label, bindings: &[(u32, bool)]| {
            let entries: Vec<_> = bindings
                .iter()
                .map(|&(binding, read_only)| wgpu::BindGroupLayoutEntry {
                    binding,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                })
                .collect();
            device.kept_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries: &entries,
            })
        };
        let face_normal_layout = normal_layout(
            "BoolCompute exact face-normal layout",
            &[(0, true), (1, true), (4, false)],
        );
        let vertex_normal_layout = normal_layout(
            "BoolCompute exact vertex-normal layout",
            &[(0, true), (1, true), (2, true), (3, true), (4, false)],
        );
        let face_term_layout = normal_layout(
            "BoolCompute exact face-term layout",
            &[
                (0, true),
                (1, true),
                (2, true),
                (3, true),
                (4, false),
                (5, false),
            ],
        );
        let angle_normals_pipeline =
            device.kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("BoolCompute reusable angle-weighted vertex-normal pipeline"),
                layout: None,
                module: &shader,
                entry_point: Some("vertex_normals_angle"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        let pack_shader = device.kept_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute packed normal readback shader"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("shaders/gpu_asset_normal_pack.wgsl").into(),
            ),
        });
        let normal_pack_pipeline =
            device.kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("BoolCompute packed normal readback pipeline"),
                layout: None,
                module: &pack_shader,
                entry_point: Some("pack_normals"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        let mut query_source =
            std::borrow::Cow::Borrowed(include_str!("shaders/gpu_mesh_query.wgsl"));
        // Test hook: force the cooperative kernels' exact fallbacks.
        if crate::screen_env::var("CRATER_FORCE_QUERY_FALLBACK").is_some_and(|v| v == "1") {
            query_source = query_source
                .replace(
                    "const FORCE_FALLBACK: bool = false;",
                    "const FORCE_FALLBACK: bool = true;",
                )
                .into();
        }
        let query_shader = device.kept_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU-resident closest-query shader"),
            source: wgpu::ShaderSource::Wgsl(query_source),
        });
        let closest_query_pipeline =
            device.kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("BoolCompute GPU-resident closest-query pipeline"),
                layout: None,
                module: &query_shader,
                entry_point: Some("closest_projections"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        let closest_coop_pipeline =
            device.kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("BoolCompute GPU-resident cooperative closest-query pipeline"),
                layout: None,
                module: &query_shader,
                entry_point: Some("closest_projections_coop"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        let pointcloud_query_shader = device.kept_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU-resident point-cloud query shader"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("shaders/gpu_pointcloud_query.wgsl").into(),
            ),
        });
        let pointcloud_pipeline = |label, lane_bits: f64| {
            device.kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &pointcloud_query_shader,
                entry_point: Some("nearest_points"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[("LANE_BITS", lane_bits)],
                    ..Default::default()
                },
                cache: None,
            })
        };
        let pointcloud_query_pipeline =
            pointcloud_pipeline("BoolCompute GPU-resident point-cloud query pipeline", 3.0);
        let pointcloud_query_wide_pipeline = pointcloud_pipeline(
            "BoolCompute GPU-resident wide point-cloud query pipeline",
            5.0,
        );
        let pointcloud_coop = |label, capacity: f64| {
            device.kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &pointcloud_query_shader,
                entry_point: Some("nearest_points_coop"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[("COOP_CAPACITY", capacity)],
                    ..Default::default()
                },
                cache: None,
            })
        };
        let pointcloud_coop_pipeline = pointcloud_coop(
            "BoolCompute GPU-resident cooperative point-cloud query pipeline",
            256.0,
        );
        let pointcloud_coop_wide_pipeline = pointcloud_coop(
            "BoolCompute GPU-resident wide cooperative point-cloud query pipeline",
            512.0,
        );
        // Eight-lane exact re-run of only the queries the cooperative pass flagged.
        let pointcloud_fallback_pipeline =
            device.kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("BoolCompute GPU-resident point-cloud fallback pipeline"),
                layout: None,
                module: &pointcloud_query_shader,
                entry_point: Some("nearest_points"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[("FALLBACK_ONLY", 1.0)],
                    ..Default::default()
                },
                cache: None,
            });
        let raycast_shader = device.kept_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU-resident first-hit raycast shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gpu_mesh_raycast.wgsl").into()),
        });
        let first_hit_raycast_pipeline =
            device.kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("BoolCompute GPU-resident first-hit raycast pipeline"),
                layout: None,
                module: &raycast_shader,
                entry_point: Some("first_hits"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        // Eight threads per ray for single-batch dispatch; groups keep one.
        let first_hit_raycast_split_pipeline =
            device.kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("BoolCompute GPU-resident split first-hit raycast pipeline"),
                layout: None,
                module: &raycast_shader,
                entry_point: Some("first_hits_split"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        if let Some(error) = validation_scope.pop().await {
            return Err(GpuMeshAssetError::DeviceRequest(error.to_string()));
        }
        Ok(Self {
            runtime: GpuShared::new(GpuMeshRuntime {
                #[cfg(not(target_arch = "wasm32"))]
                waiter: Default::default(),
                device,
                queue,
                face_normal_layout,
                vertex_normal_layout,
                face_term_layout,
                exact_normal_pipelines: Default::default(),
                exact_normal_shader: std::sync::OnceLock::new(),
                angle_normals_pipeline,
                normal_pack_pipeline,
                closest_query_pipeline,
                closest_coop_pipeline,
                query_shader,
                signed_closest_pipelines: std::sync::OnceLock::new(),
                source_tie_closest_pipelines: Default::default(),
                warm_closest_pipelines: Default::default(),
                even_odd_coop_pipelines: Default::default(),
                parity_pipeline: std::sync::OnceLock::new(),
                winding_pipeline: std::sync::OnceLock::new(),
                sign_fix_pipeline: std::sync::OnceLock::new(),
                distance_pack_pipeline: std::sync::OnceLock::new(),
                refit_pipeline: std::sync::OnceLock::new(),
                expand_pipeline: std::sync::OnceLock::new(),
                slice_pipelines: Default::default(),
                oriented_bounds_pipelines: std::sync::OnceLock::new(),
                kernels: Default::default(),
                kernel_shaders: Default::default(),
                pointcloud_query_pipeline,
                pointcloud_query_wide_pipeline,
                pointcloud_coop_pipeline,
                pointcloud_coop_wide_pipeline,
                pointcloud_fallback_pipeline,
                first_hit_raycast_pipeline,
                first_hit_raycast_split_pipeline,
                first_hit_triangle_pipeline: std::sync::OnceLock::new(),
                limits,
                adapter_name,
                adapter_backend,
                device_error,
            }),
        })
    }

    pub fn adapter_name(&self) -> &str {
        &self.runtime.adapter_name
    }

    /// The wgpu backend the device was created on (Vulkan, D3D12, ...).
    pub fn adapter_backend(&self) -> wgpu::Backend {
        self.runtime.adapter_backend
    }

    pub fn prepare_mesh(&self, mesh: &Mesh) -> GpuMeshAssetResult<GpuMeshAsset> {
        self.runtime.check_device()?;
        GpuMeshAsset::new::<false>(self.runtime.clone(), mesh)
    }

    #[cfg(target_arch = "wasm32")]
    pub(crate) fn prepare_unmapped_mesh(&self, mesh: &Mesh) -> GpuMeshAssetResult<GpuMeshAsset> {
        self.runtime.check_device()?;
        GpuMeshAsset::new::<true>(self.runtime.clone(), mesh)
    }

    /// Encodes [`GpuMeshAsset::compute_vertex_normals_resident`] and its
    /// relatives for buffers laid out like those of an asset: positions,
    /// triangles, incidence offsets, incident triangles, and the output.
    #[allow(dead_code)]
    pub(crate) fn encode_vertex_normals_of(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        weighting: crate::VertexNormalWeighting,
        buffers: [&wgpu::Buffer; 5],
        vertices: usize,
        triangles: usize,
        largest_coordinate: f32,
    ) -> GpuMeshAssetResult<()> {
        let runtime = &*self.runtime;
        check_normal_range("resident vertex normals", largest_coordinate)?;
        let limits = &runtime.limits;
        let dispatch = normal_dispatch_dimensions(limits, vertices, "normal-kernel dispatch")?;
        let [positions, faces, offsets, incident, output] = buffers;
        let group = |layout| {
            create_normal_bind_group(runtime, layout, positions, faces, offsets, incident, output)
        };
        let unit_terms = match weighting {
            crate::VertexNormalWeighting::Angle => {
                let pipeline = &runtime.angle_normals_pipeline;
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &group(&pipeline.get_bind_group_layout(0)), &[]);
                pass.dispatch_workgroups(dispatch.0, dispatch.1, 1);
                return Ok(());
            }
            crate::VertexNormalWeighting::Area => false,
            crate::VertexNormalWeighting::Uniform => true,
        };
        let pick = |unit, area| runtime.exact_normal_pipeline(if unit_terms { unit } else { area });
        let bytes = triangles as u64 * 24;
        let limit = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        if bytes > limit || limits.max_storage_buffers_per_shader_stage < 6 {
            pass.set_pipeline(pick(ExactNormalKernel::Uniform, ExactNormalKernel::Area));
            pass.set_bind_group(0, &group(&runtime.vertex_normal_layout), &[]);
            pass.dispatch_workgroups(dispatch.0, dispatch.1, 1);
            return Ok(());
        }
        let terms = runtime.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute exact vertex-normal face terms"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let entries: Vec<_> = buffers
            .into_iter()
            .chain([&terms])
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let group = runtime.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BoolCompute exact face-term bind group"),
            layout: &runtime.face_term_layout,
            entries: &entries,
        });
        let faces = normal_dispatch_dimensions(limits, triangles, "face-term dispatch")?;
        let sums = normal_dispatch_dimensions(
            limits,
            vertices
                .div_ceil(SUM_VERTICES_PER_GROUP)
                .saturating_mul(NORMAL_WORKGROUP_SIZE as usize),
            "vertex-sum dispatch",
        )?;
        pass.set_bind_group(0, &group, &[]);
        for (pipeline, (x, y)) in [
            (
                pick(ExactNormalKernel::UniformGuarded, ExactNormalKernel::AreaGuarded),
                dispatch,
            ),
            (pick(ExactNormalKernel::UnitTerms, ExactNormalKernel::AreaTerms), faces),
            (runtime.exact_normal_pipeline(ExactNormalKernel::SumTerms), sums),
        ] {
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups(x, y, 1);
        }
        Ok(())
    }

    /// Encodes [`GpuMeshAsset::compute_face_normals_resident`] for buffers laid
    /// out like those of an asset: positions, triangles, and the output.
    #[allow(dead_code)]
    pub(crate) fn encode_face_normals_of(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        [positions, triangles, output]: [&wgpu::Buffer; 3],
        count: usize,
        largest_coordinate: f32,
    ) -> GpuMeshAssetResult<()> {
        check_normal_range("resident face normals", largest_coordinate)?;
        let (x, y) =
            normal_dispatch_dimensions(&self.runtime.limits, count, "face-normal dispatch")?;
        let group = create_face_normal_bind_group(&self.runtime, positions, triangles, output);
        pass.set_bind_group(0, &group, &[]);
        for kernel in EXACT_FACE_PASSES {
            pass.set_pipeline(self.runtime.exact_normal_pipeline(kernel));
            pass.dispatch_workgroups(x, y, 1);
        }
        Ok(())
    }

    // The standalone gpu_asset integration test includes this source file as
    // its own module, where the companion gpu_mesh_ops module is absent.
    #[allow(dead_code)]
    pub(crate) fn raw_device(&self) -> &KeptDevice {
        &self.runtime.device
    }

    /// Device owning the browser preview's resident buffers.
    #[doc(hidden)]
    pub fn preview_device(&self) -> &wgpu::Device {
        self.raw_device()
    }

    /// The queue of [`Self::preview_device`].
    #[doc(hidden)]
    pub fn preview_queue(&self) -> &wgpu::Queue {
        self.raw_queue()
    }

    #[allow(dead_code)]
    pub(crate) fn raw_queue(&self) -> &wgpu::Queue {
        &self.runtime.queue
    }

    /// Waits for a submission without blocking the thread (see
    /// [`crate::gpu_wait`]); also runs pending mapping callbacks.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) async fn finish_polled(
        &self,
        submission: wgpu::SubmissionIndex,
    ) -> GpuMeshAssetResult<()> {
        self.runtime.finish::<false>(submission, || false).await
    }

    /// [`Self::finish_polled`], also done as soon as `done` (checked after
    /// every poll) holds, e.g. when the submission's own mapping callback
    /// fired while later submissions keep the queue busy.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) async fn finish_polled_until(
        &self,
        submission: wgpu::SubmissionIndex,
        done: impl FnMut() -> bool,
    ) -> GpuMeshAssetResult<()> {
        self.runtime.finish::<true>(submission, done).await
    }

    /// Waits for everything submitted so far.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) async fn finish_all(&self) -> GpuMeshAssetResult<()> {
        self.finish_polled(self.raw_queue().submit(None)).await
    }

    /// [`Self::finish_polled`] natively; in the browser, the queue reports
    /// when its work is done.
    pub(crate) async fn finish_submitted(
        &self,
        submission: wgpu::SubmissionIndex,
    ) -> GpuMeshAssetResult<()> {
        #[cfg(not(target_arch = "wasm32"))]
        return self.finish_polled(submission).await;
        #[cfg(target_arch = "wasm32")]
        {
            let _ = submission;
            let (sender, done) = futures_channel::oneshot::channel();
            self.raw_queue().on_submitted_work_done(move || {
                let _ = sender.send(());
            });
            done.await.map_err(|_| {
                GpuMeshAssetError::Execution("submitted work callback dropped".into())
            })?;
            self.check_device()
        }
    }

    /// [`Self::finish_polled`] for functions that are not async: blocks.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn finish_polled_blocking(
        &self,
        submission: wgpu::SubmissionIndex,
    ) -> GpuMeshAssetResult<()> {
        crate::gpu_wait::wait_blocking(self.raw_device(), submission)
            .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        self.check_device()
    }

    #[allow(dead_code)]
    pub(crate) fn raw_limits(&self) -> &wgpu::Limits {
        &self.runtime.limits
    }

    #[allow(dead_code)]
    pub(crate) fn closest_query_pipeline(&self) -> &wgpu::ComputePipeline {
        &self.runtime.closest_query_pipeline
    }

    #[allow(dead_code)]
    pub(crate) fn closest_coop_pipeline(&self) -> &wgpu::ComputePipeline {
        &self.runtime.closest_coop_pipeline
    }

    /// Exact even-odd containment pass of signed-distance batches
    /// (`gpu_mesh_parity.wgsl`, WINDING=0).
    #[allow(dead_code)]
    pub(crate) fn parity_pipeline(&self) -> &wgpu::ComputePipeline {
        self.exact_sign_pipeline(&self.runtime.parity_pipeline, false)
    }

    /// Exact non-zero winding pass of distance maps (WINDING=1).
    pub(crate) fn winding_pipeline(&self) -> &wgpu::ComputePipeline {
        self.exact_sign_pipeline(&self.runtime.winding_pipeline, true)
    }

    fn exact_sign_pipeline<'a>(
        &'a self,
        slot: &'a std::sync::OnceLock<wgpu::ComputePipeline>,
        winding: bool,
    ) -> &'a wgpu::ComputePipeline {
        slot.get_or_init(|| {
            let device = &self.runtime.device;
            let shader = device.kept_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("BoolCompute GPU-resident exact containment shader"),
                source: wgpu::ShaderSource::Wgsl(
                    include_str!("shaders/gpu_mesh_parity.wgsl").into(),
                ),
            });
            let constants = [("WINDING", if winding { 1.0 } else { 0.0 })];
            device.kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("BoolCompute GPU-resident exact containment pipeline"),
                layout: None,
                module: &shader,
                entry_point: Some("exact_signs_coop"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                },
                cache: None,
            })
        })
    }

    /// `apply_sign_fixes`: scatters host-decided signed `w` words into the
    /// resident closest-point rows in one dispatch.
    pub(crate) fn sign_fix_pipeline(&self) -> &wgpu::ComputePipeline {
        self.runtime.sign_fix_pipeline.get_or_init(|| {
            let device = &self.runtime.device;
            let shader = device.kept_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("BoolCompute GPU-resident exact sign fix shader"),
                source: wgpu::ShaderSource::Wgsl(
                    include_str!("shaders/gpu_mesh_sign_fix.wgsl").into(),
                ),
            });
            device.kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("BoolCompute GPU-resident exact sign fix pipeline"),
                layout: None,
                module: &shader,
                entry_point: Some("apply_sign_fixes"),
                compilation_options: Default::default(),
                cache: None,
            })
        })
    }

    /// `closest_projections_coop_even_odd`: the cooperative closest-point
    /// pass that also applies the exact even-odd sign (`Bvh::contains`, the
    /// parity pass's rule), or with `source_ties` its SOURCE_TIES variant.
    pub(crate) fn closest_even_odd_coop_pipeline(
        &self,
        source_ties: bool,
    ) -> &wgpu::ComputePipeline {
        let runtime = &self.runtime;
        runtime.even_odd_coop_pipelines[usize::from(source_ties)].get_or_init(|| {
            let constants = [("SOURCE_TIES", if source_ties { 1.0 } else { 0.0 })];
            runtime
                .device
                .kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("BoolCompute GPU-resident even-odd closest-point pipeline"),
                    layout: None,
                    module: &runtime.query_shader,
                    entry_point: Some("closest_projections_coop_even_odd"),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &constants,
                        ..Default::default()
                    },
                    cache: None,
                })
        })
    }

    /// Packs closest projections' squared distances for distance downloads.
    pub(crate) fn distance_pack_pipeline(&self) -> &wgpu::ComputePipeline {
        let runtime = &self.runtime;
        runtime.distance_pack_pipeline.get_or_init(|| {
            let shader = runtime
                .device
                .kept_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("BoolCompute closest-distance pack shader"),
                    source: wgpu::ShaderSource::Wgsl(
                        include_str!("shaders/gpu_mesh_query_pack.wgsl").into(),
                    ),
                });
            runtime
                .device
                .kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("BoolCompute closest-distance pack pipeline"),
                    layout: None,
                    module: &shader,
                    entry_point: Some("pack_squared_distances"),
                    compilation_options: Default::default(),
                    cache: None,
                })
        })
    }

    /// The plane-slice pipelines of `slot` (0: classification, 1: contour
    /// topology, 2: complete closed contours), built by `build` on first use.
    #[allow(dead_code)]
    pub(crate) fn slice_pipelines(
        &self,
        slot: usize,
        build: impl FnOnce(&KeptDevice) -> Vec<wgpu::ComputePipeline>,
    ) -> &[wgpu::ComputePipeline] {
        let runtime = &self.runtime;
        runtime.slice_pipelines[slot].get_or_init(|| build(&runtime.device))
    }

    /// The pipeline of an entry point with the layout that the shader implies,
    /// built on first use and kept for the device's lifetime. A preparation is
    /// then fast from the second one on.
    pub(crate) fn kernel(
        &self,
        shader: &'static str,
        entry: &str,
        constants: &[(&str, f64)],
    ) -> wgpu::ComputePipeline {
        let runtime = &self.runtime;
        let text = (shader.as_ptr() as usize, shader.len());
        let named = |&(name, value): &(&str, f64)| (name.to_owned(), value.to_bits());
        let given = constants.iter().map(named).collect();
        let key = (text.0, text.1, entry.to_owned(), given);
        if let Some(pipeline) = runtime.kernels.lock().get(&key) {
            return pipeline.clone();
        }
        let module = {
            let mut shaders = runtime.kernel_shaders.lock();
            let build = || {
                let source = wgpu::ShaderSource::Wgsl(shader.into());
                runtime
                    .device
                    .kept_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some(entry),
                        source,
                    })
            };
            shaders.entry(text).or_insert_with(build).clone()
        };
        let descriptor = wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants,
                ..Default::default()
            },
            cache: None,
        };
        let pipeline = runtime.device.kept_compute_pipeline(&descriptor);
        runtime.kernels.lock().insert(key, pipeline.clone());
        pipeline
    }

    /// The oriented-bounds screening pipelines, built by `build` on first
    /// use and kept for the device's lifetime.
    pub(crate) fn oriented_bounds_pipelines(
        &self,
        build: impl FnOnce(&KeptDevice) -> Vec<wgpu::ComputePipeline>,
    ) -> &[wgpu::ComputePipeline] {
        self.runtime
            .oriented_bounds_pipelines
            .get_or_init(|| build(&self.runtime.device))
    }

    /// Expansion of tightly packed xyz uploads into vec4 positions.
    #[allow(dead_code)]
    pub(crate) fn expand_pipeline(&self) -> &wgpu::ComputePipeline {
        let runtime = &self.runtime;
        runtime.expand_pipeline.get_or_init(|| {
            let shader = runtime
                .device
                .kept_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("BoolCompute position expansion shader"),
                    source: wgpu::ShaderSource::Wgsl(
                        include_str!("shaders/gpu_mesh_positions_expand.wgsl").into(),
                    ),
                });
            runtime
                .device
                .kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("BoolCompute position expansion pipeline"),
                    layout: None,
                    module: &shader,
                    entry_point: Some("expand_positions"),
                    compilation_options: Default::default(),
                    cache: None,
                })
        })
    }

    /// Level-by-level BVH refit of refittable mesh queries (one level per
    /// dispatch, or a run of small levels in one workgroup); its layout has a
    /// dynamic-offset uniform for the level or run.
    #[allow(dead_code)]
    pub(crate) fn refit_pipeline(
        &self,
    ) -> &(wgpu::BindGroupLayout, wgpu::ComputePipeline, wgpu::ComputePipeline) {
        let runtime = &self.runtime;
        runtime.refit_pipeline.get_or_init(|| {
            let device = &runtime.device;
            let shader = device.kept_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("BoolCompute GPU query BVH refit shader"),
                source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gpu_mesh_refit.wgsl").into()),
            });
            let buffer = |binding, ty| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            };
            let storage = |read_only| wgpu::BufferBindingType::Storage { read_only };
            let layout = device.kept_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("BoolCompute GPU query BVH refit layout"),
                entries: &[
                    buffer(0, storage(true)),
                    buffer(1, storage(true)),
                    buffer(2, storage(false)),
                    buffer(3, storage(true)),
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: true,
                            min_binding_size: wgpu::BufferSize::new(8),
                        },
                        count: None,
                    },
                ],
            });
            let pipeline_layout = device.kept_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            let pipeline = |entry_point| {
                device.kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("BoolCompute GPU query BVH refit pipeline"),
                    layout: Some(&pipeline_layout),
                    module: &shader,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    cache: None,
                })
            };
            let level = pipeline("refit_level");
            let run = pipeline("refit_level_run");
            (layout, level, run)
        })
    }

    /// Split and cooperative closest-point pipelines; `signed` selects the
    /// SIGNED=1 variants, compiled on first use.
    #[allow(dead_code)]
    pub(crate) fn closest_pipelines(&self, signed: bool) -> [&wgpu::ComputePipeline; 2] {
        let runtime = &self.runtime;
        if !signed {
            return [&runtime.closest_query_pipeline, &runtime.closest_coop_pipeline];
        }
        let [split, coop] = runtime.signed_closest_pipelines.get_or_init(|| {
            let create = |entry_point| {
                let constants: &[(&str, f64)] = &[("SIGNED", 1.0)];
                runtime
                    .device
                    .kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("BoolCompute GPU-resident signed-distance pipeline"),
                        layout: None,
                        module: &runtime.query_shader,
                        entry_point: Some(entry_point),
                        compilation_options: wgpu::PipelineCompilationOptions {
                            constants,
                            ..Default::default()
                        },
                        cache: None,
                    })
            };
            [
                create("closest_projections"),
                create("closest_projections_coop"),
            ]
        });
        [split, coop]
    }

    /// [`Self::closest_pipelines`], or with `source_ties` the SOURCE_TIES
    /// variants (equal distances keep the lowest source triangle).
    pub(crate) fn closest_pipelines_for(
        &self,
        signed: bool,
        source_ties: bool,
    ) -> [&wgpu::ComputePipeline; 2] {
        if !source_ties {
            return self.closest_pipelines(signed);
        }
        let runtime = &self.runtime;
        let [split, coop] =
            runtime.source_tie_closest_pipelines[usize::from(signed)].get_or_init(|| {
                let sign = if signed { 1.0 } else { 0.0 };
                let create = |entry_point| {
                    let constants = [("SIGNED", sign), ("SOURCE_TIES", 1.0)];
                    runtime
                        .device
                        .kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some("BoolCompute GPU-resident closest-triangle pipeline"),
                            layout: None,
                            module: &runtime.query_shader,
                            entry_point: Some(entry_point),
                            compilation_options: wgpu::PipelineCompilationOptions {
                                constants: &constants,
                                ..Default::default()
                            },
                            cache: None,
                        })
                };
                [
                    create("closest_projections"),
                    create("closest_projections_coop"),
                ]
            });
        [split, coop]
    }

    /// The unsigned split and cooperative closest-point pipelines with the
    /// ICP warm start (WARM_START=1, see `gpu_mesh_query.wgsl`), compiled on
    /// first use: queries with `w = 2` seed their search with the distance to
    /// the row's previous projection.
    #[allow(dead_code)]
    pub(crate) fn warm_closest_pipelines(&self, source_ties: bool) -> [&wgpu::ComputePipeline; 2] {
        let runtime = &self.runtime;
        let [split, coop] =
            runtime.warm_closest_pipelines[usize::from(source_ties)].get_or_init(|| {
                let ties = if source_ties { 1.0 } else { 0.0 };
                let create = |entry_point| {
                    let constants = [("SOURCE_TIES", ties), ("WARM_START", 1.0)];
                    runtime
                        .device
                        .kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some("BoolCompute GPU-resident warm closest-point pipeline"),
                            layout: None,
                            module: &runtime.query_shader,
                            entry_point: Some(entry_point),
                            compilation_options: wgpu::PipelineCompilationOptions {
                                constants: &constants,
                                ..Default::default()
                            },
                            cache: None,
                        })
                };
                [
                    create("closest_projections"),
                    create("closest_projections_coop"),
                ]
            });
        [split, coop]
    }

    #[allow(dead_code)]
    /// `wide` (clouds of 2^20+ points): a 512-entry stack instead of 256.
    pub(crate) fn pointcloud_coop_pipeline(&self, wide: bool) -> &wgpu::ComputePipeline {
        if wide {
            &self.runtime.pointcloud_coop_wide_pipeline
        } else {
            &self.runtime.pointcloud_coop_pipeline
        }
    }

    #[allow(dead_code)]
    pub(crate) fn pointcloud_fallback_pipeline(&self) -> &wgpu::ComputePipeline {
        &self.runtime.pointcloud_fallback_pipeline
    }

    #[allow(dead_code)]
    /// `wide`: 32 threads per query instead of 8 (see the shader).
    pub(crate) fn pointcloud_query_pipeline(&self, wide: bool) -> &wgpu::ComputePipeline {
        if wide {
            &self.runtime.pointcloud_query_wide_pipeline
        } else {
            &self.runtime.pointcloud_query_pipeline
        }
    }

    #[allow(dead_code)]
    pub(crate) fn first_hit_raycast_pipeline(&self) -> &wgpu::ComputePipeline {
        &self.runtime.first_hit_raycast_pipeline
    }

    #[allow(dead_code)]
    pub(crate) fn first_hit_raycast_split_pipeline(&self) -> &wgpu::ComputePipeline {
        &self.runtime.first_hit_raycast_split_pipeline
    }

    #[allow(dead_code)]
    pub(crate) fn first_hit_triangle_pipeline(&self) -> &wgpu::ComputePipeline {
        self.runtime.first_hit_triangle_pipeline.get_or_init(|| {
            const DECIDED: &str = "        if !valid || triangle == 0xffffffffu {";
            let source = include_str!("shaders/gpu_mesh_raycast.wgsl");
            debug_assert_eq!(source.matches(DECIDED).count(), 1);
            let source = source.replace(
                DECIDED,
                &format!("        output_triangles[ray_index] = triangle;\n{DECIDED}"),
            ) + "\n@group(0) @binding(5) var<storage, read_write> output_triangles: array<u32>;\n";
            let device = &self.runtime.device;
            let module = device.kept_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Crater first-hit rays with triangles"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            device.kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Crater first-hit rays with triangles"),
                layout: None,
                module: &module,
                entry_point: Some("first_hits_split"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        })
    }

    /// An error after the device was lost or reported a fault that nobody
    /// waited for.
    #[doc(hidden)]
    pub fn check_device(&self) -> GpuMeshAssetResult<()> {
        self.runtime.check_device()
    }

    #[allow(dead_code)]
    pub(crate) fn same_device(&self, other: &GpuMeshDevice) -> bool {
        GpuShared::ptr_eq(&self.runtime, &other.runtime)
    }

    #[allow(dead_code)]
    pub(crate) fn owns_asset(&self, asset: &GpuMeshAsset) -> bool {
        GpuShared::ptr_eq(&self.runtime, &asset.runtime)
    }

    #[cfg(test)]
    #[doc(hidden)]
    pub fn inject_device_error_for_test(&self, message: &str) {
        record_device_error(&self.runtime.device_error, message.to_owned());
    }
}

/// Rejects counts that cannot fit the buffers required by the resident normal
/// path before allocating CPU incidence scratch or asking wgpu to allocate.
#[cfg(feature = "gpu-core")]
pub fn validate_gpu_mesh_resource_limits(
    limits: &wgpu::Limits,
    vertex_count: usize,
    triangle_count: usize,
) -> GpuMeshAssetResult<()> {
    let corner_count = triangle_count
        .checked_mul(3)
        .ok_or(GpuMeshAssetError::IndexCapacity)?;
    let offset_count = vertex_count
        .checked_add(1)
        .ok_or(GpuMeshAssetError::IndexCapacity)?;
    let _ = u32::try_from(vertex_count).map_err(|_| GpuMeshAssetError::IndexCapacity)?;
    let _ = u32::try_from(triangle_count).map_err(|_| GpuMeshAssetError::IndexCapacity)?;
    let _ = u32::try_from(corner_count).map_err(|_| GpuMeshAssetError::IndexCapacity)?;
    check_storage_bytes::<PackedPosition>(limits, vertex_count, "positions")?;
    check_storage_bytes::<PackedTriangle>(limits, triangle_count, "triangles")?;
    check_storage_bytes::<u32>(limits, offset_count, "vertex incidence offsets")?;
    check_storage_bytes::<u32>(limits, corner_count, "vertex triangle incidence")?;
    check_storage_bytes::<PackedEdgeIncident>(limits, corner_count, "edge incidents")?;
    check_buffer_bytes::<[u32; 3]>(limits, triangle_count, "render indices")?;
    check_storage_bytes::<PackedPosition>(limits, vertex_count, "normal output")
}

/// A scene owns multiple independently reusable GPU mesh assets.
#[cfg(feature = "gpu-core")]
pub struct GpuPreparedScene {
    device: GpuMeshDevice,
    assets: Vec<GpuMeshAsset>,
}

#[cfg(feature = "gpu-core")]
impl GpuPreparedScene {
    pub fn new(device: GpuMeshDevice) -> Self {
        Self {
            device,
            assets: Vec::new(),
        }
    }

    pub fn upload(&mut self, mesh: &Mesh) -> GpuMeshAssetResult<usize> {
        self.assets
            .try_reserve(1)
            .map_err(|_| GpuMeshAssetError::Allocation {
                resource: "prepared scene asset table",
            })?;
        let asset = self.device.prepare_mesh(mesh)?;
        let id = self.assets.len();
        self.assets.push(asset);
        Ok(id)
    }

    pub fn asset(&self, id: usize) -> Option<&GpuMeshAsset> {
        self.assets.get(id)
    }

    pub fn asset_mut(&mut self, id: usize) -> Option<&mut GpuMeshAsset> {
        self.assets.get_mut(id)
    }

    pub fn len(&self) -> usize {
        self.assets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.assets.is_empty()
    }
}

/// The mesh of an operation in GPU buffers with its neighbour lists, laid out
/// as [`GpuMeshAsset`] has them. They come from an asset or from the GPU.
#[cfg(feature = "gpu-core")]
#[derive(Clone, Copy)]
pub(crate) struct NeighborBuffers<'a> {
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub edge_count: usize,
    pub positions: &'a wgpu::Buffer,
    pub triangles: &'a wgpu::Buffer,
    pub vertex_offsets: &'a wgpu::Buffer,
    pub vertex_triangles: &'a wgpu::Buffer,
    pub edges: &'a wgpu::Buffer,
    pub edge_incidents: &'a wgpu::Buffer,
}

#[cfg(feature = "gpu-core")]
impl<'a> From<&'a GpuMeshAsset> for NeighborBuffers<'a> {
    fn from(asset: &'a GpuMeshAsset) -> Self {
        Self {
            vertex_count: asset.vertex_count(),
            triangle_count: asset.triangle_count(),
            edge_count: asset.incidence().edges().len(),
            positions: asset.position_buffer(),
            triangles: asset.triangle_buffer(),
            vertex_offsets: asset.vertex_incident_offset_buffer(),
            vertex_triangles: asset.vertex_incident_triangle_buffer(),
            edges: asset.edge_buffer(),
            edge_incidents: asset.edge_incident_buffer(),
        }
    }
}

#[cfg(feature = "gpu-core")]
struct GpuAttributeBuffers {
    normals: Option<wgpu::Buffer>,
    tangents: Option<wgpu::Buffer>,
    tex_coords_0: Option<wgpu::Buffer>,
    colors_0: Option<wgpu::Buffer>,
    triangle_materials: Option<wgpu::Buffer>,
}

#[cfg(feature = "gpu-core")]
struct GpuFaceNormalBuffers {
    output: wgpu::Buffer,
    packed: wgpu::Buffer,
    readback: wgpu::Buffer,
    compute_bind_group: wgpu::BindGroup,
    pack_bind_group: wgpu::BindGroup,
}

/// Topology, attributes, incidence, and derived output kept resident on one
/// WebGPU device. The CPU mirrors make updates and exact reference comparisons
/// possible without an implicit GPU download.
#[cfg(feature = "gpu-core")]
pub struct GpuMeshAsset {
    runtime: GpuShared<GpuMeshRuntime>,
    positions: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
    attributes: MeshAttributes,
    triangle_materials: Option<Vec<u32>>,
    incidence: GpuMeshIncidence,
    generations: GpuMeshGenerations,
    dirty: GpuMeshDirtyRanges,
    position_buffer: wgpu::Buffer,
    triangle_buffer: wgpu::Buffer,
    render_index_buffer: wgpu::Buffer,
    vertex_offset_buffer: wgpu::Buffer,
    vertex_triangle_buffer: wgpu::Buffer,
    edge_buffer: wgpu::Buffer,
    edge_incident_buffer: wgpu::Buffer,
    attribute_buffers: GpuAttributeBuffers,
    face_normal_buffers: Option<GpuFaceNormalBuffers>,
    /// Per-triangle binary64 terms of the two-pass area/uniform vertex
    /// kernels and their bind group, made on first use; `Some(None)` when
    /// they do not fit the device's limits (the one-pass kernels run).
    face_terms: Option<Option<(wgpu::Buffer, wgpu::BindGroup)>>,
    /// Whether every triangle takes the CPU's f32 face-normal path (the
    /// host twin's cache, as a `Mesh` keeps it); cleared by position updates.
    face_fast_path: Option<bool>,
    normal_output_buffer: wgpu::Buffer,
    normal_packed_buffer: wgpu::Buffer,
    normal_readback_buffer: wgpu::Buffer,
    completion_readback_buffer: wgpu::Buffer,
    normal_bind_group: wgpu::BindGroup,
    uniform_normal_bind_group: wgpu::BindGroup,
    angle_normal_bind_group: wgpu::BindGroup,
    normal_pack_bind_group: wgpu::BindGroup,
    normal_upload_scratch: Vec<PackedPosition>,
    resident_bytes: u64,
    maximum_position_magnitude: f32,
    maximum_position_count: usize,
}

#[cfg(feature = "gpu-core")]
impl GpuMeshAsset {
    fn new<const UNMAPPED_UPLOAD: bool>(
        runtime: GpuShared<GpuMeshRuntime>,
        mesh: &Mesh,
    ) -> GpuMeshAssetResult<Self> {
        validate_gpu_mesh_resource_limits(
            &runtime.limits,
            mesh.vertices().len(),
            mesh.triangles().len(),
        )?;
        let positions = try_copy_slice(mesh.vertices(), "position mirror")?;
        let triangles = try_copy_slice(mesh.triangles(), "triangle mirror")?;
        let attributes = try_clone_attributes(mesh.attributes())?;
        let triangle_materials = mesh
            .triangle_materials()
            .map(|values| try_copy_slice(values, "triangle-material mirror"))
            .transpose()?;
        let incidence = build_incidence(positions.len(), &triangles)?;
        Self::allocate::<UNMAPPED_UPLOAD>(
            runtime,
            positions,
            triangles,
            attributes,
            triangle_materials,
            incidence,
            GpuMeshGenerations {
                positions: 1,
                topology: 1,
                attributes: 1,
            },
            GpuMeshDirtyRanges::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn allocate<const UNMAPPED_UPLOAD: bool>(
        runtime: GpuShared<GpuMeshRuntime>,
        positions: Vec<[f32; 3]>,
        triangles: Vec<[u32; 3]>,
        attributes: MeshAttributes,
        triangle_materials: Option<Vec<u32>>,
        incidence: GpuMeshIncidence,
        generations: GpuMeshGenerations,
        dirty: GpuMeshDirtyRanges,
    ) -> GpuMeshAssetResult<Self> {
        let packed_positions = try_map_slice(&positions, "packed positions", |position| {
            PackedPosition([position[0], position[1], position[2], 0.0])
        })?;
        let packed_triangles = try_map_slice(&triangles, "packed triangles", |triangle| {
            PackedTriangle([triangle[0], triangle[1], triangle[2], 0])
        })?;
        let packed_edges = try_map_slice(&incidence.edges, "packed edges", |edge| {
            PackedEdge([
                edge.vertices[0],
                edge.vertices[1],
                edge.incident_offset,
                edge.incident_count,
            ])
        })?;
        let packed_edge_incidents = try_map_slice(
            &incidence.edge_incidents,
            "packed edge incidents",
            |incident| {
                PackedEdgeIncident([
                    incident.triangle,
                    incident.local_edge,
                    incident.direction,
                    0,
                ])
            },
        )?;

        check_storage_bytes::<PackedPosition>(&runtime.limits, positions.len(), "positions")?;
        check_storage_bytes::<PackedTriangle>(&runtime.limits, triangles.len(), "triangles")?;
        check_buffer_bytes::<[u32; 3]>(&runtime.limits, triangles.len(), "render indices")?;
        check_storage_bytes::<u32>(
            &runtime.limits,
            incidence.vertex_offsets.len(),
            "vertex incidence offsets",
        )?;
        check_storage_bytes::<u32>(
            &runtime.limits,
            incidence.vertex_triangles.len(),
            "vertex triangle incidence",
        )?;
        check_storage_bytes::<PackedEdge>(&runtime.limits, packed_edges.len(), "edge records")?;
        check_storage_bytes::<PackedEdgeIncident>(
            &runtime.limits,
            packed_edge_incidents.len(),
            "edge incidents",
        )?;
        check_storage_bytes::<PackedPosition>(&runtime.limits, positions.len(), "normal output")?;
        check_storage_bytes::<[f32; 3]>(&runtime.limits, positions.len(), "packed normal output")?;

        let upload = |label: &str, bytes: &[u8], usage| {
            #[cfg(target_arch = "wasm32")]
            if UNMAPPED_UPLOAD {
                return create_unmapped_upload(
                    &runtime.device,
                    &runtime.queue,
                    label,
                    bytes,
                    usage,
                );
            }
            create_init_buffer(&runtime.device, label, bytes, usage)
        };
        let position_buffer = upload(
            "BoolCompute resident positions",
            bytemuck::cast_slice(&packed_positions),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        );
        let triangle_buffer = upload(
            "BoolCompute resident triangles",
            bytemuck::cast_slice(&packed_triangles),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let render_index_buffer = upload(
            "BoolCompute resident render indices",
            bytemuck::cast_slice(&triangles),
            wgpu::BufferUsages::INDEX,
        );
        let vertex_offset_buffer = upload(
            "BoolCompute resident vertex incidence offsets",
            bytemuck::cast_slice(&incidence.vertex_offsets),
            wgpu::BufferUsages::STORAGE,
        );
        let vertex_triangle_buffer = upload(
            "BoolCompute resident vertex triangle incidence",
            bytemuck::cast_slice(&incidence.vertex_triangles),
            wgpu::BufferUsages::STORAGE,
        );
        let edge_buffer = upload(
            "BoolCompute resident edge records",
            bytemuck::cast_slice(&packed_edges),
            wgpu::BufferUsages::STORAGE,
        );
        let edge_incident_buffer = upload(
            "BoolCompute resident edge incidents",
            bytemuck::cast_slice(&packed_edge_incidents),
            wgpu::BufferUsages::STORAGE,
        );
        let attribute_buffers =
            create_attribute_buffers(&runtime, &attributes, triangle_materials.as_deref())?;
        let normal_size = byte_len::<PackedPosition>(positions.len())?;
        let packed_normal_size = byte_len::<[f32; 3]>(positions.len())?;
        let normal_output_buffer = runtime.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute reusable resident normal output"),
            size: normal_size.max(4),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let normal_packed_buffer = runtime.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute reusable packed normal output"),
            size: packed_normal_size.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let normal_readback_buffer = runtime.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute reusable vertex-normal readback"),
            size: packed_normal_size.max(4),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let completion_readback_buffer = runtime.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute resident-operation completion readback"),
            size: 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let normal_bind_group = create_normal_bind_group(
            &runtime,
            &runtime.vertex_normal_layout,
            &position_buffer,
            &triangle_buffer,
            &vertex_offset_buffer,
            &vertex_triangle_buffer,
            &normal_output_buffer,
        );
        let uniform_normal_bind_group = create_normal_bind_group(
            &runtime,
            &runtime.vertex_normal_layout,
            &position_buffer,
            &triangle_buffer,
            &vertex_offset_buffer,
            &vertex_triangle_buffer,
            &normal_output_buffer,
        );
        let angle_normal_bind_group = create_normal_bind_group(
            &runtime,
            &runtime.angle_normals_pipeline.get_bind_group_layout(0),
            &position_buffer,
            &triangle_buffer,
            &vertex_offset_buffer,
            &vertex_triangle_buffer,
            &normal_output_buffer,
        );
        let normal_pack_bind_group =
            create_normal_pack_bind_group(&runtime, &normal_output_buffer, &normal_packed_buffer);
        let resident_bytes = [
            byte_len::<PackedPosition>(positions.len())?,
            byte_len::<PackedTriangle>(triangles.len())?,
            byte_len::<[u32; 3]>(triangles.len())?,
            byte_len::<u32>(incidence.vertex_offsets.len())?,
            byte_len::<u32>(incidence.vertex_triangles.len())?,
            byte_len::<PackedEdge>(packed_edges.len())?,
            byte_len::<PackedEdgeIncident>(packed_edge_incidents.len())?,
            normal_size,
            packed_normal_size,
            packed_normal_size,
            attribute_resident_bytes(&attributes)?,
            triangle_materials
                .as_ref()
                .map_or(Ok(0), |values| byte_len::<u32>(values.len()))?,
            4,
        ]
        .into_iter()
        .try_fold(0_u64, u64::checked_add)
        .ok_or(GpuMeshAssetError::IndexCapacity)?;
        let (maximum_position_magnitude, maximum_position_count) =
            maximum_referenced_position_magnitude(&positions, &incidence);

        Ok(Self {
            runtime,
            positions,
            triangles,
            attributes,
            triangle_materials,
            incidence,
            generations,
            dirty,
            position_buffer,
            triangle_buffer,
            render_index_buffer,
            vertex_offset_buffer,
            vertex_triangle_buffer,
            edge_buffer,
            edge_incident_buffer,
            attribute_buffers,
            face_normal_buffers: None,
            face_terms: None,
            face_fast_path: None,
            normal_output_buffer,
            normal_packed_buffer,
            normal_readback_buffer,
            completion_readback_buffer,
            normal_bind_group,
            uniform_normal_bind_group,
            angle_normal_bind_group,
            normal_pack_bind_group,
            normal_upload_scratch: Vec::new(),
            resident_bytes,
            maximum_position_magnitude,
            maximum_position_count,
        })
    }

    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

    pub fn generations(&self) -> GpuMeshGenerations {
        self.generations
    }

    #[cfg(test)]
    #[doc(hidden)]
    pub fn set_generations_for_test(&mut self, generations: GpuMeshGenerations) {
        self.generations = generations;
    }

    pub fn dirty_ranges(&self) -> &GpuMeshDirtyRanges {
        &self.dirty
    }

    pub fn take_dirty_ranges(&mut self) -> GpuMeshDirtyRanges {
        std::mem::take(&mut self.dirty)
    }

    pub fn incidence(&self) -> &GpuMeshIncidence {
        &self.incidence
    }

    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    /// Largest absolute coordinate over vertices referenced by a triangle.
    #[allow(dead_code)]
    pub(crate) fn maximum_position_magnitude(&self) -> f32 {
        self.maximum_position_magnitude
    }

    pub fn positions(&self) -> &[[f32; 3]] {
        &self.positions
    }

    pub fn triangles(&self) -> &[[u32; 3]] {
        &self.triangles
    }

    pub fn attributes(&self) -> &MeshAttributes {
        &self.attributes
    }

    pub fn triangle_materials(&self) -> Option<&[u32]> {
        self.triangle_materials.as_deref()
    }

    pub fn update_positions(
        &mut self,
        start: usize,
        positions: &[[f32; 3]],
    ) -> GpuMeshAssetResult<()> {
        self.runtime.check_device()?;
        let end =
            start
                .checked_add(positions.len())
                .ok_or(GpuMeshAssetError::InvalidPositionRange {
                    start,
                    end: usize::MAX,
                    vertex_count: self.positions.len(),
                })?;
        if end > self.positions.len() {
            return Err(GpuMeshAssetError::InvalidPositionRange {
                start,
                end,
                vertex_count: self.positions.len(),
            });
        }
        if let Some(index) = positions
            .iter()
            .position(|position| !Vec3::from(*position).is_finite())
        {
            return Err(GpuMeshAssetError::NonFinitePosition { index });
        }
        if positions.is_empty() {
            return Ok(());
        }
        let packed = try_map_slice(positions, "position update packing", |position| {
            PackedPosition([position[0], position[1], position[2], 0.0])
        })?;
        push_dirty_range(&mut self.dirty.positions, start, end)?;
        let removed_maxima = self.positions[start..end]
            .iter()
            .enumerate()
            .filter(|(local, position)| {
                let vertex = start + local;
                self.incidence.vertex_offsets[vertex] != self.incidence.vertex_offsets[vertex + 1]
                    && position_magnitude(position) == self.maximum_position_magnitude
            })
            .count();
        self.runtime.queue.write_buffer(
            &self.position_buffer,
            byte_len::<PackedPosition>(start)?,
            bytemuck::cast_slice(&packed),
        );
        self.positions[start..end].copy_from_slice(positions);
        self.face_fast_path = None;
        self.maximum_position_count = self.maximum_position_count.saturating_sub(removed_maxima);
        for (local, position) in positions.iter().enumerate() {
            let vertex = start + local;
            if self.incidence.vertex_offsets[vertex] == self.incidence.vertex_offsets[vertex + 1] {
                continue;
            }
            let magnitude = position_magnitude(position);
            if magnitude > self.maximum_position_magnitude {
                self.maximum_position_magnitude = magnitude;
                self.maximum_position_count = 1;
            } else if magnitude == self.maximum_position_magnitude {
                self.maximum_position_count = self.maximum_position_count.saturating_add(1);
            }
        }
        if self.maximum_position_count == 0 {
            (self.maximum_position_magnitude, self.maximum_position_count) =
                maximum_referenced_position_magnitude(&self.positions, &self.incidence);
        }
        self.generations.positions = self.generations.positions.saturating_add(1);
        Ok(())
    }

    /// Explicitly replaces topology and rebuilds all lossless incidence. The
    /// normal path never performs this upload; callers can use the topology
    /// generation to invalidate dependent GPU work.
    pub fn replace_topology(&mut self, triangles: Vec<[u32; 3]>) -> GpuMeshAssetResult<()> {
        self.runtime.check_device()?;
        if triangles.is_empty() {
            return Err(GpuMeshAssetError::EmptyTopology);
        }
        if let Some(materials) = &self.triangle_materials
            && materials.len() != triangles.len()
        {
            return Err(GpuMeshAssetError::IncompatibleMaterialCount {
                triangle_count: triangles.len(),
                material_count: materials.len(),
            });
        }
        validate_gpu_mesh_resource_limits(
            &self.runtime.limits,
            self.positions.len(),
            triangles.len(),
        )?;
        let incidence = build_incidence(self.positions.len(), &triangles)?;
        let old_count = self.triangles.len();
        let new_count = triangles.len();
        let positions = try_copy_slice(&self.positions, "topology-rebuild positions")?;
        let attributes = try_clone_attributes(&self.attributes)?;
        let triangle_materials = self
            .triangle_materials
            .as_ref()
            .map(|values| try_copy_slice(values, "topology-rebuild triangle materials"))
            .transpose()?;
        let mut dirty = try_clone_dirty_ranges(&self.dirty)?;
        dirty.topology.clear();
        push_dirty_range(&mut dirty.topology, 0, old_count.max(new_count))?;
        let next = Self::allocate::<false>(
            self.runtime.clone(),
            positions,
            triangles,
            attributes,
            triangle_materials,
            incidence,
            GpuMeshGenerations {
                positions: self.generations.positions,
                topology: self.generations.topology.saturating_add(1),
                attributes: self.generations.attributes,
            },
            dirty,
        )?;
        *self = next;
        Ok(())
    }

    pub fn update_normals(&mut self, start: usize, normals: &[[f32; 3]]) -> GpuMeshAssetResult<()> {
        self.runtime.check_device()?;
        if self.attribute_buffers.normals.is_none() {
            return Err(GpuMeshAssetError::MissingAttribute { channel: "normals" });
        }
        let end = checked_attribute_end("normals", self.positions.len(), start, normals.len())?;
        if start == end {
            return Ok(());
        }
        let packed = try_map_slice(normals, "normal attribute update packing", |value| {
            PackedPosition([value[0], value[1], value[2], 0.0])
        })?;
        push_dirty_range(&mut self.dirty.attributes, start, end)?;
        let buffer = self
            .attribute_buffers
            .normals
            .as_ref()
            .ok_or(GpuMeshAssetError::MissingAttribute { channel: "normals" })?;
        self.runtime.queue.write_buffer(
            buffer,
            byte_len::<PackedPosition>(start)?,
            bytemuck::cast_slice(&packed),
        );
        if let Some(target) = &mut self.attributes.normals {
            target[start..end].copy_from_slice(normals);
        }
        self.bump_attribute_generation();
        Ok(())
    }

    pub fn update_tangents(
        &mut self,
        start: usize,
        tangents: &[[f32; 4]],
    ) -> GpuMeshAssetResult<()> {
        self.runtime.check_device()?;
        if self.attribute_buffers.tangents.is_none() {
            return Err(GpuMeshAssetError::MissingAttribute {
                channel: "tangents",
            });
        }
        let end = checked_attribute_end("tangents", self.positions.len(), start, tangents.len())?;
        if start == end {
            return Ok(());
        }
        push_dirty_range(&mut self.dirty.attributes, start, end)?;
        let buffer = self.attribute_buffers.tangents.as_ref().ok_or(
            GpuMeshAssetError::MissingAttribute {
                channel: "tangents",
            },
        )?;
        self.runtime.queue.write_buffer(
            buffer,
            byte_len::<[f32; 4]>(start)?,
            bytemuck::cast_slice(tangents),
        );
        if let Some(target) = &mut self.attributes.tangents {
            target[start..end].copy_from_slice(tangents);
        }
        self.bump_attribute_generation();
        Ok(())
    }

    pub fn update_tex_coords_0(
        &mut self,
        start: usize,
        tex_coords: &[[f32; 2]],
    ) -> GpuMeshAssetResult<()> {
        self.runtime.check_device()?;
        if self.attribute_buffers.tex_coords_0.is_none() {
            return Err(GpuMeshAssetError::MissingAttribute {
                channel: "tex_coords_0",
            });
        }
        let end = checked_attribute_end(
            "tex_coords_0",
            self.positions.len(),
            start,
            tex_coords.len(),
        )?;
        if start == end {
            return Ok(());
        }
        push_dirty_range(&mut self.dirty.attributes, start, end)?;
        let buffer = self.attribute_buffers.tex_coords_0.as_ref().ok_or(
            GpuMeshAssetError::MissingAttribute {
                channel: "tex_coords_0",
            },
        )?;
        self.runtime.queue.write_buffer(
            buffer,
            byte_len::<[f32; 2]>(start)?,
            bytemuck::cast_slice(tex_coords),
        );
        if let Some(target) = &mut self.attributes.tex_coords_0 {
            target[start..end].copy_from_slice(tex_coords);
        }
        self.bump_attribute_generation();
        Ok(())
    }

    pub fn update_colors_0(&mut self, start: usize, colors: &[[f32; 4]]) -> GpuMeshAssetResult<()> {
        self.runtime.check_device()?;
        if self.attribute_buffers.colors_0.is_none() {
            return Err(GpuMeshAssetError::MissingAttribute {
                channel: "colors_0",
            });
        }
        let end = checked_attribute_end("colors_0", self.positions.len(), start, colors.len())?;
        if start == end {
            return Ok(());
        }
        push_dirty_range(&mut self.dirty.attributes, start, end)?;
        let buffer = self.attribute_buffers.colors_0.as_ref().ok_or(
            GpuMeshAssetError::MissingAttribute {
                channel: "colors_0",
            },
        )?;
        self.runtime.queue.write_buffer(
            buffer,
            byte_len::<[f32; 4]>(start)?,
            bytemuck::cast_slice(colors),
        );
        if let Some(target) = &mut self.attributes.colors_0 {
            target[start..end].copy_from_slice(colors);
        }
        self.bump_attribute_generation();
        Ok(())
    }

    fn bump_attribute_generation(&mut self) {
        self.generations.attributes = self.generations.attributes.saturating_add(1);
    }

    pub fn cpu_vertex_normals(&self) -> GpuMeshAssetResult<Vec<[f32; 3]>> {
        cpu_vertex_normals_from_parts(&self.positions, &self.triangles, &self.incidence)
    }

    fn ensure_face_normal_buffers(&mut self) -> GpuMeshAssetResult<()> {
        if self.face_normal_buffers.is_some() {
            return Ok(());
        }
        check_storage_bytes::<PackedPosition>(
            &self.runtime.limits,
            self.triangles.len(),
            "face-normal output",
        )?;
        check_storage_bytes::<[f32; 3]>(
            &self.runtime.limits,
            self.triangles.len(),
            "packed face-normal output",
        )?;
        let output_size = byte_len::<PackedPosition>(self.triangles.len())?;
        let packed_size = byte_len::<[f32; 3]>(self.triangles.len())?;
        let output = self.runtime.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute reusable resident face-normal output"),
            size: output_size.max(4),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let packed = self.runtime.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute reusable packed face-normal output"),
            size: packed_size.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = self.runtime.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute reusable face-normal readback"),
            size: packed_size.max(4),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let compute_bind_group = create_face_normal_bind_group(
            &self.runtime,
            &self.position_buffer,
            &self.triangle_buffer,
            &output,
        );
        let pack_bind_group = create_normal_pack_bind_group(&self.runtime, &output, &packed);
        let added_bytes = output_size
            .checked_add(packed_size)
            .and_then(|bytes| bytes.checked_add(packed_size))
            .ok_or(GpuMeshAssetError::IndexCapacity)?;
        self.resident_bytes = self
            .resident_bytes
            .checked_add(added_bytes)
            .ok_or(GpuMeshAssetError::IndexCapacity)?;
        self.face_normal_buffers = Some(GpuFaceNormalBuffers {
            output,
            packed,
            readback,
            compute_bind_group,
            pack_bind_group,
        });
        Ok(())
    }

    /// Computes one oriented unit normal per source triangle directly into a
    /// reusable GPU-resident field, bit for bit those of
    /// [`crate::measure::face_normals`] (`gpu_normals_exact.wgsl`: its f32
    /// path in hardware f32 where guards rule out subnormal flushing, fused
    /// multiply-add and overflow, otherwise its f32 and f64 paths in exact
    /// software binary64). Degenerate triangles
    /// produce zero; open, non-manifold, duplicate, and conflicting faces are
    /// retained in source-triangle order.
    pub fn compute_face_normals_resident(
        &mut self,
    ) -> GpuMeshAssetResult<GpuResidentFaceNormals<'_>> {
        let dispatch = self.prepare_face_normal_dispatch()?;
        let submission = self.submit_face_normals(dispatch);
        let generations = self.generations;
        Ok(GpuResidentFaceNormals {
            asset: self,
            submission: Some(submission),
            generations,
        })
    }

    /// The checks and reusable buffers of a resident face-normal pass; its
    /// dispatch dimensions.
    fn prepare_face_normal_dispatch(&mut self) -> GpuMeshAssetResult<(u32, u32)> {
        self.runtime.check_device()?;
        self.ensure_face_normal_buffers()?;
        if self.maximum_position_magnitude > MAX_GPU_NORMAL_COORDINATE {
            return Err(GpuMeshAssetError::UnsupportedNumericRange {
                operation: "resident face normals",
                observed: self.maximum_position_magnitude,
                limit: MAX_GPU_NORMAL_COORDINATE,
            });
        }
        normal_dispatch_dimensions(
            &self.runtime.limits,
            self.triangles.len(),
            "face-normal-kernel dispatch dimensions",
        )
    }

    /// Encodes and submits the exact face-normal passes and the completion
    /// word (after [`Self::prepare_face_normal_dispatch`]).
    fn submit_face_normals(&self, (dispatch_x, dispatch_y): (u32, u32)) -> wgpu::SubmissionIndex {
        let buffers = self
            .face_normal_buffers
            .as_ref()
            .expect("face-normal buffers were initialized");
        let mut encoder =
            self.runtime
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute resident face-normal dispatch"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute resident face normals"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &buffers.compute_bind_group, &[]);
            for kernel in EXACT_FACE_PASSES {
                pass.set_pipeline(self.runtime.exact_normal_pipeline(kernel));
                pass.dispatch_workgroups(dispatch_x, dispatch_y, 1);
            }
        }
        encoder.copy_buffer_to_buffer(&buffers.output, 0, &self.completion_readback_buffer, 0, 4);
        self.runtime.queue.submit([encoder.finish()])
    }

    /// Face normals both resident and in host memory, with the same bits:
    /// the resident field of [`Self::compute_face_normals_resident`] (the
    /// CPU's bits, computed on the GPU) and the host copy written into
    /// `host` from the asset's own mirrors with the kernel of
    /// [`crate::measure::face_normals`]. Nothing crosses the bus but the
    /// completion word; the returned handle waits for the resident field as
    /// usual. On the parallel streaming path (x86_64, large meshes) the
    /// calling thread encodes and submits the GPU pass while the thread
    /// pool's workers already compute the host copy, then joins them;
    /// otherwise the pass is submitted first.
    pub fn compute_face_normals_resident_and_host(
        &mut self,
        host: &mut Vec<[f32; 3]>,
    ) -> GpuMeshAssetResult<GpuResidentFaceNormals<'_>> {
        let dispatch = self.prepare_face_normal_dispatch()?;
        let mut fast_path = self.face_fast_path;
        let mut submission = None;
        {
            let asset = &*self;
            let mut submit = || submission = Some(asset.submit_face_normals(dispatch));
            // SAFETY: the asset's triangles were validated against its
            // positions when it was prepared, and updates keep the vertex
            // count.
            unsafe {
                crate::face_normals_of_into_cached_overlapped(
                    &asset.positions,
                    &asset.triangles,
                    &mut fast_path,
                    host,
                    &mut submit,
                );
            }
        }
        self.face_fast_path = fast_path;
        let generations = self.generations;
        Ok(GpuResidentFaceNormals {
            asset: self,
            submission,
            generations,
        })
    }

    /// Uploads CPU-computed face normals into the matching reusable resident
    /// destination used by [`Self::compute_face_normals_resident`].
    pub fn upload_face_normals_resident(
        &mut self,
        normals: &[[f32; 3]],
    ) -> GpuMeshAssetResult<GpuResidentFaceNormals<'_>> {
        self.runtime.check_device()?;
        if normals.len() != self.triangles.len() {
            return Err(GpuMeshAssetError::InvalidFaceNormalOutputCount {
                provided: normals.len(),
                triangle_count: self.triangles.len(),
            });
        }
        if let Some(index) = normals
            .iter()
            .position(|normal| normal.iter().any(|component| !component.is_finite()))
        {
            return Err(GpuMeshAssetError::NonFiniteFaceNormalOutput { index });
        }
        self.ensure_face_normal_buffers()?;
        self.normal_upload_scratch.clear();
        self.normal_upload_scratch
            .try_reserve(normals.len())
            .map_err(|_| GpuMeshAssetError::Allocation {
                resource: "resident face-normal upload scratch",
            })?;
        self.normal_upload_scratch.extend(
            normals
                .iter()
                .map(|normal| PackedPosition([normal[0], normal[1], normal[2], 0.0])),
        );
        self.runtime.queue.write_buffer(
            &self
                .face_normal_buffers
                .as_ref()
                .expect("face-normal buffers were initialized")
                .output,
            0,
            bytemuck::cast_slice(&self.normal_upload_scratch),
        );
        let mut encoder =
            self.runtime
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute resident face-normal upload completion"),
                });
        encoder.copy_buffer_to_buffer(
            &self
                .face_normal_buffers
                .as_ref()
                .expect("face-normal buffers were initialized")
                .output,
            0,
            &self.completion_readback_buffer,
            0,
            4,
        );
        let submission = self.runtime.queue.submit([encoder.finish()]);
        let generations = self.generations;
        Ok(GpuResidentFaceNormals {
            asset: self,
            submission: Some(submission),
            generations,
        })
    }

    /// Computes resident face normals for several independently owned assets
    /// of one device in a single command buffer, submission and completion.
    ///
    /// Every member keeps its own reusable destination and the exact
    /// per-member kernel of [`Self::compute_face_normals_resident`]; only the
    /// per-member submissions and completion fences are shared. All members
    /// are validated before anything is encoded or submitted.
    pub fn compute_face_normals_resident_group<'a>(
        assets: impl IntoIterator<Item = &'a mut GpuMeshAsset>,
    ) -> GpuMeshAssetResult<GpuResidentFaceNormalGroup<'a>> {
        let mut assets: Vec<&'a mut GpuMeshAsset> = assets.into_iter().collect();
        Self::check_asset_group(&assets)?;
        for asset in &assets {
            if asset.maximum_position_magnitude > MAX_GPU_NORMAL_COORDINATE {
                return Err(GpuMeshAssetError::UnsupportedNumericRange {
                    operation: "resident face normals",
                    observed: asset.maximum_position_magnitude,
                    limit: MAX_GPU_NORMAL_COORDINATE,
                });
            }
        }
        let mut dispatches = Vec::with_capacity(assets.len());
        for asset in &mut assets {
            asset.ensure_face_normal_buffers()?;
            dispatches.push(normal_dispatch_dimensions(
                &asset.runtime.limits,
                asset.triangles.len(),
                "face-normal-kernel dispatch dimensions",
            )?);
        }
        let runtime = assets[0].runtime.clone();
        let mut encoder = runtime
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute resident face-normal group dispatch"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute resident face-normal group"),
                timestamp_writes: None,
            });
            for kernel in EXACT_FACE_PASSES {
                pass.set_pipeline(runtime.exact_normal_pipeline(kernel));
                for (asset, &(dispatch_x, dispatch_y)) in assets.iter().zip(&dispatches) {
                    pass.set_bind_group(
                        0,
                        &asset
                            .face_normal_buffers
                            .as_ref()
                            .expect("face-normal buffers were initialized")
                            .compute_bind_group,
                        &[],
                    );
                    pass.dispatch_workgroups(dispatch_x, dispatch_y, 1);
                }
            }
        }
        Ok(Self::finish_face_normal_group(assets, encoder))
    }

    /// Uploads CPU-computed face normals for several independently owned
    /// assets into their resident destinations with one shared submission
    /// and completion. Every field is validated before any queue write.
    pub fn upload_face_normals_resident_group<'a, N: AsRef<[[f32; 3]]>>(
        assets: impl IntoIterator<Item = &'a mut GpuMeshAsset>,
        normals: &[N],
    ) -> GpuMeshAssetResult<GpuResidentFaceNormalGroup<'a>> {
        let mut assets: Vec<&'a mut GpuMeshAsset> = assets.into_iter().collect();
        Self::check_asset_group(&assets)?;
        if normals.len() != assets.len() {
            return Err(GpuMeshAssetError::InvalidFaceNormalGroupFieldCount {
                provided: normals.len(),
                member_count: assets.len(),
            });
        }
        // Read each caller field once into its member scratch, validating
        // count and finiteness before ANY queue write.
        for (member, (asset, field)) in assets.iter_mut().zip(normals).enumerate() {
            let field = field.as_ref();
            if field.len() != asset.triangles.len() {
                return Err(GpuMeshAssetError::InvalidFaceNormalGroupOutputCount {
                    member,
                    provided: field.len(),
                    triangle_count: asset.triangles.len(),
                });
            }
            asset.normal_upload_scratch.clear();
            asset
                .normal_upload_scratch
                .try_reserve(field.len())
                .map_err(|_| GpuMeshAssetError::Allocation {
                    resource: "resident face-normal upload scratch",
                })?;
            asset.normal_upload_scratch.extend(
                field
                    .iter()
                    .map(|normal| PackedPosition([normal[0], normal[1], normal[2], 0.0])),
            );
            if let Some(index) = asset
                .normal_upload_scratch
                .iter()
                .position(|packed| packed.0.iter().any(|component| !component.is_finite()))
            {
                return Err(GpuMeshAssetError::NonFiniteFaceNormalGroupOutput { member, index });
            }
        }
        for asset in &mut assets {
            asset.ensure_face_normal_buffers()?;
        }
        for asset in &assets {
            asset.runtime.queue.write_buffer(
                &asset
                    .face_normal_buffers
                    .as_ref()
                    .expect("face-normal buffers were initialized")
                    .output,
                0,
                bytemuck::cast_slice(&asset.normal_upload_scratch),
            );
        }
        let encoder =
            assets[0]
                .runtime
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute resident face-normal group upload completion"),
                });
        Ok(Self::finish_face_normal_group(assets, encoder))
    }

    fn check_asset_group(assets: &[&mut GpuMeshAsset]) -> GpuMeshAssetResult<()> {
        let first = assets.first().ok_or(GpuMeshAssetError::EmptyAssetGroup)?;
        first.runtime.check_device()?;
        if let Some(index) = assets
            .iter()
            .position(|asset| !GpuShared::ptr_eq(&asset.runtime, &first.runtime))
        {
            return Err(GpuMeshAssetError::ForeignGroupMember { index });
        }
        Ok(())
    }

    /// Appends ONE four-byte completion copy after all member work and
    /// submits the group. Queue order makes this copy complete only after
    /// every member's dispatch or upload transfer.
    fn finish_face_normal_group<'a>(
        assets: Vec<&'a mut GpuMeshAsset>,
        #[allow(unused_mut)] mut encoder: wgpu::CommandEncoder,
    ) -> GpuResidentFaceNormalGroup<'a> {
        // WebGPU observes completion through a mapped copy; native targets
        // poll the submission itself and encode that copy only on demand.
        #[cfg(target_arch = "wasm32")]
        encode_group_completion_copy(&assets, &mut encoder);
        let submission = assets[0].runtime.queue.submit([encoder.finish()]);
        let generations = assets.iter().map(|asset| asset.generations).collect();
        GpuResidentFaceNormalGroup {
            assets,
            submission: Some(submission),
            generations,
        }
    }

    /// Dispatches area-weighted normals into the asset's reusable output
    /// buffer, bit for bit those of [`crate::measure::vertex_normals`] (the
    /// CPU's f64 sums in triangle order, in exact software binary64: each
    /// triangle's term once, then each vertex's sum in its incidence order).
    /// No map, copy, completion wait, or CPU allocation is performed.
    ///
    /// Referenced position magnitudes through `1e30` are supported, including
    /// tiny `1e-20` and huge `1e20` facet edges. Larger referenced coordinates
    /// return [`GpuMeshAssetError::UnsupportedNumericRange`]; the CPU reference
    /// remains available for finite f32 coordinates whose direct subtraction
    /// would overflow. Unreferenced positions do not restrict this operation.
    pub fn compute_vertex_normals_resident(
        &mut self,
    ) -> GpuMeshAssetResult<GpuResidentVertexNormals<'_>> {
        self.compute_vertex_normals_resident_with_pipeline(GpuVertexNormalKernel::Area)
    }

    /// Vertex normals both resident and in host memory, with the same bits.
    /// Area and uniform weighting: the resident field (the CPU's bits,
    /// computed on the GPU) is submitted first, and while the GPU runs, the
    /// CPU writes the host copy into `host` from the asset's mirrors and
    /// incidence rows with the kernel of
    /// [`crate::measure::PreparedVertexNormals`]; only the completion word
    /// crosses the bus. Angle weighting returns
    /// [`GpuMeshAssetError::Execution`]: its GPU kernel does not reproduce
    /// the CPU's `atan2`, so the two copies would differ (emit the resident
    /// angle-weighted field with `download` instead).
    pub fn compute_vertex_normals_resident_and_host(
        &mut self,
        weighting: crate::VertexNormalWeighting,
        host: &mut Vec<[f32; 3]>,
    ) -> GpuMeshAssetResult<GpuResidentVertexNormals<'_>> {
        let kernel = match weighting {
            crate::VertexNormalWeighting::Area => GpuVertexNormalKernel::Area,
            crate::VertexNormalWeighting::Uniform => GpuVertexNormalKernel::Uniform,
            crate::VertexNormalWeighting::Angle => {
                return Err(GpuMeshAssetError::Execution(
                    "angle-weighted vertex normals have no bit-identical host twin; use download"
                        .into(),
                ));
            }
        };
        let resident = self.compute_vertex_normals_resident_with_pipeline(kernel)?;
        let asset = &*resident.asset;
        crate::vertex_normals_of_rows_into(
            &asset.positions,
            &asset.triangles,
            &asset.incidence.vertex_offsets,
            &asset.incidence.vertex_triangles,
            weighting,
            host,
        );
        Ok(resident)
    }

    /// Dispatches uniformly weighted adjacent-face vertex normals into the
    /// same reusable resident output buffer as the area-weighted path; like
    /// it, bit for bit those of [`crate::measure::vertex_normals`].
    /// Degenerate faces contribute nothing, while open and non-manifold input
    /// retains every oriented incident face in source-triangle order.
    pub fn compute_uniform_vertex_normals_resident(
        &mut self,
    ) -> GpuMeshAssetResult<GpuResidentVertexNormals<'_>> {
        self.compute_vertex_normals_resident_with_pipeline(GpuVertexNormalKernel::Uniform)
    }

    /// Dispatches corner-angle-weighted adjacent-face vertex normals into the
    /// reusable resident output buffer. Topology and degeneracy semantics are
    /// identical to the robust CPU [`crate::measure::vertex_normals`] path.
    pub fn compute_angle_weighted_vertex_normals_resident(
        &mut self,
    ) -> GpuMeshAssetResult<GpuResidentVertexNormals<'_>> {
        self.compute_vertex_normals_resident_with_pipeline(GpuVertexNormalKernel::Angle)
    }

    /// Makes the per-triangle term buffer on first use; false when it does
    /// not fit (24 bytes per triangle in one binding, six storage buffers).
    fn ensure_face_terms(&mut self) -> GpuMeshAssetResult<bool> {
        if self.face_terms.is_none() {
            let limits = &self.runtime.limits;
            let bytes = (self.triangles.len() as u64).saturating_mul(24).max(24);
            let fits = bytes
                <= u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size)
                && limits.max_storage_buffers_per_shader_stage >= 6;
            self.face_terms = Some(if fits {
                let buffer = self.runtime.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("BoolCompute exact vertex-normal face terms"),
                    size: bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let entries: Vec<_> = [
                    &self.position_buffer,
                    &self.triangle_buffer,
                    &self.vertex_offset_buffer,
                    &self.vertex_triangle_buffer,
                    &self.normal_output_buffer,
                    &buffer,
                ]
                .into_iter()
                .enumerate()
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
                let bind_group =
                    self.runtime
                        .device
                        .create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("BoolCompute exact face-term bind group"),
                            layout: &self.runtime.face_term_layout,
                            entries: &entries,
                        });
                self.resident_bytes = self
                    .resident_bytes
                    .checked_add(bytes)
                    .ok_or(GpuMeshAssetError::IndexCapacity)?;
                Some((buffer, bind_group))
            } else {
                None
            });
        }
        Ok(matches!(self.face_terms, Some(Some(_))))
    }

    /// Encodes the area/uniform vertex normals: when the term buffer exists,
    /// the guarded hardware pass, then the software term and sum passes for
    /// the vertices it flagged; else the one-pass software kernel. Pipelines
    /// and dispatch sizes are resolved by the caller (`terms` = the triangle
    /// dispatch and the sum pass's, three threads per vertex).
    fn encode_exact_vertex_normals(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        unit_terms: bool,
        vertices: (u32, u32),
        terms: Option<((u32, u32), (u32, u32))>,
    ) {
        let runtime = &self.runtime;
        match (&self.face_terms, terms) {
            (Some(Some((_, bind_group))), Some((faces, sums))) => {
                pass.set_pipeline(runtime.exact_normal_pipeline(if unit_terms {
                    ExactNormalKernel::UniformGuarded
                } else {
                    ExactNormalKernel::AreaGuarded
                }));
                pass.set_bind_group(0, bind_group, &[]);
                pass.dispatch_workgroups(vertices.0, vertices.1, 1);
                pass.set_pipeline(runtime.exact_normal_pipeline(if unit_terms {
                    ExactNormalKernel::UnitTerms
                } else {
                    ExactNormalKernel::AreaTerms
                }));
                pass.dispatch_workgroups(faces.0, faces.1, 1);
                pass.set_pipeline(runtime.exact_normal_pipeline(ExactNormalKernel::SumTerms));
                pass.dispatch_workgroups(sums.0, sums.1, 1);
            }
            _ => {
                if unit_terms {
                    pass.set_pipeline(runtime.exact_normal_pipeline(ExactNormalKernel::Uniform));
                    pass.set_bind_group(0, &self.uniform_normal_bind_group, &[]);
                } else {
                    pass.set_pipeline(runtime.exact_normal_pipeline(ExactNormalKernel::Area));
                    pass.set_bind_group(0, &self.normal_bind_group, &[]);
                }
                pass.dispatch_workgroups(vertices.0, vertices.1, 1);
            }
        }
    }

    /// The triangle dispatch of the two-pass kernels and their sum pass's
    /// (`SUM_VERTICES_PER_GROUP` vertices per workgroup), when they run.
    fn face_term_dispatch(&mut self) -> GpuMeshAssetResult<Option<((u32, u32), (u32, u32))>> {
        if !self.ensure_face_terms()? {
            return Ok(None);
        }
        let faces = normal_dispatch_dimensions(
            &self.runtime.limits,
            self.triangles.len(),
            "face-term dispatch dimensions",
        )?;
        let sums = normal_dispatch_dimensions(
            &self.runtime.limits,
            self.positions
                .len()
                .div_ceil(SUM_VERTICES_PER_GROUP)
                .saturating_mul(NORMAL_WORKGROUP_SIZE as usize),
            "vertex-sum dispatch dimensions",
        )?;
        Ok(Some((faces, sums)))
    }

    fn compute_vertex_normals_resident_with_pipeline(
        &mut self,
        kernel: GpuVertexNormalKernel,
    ) -> GpuMeshAssetResult<GpuResidentVertexNormals<'_>> {
        self.runtime.check_device()?;
        if self.maximum_position_magnitude > MAX_GPU_NORMAL_COORDINATE {
            return Err(GpuMeshAssetError::UnsupportedNumericRange {
                operation: "resident vertex normals",
                observed: self.maximum_position_magnitude,
                limit: MAX_GPU_NORMAL_COORDINATE,
            });
        }
        let vertices = normal_dispatch_dimensions(
            &self.runtime.limits,
            self.positions.len(),
            "normal-kernel dispatch dimensions",
        )?;
        let terms = match kernel {
            GpuVertexNormalKernel::Angle => None,
            _ => self.face_term_dispatch()?,
        };
        let mut encoder =
            self.runtime
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute resident vertex-normal dispatch"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute resident vertex normals"),
                timestamp_writes: None,
            });
            match kernel {
                GpuVertexNormalKernel::Area | GpuVertexNormalKernel::Uniform => self
                    .encode_exact_vertex_normals(
                        &mut pass,
                        matches!(kernel, GpuVertexNormalKernel::Uniform),
                        vertices,
                        terms,
                    ),
                GpuVertexNormalKernel::Angle => {
                    pass.set_pipeline(&self.runtime.angle_normals_pipeline);
                    pass.set_bind_group(0, &self.angle_normal_bind_group, &[]);
                    pass.dispatch_workgroups(vertices.0, vertices.1, 1);
                }
            }
        }
        // A four-byte mapped fence makes completion fallible on WebGPU. wgpu's
        // queue callback intentionally hides a rejected JS submission promise;
        // map_async instead reports the rejection/device loss to this API.
        encoder.copy_buffer_to_buffer(
            &self.normal_output_buffer,
            0,
            &self.completion_readback_buffer,
            0,
            4,
        );
        let submission = self.runtime.queue.submit([encoder.finish()]);
        let generations = self.generations;
        Ok(GpuResidentVertexNormals {
            asset: self,
            submission: Some(submission),
            generations,
        })
    }

    /// Uploads an explicitly CPU-computed normal field into the same reusable
    /// resident output buffer used by [`Self::compute_vertex_normals_resident`].
    ///
    /// This is primarily useful for a same-destination CPU/GPU A/B: the CPU
    /// lane includes normal computation plus transfer, while both lanes leave
    /// an ordered `vec4<f32>` field ready for a render or later compute pass.
    /// The returned handle must be waited on before the resident result is
    /// consumed by another queue or downloaded.
    pub fn upload_vertex_normals_resident(
        &mut self,
        normals: &[[f32; 3]],
    ) -> GpuMeshAssetResult<GpuResidentVertexNormals<'_>> {
        self.runtime.check_device()?;
        if normals.len() != self.positions.len() {
            return Err(GpuMeshAssetError::InvalidNormalOutputCount {
                provided: normals.len(),
                vertex_count: self.positions.len(),
            });
        }
        if let Some(index) = normals
            .iter()
            .position(|normal| normal.iter().any(|component| !component.is_finite()))
        {
            return Err(GpuMeshAssetError::NonFiniteNormalOutput { index });
        }
        self.normal_upload_scratch.clear();
        self.normal_upload_scratch
            .try_reserve(normals.len())
            .map_err(|_| GpuMeshAssetError::Allocation {
                resource: "resident normal upload scratch",
            })?;
        self.normal_upload_scratch.extend(
            normals
                .iter()
                .map(|normal| PackedPosition([normal[0], normal[1], normal[2], 0.0])),
        );
        self.runtime.queue.write_buffer(
            &self.normal_output_buffer,
            0,
            bytemuck::cast_slice(&self.normal_upload_scratch),
        );
        let mut encoder =
            self.runtime
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute resident normal-upload completion"),
                });
        encoder.copy_buffer_to_buffer(
            &self.normal_output_buffer,
            0,
            &self.completion_readback_buffer,
            0,
            4,
        );
        let submission = self.runtime.queue.submit([encoder.finish()]);
        let generations = self.generations;
        Ok(GpuResidentVertexNormals {
            asset: self,
            submission: Some(submission),
            generations,
        })
    }

    /// Computes resident vertex normals for several independently owned
    /// assets of one device in one command buffer, submission and completion.
    ///
    /// Each member uses the exact kernel of the matching singleton call
    /// ([`Self::compute_vertex_normals_resident`],
    /// [`Self::compute_uniform_vertex_normals_resident`] or
    /// [`Self::compute_angle_weighted_vertex_normals_resident`]) and keeps its
    /// own reusable destination. Every member is validated before encoding.
    pub fn compute_vertex_normals_resident_group<'a>(
        assets: impl IntoIterator<Item = &'a mut GpuMeshAsset>,
        weighting: crate::VertexNormalWeighting,
    ) -> GpuMeshAssetResult<GpuResidentVertexNormalGroup<'a>> {
        let mut assets: Vec<&'a mut GpuMeshAsset> = assets.into_iter().collect();
        Self::check_asset_group(&assets)?;
        let mut dispatches = Vec::with_capacity(assets.len());
        for asset in &assets {
            if asset.maximum_position_magnitude > MAX_GPU_NORMAL_COORDINATE {
                return Err(GpuMeshAssetError::UnsupportedNumericRange {
                    operation: "resident vertex normals",
                    observed: asset.maximum_position_magnitude,
                    limit: MAX_GPU_NORMAL_COORDINATE,
                });
            }
            dispatches.push(normal_dispatch_dimensions(
                &asset.runtime.limits,
                asset.positions.len(),
                "normal-kernel dispatch dimensions",
            )?);
        }
        let mut term_dispatches = Vec::with_capacity(assets.len());
        for asset in &mut assets {
            term_dispatches.push(match weighting {
                crate::VertexNormalWeighting::Angle => None,
                _ => asset.face_term_dispatch()?,
            });
        }
        let runtime = assets[0].runtime.clone();
        let mut encoder = runtime
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute resident vertex-normal group dispatch"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute resident vertex-normal group"),
                timestamp_writes: None,
            });
            for ((asset, &vertices), &terms) in assets.iter().zip(&dispatches).zip(&term_dispatches)
            {
                match weighting {
                    crate::VertexNormalWeighting::Angle => {
                        pass.set_pipeline(&runtime.angle_normals_pipeline);
                        pass.set_bind_group(0, &asset.angle_normal_bind_group, &[]);
                        pass.dispatch_workgroups(vertices.0, vertices.1, 1);
                    }
                    _ => asset.encode_exact_vertex_normals(
                        &mut pass,
                        weighting == crate::VertexNormalWeighting::Uniform,
                        vertices,
                        terms,
                    ),
                }
            }
        }
        Ok(Self::finish_vertex_normal_group(assets, encoder))
    }

    /// Uploads CPU-computed vertex normals for several independently owned
    /// assets with one shared submission and completion. Every field is
    /// validated before any queue write.
    pub fn upload_vertex_normals_resident_group<'a, N: AsRef<[[f32; 3]]>>(
        assets: impl IntoIterator<Item = &'a mut GpuMeshAsset>,
        normals: &[N],
    ) -> GpuMeshAssetResult<GpuResidentVertexNormalGroup<'a>> {
        let mut assets: Vec<&'a mut GpuMeshAsset> = assets.into_iter().collect();
        Self::check_asset_group(&assets)?;
        if normals.len() != assets.len() {
            return Err(GpuMeshAssetError::InvalidNormalGroupFieldCount {
                provided: normals.len(),
                member_count: assets.len(),
            });
        }
        for (member, (asset, field)) in assets.iter_mut().zip(normals).enumerate() {
            let field = field.as_ref();
            if field.len() != asset.positions.len() {
                return Err(GpuMeshAssetError::InvalidNormalGroupOutputCount {
                    member,
                    provided: field.len(),
                    vertex_count: asset.positions.len(),
                });
            }
            asset.normal_upload_scratch.clear();
            asset
                .normal_upload_scratch
                .try_reserve(field.len())
                .map_err(|_| GpuMeshAssetError::Allocation {
                    resource: "resident normal upload scratch",
                })?;
            asset.normal_upload_scratch.extend(
                field
                    .iter()
                    .map(|normal| PackedPosition([normal[0], normal[1], normal[2], 0.0])),
            );
            if let Some(index) = asset
                .normal_upload_scratch
                .iter()
                .position(|packed| packed.0.iter().any(|component| !component.is_finite()))
            {
                return Err(GpuMeshAssetError::NonFiniteNormalGroupOutput { member, index });
            }
        }
        for asset in &assets {
            asset.runtime.queue.write_buffer(
                &asset.normal_output_buffer,
                0,
                bytemuck::cast_slice(&asset.normal_upload_scratch),
            );
        }
        let encoder =
            assets[0]
                .runtime
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute resident vertex-normal group upload completion"),
                });
        Ok(Self::finish_vertex_normal_group(assets, encoder))
    }

    fn finish_vertex_normal_group<'a>(
        assets: Vec<&'a mut GpuMeshAsset>,
        #[allow(unused_mut)] mut encoder: wgpu::CommandEncoder,
    ) -> GpuResidentVertexNormalGroup<'a> {
        // WebGPU observes completion through a mapped copy; native targets
        // poll the submission itself and encode that copy only on demand.
        #[cfg(target_arch = "wasm32")]
        encode_vertex_group_completion_copy(&assets, &mut encoder);
        let submission = assets[0].runtime.queue.submit([encoder.finish()]);
        let generations = assets.iter().map(|asset| asset.generations).collect();
        GpuResidentVertexNormalGroup {
            assets,
            submission: Some(submission),
            generations,
        }
    }

    /// These accessors let render/compute consumers bind resident data without
    /// copying it. Edge buffers retain arbitrary incidence counts.
    pub fn position_buffer(&self) -> &wgpu::Buffer {
        &self.position_buffer
    }

    pub fn triangle_buffer(&self) -> &wgpu::Buffer {
        &self.triangle_buffer
    }

    /// Contiguous `u32` triangle indices for a render pass. The compute
    /// topology buffer above is padded to `vec4<u32>` for WGSL storage layout.
    pub fn render_index_buffer(&self) -> &wgpu::Buffer {
        &self.render_index_buffer
    }

    pub fn vertex_incident_offset_buffer(&self) -> &wgpu::Buffer {
        &self.vertex_offset_buffer
    }

    pub fn vertex_incident_triangle_buffer(&self) -> &wgpu::Buffer {
        &self.vertex_triangle_buffer
    }

    pub fn edge_buffer(&self) -> &wgpu::Buffer {
        &self.edge_buffer
    }

    pub fn edge_incident_buffer(&self) -> &wgpu::Buffer {
        &self.edge_incident_buffer
    }

    pub fn normal_attribute_buffer(&self) -> Option<&wgpu::Buffer> {
        self.attribute_buffers.normals.as_ref()
    }

    pub fn tangent_attribute_buffer(&self) -> Option<&wgpu::Buffer> {
        self.attribute_buffers.tangents.as_ref()
    }

    pub fn tex_coords_0_attribute_buffer(&self) -> Option<&wgpu::Buffer> {
        self.attribute_buffers.tex_coords_0.as_ref()
    }

    pub fn colors_0_attribute_buffer(&self) -> Option<&wgpu::Buffer> {
        self.attribute_buffers.colors_0.as_ref()
    }

    pub fn triangle_material_buffer(&self) -> Option<&wgpu::Buffer> {
        self.attribute_buffers.triangle_materials.as_ref()
    }
}

/// A generation-stamped normal field that remains resident until explicitly
/// waited on or downloaded. The mutable borrow prevents overwriting its shared
/// output buffer while the handle is live.
#[cfg(feature = "gpu-core")]
pub struct GpuResidentFaceNormals<'a> {
    asset: &'a mut GpuMeshAsset,
    submission: Option<wgpu::SubmissionIndex>,
    generations: GpuMeshGenerations,
}

#[cfg(feature = "gpu-core")]
impl GpuResidentFaceNormals<'_> {
    pub fn generations(&self) -> GpuMeshGenerations {
        self.generations
    }

    pub fn buffer(&self) -> &wgpu::Buffer {
        &self
            .asset
            .face_normal_buffers
            .as_ref()
            .expect("face-normal buffers remain allocated while the handle is live")
            .output
    }

    pub async fn wait(mut self) -> GpuMeshAssetResult<()> {
        self.wait_retain().await
    }

    pub async fn wait_retain(&mut self) -> GpuMeshAssetResult<()> {
        let slice = self.asset.completion_readback_buffer.slice(..4);
        let (sender, receiver) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let pending = crate::gpu_pending_map::PendingMap::new(&self.asset.completion_readback_buffer);
        let mapped = finish_mapped_submission(&self.asset.runtime, self.submission.take(), receiver).await;
        pending.settled();
        mapped?;
        self.asset.completion_readback_buffer.unmap();
        Ok(())
    }

    pub async fn download(mut self) -> GpuMeshAssetResult<Vec<[f32; 3]>> {
        self.asset.runtime.check_device()?;
        let count = self.asset.triangles.len();
        let byte_count = byte_len::<[f32; 3]>(count)?;
        let (dispatch_x, dispatch_y) = normal_dispatch_dimensions(
            &self.asset.runtime.limits,
            count,
            "face-normal-pack dispatch dimensions",
        )?;
        let mut encoder =
            self.asset
                .runtime
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute explicit face-normal copy"),
                });
        {
            let buffers = self
                .asset
                .face_normal_buffers
                .as_ref()
                .expect("face-normal buffers remain allocated while the handle is live");
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute packed face-normal readback"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.asset.runtime.normal_pack_pipeline);
            pass.set_bind_group(0, &buffers.pack_bind_group, &[]);
            pass.dispatch_workgroups(dispatch_x, dispatch_y, 1);
        }
        let buffers = self
            .asset
            .face_normal_buffers
            .as_ref()
            .expect("face-normal buffers remain allocated while the handle is live");
        encoder.copy_buffer_to_buffer(&buffers.packed, 0, &buffers.readback, 0, byte_count);
        let copy_submission = self.asset.runtime.queue.submit([encoder.finish()]);
        self.submission = Some(copy_submission);
        let slice = buffers.readback.slice(..byte_count);
        let (sender, receiver) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let pending = crate::gpu_pending_map::PendingMap::new(&buffers.readback);
        let mapped = finish_mapped_submission(&self.asset.runtime, self.submission.take(), receiver).await;
        pending.settled();
        mapped?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        let packed: &[[f32; 3]] = bytemuck::cast_slice(&mapped);
        let result = try_copy_slice(packed, "CPU-visible face-normal readback");
        drop(mapped);
        self.asset
            .face_normal_buffers
            .as_ref()
            .expect("face-normal buffers remain allocated while the handle is live")
            .readback
            .unmap();
        result
    }
}

/// Resident face normals of several assets produced by one submission. The
/// mutable borrows prevent overwriting any member destination while live.
#[cfg(feature = "gpu-core")]
pub struct GpuResidentFaceNormalGroup<'a> {
    assets: Vec<&'a mut GpuMeshAsset>,
    submission: Option<wgpu::SubmissionIndex>,
    generations: Vec<GpuMeshGenerations>,
}

#[cfg(feature = "gpu-core")]
impl GpuResidentFaceNormalGroup<'_> {
    pub fn len(&self) -> usize {
        self.assets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.assets.is_empty()
    }

    pub fn generations(&self) -> &[GpuMeshGenerations] {
        &self.generations
    }

    /// The resident `vec4<f32>` face-normal destination of one member.
    pub fn buffer(&self, member: usize) -> Option<&wgpu::Buffer> {
        self.assets.get(member).map(|asset| {
            &asset
                .face_normal_buffers
                .as_ref()
                .expect("face-normal buffers remain allocated while the handle is live")
                .output
        })
    }

    pub async fn wait(mut self) -> GpuMeshAssetResult<()> {
        self.wait_retain().await
    }

    /// Waits for the single shared completion of every member.
    ///
    /// Native targets observe completion of the group's one submission by
    /// polling the device (see [`crate::gpu_wait`]). No buffer is mapped. WebGPU keeps the mapped completion promise.
    pub async fn wait_retain(&mut self) -> GpuMeshAssetResult<()> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            // Taken only after the wait: a dropped wait can be repeated.
            if let Some(submission) = self.submission.clone() {
                self.assets[0].runtime.finish::<false>(submission, || false).await?;
                self.submission = None;
            }
            self.assets[0].runtime.check_device()
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.wait_retain_mapped().await
        }
    }

    /// Mapped four-byte completion (the WebGPU-portable form).
    pub async fn wait_retain_mapped(&mut self) -> GpuMeshAssetResult<()> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            // Queue order completes this copy after every member's work.
            let runtime = &self.assets[0].runtime;
            let mut encoder =
                runtime
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("BoolCompute resident face-normal group completion"),
                    });
            encode_group_completion_copy(&self.assets, &mut encoder);
            self.submission = Some(runtime.queue.submit([encoder.finish()]));
        }
        let first = &self.assets[0];
        let slice = first.completion_readback_buffer.slice(..4);
        let (sender, receiver) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let pending = crate::gpu_pending_map::PendingMap::new(&first.completion_readback_buffer);
        let mapped = finish_mapped_submission(&first.runtime, self.submission.take(), receiver).await;
        pending.settled();
        mapped?;
        first.completion_readback_buffer.unmap();
        Ok(())
    }

    /// Packs and copies every member's completed destination with one
    /// submission. This reads the resident fields; it never recomputes them.
    pub async fn download_all(mut self) -> GpuMeshAssetResult<Vec<Vec<[f32; 3]>>> {
        let runtime = self.assets[0].runtime.clone();
        runtime.check_device()?;
        let mut encoder = runtime
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute explicit face-normal group copy"),
            });
        let mut byte_counts = Vec::with_capacity(self.assets.len());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute packed face-normal group readback"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&runtime.normal_pack_pipeline);
            for asset in &self.assets {
                let count = asset.triangles.len();
                byte_counts.push(byte_len::<[f32; 3]>(count)?);
                let (dispatch_x, dispatch_y) = normal_dispatch_dimensions(
                    &runtime.limits,
                    count,
                    "face-normal-pack dispatch dimensions",
                )?;
                let buffers = asset
                    .face_normal_buffers
                    .as_ref()
                    .expect("face-normal buffers remain allocated while the handle is live");
                pass.set_bind_group(0, &buffers.pack_bind_group, &[]);
                pass.dispatch_workgroups(dispatch_x, dispatch_y, 1);
            }
        }
        for (asset, &bytes) in self.assets.iter().zip(&byte_counts) {
            let buffers = asset
                .face_normal_buffers
                .as_ref()
                .expect("face-normal buffers remain allocated while the handle is live");
            encoder.copy_buffer_to_buffer(&buffers.packed, 0, &buffers.readback, 0, bytes);
        }
        let submission = runtime.queue.submit([encoder.finish()]);
        let mut receivers = Vec::with_capacity(self.assets.len());
        for (asset, &bytes) in self.assets.iter().zip(&byte_counts) {
            let (sender, receiver) = oneshot::channel();
            asset
                .face_normal_buffers
                .as_ref()
                .expect("face-normal buffers remain allocated while the handle is live")
                .readback
                .slice(..bytes)
                .map_async(wgpu::MapMode::Read, move |result| {
                    let _ = sender.send(result);
                });
            let buffers = asset.face_normal_buffers.as_ref().expect("checked above");
            receivers.push((receiver, crate::gpu_pending_map::PendingMap::new(&buffers.readback)));
        }
        self.submission = None;
        // Polling an already completed submission returns immediately; each
        // member still observes its own map callback result.
        for (receiver, pending) in receivers {
            let mapped =
                finish_mapped_submission(&runtime, Some(submission.clone()), receiver).await;
            pending.settled();
            mapped?;
        }
        let mut result = Vec::with_capacity(self.assets.len());
        for (asset, &bytes) in self.assets.iter().zip(&byte_counts) {
            let readback = &asset
                .face_normal_buffers
                .as_ref()
                .expect("face-normal buffers remain allocated while the handle is live")
                .readback;
            let slice = readback.slice(..bytes);
            let mapped = slice
                .get_mapped_range()
                .map_err(|error| GpuMeshAssetError::Execution(error.to_string()));
            let copied = mapped.and_then(|mapped| {
                try_copy_slice(
                    bytemuck::cast_slice::<u8, [f32; 3]>(&mapped),
                    "CPU-visible face-normal readback",
                )
            });
            readback.unmap();
            result.push(copied?);
        }
        Ok(result)
    }
}

/// Copies four bytes of the last member's output to the first member's
/// completion buffer, ordered after all earlier work in the queue.
#[cfg(feature = "gpu-core")]
fn encode_group_completion_copy(assets: &[&mut GpuMeshAsset], encoder: &mut wgpu::CommandEncoder) {
    let last = assets.last().expect("group is non-empty");
    encoder.copy_buffer_to_buffer(
        &last
            .face_normal_buffers
            .as_ref()
            .expect("face-normal buffers were initialized")
            .output,
        0,
        &assets[0].completion_readback_buffer,
        0,
        4,
    );
}

/// Copies four bytes of the last member's vertex normals to the first
/// member's completion buffer, ordered after all earlier queue work.
#[cfg(feature = "gpu-core")]
fn encode_vertex_group_completion_copy(
    assets: &[&mut GpuMeshAsset],
    encoder: &mut wgpu::CommandEncoder,
) {
    let last = assets.last().expect("group is non-empty");
    encoder.copy_buffer_to_buffer(
        &last.normal_output_buffer,
        0,
        &assets[0].completion_readback_buffer,
        0,
        4,
    );
}

/// Resident vertex normals of several assets produced by one submission. The
/// mutable borrows prevent overwriting any member destination while live.
#[cfg(feature = "gpu-core")]
pub struct GpuResidentVertexNormalGroup<'a> {
    assets: Vec<&'a mut GpuMeshAsset>,
    submission: Option<wgpu::SubmissionIndex>,
    generations: Vec<GpuMeshGenerations>,
}

#[cfg(feature = "gpu-core")]
impl GpuResidentVertexNormalGroup<'_> {
    pub fn len(&self) -> usize {
        self.assets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.assets.is_empty()
    }

    pub fn generations(&self) -> &[GpuMeshGenerations] {
        &self.generations
    }

    /// The resident `vec4<f32>` vertex-normal destination of one member.
    pub fn buffer(&self, member: usize) -> Option<&wgpu::Buffer> {
        self.assets
            .get(member)
            .map(|asset| &asset.normal_output_buffer)
    }

    pub async fn wait(mut self) -> GpuMeshAssetResult<()> {
        self.wait_retain().await
    }

    /// Waits for the single shared completion of every member: polled on
    /// native targets, mapped on WebGPU.
    pub async fn wait_retain(&mut self) -> GpuMeshAssetResult<()> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            // Taken only after the wait: a dropped wait can be repeated.
            if let Some(submission) = self.submission.clone() {
                self.assets[0].runtime.finish::<false>(submission, || false).await?;
                self.submission = None;
            }
            self.assets[0].runtime.check_device()
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.wait_retain_mapped().await
        }
    }

    /// Mapped four-byte completion (the WebGPU-portable form).
    pub async fn wait_retain_mapped(&mut self) -> GpuMeshAssetResult<()> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let runtime = &self.assets[0].runtime;
            let mut encoder =
                runtime
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("BoolCompute resident vertex-normal group completion"),
                    });
            encode_vertex_group_completion_copy(&self.assets, &mut encoder);
            self.submission = Some(runtime.queue.submit([encoder.finish()]));
        }
        let first = &self.assets[0];
        let slice = first.completion_readback_buffer.slice(..4);
        let (sender, receiver) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let pending = crate::gpu_pending_map::PendingMap::new(&first.completion_readback_buffer);
        let mapped = finish_mapped_submission(&first.runtime, self.submission.take(), receiver).await;
        pending.settled();
        mapped?;
        first.completion_readback_buffer.unmap();
        Ok(())
    }

    /// Packs and copies every member's completed destination with one
    /// submission. This reads the resident fields; it never recomputes them.
    pub async fn download_all(mut self) -> GpuMeshAssetResult<Vec<Vec<[f32; 3]>>> {
        let runtime = self.assets[0].runtime.clone();
        runtime.check_device()?;
        let mut encoder = runtime
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute explicit vertex-normal group copy"),
            });
        let mut byte_counts = Vec::with_capacity(self.assets.len());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute packed vertex-normal group readback"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&runtime.normal_pack_pipeline);
            for asset in &self.assets {
                let count = asset.positions.len();
                byte_counts.push(byte_len::<[f32; 3]>(count)?);
                let (dispatch_x, dispatch_y) = normal_dispatch_dimensions(
                    &runtime.limits,
                    count,
                    "normal-pack dispatch dimensions",
                )?;
                pass.set_bind_group(0, &asset.normal_pack_bind_group, &[]);
                pass.dispatch_workgroups(dispatch_x, dispatch_y, 1);
            }
        }
        for (asset, &bytes) in self.assets.iter().zip(&byte_counts) {
            encoder.copy_buffer_to_buffer(
                &asset.normal_packed_buffer,
                0,
                &asset.normal_readback_buffer,
                0,
                bytes,
            );
        }
        let submission = runtime.queue.submit([encoder.finish()]);
        let mut receivers = Vec::with_capacity(self.assets.len());
        for (asset, &bytes) in self.assets.iter().zip(&byte_counts) {
            let (sender, receiver) = oneshot::channel();
            asset.normal_readback_buffer.slice(..bytes).map_async(
                wgpu::MapMode::Read,
                move |result| {
                    let _ = sender.send(result);
                },
            );
            receivers.push((receiver, crate::gpu_pending_map::PendingMap::new(&asset.normal_readback_buffer)));
        }
        self.submission = None;
        for (receiver, pending) in receivers {
            let mapped =
                finish_mapped_submission(&runtime, Some(submission.clone()), receiver).await;
            pending.settled();
            mapped?;
        }
        let mut result = Vec::with_capacity(self.assets.len());
        for (asset, &bytes) in self.assets.iter().zip(&byte_counts) {
            let slice = asset.normal_readback_buffer.slice(..bytes);
            let copied = slice
                .get_mapped_range()
                .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))
                .and_then(|mapped| {
                    try_copy_slice(
                        bytemuck::cast_slice::<u8, [f32; 3]>(&mapped),
                        "CPU-visible vertex-normal readback",
                    )
                });
            asset.normal_readback_buffer.unmap();
            result.push(copied?);
        }
        Ok(result)
    }
}

/// A generation-stamped vertex-normal field that remains resident until
/// explicitly waited on or downloaded.
#[cfg(feature = "gpu-core")]
pub struct GpuResidentVertexNormals<'a> {
    asset: &'a mut GpuMeshAsset,
    submission: Option<wgpu::SubmissionIndex>,
    generations: GpuMeshGenerations,
}

#[cfg(feature = "gpu-core")]
impl GpuResidentVertexNormals<'_> {
    pub fn generations(&self) -> GpuMeshGenerations {
        self.generations
    }

    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.asset.normal_output_buffer
    }

    /// Waits for completion without materializing the normal array.
    pub async fn wait(mut self) -> GpuMeshAssetResult<()> {
        self.wait_retain().await
    }

    /// Waits for completion while retaining the handle for a later explicit
    /// download. This lets benchmarks and deferred consumers time only the
    /// resident operation, then inspect that exact completed output outside
    /// the timed region without submitting the compute work again.
    pub async fn wait_retain(&mut self) -> GpuMeshAssetResult<()> {
        let slice = self.asset.completion_readback_buffer.slice(..4);
        let (sender, receiver) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let pending = crate::gpu_pending_map::PendingMap::new(&self.asset.completion_readback_buffer);
        let mapped = finish_mapped_submission(&self.asset.runtime, self.submission.take(), receiver).await;
        pending.settled();
        mapped?;
        self.asset.completion_readback_buffer.unmap();
        Ok(())
    }

    /// Copies through the asset's reusable staging buffer and returns a newly
    /// allocated CPU-visible array.
    pub async fn download(mut self) -> GpuMeshAssetResult<Vec<[f32; 3]>> {
        self.asset.runtime.check_device()?;
        let byte_count = byte_len::<[f32; 3]>(self.asset.positions.len())?;
        let max_groups = self
            .asset
            .runtime
            .limits
            .max_compute_workgroups_per_dimension;
        let groups = (self.asset.positions.len() as u64).div_ceil(u64::from(NORMAL_WORKGROUP_SIZE));
        let dispatch_x = groups.min(u64::from(max_groups)).max(1) as u32;
        let dispatch_y = groups.div_ceil(u64::from(dispatch_x));
        if dispatch_y > u64::from(max_groups) {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "normal-pack dispatch dimensions",
                required: dispatch_y,
                limit: u64::from(max_groups),
            });
        }
        let mut encoder =
            self.asset
                .runtime
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute explicit vertex-normal copy"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute packed vertex-normal readback"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.asset.runtime.normal_pack_pipeline);
            pass.set_bind_group(0, &self.asset.normal_pack_bind_group, &[]);
            pass.dispatch_workgroups(dispatch_x, dispatch_y as u32, 1);
        }
        encoder.copy_buffer_to_buffer(
            &self.asset.normal_packed_buffer,
            0,
            &self.asset.normal_readback_buffer,
            0,
            byte_count,
        );
        let copy_submission = self.asset.runtime.queue.submit([encoder.finish()]);
        self.submission = Some(copy_submission);
        let slice = self.asset.normal_readback_buffer.slice(..byte_count);
        let (sender, receiver) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let pending = crate::gpu_pending_map::PendingMap::new(&self.asset.normal_readback_buffer);
        let mapped = finish_mapped_submission(&self.asset.runtime, self.submission.take(), receiver).await;
        pending.settled();
        mapped?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        let packed: &[[f32; 3]] = bytemuck::cast_slice(&mapped);
        let result = try_copy_slice(packed, "CPU-visible normal readback");
        drop(mapped);
        self.asset.normal_readback_buffer.unmap();
        result
    }
}

/// The highest-performance adapter of `backends`.
///
/// Natively Vulkan is asked first, alone. A Vulkan instance created while
/// others are being created (other threads or processes) sometimes
/// enumerates no adapter: measured 5 of 360 with three processes of three
/// threads, 9 of 180 in three-device test processes, on Windows (RTX 4090).
/// An all-backends request then lands silently on another backend (D3D12
/// there), with other shader semantics and speed. A fresh Vulkan instance
/// recovered every time, so Vulkan is retried; other backends are asked only
/// when Vulkan offers no discrete GPU, and win only with a better device
/// type. (Retrying Vulkan after an all-backends request had picked D3D12,
/// dropping that adapter, hung the process 3 of 4 times.)
#[cfg(feature = "gpu-core")]
pub(crate) async fn request_adapter(backends: wgpu::Backends) -> Option<wgpu::Adapter> {
    request_instance_adapter(backends).await.map(|(_, adapter)| adapter)
}

/// [`request_adapter`] together with the instance that enumerated the
/// adapter, for callers that expose the instance (render integrations).
#[cfg(feature = "gpu-core")]
pub(crate) async fn request_instance_adapter(
    backends: wgpu::Backends,
) -> Option<(wgpu::Instance, wgpu::Adapter)> {
    // wgpu panics without any graphics system.
    if wgpu::Instance::enabled_backend_features().is_empty() {
        return None;
    }
    let request = |backends| async move {
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = backends;
        let instance = wgpu::Instance::new(descriptor);
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
                ..Default::default()
            })
            .await
            .ok()?;
        Some((instance, adapter))
    };
    #[cfg(not(target_arch = "wasm32"))]
    if backends.contains(wgpu::Backends::VULKAN) {
        let rank = |(_, adapter): &(wgpu::Instance, wgpu::Adapter)| {
            match adapter.get_info().device_type {
                wgpu::DeviceType::DiscreteGpu => 0,
                wgpu::DeviceType::IntegratedGpu => 1,
                wgpu::DeviceType::Other => 2,
                wgpu::DeviceType::VirtualGpu => 3,
                wgpu::DeviceType::Cpu => 4,
            }
        };
        let mut vulkan = None;
        for _ in 0..3 {
            vulkan = request(wgpu::Backends::VULKAN).await;
            if vulkan.is_some() {
                break;
            }
        }
        if backends == wgpu::Backends::VULKAN || vulkan.as_ref().is_some_and(|v| rank(v) == 0) {
            return vulkan;
        }
        let other = request(backends).await;
        return match (vulkan, other) {
            (Some(vulkan), Some(other)) if rank(&other) < rank(&vulkan) => Some(other),
            (Some(vulkan), _) => Some(vulkan),
            (None, other) => other,
        };
    }
    request(backends).await
}

#[cfg(feature = "gpu-core")]
async fn finish_mapped_submission(
    runtime: &GpuMeshRuntime,
    submission: Option<wgpu::SubmissionIndex>,
    receiver: oneshot::Receiver<Result<(), wgpu::BufferAsyncError>>,
) -> GpuMeshAssetResult<()> {
    #[cfg(not(target_arch = "wasm32"))]
    let poll_result = {
        // A repeated wait has no submission left: poll until the new mapping
        // is served.
        let submission = submission.unwrap_or_else(|| runtime.queue.submit(None));
        runtime
            .waiter
            .wait::<false>(&runtime.device, &runtime.queue, submission, || false)
            .await
            .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))
    };
    #[cfg(target_arch = "wasm32")]
    let poll_result: GpuMeshAssetResult<()> = {
        let _ = submission;
        Ok(())
    };
    let map_result = receiver
        .await
        .map_err(|_| GpuMeshAssetError::Execution("mapping callback was dropped".into()))?
        .map_err(|error| GpuMeshAssetError::Execution(error.to_string()));
    // Prefer the durable callback state when the device was lost. A rejected
    // WebGPU submission cannot return Ok because successful completion also
    // requires this operation's map_async promise to resolve successfully.
    runtime.check_device()?;
    poll_result?;
    map_result
}

#[cfg(feature = "gpu-core")]
fn normal_dispatch_dimensions(
    limits: &wgpu::Limits,
    count: usize,
    resource: &'static str,
) -> GpuMeshAssetResult<(u32, u32)> {
    let max_groups = limits.max_compute_workgroups_per_dimension;
    let groups = (count as u64).div_ceil(u64::from(NORMAL_WORKGROUP_SIZE));
    let dispatch_x = groups.min(u64::from(max_groups)).max(1) as u32;
    let dispatch_y = groups.div_ceil(u64::from(dispatch_x));
    if dispatch_y > u64::from(max_groups) {
        return Err(GpuMeshAssetError::DeviceLimit {
            resource,
            required: dispatch_y,
            limit: u64::from(max_groups),
        });
    }
    Ok((dispatch_x, dispatch_y as u32))
}

#[cfg(feature = "gpu-core")]
fn byte_len<T>(count: usize) -> GpuMeshAssetResult<u64> {
    let bytes = count
        .checked_mul(std::mem::size_of::<T>())
        .ok_or(GpuMeshAssetError::IndexCapacity)?;
    u64::try_from(bytes).map_err(|_| GpuMeshAssetError::IndexCapacity)
}

#[cfg(feature = "gpu-core")]
fn check_buffer_bytes<T>(
    limits: &wgpu::Limits,
    count: usize,
    resource: &'static str,
) -> GpuMeshAssetResult<()> {
    let required = byte_len::<T>(count)?;
    if required > limits.max_buffer_size {
        return Err(GpuMeshAssetError::DeviceLimit {
            resource,
            required,
            limit: limits.max_buffer_size,
        });
    }
    Ok(())
}

#[cfg(feature = "gpu-core")]
fn check_storage_bytes<T>(
    limits: &wgpu::Limits,
    count: usize,
    resource: &'static str,
) -> GpuMeshAssetResult<()> {
    check_buffer_bytes::<T>(limits, count, resource)?;
    let required = byte_len::<T>(count)?;
    if required > limits.max_storage_buffer_binding_size {
        return Err(GpuMeshAssetError::DeviceLimit {
            resource,
            required,
            limit: limits.max_storage_buffer_binding_size,
        });
    }
    Ok(())
}

#[cfg(feature = "gpu-core")]
fn attribute_resident_bytes(attributes: &MeshAttributes) -> GpuMeshAssetResult<u64> {
    [
        attributes
            .normals
            .as_ref()
            .map_or(Ok(0), |values| byte_len::<PackedPosition>(values.len()))?,
        attributes
            .tangents
            .as_ref()
            .map_or(Ok(0), |values| byte_len::<[f32; 4]>(values.len()))?,
        attributes
            .tex_coords_0
            .as_ref()
            .map_or(Ok(0), |values| byte_len::<[f32; 2]>(values.len()))?,
        attributes
            .colors_0
            .as_ref()
            .map_or(Ok(0), |values| byte_len::<[f32; 4]>(values.len()))?,
    ]
    .into_iter()
    .try_fold(0_u64, u64::checked_add)
    .ok_or(GpuMeshAssetError::IndexCapacity)
}

/// Queue writes initialize optional browser inputs without reserving a synchronous
/// host mapping for each device buffer. Call under the requesting operation's error scopes.
#[cfg(all(feature = "gpu-core", target_arch = "wasm32"))]
pub(crate) fn create_unmapped_upload(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    bytes: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    debug_assert_eq!(bytes.len() % wgpu::COPY_BUFFER_ALIGNMENT as usize, 0);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (bytes.len() as u64).max(4),
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    if !bytes.is_empty() {
        queue.write_buffer(&buffer, 0, bytes);
    }
    buffer
}

#[cfg(feature = "gpu-core")]
fn create_init_buffer(
    device: &wgpu::Device,
    label: &str,
    contents: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    if contents.is_empty() {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: 4,
            usage,
            mapped_at_creation: false,
        })
    } else {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage,
        })
    }
}

#[cfg(feature = "gpu-core")]
#[allow(dead_code)]
fn check_normal_range(operation: &'static str, observed: f32) -> GpuMeshAssetResult<()> {
    // Written so that NaN fails, too.
    if observed <= MAX_GPU_NORMAL_COORDINATE {
        return Ok(());
    }
    Err(GpuMeshAssetError::UnsupportedNumericRange {
        operation,
        observed,
        limit: MAX_GPU_NORMAL_COORDINATE,
    })
}

#[cfg(feature = "gpu-core")]
fn create_normal_bind_group(
    runtime: &GpuMeshRuntime,
    layout: &wgpu::BindGroupLayout,
    positions: &wgpu::Buffer,
    triangles: &wgpu::Buffer,
    vertex_offsets: &wgpu::Buffer,
    vertex_triangles: &wgpu::Buffer,
    output: &wgpu::Buffer,
) -> wgpu::BindGroup {
    runtime
        .device
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BoolCompute reusable normal bind group"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: positions.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: triangles.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: vertex_offsets.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: vertex_triangles.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: output.as_entire_binding(),
                },
            ],
        })
}

#[cfg(feature = "gpu-core")]
fn create_face_normal_bind_group(
    runtime: &GpuMeshRuntime,
    positions: &wgpu::Buffer,
    triangles: &wgpu::Buffer,
    output: &wgpu::Buffer,
) -> wgpu::BindGroup {
    runtime
        .device
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BoolCompute reusable face-normal bind group"),
            layout: &runtime.face_normal_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: positions.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: triangles.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: output.as_entire_binding(),
                },
            ],
        })
}

#[cfg(feature = "gpu-core")]
fn create_normal_pack_bind_group(
    runtime: &GpuMeshRuntime,
    source: &wgpu::Buffer,
    packed: &wgpu::Buffer,
) -> wgpu::BindGroup {
    runtime
        .device
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BoolCompute reusable packed-normal bind group"),
            layout: &runtime.normal_pack_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: source.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: packed.as_entire_binding(),
                },
            ],
        })
}

#[cfg(feature = "gpu-core")]
fn create_attribute_buffers(
    runtime: &GpuMeshRuntime,
    attributes: &MeshAttributes,
    triangle_materials: Option<&[u32]>,
) -> GpuMeshAssetResult<GpuAttributeBuffers> {
    let create = |label: &str, bytes: &[u8]| {
        create_init_buffer(
            &runtime.device,
            label,
            bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        )
    };
    let normals = attributes
        .normals
        .as_ref()
        .map(|values| {
            check_storage_bytes::<PackedPosition>(
                &runtime.limits,
                values.len(),
                "normal attributes",
            )?;
            let packed = try_map_slice(values, "packed normal attributes", |value| {
                PackedPosition([value[0], value[1], value[2], 0.0])
            })?;
            Ok(create(
                "BoolCompute resident normal attribute",
                bytemuck::cast_slice(&packed),
            ))
        })
        .transpose()?;
    if let Some(values) = &attributes.tangents {
        check_storage_bytes::<[f32; 4]>(&runtime.limits, values.len(), "tangent attributes")?;
    }
    let tangents = attributes.tangents.as_ref().map(|values| {
        create(
            "BoolCompute resident tangent attribute",
            bytemuck::cast_slice(values),
        )
    });
    if let Some(values) = &attributes.tex_coords_0 {
        check_storage_bytes::<[f32; 2]>(
            &runtime.limits,
            values.len(),
            "texture-coordinate attributes",
        )?;
    }
    let tex_coords_0 = attributes.tex_coords_0.as_ref().map(|values| {
        create(
            "BoolCompute resident texture-coordinate attribute",
            bytemuck::cast_slice(values),
        )
    });
    if let Some(values) = &attributes.colors_0 {
        check_storage_bytes::<[f32; 4]>(&runtime.limits, values.len(), "color attributes")?;
    }
    let colors_0 = attributes.colors_0.as_ref().map(|values| {
        create(
            "BoolCompute resident color attribute",
            bytemuck::cast_slice(values),
        )
    });
    if let Some(values) = triangle_materials {
        check_storage_bytes::<u32>(&runtime.limits, values.len(), "triangle materials")?;
    }
    let triangle_materials = triangle_materials.map(|values| {
        create(
            "BoolCompute resident triangle materials",
            bytemuck::cast_slice(values),
        )
    });
    Ok(GpuAttributeBuffers {
        normals,
        tangents,
        tex_coords_0,
        colors_0,
        triangle_materials,
    })
}

#[cfg(feature = "gpu-core")]
fn checked_attribute_end(
    channel: &'static str,
    vertex_count: usize,
    start: usize,
    len: usize,
) -> GpuMeshAssetResult<usize> {
    let end = start
        .checked_add(len)
        .ok_or(GpuMeshAssetError::InvalidAttributeRange {
            channel,
            start,
            end: usize::MAX,
            vertex_count,
        })?;
    if end > vertex_count {
        return Err(GpuMeshAssetError::InvalidAttributeRange {
            channel,
            start,
            end,
            vertex_count,
        });
    }
    Ok(end)
}
