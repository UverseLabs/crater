//! Topology-preserving measurements and normal generation for triangle meshes.
//!
//! Every function in this module observes the supplied indexed mesh exactly as
//! it is. Open boundaries, inconsistent winding, non-manifold edges,
//! degenerate triangles, and unreferenced vertices are never repaired, removed,
//! or otherwise hidden. [`VolumeValidity`] makes the preconditions for treating
//! signed volume and its centroid as an enclosed oriented volume explicit.

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicBool, Ordering};

use glam::{DVec3, Vec3};

use crate::{Bounds, Mesh, MeshAttributes, Result, TopologyReport};

const RELATIVE_COLLINEARITY_LIMIT: f64 = 1.0e-12;
const FACE_NORMAL_F32_COLLINEARITY_LIMIT: f32 = 1.0e-8;
const F32_MEASUREMENT_CHUNK_TRIANGLES: usize = 4_096;
#[cfg(not(target_arch = "wasm32"))]
const PARALLEL_FACE_NORMAL_THRESHOLD: usize = 24_576;
#[cfg(not(target_arch = "wasm32"))]
const FACE_NORMAL_PARALLEL_MIN_LEN: usize = 16_384;
#[cfg(not(target_arch = "wasm32"))]
const FACE_NORMAL_PARALLEL_PARTITIONS: usize = 256;
#[cfg(not(target_arch = "wasm32"))]
const FACE_NORMAL_MEDIUM_PARALLEL_MAX_TRIANGLES: usize = 65_536;
#[cfg(not(target_arch = "wasm32"))]
const FACE_NORMAL_LARGE_PARALLEL_PARTITIONS: usize = 32;
#[cfg(not(target_arch = "wasm32"))]
const FACE_NORMAL_LARGE_PARALLEL_THRESHOLD: usize = 1_048_576;
/// From this many triangles (3 MiB of output) fast face normals are written
/// with streaming stores.
#[cfg(target_arch = "x86_64")]
const FACE_NORMAL_STREAMING_THRESHOLD: usize = 262_144;
#[cfg(target_arch = "x86_64")]
const FACE_NORMAL_STREAMING_PARTITIONS: usize = 64;
/// Chunks the caller-participating streaming kernel splits its rows into.
#[cfg(target_arch = "x86_64")]
const FACE_NORMAL_STREAMING_CHUNKS: usize = 256;
#[cfg(not(target_arch = "wasm32"))]
const PARALLEL_MEASUREMENT_THRESHOLD: usize = 24_576;
#[cfg(not(target_arch = "wasm32"))]
const MEASUREMENT_CHUNK_TRIANGLES: usize = 4_096;
#[cfg(not(target_arch = "wasm32"))]
const MEDIUM_MEASUREMENT_CHUNK_TRIANGLES: usize = 8_192;
const MEDIUM_MEASUREMENT_MAX_TRIANGLES: usize = 65_536;
#[cfg(not(target_arch = "wasm32"))]
const PACKED_TRIANGLE_GEOMETRY_MAX_BYTES: usize = 32 * 1024 * 1024;
#[cfg(not(target_arch = "wasm32"))]
const PACKED_MEASUREMENT_PARTITIONS: usize = 8;
#[cfg(not(target_arch = "wasm32"))]
const STRUCTURED_MEASUREMENT_PARTITIONS: usize = 32;
#[cfg(not(target_arch = "wasm32"))]
const STRUCTURED_RUN_MIN_PAIRS: usize = 8;
#[cfg(not(target_arch = "wasm32"))]
const STRUCTURED_RUN_MIN_COVERAGE_NUMERATOR: usize = 3;
#[cfg(not(target_arch = "wasm32"))]
const STRUCTURED_RUN_MIN_COVERAGE_DENOMINATOR: usize = 4;
const PARALLEL_VERTEX_NORMAL_THRESHOLD: usize = 262_144;

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub(crate) struct PackedTriangleGeometry {
    batches: Vec<[[[f32; 8]; 3]; 3]>,
}

#[cfg(not(target_arch = "wasm32"))]
impl PackedTriangleGeometry {
    pub(crate) fn new(vertices: &[[f32; 3]], triangles: &[[u32; 3]]) -> Self {
        let mut batches = Vec::with_capacity(triangles.len() / 8);
        for lanes in triangles.chunks_exact(8) {
            let mut batch = [[[0.0; 8]; 3]; 3];
            for (lane, triangle) in lanes.iter().enumerate() {
                for corner in 0..3 {
                    let point = vertices[triangle[corner] as usize];
                    for axis in 0..3 {
                        batch[corner][axis][lane] = point[axis];
                    }
                }
            }
            batches.push(batch);
        }
        Self { batches }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub(crate) struct StructuredTriangleRuns {
    spans: Vec<StructuredTriangleSpan>,
    positions: [Vec<f32>; 3],
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, Debug)]
enum StructuredTriangleSpan {
    PairRun { first: [u32; 4], pair_count: usize },
    Triangles { start: usize, count: usize },
}

#[cfg(not(target_arch = "wasm32"))]
impl StructuredTriangleRuns {
    pub(crate) fn new(vertices: &[[f32; 3]], triangles: &[[u32; 3]]) -> Option<Self> {
        let mut spans = Vec::new();
        let mut structured_triangles = 0usize;
        let mut cursor = 0usize;
        let mut triangle_start = 0usize;

        while cursor + 1 < triangles.len() {
            let Some(first) = paired_triangle_indices(triangles[cursor], triangles[cursor + 1])
            else {
                cursor += 1;
                continue;
            };
            let mut pair_count = 1usize;
            while cursor + pair_count * 2 + 1 < triangles.len() {
                let pair_index = cursor + pair_count * 2;
                let Some(next) =
                    paired_triangle_indices(triangles[pair_index], triangles[pair_index + 1])
                else {
                    break;
                };
                let Ok(offset) = u32::try_from(pair_count) else {
                    break;
                };
                if next
                    .iter()
                    .zip(first)
                    .any(|(&index, initial)| initial.checked_add(offset) != Some(index))
                {
                    break;
                }
                pair_count += 1;
            }

            if pair_count < STRUCTURED_RUN_MIN_PAIRS {
                cursor += 1;
                continue;
            }
            if triangle_start < cursor {
                spans.push(StructuredTriangleSpan::Triangles {
                    start: triangle_start,
                    count: cursor - triangle_start,
                });
            }
            spans.push(StructuredTriangleSpan::PairRun { first, pair_count });
            let triangle_count = pair_count * 2;
            structured_triangles += triangle_count;
            cursor += triangle_count;
            triangle_start = cursor;
        }
        if triangle_start < triangles.len() {
            spans.push(StructuredTriangleSpan::Triangles {
                start: triangle_start,
                count: triangles.len() - triangle_start,
            });
        }

        if structured_triangles.saturating_mul(STRUCTURED_RUN_MIN_COVERAGE_DENOMINATOR)
            < triangles
                .len()
                .saturating_mul(STRUCTURED_RUN_MIN_COVERAGE_NUMERATOR)
        {
            return None;
        }

        let mut positions = std::array::from_fn(|_| Vec::with_capacity(vertices.len()));
        for vertex in vertices {
            for axis in 0..3 {
                positions[axis].push(vertex[axis]);
            }
        }
        Some(Self { spans, positions })
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn paired_triangle_indices(first: [u32; 3], second: [u32; 3]) -> Option<[u32; 4]> {
    (first[0] == second[0] && first[2] == second[1])
        .then_some([first[0], first[1], first[2], second[2]])
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
enum PackedMeasurement {
    SurfaceArea,
    SignedVolume,
}
#[cfg(not(target_arch = "wasm32"))]
const PARALLEL_AREA_VERTEX_NORMAL_THRESHOLD: usize = 65_536;
#[cfg(not(target_arch = "wasm32"))]
const VERTEX_NORMAL_PARTITIONS: usize = 24;
#[cfg(not(target_arch = "wasm32"))]
const AREA_VERTEX_NORMAL_PARTITIONS: usize = 32;
#[cfg(not(target_arch = "wasm32"))]
const VERTEX_NORMAL_ROUTE_CHUNK: usize = 4_096;
#[cfg(not(target_arch = "wasm32"))]
const VERTEX_NORMAL_SPAN_ROUTE_THRESHOLD: usize = 262_144;

/// Selects how each valid incident face contributes to a vertex normal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VertexNormalWeighting {
    /// Every incident face contributes one unit normal.
    Uniform,
    /// Each face contributes its unnormalized cross product (twice its area).
    #[default]
    Area,
    /// Each face contributes its unit normal multiplied by the corner angle.
    Angle,
}

/// Position-only statistics over all vertices, including unreferenced ones.
///
/// `covariance` is the population covariance (`1 / vertex_count`) around
/// `centroid`. It is symmetric and stored in row-major order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointStatistics {
    pub bounds: Bounds,
    pub centroid: [f64; 3],
    pub covariance: [[f64; 3]; 3],
}

/// Length statistics over unique undirected indexed edges.
///
/// A self-edge or an edge whose distinct vertices have coincident positions is
/// included and counted in `zero_length_edges`. Repeated triangle uses of the
/// same topological edge do not increase `unique_edge_count` or `total`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EdgeLengthStatistics {
    pub unique_edge_count: usize,
    pub zero_length_edges: usize,
    pub minimum: f64,
    pub maximum: f64,
    pub mean: f64,
    pub root_mean_square: f64,
    pub total: f64,
}

/// Structural conditions governing interpretation of an oriented volume.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VolumeValidity {
    /// No indexed edge has exactly one use.
    pub closed: bool,
    /// No indexed edge has more or fewer than one or two uses, respectively.
    pub edge_manifold: bool,
    /// Every two-use edge is traversed in opposite directions.
    pub consistently_oriented: bool,
    /// No repeated-index or scale-relative collinear triangle was observed.
    pub non_degenerate: bool,
    /// The reported algebraic signed volume is nonzero.
    pub nonzero_signed_volume: bool,
}

impl VolumeValidity {
    /// Whether an oriented-volume centroid is mathematically defined.
    ///
    /// For disconnected shells, callers must additionally ensure that every
    /// component has the intended relative orientation before interpreting the
    /// algebraic result as a physical mass centroid.
    pub fn is_oriented_volume_defined(self) -> bool {
        self.closed
            && self.edge_manifold
            && self.consistently_oriented
            && self.non_degenerate
            && self.nonzero_signed_volume
    }
}

/// Oriented volume properties and their explicit validity conditions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VolumeProperties {
    /// Algebraic signed volume. This number is returned for every mesh, but is
    /// an enclosed volume only when `validity` satisfies the documented rules.
    pub signed_volume: f64,
    /// Absolute value of the net algebraic signed volume, not a sum of absolute
    /// per-component volumes.
    pub absolute_volume: f64,
    /// Centroid of the oriented volume, or `None` when the structural or
    /// nonzero-volume preconditions are not met.
    pub centroid: Option<[f64; 3]>,
    pub validity: VolumeValidity,
}

/// Measurements collected from one immutable mesh.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshMeasurements {
    pub points: PointStatistics,
    pub edges: EdgeLengthStatistics,
    /// Sum of geometric triangle areas. Degenerate triangles contribute zero.
    pub surface_area: f64,
    pub volume: VolumeProperties,
    /// Raw topology diagnostics used to derive `volume.validity`.
    pub topology: TopologyReport,
}

/// Computes all public measurements without changing topology or attributes.
pub fn measure_mesh(mesh: &Mesh) -> MeshMeasurements {
    let points = point_statistics(mesh);
    let topology = mesh.topology_report();
    let triangle_integrals = triangle_integrals(mesh, DVec3::from_array(points.centroid));
    let volume = volume_from_integrals(&topology, triangle_integrals);

    MeshMeasurements {
        points,
        edges: edge_length_statistics(mesh),
        surface_area: triangle_integrals.surface_area,
        volume,
        topology,
    }
}

/// Sums the geometric areas of all indexed triangles.
///
/// Winding does not affect this value. Repeated and collinear triangles are not
/// deleted; they simply contribute zero area.
pub fn surface_area(mesh: &Mesh) -> f64 {
    #[cfg(not(target_arch = "wasm32"))]
    if mesh.triangle_count() >= PARALLEL_MEASUREMENT_THRESHOLD {
        let chunk_triangles = measurement_chunk_triangles(mesh);
        let partials = mesh
            .triangles()
            .par_chunks(chunk_triangles)
            .map(|triangles| {
                let mut area = 0.0;
                for &triangle in triangles {
                    area += triangle_area(mesh, triangle);
                }
                area
            })
            .collect::<Vec<_>>();
        return compensated_total(partials);
    }

    let mut area = CompensatedSum::default();
    for &triangle in mesh.triangles() {
        area.add(triangle_area(mesh, triangle));
    }
    area.total()
}

/// Sums triangle areas using f32 geometry and bounded f32 chunk reductions,
/// then combines the partials with compensated f64 accumulation.
///
/// This variant matches the precision class of common f32 mesh libraries while
/// retaining a wider deterministic reduction. Use [`surface_area`] when each
/// cross product and square root must be evaluated in f64. A non-finite f32
/// reduction falls back to the robust f64 implementation.
pub fn surface_area_f32(mesh: &Mesh) -> f64 {
    #[cfg(not(target_arch = "wasm32"))]
    if mesh.triangle_count() >= PARALLEL_MEASUREMENT_THRESHOLD {
        if mesh.triangle_count() > MEDIUM_MEASUREMENT_MAX_TRIANGLES
            && let Some(runs) = mesh.structured_triangle_runs()
        {
            let total = compensated_total(structured_measurement_partials(
                mesh,
                runs,
                PackedMeasurement::SurfaceArea,
            ));
            return if total.is_finite() {
                total
            } else {
                surface_area(mesh)
            };
        }
        if packed_triangle_geometry_allowed(mesh.triangle_count()) {
            let total = compensated_total(packed_measurement_partials(
                mesh,
                PackedMeasurement::SurfaceArea,
            ));
            return if total.is_finite() {
                total
            } else {
                surface_area(mesh)
            };
        }
        let chunk_triangles = measurement_chunk_triangles(mesh);
        let partials = mesh
            .triangles()
            .par_chunks(chunk_triangles)
            .map(|triangles| f64::from(triangle_areas_f32(mesh, triangles)))
            .collect::<Vec<_>>();
        let total = compensated_total(partials);
        return if total.is_finite() {
            total
        } else {
            surface_area(mesh)
        };
    }

    if mesh.triangle_count() <= F32_MEASUREMENT_CHUNK_TRIANGLES {
        let mut area = 0.0_f32;
        for &triangle in mesh.triangles() {
            area += triangle_area_f32(mesh, triangle);
        }
        let total = f64::from(area);
        return if total.is_finite() {
            total
        } else {
            surface_area(mesh)
        };
    }

    let mut area = CompensatedSum::default();
    for triangles in mesh.triangles().chunks(F32_MEASUREMENT_CHUNK_TRIANGLES) {
        let mut partial = 0.0_f32;
        for &triangle in triangles {
            partial += triangle_area_f32(mesh, triangle);
        }
        area.add(f64::from(partial));
    }
    let total = area.total();
    if total.is_finite() {
        total
    } else {
        surface_area(mesh)
    }
}

/// Returns the conventional origin-referenced algebraic signed volume.
///
/// The number is calculable for open and non-manifold meshes, but it must not
/// be interpreted as enclosed volume unless the conditions reported by
/// [`volume_properties`] are satisfied.
pub fn signed_volume(mesh: &Mesh) -> f64 {
    #[cfg(not(target_arch = "wasm32"))]
    if mesh.triangle_count() >= PARALLEL_MEASUREMENT_THRESHOLD {
        let chunk_triangles = measurement_chunk_triangles(mesh);
        let partials = mesh
            .triangles()
            .par_chunks(chunk_triangles)
            .map(|triangles| {
                let mut volume = 0.0;
                for &triangle in triangles {
                    volume += origin_volume_term(mesh, triangle);
                }
                volume
            })
            .collect::<Vec<_>>();
        return compensated_total(partials);
    }

    mesh.triangles()
        .iter()
        .fold(CompensatedSum::default(), |mut sum, &triangle| {
            sum.add(origin_volume_term(mesh, triangle));
            sum
        })
        .total()
}

/// Sums origin-referenced signed-volume terms using f32 geometry and bounded
/// f32 chunk reductions, then combines the partials with compensated f64
/// accumulation.
///
/// This is the throughput-oriented companion to [`signed_volume`] for meshes
/// whose stored f32 precision defines the desired numeric contract. A
/// non-finite f32 reduction falls back to the robust f64 implementation.
pub fn signed_volume_f32(mesh: &Mesh) -> f64 {
    #[cfg(not(target_arch = "wasm32"))]
    if mesh.triangle_count() >= PARALLEL_MEASUREMENT_THRESHOLD {
        if mesh.triangle_count() > MEDIUM_MEASUREMENT_MAX_TRIANGLES
            && let Some(runs) = mesh.structured_triangle_runs()
        {
            let total = compensated_total(structured_measurement_partials(
                mesh,
                runs,
                PackedMeasurement::SignedVolume,
            ));
            return if total.is_finite() {
                total
            } else {
                signed_volume(mesh)
            };
        }
        if packed_triangle_geometry_allowed(mesh.triangle_count()) {
            let total = compensated_total(packed_measurement_partials(
                mesh,
                PackedMeasurement::SignedVolume,
            ));
            return if total.is_finite() {
                total
            } else {
                signed_volume(mesh)
            };
        }
        let chunk_triangles = measurement_chunk_triangles(mesh);
        let partials = mesh
            .triangles()
            .par_chunks(chunk_triangles)
            .map(|triangles| f64::from(origin_volume_terms_f32(mesh, triangles)))
            .collect::<Vec<_>>();
        let total = compensated_total(partials);
        return if total.is_finite() {
            total
        } else {
            signed_volume(mesh)
        };
    }

    if mesh.triangle_count() <= F32_MEASUREMENT_CHUNK_TRIANGLES {
        let mut volume = 0.0_f32;
        for &triangle in mesh.triangles() {
            volume += origin_volume_term_f32(mesh, triangle);
        }
        let total = f64::from(volume);
        return if total.is_finite() {
            total
        } else {
            signed_volume(mesh)
        };
    }

    let mut volume = CompensatedSum::default();
    for triangles in mesh.triangles().chunks(F32_MEASUREMENT_CHUNK_TRIANGLES) {
        let mut partial = 0.0_f32;
        for &triangle in triangles {
            partial += origin_volume_term_f32(mesh, triangle);
        }
        volume.add(f64::from(partial));
    }
    let total = volume.total();
    if total.is_finite() {
        total
    } else {
        signed_volume(mesh)
    }
}

/// Computes surface area and origin-referenced signed volume together.
///
/// This is numerically identical to calling [`surface_area`] and
/// [`signed_volume`] separately, but visits the triangle stream once and uses
/// one parallel dispatch for large meshes.
pub fn area_and_volume(mesh: &Mesh) -> (f64, f64) {
    #[cfg(not(target_arch = "wasm32"))]
    if mesh.triangle_count() >= PARALLEL_MEASUREMENT_THRESHOLD {
        let chunk_triangles = measurement_chunk_triangles(mesh);
        let partials = mesh
            .triangles()
            .par_chunks(chunk_triangles)
            .map(|triangles| {
                let mut area = 0.0;
                let mut volume = 0.0;
                for &triangle in triangles {
                    let (triangle_area, triangle_volume) =
                        triangle_area_and_origin_volume(mesh, triangle);
                    area += triangle_area;
                    volume += triangle_volume;
                }
                (area, volume)
            })
            .collect::<Vec<_>>();

        let mut area = CompensatedSum::default();
        let mut volume = CompensatedSum::default();
        for (area_partial, volume_partial) in partials {
            area.add(area_partial);
            volume.add(volume_partial);
        }
        return (area.total(), volume.total());
    }

    let mut area = CompensatedSum::default();
    let mut volume = CompensatedSum::default();
    for &triangle in mesh.triangles() {
        let (triangle_area, triangle_volume) = triangle_area_and_origin_volume(mesh, triangle);
        area.add(triangle_area);
        volume.add(triangle_volume);
    }
    (area.total(), volume.total())
}

#[cfg(not(target_arch = "wasm32"))]
fn packed_triangle_geometry_allowed(triangle_count: usize) -> bool {
    (triangle_count / 8)
        .checked_mul(std::mem::size_of::<[[[f32; 8]; 3]; 3]>())
        .is_some_and(|bytes| bytes <= PACKED_TRIANGLE_GEOMETRY_MAX_BYTES)
}

#[cfg(not(target_arch = "wasm32"))]
fn packed_measurement_partials(mesh: &Mesh, measurement: PackedMeasurement) -> Vec<f64> {
    let geometry = mesh.packed_triangle_geometry();
    let reduction_batches = measurement_chunk_triangles(mesh) / 8;
    let reduce = |batches: &[[[[f32; 8]; 3]; 3]]| packed_measurement_chunk(batches, measurement);

    let mut partials = if mesh.triangle_count() <= MEDIUM_MEASUREMENT_MAX_TRIANGLES {
        geometry
            .batches
            .chunks(reduction_batches)
            .map(reduce)
            .collect::<Vec<_>>()
    } else {
        let partition_batches = geometry
            .batches
            .len()
            .div_ceil(PACKED_MEASUREMENT_PARTITIONS)
            .div_ceil(reduction_batches)
            * reduction_batches;
        geometry
            .batches
            .par_chunks(partition_batches.max(reduction_batches))
            .map(|partition| {
                partition
                    .chunks(reduction_batches)
                    .map(reduce)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
    };

    let vectorized = geometry.batches.len() * 8;
    if vectorized != mesh.triangle_count() {
        let mut tail = 0.0_f32;
        for &triangle in &mesh.triangles()[vectorized..] {
            tail += match measurement {
                PackedMeasurement::SurfaceArea => triangle_area_f32(mesh, triangle),
                PackedMeasurement::SignedVolume => origin_volume_term_f32(mesh, triangle),
            };
        }
        partials.push(f64::from(tail));
    }
    partials
}

#[cfg(not(target_arch = "wasm32"))]
fn packed_measurement_chunk(batches: &[[[[f32; 8]; 3]; 3]], measurement: PackedMeasurement) -> f64 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support was checked and the kernel only reads the
        // supplied immutable batches.
        return unsafe { packed_measurement_chunk_avx2(batches, measurement) };
    }
    packed_measurement_chunk_scalar(batches, measurement)
}

#[cfg(not(target_arch = "wasm32"))]
fn packed_measurement_chunk_scalar(
    batches: &[[[[f32; 8]; 3]; 3]],
    measurement: PackedMeasurement,
) -> f64 {
    let mut total = 0.0_f32;
    for batch in batches {
        for (lane, &ax) in batch[0][0].iter().enumerate() {
            let pa = Vec3::new(ax, batch[0][1][lane], batch[0][2][lane]);
            let pb = Vec3::new(batch[1][0][lane], batch[1][1][lane], batch[1][2][lane]);
            let pc = Vec3::new(batch[2][0][lane], batch[2][1][lane], batch[2][2][lane]);
            total += match measurement {
                PackedMeasurement::SurfaceArea => (pb - pa).cross(pc - pa).length() * 0.5,
                PackedMeasurement::SignedVolume => pa.dot(pb.cross(pc)) / 6.0,
            };
        }
    }
    f64::from(total)
}

#[cfg(not(target_arch = "wasm32"))]
fn structured_measurement_partials(
    mesh: &Mesh,
    runs: &StructuredTriangleRuns,
    measurement: PackedMeasurement,
) -> Vec<f64> {
    let chunk_size = runs.spans.len().div_ceil(STRUCTURED_MEASUREMENT_PARTITIONS);
    runs.spans
        .par_chunks(chunk_size.max(1))
        .map(|spans| {
            let mut total = CompensatedSum::default();
            for &span in spans {
                let partial = match span {
                    StructuredTriangleSpan::PairRun { first, pair_count } => {
                        structured_pair_run_f32(runs, first, pair_count, measurement)
                    }
                    StructuredTriangleSpan::Triangles { start, count } => {
                        let triangles = &mesh.triangles()[start..start + count];
                        match measurement {
                            PackedMeasurement::SurfaceArea => triangle_areas_f32(mesh, triangles),
                            PackedMeasurement::SignedVolume => {
                                origin_volume_terms_f32(mesh, triangles)
                            }
                        }
                    }
                };
                total.add(f64::from(partial));
            }
            total.total()
        })
        .collect()
}

#[cfg(not(target_arch = "wasm32"))]
fn structured_pair_run_f32(
    runs: &StructuredTriangleRuns,
    first: [u32; 4],
    pair_count: usize,
    measurement: PackedMeasurement,
) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support was detected immediately above. The topology
        // plan validates every run endpoint while it is built.
        return unsafe { structured_pair_run_avx2(runs, first, pair_count, measurement) };
    }

    structured_pair_run_scalar(runs, first, pair_count, measurement)
}

#[cfg(not(target_arch = "wasm32"))]
fn structured_pair_run_scalar(
    runs: &StructuredTriangleRuns,
    first: [u32; 4],
    pair_count: usize,
    measurement: PackedMeasurement,
) -> f32 {
    let mut total = 0.0_f32;
    for offset in 0..pair_count {
        let vertex = |start: u32| {
            let index = start as usize + offset;
            Vec3::new(
                runs.positions[0][index],
                runs.positions[1][index],
                runs.positions[2][index],
            )
        };
        let pa = vertex(first[0]);
        let pb = vertex(first[1]);
        let pd = vertex(first[2]);
        let pc = vertex(first[3]);
        total += match measurement {
            PackedMeasurement::SurfaceArea => {
                (pb - pa).cross(pd - pa).length() * 0.5 + (pd - pa).cross(pc - pa).length() * 0.5
            }
            PackedMeasurement::SignedVolume => pa.dot((pb - pc).cross(pd)) / 6.0,
        };
    }
    total
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn structured_pair_run_avx2(
    runs: &StructuredTriangleRuns,
    first: [u32; 4],
    pair_count: usize,
    measurement: PackedMeasurement,
) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let mut total = _mm256_setzero_ps();
    let vectorized = pair_count / 8 * 8;
    for offset in (0..vectorized).step_by(8) {
        let load = |corner: usize, axis: usize| {
            let index = first[corner] as usize + offset;
            // SAFETY: the run builder proved all incremented indices exist in
            // the immutable mesh, and this loop stays within `pair_count`.
            unsafe { _mm256_loadu_ps(runs.positions[axis].as_ptr().add(index)) }
        };
        let ax = load(0, 0);
        let ay = load(0, 1);
        let az = load(0, 2);
        let bx = load(1, 0);
        let by = load(1, 1);
        let bz = load(1, 2);
        let dx = load(2, 0);
        let dy = load(2, 1);
        let dz = load(2, 2);
        let cx = load(3, 0);
        let cy = load(3, 1);
        let cz = load(3, 2);
        let value = match measurement {
            PackedMeasurement::SurfaceArea => {
                let abx = _mm256_sub_ps(bx, ax);
                let aby = _mm256_sub_ps(by, ay);
                let abz = _mm256_sub_ps(bz, az);
                let adx = _mm256_sub_ps(dx, ax);
                let ady = _mm256_sub_ps(dy, ay);
                let adz = _mm256_sub_ps(dz, az);
                let acx = _mm256_sub_ps(cx, ax);
                let acy = _mm256_sub_ps(cy, ay);
                let acz = _mm256_sub_ps(cz, az);
                let n0x = _mm256_sub_ps(_mm256_mul_ps(aby, adz), _mm256_mul_ps(abz, ady));
                let n0y = _mm256_sub_ps(_mm256_mul_ps(abz, adx), _mm256_mul_ps(abx, adz));
                let n0z = _mm256_sub_ps(_mm256_mul_ps(abx, ady), _mm256_mul_ps(aby, adx));
                let n1x = _mm256_sub_ps(_mm256_mul_ps(ady, acz), _mm256_mul_ps(adz, acy));
                let n1y = _mm256_sub_ps(_mm256_mul_ps(adz, acx), _mm256_mul_ps(adx, acz));
                let n1z = _mm256_sub_ps(_mm256_mul_ps(adx, acy), _mm256_mul_ps(ady, acx));
                let length0 = _mm256_sqrt_ps(_mm256_add_ps(
                    _mm256_add_ps(_mm256_mul_ps(n0x, n0x), _mm256_mul_ps(n0y, n0y)),
                    _mm256_mul_ps(n0z, n0z),
                ));
                let length1 = _mm256_sqrt_ps(_mm256_add_ps(
                    _mm256_add_ps(_mm256_mul_ps(n1x, n1x), _mm256_mul_ps(n1y, n1y)),
                    _mm256_mul_ps(n1z, n1z),
                ));
                _mm256_mul_ps(_mm256_add_ps(length0, length1), _mm256_set1_ps(0.5))
            }
            PackedMeasurement::SignedVolume => {
                let bcx = _mm256_sub_ps(bx, cx);
                let bcy = _mm256_sub_ps(by, cy);
                let bcz = _mm256_sub_ps(bz, cz);
                let cross_x = _mm256_sub_ps(_mm256_mul_ps(bcy, dz), _mm256_mul_ps(bcz, dy));
                let cross_y = _mm256_sub_ps(_mm256_mul_ps(bcz, dx), _mm256_mul_ps(bcx, dz));
                let cross_z = _mm256_sub_ps(_mm256_mul_ps(bcx, dy), _mm256_mul_ps(bcy, dx));
                let dot = _mm256_add_ps(
                    _mm256_add_ps(_mm256_mul_ps(ax, cross_x), _mm256_mul_ps(ay, cross_y)),
                    _mm256_mul_ps(az, cross_z),
                );
                _mm256_mul_ps(dot, _mm256_set1_ps(1.0 / 6.0))
            }
        };
        total = _mm256_add_ps(total, value);
    }

    let mut lanes = [0.0_f32; 8];
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), total) };
    let mut scalar = lanes.into_iter().sum::<f32>();
    if vectorized < pair_count {
        let tail_offset = u32::try_from(vectorized).expect("validated structured run fits u32");
        let tail_first = first.map(|index| index + tail_offset);
        scalar +=
            structured_pair_run_scalar(runs, tail_first, pair_count - vectorized, measurement);
    }
    scalar
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn packed_measurement_chunk_avx2(
    batches: &[[[[f32; 8]; 3]; 3]],
    measurement: PackedMeasurement,
) -> f64 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let mut total = _mm256_setzero_ps();
    for batch in batches {
        let ax = unsafe { _mm256_loadu_ps(batch[0][0].as_ptr()) };
        let ay = unsafe { _mm256_loadu_ps(batch[0][1].as_ptr()) };
        let az = unsafe { _mm256_loadu_ps(batch[0][2].as_ptr()) };
        let bx = unsafe { _mm256_loadu_ps(batch[1][0].as_ptr()) };
        let by = unsafe { _mm256_loadu_ps(batch[1][1].as_ptr()) };
        let bz = unsafe { _mm256_loadu_ps(batch[1][2].as_ptr()) };
        let cx = unsafe { _mm256_loadu_ps(batch[2][0].as_ptr()) };
        let cy = unsafe { _mm256_loadu_ps(batch[2][1].as_ptr()) };
        let cz = unsafe { _mm256_loadu_ps(batch[2][2].as_ptr()) };
        let value = match measurement {
            PackedMeasurement::SurfaceArea => {
                let abx = _mm256_sub_ps(bx, ax);
                let aby = _mm256_sub_ps(by, ay);
                let abz = _mm256_sub_ps(bz, az);
                let acx = _mm256_sub_ps(cx, ax);
                let acy = _mm256_sub_ps(cy, ay);
                let acz = _mm256_sub_ps(cz, az);
                let nx = _mm256_sub_ps(_mm256_mul_ps(aby, acz), _mm256_mul_ps(abz, acy));
                let ny = _mm256_sub_ps(_mm256_mul_ps(abz, acx), _mm256_mul_ps(abx, acz));
                let nz = _mm256_sub_ps(_mm256_mul_ps(abx, acy), _mm256_mul_ps(aby, acx));
                let length_squared = _mm256_add_ps(
                    _mm256_add_ps(_mm256_mul_ps(nx, nx), _mm256_mul_ps(ny, ny)),
                    _mm256_mul_ps(nz, nz),
                );
                _mm256_mul_ps(_mm256_sqrt_ps(length_squared), _mm256_set1_ps(0.5))
            }
            PackedMeasurement::SignedVolume => {
                let cross_x = _mm256_sub_ps(_mm256_mul_ps(by, cz), _mm256_mul_ps(bz, cy));
                let cross_y = _mm256_sub_ps(_mm256_mul_ps(bz, cx), _mm256_mul_ps(bx, cz));
                let cross_z = _mm256_sub_ps(_mm256_mul_ps(bx, cy), _mm256_mul_ps(by, cx));
                let dot = _mm256_add_ps(
                    _mm256_add_ps(_mm256_mul_ps(ax, cross_x), _mm256_mul_ps(ay, cross_y)),
                    _mm256_mul_ps(az, cross_z),
                );
                _mm256_mul_ps(dot, _mm256_set1_ps(1.0 / 6.0))
            }
        };
        total = _mm256_add_ps(total, value);
    }

    let mut lanes = [0.0_f32; 8];
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), total) };
    f64::from(lanes.into_iter().sum::<f32>())
}

#[cfg(not(target_arch = "wasm32"))]
fn measurement_chunk_triangles(mesh: &Mesh) -> usize {
    if mesh.triangle_count() <= MEDIUM_MEASUREMENT_MAX_TRIANGLES {
        MEDIUM_MEASUREMENT_CHUNK_TRIANGLES
    } else {
        MEASUREMENT_CHUNK_TRIANGLES
    }
}

fn triangle_area_and_origin_volume(mesh: &Mesh, [a, b, c]: [u32; 3]) -> (f64, f64) {
    let pa = vertex_dvec3(mesh, a);
    let pb = vertex_dvec3(mesh, b);
    let pc = vertex_dvec3(mesh, c);
    let area = (pb - pa).cross(pc - pa).length() * 0.5;

    // Match `origin_volume_term`'s cyclic canonicalization exactly while
    // reusing the three converted positions.
    let volume = if a <= b && a <= c {
        pa.dot(pb.cross(pc)) / 6.0
    } else if b <= c {
        pb.dot(pc.cross(pa)) / 6.0
    } else {
        pc.dot(pa.cross(pb)) / 6.0
    };
    (area, volume)
}

fn triangle_area(mesh: &Mesh, [a, b, c]: [u32; 3]) -> f64 {
    let pa = vertex_dvec3(mesh, a);
    let pb = vertex_dvec3(mesh, b);
    let pc = vertex_dvec3(mesh, c);
    (pb - pa).cross(pc - pa).length() * 0.5
}

#[inline]
fn triangle_area_f32(mesh: &Mesh, [a, b, c]: [u32; 3]) -> f32 {
    let pa = vertex_vec3(mesh, a);
    let pb = vertex_vec3(mesh, b);
    let pc = vertex_vec3(mesh, c);
    (pb - pa).cross(pc - pa).length() * 0.5
}

#[cfg(not(target_arch = "wasm32"))]
fn triangle_areas_f32(mesh: &Mesh, triangles: &[[u32; 3]]) -> f32 {
    let mut area = 0.0_f32;
    let mut pairs = triangles.chunks_exact(2);
    for pair in &mut pairs {
        let first = pair[0];
        let second = pair[1];
        if first[0] == second[0] && first[2] == second[1] {
            let pa = vertex_vec3(mesh, first[0]);
            let pb = vertex_vec3(mesh, first[1]);
            let pd = vertex_vec3(mesh, first[2]);
            let pc = vertex_vec3(mesh, second[2]);
            area += (pb - pa).cross(pd - pa).length() * 0.5;
            area += (pd - pa).cross(pc - pa).length() * 0.5;
        } else {
            area += triangle_area_f32(mesh, first);
            area += triangle_area_f32(mesh, second);
        }
    }
    for &triangle in pairs.remainder() {
        area += triangle_area_f32(mesh, triangle);
    }
    area
}

#[cfg(not(target_arch = "wasm32"))]
fn compensated_total(partials: Vec<f64>) -> f64 {
    partials
        .into_iter()
        .fold(CompensatedSum::default(), |mut sum, partial| {
            sum.add(partial);
            sum
        })
        .total()
}

/// Computes signed volume, absolute net volume, and a conditionally defined
/// oriented-volume centroid.
pub fn volume_properties(mesh: &Mesh) -> VolumeProperties {
    let topology = mesh.topology_report();
    let reference = DVec3::from_array(point_statistics(mesh).centroid);
    let integrals = triangle_integrals(mesh, reference);
    volume_from_integrals(&topology, integrals)
}

/// Computes bounds, geometric vertex centroid, and population covariance.
///
/// All vertices participate, including vertices not referenced by any face.
pub fn point_statistics(mesh: &Mesh) -> PointStatistics {
    let Some(first) = mesh.vertices().first() else {
        return PointStatistics {
            bounds: Bounds::new(glam::Vec3::ZERO, glam::Vec3::ZERO),
            centroid: [0.0; 3],
            covariance: [[0.0; 3]; 3],
        };
    };

    let mut bounds = Bounds::new((*first).into(), (*first).into());
    let mut mean = DVec3::ZERO;
    let mut covariance_sum = [[0.0_f64; 3]; 3];

    for (index, &position) in mesh.vertices().iter().enumerate() {
        let point = DVec3::from_array(position.map(f64::from));
        bounds.include_point(position.into());

        let count = (index + 1) as f64;
        let delta = point - mean;
        mean += delta / count;
        let scale = (count - 1.0) / count;
        add_symmetric_outer_product(&mut covariance_sum, delta, scale);
    }

    let inverse_count = 1.0 / mesh.vertex_count() as f64;
    for row in &mut covariance_sum {
        for component in row {
            *component *= inverse_count;
        }
    }

    PointStatistics {
        bounds,
        centroid: mean.to_array(),
        covariance: covariance_sum,
    }
}

/// Computes statistics over unique undirected indexed edges.
pub fn edge_length_statistics(mesh: &Mesh) -> EdgeLengthStatistics {
    let mut edge_keys = Vec::with_capacity(mesh.triangle_count().saturating_mul(3));
    for &[a, b, c] in mesh.triangles() {
        edge_keys.push(edge_key(a, b));
        edge_keys.push(edge_key(b, c));
        edge_keys.push(edge_key(c, a));
    }
    edge_keys.sort_unstable();

    let mut result = EdgeLengthStatistics {
        minimum: f64::INFINITY,
        ..EdgeLengthStatistics::default()
    };
    let mut total = CompensatedSum::default();
    let mut squared_total = CompensatedSum::default();
    let mut previous = None;

    for key in edge_keys {
        if previous == Some(key) {
            continue;
        }
        previous = Some(key);

        let a = (key >> u32::BITS) as usize;
        let b = key as u32 as usize;
        let pa = DVec3::from_array(mesh.vertices()[a].map(f64::from));
        let pb = DVec3::from_array(mesh.vertices()[b].map(f64::from));
        let length = pa.distance(pb);

        result.unique_edge_count += 1;
        result.zero_length_edges += usize::from(length == 0.0);
        result.minimum = result.minimum.min(length);
        result.maximum = result.maximum.max(length);
        total.add(length);
        squared_total.add(length * length);
    }

    if result.unique_edge_count == 0 {
        result.minimum = 0.0;
        return result;
    }

    result.total = total.total();
    result.mean = result.total / result.unique_edge_count as f64;
    result.root_mean_square = (squared_total.total() / result.unique_edge_count as f64).sqrt();
    result
}

/// Returns one unit normal per triangle in triangle order.
///
/// A repeated-index or scale-relative collinear triangle produces the explicit
/// sentinel `[0, 0, 0]`; it is not removed from the returned array.
pub fn face_normals(mesh: &Mesh) -> Vec<[f32; 3]> {
    let mut normals = Vec::with_capacity(mesh.triangle_count());
    face_normals_into(mesh, &mut normals);
    normals
}

/// Writes one unit normal per triangle into caller-owned storage.
///
/// Existing capacity is reused, but every normal is recomputed. This is useful
/// for animation and repeated analysis without turning output allocation into
/// part of every frame.
pub fn face_normals_into(mesh: &Mesh, normals: &mut Vec<[f32; 3]>) {
    normals.clear();
    normals.reserve(mesh.triangle_count());

    #[cfg(not(target_arch = "wasm32"))]
    if mesh.triangle_count() >= PARALLEL_FACE_NORMAL_THRESHOLD {
        let output = &mut normals.spare_capacity_mut()[..mesh.triangle_count()];
        if mesh.face_normals_fast_path() == Some(true) {
            let vertices = mesh.vertices();
            #[cfg(target_arch = "x86_64")]
            if mesh.triangle_count() >= FACE_NORMAL_STREAMING_THRESHOLD {
                face_normals_f32_streaming_into(vertices, mesh.triangles(), output);
                mark_normals_initialized(normals, mesh.triangle_count());
                return;
            }
            if mesh.triangle_count() <= FACE_NORMAL_MEDIUM_PARALLEL_MAX_TRIANGLES {
                face_normals_f32_packed_into(
                    mesh.packed_triangle_geometry(),
                    vertices,
                    mesh.triangles(),
                    output,
                );
            } else {
                let large = mesh.triangle_count() >= FACE_NORMAL_LARGE_PARALLEL_THRESHOLD;
                let partition_count = if large {
                    FACE_NORMAL_LARGE_PARALLEL_PARTITIONS
                } else {
                    FACE_NORMAL_PARALLEL_PARTITIONS
                };
                let chunk_len = mesh.triangle_count().div_ceil(partition_count);
                output
                    .par_chunks_mut(chunk_len)
                    .zip(mesh.triangles().par_chunks(chunk_len))
                    .for_each(|(output, triangles)| {
                        if large {
                            face_normals_f32_fast_scalar_into(vertices, triangles, output);
                        } else {
                            face_normals_f32_fast_into(vertices, triangles, output);
                        }
                    });
            }
            mark_normals_initialized(normals, mesh.triangle_count());
            return;
        }
        if mesh.face_normals_fast_path().is_none() {
            let all_fast = AtomicBool::new(true);
            output
                .par_iter_mut()
                .zip(mesh.triangles().par_iter())
                .with_min_len(FACE_NORMAL_PARALLEL_MIN_LEN)
                .for_each(|(slot, &triangle)| {
                    let (normal, fast) = face_normal_f32_checked(mesh, triangle);
                    if !fast {
                        all_fast.store(false, Ordering::Relaxed);
                    }
                    slot.write(normal);
                });
            mark_normals_initialized(normals, mesh.triangle_count());
            let all_fast = all_fast.load(Ordering::Relaxed);
            mesh.cache_face_normals_fast_path(all_fast);
            if all_fast && mesh.triangle_count() <= FACE_NORMAL_MEDIUM_PARALLEL_MAX_TRIANGLES {
                let _ = mesh.packed_triangle_geometry();
            }
            return;
        }
        output
            .par_iter_mut()
            .zip(mesh.triangles().par_iter())
            .with_min_len(FACE_NORMAL_PARALLEL_MIN_LEN)
            .for_each(|(slot, &triangle)| {
                slot.write(face_normal_f32(mesh, triangle));
            });
        mark_normals_initialized(normals, mesh.triangle_count());
        return;
    }

    let output = &mut normals.spare_capacity_mut()[..mesh.triangle_count()];
    if mesh.face_normals_fast_path() == Some(true) {
        let vertices = mesh.vertices();
        face_normals_f32_fast_into(vertices, mesh.triangles(), output);
        mark_normals_initialized(normals, mesh.triangle_count());
        return;
    }
    if mesh.face_normals_fast_path().is_none() {
        let mut all_fast = true;
        for (slot, &triangle) in output.iter_mut().zip(mesh.triangles()) {
            let (normal, fast) = face_normal_f32_checked(mesh, triangle);
            all_fast &= fast;
            slot.write(normal);
        }
        mark_normals_initialized(normals, mesh.triangle_count());
        mesh.cache_face_normals_fast_path(all_fast);
        return;
    }
    for (slot, &triangle) in output.iter_mut().zip(mesh.triangles()) {
        slot.write(face_normal_f32(mesh, triangle));
    }
    mark_normals_initialized(normals, mesh.triangle_count());
}

#[inline]
fn mark_normals_initialized(normals: &mut Vec<[f32; 3]>, initialized: usize) {
    // SAFETY: each caller writes exactly `initialized` spare slots before
    // reaching this function. The vector remains empty if a worker panics.
    unsafe { normals.set_len(initialized) };
}

/// Generates one normal per vertex using the selected weighting rule.
///
/// Degenerate faces contribute nothing. A vertex with no valid incident face,
/// including an unreferenced vertex, receives `[0, 0, 0]`. Open and
/// non-manifold inputs are accepted as-is; their incident oriented faces still
/// determine the local sums.
pub fn vertex_normals(mesh: &Mesh, weighting: VertexNormalWeighting) -> Vec<[f32; 3]> {
    if weighting == VertexNormalWeighting::Area {
        #[cfg(not(target_arch = "wasm32"))]
        if mesh.triangle_count() >= PARALLEL_AREA_VERTEX_NORMAL_THRESHOLD
            && mesh.vertex_count() != 0
        {
            return parallel_area_weighted_vertex_normals(mesh);
        }
        return area_weighted_vertex_normals(mesh);
    }

    #[cfg(not(target_arch = "wasm32"))]
    if mesh.triangle_count() >= PARALLEL_VERTEX_NORMAL_THRESHOLD && mesh.vertex_count() != 0 {
        return parallel_vertex_normals(mesh, weighting);
    }

    let mut sums = vec![DVec3::ZERO; mesh.vertex_count()];

    match weighting {
        VertexNormalWeighting::Uniform => {
            for &[a, b, c] in mesh.triangles() {
                let Some(unit_normal) = valid_face_unit_normal(mesh, [a, b, c]) else {
                    continue;
                };
                sums[a as usize] += unit_normal;
                sums[b as usize] += unit_normal;
                sums[c as usize] += unit_normal;
            }
        }
        VertexNormalWeighting::Angle => {
            for &[a, b, c] in mesh.triangles() {
                let triangle = [a, b, c];
                let Some(geometry) = valid_face_geometry(mesh, triangle) else {
                    continue;
                };
                let [pa, pb, pc] = geometry.positions;
                let weights = [
                    corner_angle(pb - pa, pc - pa),
                    corner_angle(pc - pb, pa - pb),
                    corner_angle(pa - pc, pb - pc),
                ];
                for (vertex, weight) in triangle.into_iter().zip(weights) {
                    sums[vertex as usize] += geometry.unit_normal * weight;
                }
            }
        }
        VertexNormalWeighting::Area => unreachable!("area weighting returns before this dispatch"),
    }

    sums.into_iter().map(normalized_f32).collect()
}

/// Generates area-weighted vertex normals with f32 cross products and sums.
///
/// This throughput-oriented variant matches the precision class of common f32
/// mesh libraries. Exact-zero and non-finite f32 crosses use the robust f64
/// predicate path, and a non-finite accumulated sum falls back to
/// [`vertex_normals`] with [`VertexNormalWeighting::Area`].
pub fn vertex_normals_area_f32(mesh: &Mesh) -> Vec<[f32; 3]> {
    #[cfg(not(target_arch = "wasm32"))]
    if mesh.triangle_count() >= PARALLEL_AREA_VERTEX_NORMAL_THRESHOLD && mesh.vertex_count() != 0 {
        return parallel_area_weighted_vertex_normals_f32(mesh);
    }
    area_weighted_vertex_normals_f32(mesh)
}

/// Prepares immutable triangle-to-vertex routing for repeated area-normal calls.
///
/// The plan is shared by clones of `mesh` and is reused by both the robust and
/// f32 area-weighted normal paths. It contains no computed normals and is not an
/// exact-result cache. Small meshes and WebAssembly's serial path need no plan.
pub fn prepare_vertex_normals_area(mesh: &Mesh) {
    #[cfg(not(target_arch = "wasm32"))]
    if mesh.triangle_count() >= PARALLEL_AREA_VERTEX_NORMAL_THRESHOLD && mesh.vertex_count() != 0 {
        let _ = prepared_area_triangle_routes(mesh);
    }
    #[cfg(target_arch = "wasm32")]
    let _ = mesh;
}

fn area_weighted_vertex_normals_f32(mesh: &Mesh) -> Vec<[f32; 3]> {
    let mut sums = vec![Vec3::ZERO; mesh.vertex_count()];
    for &[a, b, c] in mesh.triangles() {
        let Some(cross) = valid_face_cross_f32(mesh, [a, b, c]) else {
            continue;
        };
        sums[a as usize] += cross;
        sums[b as usize] += cross;
        sums[c as usize] += cross;
    }
    let mut requires_robust_fallback = false;
    let normals = sums
        .into_iter()
        .map(|sum| {
            normalized_vec3_checked(sum).unwrap_or_else(|| {
                requires_robust_fallback = true;
                [0.0; 3]
            })
        })
        .collect();
    if requires_robust_fallback {
        return area_weighted_vertex_normals(mesh);
    }
    normals
}

fn area_weighted_vertex_normals(mesh: &Mesh) -> Vec<[f32; 3]> {
    let mut sums = vec![DVec3::ZERO; mesh.vertex_count()];
    for &[a, b, c] in mesh.triangles() {
        let Some(cross) = valid_face_cross(mesh, [a, b, c]) else {
            continue;
        };
        for vertex in [a, b, c] {
            sums[vertex as usize] += cross;
        }
    }
    sums.into_iter().map(normalized_f32).collect()
}

#[cfg(not(target_arch = "wasm32"))]
fn parallel_area_weighted_vertex_normals(mesh: &Mesh) -> Vec<[f32; 3]> {
    let mut sums = vec![DVec3::ZERO; mesh.vertex_count()];
    let mut normals = vec![[0.0; 3]; mesh.vertex_count()];
    let (routed_triangles, partition_vertices) = prepared_area_triangle_routes(mesh);
    match routed_triangles {
        AreaTriangleRoutes::Indices(chunks) => {
            accumulate_area_index_routes(mesh, &mut sums, &mut normals, partition_vertices, chunks)
        }
        AreaTriangleRoutes::Spans(chunks) => {
            accumulate_area_span_routes(mesh, &mut sums, &mut normals, partition_vertices, chunks)
        }
    }
    normals
}

#[cfg(not(target_arch = "wasm32"))]
fn accumulate_area_index_routes(
    mesh: &Mesh,
    sums: &mut [DVec3],
    normals: &mut [[f32; 3]],
    partition_vertices: usize,
    chunks: &[Vec<Vec<u32>>],
) {
    sums.par_chunks_mut(partition_vertices)
        .zip(normals.par_chunks_mut(partition_vertices))
        .enumerate()
        .for_each(|(partition, (local_sums, local_normals))| {
            let begin = partition * partition_vertices;
            for &triangle_index in chunks.iter().flat_map(|routes| &routes[partition]) {
                let triangle = mesh.triangles()[triangle_index as usize];
                let Some(cross) = valid_face_cross(mesh, triangle) else {
                    continue;
                };
                for vertex in triangle {
                    let local = (vertex as usize).wrapping_sub(begin);
                    if local < local_sums.len() {
                        local_sums[local] += cross;
                    }
                }
            }
            local_normals
                .iter_mut()
                .zip(local_sums.iter().copied())
                .for_each(|(normal, sum)| *normal = normalized_f32(sum));
        });
}

#[cfg(not(target_arch = "wasm32"))]
fn accumulate_area_span_routes(
    mesh: &Mesh,
    sums: &mut [DVec3],
    normals: &mut [[f32; 3]],
    partition_vertices: usize,
    chunks: &[Vec<Vec<[u32; 2]>>],
) {
    sums.par_chunks_mut(partition_vertices)
        .zip(normals.par_chunks_mut(partition_vertices))
        .enumerate()
        .for_each(|(partition, (local_sums, local_normals))| {
            let begin = partition * partition_vertices;
            for &[first, last] in chunks.iter().flat_map(|routes| &routes[partition]) {
                for triangle_index in first..=last {
                    let triangle = mesh.triangles()[triangle_index as usize];
                    let Some(cross) = valid_face_cross(mesh, triangle) else {
                        continue;
                    };
                    for vertex in triangle {
                        let local = (vertex as usize).wrapping_sub(begin);
                        if local < local_sums.len() {
                            local_sums[local] += cross;
                        }
                    }
                }
            }
            local_normals
                .iter_mut()
                .zip(local_sums.iter().copied())
                .for_each(|(normal, sum)| *normal = normalized_f32(sum));
        });
}

#[cfg(not(target_arch = "wasm32"))]
fn parallel_area_weighted_vertex_normals_f32(mesh: &Mesh) -> Vec<[f32; 3]> {
    let mut sums = vec![Vec3::ZERO; mesh.vertex_count()];
    let mut normals = vec![[0.0; 3]; mesh.vertex_count()];
    let requires_robust_fallback = AtomicBool::new(false);
    let (routed_triangles, partition_vertices) = prepared_area_triangle_routes(mesh);
    match routed_triangles {
        AreaTriangleRoutes::Indices(chunks) => accumulate_area_index_routes_f32(
            mesh,
            &mut sums,
            &mut normals,
            partition_vertices,
            chunks,
            &requires_robust_fallback,
        ),
        AreaTriangleRoutes::Spans(chunks) => accumulate_area_span_routes_f32(
            mesh,
            &mut sums,
            &mut normals,
            partition_vertices,
            chunks,
            &requires_robust_fallback,
        ),
    }

    if requires_robust_fallback.load(Ordering::Relaxed) {
        return parallel_area_weighted_vertex_normals(mesh);
    }
    normals
}

#[cfg(not(target_arch = "wasm32"))]
fn accumulate_area_index_routes_f32(
    mesh: &Mesh,
    sums: &mut [Vec3],
    normals: &mut [[f32; 3]],
    partition_vertices: usize,
    chunks: &[Vec<Vec<u32>>],
    requires_robust_fallback: &AtomicBool,
) {
    sums.par_chunks_mut(partition_vertices)
        .zip(normals.par_chunks_mut(partition_vertices))
        .enumerate()
        .for_each(|(partition, (local_sums, local_normals))| {
            let begin = partition * partition_vertices;
            for &triangle_index in chunks.iter().flat_map(|routes| &routes[partition]) {
                let triangle = mesh.triangles()[triangle_index as usize];
                let Some(cross) = valid_face_cross_f32(mesh, triangle) else {
                    continue;
                };
                for vertex in triangle {
                    let local = (vertex as usize).wrapping_sub(begin);
                    if local < local_sums.len() {
                        local_sums[local] += cross;
                    }
                }
            }
            local_normals
                .iter_mut()
                .zip(local_sums.iter().copied())
                .for_each(|(normal, sum)| {
                    if let Some(value) = normalized_vec3_checked(sum) {
                        *normal = value;
                    } else {
                        requires_robust_fallback.store(true, Ordering::Relaxed);
                    }
                });
        });
}

#[cfg(not(target_arch = "wasm32"))]
fn accumulate_area_span_routes_f32(
    mesh: &Mesh,
    sums: &mut [Vec3],
    normals: &mut [[f32; 3]],
    partition_vertices: usize,
    chunks: &[Vec<Vec<[u32; 2]>>],
    requires_robust_fallback: &AtomicBool,
) {
    sums.par_chunks_mut(partition_vertices)
        .zip(normals.par_chunks_mut(partition_vertices))
        .enumerate()
        .for_each(|(partition, (local_sums, local_normals))| {
            let begin = partition * partition_vertices;
            for &[first, last] in chunks.iter().flat_map(|routes| &routes[partition]) {
                for triangle_index in first..=last {
                    let triangle = mesh.triangles()[triangle_index as usize];
                    let Some(cross) = valid_face_cross_f32(mesh, triangle) else {
                        continue;
                    };
                    for vertex in triangle {
                        let local = (vertex as usize).wrapping_sub(begin);
                        if local < local_sums.len() {
                            local_sums[local] += cross;
                        }
                    }
                }
            }
            local_normals
                .iter_mut()
                .zip(local_sums.iter().copied())
                .for_each(|(normal, sum)| {
                    if let Some(value) = normalized_vec3_checked(sum) {
                        *normal = value;
                    } else {
                        requires_robust_fallback.store(true, Ordering::Relaxed);
                    }
                });
        });
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub(crate) enum AreaTriangleRoutes {
    Indices(Vec<Vec<Vec<u32>>>),
    Spans(Vec<Vec<Vec<[u32; 2]>>>),
}

#[cfg(not(target_arch = "wasm32"))]
fn prepared_area_triangle_routes(mesh: &Mesh) -> (&AreaTriangleRoutes, usize) {
    let partition_count = AREA_VERTEX_NORMAL_PARTITIONS.min(mesh.vertex_count());
    let partition_vertices = mesh.vertex_count().div_ceil(partition_count);
    let routes = mesh.area_vertex_normal_routes(|| {
        route_area_triangles(mesh, partition_count, partition_vertices)
    });
    (routes, partition_vertices)
}

#[cfg(not(target_arch = "wasm32"))]
fn route_area_triangles(
    mesh: &Mesh,
    partition_count: usize,
    partition_vertices: usize,
) -> AreaTriangleRoutes {
    if mesh.triangle_count() < VERTEX_NORMAL_SPAN_ROUTE_THRESHOLD {
        return AreaTriangleRoutes::Indices(
            mesh.triangles()
                .par_chunks(VERTEX_NORMAL_ROUTE_CHUNK)
                .enumerate()
                .map(|(chunk, triangles)| {
                    let mut routes = (0..partition_count)
                        .map(|_| Vec::new())
                        .collect::<Vec<Vec<u32>>>();
                    for (local_triangle, &triangle) in triangles.iter().enumerate() {
                        let triangle_index = chunk * VERTEX_NORMAL_ROUTE_CHUNK + local_triangle;
                        for partition in distinct_triangle_partitions(triangle, partition_vertices)
                        {
                            routes[partition].push(triangle_index as u32);
                        }
                    }
                    routes
                })
                .collect(),
        );
    }

    AreaTriangleRoutes::Spans(
        mesh.triangles()
            .par_chunks(VERTEX_NORMAL_ROUTE_CHUNK)
            .enumerate()
            .map(|(chunk, triangles)| {
                let mut routes = (0..partition_count)
                    .map(|_| Vec::new())
                    .collect::<Vec<Vec<[u32; 2]>>>();
                for (local_triangle, &triangle) in triangles.iter().enumerate() {
                    let triangle_index = chunk * VERTEX_NORMAL_ROUTE_CHUNK + local_triangle;
                    for partition in distinct_triangle_partitions(triangle, partition_vertices) {
                        push_triangle_span(&mut routes[partition], triangle_index as u32);
                    }
                }
                routes
            })
            .collect(),
    )
}

#[cfg(not(target_arch = "wasm32"))]
fn distinct_triangle_partitions(
    [a, b, c]: [u32; 3],
    partition_vertices: usize,
) -> impl Iterator<Item = usize> {
    let partitions = [
        a as usize / partition_vertices,
        b as usize / partition_vertices,
        c as usize / partition_vertices,
    ];
    partitions
        .into_iter()
        .enumerate()
        .filter_map(move |(index, partition)| {
            (!partitions[..index].contains(&partition)).then_some(partition)
        })
}

#[cfg(not(target_arch = "wasm32"))]
fn push_triangle_span(spans: &mut Vec<[u32; 2]>, triangle: u32) {
    if let Some(last) = spans.last_mut()
        && last[1].checked_add(1) == Some(triangle)
    {
        last[1] = triangle;
    } else {
        spans.push([triangle, triangle]);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn parallel_vertex_normals(mesh: &Mesh, weighting: VertexNormalWeighting) -> Vec<[f32; 3]> {
    let mut sums = vec![DVec3::ZERO; mesh.vertex_count()];
    let partition_count = VERTEX_NORMAL_PARTITIONS.min(mesh.vertex_count());
    let partition_vertices = mesh.vertex_count().div_ceil(partition_count);

    sums.par_chunks_mut(partition_vertices)
        .enumerate()
        .for_each(|(partition, local_sums)| {
            let begin = partition * partition_vertices;
            let end = begin + local_sums.len();
            for &[a, b, c] in mesh.triangles() {
                let triangle = [a, b, c];
                let local = triangle.map(|vertex| {
                    let vertex = vertex as usize;
                    (begin..end).contains(&vertex).then(|| vertex - begin)
                });
                if local.iter().all(Option::is_none) {
                    continue;
                }
                let Some(geometry) = valid_face_geometry(mesh, triangle) else {
                    continue;
                };

                match weighting {
                    VertexNormalWeighting::Uniform => {
                        for index in local.into_iter().flatten() {
                            local_sums[index] += geometry.unit_normal;
                        }
                    }
                    VertexNormalWeighting::Area => {
                        for index in local.into_iter().flatten() {
                            local_sums[index] += geometry.cross;
                        }
                    }
                    VertexNormalWeighting::Angle => {
                        let [pa, pb, pc] = geometry.positions;
                        let weights = [
                            corner_angle(pb - pa, pc - pa),
                            corner_angle(pc - pb, pa - pb),
                            corner_angle(pa - pc, pb - pc),
                        ];
                        for (index, weight) in local.into_iter().zip(weights) {
                            if let Some(index) = index {
                                local_sums[index] += geometry.unit_normal * weight;
                            }
                        }
                    }
                }
            }
        });

    sums.into_par_iter().map(normalized_f32).collect()
}

/// Vertex normals of one mesh for repeated calls, bit-identical to
/// [`vertex_normals`] for every weighting.
///
/// [`vertex_normals`] adds each valid face's contribution to its three
/// vertices in triangle order, in f64. This type stores, once, every
/// vertex's incident triangles in that same order, so each vertex is summed
/// on its own from exactly the same terms in exactly the same order: the
/// bits are those of [`vertex_normals`], while vertices are processed in
/// parallel and no call scans triangles that do not touch the vertices at
/// hand. Preparing costs one counting pass over the triangles; a call
/// allocates only its output.
#[derive(Clone, Debug)]
pub struct PreparedVertexNormals<'a> {
    mesh: &'a Mesh,
    /// `offsets[v]..offsets[v + 1]` indexes `incident`; `None` when the
    /// incidence count does not fit `u32` (the calls then use
    /// [`vertex_normals`]).
    rows: Option<VertexTriangleRows>,
}

#[derive(Clone, Debug)]
struct VertexTriangleRows {
    offsets: Vec<u32>,
    /// Triangle indices, ascending within each vertex's row.
    incident: Vec<u32>,
}

/// Vertices per parallel task of [`PreparedVertexNormals`].
#[cfg(not(target_arch = "wasm32"))]
const PREPARED_VERTEX_NORMAL_CHUNK: usize = 2_048;
/// Below this many vertices [`PreparedVertexNormals`] stays on one thread.
#[cfg(not(target_arch = "wasm32"))]
const PREPARED_VERTEX_NORMAL_PARALLEL_THRESHOLD: usize = 4_096;

impl<'a> PreparedVertexNormals<'a> {
    /// Collects every vertex's incident triangles in triangle order.
    /// Triangles with a repeated index are left out: they contribute to no
    /// normal.
    pub fn new(mesh: &'a Mesh) -> Self {
        Self {
            mesh,
            rows: VertexTriangleRows::build(mesh),
        }
    }

    pub fn mesh(&self) -> &'a Mesh {
        self.mesh
    }

    /// One normal per vertex, the bits of
    /// `vertex_normals(self.mesh(), weighting)`.
    pub fn normals(&self, weighting: VertexNormalWeighting) -> Vec<[f32; 3]> {
        let mut normals = Vec::new();
        self.normals_into(weighting, &mut normals);
        normals
    }

    /// [`Self::normals`] into caller-owned storage; existing capacity is
    /// reused and every normal is recomputed.
    pub fn normals_into(&self, weighting: VertexNormalWeighting, normals: &mut Vec<[f32; 3]>) {
        let mesh = self.mesh;
        let Some(rows) = &self.rows else {
            *normals = vertex_normals(mesh, weighting);
            return;
        };
        rows.rows()
            .normals_into(mesh.vertices(), mesh.triangles(), weighting, normals);
    }
}

/// Borrowed incidence rows: `offsets[v]..offsets[v + 1]` indexes `incident`,
/// each row in ascending triangle order. Rows may also list triangles with a
/// repeated index (a GPU asset's incidence does); those add nothing.
#[derive(Clone, Copy)]
struct VertexRows<'r> {
    offsets: &'r [u32],
    incident: &'r [u32],
}

/// Vertex normals from incidence rows of raw arrays, with the bits of
/// [`vertex_normals`] for every weighting: what [`PreparedVertexNormals`]
/// computes, for callers that mirror positions and triangles without a
/// [`Mesh`] (GPU assets). Every vertex needs its row in triangle order.
pub fn vertex_normals_of_rows_into(
    vertices: &[[f32; 3]],
    triangles: &[[u32; 3]],
    offsets: &[u32],
    incident: &[u32],
    weighting: VertexNormalWeighting,
    normals: &mut Vec<[f32; 3]>,
) {
    VertexRows { offsets, incident }.normals_into(vertices, triangles, weighting, normals);
}

/// Face normals of raw arrays with the bits of [`face_normals`] (each
/// triangle on its checked path), for callers without a [`Mesh`].
pub fn face_normals_of_into(
    vertices: &[[f32; 3]],
    triangles: &[[u32; 3]],
    normals: &mut Vec<[f32; 3]>,
) {
    let count = triangles.len();
    normals.clear();
    normals.reserve(count);
    let output = &mut normals.spare_capacity_mut()[..count];
    #[cfg(target_arch = "x86_64")]
    if count >= FACE_NORMAL_STREAMING_THRESHOLD {
        face_normals_streaming_into(triangles, output, |triangle| {
            face_normal_checked_of(vertices, triangle).0
        });
        mark_normals_initialized(normals, count);
        return;
    }
    #[cfg(not(target_arch = "wasm32"))]
    if count >= PARALLEL_FACE_NORMAL_THRESHOLD {
        output
            .par_iter_mut()
            .zip(triangles.par_iter())
            .with_min_len(FACE_NORMAL_PARALLEL_MIN_LEN)
            .for_each(|(slot, &triangle)| {
                slot.write(face_normal_checked_of(vertices, triangle).0);
            });
        mark_normals_initialized(normals, count);
        return;
    }
    for (slot, &triangle) in output.iter_mut().zip(triangles) {
        slot.write(face_normal_checked_of(vertices, triangle).0);
    }
    mark_normals_initialized(normals, count);
}

/// [`face_normals_of_into`] with the caller's cache of whether every
/// triangle takes the f32 fast path (as a [`Mesh`] caches it): the first
/// call (`None`) runs the checked kernel and records it; later calls with
/// `Some(true)` run the unchecked fast kernel. The caller clears the cache
/// whenever the positions or triangles change.
///
/// # Safety
///
/// Every index of `triangles` must address `vertices` (the fast kernel reads
/// without bounds checks).
pub unsafe fn face_normals_of_into_cached(
    vertices: &[[f32; 3]],
    triangles: &[[u32; 3]],
    fast_path: &mut Option<bool>,
    normals: &mut Vec<[f32; 3]>,
) {
    // SAFETY: forwarded contract.
    unsafe { face_normals_of_into_cached_overlapped(vertices, triangles, fast_path, normals, || {}) }
}

/// [`face_normals_of_into_cached`] that runs `before` on the calling thread:
/// on the parallel streaming path after the pool's workers were handed the
/// rows (overlapping it with them), otherwise first.
///
/// # Safety
///
/// As [`face_normals_of_into_cached`].
pub unsafe fn face_normals_of_into_cached_overlapped(
    vertices: &[[f32; 3]],
    triangles: &[[u32; 3]],
    fast_path: &mut Option<bool>,
    normals: &mut Vec<[f32; 3]>,
    before: impl FnOnce(),
) {
    let count = triangles.len();
    #[cfg(target_arch = "x86_64")]
    if *fast_path == Some(true) && count >= FACE_NORMAL_STREAMING_THRESHOLD {
        normals.clear();
        normals.reserve(count);
        let output = &mut normals.spare_capacity_mut()[..count];
        face_normals_f32_streaming_overlapped_into(vertices, triangles, output, before);
        mark_normals_initialized(normals, count);
        return;
    }
    before();
    match *fast_path {
        Some(true) => {
            normals.clear();
            normals.reserve(count);
            let output = &mut normals.spare_capacity_mut()[..count];
            #[cfg(not(target_arch = "wasm32"))]
            if count >= PARALLEL_FACE_NORMAL_THRESHOLD {
                let chunk_len = count.div_ceil(FACE_NORMAL_PARALLEL_PARTITIONS);
                output
                    .par_chunks_mut(chunk_len)
                    .zip(triangles.par_chunks(chunk_len))
                    .for_each(|(output, triangles)| {
                        face_normals_f32_fast_into(vertices, triangles, output);
                    });
                mark_normals_initialized(normals, count);
                return;
            }
            face_normals_f32_fast_into(vertices, triangles, output);
            mark_normals_initialized(normals, count);
        }
        Some(false) => face_normals_of_into(vertices, triangles, normals),
        None => {
            normals.clear();
            normals.reserve(count);
            let output = &mut normals.spare_capacity_mut()[..count];
            let all_fast = std::sync::atomic::AtomicBool::new(true);
            let write = |(slot, &triangle): (&mut std::mem::MaybeUninit<[f32; 3]>, &[u32; 3])| {
                let (normal, fast) = face_normal_checked_of(vertices, triangle);
                if !fast {
                    all_fast.store(false, std::sync::atomic::Ordering::Relaxed);
                }
                slot.write(normal);
            };
            #[cfg(not(target_arch = "wasm32"))]
            if count >= PARALLEL_FACE_NORMAL_THRESHOLD {
                output
                    .par_iter_mut()
                    .zip(triangles.par_iter())
                    .with_min_len(FACE_NORMAL_PARALLEL_MIN_LEN)
                    .for_each(write);
            } else {
                output.iter_mut().zip(triangles).for_each(write);
            }
            #[cfg(target_arch = "wasm32")]
            output.iter_mut().zip(triangles).for_each(write);
            mark_normals_initialized(normals, count);
            *fast_path = Some(all_fast.load(std::sync::atomic::Ordering::Relaxed));
        }
    }
}

impl VertexTriangleRows {
    fn rows(&self) -> VertexRows<'_> {
        VertexRows {
            offsets: &self.offsets,
            incident: &self.incident,
        }
    }

    fn build(mesh: &Mesh) -> Option<Self> {
        let vertex_count = mesh.vertex_count();
        let triangles = mesh.triangles();
        u32::try_from(triangles.len().checked_mul(3)?).ok()?;
        let mut offsets = vec![0u32; vertex_count + 1];
        for &[a, b, c] in triangles {
            if a == b || b == c || c == a {
                continue;
            }
            for vertex in [a, b, c] {
                offsets[vertex as usize + 1] += 1;
            }
        }
        for vertex in 0..vertex_count {
            offsets[vertex + 1] += offsets[vertex];
        }
        let mut incident = vec![0u32; offsets[vertex_count] as usize];
        let mut next = offsets[..vertex_count].to_vec();
        for (index, &[a, b, c]) in triangles.iter().enumerate() {
            if a == b || b == c || c == a {
                continue;
            }
            // Triangles are visited in order, so every row is ascending.
            for vertex in [a, b, c] {
                let slot = &mut next[vertex as usize];
                incident[*slot as usize] = index as u32;
                *slot += 1;
            }
        }
        Some(Self { offsets, incident })
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod simd_weight {
    use super::VertexNormalWeighting;
    pub(super) const AREA: u8 = VertexNormalWeighting::Area as u8;
    pub(super) const UNIFORM: u8 = VertexNormalWeighting::Uniform as u8;
    pub(super) const ANGLE: u8 = VertexNormalWeighting::Angle as u8;
}

impl VertexRows<'_> {
    /// All vertices' normals into `normals` (capacity reused).
    fn normals_into(
        self,
        vertices: &[[f32; 3]],
        triangles: &[[u32; 3]],
        weighting: VertexNormalWeighting,
        normals: &mut Vec<[f32; 3]>,
    ) {
        let count = vertices.len();
        normals.clear();
        normals.reserve(count);
        let output = &mut normals.spare_capacity_mut()[..count];

        #[cfg(not(target_arch = "wasm32"))]
        if count >= PREPARED_VERTEX_NORMAL_PARALLEL_THRESHOLD {
            output
                .par_chunks_mut(PREPARED_VERTEX_NORMAL_CHUNK)
                .enumerate()
                .for_each(|(chunk, output)| {
                    self.vertex_normals_into(
                        vertices,
                        triangles,
                        chunk * PREPARED_VERTEX_NORMAL_CHUNK,
                        weighting,
                        output,
                    );
                });
            mark_normals_initialized(normals, count);
            return;
        }

        self.vertex_normals_into(vertices, triangles, 0, weighting, output);
        mark_normals_initialized(normals, count);
    }

    /// Writes the normals of vertices `first..first + output.len()`.
    fn vertex_normals_into(
        self,
        vertices: &[[f32; 3]],
        triangles: &[[u32; 3]],
        first: usize,
        weighting: VertexNormalWeighting,
        output: &mut [std::mem::MaybeUninit<[f32; 3]>],
    ) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if vertices.len() <= (i32::MAX as usize) / 3 && std::arch::is_x86_feature_detected!("avx2")
        {
            // SAFETY: AVX2 support was detected at runtime, and every
            // flattened coordinate index `vertex * 3 + axis` fits i32.
            unsafe {
                match weighting {
                    VertexNormalWeighting::Area =>
                        self.vertex_normals_avx2::<{ simd_weight::AREA }>(vertices, triangles, first, output),
                    VertexNormalWeighting::Uniform =>
                        self.vertex_normals_avx2::<{ simd_weight::UNIFORM }>(vertices, triangles, first, output),
                    VertexNormalWeighting::Angle =>
                        self.vertex_normals_avx2::<{ simd_weight::ANGLE }>(vertices, triangles, first, output),
                }
            }
            return;
        }
        for (index, slot) in output.iter_mut().enumerate() {
            slot.write(self.vertex_normal(vertices, triangles, first + index, weighting));
        }
    }

    /// [`Self::vertex_normal`] for four vertices at a time, one per f64 lane.
    ///
    /// Every lane performs the scalar path's operations in the scalar path's
    /// order: the same correctly rounded f64 subtractions, products, sums,
    /// square roots and divisions (no fused multiply-add), its k-th incident
    /// triangle added at step k. A lane whose row has ended, or whose
    /// triangle fails the collinearity test, adds +0.0, which leaves its sum
    /// unchanged: a sum that starts at +0.0 is never -0.0 under
    /// round-to-nearest. Corner angles call the same `f64::atan2`.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn vertex_normals_avx2<const WEIGHT: u8>(
        self,
        vertices: &[[f32; 3]],
        triangles: &[[u32; 3]],
        first: usize,
        output: &mut [std::mem::MaybeUninit<[f32; 3]>],
    ) {
        // Select once per output chunk so the area and uniform loops do not
        // construct the corner masks and angle intermediates.
        let weighting = match WEIGHT {
            simd_weight::AREA => VertexNormalWeighting::Area,
            simd_weight::UNIFORM => VertexNormalWeighting::Uniform,
            simd_weight::ANGLE => VertexNormalWeighting::Angle,
            _ => unreachable!(),
        };
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;

        #[inline(always)]
        fn length_squared(x: __m256d, y: __m256d, z: __m256d) -> __m256d {
            // SAFETY (all intrinsics here): the caller enabled AVX2.
            unsafe {
                _mm256_add_pd(
                    _mm256_add_pd(_mm256_mul_pd(x, x), _mm256_mul_pd(y, y)),
                    _mm256_mul_pd(z, z),
                )
            }
        }
        #[inline(always)]
        fn cross(a: [__m256d; 3], b: [__m256d; 3]) -> [__m256d; 3] {
            unsafe {
                [
                    _mm256_sub_pd(_mm256_mul_pd(a[1], b[2]), _mm256_mul_pd(b[1], a[2])),
                    _mm256_sub_pd(_mm256_mul_pd(a[2], b[0]), _mm256_mul_pd(b[2], a[0])),
                    _mm256_sub_pd(_mm256_mul_pd(a[0], b[1]), _mm256_mul_pd(b[0], a[1])),
                ]
            }
        }
        #[inline(always)]
        fn sub(a: [__m256d; 3], b: [__m256d; 3]) -> [__m256d; 3] {
            unsafe {
                [
                    _mm256_sub_pd(a[0], b[0]),
                    _mm256_sub_pd(a[1], b[1]),
                    _mm256_sub_pd(a[2], b[2]),
                ]
            }
        }
        #[inline(always)]
        fn select(mask: __m256d, yes: [__m256d; 3], no: [__m256d; 3]) -> [__m256d; 3] {
            unsafe {
                [
                    _mm256_blendv_pd(no[0], yes[0], mask),
                    _mm256_blendv_pd(no[1], yes[1], mask),
                    _mm256_blendv_pd(no[2], yes[2], mask),
                ]
            }
        }

        let limit = _mm256_set1_pd(RELATIVE_COLLINEARITY_LIMIT);
        let zero = _mm256_setzero_pd();
        let infinity = _mm256_set1_pd(f64::INFINITY);
        let groups = output.len() / 4;
        let (grouped, tail) = output.split_at_mut(groups * 4);

        for (group, out) in grouped.chunks_exact_mut(4).enumerate() {
            let vertex = first + group * 4;
            let mut starts = [0usize; 4];
            let mut lengths = [0usize; 4];
            for lane in 0..4 {
                starts[lane] = self.offsets[vertex + lane] as usize;
                lengths[lane] = self.offsets[vertex + lane + 1] as usize - starts[lane];
            }
            let longest = lengths.into_iter().max().unwrap_or(0);
            let mut sum = [zero; 3];
            for step in 0..longest {
                // Lanes past their row's end compute triangle 0 and add +0.0.
                let mut corners = [[0u32; 4]; 3];
                let mut active = [0i64; 4];
                let mut first_corner = [0i64; 4];
                let mut second_corner = [0i64; 4];
                for lane in 0..4 {
                    let triangle = if step < lengths[lane] {
                        active[lane] = -1;
                        triangles[self.incident[starts[lane] + step] as usize]
                    } else {
                        triangles[0]
                    };
                    let own = (vertex + lane) as u32;
                    // The corner that is this lane's vertex (Angle only).
                    second_corner[lane] = -i64::from(triangle[0] != own && triangle[1] == own);
                    first_corner[lane] = -i64::from(triangle[0] != own && triangle[1] != own);
                    for corner in 0..3 {
                        corners[corner][lane] = triangle[corner];
                    }
                }
                let load = |corner: usize| -> [__m256d; 3] {
                    if WEIGHT == simd_weight::ANGLE {
                        let [a, b, c, d] = corners[corner].map(|vertex| vertex as i32 * 3);
                        let index = _mm_setr_epi32(a, b, c, d);
                        let coordinates = vertices.as_ptr().cast::<f32>();
                        // SAFETY: The AVX2 dispatch bounds the flattened index,
                        // and all four corner indices refer to validated vertices.
                        return unsafe {
                            [
                                _mm256_cvtps_pd(_mm_i32gather_ps::<4>(coordinates, index)),
                                _mm256_cvtps_pd(_mm_i32gather_ps::<4>(coordinates.add(1), index)),
                                _mm256_cvtps_pd(_mm_i32gather_ps::<4>(coordinates.add(2), index)),
                            ]
                        };
                    }
                    // Read xyz together at each corner, then transpose four vertices
                    // into coordinate lanes. This also handles the last packed vertex.
                    let [a, b, c, d] = corners[corner].map(|index| vertices[index as usize]);
                    [
                        _mm256_cvtps_pd(_mm_setr_ps(a[0], b[0], c[0], d[0])),
                        _mm256_cvtps_pd(_mm_setr_ps(a[1], b[1], c[1], d[1])),
                        _mm256_cvtps_pd(_mm_setr_ps(a[2], b[2], c[2], d[2])),
                    ]
                };
                let (pa, pb, pc) = (load(0), load(1), load(2));
                let ab = sub(pb, pa);
                let ac = sub(pc, pa);
                let normal = cross(ab, ac);
                let normal_squared = length_squared(normal[0], normal[1], normal[2]);
                let collinear_limit = _mm256_mul_pd(
                    _mm256_mul_pd(
                        length_squared(ab[0], ab[1], ab[2]),
                        length_squared(ac[0], ac[1], ac[2]),
                    ),
                    limit,
                );
                let active = unsafe { _mm256_loadu_pd(active.as_ptr().cast()) };
                let valid = _mm256_and_pd(
                    active,
                    _mm256_cmp_pd::<_CMP_GT_OQ>(normal_squared, collinear_limit),
                );
                let term = match weighting {
                    VertexNormalWeighting::Area => normal,
                    VertexNormalWeighting::Uniform => {
                        let length = _mm256_sqrt_pd(normal_squared);
                        [
                            _mm256_div_pd(normal[0], length),
                            _mm256_div_pd(normal[1], length),
                            _mm256_div_pd(normal[2], length),
                        ]
                    }
                    VertexNormalWeighting::Angle => {
                        let length = _mm256_sqrt_pd(normal_squared);
                        let unit = [
                            _mm256_div_pd(normal[0], length),
                            _mm256_div_pd(normal[1], length),
                            _mm256_div_pd(normal[2], length),
                        ];
                        // Rotate the corners so that this lane's vertex comes
                        // first: (a, b, c), (b, c, a) or (c, a, b).
                        let second = unsafe { _mm256_loadu_pd(second_corner.as_ptr().cast()) };
                        let third = unsafe { _mm256_loadu_pd(first_corner.as_ptr().cast()) };
                        let own = select(third, pc, select(second, pb, pa));
                        let next = select(third, pa, select(second, pc, pb));
                        let last = select(third, pb, select(second, pa, pc));
                        let a = sub(next, own);
                        let b = sub(last, own);
                        let degenerate = _mm256_or_pd(
                            _mm256_cmp_pd::<_CMP_EQ_OQ>(length_squared(a[0], a[1], a[2]), zero),
                            _mm256_cmp_pd::<_CMP_EQ_OQ>(length_squared(b[0], b[1], b[2]), zero),
                        );
                        let sine = cross(a, b);
                        let mut y = [0.0f64; 4];
                        let mut x = [0.0f64; 4];
                        let mut skip = [0.0f64; 4];
                        unsafe {
                            _mm256_storeu_pd(
                                y.as_mut_ptr(),
                                _mm256_sqrt_pd(length_squared(sine[0], sine[1], sine[2])),
                            );
                            _mm256_storeu_pd(
                                x.as_mut_ptr(),
                                _mm256_add_pd(
                                    _mm256_add_pd(
                                        _mm256_mul_pd(a[0], b[0]),
                                        _mm256_mul_pd(a[1], b[1]),
                                    ),
                                    _mm256_mul_pd(a[2], b[2]),
                                ),
                            );
                            _mm256_storeu_pd(
                                skip.as_mut_ptr(),
                                _mm256_or_pd(
                                    degenerate,
                                    _mm256_andnot_pd(
                                        valid,
                                        _mm256_castsi256_pd(_mm256_set1_epi64x(-1)),
                                    ),
                                ),
                            );
                        }
                        let mut weights = [0.0f64; 4];
                        for lane in 0..4 {
                            if skip[lane].to_bits() == 0 {
                                weights[lane] = y[lane].atan2(x[lane]);
                            }
                        }
                        let weight = unsafe { _mm256_loadu_pd(weights.as_ptr()) };
                        [
                            _mm256_mul_pd(unit[0], weight),
                            _mm256_mul_pd(unit[1], weight),
                            _mm256_mul_pd(unit[2], weight),
                        ]
                    }
                };
                for axis in 0..3 {
                    sum[axis] = _mm256_add_pd(sum[axis], _mm256_and_pd(valid, term[axis]));
                }
            }
            let squared = length_squared(sum[0], sum[1], sum[2]);
            let usable = _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_NEQ_OQ>(squared, zero),
                _mm256_cmp_pd::<_CMP_LT_OQ>(squared, infinity),
            );
            let length = _mm256_sqrt_pd(squared);
            let mut axes = [[0.0f32; 4]; 3];
            for axis in 0..3 {
                let value = _mm256_and_pd(usable, _mm256_div_pd(sum[axis], length));
                unsafe { _mm_storeu_ps(axes[axis].as_mut_ptr(), _mm256_cvtpd_ps(value)) };
            }
            for (lane, slot) in out.iter_mut().enumerate() {
                slot.write([axes[0][lane], axes[1][lane], axes[2][lane]]);
            }
        }
        for (index, slot) in tail.iter_mut().enumerate() {
            slot.write(self.vertex_normal(
                vertices,
                triangles,
                first + groups * 4 + index,
                weighting,
            ));
        }
    }

    /// The sum of [`vertex_normals`] for one vertex: the same f64 terms from
    /// the same helpers, added in triangle order, then [`normalized_f32`].
    #[inline]
    fn vertex_normal(
        self,
        vertices: &[[f32; 3]],
        triangles: &[[u32; 3]],
        vertex: usize,
        weighting: VertexNormalWeighting,
    ) -> [f32; 3] {
        let row = &self.incident[self.offsets[vertex] as usize..self.offsets[vertex + 1] as usize];
        let mut sum = DVec3::ZERO;
        match weighting {
            VertexNormalWeighting::Uniform => {
                for &index in row {
                    let triangle = triangles[index as usize];
                    if let Some(unit_normal) = valid_face_unit_normal_of(vertices, triangle) {
                        sum += unit_normal;
                    }
                }
            }
            VertexNormalWeighting::Area => {
                for &index in row {
                    if let Some(cross) = valid_face_cross_of(vertices, triangles[index as usize]) {
                        sum += cross;
                    }
                }
            }
            VertexNormalWeighting::Angle => {
                for &index in row {
                    let triangle = triangles[index as usize];
                    let Some(geometry) = valid_face_geometry_of(vertices, triangle) else {
                        continue;
                    };
                    let [pa, pb, pc] = geometry.positions;
                    let weight = if triangle[0] as usize == vertex {
                        corner_angle(pb - pa, pc - pa)
                    } else if triangle[1] as usize == vertex {
                        corner_angle(pc - pb, pa - pb)
                    } else {
                        corner_angle(pa - pc, pb - pc)
                    };
                    sum += geometry.unit_normal * weight;
                }
            }
        }
        normalized_f32(sum)
    }
}

/// Returns a new mesh with generated vertex normals while preserving positions,
/// indices, tangents, texture coordinates, colors, and triangle materials.
///
/// Existing normals are replaced. No topology validation or repair beyond the
/// normal-generation semantics of [`vertex_normals`] is performed.
pub fn mesh_with_vertex_normals(mesh: &Mesh, weighting: VertexNormalWeighting) -> Result<Mesh> {
    let mut attributes: MeshAttributes = mesh.attributes().clone();
    attributes.normals = Some(vertex_normals(mesh, weighting));
    Mesh::new_with_attributes(
        mesh.vertices().to_vec(),
        mesh.triangles().to_vec(),
        attributes,
        mesh.triangle_materials().map(<[u32]>::to_vec),
    )
}

#[derive(Clone, Copy, Debug, Default)]
struct TriangleIntegrals {
    surface_area: f64,
    centered_signed_volume: f64,
    centered_volume_moment: DVec3,
}

#[derive(Clone, Copy, Debug)]
struct FaceGeometry {
    positions: [DVec3; 3],
    cross: DVec3,
    unit_normal: DVec3,
}

#[derive(Clone, Copy, Debug, Default)]
struct CompensatedSum {
    sum: f64,
    correction: f64,
}

impl CompensatedSum {
    fn add(&mut self, value: f64) {
        let next = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.correction += (self.sum - next) + value;
        } else {
            self.correction += (value - next) + self.sum;
        }
        self.sum = next;
    }

    fn total(self) -> f64 {
        self.sum + self.correction
    }
}

fn triangle_integrals(mesh: &Mesh, reference: DVec3) -> TriangleIntegrals {
    let mut area = CompensatedSum::default();
    let mut volume = CompensatedSum::default();
    let mut moment = [CompensatedSum::default(); 3];

    for &[a, b, c] in mesh.triangles() {
        let pa = vertex_dvec3(mesh, a);
        let pb = vertex_dvec3(mesh, b);
        let pc = vertex_dvec3(mesh, c);
        area.add((pb - pa).cross(pc - pa).length() * 0.5);

        let six_volume = (pa - reference).dot((pb - reference).cross(pc - reference));
        let signed_tetrahedron_volume = six_volume / 6.0;
        volume.add(signed_tetrahedron_volume);
        let tetrahedron_centroid = (reference + pa + pb + pc) * 0.25;
        let contribution = tetrahedron_centroid * signed_tetrahedron_volume;
        moment[0].add(contribution.x);
        moment[1].add(contribution.y);
        moment[2].add(contribution.z);
    }

    TriangleIntegrals {
        surface_area: area.total(),
        centered_signed_volume: volume.total(),
        centered_volume_moment: DVec3::new(moment[0].total(), moment[1].total(), moment[2].total()),
    }
}

fn volume_from_integrals(
    topology: &TopologyReport,
    integrals: TriangleIntegrals,
) -> VolumeProperties {
    let signed_volume = topology.signed_volume;
    let validity = VolumeValidity {
        closed: topology.boundary_edges == 0,
        edge_manifold: topology.non_manifold_edges == 0,
        consistently_oriented: topology.orientation_conflicts == 0,
        non_degenerate: topology.degenerate_triangles == 0,
        nonzero_signed_volume: signed_volume != 0.0,
    };
    let centroid = (validity.is_oriented_volume_defined()
        && integrals.centered_signed_volume != 0.0)
        .then(|| (integrals.centered_volume_moment / integrals.centered_signed_volume).to_array());

    VolumeProperties {
        signed_volume,
        absolute_volume: signed_volume.abs(),
        centroid,
        validity,
    }
}

fn origin_volume_term(mesh: &Mesh, [a, b, c]: [u32; 3]) -> f64 {
    // Cyclically canonicalizing matches topology diagnostics and makes harmless
    // cyclic index rotations bitwise stable.
    let [a, b, c] = if a <= b && a <= c {
        [a, b, c]
    } else if b <= c {
        [b, c, a]
    } else {
        [c, a, b]
    };
    vertex_dvec3(mesh, a).dot(vertex_dvec3(mesh, b).cross(vertex_dvec3(mesh, c))) / 6.0
}

#[inline]
fn origin_volume_term_f32(mesh: &Mesh, [a, b, c]: [u32; 3]) -> f32 {
    let pa = vertex_vec3(mesh, a);
    let pb = vertex_vec3(mesh, b);
    let pc = vertex_vec3(mesh, c);
    pa.dot(pb.cross(pc)) / 6.0
}

#[cfg(not(target_arch = "wasm32"))]
fn origin_volume_terms_f32(mesh: &Mesh, triangles: &[[u32; 3]]) -> f32 {
    let mut volume = 0.0_f32;
    let mut pairs = triangles.chunks_exact(2);
    for pair in &mut pairs {
        let first = pair[0];
        let second = pair[1];
        if first[0] == second[0] && first[2] == second[1] {
            let pa = vertex_vec3(mesh, first[0]);
            let pb = vertex_vec3(mesh, first[1]);
            let pd = vertex_vec3(mesh, first[2]);
            let pc = vertex_vec3(mesh, second[2]);
            volume += pa.dot((pb - pc).cross(pd)) / 6.0;
        } else {
            volume += origin_volume_term_f32(mesh, first);
            volume += origin_volume_term_f32(mesh, second);
        }
    }
    for &triangle in pairs.remainder() {
        volume += origin_volume_term_f32(mesh, triangle);
    }
    volume
}

fn valid_face_geometry(mesh: &Mesh, triangle: [u32; 3]) -> Option<FaceGeometry> {
    valid_face_geometry_of(mesh.vertices(), triangle)
}

fn valid_face_geometry_of(vertices: &[[f32; 3]], [a, b, c]: [u32; 3]) -> Option<FaceGeometry> {
    if a == b || b == c || c == a {
        return None;
    }
    let pa = dvec3_of(vertices, a);
    let pb = dvec3_of(vertices, b);
    let pc = dvec3_of(vertices, c);
    let ab = pb - pa;
    let ac = pc - pa;
    let cross = ab.cross(ac);
    let normal_squared = cross.length_squared();
    let collinear_limit = ab.length_squared() * ac.length_squared() * RELATIVE_COLLINEARITY_LIMIT;
    if normal_squared <= collinear_limit {
        return None;
    }

    Some(FaceGeometry {
        positions: [pa, pb, pc],
        cross,
        unit_normal: cross / normal_squared.sqrt(),
    })
}

#[inline]
fn valid_face_unit_normal(mesh: &Mesh, triangle: [u32; 3]) -> Option<DVec3> {
    valid_face_unit_normal_of(mesh.vertices(), triangle)
}

#[inline]
fn valid_face_unit_normal_of(vertices: &[[f32; 3]], [a, b, c]: [u32; 3]) -> Option<DVec3> {
    if a == b || b == c || c == a {
        return None;
    }
    let pa = dvec3_of(vertices, a);
    let ab = dvec3_of(vertices, b) - pa;
    let ac = dvec3_of(vertices, c) - pa;
    let cross = ab.cross(ac);
    let normal_squared = cross.length_squared();
    let collinear_limit = ab.length_squared() * ac.length_squared() * RELATIVE_COLLINEARITY_LIMIT;
    (normal_squared > collinear_limit).then(|| cross / normal_squared.sqrt())
}

fn valid_face_cross(mesh: &Mesh, triangle: [u32; 3]) -> Option<DVec3> {
    valid_face_cross_of(mesh.vertices(), triangle)
}

fn valid_face_cross_of(vertices: &[[f32; 3]], [a, b, c]: [u32; 3]) -> Option<DVec3> {
    if a == b || b == c || c == a {
        return None;
    }
    let pa = dvec3_of(vertices, a);
    let pb = dvec3_of(vertices, b);
    let pc = dvec3_of(vertices, c);
    let ab = pb - pa;
    let ac = pc - pa;
    let cross = ab.cross(ac);
    let normal_squared = cross.length_squared();
    let collinear_limit = ab.length_squared() * ac.length_squared() * RELATIVE_COLLINEARITY_LIMIT;
    (normal_squared > collinear_limit).then_some(cross)
}

#[inline]
fn valid_face_cross_f32(mesh: &Mesh, [a, b, c]: [u32; 3]) -> Option<Vec3> {
    if a == b || b == c || c == a {
        return None;
    }
    let pa = Vec3::from_array(mesh.vertices()[a as usize]);
    let ab = Vec3::from_array(mesh.vertices()[b as usize]) - pa;
    let ac = Vec3::from_array(mesh.vertices()[c as usize]) - pa;
    let cross = ab.cross(ac);
    if cross.is_finite() && cross != Vec3::ZERO {
        Some(cross)
    } else {
        valid_face_cross_f32_robust_fallback(mesh, [a, b, c])
    }
}

#[cold]
#[inline(never)]
fn valid_face_cross_f32_robust_fallback(mesh: &Mesh, triangle: [u32; 3]) -> Option<Vec3> {
    valid_face_cross(mesh, triangle).map(DVec3::as_vec3)
}

#[inline]
fn face_normal_f32(mesh: &Mesh, [a, b, c]: [u32; 3]) -> [f32; 3] {
    face_normal_f32_checked(mesh, [a, b, c]).0
}

#[inline]
fn face_normal_f32_checked(mesh: &Mesh, triangle: [u32; 3]) -> ([f32; 3], bool) {
    face_normal_checked_of(mesh.vertices(), triangle)
}

/// One face normal with the bits of [`face_normals`]: the f32 path when it
/// passes its collinearity test (`.1 = true`), else the f64 path.
#[inline]
fn face_normal_checked_of(vertices: &[[f32; 3]], [a, b, c]: [u32; 3]) -> ([f32; 3], bool) {
    if a == b || b == c || c == a {
        return ([0.0; 3], false);
    }
    let pa = Vec3::from_array(vertices[a as usize]);
    let ab = Vec3::from_array(vertices[b as usize]) - pa;
    let ac = Vec3::from_array(vertices[c as usize]) - pa;
    let cross = ab.cross(ac);
    let normal_squared = cross.length_squared();
    let edge_product = ab.length_squared() * ac.length_squared();
    if normal_squared.is_finite()
        && normal_squared > edge_product * FACE_NORMAL_F32_COLLINEARITY_LIMIT
    {
        return ((cross * normal_squared.sqrt().recip()).to_array(), true);
    }

    (face_normal_robust_fallback(vertices, [a, b, c]), false)
}

#[inline]
fn face_normal_f32_fast(vertices: &[[f32; 3]], [a, b, c]: [u32; 3]) -> [f32; 3] {
    debug_assert!((a as usize) < vertices.len());
    debug_assert!((b as usize) < vertices.len());
    debug_assert!((c as usize) < vertices.len());
    // SAFETY: `Mesh` constructors and internal checked builders guarantee that
    // every stored triangle index addresses the immutable vertex array.
    let [pa, pb, pc] = unsafe {
        [
            Vec3::from_array(*vertices.get_unchecked(a as usize)),
            Vec3::from_array(*vertices.get_unchecked(b as usize)),
            Vec3::from_array(*vertices.get_unchecked(c as usize)),
        ]
    };
    let ab = pb - pa;
    let ac = pc - pa;
    let cross = ab.cross(ac);
    (cross * cross.length_squared().sqrt().recip()).to_array()
}

#[inline]
fn face_normals_f32_fast_into(
    vertices: &[[f32; 3]],
    triangles: &[[u32; 3]],
    output: &mut [std::mem::MaybeUninit<[f32; 3]>],
) {
    debug_assert_eq!(triangles.len(), output.len());

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if vertices.len() <= (i32::MAX as usize) / 3 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support was detected at runtime. Mesh invariants guarantee
        // that every triangle index addresses `vertices`, and the helper writes
        // exactly one initialized normal for every output slot.
        unsafe { face_normals_f32_fast_avx2(vertices, triangles, output) };
        return;
    }

    face_normals_f32_fast_scalar_into(vertices, triangles, output);
}

#[inline]
fn face_normals_f32_fast_scalar_into(
    vertices: &[[f32; 3]],
    triangles: &[[u32; 3]],
    output: &mut [std::mem::MaybeUninit<[f32; 3]>],
) {
    for (slot, &triangle) in output.iter_mut().zip(triangles) {
        slot.write(face_normal_f32_fast(vertices, triangle));
    }
}

/// The fast face-normal kernel for outputs too large to stay in cache: the
/// same per-triangle arithmetic as [`face_normal_f32_fast`], written with
/// non-temporal stores, so the output is not first read into the cache
/// (a third less memory traffic). Rows go out in 48-byte groups of four,
/// three aligned 16-byte streaming stores each; a scalar head aligns the
/// body and a scalar tail finishes it.
#[cfg(target_arch = "x86_64")]
fn face_normals_f32_streaming_into(
    vertices: &[[f32; 3]],
    triangles: &[[u32; 3]],
    output: &mut [std::mem::MaybeUninit<[f32; 3]>],
) {
    face_normals_f32_streaming_overlapped_into(vertices, triangles, output, || {});
}

/// The streaming fast kernel ([`face_normals_f32_streaming_into`]) with the
/// calling thread taking part: `before` runs on the calling thread right
/// after the pool's workers have been handed the work (the GPU twin submits
/// its resident pass there), then the calling thread claims chunks like a
/// worker. Workers and caller claim fixed chunks of eight-row groups from
/// one counter, so the split adapts to whoever is free, and the caller does
/// not sleep through the pool's run and wait to be woken at its end.
#[cfg(target_arch = "x86_64")]
pub(crate) fn face_normals_f32_streaming_overlapped_into(
    vertices: &[[f32; 3]],
    triangles: &[[u32; 3]],
    output: &mut [std::mem::MaybeUninit<[f32; 3]>],
    before: impl FnOnce(),
) {
    debug_assert_eq!(triangles.len(), output.len());
    let lab = face_lab();
    if lab.kernel == FaceKernel::Pool {
        before();
        face_normals_streaming_into(triangles, output, |triangle| {
            face_normal_f32_fast(vertices, triangle)
        });
        return;
    }
    let vectorized = lab.kernel != FaceKernel::Scalar
        && vertices.len() <= (i32::MAX as usize) / 3
        && std::arch::is_x86_feature_detected!("avx2");
    let address = output.as_ptr() as usize;
    // Rows are 4-byte aligned and 12 bytes long, so one of the first eight
    // rows starts on a 32-byte boundary.
    let head = (0..8)
        .find(|row| (address + 12 * row) % 32 == 0)
        .unwrap_or(0)
        .min(triangles.len());
    let (head_output, rest) = output.split_at_mut(head);
    for (slot, &triangle) in head_output.iter_mut().zip(&triangles[..head]) {
        slot.write(face_normal_f32_fast(vertices, triangle));
    }
    let body = rest.len() / 8 * 8;
    let (body_output, tail_output) = rest.split_at_mut(body);
    for (slot, &triangle) in tail_output.iter_mut().zip(&triangles[head + body..]) {
        slot.write(face_normal_f32_fast(vertices, triangle));
    }
    let body_triangles = &triangles[head..head + body];
    let groups = body / 8;
    let chunk_groups = groups.div_ceil(lab.chunks.max(1)).max(1);
    let chunks = groups.div_ceil(chunk_groups);
    struct Rows(*mut std::mem::MaybeUninit<[f32; 3]>);
    // SAFETY: every chunk index is claimed exactly once (`fetch_add`), and
    // chunks address disjoint rows of the body.
    unsafe impl Sync for Rows {}
    let rows = Rows(body_output.as_mut_ptr());
    let next = std::sync::atomic::AtomicUsize::new(0);
    let work = || {
        let rows = &rows;
        loop {
            let chunk = next.fetch_add(1, Ordering::Relaxed);
            if chunk >= chunks {
                break;
            }
            let begin = chunk * chunk_groups * 8;
            let end = ((chunk + 1) * chunk_groups * 8).min(body);
            // SAFETY: [begin, end) lies in the body and belongs to this
            // claim alone; the body starts 32-byte aligned and `begin` is a
            // multiple of eight rows (96 bytes), so the chunk does too.
            let output =
                unsafe { std::slice::from_raw_parts_mut(rows.0.add(begin), end - begin) };
            let triangles = &body_triangles[begin..end];
            if vectorized {
                // SAFETY: AVX2 was detected and the vertex count fits the
                // gathers' i32 offsets (checked above); `output` holds
                // `triangles.len()` rows, a multiple of eight, 32-byte aligned.
                unsafe { face_normals_stream8_avx2(vertices, triangles, output) };
            } else {
                face_normals_stream4_scalar(vertices, triangles, output);
            }
        }
        // Order the streaming stores before the claim loop reports done.
        // SAFETY: SSE is part of the x86_64 baseline.
        unsafe { std::arch::x86_64::_mm_sfence() };
    };
    rayon::in_place_scope(|scope| {
        let helpers = rayon::current_num_threads().min(chunks);
        for _ in 0..helpers {
            scope.spawn(|_| work());
        }
        before();
        work();
    });
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum FaceKernel {
    /// Gathers and AVX2 lanes when the CPU has AVX2 (the default).
    Vector,
    /// Scalar triangles, caller participating.
    Scalar,
    /// The pool-only scalar kernel of `face_normals_streaming_into`.
    Pool,
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct FaceLab {
    kernel: FaceKernel,
    chunks: usize,
}

/// Screen overrides of the streaming face-normal kernel (same bits on every
/// route): `CRATER_FACE_KERNEL=scalar|pool` and `CRATER_FACE_CHUNKS=N`.
#[cfg(target_arch = "x86_64")]
fn face_lab() -> FaceLab {
    static LAB: std::sync::OnceLock<FaceLab> = std::sync::OnceLock::new();
    *LAB.get_or_init(|| FaceLab {
        kernel: match crate::screen_env::var("CRATER_FACE_KERNEL").as_deref() {
            Some("scalar") => FaceKernel::Scalar,
            Some("pool") => FaceKernel::Pool,
            _ => FaceKernel::Vector,
        },
        chunks: crate::screen_env::var("CRATER_FACE_CHUNKS")
            .and_then(|value| value.parse().ok())
            .unwrap_or(FACE_NORMAL_STREAMING_CHUNKS),
    })
}

/// [`face_normal_f32_fast`] row by row, written in 48-byte groups of four
/// rows with three aligned 16-byte streaming stores. `output` holds
/// `triangles.len()` rows, a multiple of four, and starts 16-byte aligned.
#[cfg(target_arch = "x86_64")]
fn face_normals_stream4_scalar(
    vertices: &[[f32; 3]],
    triangles: &[[u32; 3]],
    output: &mut [std::mem::MaybeUninit<[f32; 3]>],
) {
    use std::arch::x86_64::{_mm_loadu_ps, _mm_stream_ps};
    debug_assert_eq!(triangles.len() % 4, 0);
    debug_assert_eq!(output.len(), triangles.len());
    let destination = output.as_mut_ptr().cast::<f32>();
    for (group, rows) in triangles.chunks_exact(4).enumerate() {
        let normals = [
            face_normal_f32_fast(vertices, rows[0]),
            face_normal_f32_fast(vertices, rows[1]),
            face_normal_f32_fast(vertices, rows[2]),
            face_normal_f32_fast(vertices, rows[3]),
        ];
        let source = normals.as_ptr().cast::<f32>();
        // SAFETY: SSE is part of the x86_64 baseline; the group's 12 floats
        // are in bounds and 16-byte aligned (see above).
        unsafe {
            let target = destination.add(group * 12);
            _mm_stream_ps(target, _mm_loadu_ps(source));
            _mm_stream_ps(target.add(4), _mm_loadu_ps(source.add(4)));
            _mm_stream_ps(target.add(8), _mm_loadu_ps(source.add(8)));
        }
    }
}

/// [`face_normal_f32_fast`] eight triangles at a time in AVX2 lanes: the
/// same operations in the same order (the subtractions, the cross product,
/// `(x² + y²) + z²`, the square root, `1 / sqrt` and three products, each
/// correctly rounded, nothing fused), so the bits are the same. The corners
/// are gathered, and each group's 96 bytes go out with three aligned 32-byte
/// streaming stores. `output` holds `triangles.len()` rows, a multiple of
/// eight, and starts 32-byte aligned.
///
/// # Safety
///
/// The CPU supports AVX2, every index of `triangles` addresses `vertices`,
/// and `3 * vertices.len()` fits in i32.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn face_normals_stream8_avx2(
    vertices: &[[f32; 3]],
    triangles: &[[u32; 3]],
    output: &mut [std::mem::MaybeUninit<[f32; 3]>],
) {
    use std::arch::x86_64::*;
    debug_assert_eq!(triangles.len() % 8, 0);
    debug_assert_eq!(output.len(), triangles.len());
    debug_assert_eq!(output.as_ptr() as usize % 32, 0);
    let base = vertices.as_ptr().cast::<f32>();
    let indices = triangles.as_ptr().cast::<i32>();
    let destination = output.as_mut_ptr().cast::<f32>();
    // The three index rows r0 = a0 b0 c0 a1 b1 c1 a2 b2,
    // r1 = c2 a3 b3 c3 a4 b4 c4 a5 and r2 = b5 c5 a6 b6 c6 a7 b7 c7 are
    // blended so that each corner's lanes hold its eight indices, then put in
    // triangle order.
    let order_a = _mm256_setr_epi32(0, 3, 6, 1, 4, 7, 2, 5);
    let order_b = _mm256_setr_epi32(1, 4, 7, 2, 5, 0, 3, 6);
    let order_c = _mm256_setr_epi32(2, 5, 0, 3, 6, 1, 4, 7);
    // The rows of output floats 0..8, 8..16 and 16..24.
    let rows_0 = _mm256_setr_epi32(0, 0, 0, 1, 1, 1, 2, 2);
    let rows_1 = _mm256_setr_epi32(2, 3, 3, 3, 4, 4, 4, 5);
    let rows_2 = _mm256_setr_epi32(5, 5, 6, 6, 6, 7, 7, 7);
    for group in 0..triangles.len() / 8 {
        // SAFETY: the group's 24 indices and 24 output floats are in bounds;
        // every gathered offset is `3 * vertex + axis` of a valid vertex and
        // fits i32 (the caller's contract); the stores are 32-byte aligned.
        unsafe {
            let t = indices.add(group * 24);
            let r0 = _mm256_loadu_si256(t.cast::<__m256i>());
            let r1 = _mm256_loadu_si256(t.add(8).cast::<__m256i>());
            let r2 = _mm256_loadu_si256(t.add(16).cast::<__m256i>());
            let a = _mm256_blend_epi32::<0x24>(_mm256_blend_epi32::<0x92>(r0, r1), r2);
            let b = _mm256_blend_epi32::<0x49>(_mm256_blend_epi32::<0x24>(r0, r1), r2);
            let c = _mm256_blend_epi32::<0x92>(_mm256_blend_epi32::<0x49>(r0, r1), r2);
            let a = _mm256_permutevar8x32_epi32(a, order_a);
            let b = _mm256_permutevar8x32_epi32(b, order_b);
            let c = _mm256_permutevar8x32_epi32(c, order_c);
            let ia = _mm256_add_epi32(a, _mm256_add_epi32(a, a));
            let ib = _mm256_add_epi32(b, _mm256_add_epi32(b, b));
            let ic = _mm256_add_epi32(c, _mm256_add_epi32(c, c));
            let ax = _mm256_i32gather_ps::<4>(base, ia);
            let ay = _mm256_i32gather_ps::<4>(base.add(1), ia);
            let az = _mm256_i32gather_ps::<4>(base.add(2), ia);
            let bx = _mm256_i32gather_ps::<4>(base, ib);
            let by = _mm256_i32gather_ps::<4>(base.add(1), ib);
            let bz = _mm256_i32gather_ps::<4>(base.add(2), ib);
            let cx = _mm256_i32gather_ps::<4>(base, ic);
            let cy = _mm256_i32gather_ps::<4>(base.add(1), ic);
            let cz = _mm256_i32gather_ps::<4>(base.add(2), ic);
            let abx = _mm256_sub_ps(bx, ax);
            let aby = _mm256_sub_ps(by, ay);
            let abz = _mm256_sub_ps(bz, az);
            let acx = _mm256_sub_ps(cx, ax);
            let acy = _mm256_sub_ps(cy, ay);
            let acz = _mm256_sub_ps(cz, az);
            let nx = _mm256_sub_ps(_mm256_mul_ps(aby, acz), _mm256_mul_ps(abz, acy));
            let ny = _mm256_sub_ps(_mm256_mul_ps(abz, acx), _mm256_mul_ps(abx, acz));
            let nz = _mm256_sub_ps(_mm256_mul_ps(abx, acy), _mm256_mul_ps(aby, acx));
            let length_squared = _mm256_add_ps(
                _mm256_add_ps(_mm256_mul_ps(nx, nx), _mm256_mul_ps(ny, ny)),
                _mm256_mul_ps(nz, nz),
            );
            let inverse = _mm256_div_ps(_mm256_set1_ps(1.0), _mm256_sqrt_ps(length_squared));
            let nx = _mm256_mul_ps(nx, inverse);
            let ny = _mm256_mul_ps(ny, inverse);
            let nz = _mm256_mul_ps(nz, inverse);
            // Output float f is row f / 3, axis f % 3: the x lanes sit at
            // f % 3 == 0, the y lanes at 1 and the z lanes at 2.
            let spread = |rows: __m256i| {
                (
                    _mm256_permutevar8x32_ps(nx, rows),
                    _mm256_permutevar8x32_ps(ny, rows),
                    _mm256_permutevar8x32_ps(nz, rows),
                )
            };
            let (x, y, z) = spread(rows_0);
            let out0 = _mm256_blend_ps::<0x24>(_mm256_blend_ps::<0x92>(x, y), z);
            let (x, y, z) = spread(rows_1);
            let out1 = _mm256_blend_ps::<0x49>(_mm256_blend_ps::<0x24>(x, y), z);
            let (x, y, z) = spread(rows_2);
            let out2 = _mm256_blend_ps::<0x92>(_mm256_blend_ps::<0x49>(x, y), z);
            let target = destination.add(group * 24);
            _mm256_stream_ps(target, out0);
            _mm256_stream_ps(target.add(8), out1);
            _mm256_stream_ps(target.add(16), out2);
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn face_normals_streaming_into(
    triangles: &[[u32; 3]],
    output: &mut [std::mem::MaybeUninit<[f32; 3]>],
    normal: impl Fn([u32; 3]) -> [f32; 3] + Sync,
) {
    debug_assert_eq!(triangles.len(), output.len());
    let address = output.as_ptr() as usize;
    // Rows are 4-byte aligned and 12 bytes long, so one of the first four
    // rows starts on a 16-byte boundary.
    let head = (0..4)
        .find(|row| (address + 12 * row) % 16 == 0)
        .unwrap_or(0)
        .min(triangles.len());
    let (head_output, rest) = output.split_at_mut(head);
    for (slot, &triangle) in head_output.iter_mut().zip(&triangles[..head]) {
        slot.write(normal(triangle));
    }
    let body = rest.len() / 4 * 4;
    let (body_output, tail_output) = rest.split_at_mut(body);
    for (slot, &triangle) in tail_output.iter_mut().zip(&triangles[head + body..]) {
        slot.write(normal(triangle));
    }
    let chunk = (body / 4).div_ceil(FACE_NORMAL_STREAMING_PARTITIONS).max(1) * 4;
    body_output
        .par_chunks_mut(chunk)
        .zip(triangles[head..head + body].par_chunks(chunk))
        .for_each(|(output, triangles)| {
            use std::arch::x86_64::{_mm_loadu_ps, _mm_sfence, _mm_stream_ps};
            let destination = output.as_mut_ptr().cast::<f32>();
            for (group, rows) in triangles.chunks_exact(4).enumerate() {
                let normals = [
                    normal(rows[0]),
                    normal(rows[1]),
                    normal(rows[2]),
                    normal(rows[3]),
                ];
                let source = normals.as_ptr().cast::<f32>();
                // SAFETY: SSE is part of the x86_64 baseline. `output` holds
                // exactly `triangles.len()` rows, a multiple of four, and
                // starts 16-byte aligned (chunks are whole 48-byte groups
                // after the aligned head), so each group's three stores are
                // aligned and in bounds; together they initialize its four rows.
                unsafe {
                    let target = destination.add(group * 12);
                    _mm_stream_ps(target, _mm_loadu_ps(source));
                    _mm_stream_ps(target.add(4), _mm_loadu_ps(source.add(4)));
                    _mm_stream_ps(target.add(8), _mm_loadu_ps(source.add(8)));
                }
            }
            // Order the streaming stores before the task reports completion.
            // SAFETY: SSE is part of the x86_64 baseline.
            unsafe { _mm_sfence() };
        });
}

#[cfg(not(target_arch = "wasm32"))]
fn face_normals_f32_packed_into(
    geometry: &PackedTriangleGeometry,
    vertices: &[[f32; 3]],
    triangles: &[[u32; 3]],
    output: &mut [std::mem::MaybeUninit<[f32; 3]>],
) {
    let vectorized = geometry.batches.len() * 8;
    let (vectorized_output, tail_output) = output.split_at_mut(vectorized);

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        for (output, batch) in vectorized_output.chunks_exact_mut(8).zip(&geometry.batches) {
            // SAFETY: AVX2 support was checked once before dispatch and every
            // chunk exposes exactly eight output rows.
            unsafe { face_normal_packed_batch_avx2(batch, output) };
        }
    } else {
        for (output, batch) in vectorized_output.chunks_exact_mut(8).zip(&geometry.batches) {
            face_normal_packed_batch_scalar(batch, output);
        }
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    for (output, batch) in vectorized_output.chunks_exact_mut(8).zip(&geometry.batches) {
        face_normal_packed_batch_scalar(batch, output);
    }

    face_normals_f32_fast_scalar_into(vertices, &triangles[vectorized..], tail_output);
}

#[cfg(not(target_arch = "wasm32"))]
fn face_normal_packed_batch_scalar(
    batch: &[[[f32; 8]; 3]; 3],
    output: &mut [std::mem::MaybeUninit<[f32; 3]>],
) {
    for (lane, slot) in output.iter_mut().enumerate() {
        let pa = Vec3::new(batch[0][0][lane], batch[0][1][lane], batch[0][2][lane]);
        let pb = Vec3::new(batch[1][0][lane], batch[1][1][lane], batch[1][2][lane]);
        let pc = Vec3::new(batch[2][0][lane], batch[2][1][lane], batch[2][2][lane]);
        let cross = (pb - pa).cross(pc - pa);
        slot.write((cross * cross.length_squared().sqrt().recip()).to_array());
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn face_normal_packed_batch_avx2(
    batch: &[[[f32; 8]; 3]; 3],
    output: &mut [std::mem::MaybeUninit<[f32; 3]>],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let ax = unsafe { _mm256_loadu_ps(batch[0][0].as_ptr()) };
    let ay = unsafe { _mm256_loadu_ps(batch[0][1].as_ptr()) };
    let az = unsafe { _mm256_loadu_ps(batch[0][2].as_ptr()) };
    let bx = unsafe { _mm256_loadu_ps(batch[1][0].as_ptr()) };
    let by = unsafe { _mm256_loadu_ps(batch[1][1].as_ptr()) };
    let bz = unsafe { _mm256_loadu_ps(batch[1][2].as_ptr()) };
    let cx = unsafe { _mm256_loadu_ps(batch[2][0].as_ptr()) };
    let cy = unsafe { _mm256_loadu_ps(batch[2][1].as_ptr()) };
    let cz = unsafe { _mm256_loadu_ps(batch[2][2].as_ptr()) };
    let abx = _mm256_sub_ps(bx, ax);
    let aby = _mm256_sub_ps(by, ay);
    let abz = _mm256_sub_ps(bz, az);
    let acx = _mm256_sub_ps(cx, ax);
    let acy = _mm256_sub_ps(cy, ay);
    let acz = _mm256_sub_ps(cz, az);
    let nx = _mm256_sub_ps(_mm256_mul_ps(aby, acz), _mm256_mul_ps(abz, acy));
    let ny = _mm256_sub_ps(_mm256_mul_ps(abz, acx), _mm256_mul_ps(abx, acz));
    let nz = _mm256_sub_ps(_mm256_mul_ps(abx, acy), _mm256_mul_ps(aby, acx));
    let length_squared = _mm256_add_ps(
        _mm256_add_ps(_mm256_mul_ps(nx, nx), _mm256_mul_ps(ny, ny)),
        _mm256_mul_ps(nz, nz),
    );
    let inverse_length = _mm256_div_ps(_mm256_set1_ps(1.0), _mm256_sqrt_ps(length_squared));
    let nx = _mm256_mul_ps(nx, inverse_length);
    let ny = _mm256_mul_ps(ny, inverse_length);
    let nz = _mm256_mul_ps(nz, inverse_length);

    let mut x0 = _mm256_castps256_ps128(nx);
    let mut y0 = _mm256_castps256_ps128(ny);
    let mut z0 = _mm256_castps256_ps128(nz);
    let mut w0 = _mm_setzero_ps();
    _MM_TRANSPOSE4_PS(&mut x0, &mut y0, &mut z0, &mut w0);
    let mut x1 = _mm256_extractf128_ps::<1>(nx);
    let mut y1 = _mm256_extractf128_ps::<1>(ny);
    let mut z1 = _mm256_extractf128_ps::<1>(nz);
    let mut w1 = _mm_setzero_ps();
    _MM_TRANSPOSE4_PS(&mut x1, &mut y1, &mut z1, &mut w1);

    let destination = output.as_mut_ptr().cast::<f32>();
    unsafe {
        _mm_storeu_ps(destination, x0);
        _mm_storeu_ps(destination.add(3), y0);
        _mm_storeu_ps(destination.add(6), z0);
        _mm_storeu_ps(destination.add(9), w0);
        _mm_storeu_ps(destination.add(12), x1);
        _mm_storeu_ps(destination.add(15), y1);
        _mm_storeu_ps(destination.add(18), z1);
        _mm_maskstore_ps(destination.add(21), _mm_setr_epi32(-1, -1, -1, 0), w1);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn face_normals_f32_fast_avx2(
    vertices: &[[f32; 3]],
    triangles: &[[u32; 3]],
    output: &mut [std::mem::MaybeUninit<[f32; 3]>],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let base = vertices.as_ptr().cast::<f32>();
    let vectorized = triangles.len() / 8 * 8;
    for begin in (0..vectorized).step_by(8) {
        let lanes = &triangles[begin..begin + 8];
        let gather_indices = |corner: usize| {
            _mm256_mullo_epi32(
                _mm256_setr_epi32(
                    lanes[0][corner] as i32,
                    lanes[1][corner] as i32,
                    lanes[2][corner] as i32,
                    lanes[3][corner] as i32,
                    lanes[4][corner] as i32,
                    lanes[5][corner] as i32,
                    lanes[6][corner] as i32,
                    lanes[7][corner] as i32,
                ),
                _mm256_set1_epi32(3),
            )
        };
        let ia = gather_indices(0);
        let ib = gather_indices(1);
        let ic = gather_indices(2);

        // SAFETY: every gathered flattened index is `vertex * 3 + axis`; the
        // dispatch guard prevents signed offset overflow and Mesh validates all
        // vertex indices before constructing its immutable triangle storage.
        let (ax, ay, az, bx, by, bz, cx, cy, cz) = unsafe {
            (
                _mm256_i32gather_ps(base, ia, 4),
                _mm256_i32gather_ps(base.add(1), ia, 4),
                _mm256_i32gather_ps(base.add(2), ia, 4),
                _mm256_i32gather_ps(base, ib, 4),
                _mm256_i32gather_ps(base.add(1), ib, 4),
                _mm256_i32gather_ps(base.add(2), ib, 4),
                _mm256_i32gather_ps(base, ic, 4),
                _mm256_i32gather_ps(base.add(1), ic, 4),
                _mm256_i32gather_ps(base.add(2), ic, 4),
            )
        };

        let abx = _mm256_sub_ps(bx, ax);
        let aby = _mm256_sub_ps(by, ay);
        let abz = _mm256_sub_ps(bz, az);
        let acx = _mm256_sub_ps(cx, ax);
        let acy = _mm256_sub_ps(cy, ay);
        let acz = _mm256_sub_ps(cz, az);
        let nx = _mm256_sub_ps(_mm256_mul_ps(aby, acz), _mm256_mul_ps(abz, acy));
        let ny = _mm256_sub_ps(_mm256_mul_ps(abz, acx), _mm256_mul_ps(abx, acz));
        let nz = _mm256_sub_ps(_mm256_mul_ps(abx, acy), _mm256_mul_ps(aby, acx));
        let length_squared = _mm256_add_ps(
            _mm256_add_ps(_mm256_mul_ps(nx, nx), _mm256_mul_ps(ny, ny)),
            _mm256_mul_ps(nz, nz),
        );
        let inverse_length = _mm256_div_ps(_mm256_set1_ps(1.0), _mm256_sqrt_ps(length_squared));
        let nx = _mm256_mul_ps(nx, inverse_length);
        let ny = _mm256_mul_ps(ny, inverse_length);
        let nz = _mm256_mul_ps(nz, inverse_length);

        let mut x0 = _mm256_castps256_ps128(nx);
        let mut y0 = _mm256_castps256_ps128(ny);
        let mut z0 = _mm256_castps256_ps128(nz);
        let mut w0 = _mm_setzero_ps();
        _MM_TRANSPOSE4_PS(&mut x0, &mut y0, &mut z0, &mut w0);
        let mut x1 = _mm256_extractf128_ps::<1>(nx);
        let mut y1 = _mm256_extractf128_ps::<1>(ny);
        let mut z1 = _mm256_extractf128_ps::<1>(nz);
        let mut w1 = _mm_setzero_ps();
        _MM_TRANSPOSE4_PS(&mut x1, &mut y1, &mut z1, &mut w1);

        // The output is a tightly packed array of `[f32; 3]`. Each full store's
        // fourth lane is overwritten by the following row. The final row uses
        // a mask so the group never writes beyond its 24-float span.
        let destination = unsafe { output.as_mut_ptr().add(begin).cast::<f32>() };
        unsafe {
            _mm_storeu_ps(destination, x0);
            _mm_storeu_ps(destination.add(3), y0);
            _mm_storeu_ps(destination.add(6), z0);
            _mm_storeu_ps(destination.add(9), w0);
            _mm_storeu_ps(destination.add(12), x1);
            _mm_storeu_ps(destination.add(15), y1);
            _mm_storeu_ps(destination.add(18), z1);
            _mm_maskstore_ps(destination.add(21), _mm_setr_epi32(-1, -1, -1, 0), w1);
        }
    }

    for (slot, &triangle) in output[vectorized..]
        .iter_mut()
        .zip(&triangles[vectorized..])
    {
        slot.write(face_normal_f32_fast(vertices, triangle));
    }
}

#[cold]
#[inline(never)]
fn face_normal_robust_fallback(vertices: &[[f32; 3]], triangle: [u32; 3]) -> [f32; 3] {
    valid_face_geometry_of(vertices, triangle)
        .map_or(DVec3::ZERO, |geometry| geometry.unit_normal)
        .as_vec3()
        .to_array()
}

fn normalized_f32(value: DVec3) -> [f32; 3] {
    let length_squared = value.length_squared();
    if length_squared == 0.0 || !length_squared.is_finite() {
        [0.0; 3]
    } else {
        (value / length_squared.sqrt()).as_vec3().to_array()
    }
}

#[inline]
fn normalized_vec3_checked(value: Vec3) -> Option<[f32; 3]> {
    if value == Vec3::ZERO {
        return Some([0.0; 3]);
    }
    let length_squared = value.length_squared();
    (value.is_finite() && length_squared != 0.0 && length_squared.is_finite())
        .then(|| (value * length_squared.sqrt().recip()).to_array())
}

fn corner_angle(a: DVec3, b: DVec3) -> f64 {
    if a.length_squared() == 0.0 || b.length_squared() == 0.0 {
        0.0
    } else {
        a.cross(b).length().atan2(a.dot(b))
    }
}

fn add_symmetric_outer_product(matrix: &mut [[f64; 3]; 3], value: DVec3, scale: f64) {
    let xx = value.x * value.x * scale;
    let xy = value.x * value.y * scale;
    let xz = value.x * value.z * scale;
    let yy = value.y * value.y * scale;
    let yz = value.y * value.z * scale;
    let zz = value.z * value.z * scale;
    matrix[0][0] += xx;
    matrix[0][1] += xy;
    matrix[0][2] += xz;
    matrix[1][0] += xy;
    matrix[1][1] += yy;
    matrix[1][2] += yz;
    matrix[2][0] += xz;
    matrix[2][1] += yz;
    matrix[2][2] += zz;
}

fn edge_key(a: u32, b: u32) -> u64 {
    let low = a.min(b);
    let high = a.max(b);
    (u64::from(low) << u32::BITS) | u64::from(high)
}

fn vertex_dvec3(mesh: &Mesh, index: u32) -> DVec3 {
    dvec3_of(mesh.vertices(), index)
}

#[inline]
fn dvec3_of(vertices: &[[f32; 3]], index: u32) -> DVec3 {
    DVec3::from_array(vertices[index as usize].map(f64::from))
}

#[inline(always)]
fn vertex_vec3(mesh: &Mesh, index: u32) -> Vec3 {
    debug_assert!((index as usize) < mesh.vertex_count());
    // SAFETY: every public Mesh constructor validates all triangle indices,
    // internal builders preserve that invariant, and Mesh data is immutable.
    Vec3::from_array(unsafe { *mesh.vertices().get_unchecked(index as usize) })
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn packed_medium_face_normals_recompute_exact_bits_and_cover_the_tail() {
        let triangle_count = PARALLEL_FACE_NORMAL_THRESHOLD + 1;
        let mesh = Mesh::new(
            vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0]],
            vec![[0, 1, 2]; triangle_count],
        )
        .unwrap();

        let first = face_normals(&mesh);
        assert_eq!(mesh.face_normals_fast_path(), Some(true));
        assert_eq!(
            mesh.packed_triangle_geometry().batches.len(),
            triangle_count / 8
        );

        let second = face_normals(&mesh);
        assert_eq!(normal_bits(&second), normal_bits(&first));
        assert_eq!(second.len(), triangle_count);
        assert_eq!(second.last(), Some(&[0.0, 0.0, 1.0]));
    }

    #[test]
    fn packed_triangle_geometry_budget_includes_huge_but_excludes_giant() {
        assert!(packed_triangle_geometry_allowed(523_264));
        assert!(!packed_triangle_geometry_allowed(2_651_904));

        let batch_bytes = std::mem::size_of::<[[[f32; 8]; 3]; 3]>();
        let boundary_triangles = PACKED_TRIANGLE_GEOMETRY_MAX_BYTES / batch_bytes * 8;
        assert!(packed_triangle_geometry_allowed(boundary_triangles));
        assert!(!packed_triangle_geometry_allowed(boundary_triangles + 8));
    }

    #[test]
    fn paired_volume_reuse_matches_individual_terms_and_keeps_fallbacks() {
        let mesh = Mesh::new(
            vec![
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, -1.0, 0.0],
                [-1.0, 0.0, 0.0],
            ],
            vec![[0, 1, 2], [0, 2, 3], [1, 4, 2], [3, 2, 4], [4, 3, 1]],
        )
        .unwrap();
        let expected = mesh
            .triangles()
            .iter()
            .copied()
            .map(|triangle| origin_volume_term_f32(&mesh, triangle))
            .sum::<f32>();
        let actual = origin_volume_terms_f32(&mesh, mesh.triangles());

        assert!((actual - expected).abs() <= 4.0 * f32::EPSILON);
    }

    #[test]
    fn paired_area_reuse_matches_individual_terms_and_keeps_fallbacks() {
        let mesh = Mesh::new(
            vec![
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, -1.0, 0.0],
                [-1.0, 0.0, 0.0],
            ],
            vec![[0, 1, 2], [0, 2, 3], [1, 4, 2], [3, 2, 4], [4, 3, 1]],
        )
        .unwrap();
        let expected = mesh
            .triangles()
            .iter()
            .copied()
            .map(|triangle| triangle_area_f32(&mesh, triangle))
            .sum::<f32>();
        let actual = triangle_areas_f32(&mesh, mesh.triangles());

        assert!((actual - expected).abs() <= 4.0 * f32::EPSILON);
    }

    #[test]
    fn structured_runs_cover_odd_aligned_pairs_and_residual_triangles() {
        let vertices = (0..40)
            .map(|index| {
                let value = index as f32;
                [value * 0.13, (value * 0.37).sin(), (value * 0.19).cos()]
            })
            .collect::<Vec<_>>();
        let mut triangles = vec![[31, 32, 33]];
        for index in 1..=10 {
            triangles.push([index, index + 1, index + 20]);
            triangles.push([index, index + 20, index + 19]);
        }
        triangles.push([34, 35, 36]);
        let mesh = Mesh::new(vertices, triangles).unwrap();
        let runs = StructuredTriangleRuns::new(mesh.vertices(), mesh.triangles()).unwrap();

        assert!(matches!(
            runs.spans.as_slice(),
            [
                StructuredTriangleSpan::Triangles { start: 0, count: 1 },
                StructuredTriangleSpan::PairRun { pair_count: 10, .. },
                StructuredTriangleSpan::Triangles {
                    start: 21,
                    count: 1
                }
            ]
        ));

        for measurement in [
            PackedMeasurement::SurfaceArea,
            PackedMeasurement::SignedVolume,
        ] {
            let expected = mesh
                .triangles()
                .iter()
                .copied()
                .map(|triangle| match measurement {
                    PackedMeasurement::SurfaceArea => triangle_area_f32(&mesh, triangle),
                    PackedMeasurement::SignedVolume => origin_volume_term_f32(&mesh, triangle),
                })
                .sum::<f32>();
            let actual =
                compensated_total(structured_measurement_partials(&mesh, &runs, measurement));
            let tolerance = f64::from(expected.abs().max(1.0) * 16.0 * f32::EPSILON);
            assert!((actual - f64::from(expected)).abs() <= tolerance);
        }
    }

    #[test]
    fn structured_runs_reject_unstructured_triangle_soup() {
        let triangles = (0..128_u32)
            .map(|index| [index, index + 1, index + 2])
            .collect::<Vec<_>>();
        let vertices = vec![[0.0; 3]; 130];
        assert!(StructuredTriangleRuns::new(&vertices, &triangles).is_none());
    }

    #[test]
    fn vertex_partition_normals_match_serial_bits_for_pathological_soup() {
        let mut vertices = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        for index in 0..120 {
            let angle = index as f32 * std::f32::consts::TAU / 120.0;
            vertices.push([0.5, angle.cos(), angle.sin()]);
        }
        vertices.extend([
            [3.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [3.0, 1.0, 0.0],
            [9.0, 9.0, 9.0],
        ]);

        let mut triangles = Vec::with_capacity(4_097);
        for index in 0..4_097_u32 {
            let ring = 2 + index % 120;
            let next = 2 + (index.wrapping_mul(37).wrapping_add(11)) % 120;
            triangles.push(match index % 7 {
                0 | 1 => [0, 1, ring],
                2 => [1, 0, ring],
                3 => [ring, ring, next],
                4 => [ring, next, 122 + index % 3],
                5 => [next, ring, 124],
                _ => [122, 123, 124],
            });
        }
        let mesh = Mesh::new(vertices, triangles).unwrap();

        for weighting in [
            VertexNormalWeighting::Uniform,
            VertexNormalWeighting::Area,
            VertexNormalWeighting::Angle,
        ] {
            let expected = normal_bits(&vertex_normals(&mesh, weighting));
            for thread_count in [1, 2, 7, 32] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(thread_count)
                    .build()
                    .unwrap();
                let actual = pool.install(|| match weighting {
                    VertexNormalWeighting::Area => parallel_area_weighted_vertex_normals(&mesh),
                    VertexNormalWeighting::Uniform | VertexNormalWeighting::Angle => {
                        parallel_vertex_normals(&mesh, weighting)
                    }
                });
                assert_eq!(normal_bits(&actual), expected);
            }
        }
    }

    #[test]
    fn prepared_area_routes_are_shared_and_do_not_cache_normal_results() {
        let mesh = Mesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0, 1, 2]; PARALLEL_AREA_VERTEX_NORMAL_THRESHOLD],
        )
        .unwrap();
        prepare_vertex_normals_area(&mesh);
        let (prepared, _) = prepared_area_triangle_routes(&mesh);
        let prepared_address = std::ptr::from_ref(prepared);

        let shared = mesh.clone();
        let normals = vertex_normals_area_f32(&shared);
        let (reused, _) = prepared_area_triangle_routes(&shared);

        assert_eq!(std::ptr::from_ref(reused), prepared_address);
        assert_eq!(normals, vec![[0.0, 0.0, 1.0]; 3]);
        assert_eq!(normals, vertex_normals_area_f32(&mesh));
    }

    fn normal_bits(normals: &[[f32; 3]]) -> Vec<[u32; 3]> {
        normals
            .iter()
            .map(|normal| normal.map(f32::to_bits))
            .collect()
    }

    /// The caller-participating streaming kernel at every 4-byte output
    /// alignment (its scalar head before the first 32-byte-aligned row), with
    /// empty and partial bodies and tails, from inside a pool's workers: the
    /// rows equal `face_normal_f32_fast` bit for bit and nothing outside the
    /// output slice is written.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn streaming_kernel_covers_every_alignment_and_nested_calls() {
        use std::mem::MaybeUninit;
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let vertices: Vec<[f32; 3]> = (0..1000)
            .map(|_| std::array::from_fn(|_| (next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5))
            .collect();
        let triangles: Vec<[u32; 3]> = (0..4099)
            .map(|_| std::array::from_fn(|_| (next() % 1000) as u32))
            .collect();
        let expected: Vec<[u32; 3]> = triangles
            .iter()
            .map(|&triangle| face_normal_f32_fast(&vertices, triangle).map(f32::to_bits))
            .collect();
        let sentinel = [f32::from_bits(0x7fa5_a5a5); 3];
        let check = |count: usize, offset: usize| {
            let mut buffer = vec![MaybeUninit::new(sentinel); offset + count + 9];
            let mut before = 0;
            face_normals_f32_streaming_overlapped_into(
                &vertices,
                &triangles[..count],
                &mut buffer[offset..offset + count],
                || before += 1,
            );
            assert_eq!(before, 1);
            for (row, slot) in buffer.iter().enumerate() {
                // SAFETY: every row was initialized with the sentinel or by
                // the kernel.
                let bits = unsafe { slot.assume_init() }.map(f32::to_bits);
                if (offset..offset + count).contains(&row) {
                    assert_eq!(bits, expected[row - offset], "{count} rows at {offset}, row {row}");
                } else {
                    assert_eq!(bits, sentinel.map(f32::to_bits), "{count} rows at {offset}, row {row}");
                }
            }
        };
        for count in [0, 1, 7, 8, 9, 15, 16, 17, 25, 100, 4099] {
            for offset in 0..8 {
                check(count, offset);
            }
        }
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        pool.install(|| (0..8).into_par_iter().for_each(|offset| check(4099, offset)));
    }
}
