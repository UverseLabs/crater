//! Deterministic discrete differential geometry for indexed triangle soups.
//!
//! The implementation uses a cotangent Laplace--Beltrami operator, angle
//! defects, and either mixed Voronoi or barycentric dual areas. It does not
//! weld, orient, delete, or otherwise repair the input. Every per-vertex
//! result carries enough local topology diagnostics to distinguish a valid
//! interior estimate from a boundary sample whose raw cotangent vector also
//! contains a conormal term, or from a value computed on malformed soup
//! geometry.

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
use rayon::prelude::*;

use glam::DVec3;
use thiserror::Error;

use crate::Mesh;

/// A triangle is numerically degenerate when `(2 * area)^2 / longest_edge^4`
/// is at most this value. The dimensionless ratio is invariant under uniform
/// scale and cyclic rotation of the triangle's indices.
const RELATIVE_AREA_SQUARED_LIMIT: f64 = 1.0e-12;
/// Below this fraction of the total incident angle, the direction of an
/// angle-weighted normal is dominated by cancellation and is not sign-usable.
const RELATIVE_NORMAL_CANCELLATION_LIMIT: f64 = 64.0 * f64::EPSILON;
const PARALLEL_FACE_THRESHOLD: usize = 4_096;
#[cfg(not(target_arch = "wasm32"))]
const PARALLEL_DEFECT_VERTEX_THRESHOLD: usize = 4_096;
const PARALLEL_SORT_THRESHOLD: usize = 32_768;
const PARALLEL_DIRECTION_THRESHOLD: usize = 4_096;
const DEFAULT_DIRECTION_WORKSPACE_BYTES: usize = 512 * 1024 * 1024;

/// Representation failures detected before or during compact incidence
/// construction.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum CurvatureError {
    #[error("vertex count {count} exceeds the {maximum}-vertex u32 source-index capacity")]
    TooManyVertices { count: usize, maximum: usize },
    #[error("source vertex {vertex} has no valid interior-manifold angle defect")]
    InvalidInteriorAngleDefect { vertex: u32 },
    #[error("vertex-offset count overflows usize for {vertex_count} vertices")]
    VertexOffsetCountOverflow { vertex_count: usize },
    #[error("three triangle incidences per triangle overflow usize for {triangle_count} triangles")]
    TriangleIncidenceCountOverflow { triangle_count: usize },
    #[error("two endpoint incidences per edge event overflow usize for {edge_event_count} events")]
    EdgeEndpointCountOverflow { edge_event_count: usize },
    #[error("{incidence} count overflow at source vertex {vertex}")]
    VertexIncidenceCountOverflow {
        vertex: u32,
        incidence: &'static str,
    },
    #[error("{collection} compact offset overflow after source vertex {vertex}")]
    CompactOffsetOverflow {
        collection: &'static str,
        vertex: usize,
    },
    #[error("source vertex index {index} cannot be represented as u32")]
    SourceVertexIndexOverflow { index: usize },
    #[error(
        "{collection} allocation for {count} elements of {element_size} bytes exceeds the {maximum_bytes}-byte addressable Vec capacity"
    )]
    AllocationByteSizeOverflow {
        collection: &'static str,
        count: usize,
        element_size: usize,
        maximum_bytes: usize,
    },
}

pub type CurvatureResult<T> = std::result::Result<T, CurvatureError>;

/// Failures specific to principal-direction fitting and its bounded
/// neighborhood traversal.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum PrincipalCurvatureDirectionError {
    #[error(transparent)]
    Curvature(#[from] CurvatureError),
    #[error("principal-direction neighborhood depth must be at least one ring")]
    ZeroNeighborhoodDepth,
    #[error("principal-direction neighborhood vertex limit must be non-zero")]
    ZeroNeighborhoodVertexLimit,
    #[error(
        "principal-direction neighborhood at source vertex {source_vertex} requires {required} vertices, exceeding the configured limit of {maximum}"
    )]
    NeighborhoodVertexLimitExceeded {
        source_vertex: u32,
        required: usize,
        maximum: usize,
    },
    #[error("principal-direction workspace byte count overflow")]
    WorkspaceByteCountOverflow,
    #[error(
        "principal-direction workspace requires at most {required_bytes} bytes, exceeding the configured {maximum_bytes}-byte limit"
    )]
    WorkspaceLimitExceeded {
        required_bytes: usize,
        maximum_bytes: usize,
    },
    #[error("principal-direction neighborhood allocation failed at source vertex {source_vertex}")]
    NeighborhoodAllocationFailed { source_vertex: u32 },
}

pub type PrincipalCurvatureDirectionResult<T> =
    std::result::Result<T, PrincipalCurvatureDirectionError>;

/// Dual-area construction used to turn integrated curvature into density.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CurvatureAreaWeighting {
    /// Meyer et al.'s mixed Voronoi area, with the standard obtuse-triangle
    /// fallback. This is generally the more accurate differential estimate.
    #[default]
    MixedVoronoi,
    /// One third of every incident triangle's area.
    Barycentric,
}

/// Controls parallel work while preserving deterministic output order.
///
/// Determinism is within one target and runtime. Native and wasm math-library
/// implementations can differ in their final floating-point bits, so this API
/// does not promise cross-target bitwise identity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CurvatureExecution {
    /// Parallelizes sufficiently large workloads when target threads are enabled.
    #[default]
    Auto,
    /// Uses deterministic single-threaded collection and sorting.
    Sequential,
    /// Requests deterministic parallel collection and sorting. This is
    /// equivalent to [`Self::Sequential`] on wasm without `wasm-threads`.
    Parallel,
}

/// Curvature analysis settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CurvatureOptions {
    pub area_weighting: CurvatureAreaWeighting,
    pub execution: CurvatureExecution,
    /// Absolute principal-curvature threshold used only for feature labels.
    /// Quantities are never snapped to zero. Negative and non-finite values
    /// are treated as zero.
    pub flat_curvature_threshold: f64,
}

impl Default for CurvatureOptions {
    fn default() -> Self {
        Self {
            area_weighting: CurvatureAreaWeighting::MixedVoronoi,
            execution: CurvatureExecution::Auto,
            flat_curvature_threshold: 1.0e-9,
        }
    }
}

/// Settings for deterministic principal-curvature direction fitting.
///
/// The scalar curvature settings remain independent and API-compatible. The
/// direction pass walks the source-index adjacency graph through exactly
/// `neighborhood_rings` edge rings (or until the component is exhausted), and
/// never welds spatially coincident vertices. `max_neighborhood_vertices`
/// bounds both work and scratch growth for every source vertex.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrincipalCurvatureDirectionOptions {
    pub curvature: CurvatureOptions,
    pub neighborhood_rings: usize,
    pub max_neighborhood_vertices: usize,
    /// A vertex is reported as umbilic when
    /// `abs(k1 - k0) <= tolerance * max(abs(k0), abs(k1))`. Exactly flat
    /// vertices are always umbilic. Negative and non-finite values are treated
    /// as zero.
    pub umbilic_relative_tolerance: f64,
    /// Conservative upper bound for direction-output and traversal scratch.
    /// The already-bounded scalar curvature result is not counted twice.
    pub max_workspace_bytes: usize,
}

impl Default for PrincipalCurvatureDirectionOptions {
    fn default() -> Self {
        Self {
            curvature: CurvatureOptions::default(),
            neighborhood_rings: 1,
            max_neighborhood_vertices: 4_096,
            umbilic_relative_tolerance: 1.0e-6,
            max_workspace_bytes: DEFAULT_DIRECTION_WORKSPACE_BYTES,
        }
    }
}

/// Local indexed topology around a source vertex.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VertexCurvatureTopology {
    Unreferenced,
    InteriorManifold,
    BoundaryManifold,
    NonManifold,
}

/// Reasons a numerical value can or cannot be interpreted as curvature.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VertexCurvatureValidity {
    pub referenced: bool,
    pub positive_dual_area: bool,
    /// Whether the angle-weighted incident normal has a finite, stable
    /// direction after accounting for cancellation.
    pub usable_normal: bool,
    pub incident_triangles: usize,
    pub contributing_triangles: usize,
    pub neighbor_vertices: usize,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
    pub orientation_conflict_edges: usize,
    pub degenerate_triangles: usize,
    /// Number of edge-connected incident triangle fans. A manifold vertex has
    /// exactly one; two sheets touching only at a vertex have two.
    pub incident_fans: usize,
    /// `H^2 - K` was negative and was clamped to zero before deriving the two
    /// real-valued principal estimates.
    pub principal_discriminant_clamped: bool,
}

impl VertexCurvatureValidity {
    pub fn topology(self) -> VertexCurvatureTopology {
        if !self.referenced {
            return VertexCurvatureTopology::Unreferenced;
        }
        if self.non_manifold_edges != 0
            || self.incident_fans != 1
            || !matches!(self.boundary_edges, 0 | 2)
        {
            return VertexCurvatureTopology::NonManifold;
        }
        if self.boundary_edges == 0 {
            VertexCurvatureTopology::InteriorManifold
        } else {
            VertexCurvatureTopology::BoundaryManifold
        }
    }

    /// Whether angle and cotangent quantities have a valid local manifold
    /// interpretation. Orientation is deliberately not required for intrinsic
    /// angle defect.
    pub fn intrinsic_estimate_defined(self) -> bool {
        self.positive_dual_area
            && self.degenerate_triangles == 0
            && matches!(
                self.topology(),
                VertexCurvatureTopology::InteriorManifold
                    | VertexCurvatureTopology::BoundaryManifold
            )
    }

    /// Whether a normal-oriented sign is locally meaningful.
    pub fn signed_estimate_defined(self) -> bool {
        self.mean_curvature_estimate_defined()
            && self.usable_normal
            && self.orientation_conflict_edges == 0
    }

    /// Whether the cotangent vector has the conventional interior surface
    /// mean-curvature interpretation. Boundary vertices are excluded because
    /// their raw variational vector also contains a boundary conormal term.
    pub fn mean_curvature_estimate_defined(self) -> bool {
        self.intrinsic_estimate_defined()
            && self.topology() == VertexCurvatureTopology::InteriorManifold
    }

    /// Whether both principal curvatures have the conventional interior
    /// two-manifold interpretation.
    pub fn principal_estimate_defined(self) -> bool {
        self.signed_estimate_defined()
    }
}

/// Qualitative label derived from the two principal estimates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CurvatureFeatureKind {
    #[default]
    Unclassified,
    Flat,
    ConvexElliptic,
    ConcaveElliptic,
    Saddle,
    Ridge,
    Valley,
}

/// Differential quantities for one source vertex.
#[derive(Clone, Debug, PartialEq)]
pub struct VertexCurvature {
    pub source_vertex: u32,
    /// Angle-weighted oriented normal, or zero when no stable direction exists.
    pub normal: [f64; 3],
    pub dual_area: f64,
    pub incident_angle_sum: f64,
    /// Raw orientation-independent `-0.5 * Laplace(position)` cotangent vector.
    /// At a valid interior vertex this is the discrete mean-curvature-normal
    /// vector. At a boundary vertex it additionally contains the variational
    /// boundary conormal and must not be interpreted as surface mean curvature.
    pub cotangent_laplace_vector: [f64; 3],
    /// Conventional surface mean-curvature magnitude at a valid interior
    /// manifold vertex. Boundary and invalid vertices return `None`.
    pub mean_curvature_magnitude: Option<f64>,
    /// Signed surface mean curvature at a valid oriented interior manifold
    /// vertex. Reversing a consistently oriented component reverses this value
    /// while preserving its magnitude. Boundary and invalid vertices return
    /// `None`.
    pub signed_mean_curvature: Option<f64>,
    /// Interior angle-defect Gaussian curvature. Boundary and invalid vertices
    /// return `None` instead of silently applying the wrong `2*pi` baseline.
    pub gaussian_curvature: Option<f64>,
    /// The boundary `pi - angle_sum` defect divided by dual area. This includes
    /// boundary geodesic curvature and is intentionally not named Gaussian.
    pub boundary_geodesic_defect_density: Option<f64>,
    /// `[minimum, maximum]` signed principal estimates for valid interior
    /// vertices. A negative discrete discriminant is clamped and reported in
    /// [`Self::validity`].
    pub principal_curvatures: Option<[f64; 2]>,
    /// Root-mean-square principal curvature at a valid interior vertex.
    pub curvedness: Option<f64>,
    /// Dimensionless principal-curvature shape index. Exactly flat vertices and
    /// vertices without principal estimates return `None` because the index is
    /// undefined at zero curvedness.
    pub shape_index: Option<f64>,
    pub feature: CurvatureFeatureKind,
    pub validity: VertexCurvatureValidity,
}

/// Compact source-index provenance shared by all per-vertex results.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CurvatureProvenance {
    triangle_offsets: Vec<usize>,
    incident_triangles: Vec<usize>,
    neighbor_offsets: Vec<usize>,
    neighbor_vertices: Vec<u32>,
}

impl CurvatureProvenance {
    pub fn incident_triangles(&self, vertex: u32) -> Option<&[usize]> {
        range_for(&self.triangle_offsets, vertex as usize)
            .map(|range| &self.incident_triangles[range])
    }

    pub fn neighbor_vertices(&self, vertex: u32) -> Option<&[u32]> {
        range_for(&self.neighbor_offsets, vertex as usize)
            .map(|range| &self.neighbor_vertices[range])
    }

    pub fn incident_triangle_entries(&self) -> usize {
        self.incident_triangles.len()
    }

    pub fn neighbor_entries(&self) -> usize {
        self.neighbor_vertices.len()
    }
}

/// Aggregate validity counts for a completed analysis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CurvatureSummary {
    pub vertex_count: usize,
    pub referenced_vertices: usize,
    pub unreferenced_vertices: usize,
    pub interior_manifold_vertices: usize,
    pub boundary_manifold_vertices: usize,
    pub non_manifold_vertices: usize,
    pub vertices_with_orientation_conflicts: usize,
    pub vertices_with_degenerate_triangles: usize,
    pub vertices_with_principal_estimates: usize,
}

/// Per-vertex curvature, compact provenance, and topology summary.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshCurvature {
    pub vertices: Vec<VertexCurvature>,
    pub provenance: CurvatureProvenance,
    pub summary: CurvatureSummary,
}

impl MeshCurvature {
    pub fn vertex(&self, source_vertex: u32) -> Option<&VertexCurvature> {
        self.vertices.get(source_vertex as usize)
    }
}

/// Whether a source vertex has a unique, numerically supported pair of
/// principal directions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PrincipalCurvatureDirectionStatus {
    #[default]
    Unclassified,
    Valid,
    Unreferenced,
    Boundary,
    NonManifold,
    DegenerateIncidentTriangle,
    OrientationConflict,
    UnusableNormal,
    UndefinedPrincipalCurvature,
    /// `k0` and `k1` are defined, but the shape operator has no unique
    /// eigenbasis at the configured tolerance.
    Umbilic,
    InsufficientNeighborhood,
    IllConditionedFit,
}

/// Principal values and their deterministic tangent frame at one source
/// vertex.
///
/// `k0 <= k1` and, whenever present, are bit-identical to the corresponding
/// entries in [`VertexCurvature::principal_curvatures`]. `d0` belongs to `k0`,
/// `d1` belongs to `k1`, both are tangent to `normal`, and
/// `cross(d0, d1)` points along `normal`. Direction signs are otherwise
/// geometrically arbitrary, so a deterministic lexicographic sign convention
/// is used.
#[derive(Clone, Debug, PartialEq)]
pub struct VertexPrincipalCurvatureDirections {
    pub source_vertex: u32,
    pub k0: Option<f64>,
    pub k1: Option<f64>,
    pub d0: Option<[f64; 3]>,
    pub d1: Option<[f64; 3]>,
    pub normal: [f64; 3],
    pub status: PrincipalCurvatureDirectionStatus,
    pub requested_rings: usize,
    /// Number of non-empty graph rings actually reached.
    pub reached_rings: usize,
    /// Unique source neighbors in all reached rings.
    pub neighborhood_vertices: usize,
    /// Neighbors with a stable, compatible normal used by the fit.
    pub fitted_samples: usize,
    /// Smallest divided by largest elimination pivot. Values near zero denote
    /// an ill-conditioned normal-variation fit.
    pub fit_condition_ratio: Option<f64>,
}

impl VertexPrincipalCurvatureDirections {
    pub fn directions_defined(&self) -> bool {
        self.status == PrincipalCurvatureDirectionStatus::Valid
            && self.d0.is_some()
            && self.d1.is_some()
    }
}

/// Aggregate direction-fit outcomes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrincipalCurvatureDirectionSummary {
    pub vertex_count: usize,
    pub valid_vertices: usize,
    pub umbilic_vertices: usize,
    pub boundary_vertices: usize,
    pub non_manifold_vertices: usize,
    pub invalid_vertices: usize,
    pub maximum_neighborhood_vertices: usize,
}

/// Scalar curvature plus a source-index-aligned principal direction frame.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshPrincipalCurvatureDirections {
    pub curvature: MeshCurvature,
    pub vertices: Vec<VertexPrincipalCurvatureDirections>,
    pub summary: PrincipalCurvatureDirectionSummary,
}

impl MeshPrincipalCurvatureDirections {
    pub fn vertex(&self, source_vertex: u32) -> Option<&VertexPrincipalCurvatureDirections> {
        self.vertices.get(source_vertex as usize)
    }
}

#[derive(Clone, Copy, Debug)]
struct AnalysisLayout {
    vertex_offset_count: usize,
    triangle_incidence_count: usize,
    edge_endpoint_count: usize,
}

fn checked_analysis_layout(
    vertex_count: usize,
    triangle_count: usize,
) -> CurvatureResult<AnalysisLayout> {
    let maximum = (u32::MAX as usize).saturating_add(1);
    if vertex_count > maximum {
        return Err(CurvatureError::TooManyVertices {
            count: vertex_count,
            maximum,
        });
    }
    let vertex_offset_count = vertex_count
        .checked_add(1)
        .ok_or(CurvatureError::VertexOffsetCountOverflow { vertex_count })?;
    let triangle_incidence_count = triangle_count
        .checked_mul(3)
        .ok_or(CurvatureError::TriangleIncidenceCountOverflow { triangle_count })?;
    let edge_endpoint_count = triangle_incidence_count.checked_mul(2).ok_or(
        CurvatureError::EdgeEndpointCountOverflow {
            edge_event_count: triangle_incidence_count,
        },
    )?;
    checked_allocation::<FaceData>("face data", triangle_count)?;
    checked_allocation::<EdgeEvent>("edge events", triangle_incidence_count)?;
    checked_allocation::<(u32, usize)>("incident-triangle events", triangle_incidence_count)?;
    checked_allocation::<usize>("incident triangles", triangle_incidence_count)?;
    checked_allocation::<(u32, u32)>("neighbor events", edge_endpoint_count)?;
    checked_allocation::<(u32, usize, usize)>("fan connections", edge_endpoint_count)?;
    checked_allocation::<u32>("neighbor vertices", edge_endpoint_count)?;
    checked_allocation::<usize>("vertex offsets", vertex_offset_count)?;
    checked_allocation::<f64>("vertex scalar accumulators", vertex_count)?;
    checked_allocation::<DVec3>("vertex vector accumulators", vertex_count)?;
    checked_allocation::<usize>("vertex incidence counts", vertex_count)?;
    checked_allocation::<VertexCurvature>("vertex curvature results", vertex_count)?;
    Ok(AnalysisLayout {
        vertex_offset_count,
        triangle_incidence_count,
        edge_endpoint_count,
    })
}

fn checked_allocation<T>(collection: &'static str, count: usize) -> CurvatureResult<()> {
    let element_size = std::mem::size_of::<T>();
    let maximum_bytes = isize::MAX as usize;
    if element_size != 0 && count > maximum_bytes / element_size {
        return Err(CurvatureError::AllocationByteSizeOverflow {
            collection,
            count,
            element_size,
            maximum_bytes,
        });
    }
    Ok(())
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn validate_curvature_layout_for_test(
    vertex_count: usize,
    triangle_count: usize,
) -> CurvatureResult<()> {
    checked_analysis_layout(vertex_count, triangle_count).map(|_| ())
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn curvature_face_data_element_size_for_test() -> usize {
    std::mem::size_of::<FaceData>()
}

/// Reusable source-index incidence for a narrow interior Gaussian angle-defect
/// query. Preparation validates every vertex through the full topology-audited
/// analysis but retains no curvature values. Each call to [`Self::sample`]
/// recomputes every corner angle and materializes a fresh result vector.
/// Open, non-manifold, disconnected-fan, degenerate, and unreferenced vertices
/// remain supported by [`analyze_curvature`] instead of being silently assigned
/// an invalid `2π` interior baseline here.
pub struct PreparedInteriorAngleDefects<'a> {
    mesh: &'a Mesh,
    offsets: Vec<usize>,
    corner_atan2_inputs: Vec<(f64, f64)>,
}

impl<'a> PreparedInteriorAngleDefects<'a> {
    pub fn new(mesh: &'a Mesh) -> CurvatureResult<Self> {
        let layout = checked_analysis_layout(mesh.vertex_count(), mesh.triangle_count())?;
        checked_allocation::<(f64, f64)>(
            "interior angle-defect corner angle inputs",
            layout.triangle_incidence_count,
        )?;
        let validation = analyze_curvature(mesh, CurvatureOptions::default())?;
        if let Some(vertex) = validation
            .vertices
            .iter()
            .find(|vertex| vertex.gaussian_curvature.is_none())
        {
            return Err(CurvatureError::InvalidInteriorAngleDefect {
                vertex: vertex.source_vertex,
            });
        }

        let mut offsets = vec![0_usize; layout.vertex_offset_count];
        for triangle in mesh.triangles() {
            for &vertex in triangle {
                offsets[vertex as usize + 1] += 1;
            }
        }
        for vertex in 0..mesh.vertex_count() {
            offsets[vertex + 1] += offsets[vertex];
        }
        let mut cursor = offsets[..mesh.vertex_count()].to_vec();
        let mut corner_atan2_inputs = vec![(0.0, 0.0); layout.triangle_incidence_count];
        let positions = mesh
            .vertices()
            .iter()
            .map(|&point| DVec3::from_array(point.map(f64::from)))
            .collect::<Vec<_>>();
        for triangle in mesh.triangles() {
            for (corner, &vertex) in triangle.iter().enumerate() {
                let destination = &mut cursor[vertex as usize];
                let origin = positions[vertex as usize];
                let first = positions[triangle[(corner + 1) % 3] as usize] - origin;
                let second = positions[triangle[(corner + 2) % 3] as usize] - origin;
                corner_atan2_inputs[*destination] =
                    (first.cross(second).length(), first.dot(second));
                *destination += 1;
            }
        }
        Ok(Self {
            mesh,
            offsets,
            corner_atan2_inputs,
        })
    }

    pub fn sample(&self) -> Vec<f64> {
        let defect = |source_vertex: usize| {
            let mut angle_sum = 0.0_f64;
            for &(cross_length, dot_product) in &self.corner_atan2_inputs
                [self.offsets[source_vertex]..self.offsets[source_vertex + 1]]
            {
                angle_sum += cross_length.atan2(dot_product);
            }
            std::f64::consts::TAU - angle_sum
        };
        let count = self.mesh.vertex_count();
        #[cfg(not(target_arch = "wasm32"))]
        if count >= PARALLEL_DEFECT_VERTEX_THRESHOLD {
            return (0..count).into_par_iter().with_min_len(16).map(defect).collect();
        }
        (0..count).map(defect).collect()
    }
}

/// Analyzes one immutable mesh without modifying geometry or topology.
///
/// The call fails before traversal when compact source indices, incidence
/// counts, or planned vector byte capacities cannot be represented.
pub fn analyze_curvature(mesh: &Mesh, options: CurvatureOptions) -> CurvatureResult<MeshCurvature> {
    let layout = checked_analysis_layout(mesh.vertex_count(), mesh.triangle_count())?;
    let parallel_faces = parallel_requested(
        options.execution,
        mesh.triangle_count(),
        PARALLEL_FACE_THRESHOLD,
    );
    let faces = collect_faces(mesh, options.area_weighting, parallel_faces);
    let mut edges = collect_edges(mesh, &faces, parallel_faces);
    sort_edges(&mut edges, options.execution);

    let vertex_count = mesh.vertex_count();
    let mut areas = vec![0.0_f64; vertex_count];
    let mut angle_sums = vec![0.0_f64; vertex_count];
    let mut normal_sums = vec![DVec3::ZERO; vertex_count];
    let mut laplace_numerators = vec![DVec3::ZERO; vertex_count];
    let mut contributing_faces = vec![0_usize; vertex_count];
    let mut degenerate_faces = vec![0_usize; vertex_count];
    let mut boundary_edges = vec![0_usize; vertex_count];
    let mut non_manifold_edges = vec![0_usize; vertex_count];
    let mut orientation_conflicts = vec![0_usize; vertex_count];

    let mut incident_events = Vec::with_capacity(layout.triangle_incidence_count);
    for (triangle_index, (&triangle, face)) in mesh.triangles().iter().zip(&faces).enumerate() {
        let mut unique = triangle;
        unique.sort_unstable();
        let mut previous_vertex = None;
        for vertex in unique {
            if previous_vertex == Some(vertex) {
                continue;
            }
            previous_vertex = Some(vertex);
            incident_events.push((vertex, triangle_index));
            if !face.valid {
                increment_vertex_incidence(&mut degenerate_faces, vertex, "degenerate triangle")?;
            }
        }

        if !face.valid {
            continue;
        }
        for (corner, &source_vertex) in triangle.iter().enumerate() {
            let vertex = source_vertex as usize;
            areas[vertex] += face.dual_areas[corner];
            angle_sums[vertex] += face.angles[corner];
            normal_sums[vertex] += face.unit_normal * face.angles[corner];
            increment_vertex_incidence(
                &mut contributing_faces,
                source_vertex,
                "contributing triangle",
            )?;
        }
    }
    // Faces were visited in source order and each distinct corner was emitted
    // once, so the incident face IDs are already increasing within each row.
    let (triangle_offsets, incident_triangles) = compact_ordered_rows(
        layout.vertex_offset_count, &incident_events, "incident triangle", "incident-triangle",
    )?;

    let mut neighbor_events = Vec::with_capacity(layout.edge_endpoint_count);
    let mut fan_connections = Vec::with_capacity(layout.edge_endpoint_count);
    let mut offset = 0;
    while offset < edges.len() {
        let key = edges[offset].key;
        let mut end = offset + 1;
        while end < edges.len() && edges[end].key == key {
            end += 1;
        }
        let low = (key >> u32::BITS) as u32;
        let high = key as u32;
        let uses = &edges[offset..end];

        if low != high {
            neighbor_events.push((low, high));
            neighbor_events.push((high, low));
        }

        match uses.len() {
            1 => {
                mark_edge_vertices(&mut boundary_edges, low, high, "boundary edge")?;
            }
            2 if i16::from(uses[0].direction) + i16::from(uses[1].direction) != 0 => {
                mark_edge_vertices(
                    &mut orientation_conflicts,
                    low,
                    high,
                    "orientation-conflict edge",
                )?;
            }
            2 => {}
            _ => {
                mark_edge_vertices(&mut non_manifold_edges, low, high, "non-manifold edge")?;
            }
        }

        if low != high {
            let cotangent_weight = uses
                .iter()
                .map(|event| event.opposite_cotangent)
                .sum::<f64>();
            if cotangent_weight.is_finite() && cotangent_weight != 0.0 {
                let low_position = vertex(mesh, low);
                let high_position = vertex(mesh, high);
                laplace_numerators[low as usize] +=
                    (high_position - low_position) * cotangent_weight;
                laplace_numerators[high as usize] +=
                    (low_position - high_position) * cotangent_weight;
            }
        }

        let mut previous_triangle = None;
        let mut first_triangle = None;
        for event in uses {
            if previous_triangle == Some(event.triangle) {
                continue;
            }
            previous_triangle = Some(event.triangle);
            if let Some(first) = first_triangle {
                fan_connections.push((low, first, event.triangle));
                if high != low {
                    fan_connections.push((high, first, event.triangle));
                }
            } else {
                first_triangle = Some(event.triangle);
            }
        }
        offset = end;
    }

    // Each unique (low, high) edge emitted both endpoints in key order.
    // Smaller neighbors arrive before larger neighbors, each in ascending order.
    let (neighbor_offsets, neighbor_vertices) =
        compact_ordered_rows(layout.vertex_offset_count, &neighbor_events, "neighbor vertex", "neighbor")?;
    // Only the connected component count is public. Union has the same effect
    // in any order, and repeated face connections already in one set do nothing.
    fan_connections.sort_unstable_by_key(|&(vertex, _, _)| vertex);
    let incident_fans = count_incident_fans(
        vertex_count,
        &triangle_offsets,
        &incident_triangles,
        &fan_connections,
    );

    let threshold = if options.flat_curvature_threshold.is_finite() {
        options.flat_curvature_threshold.max(0.0)
    } else {
        0.0
    };
    let mut vertices = Vec::with_capacity(vertex_count);
    for index in 0..vertex_count {
        let incident_count = triangle_offsets[index + 1] - triangle_offsets[index];
        let neighbor_count = neighbor_offsets[index + 1] - neighbor_offsets[index];
        let usable_normal = normal_direction_is_usable(normal_sums[index], angle_sums[index]);
        let mut validity = VertexCurvatureValidity {
            referenced: incident_count != 0,
            positive_dual_area: areas[index] > 0.0 && areas[index].is_finite(),
            usable_normal,
            incident_triangles: incident_count,
            contributing_triangles: contributing_faces[index],
            neighbor_vertices: neighbor_count,
            boundary_edges: boundary_edges[index],
            non_manifold_edges: non_manifold_edges[index],
            orientation_conflict_edges: orientation_conflicts[index],
            degenerate_triangles: degenerate_faces[index],
            incident_fans: incident_fans[index],
            principal_discriminant_clamped: false,
        };

        let normal = if usable_normal {
            normalize_or_zero(normal_sums[index])
        } else {
            DVec3::ZERO
        };
        let mean_normal = if validity.positive_dual_area {
            -laplace_numerators[index] / (4.0 * areas[index])
        } else {
            DVec3::ZERO
        };
        let mean_magnitude = validity
            .mean_curvature_estimate_defined()
            .then(|| mean_normal.length());
        let signed_mean = validity
            .signed_estimate_defined()
            .then(|| mean_normal.dot(normal));
        let topology = validity.topology();
        let gaussian = (validity.intrinsic_estimate_defined()
            && topology == VertexCurvatureTopology::InteriorManifold)
            .then(|| (std::f64::consts::TAU - angle_sums[index]) / areas[index]);
        let boundary_defect = (validity.intrinsic_estimate_defined()
            && topology == VertexCurvatureTopology::BoundaryManifold)
            .then(|| (std::f64::consts::PI - angle_sums[index]) / areas[index]);

        let mut principal = None;
        if validity.principal_estimate_defined()
            && let (Some(mean), Some(gaussian)) = (signed_mean, gaussian)
        {
            let discriminant = mean.mul_add(mean, -gaussian);
            validity.principal_discriminant_clamped = discriminant < 0.0;
            let root = discriminant.max(0.0).sqrt();
            principal = Some([mean - root, mean + root]);
        }
        let curvedness = principal
            .map(|[minimum, maximum]| ((minimum * minimum + maximum * maximum) * 0.5).sqrt());
        let shape_index = principal
            .zip(curvedness)
            .and_then(|([minimum, maximum], curvedness)| {
                (curvedness > 0.0).then(|| {
                    std::f64::consts::FRAC_2_PI * (maximum + minimum).atan2(maximum - minimum)
                })
            });
        let feature = principal.map_or(CurvatureFeatureKind::Unclassified, |principal| {
            classify_feature(principal, threshold)
        });

        let source_vertex = u32::try_from(index)
            .map_err(|_| CurvatureError::SourceVertexIndexOverflow { index })?;
        vertices.push(VertexCurvature {
            source_vertex,
            normal: normal.to_array(),
            dual_area: areas[index],
            incident_angle_sum: angle_sums[index],
            cotangent_laplace_vector: mean_normal.to_array(),
            mean_curvature_magnitude: mean_magnitude,
            signed_mean_curvature: signed_mean,
            gaussian_curvature: gaussian,
            boundary_geodesic_defect_density: boundary_defect,
            principal_curvatures: principal,
            curvedness,
            shape_index,
            feature,
            validity,
        });
    }

    let summary = summarize(&vertices);
    Ok(MeshCurvature {
        vertices,
        provenance: CurvatureProvenance {
            triangle_offsets,
            incident_triangles,
            neighbor_offsets,
            neighbor_vertices,
        },
        summary,
    })
}

/// Analyzes a batch in input order. Parallel execution is deterministic: Rayon
/// indexed collection preserves batch order and each mesh reduction uses
/// canonical triangle/edge ordering. Layout errors are checked in input order
/// before parallel work begins.
pub fn analyze_curvature_batch(
    meshes: &[Mesh],
    options: CurvatureOptions,
) -> CurvatureResult<Vec<MeshCurvature>> {
    checked_allocation::<MeshCurvature>("batch curvature results", meshes.len())?;
    for mesh in meshes {
        checked_analysis_layout(mesh.vertex_count(), mesh.triangle_count())?;
    }

    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if options.execution != CurvatureExecution::Sequential && meshes.len() > 1 {
        return meshes
            .par_iter()
            .map(|mesh| analyze_curvature(mesh, options))
            .collect::<CurvatureResult<Vec<_>>>();
    }

    meshes
        .iter()
        .map(|mesh| analyze_curvature(mesh, options))
        .collect::<CurvatureResult<Vec<_>>>()
}

/// Computes scalar curvature and deterministic principal directions without
/// changing the source mesh.
///
/// Directions are fitted from normal variation over a bounded topological
/// k-ring. The fit is scale-normalized, does not cross disconnected duplicate
/// vertices, and is rejected at boundaries, non-manifold vertices, umbilics,
/// and numerically unsupported neighborhoods. Native parallel execution
/// preserves source order and bitwise output.
pub fn analyze_principal_curvature_directions(
    mesh: &Mesh,
    options: PrincipalCurvatureDirectionOptions,
) -> PrincipalCurvatureDirectionResult<MeshPrincipalCurvatureDirections> {
    validate_direction_options(options)?;
    let direction_parallel = parallel_requested(
        options.curvature.execution,
        mesh.vertex_count(),
        PARALLEL_DIRECTION_THRESHOLD,
    );
    validate_direction_workspace(mesh.vertex_count(), options, direction_parallel)?;

    let curvature = analyze_curvature(mesh, options.curvature)?;
    let vertices = collect_direction_frames(mesh, &curvature, options, direction_parallel, false)?;
    let summary = summarize_direction_frames(&vertices);
    Ok(MeshPrincipalCurvatureDirections {
        curvature,
        vertices,
        summary,
    })
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn analyze_principal_curvature_directions_reference_for_test(
    mesh: &Mesh,
    options: PrincipalCurvatureDirectionOptions,
) -> PrincipalCurvatureDirectionResult<MeshPrincipalCurvatureDirections> {
    validate_direction_options(options)?;
    validate_direction_workspace(mesh.vertex_count(), options, false)?;
    let curvature = analyze_curvature(mesh, options.curvature)?;
    // The reference deliberately allocates fresh traversal scratch at every
    // vertex. It shares the numerical kernel so the A/B compares architecture,
    // not different floating-point formulae.
    let vertices = collect_direction_frames(mesh, &curvature, options, false, true)?;
    let summary = summarize_direction_frames(&vertices);
    Ok(MeshPrincipalCurvatureDirections {
        curvature,
        vertices,
        summary,
    })
}

fn validate_direction_options(
    options: PrincipalCurvatureDirectionOptions,
) -> PrincipalCurvatureDirectionResult<()> {
    if options.neighborhood_rings == 0 {
        return Err(PrincipalCurvatureDirectionError::ZeroNeighborhoodDepth);
    }
    if options.max_neighborhood_vertices == 0 {
        return Err(PrincipalCurvatureDirectionError::ZeroNeighborhoodVertexLimit);
    }
    Ok(())
}

fn validate_direction_workspace(
    vertex_count: usize,
    options: PrincipalCurvatureDirectionOptions,
    parallel: bool,
) -> PrincipalCurvatureDirectionResult<()> {
    checked_allocation::<VertexPrincipalCurvatureDirections>(
        "principal-curvature direction results",
        vertex_count,
    )?;
    let output_bytes = vertex_count
        .checked_mul(std::mem::size_of::<VertexPrincipalCurvatureDirections>())
        .ok_or(PrincipalCurvatureDirectionError::WorkspaceByteCountOverflow)?;
    let scratch_vertices = if options.neighborhood_rings == 1 {
        0
    } else {
        options
            .max_neighborhood_vertices
            .min(vertex_count.saturating_sub(1))
    };
    let worker_count = if parallel {
        direction_worker_count()
    } else {
        1
    };
    let scratch_bytes = scratch_vertices
        .checked_mul(std::mem::size_of::<u32>())
        .and_then(|bytes| bytes.checked_mul(3))
        .and_then(|bytes| bytes.checked_mul(worker_count))
        .ok_or(PrincipalCurvatureDirectionError::WorkspaceByteCountOverflow)?;
    // Parallel collection temporarily stores Result-wrapped frames before
    // deterministic error selection and therefore needs a second output-sized
    // buffer. This is a conservative bound because Vec has no per-element
    // allocation overhead.
    let parallel_bytes = if parallel {
        vertex_count
            .checked_mul(std::mem::size_of::<
                PrincipalCurvatureDirectionResult<VertexPrincipalCurvatureDirections>,
            >())
            .ok_or(PrincipalCurvatureDirectionError::WorkspaceByteCountOverflow)?
    } else {
        0
    };
    let required_bytes = output_bytes
        .checked_add(scratch_bytes)
        .and_then(|bytes| bytes.checked_add(parallel_bytes))
        .ok_or(PrincipalCurvatureDirectionError::WorkspaceByteCountOverflow)?;
    if required_bytes > options.max_workspace_bytes {
        return Err(PrincipalCurvatureDirectionError::WorkspaceLimitExceeded {
            required_bytes,
            maximum_bytes: options.max_workspace_bytes,
        });
    }
    Ok(())
}

fn direction_worker_count() -> usize {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    {
        rayon::current_num_threads().max(1)
    }
    #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
    {
        1
    }
}

#[derive(Default)]
struct DirectionScratch {
    visited: Vec<u32>,
    frontier: Vec<u32>,
    next: Vec<u32>,
}

fn collect_direction_frames(
    mesh: &Mesh,
    curvature: &MeshCurvature,
    options: PrincipalCurvatureDirectionOptions,
    parallel: bool,
    fresh_scratch_per_vertex: bool,
) -> PrincipalCurvatureDirectionResult<Vec<VertexPrincipalCurvatureDirections>> {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if parallel && !fresh_scratch_per_vertex {
        let results = (0..mesh.vertex_count())
            .into_par_iter()
            .map_init(DirectionScratch::default, |scratch, index| {
                fit_direction_frame(mesh, curvature, options, index, scratch)
            })
            .collect::<Vec<_>>();
        return results.into_iter().collect();
    }
    #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
    let _ = parallel;

    let mut results = Vec::with_capacity(mesh.vertex_count());
    let mut shared_scratch = DirectionScratch::default();
    for index in 0..mesh.vertex_count() {
        if fresh_scratch_per_vertex {
            let mut scratch = DirectionScratch::default();
            results.push(fit_direction_frame(
                mesh,
                curvature,
                options,
                index,
                &mut scratch,
            )?);
        } else {
            results.push(fit_direction_frame(
                mesh,
                curvature,
                options,
                index,
                &mut shared_scratch,
            )?);
        }
    }
    Ok(results)
}

fn fit_direction_frame(
    mesh: &Mesh,
    curvature: &MeshCurvature,
    options: PrincipalCurvatureDirectionOptions,
    index: usize,
    scratch: &mut DirectionScratch,
) -> PrincipalCurvatureDirectionResult<VertexPrincipalCurvatureDirections> {
    let scalar = &curvature.vertices[index];
    let source_vertex = scalar.source_vertex;
    let mut frame = VertexPrincipalCurvatureDirections {
        source_vertex,
        k0: None,
        k1: None,
        d0: None,
        d1: None,
        normal: scalar.normal,
        status: invalid_direction_status(scalar),
        requested_rings: options.neighborhood_rings,
        reached_rings: 0,
        neighborhood_vertices: 0,
        fitted_samples: 0,
        fit_condition_ratio: None,
    };
    if frame.status != PrincipalCurvatureDirectionStatus::Valid {
        return Ok(frame);
    }

    let [k0, k1] = scalar
        .principal_curvatures
        .expect("valid direction candidate has principal curvatures");
    frame.k0 = Some(k0);
    frame.k1 = Some(k1);
    let tolerance = finite_nonnegative(options.umbilic_relative_tolerance);
    let curvature_scale = k0.abs().max(k1.abs());
    if k0 == k1 || (k1 - k0).abs() <= tolerance * curvature_scale {
        frame.status = PrincipalCurvatureDirectionStatus::Umbilic;
        return Ok(frame);
    }

    if options.neighborhood_rings == 1 {
        let neighbors = curvature
            .provenance
            .neighbor_vertices(source_vertex)
            .expect("source-aligned curvature provenance");
        if neighbors.len() > options.max_neighborhood_vertices {
            return Err(
                PrincipalCurvatureDirectionError::NeighborhoodVertexLimitExceeded {
                    source_vertex,
                    required: neighbors.len(),
                    maximum: options.max_neighborhood_vertices,
                },
            );
        }
        frame.reached_rings = usize::from(!neighbors.is_empty());
        frame.neighborhood_vertices = neighbors.len();
        apply_direction_fit(mesh, curvature, scalar, neighbors, &mut frame);
        return Ok(frame);
    }

    let reached_rings = collect_k_ring_neighbors(
        curvature,
        source_vertex,
        options.neighborhood_rings,
        options.max_neighborhood_vertices,
        scratch,
    )?;
    frame.reached_rings = reached_rings;
    frame.neighborhood_vertices = scratch.visited.len();
    apply_direction_fit(mesh, curvature, scalar, &scratch.visited, &mut frame);
    Ok(frame)
}

fn invalid_direction_status(scalar: &VertexCurvature) -> PrincipalCurvatureDirectionStatus {
    if !scalar.validity.referenced {
        return PrincipalCurvatureDirectionStatus::Unreferenced;
    }
    if scalar.validity.topology() == VertexCurvatureTopology::NonManifold {
        return PrincipalCurvatureDirectionStatus::NonManifold;
    }
    if scalar.validity.degenerate_triangles != 0 {
        return PrincipalCurvatureDirectionStatus::DegenerateIncidentTriangle;
    }
    if scalar.validity.orientation_conflict_edges != 0 {
        return PrincipalCurvatureDirectionStatus::OrientationConflict;
    }
    if scalar.validity.topology() == VertexCurvatureTopology::BoundaryManifold {
        return PrincipalCurvatureDirectionStatus::Boundary;
    }
    if !scalar.validity.usable_normal {
        return PrincipalCurvatureDirectionStatus::UnusableNormal;
    }
    if scalar.principal_curvatures.is_none() {
        return PrincipalCurvatureDirectionStatus::UndefinedPrincipalCurvature;
    }
    PrincipalCurvatureDirectionStatus::Valid
}

fn collect_k_ring_neighbors(
    curvature: &MeshCurvature,
    source_vertex: u32,
    rings: usize,
    maximum: usize,
    scratch: &mut DirectionScratch,
) -> PrincipalCurvatureDirectionResult<usize> {
    scratch.visited.clear();
    scratch.frontier.clear();
    scratch.next.clear();
    scratch.frontier.push(source_vertex);
    let mut reached_rings = 0;

    for _ in 0..rings {
        scratch.next.clear();
        for &frontier_vertex in &scratch.frontier {
            // Invalid topology is a traversal barrier. In particular, a
            // higher-order ring must not leak through a non-manifold fan into
            // a different sheet and then use that sheet's normals.
            if frontier_vertex != source_vertex
                && invalid_direction_status(&curvature.vertices[frontier_vertex as usize])
                    != PrincipalCurvatureDirectionStatus::Valid
            {
                continue;
            }
            let neighbors = curvature
                .provenance
                .neighbor_vertices(frontier_vertex)
                .expect("source-aligned curvature provenance");
            for &neighbor in neighbors {
                if neighbor != source_vertex
                    && scratch.visited.binary_search(&neighbor).is_err()
                    && let Err(insertion) = scratch.next.binary_search(&neighbor)
                {
                    let required = scratch
                        .visited
                        .len()
                        .checked_add(scratch.next.len())
                        .and_then(|count| count.checked_add(1))
                        .ok_or(PrincipalCurvatureDirectionError::WorkspaceByteCountOverflow)?;
                    if required > maximum {
                        return Err(
                            PrincipalCurvatureDirectionError::NeighborhoodVertexLimitExceeded {
                                source_vertex,
                                required,
                                maximum,
                            },
                        );
                    }
                    scratch.next.try_reserve_exact(1).map_err(|_| {
                        PrincipalCurvatureDirectionError::NeighborhoodAllocationFailed {
                            source_vertex,
                        }
                    })?;
                    scratch.next.insert(insertion, neighbor);
                }
            }
        }
        if scratch.next.is_empty() {
            break;
        }
        scratch
            .visited
            .try_reserve_exact(scratch.next.len())
            .map_err(
                |_| PrincipalCurvatureDirectionError::NeighborhoodAllocationFailed {
                    source_vertex,
                },
            )?;
        scratch.visited.extend_from_slice(&scratch.next);
        scratch.visited.sort_unstable();
        scratch.frontier.clear();
        scratch
            .frontier
            .try_reserve_exact(scratch.next.len())
            .map_err(
                |_| PrincipalCurvatureDirectionError::NeighborhoodAllocationFailed {
                    source_vertex,
                },
            )?;
        scratch.frontier.extend_from_slice(&scratch.next);
        reached_rings += 1;
    }
    Ok(reached_rings)
}

fn apply_direction_fit(
    mesh: &Mesh,
    curvature: &MeshCurvature,
    scalar: &VertexCurvature,
    neighbors: &[u32],
    frame: &mut VertexPrincipalCurvatureDirections,
) {
    let normal = DVec3::from_array(scalar.normal);
    let (tangent0, tangent1) = deterministic_tangent_basis(normal);
    let center = vertex(mesh, scalar.source_vertex);
    let mut tangent_scale = 0.0_f64;
    let mut fitted_samples = 0;
    for &neighbor in neighbors {
        let neighbor_scalar = &curvature.vertices[neighbor as usize];
        if !normal_sample_is_compatible(normal, neighbor_scalar) {
            continue;
        }
        let offset = vertex(mesh, neighbor) - center;
        let x = offset.dot(tangent0);
        let y = offset.dot(tangent1);
        let radius = x.hypot(y);
        if radius > 0.0 && radius.is_finite() {
            tangent_scale = tangent_scale.max(radius);
            fitted_samples += 1;
        }
    }
    frame.fitted_samples = fitted_samples;
    if fitted_samples < 2 || tangent_scale <= 0.0 || !tangent_scale.is_finite() {
        frame.status = PrincipalCurvatureDirectionStatus::InsufficientNeighborhood;
        return;
    }

    let mut normal_matrix = [[0.0_f64; 3]; 3];
    let mut right_hand_side = [0.0_f64; 3];
    for &neighbor in neighbors {
        let neighbor_scalar = &curvature.vertices[neighbor as usize];
        if !normal_sample_is_compatible(normal, neighbor_scalar) {
            continue;
        }
        let offset = vertex(mesh, neighbor) - center;
        let x = offset.dot(tangent0) / tangent_scale;
        let y = offset.dot(tangent1) / tangent_scale;
        let radius_squared = x.mul_add(x, y * y);
        if radius_squared <= 0.0 || !radius_squared.is_finite() {
            continue;
        }
        let normal_delta = DVec3::from_array(neighbor_scalar.normal) - normal;
        let z0 = normal_delta.dot(tangent0);
        let z1 = normal_delta.dot(tangent1);
        if !z0.is_finite() || !z1.is_finite() {
            continue;
        }
        // Inverse squared tangent distance gives each graph sample comparable
        // angular influence. Coordinates were normalized first, avoiding
        // overflow and underflow across the full finite f32 scale range.
        let weight = radius_squared.recip();
        let xx = weight * x * x;
        let xy = weight * x * y;
        let yy = weight * y * y;
        normal_matrix[0][0] += xx;
        normal_matrix[0][1] += xy;
        normal_matrix[1][0] += xy;
        normal_matrix[1][1] += xx + yy;
        normal_matrix[1][2] += xy;
        normal_matrix[2][1] += xy;
        normal_matrix[2][2] += yy;
        right_hand_side[0] += weight * x * z0;
        right_hand_side[1] += weight * (y * z0 + x * z1);
        right_hand_side[2] += weight * y * z1;
    }

    let Some(([shape00, shape01, shape11], condition_ratio)) =
        solve_symmetric_three(normal_matrix, right_hand_side)
    else {
        frame.status = PrincipalCurvatureDirectionStatus::IllConditionedFit;
        return;
    };
    frame.fit_condition_ratio = Some(condition_ratio);
    let half_difference = (shape00 - shape11) * 0.5;
    let eigen_radius = half_difference.hypot(shape01);
    let eigen_scale = shape00.abs().max(shape01.abs()).max(shape11.abs());
    if !eigen_radius.is_finite() || eigen_radius <= 1_024.0 * f64::EPSILON * eigen_scale {
        frame.status = PrincipalCurvatureDirectionStatus::IllConditionedFit;
        return;
    }
    let minimum_eigenvalue = (shape00 + shape11) * 0.5 - eigen_radius;
    let first = [shape01, minimum_eigenvalue - shape00];
    let second = [minimum_eigenvalue - shape11, shape01];
    let first_length = first[0].mul_add(first[0], first[1] * first[1]);
    let second_length = second[0].mul_add(second[0], second[1] * second[1]);
    let local = if first_length >= second_length {
        first
    } else {
        second
    };
    let local_length = local[0].hypot(local[1]);
    if local_length <= 0.0 || !local_length.is_finite() {
        frame.status = PrincipalCurvatureDirectionStatus::IllConditionedFit;
        return;
    }
    let mut direction0 =
        tangent0 * (local[0] / local_length) + tangent1 * (local[1] / local_length);
    direction0 = canonicalize_direction(normalize_or_zero(direction0));
    let direction1 = normalize_or_zero(normal.cross(direction0));
    if direction0 == DVec3::ZERO || direction1 == DVec3::ZERO {
        frame.status = PrincipalCurvatureDirectionStatus::IllConditionedFit;
        return;
    }
    frame.d0 = Some(canonicalize_zero_array(direction0.to_array()));
    frame.d1 = Some(canonicalize_zero_array(direction1.to_array()));
    frame.status = PrincipalCurvatureDirectionStatus::Valid;
}

fn normal_sample_is_compatible(normal: DVec3, sample: &VertexCurvature) -> bool {
    sample.validity.referenced
        && sample.validity.usable_normal
        && sample.validity.degenerate_triangles == 0
        && sample.validity.orientation_conflict_edges == 0
        && sample.validity.topology() != VertexCurvatureTopology::NonManifold
        && normal.dot(DVec3::from_array(sample.normal)) > 0.0
}

fn deterministic_tangent_basis(normal: DVec3) -> (DVec3, DVec3) {
    let absolute = normal.abs();
    let axis = if absolute.x <= absolute.y && absolute.x <= absolute.z {
        DVec3::X
    } else if absolute.y <= absolute.z {
        DVec3::Y
    } else {
        DVec3::Z
    };
    let tangent0 = normalize_or_zero(axis.cross(normal));
    let tangent1 = normalize_or_zero(normal.cross(tangent0));
    (tangent0, tangent1)
}

fn solve_symmetric_three(
    matrix: [[f64; 3]; 3],
    right_hand_side: [f64; 3],
) -> Option<([f64; 3], f64)> {
    let mut augmented = [[0.0_f64; 4]; 3];
    let mut matrix_scale = 0.0_f64;
    for row in 0..3 {
        for column in 0..3 {
            let value = matrix[row][column];
            if !value.is_finite() {
                return None;
            }
            matrix_scale = matrix_scale.max(value.abs());
            augmented[row][column] = value;
        }
        if !right_hand_side[row].is_finite() {
            return None;
        }
        augmented[row][3] = right_hand_side[row];
    }
    if matrix_scale <= 0.0 {
        return None;
    }

    let mut smallest_pivot = f64::INFINITY;
    let mut largest_pivot = 0.0_f64;
    for column in 0..3 {
        let mut pivot_row = column;
        let mut pivot_size = augmented[column][column].abs();
        for (row, values) in augmented.iter().enumerate().skip(column + 1) {
            let candidate = values[column].abs();
            if candidate > pivot_size {
                pivot_row = row;
                pivot_size = candidate;
            }
        }
        if pivot_size <= 1_024.0 * f64::EPSILON * matrix_scale || !pivot_size.is_finite() {
            return None;
        }
        augmented.swap(column, pivot_row);
        smallest_pivot = smallest_pivot.min(pivot_size);
        largest_pivot = largest_pivot.max(pivot_size);
        let pivot = augmented[column][column];
        for value in &mut augmented[column][column..] {
            *value /= pivot;
        }
        let pivot_values = augmented[column];
        for (row, values) in augmented.iter_mut().enumerate() {
            if row == column {
                continue;
            }
            let factor = values[column];
            for entry in column..4 {
                values[entry] -= factor * pivot_values[entry];
            }
        }
    }
    let solution = [augmented[0][3], augmented[1][3], augmented[2][3]];
    solution
        .iter()
        .all(|value| value.is_finite())
        .then_some((solution, smallest_pivot / largest_pivot))
}

fn canonicalize_direction(mut direction: DVec3) -> DVec3 {
    let components = direction.to_array();
    let mut selected = 0;
    for index in 1..3 {
        if components[index].abs() > components[selected].abs() {
            selected = index;
        }
    }
    if components[selected].is_sign_negative() {
        direction = -direction;
    }
    direction
}

fn canonicalize_zero_array(mut values: [f64; 3]) -> [f64; 3] {
    for value in &mut values {
        if *value == 0.0 {
            *value = 0.0;
        }
    }
    values
}

fn finite_nonnegative(value: f64) -> f64 {
    if value.is_finite() {
        value.max(0.0)
    } else {
        0.0
    }
}

fn summarize_direction_frames(
    vertices: &[VertexPrincipalCurvatureDirections],
) -> PrincipalCurvatureDirectionSummary {
    let mut summary = PrincipalCurvatureDirectionSummary {
        vertex_count: vertices.len(),
        ..PrincipalCurvatureDirectionSummary::default()
    };
    for vertex in vertices {
        summary.maximum_neighborhood_vertices = summary
            .maximum_neighborhood_vertices
            .max(vertex.neighborhood_vertices);
        match vertex.status {
            PrincipalCurvatureDirectionStatus::Valid => summary.valid_vertices += 1,
            PrincipalCurvatureDirectionStatus::Umbilic => summary.umbilic_vertices += 1,
            PrincipalCurvatureDirectionStatus::Boundary => summary.boundary_vertices += 1,
            PrincipalCurvatureDirectionStatus::NonManifold => {
                summary.non_manifold_vertices += 1;
                summary.invalid_vertices += 1;
            }
            _ => summary.invalid_vertices += 1,
        }
    }
    summary
}

#[derive(Clone, Copy, Debug)]
struct FaceData {
    valid: bool,
    unit_normal: DVec3,
    angles: [f64; 3],
    opposite_cotangents: [f64; 3],
    dual_areas: [f64; 3],
}

#[derive(Clone, Copy, Debug)]
struct EdgeEvent {
    key: u64,
    triangle: usize,
    local_edge: u8,
    direction: i8,
    opposite_cotangent: f64,
}

fn collect_faces(mesh: &Mesh, weighting: CurvatureAreaWeighting, parallel: bool) -> Vec<FaceData> {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if parallel {
        return mesh
            .triangles()
            .par_iter()
            .map(|&triangle| face_data(mesh, triangle, weighting))
            .collect();
    }
    #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
    let _ = parallel;

    mesh.triangles()
        .iter()
        .map(|&triangle| face_data(mesh, triangle, weighting))
        .collect()
}

fn collect_edges(mesh: &Mesh, faces: &[FaceData], parallel: bool) -> Vec<EdgeEvent> {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if parallel {
        return mesh
            .triangles()
            .par_iter()
            .zip(faces.par_iter())
            .enumerate()
            .flat_map_iter(|(triangle, (&[a, b, c], face))| {
                edge_events(triangle, [a, b, c], *face).into_iter()
            })
            .collect();
    }
    #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
    let _ = parallel;

    mesh.triangles()
        .iter()
        .zip(faces)
        .enumerate()
        .flat_map(|(triangle, (&indices, &face))| edge_events(triangle, indices, face))
        .collect()
}

fn sort_edges(edges: &mut [EdgeEvent], execution: CurvatureExecution) {
    let parallel = parallel_requested(execution, edges.len(), PARALLEL_SORT_THRESHOLD);
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if parallel {
        edges.par_sort_unstable_by_key(|event| (event.key, event.triangle, event.local_edge));
        return;
    }
    #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
    let _ = parallel;

    edges.sort_unstable_by_key(|event| (event.key, event.triangle, event.local_edge));
}

fn edge_events(triangle: usize, [a, b, c]: [u32; 3], face: FaceData) -> [EdgeEvent; 3] {
    [
        edge_event(triangle, 0, a, b, face.opposite_cotangents[2]),
        edge_event(triangle, 1, b, c, face.opposite_cotangents[0]),
        edge_event(triangle, 2, c, a, face.opposite_cotangents[1]),
    ]
}

fn edge_event(
    triangle: usize,
    local_edge: u8,
    from: u32,
    to: u32,
    opposite_cotangent: f64,
) -> EdgeEvent {
    EdgeEvent {
        key: edge_key(from, to),
        triangle,
        local_edge,
        direction: if from < to {
            1
        } else if from > to {
            -1
        } else {
            0
        },
        opposite_cotangent,
    }
}

fn face_data(mesh: &Mesh, [a, b, c]: [u32; 3], weighting: CurvatureAreaWeighting) -> FaceData {
    let invalid = || FaceData {
        valid: false,
        unit_normal: DVec3::ZERO,
        angles: [0.0; 3],
        opposite_cotangents: [0.0; 3],
        dual_areas: [0.0; 3],
    };
    if a == b || b == c || c == a {
        return invalid();
    }

    let positions = [vertex(mesh, a), vertex(mesh, b), vertex(mesh, c)];
    let ab = positions[1] - positions[0];
    let ac = positions[2] - positions[0];
    let bc = positions[2] - positions[1];
    // The three expressions are mathematically identical, but choosing the
    // largest computed magnitude avoids anchoring numerical validity to one
    // corner. Source-index tie-breaking makes the choice invariant under a
    // cyclic rotation of `[a, b, c]`; reversing winding still negates it.
    let cross = most_stable_oriented_cross([a, b, c], positions);
    let cross_length_squared = cross.length_squared();
    let longest_edge_squared = ab
        .length_squared()
        .max(ac.length_squared())
        .max(bc.length_squared());
    let area_limit = longest_edge_squared * longest_edge_squared * RELATIVE_AREA_SQUARED_LIMIT;
    if cross_length_squared <= area_limit
        || !cross_length_squared.is_finite()
        || !area_limit.is_finite()
    {
        return invalid();
    }

    let cross_length = cross_length_squared.sqrt();
    let area = cross_length * 0.5;
    let corner_edges = [
        (positions[1] - positions[0], positions[2] - positions[0]),
        (positions[2] - positions[1], positions[0] - positions[1]),
        (positions[0] - positions[2], positions[1] - positions[2]),
    ];
    let angles =
        corner_edges.map(|(first, second)| first.cross(second).length().atan2(first.dot(second)));
    let opposite_cotangents =
        corner_edges.map(|(first, second)| first.dot(second) / first.cross(second).length());
    let dual_areas = match weighting {
        CurvatureAreaWeighting::Barycentric => [area / 3.0; 3],
        CurvatureAreaWeighting::MixedVoronoi => {
            mixed_voronoi_areas(positions, angles, opposite_cotangents, area)
        }
    };

    FaceData {
        valid: true,
        unit_normal: cross / cross_length,
        angles,
        opposite_cotangents,
        dual_areas,
    }
}

fn most_stable_oriented_cross(indices: [u32; 3], positions: [DVec3; 3]) -> DVec3 {
    let candidates = [
        (
            indices[0],
            (positions[1] - positions[0]).cross(positions[2] - positions[0]),
        ),
        (
            indices[1],
            (positions[2] - positions[1]).cross(positions[0] - positions[1]),
        ),
        (
            indices[2],
            (positions[0] - positions[2]).cross(positions[1] - positions[2]),
        ),
    ];
    let mut selected = candidates[0];
    let mut selected_length = selected.1.length_squared();
    for candidate in candidates.into_iter().skip(1) {
        let candidate_length = candidate.1.length_squared();
        if candidate_length > selected_length
            || (candidate_length == selected_length && candidate.0 < selected.0)
        {
            selected = candidate;
            selected_length = candidate_length;
        }
    }
    selected.1
}

fn mixed_voronoi_areas(
    positions: [DVec3; 3],
    angles: [f64; 3],
    cotangents: [f64; 3],
    area: f64,
) -> [f64; 3] {
    if let Some(obtuse) = angles
        .iter()
        .position(|&angle| angle > std::f64::consts::FRAC_PI_2)
    {
        let mut result = [area * 0.25; 3];
        result[obtuse] = area * 0.5;
        return result;
    }

    let squared = [
        positions[1].distance_squared(positions[2]),
        positions[2].distance_squared(positions[0]),
        positions[0].distance_squared(positions[1]),
    ];
    let mut result = [
        (squared[1] * cotangents[1] + squared[2] * cotangents[2]) * 0.125,
        (squared[2] * cotangents[2] + squared[0] * cotangents[0]) * 0.125,
        (squared[0] * cotangents[0] + squared[1] * cotangents[1]) * 0.125,
    ];
    let sum = result.iter().sum::<f64>();
    if result
        .iter()
        .any(|value| *value <= 0.0 || !value.is_finite())
        || sum <= 0.0
        || !sum.is_finite()
    {
        return [area / 3.0; 3];
    }
    let correction = area / sum;
    for value in &mut result {
        *value *= correction;
    }
    result
}

fn compact_ordered_rows<T: Copy + Default>(
    vertex_offset_count: usize,
    events: &[(u32, T)],
    incidence: &'static str,
    collection: &'static str,
) -> CurvatureResult<(Vec<usize>, Vec<T>)> {
    let mut offsets = vec![0_usize; vertex_offset_count];
    for &(vertex, _) in events {
        let count = &mut offsets[vertex as usize + 1];
        *count = count.checked_add(1).ok_or(
            CurvatureError::VertexIncidenceCountOverflow { vertex, incidence },
        )?;
    }
    prefix_sum(&mut offsets, collection)?;
    let mut values = vec![T::default(); events.len()];
    for &(vertex, value) in events {
        let cursor = &mut offsets[vertex as usize];
        values[*cursor] = value;
        *cursor += 1;
    }
    // The cursors now contain the exclusive row ends.
    offsets.copy_within(..vertex_offset_count - 1, 1);
    offsets[0] = 0;
    Ok((offsets, values))
}

fn count_incident_fans(
    vertex_count: usize,
    offsets: &[usize],
    incident_triangles: &[usize],
    connections: &[(u32, usize, usize)],
) -> Vec<usize> {
    let mut result = vec![0_usize; vertex_count];
    let mut connection_offset = 0;
    for vertex in 0..vertex_count {
        let triangles = &incident_triangles[offsets[vertex]..offsets[vertex + 1]];
        if triangles.is_empty() {
            continue;
        }
        let mut parents = (0..triangles.len()).collect::<Vec<_>>();
        while connection_offset < connections.len()
            && (connections[connection_offset].0 as usize) < vertex
        {
            connection_offset += 1;
        }
        let mut end = connection_offset;
        while end < connections.len() && connections[end].0 as usize == vertex {
            let (_, first, second) = connections[end];
            if let (Ok(first), Ok(second)) = (
                triangles.binary_search(&first),
                triangles.binary_search(&second),
            ) {
                union(&mut parents, first, second);
            }
            end += 1;
        }
        connection_offset = end;
        result[vertex] = (0..parents.len())
            .filter(|&index| parents[index] == index)
            .count();
    }
    result
}

fn union(parents: &mut [usize], first: usize, second: usize) {
    let first = find(parents, first);
    let second = find(parents, second);
    if first != second {
        let (low, high) = if first < second {
            (first, second)
        } else {
            (second, first)
        };
        parents[high] = low;
    }
}

fn find(parents: &mut [usize], mut index: usize) -> usize {
    let mut root = index;
    while parents[root] != root {
        root = parents[root];
    }
    while parents[index] != index {
        let next = parents[index];
        parents[index] = root;
        index = next;
    }
    root
}

fn classify_feature([minimum, maximum]: [f64; 2], threshold: f64) -> CurvatureFeatureKind {
    let minimum_flat = minimum.abs() <= threshold;
    let maximum_flat = maximum.abs() <= threshold;
    match (minimum_flat, maximum_flat) {
        (true, true) => CurvatureFeatureKind::Flat,
        (true, false) if maximum > 0.0 => CurvatureFeatureKind::Ridge,
        (false, true) if minimum < 0.0 => CurvatureFeatureKind::Valley,
        _ if minimum > 0.0 => CurvatureFeatureKind::ConvexElliptic,
        _ if maximum < 0.0 => CurvatureFeatureKind::ConcaveElliptic,
        _ => CurvatureFeatureKind::Saddle,
    }
}

/// Topology the GPU curvature path (`gpu_curvature_field`) reuses from one
/// CPU analysis: incident-triangle rows in triangle order, and per vertex
/// the class bits (1 interior manifold, 2 boundary manifold, 4 orientation
/// conflict).
#[cfg(feature = "gpu-core")]
pub(crate) fn gpu_curvature_topology(curvature: &MeshCurvature) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let provenance = &curvature.provenance;
    let offsets = provenance
        .triangle_offsets
        .iter()
        .map(|&offset| offset as u32)
        .collect();
    let incident = provenance
        .incident_triangles
        .iter()
        .map(|&triangle| triangle as u32)
        .collect();
    let classes = curvature
        .vertices
        .iter()
        .map(|vertex| {
            let topology = match vertex.validity.topology() {
                VertexCurvatureTopology::InteriorManifold => 1,
                VertexCurvatureTopology::BoundaryManifold => 2,
                _ => 0,
            };
            topology | if vertex.validity.orientation_conflict_edges != 0 { 4 } else { 0 }
        })
        .collect();
    (offsets, incident, classes)
}

#[cfg(feature = "gpu-core")]
pub(crate) fn summarize_curvature(vertices: &[VertexCurvature]) -> CurvatureSummary {
    summarize(vertices)
}

/// `a` and `b` of disjoint vertex ranges combined.
#[cfg(feature = "gpu-core")]
pub(crate) fn merge_curvature_summaries(a: CurvatureSummary, b: CurvatureSummary) -> CurvatureSummary {
    CurvatureSummary {
        vertex_count: a.vertex_count + b.vertex_count,
        referenced_vertices: a.referenced_vertices + b.referenced_vertices,
        unreferenced_vertices: a.unreferenced_vertices + b.unreferenced_vertices,
        interior_manifold_vertices: a.interior_manifold_vertices + b.interior_manifold_vertices,
        boundary_manifold_vertices: a.boundary_manifold_vertices + b.boundary_manifold_vertices,
        non_manifold_vertices: a.non_manifold_vertices + b.non_manifold_vertices,
        vertices_with_orientation_conflicts: a.vertices_with_orientation_conflicts
            + b.vertices_with_orientation_conflicts,
        vertices_with_degenerate_triangles: a.vertices_with_degenerate_triangles
            + b.vertices_with_degenerate_triangles,
        vertices_with_principal_estimates: a.vertices_with_principal_estimates
            + b.vertices_with_principal_estimates,
    }
}

/// A copy of `provenance`, its arrays copied in parallel where threads exist.
#[cfg(feature = "gpu-core")]
pub(crate) fn copy_curvature_provenance(provenance: &CurvatureProvenance) -> CurvatureProvenance {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    {
        fn copy<T: Copy + Send + Sync>(values: &[T]) -> Vec<T> {
            let mut copy = Vec::with_capacity(values.len());
            copy.par_extend(values.par_iter().copied());
            copy
        }
        let ((triangle_offsets, incident_triangles), (neighbor_offsets, neighbor_vertices)) =
            rayon::join(
                || {
                    rayon::join(
                        || copy(&provenance.triangle_offsets),
                        || copy(&provenance.incident_triangles),
                    )
                },
                || {
                    rayon::join(
                        || copy(&provenance.neighbor_offsets),
                        || copy(&provenance.neighbor_vertices),
                    )
                },
            );
        CurvatureProvenance {
            triangle_offsets,
            incident_triangles,
            neighbor_offsets,
            neighbor_vertices,
        }
    }
    #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
    provenance.clone()
}

#[cfg(feature = "gpu-core")]
pub(crate) fn classify_curvature_feature(principal: [f64; 2], threshold: f64) -> CurvatureFeatureKind {
    classify_feature(principal, threshold)
}

#[cfg(feature = "gpu-core")]
pub(crate) const CURVATURE_RELATIVE_AREA_SQUARED_LIMIT: f64 = RELATIVE_AREA_SQUARED_LIMIT;

fn summarize(vertices: &[VertexCurvature]) -> CurvatureSummary {
    let mut summary = CurvatureSummary {
        vertex_count: vertices.len(),
        ..CurvatureSummary::default()
    };
    for vertex in vertices {
        match vertex.validity.topology() {
            VertexCurvatureTopology::Unreferenced => summary.unreferenced_vertices += 1,
            VertexCurvatureTopology::InteriorManifold => summary.interior_manifold_vertices += 1,
            VertexCurvatureTopology::BoundaryManifold => summary.boundary_manifold_vertices += 1,
            VertexCurvatureTopology::NonManifold => summary.non_manifold_vertices += 1,
        }
        summary.referenced_vertices += usize::from(vertex.validity.referenced);
        summary.vertices_with_orientation_conflicts +=
            usize::from(vertex.validity.orientation_conflict_edges != 0);
        summary.vertices_with_degenerate_triangles +=
            usize::from(vertex.validity.degenerate_triangles != 0);
        summary.vertices_with_principal_estimates +=
            usize::from(vertex.principal_curvatures.is_some());
    }
    summary
}

fn mark_edge_vertices(
    counts: &mut [usize],
    low: u32,
    high: u32,
    incidence: &'static str,
) -> CurvatureResult<()> {
    increment_vertex_incidence(counts, low, incidence)?;
    if high != low {
        increment_vertex_incidence(counts, high, incidence)?;
    }
    Ok(())
}

fn increment_vertex_incidence(
    counts: &mut [usize],
    vertex: u32,
    incidence: &'static str,
) -> CurvatureResult<()> {
    let count = &mut counts[vertex as usize];
    *count = count
        .checked_add(1)
        .ok_or(CurvatureError::VertexIncidenceCountOverflow { vertex, incidence })?;
    Ok(())
}

fn normal_direction_is_usable(normal_sum: DVec3, incident_angle_sum: f64) -> bool {
    let length_squared = normal_sum.length_squared();
    if incident_angle_sum <= 0.0 || !incident_angle_sum.is_finite() || !length_squared.is_finite() {
        return false;
    }
    let minimum_length = incident_angle_sum * RELATIVE_NORMAL_CANCELLATION_LIMIT;
    length_squared > minimum_length * minimum_length
}

fn normalize_or_zero(value: DVec3) -> DVec3 {
    let length_squared = value.length_squared();
    if length_squared > 0.0 && length_squared.is_finite() {
        value / length_squared.sqrt()
    } else {
        DVec3::ZERO
    }
}

fn edge_key(a: u32, b: u32) -> u64 {
    (u64::from(a.min(b)) << u32::BITS) | u64::from(a.max(b))
}

fn vertex(mesh: &Mesh, index: u32) -> DVec3 {
    DVec3::from_array(mesh.vertices()[index as usize].map(f64::from))
}

fn prefix_sum(offsets: &mut [usize], collection: &'static str) -> CurvatureResult<()> {
    for index in 1..offsets.len() {
        offsets[index] = offsets[index].checked_add(offsets[index - 1]).ok_or(
            CurvatureError::CompactOffsetOverflow {
                collection,
                vertex: index - 1,
            },
        )?;
    }
    Ok(())
}

fn range_for(offsets: &[usize], index: usize) -> Option<std::ops::Range<usize>> {
    let end = index.checked_add(1)?;
    (end < offsets.len()).then(|| offsets[index]..offsets[end])
}

fn parallel_requested(execution: CurvatureExecution, len: usize, threshold: usize) -> bool {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    {
        match execution {
            CurvatureExecution::Auto => len >= threshold,
            CurvatureExecution::Sequential => false,
            CurvatureExecution::Parallel => true,
        }
    }
    #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
    {
        let _ = (execution, len, threshold);
        false
    }
}
