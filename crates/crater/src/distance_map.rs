//! Deterministic dense distance maps sampled from triangle meshes.
//!
//! This module is deliberately CPU-only.  Exact closest facets are selected in
//! `f64` source coordinates, while the normalized [`MeshQuery`] BVH is reused
//! for ray sign queries.  A GPU path should only be added when it can preserve
//! these exact indexing, tie-breaking, and sign semantics and has a measured
//! end-to-end advantage (including transfers).

use std::mem::size_of;
use std::sync::Arc;

use glam::Vec3;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
use rayon::prelude::*;

use crate::exact_closest_tree::{ClosestCandidate, ExactTriangleTree};
use crate::{Bounds, FillRule, Mesh, MeshQuery, TopologyReport};

mod exact;

const PARALLEL_SAMPLE_THRESHOLD: usize = 2_048;
const EXPENSIVE_PARALLEL_SAMPLE_THRESHOLD: usize = 512;
const EXPENSIVE_PARALLEL_WORK_THRESHOLD: usize = 200_000;
const PREPARED_BYTES_PER_TRIANGLE_UPPER_BOUND: u64 = 192;
const PREPARED_FIXED_BYTES_UPPER_BOUND: u64 = 256;
const TOPOLOGY_BYTES_PER_TRIANGLE_UPPER_BOUND: u64 = 192;

/// Bounds used by a distance-map request.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DistanceMapDomain {
    /// Sample these exact world-space bounds.  Bounds are stored as `f64` so
    /// validation and grid construction do not lose information before points
    /// are converted to the mesh's `f32` coordinate representation.
    Explicit { min: [f64; 3], max: [f64; 3] },
    /// Derive bounds from every stored source vertex and expand each side by
    /// the given non-negative world-space distance.
    MeshBounds { padding: f64 },
}

impl Default for DistanceMapDomain {
    fn default() -> Self {
        Self::MeshBounds { padding: 0.0 }
    }
}

/// How values on either side of the source surface are represented.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DistanceMapSign {
    /// Store non-negative Euclidean distance to the nearest source triangle.
    #[default]
    Unsigned,
    /// Negate distance when the exact ray parity is odd (inside the closed
    /// source bounds and an odd number of crossings of the `+X` ray from the
    /// symbolically perturbed point, `crate::exact_containment`).
    /// Coincident source triangles remain distinct, matching triangle-soup
    /// semantics.
    EvenOdd,
    /// Negate distance when the exact winding number (the signed crossings
    /// of the same ray) is non-zero. Same-winding duplicates accumulate and
    /// reverse-winding duplicates cancel.
    NonZero,
    /// Use the half-space selected by the closest triangle's source winding.
    /// This is meaningful for an open oriented sheet but is not a solid claim.
    OrientedSheet,
}

/// Whether closest-source provenance is materialized beside the values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DistanceMapProvenance {
    #[default]
    Omit,
    /// Store the original source-triangle index selected by a stable
    /// lowest-index tie-break when exact source distances are equal.
    ClosestTriangle,
}

/// Hard limits checked before output allocation or sampling begins.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DistanceMapLimits {
    /// Maximum number of samples.  The implementation additionally enforces
    /// `u32::MAX`, because public linear indices and provenance are `u32`.
    pub max_samples: u64,
    /// Maximum conservative triangle tests.  Closest plus ray sign modes use
    /// two source-triangle visits per sample as their worst-case bound.
    pub max_work: u64,
    /// Maximum peak output and sign-query scratch bytes.
    pub max_workspace_bytes: u64,
}

impl Default for DistanceMapLimits {
    fn default() -> Self {
        Self {
            max_samples: 64 * 1024 * 1024,
            max_work: 16_000_000_000,
            max_workspace_bytes: 1024 * 1024 * 1024,
        }
    }
}

/// Hard limits for building the reusable source acceleration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DistanceMapPreparationLimits {
    pub max_source_vertices: u64,
    pub max_source_triangles: u64,
    /// Conservative BVH plus transient exact-topology workspace bound.
    pub max_workspace_bytes: u64,
}

impl Default for DistanceMapPreparationLimits {
    fn default() -> Self {
        Self {
            max_source_vertices: u32::MAX as u64,
            max_source_triangles: 10_000_000,
            max_workspace_bytes: 4 * 1024 * 1024 * 1024,
        }
    }
}

/// Complete options for one dense rectilinear distance map.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DistanceMapRequest {
    pub domain: DistanceMapDomain,
    /// Number of samples on X, Y, and Z.  X is the fastest linear axis.
    pub dimensions: [u32; 3],
    pub sign: DistanceMapSign,
    pub provenance: DistanceMapProvenance,
    pub limits: DistanceMapLimits,
    /// Used only by the cold [`distance_map`] convenience function.
    pub preparation_limits: DistanceMapPreparationLimits,
}

impl Default for DistanceMapRequest {
    fn default() -> Self {
        Self {
            domain: DistanceMapDomain::default(),
            dimensions: [64; 3],
            sign: DistanceMapSign::Unsigned,
            provenance: DistanceMapProvenance::Omit,
            limits: DistanceMapLimits::default(),
            preparation_limits: DistanceMapPreparationLimits::default(),
        }
    }
}

/// Rectilinear grid transform and stable X-major indexing contract.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DistanceGrid {
    pub origin: [f64; 3],
    pub step: [f64; 3],
    pub dimensions: [u32; 3],
}

impl DistanceGrid {
    /// `x + nx * (y + ny * z)`.  Returns `None` outside the grid.
    pub fn linear_index(self, x: u32, y: u32, z: u32) -> Option<u32> {
        if x >= self.dimensions[0] || y >= self.dimensions[1] || z >= self.dimensions[2] {
            return None;
        }
        let index = u64::from(x)
            + u64::from(self.dimensions[0])
                * (u64::from(y) + u64::from(self.dimensions[1]) * u64::from(z));
        u32::try_from(index).ok()
    }

    /// Inverse of [`Self::linear_index`] for a valid public linear index.
    pub fn coordinates(self, index: u32) -> Option<[u32; 3]> {
        let count = grid_sample_count(self.dimensions).ok()?;
        if u64::from(index) >= count {
            return None;
        }
        let nx = u64::from(self.dimensions[0]);
        let ny = u64::from(self.dimensions[1]);
        let index = u64::from(index);
        let z = index / (nx * ny);
        let remainder = index % (nx * ny);
        let y = remainder / nx;
        let x = remainder % nx;
        Some([x as u32, y as u32, z as u32])
    }

    /// Exact `f64` point described by the transform.
    pub fn point(self, x: u32, y: u32, z: u32) -> Option<[f64; 3]> {
        self.linear_index(x, y, z)?;
        Some([
            self.origin[0] + self.step[0] * f64::from(x),
            self.origin[1] + self.step[1] * f64::from(y),
            self.origin[2] + self.step[2] * f64::from(z),
        ])
    }

    pub fn sample_count(self) -> u32 {
        // Construction proves this invariant.
        grid_sample_count(self.dimensions).unwrap_or(0) as u32
    }
}

/// Honest interpretation of signed values given the exact indexed topology.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DistanceSignReliability {
    Unsigned,
    /// Edge topology is closed, consistently oriented, and nondegenerate.
    /// This certifies the source's closed-manifold topology; it does not claim
    /// that spatial self-intersections were tested.
    ClosedManifoldTopology,
    OpenSurface,
    NonManifoldSurface,
    DegenerateSurface,
    /// Exact coincident indexed facets were retained from the source.
    DuplicateSurface,
    OrientationConflict,
    /// Closest-facet half-space semantics, never advertised as a solid sign.
    LocalOrientedSheet,
}

/// Exact source topology and the interpretation applied to this request.
#[derive(Clone, Debug, PartialEq)]
pub struct DistanceMapSourceReport {
    pub topology: TopologyReport,
    /// Exact indexed duplicates beyond the first facet in each group.
    pub duplicate_same_winding_triangles: usize,
    /// Exact indexed reverse-winding duplicates beyond the first facet.
    pub duplicate_reversed_winding_triangles: usize,
    pub sign_reliability: DistanceSignReliability,
    /// True only for EvenOdd/NonZero on topology certified by
    /// [`TopologyReport::is_closed_manifold`].
    pub closed_manifold_sign: bool,
}

/// Bounds and precision diagnostics for the realized grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DistanceMapBoundsReport {
    pub requested: DistanceMapDomain,
    pub min: [f64; 3],
    pub max: [f64; 3],
    /// Maximum absolute error among all axis coordinates when converted to the
    /// `f32` positions consumed by the mesh query.
    pub max_f32_coordinate_error: f64,
    /// An axis is collapsed when two or more requested coordinates become the
    /// same after `f32` conversion (useful at extreme translations/scales).
    pub f32_collapsed_axes: [bool; 3],
}

/// Construction diagnostics for a reusable prepared mesh.
#[derive(Clone, Debug, PartialEq)]
pub struct DistanceMapPreparationReport {
    pub topology: TopologyReport,
    pub duplicate_same_winding_triangles: usize,
    pub duplicate_reversed_winding_triangles: usize,
    pub source_bounds: Bounds,
    /// Heap bytes retained by the normalized sign-query BVH and exact f64
    /// source-distance tree.
    pub acceleration_bytes: u64,
    pub conservative_workspace_bound: u64,
}

/// Per-map resource and execution diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct DistanceMapReport {
    pub source: DistanceMapSourceReport,
    pub bounds: DistanceMapBoundsReport,
    pub sample_count: u32,
    pub conservative_triangle_work: u64,
    pub peak_workspace_bytes: u64,
    pub parallel: bool,
    pub worker_count: u32,
    /// This implementation intentionally has no unmeasured GPU branch.
    pub cpu_only: bool,
}

/// Dense X-major scalar field and optional source provenance.
#[derive(Clone, Debug, PartialEq)]
pub struct DistanceMap {
    pub grid: DistanceGrid,
    pub values: Vec<f32>,
    pub closest_triangles: Option<Vec<u32>>,
    pub report: DistanceMapReport,
}

impl DistanceMap {
    pub fn get(&self, x: u32, y: u32, z: u32) -> Option<f32> {
        let index = self.grid.linear_index(x, y, z)? as usize;
        self.values.get(index).copied()
    }

    pub fn closest_triangle(&self, x: u32, y: u32, z: u32) -> Option<u32> {
        let index = self.grid.linear_index(x, y, z)? as usize;
        self.closest_triangles.as_ref()?.get(index).copied()
    }
}

/// Reusable immutable mesh, exact topology report, and CPU query acceleration.
#[derive(Clone, Debug)]
pub struct PreparedDistanceMesh {
    source_mesh: Mesh,
    query: MeshQuery,
    source_distance_tree: Arc<SourceDistanceTree>,
    preparation: DistanceMapPreparationReport,
    normalization_origin: [f64; 3],
    normalization_scale: f64,
}

impl PreparedDistanceMesh {
    pub fn new(mesh: &Mesh) -> Result<Self, DistanceMapError> {
        Self::new_with_limits(mesh, DistanceMapPreparationLimits::default())
    }

    pub fn new_with_limits(
        mesh: &Mesh,
        limits: DistanceMapPreparationLimits,
    ) -> Result<Self, DistanceMapError> {
        let vertices = mesh.vertex_count() as u64;
        let triangles = mesh.triangle_count() as u64;
        if vertices > u32::MAX as u64 || triangles > u32::MAX as u64 {
            return Err(DistanceMapError::SourceIndexLimit {
                vertices,
                triangles,
            });
        }
        if vertices > limits.max_source_vertices {
            return Err(DistanceMapError::PreparationVertexLimit {
                requested: vertices,
                limit: limits.max_source_vertices,
            });
        }
        if triangles > limits.max_source_triangles {
            return Err(DistanceMapError::PreparationTriangleLimit {
                requested: triangles,
                limit: limits.max_source_triangles,
            });
        }
        let normalized_query_bound = triangles
            .checked_mul(PREPARED_BYTES_PER_TRIANGLE_UPPER_BOUND)
            .and_then(|bytes| bytes.checked_add(PREPARED_FIXED_BYTES_UPPER_BOUND))
            .and_then(|bytes| {
                bytes.checked_add(vertices.saturating_mul(size_of::<[f32; 3]>() as u64))
            })
            .ok_or(DistanceMapError::ArithmeticOverflow {
                resource: "normalized query acceleration bytes",
            })?;
        let source_distance_bound = ExactTriangleTree::byte_size_upper_bound(triangles).ok_or(
            DistanceMapError::ArithmeticOverflow {
                resource: "source distance acceleration bytes",
            },
        )?;
        let prepared_bound = normalized_query_bound
            .checked_add(source_distance_bound)
            .ok_or(DistanceMapError::ArithmeticOverflow {
                resource: "prepared acceleration bytes",
            })?;
        let topology_bound = triangles
            .checked_mul(TOPOLOGY_BYTES_PER_TRIANGLE_UPPER_BOUND)
            // `TopologyReport::analyze` uses one byte per referenced-vertex
            // flag on its sequential path.
            .and_then(|bytes| bytes.checked_add(vertices))
            .ok_or(DistanceMapError::ArithmeticOverflow {
                resource: "topology workspace bytes",
            })?;
        let workspace_bound = prepared_bound.max(topology_bound);
        if workspace_bound > limits.max_workspace_bytes {
            return Err(DistanceMapError::PreparationWorkspaceLimit {
                requested: workspace_bound,
                limit: limits.max_workspace_bytes,
            });
        }

        // Both operations retain the immutable source exactly.  The hard
        // conservative checks above happen before either can allocate.
        let topology = mesh.topology_report();
        let (duplicate_same_winding_triangles, duplicate_reversed_winding_triangles) =
            duplicate_triangle_summary(mesh)?;
        let source_bounds = mesh.bounds();
        let min = source_bounds.min.as_dvec3().to_array();
        let max = source_bounds.max.as_dvec3().to_array();
        let normalization_origin =
            std::array::from_fn(|axis| min[axis] + (max[axis] - min[axis]) * 0.5);
        let normalization_scale = (0..3)
            .map(|axis| max[axis] - min[axis])
            .fold(0.0_f64, f64::max)
            .max(f64::from(f32::MIN_POSITIVE));
        let mut normalized_vertices =
            try_vec_with_capacity(mesh.vertex_count(), "normalized source vertices")?;
        normalized_vertices.extend(mesh.vertices().iter().map(|vertex| {
            std::array::from_fn(|axis| {
                ((f64::from(vertex[axis]) - normalization_origin[axis]) / normalization_scale)
                    as f32
            })
        }));
        let mut normalized_triangles =
            try_vec_with_capacity(mesh.triangle_count(), "normalized source triangles")?;
        normalized_triangles.extend_from_slice(mesh.triangles());
        let normalized_mesh = Mesh::new(normalized_vertices, normalized_triangles)
            .map_err(|_| DistanceMapError::NormalizationFailed)?;
        let query = MeshQuery::new_for_non_ray_queries(&normalized_mesh);
        let source_distance_tree = Arc::new(SourceDistanceTree::new(mesh)?);
        let normalized_acceleration_bytes = (query.acceleration_byte_size() as u64)
            .checked_add(
                (normalized_mesh.vertex_count() as u64)
                    .saturating_mul(size_of::<[f32; 3]>() as u64),
            )
            .and_then(|bytes| {
                bytes.checked_add(
                    (normalized_mesh.triangle_count() as u64)
                        .saturating_mul(size_of::<[u32; 3]>() as u64),
                )
            })
            .ok_or(DistanceMapError::ArithmeticOverflow {
                resource: "reported normalized acceleration bytes",
            })?;
        let acceleration_bytes = normalized_acceleration_bytes
            .checked_add(source_distance_tree.acceleration_byte_size())
            .ok_or(DistanceMapError::ArithmeticOverflow {
                resource: "reported acceleration bytes",
            })?;
        debug_assert!(acceleration_bytes <= prepared_bound);
        Ok(Self {
            source_mesh: mesh.clone(),
            query,
            source_distance_tree,
            preparation: DistanceMapPreparationReport {
                topology,
                duplicate_same_winding_triangles,
                duplicate_reversed_winding_triangles,
                source_bounds,
                acceleration_bytes,
                conservative_workspace_bound: workspace_bound,
            },
            normalization_origin,
            normalization_scale,
        })
    }

    pub fn mesh(&self) -> &Mesh {
        &self.source_mesh
    }

    pub fn preparation_report(&self) -> &DistanceMapPreparationReport {
        &self.preparation
    }

    pub fn distance_map(
        &self,
        request: DistanceMapRequest,
    ) -> Result<DistanceMap, DistanceMapError> {
        let sample_count_u64 = validate_sample_count(request.dimensions, request.limits)?;
        let sample_count =
            usize::try_from(sample_count_u64).map_err(|_| DistanceMapError::AddressSpaceLimit {
                requested: sample_count_u64,
                limit: usize::MAX as u64,
            })?;
        let (min, max) = resolve_bounds(self.preparation.source_bounds, request.domain)?;
        let grid = make_grid(min, max, request.dimensions);
        validate_normalized_grid_bounds(grid, self.normalization_origin, self.normalization_scale)?;
        let (max_coordinate_error, collapsed_axes) =
            coordinate_diagnostics(grid, self.normalization_origin, self.normalization_scale);

        let triangle_count = self.source_mesh.triangle_count() as u64;
        let passes = match request.sign {
            DistanceMapSign::Unsigned | DistanceMapSign::OrientedSheet => 1,
            DistanceMapSign::EvenOdd | DistanceMapSign::NonZero => 2,
        };
        let conservative_work = sample_count_u64
            .checked_mul(triangle_count)
            .and_then(|work| work.checked_mul(passes))
            .ok_or(DistanceMapError::ArithmeticOverflow {
                resource: "triangle work",
            })?;
        if conservative_work > request.limits.max_work {
            return Err(DistanceMapError::WorkLimit {
                requested: conservative_work,
                limit: request.limits.max_work,
            });
        }

        let worker_count = parallel_worker_count(sample_count, self.source_mesh.triangle_count());
        let parallel = worker_count > 1;
        let output_bytes_per_sample = size_of::<f32>() as u64
            + if request.provenance == DistanceMapProvenance::ClosestTriangle {
                size_of::<u32>() as u64
            } else {
                0
            };
        let output_bytes = sample_count_u64
            .checked_mul(output_bytes_per_sample)
            .ok_or(DistanceMapError::ArithmeticOverflow {
                resource: "output workspace bytes",
            })?;
        let sign_scratch = match request.sign {
            DistanceMapSign::EvenOdd | DistanceMapSign::NonZero => {
                // The exact containment traversal uses a heap stack with
                // `max_depth + 2` u32 entries.  A binary BVH over T non-empty
                // leaves has depth below T, so T + 2 is a conservative bound.
                triangle_count
                    .checked_add(2)
                    .and_then(|entries| entries.checked_mul(size_of::<u32>() as u64))
                    .and_then(|bytes| bytes.checked_mul(u64::from(worker_count)))
                    .ok_or(DistanceMapError::ArithmeticOverflow {
                        resource: "even-odd sign scratch bytes",
                    })?
            }
            DistanceMapSign::Unsigned | DistanceMapSign::OrientedSheet => 0,
        };
        let peak_workspace =
            output_bytes
                .checked_add(sign_scratch)
                .ok_or(DistanceMapError::ArithmeticOverflow {
                    resource: "peak workspace bytes",
                })?;
        if peak_workspace > request.limits.max_workspace_bytes {
            return Err(DistanceMapError::WorkspaceLimit {
                requested: peak_workspace,
                limit: request.limits.max_workspace_bytes,
            });
        }

        let mut values = try_filled_vec(sample_count, 0.0_f32, "distance values")?;
        let mut closest_triangles = if request.provenance == DistanceMapProvenance::ClosestTriangle
        {
            Some(try_filled_vec(
                sample_count,
                u32::MAX,
                "closest triangle provenance",
            )?)
        } else {
            None
        };

        self.fill_samples(
            grid,
            request.sign,
            &mut values,
            closest_triangles.as_deref_mut(),
            parallel,
        );

        let topology = self.preparation.topology.clone();
        let duplicate_same_winding_triangles = self.preparation.duplicate_same_winding_triangles;
        let duplicate_reversed_winding_triangles =
            self.preparation.duplicate_reversed_winding_triangles;
        let has_duplicates =
            duplicate_same_winding_triangles != 0 || duplicate_reversed_winding_triangles != 0;
        let reliability = sign_reliability(request.sign, &topology, has_duplicates);
        let closed_manifold_sign = matches!(
            request.sign,
            DistanceMapSign::EvenOdd | DistanceMapSign::NonZero
        ) && topology.is_closed_manifold()
            && !has_duplicates;
        Ok(DistanceMap {
            grid,
            values,
            closest_triangles,
            report: DistanceMapReport {
                source: DistanceMapSourceReport {
                    topology,
                    duplicate_same_winding_triangles,
                    duplicate_reversed_winding_triangles,
                    sign_reliability: reliability,
                    closed_manifold_sign,
                },
                bounds: DistanceMapBoundsReport {
                    requested: request.domain,
                    min,
                    max,
                    max_f32_coordinate_error: max_coordinate_error,
                    f32_collapsed_axes: collapsed_axes,
                },
                sample_count: sample_count_u64 as u32,
                conservative_triangle_work: conservative_work,
                peak_workspace_bytes: peak_workspace,
                parallel,
                worker_count,
                cpu_only: true,
            },
        })
    }

    fn fill_samples(
        &self,
        grid: DistanceGrid,
        sign: DistanceMapSign,
        values: &mut [f32],
        provenance: Option<&mut [u32]>,
        parallel: bool,
    ) {
        // Each x row is one task; a sample's search is seeded with the
        // closest facet of the previous sample in its row (neighboring
        // samples often share it). A seed never changes a result, so rows,
        // threads and seeds leave every map identical.
        let row = grid.dimensions[0] as usize;
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if parallel {
            match provenance {
                Some(provenance) => values
                    .par_chunks_mut(row)
                    .zip(provenance.par_chunks_mut(row))
                    .enumerate()
                    .for_each(|(row_index, (values, triangles))| {
                        let mut seed = u32::MAX;
                        let first = row_index * row;
                        for (offset, (value, triangle)) in
                            values.iter_mut().zip(triangles.iter_mut()).enumerate()
                        {
                            let sample = self.sample(grid, (first + offset) as u32, sign, seed);
                            *value = sample.0;
                            *triangle = sample.1;
                            seed = sample.2;
                        }
                    }),
                None => values
                    .par_chunks_mut(row)
                    .enumerate()
                    .for_each(|(row_index, values)| {
                        let mut seed = u32::MAX;
                        let first = row_index * row;
                        for (offset, value) in values.iter_mut().enumerate() {
                            let sample = self.sample(grid, (first + offset) as u32, sign, seed);
                            *value = sample.0;
                            seed = sample.2;
                        }
                    }),
            }
            return;
        }
        #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
        let _ = parallel;

        // Each map starts unseeded; no result from a previous request is
        // retained or reused.
        let mut seed = u32::MAX;
        match provenance {
            Some(provenance) => {
                for (index, (value, triangle)) in
                    values.iter_mut().zip(provenance.iter_mut()).enumerate()
                {
                    let sample = self.sample(grid, index as u32, sign, seed);
                    *value = sample.0;
                    *triangle = sample.1;
                    seed = sample.2;
                }
            }
            None => {
                for (index, value) in values.iter_mut().enumerate() {
                    let sample = self.sample(grid, index as u32, sign, seed);
                    *value = sample.0;
                    seed = sample.2;
                }
            }
        }
    }

    fn sample(
        &self,
        grid: DistanceGrid,
        index: u32,
        sign: DistanceMapSign,
        seed: u32,
    ) -> (f32, u32, u32) {
        let [x, y, z] = grid
            .coordinates(index)
            .expect("distance-map kernel only receives validated indices");
        let point64 = grid
            .point(x, y, z)
            .expect("distance-map kernel only receives validated coordinates");
        let point = Vec3::from_array(std::array::from_fn(|axis| {
            ((point64[axis] - self.normalization_origin[axis]) / self.normalization_scale) as f32
        }));
        // f32 normalization can make distinct source facets indistinguishable.
        // Select the true closest source facet in f64, using the documented
        // lowest-index tie-break, rather than merely refining an f32 choice.
        let (closest, slot) = self.source_distance_tree.closest_seeded(point64, seed);
        let closest_triangle = closest.triangle;
        let distance = closest.result.value;
        let oriented_negative = closest.result.negative;
        if distance == 0.0 || sign == DistanceMapSign::Unsigned {
            return (distance, closest_triangle, slot);
        }
        let inside = match sign {
            DistanceMapSign::Unsigned => false,
            DistanceMapSign::EvenOdd => self.query.contains(point, FillRule::EvenOdd),
            DistanceMapSign::NonZero => self.query.winding_number(point) != 0,
            DistanceMapSign::OrientedSheet => oriented_negative,
        };
        (
            if inside { -distance } else { distance },
            closest_triangle,
            slot,
        )
    }
}

/// Cold convenience path.  Preparing explicitly and calling
/// [`PreparedDistanceMesh::distance_map`] is exactly equal, not approximately
/// equal, when the same request is used.
pub fn distance_map(
    mesh: &Mesh,
    request: DistanceMapRequest,
) -> Result<DistanceMap, DistanceMapError> {
    PreparedDistanceMesh::new_with_limits(mesh, request.preparation_limits)?.distance_map(request)
}

impl Mesh {
    pub fn prepare_distance_map(&self) -> Result<PreparedDistanceMesh, DistanceMapError> {
        PreparedDistanceMesh::new(self)
    }

    pub fn distance_map(
        &self,
        request: DistanceMapRequest,
    ) -> Result<DistanceMap, DistanceMapError> {
        distance_map(self, request)
    }
}

/// Validation, resource, and allocation failures for distance maps.
#[derive(Debug, thiserror::Error)]
pub enum DistanceMapError {
    #[error("distance-map dimensions must all be non-zero, got {dimensions:?}")]
    InvalidDimensions { dimensions: [u32; 3] },
    #[error("distance-map sample-count arithmetic overflowed")]
    SampleCountOverflow,
    #[error("distance map requires {requested} samples, above limit {limit}")]
    SampleLimit { requested: u64, limit: u64 },
    #[error("distance map requires {requested} samples, above the u32 indexing limit {limit}")]
    U32SampleLimit { requested: u64, limit: u64 },
    #[error("distance map requires {requested} addressable samples, above limit {limit}")]
    AddressSpaceLimit { requested: u64, limit: u64 },
    #[error("invalid finite ordered distance-map bounds: min={min:?}, max={max:?}")]
    InvalidBounds { min: [f64; 3], max: [f64; 3] },
    #[error("mesh-bounds padding must be finite and non-negative, got {padding}")]
    InvalidPadding { padding: f64 },
    #[error("distance-map bounds cannot be represented as finite f32 query coordinates")]
    BoundsNotRepresentableAsF32,
    #[error("validated source mesh could not be represented in normalized query coordinates")]
    NormalizationFailed,
    #[error("distance map requires conservative work {requested}, above limit {limit}")]
    WorkLimit { requested: u64, limit: u64 },
    #[error("distance map requires peak workspace {requested} bytes, above limit {limit}")]
    WorkspaceLimit { requested: u64, limit: u64 },
    #[error("source has {requested} vertices, above preparation limit {limit}")]
    PreparationVertexLimit { requested: u64, limit: u64 },
    #[error("source has {requested} triangles, above preparation limit {limit}")]
    PreparationTriangleLimit { requested: u64, limit: u64 },
    #[error("source preparation requires {requested} bytes, above limit {limit}")]
    PreparationWorkspaceLimit { requested: u64, limit: u64 },
    #[error("source exceeds u32 indexing: vertices={vertices}, triangles={triangles}")]
    SourceIndexLimit { vertices: u64, triangles: u64 },
    #[error("{resource} arithmetic overflowed")]
    ArithmeticOverflow { resource: &'static str },
    #[error("allocation for {buffer} ({bytes} bytes) failed")]
    AllocationFailed { buffer: &'static str, bytes: u64 },
}

fn validate_sample_count(
    dimensions: [u32; 3],
    limits: DistanceMapLimits,
) -> Result<u64, DistanceMapError> {
    let count = grid_sample_count(dimensions)?;
    if count > limits.max_samples {
        return Err(DistanceMapError::SampleLimit {
            requested: count,
            limit: limits.max_samples,
        });
    }
    if count > u32::MAX as u64 {
        return Err(DistanceMapError::U32SampleLimit {
            requested: count,
            limit: u32::MAX as u64,
        });
    }
    Ok(count)
}

fn grid_sample_count(dimensions: [u32; 3]) -> Result<u64, DistanceMapError> {
    if dimensions.contains(&0) {
        return Err(DistanceMapError::InvalidDimensions { dimensions });
    }
    u64::from(dimensions[0])
        .checked_mul(u64::from(dimensions[1]))
        .and_then(|count| count.checked_mul(u64::from(dimensions[2])))
        .ok_or(DistanceMapError::SampleCountOverflow)
}

fn resolve_bounds(
    mesh_bounds: Bounds,
    domain: DistanceMapDomain,
) -> Result<([f64; 3], [f64; 3]), DistanceMapError> {
    let (min, max) = match domain {
        DistanceMapDomain::Explicit { min, max } => (min, max),
        DistanceMapDomain::MeshBounds { padding } => {
            if !padding.is_finite() || padding < 0.0 {
                return Err(DistanceMapError::InvalidPadding { padding });
            }
            let source_min = mesh_bounds.min.as_dvec3().to_array();
            let source_max = mesh_bounds.max.as_dvec3().to_array();
            (
                source_min.map(|value| value - padding),
                source_max.map(|value| value + padding),
            )
        }
    };
    if !(0..3).all(|axis| min[axis].is_finite() && max[axis].is_finite() && min[axis] <= max[axis])
    {
        return Err(DistanceMapError::InvalidBounds { min, max });
    }
    Ok((min, max))
}

fn make_grid(min: [f64; 3], max: [f64; 3], dimensions: [u32; 3]) -> DistanceGrid {
    let mut origin = min;
    let mut step = [0.0; 3];
    for (axis, (&dimension, step_slot)) in dimensions.iter().zip(step.iter_mut()).enumerate() {
        if dimension == 1 {
            // A singleton axis samples the center, avoiding an arbitrary bias
            // toward either face of a non-zero requested interval.
            origin[axis] = min[axis] + (max[axis] - min[axis]) * 0.5;
        } else {
            *step_slot = (max[axis] - min[axis]) / f64::from(dimension - 1);
        }
    }
    DistanceGrid {
        origin,
        step,
        dimensions,
    }
}

fn validate_normalized_grid_bounds(
    grid: DistanceGrid,
    normalization_origin: [f64; 3],
    normalization_scale: f64,
) -> Result<(), DistanceMapError> {
    for (axis, &normalization_axis_origin) in normalization_origin.iter().enumerate() {
        let last = grid.origin[axis]
            + grid.step[axis] * f64::from(grid.dimensions[axis].saturating_sub(1));
        for coordinate in [grid.origin[axis], last] {
            let normalized = (coordinate - normalization_axis_origin) / normalization_scale;
            if !(normalized as f32).is_finite() {
                return Err(DistanceMapError::BoundsNotRepresentableAsF32);
            }
        }
    }
    Ok(())
}

fn coordinate_diagnostics(
    grid: DistanceGrid,
    normalization_origin: [f64; 3],
    normalization_scale: f64,
) -> (f64, [bool; 3]) {
    let mut max_error = 0.0_f64;
    let mut collapsed = [false; 3];
    for (axis, collapsed_axis) in collapsed.iter_mut().enumerate() {
        let mut previous = None;
        for coordinate in 0..grid.dimensions[axis] {
            let exact = grid.origin[axis] + grid.step[axis] * f64::from(coordinate);
            let rounded = ((exact - normalization_origin[axis]) / normalization_scale) as f32;
            let reconstructed =
                f64::from(rounded).mul_add(normalization_scale, normalization_origin[axis]);
            max_error = max_error.max((reconstructed - exact).abs());
            // Numeric equality intentionally canonicalizes signed zero: two
            // coordinates that underflow to -0.0 and +0.0 are the same f32
            // query position. Validation guarantees NaN cannot reach here.
            if previous == Some(rounded) {
                *collapsed_axis = true;
            }
            previous = Some(rounded);
        }
    }
    (max_error, collapsed)
}

fn sign_reliability(
    sign: DistanceMapSign,
    topology: &TopologyReport,
    has_duplicates: bool,
) -> DistanceSignReliability {
    if sign == DistanceMapSign::Unsigned {
        return DistanceSignReliability::Unsigned;
    }
    if sign == DistanceMapSign::OrientedSheet {
        return DistanceSignReliability::LocalOrientedSheet;
    }
    if topology.degenerate_triangles != 0 {
        DistanceSignReliability::DegenerateSurface
    } else if has_duplicates {
        DistanceSignReliability::DuplicateSurface
    } else if topology.non_manifold_edges != 0 {
        DistanceSignReliability::NonManifoldSurface
    } else if topology.boundary_edges != 0 {
        DistanceSignReliability::OpenSurface
    } else if topology.orientation_conflicts != 0 {
        DistanceSignReliability::OrientationConflict
    } else {
        DistanceSignReliability::ClosedManifoldTopology
    }
}

fn parallel_worker_count(sample_count: usize, triangle_count: usize) -> u32 {
    let expensive_medium_grid = sample_count >= EXPENSIVE_PARALLEL_SAMPLE_THRESHOLD
        && sample_count.saturating_mul(triangle_count) >= EXPENSIVE_PARALLEL_WORK_THRESHOLD;
    if sample_count < PARALLEL_SAMPLE_THRESHOLD && !expensive_medium_grid {
        return 1;
    }
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    {
        rayon::current_num_threads().max(1) as u32
    }
    #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
    {
        1
    }
}

fn try_filled_vec<T: Clone>(
    len: usize,
    value: T,
    buffer: &'static str,
) -> Result<Vec<T>, DistanceMapError> {
    let bytes = (len as u64).checked_mul(size_of::<T>() as u64).ok_or(
        DistanceMapError::ArithmeticOverflow {
            resource: "allocation bytes",
        },
    )?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| DistanceMapError::AllocationFailed { buffer, bytes })?;
    values.resize(len, value);
    Ok(values)
}

fn try_vec_with_capacity<T>(
    capacity: usize,
    buffer: &'static str,
) -> Result<Vec<T>, DistanceMapError> {
    let bytes = (capacity as u64).checked_mul(size_of::<T>() as u64).ok_or(
        DistanceMapError::ArithmeticOverflow {
            resource: "allocation bytes",
        },
    )?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(|_| DistanceMapError::AllocationFailed { buffer, bytes })?;
    Ok(values)
}

fn duplicate_triangle_summary(mesh: &Mesh) -> Result<(usize, usize), DistanceMapError> {
    let mut keys = try_vec_with_capacity(mesh.triangle_count(), "duplicate triangle keys")?;
    for &[a, b, c] in mesh.triangles() {
        let mut sorted = [a, b, c];
        sorted.sort_unstable();
        let inversions = usize::from(a > b) + usize::from(a > c) + usize::from(b > c);
        keys.push((sorted, inversions & 1 != 0));
    }
    keys.sort_unstable();
    let mut same = 0;
    let mut reversed = 0;
    let mut offset = 0;
    while offset < keys.len() {
        let first_orientation = keys[offset].1;
        let mut end = offset + 1;
        while end < keys.len() && keys[end].0 == keys[offset].0 {
            if keys[end].1 == first_orientation {
                same += 1;
            } else {
                reversed += 1;
            }
            end += 1;
        }
        offset = end;
    }
    Ok((same, reversed))
}

/// The closest source facet minimizes the exact squared distance, with
/// ties resolved by the lowest source index. The tree prunes only against
/// an upper bound on the selected candidate's squared distance.
#[derive(Debug)]
struct SourceDistanceTree {
    tree: ExactTriangleTree,
}

impl SourceDistanceTree {
    fn new(mesh: &Mesh) -> Result<Self, DistanceMapError> {
        let tree = ExactTriangleTree::new(mesh.vertices(), mesh.triangles()).map_err(|error| {
            DistanceMapError::AllocationFailed {
                buffer: error.buffer,
                bytes: error.bytes,
            }
        })?;
        Ok(Self { tree })
    }

    fn acceleration_byte_size(&self) -> u64 {
        self.tree.byte_size()
    }

    /// The closest source facet and its slot. `seed` is a slot returned by
    /// an earlier search (or `u32::MAX`); it only seeds the search.
    fn closest_seeded(&self, point: [f64; 3], seed: u32) -> (SourceProjection, u32) {
        self.tree
            .closest(point, seed, true, |triangle, [a, b, c]| {
                project_source_triangle(point, triangle, a, b, c)
            })
            .expect("a prepared source has at least one triangle")
    }
}

fn project_source_triangle(
    point: [f64; 3],
    triangle: u32,
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> SourceProjection {
    SourceProjection {
        triangle,
        point,
        corners: [a, b, c].map(|v| v.map(|x| x as f32)),
        result: exact::project(point, [a, b, c]),
    }
}

#[derive(Clone, Copy, Debug)]
struct SourceProjection {
    triangle: u32,
    point: [f64; 3],
    corners: [[f32; 3]; 3],
    result: exact::Distance,
}

impl ClosestCandidate for SourceProjection {
    fn distance_squared_upper(&self) -> f64 {
        self.result.upper_squared
    }

    fn precedes(&self, other: &Self) -> bool {
        if self.triangle == other.triangle || self.result.lower_squared > other.result.upper_squared {
            return false;
        }
        if self.result.upper_squared < other.result.lower_squared {
            return true;
        }
        if self.result.feature.same(&self.corners, other.result.feature, &other.corners) {
            return self.triangle < other.triangle;
        }
        let widen = |v: [f32; 3]| v.map(f64::from);
        exact::compare(self.point, self.corners.map(widen), other.corners.map(widen))
            .then_with(|| self.triangle.cmp(&other.triangle))
            .is_lt()
    }
}

#[cfg(test)]
mod coherent_seed_tests {
    use super::*;
    use crate::primitives;

    #[test]
    fn every_source_seed_preserves_distance_winner_and_orientation() {
        let mesh = primitives::cube(2.0).unwrap();
        let tree = SourceDistanceTree::new(&mesh).unwrap();
        for x in -5..=5 {
            for y in -5..=5 {
                for z in -5..=5 {
                    let point = [f64::from(x) * 0.3, f64::from(y) * 0.3, f64::from(z) * 0.3];
                    let scan = (0..mesh.triangle_count() as u32)
                        .map(|triangle| {
                            let [a, b, c] = mesh.triangle_vertices(triangle).map(|vertex| vertex.as_dvec3().to_array());
                            project_source_triangle(point, triangle, a, b, c)
                        })
                        .reduce(|best, candidate| {
                            if candidate.precedes(&best) { candidate } else { best }
                        })
                        .unwrap();
                    for seed in (0..mesh.triangle_count() as u32).chain([u32::MAX]) {
                        let (actual, _) = tree.closest_seeded(point, seed);
                        assert_eq!(actual.triangle, scan.triangle);
                        assert_eq!(actual.result.value.to_bits(), scan.result.value.to_bits());
                        assert_eq!(actual.result.negative, scan.result.negative);
                    }
                }
            }
        }
    }
}
