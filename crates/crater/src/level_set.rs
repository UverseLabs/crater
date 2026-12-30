//! Deterministic meshing of arbitrary scalar fields on rectilinear grids.
//!
//! The public contract is deliberately independent from BoolCompute's Boolean
//! signed-distance implementation. Callers provide finite scalar samples;
//! values strictly below the requested isovalue are the negative/inside side.
//! Extracted triangles point from the negative side toward the positive side.
//!
//! A fixed Freudenthal six-tetrahedra decomposition gives adjacent cells the
//! same shared-face diagonal. This avoids the incompatible face decisions of
//! independently resolved marching-cubes cases. It does not promise that an
//! arbitrary sampled field is manifold: the measured [`TopologyReport`] is
//! returned with every result.
//!
//! Crossings within 0.5% of a lattice endpoint are moved to that geometric
//! margin. This bounded sub-cell perturbation keeps distinct edge crossings
//! representable after conversion to the library's f32 mesh format, including
//! exact-isovalue lattice vertices and translated small-scale grids.

use std::collections::HashMap;
use std::mem::size_of;
use std::time::Duration;

use glam::DVec3;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
use thiserror::Error;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
use rayon::prelude::*;

use crate::topology::triangle_is_degenerate_coordinates;

mod lattice;
use crate::{Bounds, Mesh, TopologyReport};

const TETRAHEDRA: [[usize; 4]; 6] = [
    [0, 1, 3, 7],
    [0, 1, 5, 7],
    [0, 2, 3, 7],
    [0, 2, 6, 7],
    [0, 4, 5, 7],
    [0, 4, 6, 7],
];
const TETRAHEDRON_EDGES: [[usize; 2]; 6] = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]];
const MIN_CROSSING_FRACTION: f64 = 5.0e-3;
/// Meshes with at least this many triangles get the parallel bucketed
/// topology report, used when an orientation is not the generic one.
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const PARALLEL_TOPOLOGY_TRIANGLES: usize = 1 << 17;

/// Explicit ceilings for all large logical allocations owned by level-set
/// sampling, extraction, and topology auditing.
///
/// Allocator bookkeeping, spare capacity chosen by the allocator, the final
/// `Mesh` wrapper allocation, and content hashing are not included in
/// `max_workspace_bytes`. Every variable-size buffer directly created by this
/// module is nevertheless reserved fallibly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LevelSetLimits {
    pub max_grid_samples: usize,
    pub max_grid_cells: usize,
    pub max_output_vertices: usize,
    pub max_output_triangles: usize,
    /// Conservative peak logical bytes retained by this module.
    pub max_workspace_bytes: usize,
}

impl Default for LevelSetLimits {
    fn default() -> Self {
        Self {
            max_grid_samples: 256 * 256 * 256,
            max_grid_cells: 255 * 255 * 255,
            max_output_vertices: 20_000_000,
            max_output_triangles: 40_000_000,
            #[cfg(target_arch = "wasm32")]
            max_workspace_bytes: 384 * 1024 * 1024,
            #[cfg(not(target_arch = "wasm32"))]
            max_workspace_bytes: 2 * 1024 * 1024 * 1024,
        }
    }
}

/// Meshing controls. Grid dimensions count samples rather than cells.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LevelSetOptions {
    pub iso_value: f64,
    /// Maximum samples passed to one batched callback invocation.
    pub batch_size: usize,
    pub limits: LevelSetLimits,
}

impl Default for LevelSetOptions {
    fn default() -> Self {
        Self {
            iso_value: 0.0,
            batch_size: 16_384,
            limits: LevelSetLimits::default(),
        }
    }
}

/// A finite axis-aligned rectilinear sampling grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LevelSetGrid {
    bounds: Bounds,
    dimensions: [u32; 3],
}

impl LevelSetGrid {
    /// Constructs a grid from exact sample counts on each axis.
    pub fn from_dimensions(bounds: Bounds, dimensions: [u32; 3]) -> LevelSetResult<Self> {
        validate_bounds(bounds)?;
        if dimensions.into_iter().any(|dimension| dimension < 2) {
            return Err(LevelSetError::InvalidDimensions { dimensions });
        }
        checked_product(dimensions)?;
        checked_product(dimensions.map(|dimension| dimension - 1))?;
        Ok(Self { bounds, dimensions })
    }

    /// Constructs a grid whose actual spacing is no larger than the requested
    /// per-axis spacing while retaining the supplied bounds exactly.
    pub fn from_spacing(bounds: Bounds, spacing: [f64; 3]) -> LevelSetResult<Self> {
        validate_bounds(bounds)?;
        if spacing
            .into_iter()
            .any(|value| !value.is_finite() || value <= 0.0)
        {
            return Err(LevelSetError::InvalidSpacing { spacing });
        }
        let extent = bounds.max.as_dvec3() - bounds.min.as_dvec3();
        let dimensions: [Option<u32>; 3] = std::array::from_fn(|axis| {
            let cells = (component(extent, axis) / spacing[axis]).ceil();
            if !cells.is_finite() || cells > f64::from(u32::MAX - 1) {
                None
            } else {
                Some(cells.max(1.0) as u32 + 1)
            }
        });
        let [Some(x), Some(y), Some(z)] = dimensions else {
            return Err(LevelSetError::CapacityOverflow);
        };
        let dimensions = [x, y, z];
        Self::from_dimensions(bounds, dimensions)
    }

    /// Uniform-spacing convenience constructor.
    pub fn from_uniform_spacing(bounds: Bounds, spacing: f64) -> LevelSetResult<Self> {
        Self::from_spacing(bounds, [spacing; 3])
    }

    pub const fn bounds(self) -> Bounds {
        self.bounds
    }

    pub const fn dimensions(self) -> [u32; 3] {
        self.dimensions
    }

    pub fn spacing(self) -> [f64; 3] {
        self.step().to_array()
    }

    pub fn sample_count(self) -> usize {
        // Constructors prove this multiplication is representable.
        self.dimensions
            .into_iter()
            .map(|dimension| dimension as usize)
            .product()
    }

    pub fn cell_count(self) -> usize {
        self.dimensions
            .into_iter()
            .map(|dimension| (dimension - 1) as usize)
            .product()
    }

    /// Returns one callback-space position in x-major linear order.
    pub fn sample_position(self, index: usize) -> Option<[f64; 3]> {
        (index < self.sample_count()).then(|| self.position(index).to_array())
    }

    /// The f64 world minimum and extent the CPU maps normalized vertices with.
    #[cfg(feature = "gpu-core")]
    pub(crate) fn world_min_extent(self) -> ([f64; 3], [f64; 3]) {
        (self.min().to_array(), self.extent().to_array())
    }

    /// The normalized lattice coordinates of one axis, as
    /// `normalized_position` computes them.
    #[cfg(feature = "gpu-core")]
    pub(crate) fn normalized_axis(self, axis: usize) -> Vec<f64> {
        let cells = f64::from(self.dimensions[axis] - 1);
        (0..self.dimensions[axis])
            .map(|index| index as f64 / cells)
            .collect()
    }

    fn min(self) -> DVec3 {
        self.bounds.min.as_dvec3()
    }

    fn extent(self) -> DVec3 {
        self.bounds.max.as_dvec3() - self.bounds.min.as_dvec3()
    }

    fn step(self) -> DVec3 {
        let [width, height, depth] = self.dimensions;
        self.extent()
            / DVec3::new(
                f64::from(width - 1),
                f64::from(height - 1),
                f64::from(depth - 1),
            )
    }

    fn position(self, index: usize) -> DVec3 {
        let width = self.dimensions[0] as usize;
        let height = self.dimensions[1] as usize;
        let x = index % width;
        let y = (index / width) % height;
        let z = index / (width * height);
        self.min() + self.step() * DVec3::new(x as f64, y as f64, z as f64)
    }

    fn normalized_position(self, index: u32) -> DVec3 {
        let width = self.dimensions[0] as usize;
        let height = self.dimensions[1] as usize;
        let index = index as usize;
        let x = index % width;
        let y = (index / width) % height;
        let z = index / (width * height);
        DVec3::new(
            x as f64 / f64::from(self.dimensions[0] - 1),
            y as f64 / f64::from(self.dimensions[1] - 1),
            z as f64 / f64::from(self.dimensions[2] - 1),
        )
    }
}

/// Sampling origin reported independently from extraction reuse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LevelSetSamplingPath {
    DenseSamples,
    ScalarCallback,
    BatchedCallback,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LevelSetSamplingMetrics {
    pub path: LevelSetSamplingPath,
    pub sample_count: usize,
    pub callback_invocations: usize,
    pub callback_batches: usize,
    pub minimum_value: f64,
    pub maximum_value: f64,
    pub elapsed: Duration,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LevelSetExtractionCounts {
    pub visited_cells: usize,
    pub intersected_cells: usize,
    pub polygonized_tetrahedra: usize,
    pub output_vertices: usize,
    pub output_triangles: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LevelSetMetrics {
    /// Metrics for creation of the retained samples. This remains available on
    /// prepared extractions but is not charged to their call latency.
    pub source_sampling: LevelSetSamplingMetrics,
    pub reused_prepared_samples: bool,
    pub sampling_time_this_call: Duration,
    pub extraction_time: Duration,
    pub topology_time: Duration,
    pub counts: LevelSetExtractionCounts,
}

/// Extracted geometry plus measured, non-certifying topology diagnostics.
#[derive(Clone, Debug)]
pub struct LevelSetMesh {
    pub mesh: Mesh,
    pub topology: TopologyReport,
    pub metrics: LevelSetMetrics,
}

/// Reusable validated dense samples. Extracting another isovalue never invokes
/// the caller again and preserves bit-identical results for equal isovalues.
#[derive(Clone, Debug)]
pub struct PreparedLevelSet {
    grid: LevelSetGrid,
    samples: Vec<f64>,
    /// The sample range of every 4 x 4 x 4 cell block.
    blocks: lattice::CellBlocks,
    sampling: LevelSetSamplingMetrics,
}

impl PreparedLevelSet {
    /// Copies an x-major dense sample array into reusable storage.
    pub fn from_dense_samples(
        grid: LevelSetGrid,
        samples: &[f64],
        limits: LevelSetLimits,
    ) -> LevelSetResult<Self> {
        validate_grid_limits(grid, limits)?;
        let expected = grid.sample_count();
        if samples.len() != expected {
            return Err(LevelSetError::SampleCountMismatch {
                count: samples.len(),
                expected,
            });
        }
        check_workspace(prepared_bytes(grid)?, limits)?;
        let started = Instant::now();
        let mut retained = reserved_vec(expected)?;
        let mut minimum = f64::INFINITY;
        let mut maximum = f64::NEG_INFINITY;
        for (index, &value) in samples.iter().enumerate() {
            validate_sample(grid, index, value)?;
            minimum = minimum.min(value);
            maximum = maximum.max(value);
            retained.push(value);
        }
        let blocks = lattice::CellBlocks::new(grid, &retained).ok_or(LevelSetError::AllocationFailed)?;
        Ok(Self {
            grid,
            samples: retained,
            blocks,
            sampling: LevelSetSamplingMetrics {
                path: LevelSetSamplingPath::DenseSamples,
                sample_count: expected,
                callback_invocations: 0,
                callback_batches: 0,
                minimum_value: minimum,
                maximum_value: maximum,
                elapsed: started.elapsed(),
            },
        })
    }

    /// Samples one point per callback invocation.
    pub fn from_scalar_callback<F>(
        grid: LevelSetGrid,
        limits: LevelSetLimits,
        mut callback: F,
    ) -> LevelSetResult<Self>
    where
        F: FnMut([f64; 3]) -> f64,
    {
        validate_grid_limits(grid, limits)?;
        let sample_count = grid.sample_count();
        check_workspace(prepared_bytes(grid)?, limits)?;
        let started = Instant::now();
        let mut samples = reserved_vec(sample_count)?;
        let mut minimum = f64::INFINITY;
        let mut maximum = f64::NEG_INFINITY;
        for index in 0..sample_count {
            let value = callback(grid.position(index).to_array());
            validate_sample(grid, index, value)?;
            minimum = minimum.min(value);
            maximum = maximum.max(value);
            samples.push(value);
        }
        let blocks = lattice::CellBlocks::new(grid, &samples).ok_or(LevelSetError::AllocationFailed)?;
        Ok(Self {
            grid,
            samples,
            blocks,
            sampling: LevelSetSamplingMetrics {
                path: LevelSetSamplingPath::ScalarCallback,
                sample_count,
                callback_invocations: sample_count,
                callback_batches: sample_count,
                minimum_value: minimum,
                maximum_value: maximum,
                elapsed: started.elapsed(),
            },
        })
    }

    /// Samples contiguous x-major chunks. Every output slot is initialized to
    /// NaN before the callback, making a partially written batch a checked
    /// `NonFiniteSample` error rather than stale data.
    pub fn from_batched_callback<F>(
        grid: LevelSetGrid,
        batch_size: usize,
        limits: LevelSetLimits,
        mut callback: F,
    ) -> LevelSetResult<Self>
    where
        F: FnMut(&[[f64; 3]], &mut [f64]),
    {
        validate_grid_limits(grid, limits)?;
        if batch_size == 0 {
            return Err(LevelSetError::InvalidBatchSize);
        }
        let sample_count = grid.sample_count();
        let batch_capacity = batch_size.min(sample_count);
        let workspace = checked_sum(&[
            prepared_bytes(grid)?,
            checked_bytes::<[f64; 3]>(batch_capacity)?,
            checked_bytes::<f64>(batch_capacity)?,
        ])?;
        check_workspace(workspace, limits)?;
        let started = Instant::now();
        let mut samples = reserved_vec(sample_count)?;
        let mut positions = reserved_vec(batch_capacity)?;
        let mut values = reserved_vec(batch_capacity)?;
        let mut minimum = f64::INFINITY;
        let mut maximum = f64::NEG_INFINITY;
        let mut callback_batches = 0_usize;
        let mut offset = 0_usize;
        while offset < sample_count {
            let count = (sample_count - offset).min(batch_size);
            positions.clear();
            values.clear();
            positions.extend((offset..offset + count).map(|index| grid.position(index).to_array()));
            values.resize(count, f64::NAN);
            callback(&positions, &mut values);
            callback_batches = callback_batches
                .checked_add(1)
                .ok_or(LevelSetError::CapacityOverflow)?;
            for (local, &value) in values.iter().enumerate() {
                let index = offset + local;
                validate_sample(grid, index, value)?;
                minimum = minimum.min(value);
                maximum = maximum.max(value);
                samples.push(value);
            }
            offset += count;
        }
        let blocks = lattice::CellBlocks::new(grid, &samples).ok_or(LevelSetError::AllocationFailed)?;
        Ok(Self {
            grid,
            samples,
            blocks,
            sampling: LevelSetSamplingMetrics {
                path: LevelSetSamplingPath::BatchedCallback,
                sample_count,
                callback_invocations: callback_batches,
                callback_batches,
                minimum_value: minimum,
                maximum_value: maximum,
                elapsed: started.elapsed(),
            },
        })
    }

    pub const fn grid(&self) -> LevelSetGrid {
        self.grid
    }

    pub fn samples(&self) -> &[f64] {
        &self.samples
    }

    pub const fn sampling_metrics(&self) -> LevelSetSamplingMetrics {
        self.sampling
    }

    /// Extracts one isovalue without resampling the field.
    pub fn extract(&self, options: LevelSetOptions) -> LevelSetResult<LevelSetMesh> {
        self.extract_internal(options, true, false)
    }

    /// [`Self::extract`] by the frozen one-thread implementation, kept as the
    /// reference that the parallel path must equal bit for bit.
    #[doc(hidden)]
    pub fn extract_reference(&self, options: LevelSetOptions) -> LevelSetResult<LevelSetMesh> {
        self.extract_internal(options, true, true)
    }

    /// Phase timings of one [`Self::extract`] (or, with `reference`,
    /// [`Self::extract_reference`]) call, in milliseconds.
    #[doc(hidden)]
    #[cfg(not(target_arch = "wasm32"))]
    pub fn extract_phase_times(
        &self,
        options: LevelSetOptions,
        reference: bool,
    ) -> LevelSetResult<Vec<(&'static str, f64)>> {
        let mut phases = Vec::new();
        let mut last = Instant::now();
        let mut mark = |phase: &'static str| {
            let now = Instant::now();
            phases.push((phase, (now - last).as_secs_f64() * 1.0e3));
            last = now;
        };
        validate_options(self.grid, options)?;
        if !reference {
            let extracted = lattice::extract(
                self.grid,
                &self.samples,
                &self.blocks,
                options.iso_value,
                options.limits,
                &mut mark,
            )
            .ok_or(LevelSetError::NoSurface)?;
            let mesh = Mesh::from_boolean_output(extracted.vertices, extracted.triangles, Default::default(), None);
            mark("mesh");
            let topology = match extracted.topology {
                Some(topology) => topology,
                None => topology_report(&mesh, self.samples.len(), options.limits)?,
            };
            mark("topology");
            drop((mesh, topology));
            mark("drop");
            return Ok(phases);
        }
        let (normalized_vertices, triangles, _) =
            extract_surface_sequential(self.grid, &self.samples, options.iso_value, options.limits)?;
        mark("extraction");
        let vertices = self.world_vertices(normalized_vertices)?;
        mark("world vertices");
        let mesh = Mesh::new(vertices, triangles).map_err(|error| LevelSetError::MeshConstruction {
            message: error.to_string(),
        })?;
        mark("mesh");
        let topology = topology_report_fallible(&mesh, self.samples.len(), options.limits)?;
        mark("topology");
        drop((mesh, topology));
        mark("drop");
        Ok(phases)
    }

    /// The validation [`Self::extract`] performs before any extraction work.
    #[cfg(feature = "gpu-core")]
    pub(crate) fn validate_extract(&self, options: LevelSetOptions) -> LevelSetResult<()> {
        validate_options(self.grid, options)
    }

    /// Whether [`Self::extract`] producing these final counts passes every
    /// later count and workspace check. The incremental extraction checks
    /// are monotone in the counts, so the final state decides them; when
    /// this is false the CPU path itself reports the exact error.
    pub(crate) fn output_within_limits(
        &self,
        vertices: usize,
        triangles: usize,
        limits: LevelSetLimits,
    ) -> bool {
        let fits = || -> LevelSetResult<()> {
            check_count(
                "output vertices",
                vertices,
                limits.max_output_vertices.min(u32::MAX as usize),
            )?;
            check_count(
                "output triangles",
                triangles,
                limits.max_output_triangles.min(u32::MAX as usize),
            )?;
            let field = self.samples.len();
            check_extraction_workspace(field, vertices, triangles, vertices, limits)?;
            let extraction_base = checked_sum(&[
                checked_bytes::<f64>(field)?,
                checked_bytes::<[f64; 3]>(vertices)?,
                checked_bytes::<[u32; 3]>(triangles)?,
            ])?;
            check_workspace(
                checked_sum(&[extraction_base, checked_bytes::<[f32; 3]>(vertices)?])?,
                limits,
            )?;
            let edge_count = triangles
                .checked_mul(3)
                .ok_or(LevelSetError::CapacityOverflow)?;
            check_workspace(
                checked_sum(&[
                    checked_bytes::<f64>(field)?,
                    checked_bytes::<[f32; 3]>(vertices)?,
                    checked_bytes::<[u32; 3]>(triangles)?,
                    checked_bytes::<(u64, i8)>(edge_count)?,
                    checked_bytes::<u8>(vertices)?,
                ])?,
                limits,
            )
        };
        fits().is_ok()
    }

    /// Completes a GPU extraction into [`Self::extract`]'s result: the mesh
    /// is built the same way, and the topology report takes the structural
    /// counts the GPU measured (no Freudenthal extraction has non-manifold
    /// edges or unreferenced vertices) and `signed_volume`, the CPU's
    /// sequential sum of [`level_set_volume_term`] in triangle order.
    #[cfg(feature = "gpu-core")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn assemble_gpu_result(
        &self,
        vertices: Vec<[f32; 3]>,
        triangles: Vec<[u32; 3]>,
        counts: LevelSetExtractionCounts,
        boundary_edges: usize,
        orientation_conflicts: usize,
        degenerate_triangles: usize,
        signed_volume: f64,
        extraction_time: Duration,
        topology_time: Duration,
    ) -> LevelSetResult<LevelSetMesh> {
        // The GPU output is valid by construction: every index addresses an
        // emitted vertex, positions are finite (an infinite coordinate makes
        // the GPU path return the CPU error) and both lists are non-empty.
        // As for other internally generated meshes, the content fingerprint
        // (identical to `Mesh::new`'s) is computed lazily.
        debug_assert!(!vertices.is_empty() && !triangles.is_empty());
        debug_assert!(vertices.iter().flatten().all(|value| value.is_finite()));
        debug_assert!(
            triangles
                .iter()
                .flatten()
                .all(|&index| (index as usize) < vertices.len())
        );
        let mesh = Mesh::from_boolean_output(vertices, triangles, Default::default(), None);
        let topology = TopologyReport {
            vertex_count: mesh.vertex_count(),
            triangle_count: mesh.triangle_count(),
            degenerate_triangles,
            boundary_edges,
            non_manifold_edges: 0,
            orientation_conflicts,
            unreferenced_vertices: 0,
            signed_volume,
        };
        Ok(LevelSetMesh {
            mesh,
            topology,
            metrics: LevelSetMetrics {
                source_sampling: self.sampling,
                reused_prepared_samples: true,
                sampling_time_this_call: Duration::ZERO,
                extraction_time,
                topology_time,
                counts,
            },
        })
    }

    fn extract_internal(
        &self,
        options: LevelSetOptions,
        reused_prepared_samples: bool,
        reference: bool,
    ) -> LevelSetResult<LevelSetMesh> {
        validate_options(self.grid, options)?;
        let metrics = |extraction_time, topology_time, counts| LevelSetMetrics {
            source_sampling: self.sampling,
            reused_prepared_samples,
            sampling_time_this_call: if reused_prepared_samples {
                Duration::ZERO
            } else {
                self.sampling.elapsed
            },
            extraction_time,
            topology_time,
            counts,
        };
        let extraction_started = Instant::now();
        if !reference
            && let Some(extracted) = lattice::extract(
                self.grid,
                &self.samples,
                &self.blocks,
                options.iso_value,
                options.limits,
                &mut |_| {},
            )
            && self.output_within_limits(
                extracted.vertices.len(),
                extracted.triangles.len(),
                options.limits,
            )
        {
            // Valid by construction, as `Mesh::new` would find: both lists
            // are non-empty, every index addresses an emitted vertex and
            // every coordinate is finite. The content fingerprint is
            // computed lazily.
            let counts = extracted.counts;
            let mesh = Mesh::from_boolean_output(
                extracted.vertices,
                extracted.triangles,
                Default::default(),
                None,
            );
            let extraction_time = extraction_started.elapsed();
            let topology_started = Instant::now();
            let topology = match extracted.topology {
                Some(topology) => topology,
                None => topology_report(&mesh, self.samples.len(), options.limits)?,
            };
            return Ok(LevelSetMesh {
                mesh,
                topology,
                metrics: metrics(extraction_time, topology_started.elapsed(), counts),
            });
        }
        let (normalized_vertices, triangles, counts) =
            extract_surface_sequential(self.grid, &self.samples, options.iso_value, options.limits)?;
        let extraction_base = checked_sum(&[
            checked_bytes::<f64>(self.samples.len())?,
            checked_bytes::<[f64; 3]>(normalized_vertices.len())?,
            checked_bytes::<[u32; 3]>(triangles.len())?,
        ])?;
        let mapped_peak = checked_sum(&[
            extraction_base,
            checked_bytes::<[f32; 3]>(normalized_vertices.len())?,
        ])?;
        check_workspace(mapped_peak, options.limits)?;
        let vertices = self.world_vertices(normalized_vertices)?;
        let mesh = Mesh::new(vertices, triangles).map_err(|error| LevelSetError::MeshConstruction {
            message: error.to_string(),
        })?;
        let extraction_time = extraction_started.elapsed();

        let topology_started = Instant::now();
        let topology = topology_report_fallible(&mesh, self.samples.len(), options.limits)?;
        Ok(LevelSetMesh {
            mesh,
            topology,
            metrics: metrics(extraction_time, topology_started.elapsed(), counts),
        })
    }
}

impl PreparedLevelSet {
    /// The world `f32` positions of normalized vertices, in order.
    fn world_vertices(&self, normalized_vertices: Vec<[f64; 3]>) -> LevelSetResult<Vec<[f32; 3]>> {
        let mut vertices = reserved_vec(normalized_vertices.len())?;
        let min = self.grid.min();
        let extent = self.grid.extent();
        for position in &normalized_vertices {
            let world = (min + extent * DVec3::from_array(*position)).as_vec3();
            if !world.is_finite() {
                return Err(LevelSetError::OutputCoordinateOverflow);
            }
            vertices.push(world.to_array());
        }
        Ok(vertices)
    }
}

/// Cold scalar-callback convenience path. Preparing once and calling
/// [`PreparedLevelSet::extract`] is exactly geometry-equivalent.
pub fn mesh_level_set<F>(
    grid: LevelSetGrid,
    options: LevelSetOptions,
    callback: F,
) -> LevelSetResult<LevelSetMesh>
where
    F: FnMut([f64; 3]) -> f64,
{
    let prepared = PreparedLevelSet::from_scalar_callback(grid, options.limits, callback)?;
    prepared.extract_internal(options, false, false)
}

/// Cold batched-callback convenience path.
pub fn mesh_level_set_batched<F>(
    grid: LevelSetGrid,
    options: LevelSetOptions,
    callback: F,
) -> LevelSetResult<LevelSetMesh>
where
    F: FnMut(&[[f64; 3]], &mut [f64]),
{
    let prepared = PreparedLevelSet::from_batched_callback(
        grid,
        options.batch_size,
        options.limits,
        callback,
    )?;
    prepared.extract_internal(options, false, false)
}

#[derive(Clone, Debug, Error, PartialEq)]
pub enum LevelSetError {
    #[error("level-set bounds must contain finite coordinates with min strictly below max")]
    InvalidBounds,
    #[error("level-set dimensions {dimensions:?} must each be at least two")]
    InvalidDimensions { dimensions: [u32; 3] },
    #[error("level-set spacing {spacing:?} must be finite and strictly positive")]
    InvalidSpacing { spacing: [f64; 3] },
    #[error("level-set isovalue must be finite")]
    InvalidIsoValue,
    #[error("level-set batch size must be greater than zero")]
    InvalidBatchSize,
    #[error("dense field contains {count} samples, expected {expected}")]
    SampleCountMismatch { count: usize, expected: usize },
    #[error("scalar sample {index} at {position:?} is not finite")]
    NonFiniteSample { index: usize, position: [f64; 3] },
    #[error("{resource} requires {required} entries, exceeding the configured limit {limit}")]
    CountLimitExceeded {
        resource: &'static str,
        required: usize,
        limit: usize,
    },
    #[error(
        "level-set workspace requires at least {required} bytes, exceeding the configured limit {limit} bytes"
    )]
    WorkspaceLimitExceeded { required: usize, limit: usize },
    #[error("an integer capacity calculation overflowed")]
    CapacityOverflow,
    #[error("a level-set allocation could not be satisfied")]
    AllocationFailed,
    #[error("the requested isovalue does not cross any grid cell")]
    NoSurface,
    #[error("surface extraction produced a coordinate outside finite f32 range")]
    OutputCoordinateOverflow,
    #[error("mesh construction failed after checked extraction: {message}")]
    MeshConstruction { message: String },
}

pub type LevelSetResult<T> = Result<T, LevelSetError>;

#[derive(Clone, Copy)]
struct Crossing {
    index: u32,
    position: DVec3,
}

struct SurfaceBuffers {
    vertices: Vec<[f64; 3]>,
    triangles: Vec<[u32; 3]>,
    edges: HashMap<u64, u32>,
    counts: LevelSetExtractionCounts,
    field_samples: usize,
    limits: LevelSetLimits,
}

/// Where the polygonization of cells sends its crossings, triangles and
/// counts.
trait CrossingSink {
    fn intersected_cell(&mut self) -> LevelSetResult<()>;
    fn polygonized_tetrahedron(&mut self) -> LevelSetResult<()>;
    /// The vertex of the crossing on lattice edge `a`-`b` (in this
    /// direction when it is new).
    fn crossing(
        &mut self,
        grid: LevelSetGrid,
        a: u32,
        b: u32,
        value_a: f64,
        value_b: f64,
        iso_value: f64,
    ) -> LevelSetResult<Crossing>;
    fn triangle(&mut self, triangle: [u32; 3]) -> LevelSetResult<()>;
}

fn crossing_position(
    grid: LevelSetGrid,
    a: u32,
    b: u32,
    value_a: f64,
    value_b: f64,
    iso_value: f64,
) -> DVec3 {
    let interpolation = interpolation(value_a, value_b, iso_value);
    grid.normalized_position(a)
        .lerp(grid.normalized_position(b), interpolation)
}

impl CrossingSink for SurfaceBuffers {
    fn intersected_cell(&mut self) -> LevelSetResult<()> {
        self.counts.intersected_cells = self
            .counts
            .intersected_cells
            .checked_add(1)
            .ok_or(LevelSetError::CapacityOverflow)?;
        Ok(())
    }

    fn polygonized_tetrahedron(&mut self) -> LevelSetResult<()> {
        self.counts.polygonized_tetrahedra = self
            .counts
            .polygonized_tetrahedra
            .checked_add(1)
            .ok_or(LevelSetError::CapacityOverflow)?;
        Ok(())
    }

    fn crossing(
        &mut self,
        grid: LevelSetGrid,
        a: u32,
        b: u32,
        value_a: f64,
        value_b: f64,
        iso_value: f64,
    ) -> LevelSetResult<Crossing> {
        // Retain edge identity even at an exact-isovalue endpoint. Combined
        // with the interpolation margin, this creates a deterministic tiny
        // bevel instead of collapsing the whole incident edge star to one
        // numerically singular vertex.
        let key = edge_key(a, b);
        if let Some(&index) = self.edges.get(&key) {
            return Ok(Crossing {
                index,
                position: DVec3::from_array(self.vertices[index as usize]),
            });
        }
        let count = self
            .vertices
            .len()
            .checked_add(1)
            .ok_or(LevelSetError::CapacityOverflow)?;
        check_count(
            "output vertices",
            count,
            self.limits.max_output_vertices.min(u32::MAX as usize),
        )?;
        check_extraction_workspace(
            self.field_samples,
            count,
            self.triangles.len(),
            self.edges.len() + 1,
            self.limits,
        )?;
        let position = crossing_position(grid, a, b, value_a, value_b, iso_value);
        if !position.is_finite() {
            return Err(LevelSetError::OutputCoordinateOverflow);
        }
        self.vertices
            .try_reserve(1)
            .map_err(|_| LevelSetError::AllocationFailed)?;
        self.edges
            .try_reserve(1)
            .map_err(|_| LevelSetError::AllocationFailed)?;
        let index = self.vertices.len() as u32;
        self.vertices.push(position.to_array());
        self.edges.insert(key, index);
        Ok(Crossing { index, position })
    }

    fn triangle(&mut self, triangle: [u32; 3]) -> LevelSetResult<()> {
        let count = self
            .triangles
            .len()
            .checked_add(1)
            .ok_or(LevelSetError::CapacityOverflow)?;
        check_count(
            "output triangles",
            count,
            self.limits.max_output_triangles.min(u32::MAX as usize),
        )?;
        check_extraction_workspace(
            self.field_samples,
            self.vertices.len(),
            count,
            self.edges.len(),
            self.limits,
        )?;
        self.triangles
            .try_reserve(1)
            .map_err(|_| LevelSetError::AllocationFailed)?;
        self.triangles.push(triangle);
        Ok(())
    }
}

type ExtractedSurface = (Vec<[f64; 3]>, Vec<[u32; 3]>, LevelSetExtractionCounts);

/// The frozen one-thread extraction.
fn extract_surface_sequential(
    grid: LevelSetGrid,
    field: &[f64],
    iso_value: f64,
    limits: LevelSetLimits,
) -> LevelSetResult<ExtractedSurface> {
    if field.iter().all(|value| *value >= iso_value) || field.iter().all(|value| *value < iso_value)
    {
        return Err(LevelSetError::NoSurface);
    }
    let mut output = SurfaceBuffers {
        vertices: Vec::new(),
        triangles: Vec::new(),
        edges: HashMap::new(),
        counts: LevelSetExtractionCounts {
            visited_cells: grid.cell_count(),
            ..LevelSetExtractionCounts::default()
        },
        field_samples: field.len(),
        limits,
    };
    let [width, height, depth] = grid.dimensions;
    for z in 0..depth - 1 {
        for y in 0..height - 1 {
            for x in 0..width - 1 {
                polygonize_cell(grid, field, iso_value, x, y, z, &mut output)?;
            }
        }
    }
    if output.triangles.is_empty() {
        return Err(LevelSetError::NoSurface);
    }
    output.counts.output_vertices = output.vertices.len();
    output.counts.output_triangles = output.triangles.len();
    Ok((output.vertices, output.triangles, output.counts))
}

#[allow(clippy::too_many_arguments)]
fn polygonize_cell<S: CrossingSink>(
    grid: LevelSetGrid,
    field: &[f64],
    iso_value: f64,
    x: u32,
    y: u32,
    z: u32,
    output: &mut S,
) -> LevelSetResult<()> {
    let ids = cube_corner_ids(x, y, z, grid.dimensions[0], grid.dimensions[1]);
    let first_inside = field[ids[0] as usize] < iso_value;
    if ids[1..]
        .iter()
        .all(|id| (field[*id as usize] < iso_value) == first_inside)
    {
        return Ok(());
    }
    output.intersected_cell()?;
    for tetrahedron in TETRAHEDRA {
        polygonize_tetrahedron(tetrahedron, ids, grid, field, iso_value, output)?;
    }
    Ok(())
}

fn polygonize_tetrahedron<S: CrossingSink>(
    tetrahedron: [usize; 4],
    cube_ids: [u32; 8],
    grid: LevelSetGrid,
    field: &[f64],
    iso_value: f64,
    output: &mut S,
) -> LevelSetResult<()> {
    let mut sign_mask = 0_u8;
    for (local, cube_corner) in tetrahedron.into_iter().enumerate() {
        if field[cube_ids[cube_corner] as usize] < iso_value {
            sign_mask |= 1 << local;
        }
    }
    let inside_count = sign_mask.count_ones() as usize;
    if inside_count == 0 || inside_count == 4 {
        return Ok(());
    }
    output.polygonized_tetrahedron()?;

    let mut crossings = [Crossing {
        index: 0,
        position: DVec3::ZERO,
    }; 4];
    let mut crossing_count = 0_usize;
    for [tet_a, tet_b] in TETRAHEDRON_EDGES {
        let cube_a = tetrahedron[tet_a];
        let cube_b = tetrahedron[tet_b];
        let a = cube_ids[cube_a];
        let b = cube_ids[cube_b];
        let value_a = field[a as usize];
        let value_b = field[b as usize];
        if (value_a < iso_value) == (value_b < iso_value) {
            continue;
        }
        let crossing = output.crossing(grid, a, b, value_a, value_b, iso_value)?;
        if !crossings[..crossing_count]
            .iter()
            .any(|existing| existing.index == crossing.index)
        {
            if crossing_count == crossings.len() {
                return Err(LevelSetError::MeshConstruction {
                    message: "a tetrahedron generated more than four distinct crossings".to_owned(),
                });
            }
            crossings[crossing_count] = crossing;
            crossing_count += 1;
        }
    }
    if crossing_count < 3 {
        return Ok(());
    }

    let mut inside_center = DVec3::ZERO;
    let mut outside_center = DVec3::ZERO;
    let mut outside_count = 0_usize;
    for (local, cube_corner) in tetrahedron.into_iter().enumerate() {
        let position = grid.normalized_position(cube_ids[cube_corner]);
        if sign_mask & (1 << local) != 0 {
            inside_center += position;
        } else {
            outside_center += position;
            outside_count += 1;
        }
    }
    let outward = outside_center / outside_count as f64 - inside_center / inside_count as f64;
    if crossing_count == 3 {
        push_triangle([crossings[0], crossings[1], crossings[2]], outward, output)?;
    } else if inside_count == 2 {
        let [c00, c01, c11, c10] = if sign_mask & 1 != 0 {
            [crossings[0], crossings[1], crossings[3], crossings[2]]
        } else {
            [crossings[0], crossings[2], crossings[3], crossings[1]]
        };
        push_triangle([c00, c01, c11], outward, output)?;
        push_triangle([c00, c11, c10], outward, output)?;
    } else {
        return Err(LevelSetError::MeshConstruction {
            message: "a four-crossing tetrahedron did not have a two/two sign split".to_owned(),
        });
    }
    Ok(())
}

fn push_triangle<S: CrossingSink>(
    mut triangle: [Crossing; 3],
    outward: DVec3,
    output: &mut S,
) -> LevelSetResult<()> {
    if (triangle[1].position - triangle[0].position)
        .cross(triangle[2].position - triangle[0].position)
        .dot(outward)
        < 0.0
    {
        triangle.swap(1, 2);
    }
    output.triangle([triangle[0].index, triangle[1].index, triangle[2].index])
}

fn interpolation(a: f64, b: f64, iso_value: f64) -> f64 {
    let scale = a.abs().max(b.abs()).max(iso_value.abs());
    let (a, b, iso_value) = if scale == 0.0 {
        (a, b, iso_value)
    } else {
        (a / scale, b / scale, iso_value / scale)
    };
    let denominator = b - a;
    let interpolation = if denominator == 0.0 {
        0.5
    } else {
        ((iso_value - a) / denominator).clamp(0.0, 1.0)
    };
    interpolation.clamp(MIN_CROSSING_FRACTION, 1.0 - MIN_CROSSING_FRACTION)
}

fn cube_corner_ids(x: u32, y: u32, z: u32, width: u32, height: u32) -> [u32; 8] {
    let index = |dx, dy, dz| (z + dz) * width * height + (y + dy) * width + x + dx;
    [
        index(0, 0, 0),
        index(1, 0, 0),
        index(0, 1, 0),
        index(1, 1, 0),
        index(0, 0, 1),
        index(1, 0, 1),
        index(0, 1, 1),
        index(1, 1, 1),
    ]
}

const fn edge_key(a: u32, b: u32) -> u64 {
    let (min, max) = if a <= b { (a, b) } else { (b, a) };
    ((min as u64) << u32::BITS) | max as u64
}

fn topology_report_fallible(
    mesh: &Mesh,
    retained_sample_count: usize,
    limits: LevelSetLimits,
) -> LevelSetResult<TopologyReport> {
    let edge_count = mesh
        .triangle_count()
        .checked_mul(3)
        .ok_or(LevelSetError::CapacityOverflow)?;
    let workspace = checked_sum(&[
        checked_bytes::<f64>(retained_sample_count)?,
        checked_bytes::<[f32; 3]>(mesh.vertex_count())?,
        checked_bytes::<[u32; 3]>(mesh.triangle_count())?,
        checked_bytes::<(u64, i8)>(edge_count)?,
        checked_bytes::<u8>(mesh.vertex_count())?,
    ])?;
    check_workspace(workspace, limits)?;
    let mut events = reserved_vec(edge_count)?;
    let mut referenced = filled_vec(mesh.vertex_count(), 0_u8)?;
    let mut report = TopologyReport {
        vertex_count: mesh.vertex_count(),
        triangle_count: mesh.triangle_count(),
        ..TopologyReport::default()
    };
    for &[a, b, c] in mesh.triangles() {
        referenced[a as usize] = 1;
        referenced[b as usize] = 1;
        referenced[c as usize] = 1;
        let positions = [
            mesh.vertices()[a as usize],
            mesh.vertices()[b as usize],
            mesh.vertices()[c as usize],
        ];
        report.degenerate_triangles += usize::from(triangle_is_degenerate_coordinates(positions));
        report.signed_volume += triangle_volume_term(mesh, [a, b, c]);
        for (from, to) in [(a, b), (b, c), (c, a)] {
            events.push((edge_key(from, to), if from < to { 1_i8 } else { -1_i8 }));
        }
    }
    events.sort_unstable_by_key(|event| event.0);
    let mut offset = 0_usize;
    while offset < events.len() {
        let key = events[offset].0;
        let mut end = offset + 1;
        let mut direction_balance = i32::from(events[offset].1);
        while end < events.len() && events[end].0 == key {
            direction_balance += i32::from(events[end].1);
            end += 1;
        }
        match end - offset {
            1 => report.boundary_edges += 1,
            2 if direction_balance != 0 => report.orientation_conflicts += 1,
            2 => {}
            _ => report.non_manifold_edges += 1,
        }
        offset = end;
    }
    report.unreferenced_vertices = referenced.iter().filter(|used| **used == 0).count();
    Ok(report)
}

/// [`topology_report_fallible`]'s report, with the per-triangle work and the
/// edge classification on the rayon pool for large meshes. The edges are
/// bucketed by their lower vertex: each bucket holds the higher vertex and
/// the direction of every edge event, so a key group of the reference is a
/// run of equal higher vertices inside one bucket, and its counts do not
/// depend on the order inside it. The signed volume is still summed in
/// triangle order.
fn topology_report(
    mesh: &Mesh,
    retained_sample_count: usize,
    limits: LevelSetLimits,
) -> LevelSetResult<TopologyReport> {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if mesh.triangle_count() >= PARALLEL_TOPOLOGY_TRIANGLES
        && mesh.vertex_count() <= (u32::MAX >> 1) as usize
        && mesh.triangle_count() <= (u32::MAX / 3) as usize
    {
        use std::sync::atomic::{AtomicU8, AtomicU32, AtomicUsize, Ordering};
        let edge_count = mesh.triangle_count() * 3;
        // The reference's workspace check, so the limits decide alike.
        let workspace = checked_sum(&[
            checked_bytes::<f64>(retained_sample_count)?,
            checked_bytes::<[f32; 3]>(mesh.vertex_count())?,
            checked_bytes::<[u32; 3]>(mesh.triangle_count())?,
            checked_bytes::<(u64, i8)>(edge_count)?,
            checked_bytes::<u8>(mesh.vertex_count())?,
        ])?;
        check_workspace(workspace, limits)?;
        let vertices = mesh.vertices();
        let triangles = mesh.triangles();
        let edges = |[a, b, c]: [u32; 3]| [(a, b), (b, c), (c, a)];
        let mut referenced: Vec<AtomicU8> = reserved_vec(mesh.vertex_count())?;
        (0..mesh.vertex_count())
            .into_par_iter()
            .map(|_| AtomicU8::new(0))
            .collect_into_vec(&mut referenced);
        // Edge events per lower vertex, then the bucket starts.
        let mut cursors: Vec<AtomicU32> = reserved_vec(mesh.vertex_count())?;
        (0..mesh.vertex_count())
            .into_par_iter()
            .map(|_| AtomicU32::new(0))
            .collect_into_vec(&mut cursors);
        let degenerate = AtomicUsize::new(0);
        let mut terms: Vec<f64> = reserved_vec(mesh.triangle_count())?;
        triangles
            .par_iter()
            .map(|&[a, b, c]| {
                for (from, to) in edges([a, b, c]) {
                    referenced[from as usize].store(1, Ordering::Relaxed);
                    cursors[from.min(to) as usize].fetch_add(1, Ordering::Relaxed);
                }
                if triangle_is_degenerate_coordinates([
                    vertices[a as usize],
                    vertices[b as usize],
                    vertices[c as usize],
                ]) {
                    degenerate.fetch_add(1, Ordering::Relaxed);
                }
                level_set_volume_term(vertices, [a, b, c])
            })
            .collect_into_vec(&mut terms);
        let mut report = TopologyReport {
            vertex_count: mesh.vertex_count(),
            triangle_count: mesh.triangle_count(),
            degenerate_triangles: degenerate.into_inner(),
            ..TopologyReport::default()
        };
        // The reference adds the terms in triangle order.
        for term in terms {
            report.signed_volume += term;
        }
        let block = mesh
            .vertex_count()
            .div_ceil(rayon::current_num_threads().max(1) * 4)
            .max(1 << 14);
        let sums: Vec<u32> = cursors
            .par_chunks(block)
            .map(|chunk| chunk.iter().map(|count| count.load(Ordering::Relaxed)).sum())
            .collect();
        let mut running = 0_u32;
        let bases: Vec<u32> = sums
            .iter()
            .map(|sum| {
                let base = running;
                running += sum;
                base
            })
            .collect();
        cursors.par_chunks(block).zip(bases).for_each(|(chunk, mut running)| {
            for cursor in chunk {
                let count = cursor.load(Ordering::Relaxed);
                cursor.store(running, Ordering::Relaxed);
                running += count;
            }
        });
        // Each event: the higher vertex, and whether it runs upward.
        let mut entries: Vec<AtomicU32> = reserved_vec(edge_count)?;
        (0..edge_count)
            .into_par_iter()
            .map(|_| AtomicU32::new(0))
            .collect_into_vec(&mut entries);
        triangles.par_iter().for_each(|&triangle| {
            for (from, to) in edges(triangle) {
                let slot = cursors[from.min(to) as usize].fetch_add(1, Ordering::Relaxed);
                entries[slot as usize].store((from.max(to) << 1) | u32::from(from < to), Ordering::Relaxed);
            }
        });
        // Every cursor now ends its bucket, where the next bucket starts.
        let totals = (0..mesh.vertex_count())
            .into_par_iter()
            .with_min_len(1 << 12)
            .fold(
                || [0_usize; 3],
                |mut totals, vertex| {
                    let start = if vertex == 0 {
                        0
                    } else {
                        cursors[vertex - 1].load(Ordering::Relaxed) as usize
                    };
                    let end = cursors[vertex].load(Ordering::Relaxed) as usize;
                    let mut inline = [0_u32; 16];
                    let mut spilled = Vec::new();
                    let bucket: &mut [u32] = if end - start <= inline.len() {
                        &mut inline[..end - start]
                    } else {
                        spilled.resize(end - start, 0);
                        &mut spilled
                    };
                    for (value, entry) in bucket.iter_mut().zip(&entries[start..end]) {
                        *value = entry.load(Ordering::Relaxed);
                    }
                    classify_edge_bucket(bucket, &mut totals);
                    totals
                },
            )
            .reduce(|| [0; 3], |left, right| [left[0] + right[0], left[1] + right[1], left[2] + right[2]]);
        report.boundary_edges = totals[0];
        report.orientation_conflicts = totals[1];
        report.non_manifold_edges = totals[2];
        report.unreferenced_vertices = referenced
            .par_iter()
            .filter(|used| used.load(Ordering::Relaxed) == 0)
            .count();
        return Ok(report);
    }
    topology_report_sequential(mesh, retained_sample_count, limits)
}

/// The counts of one lower vertex's bucket of edge events (each the higher
/// vertex shifted left by one, plus one when the edge runs upward) added to
/// `totals`: boundary edges, orientation conflicts, non-manifold edges. A
/// run of equal higher vertices is one key group of the reference.
fn classify_edge_bucket(bucket: &mut [u32], totals: &mut [usize; 3]) {
    bucket.sort_unstable();
    let mut offset = 0;
    while offset < bucket.len() {
        let higher = bucket[offset] >> 1;
        let mut group_end = offset + 1;
        while group_end < bucket.len() && bucket[group_end] >> 1 == higher {
            group_end += 1;
        }
        match group_end - offset {
            1 => totals[0] += 1,
            // Two events balance when they run opposite ways.
            2 if bucket[offset] == bucket[offset + 1] => totals[1] += 1,
            2 => {}
            _ => totals[2] += 1,
        }
        offset = group_end;
    }
}

/// [`topology_report_fallible`]'s report from the edge events bucketed by
/// their lower vertex (count, prefix, scatter, classify each bucket) instead
/// of a sort of 64-bit keys, in one pass of the triangles for the rest. The
/// signed volume is summed in triangle order.
fn topology_report_sequential(
    mesh: &Mesh,
    retained_sample_count: usize,
    limits: LevelSetLimits,
) -> LevelSetResult<TopologyReport> {
    if mesh.vertex_count() > (u32::MAX >> 1) as usize
        || mesh.triangle_count() > (u32::MAX / 3) as usize
    {
        return topology_report_fallible(mesh, retained_sample_count, limits);
    }
    let edge_count = mesh.triangle_count() * 3;
    // The reference's workspace check, so the limits decide alike.
    let workspace = checked_sum(&[
        checked_bytes::<f64>(retained_sample_count)?,
        checked_bytes::<[f32; 3]>(mesh.vertex_count())?,
        checked_bytes::<[u32; 3]>(mesh.triangle_count())?,
        checked_bytes::<(u64, i8)>(edge_count)?,
        checked_bytes::<u8>(mesh.vertex_count())?,
    ])?;
    check_workspace(workspace, limits)?;
    let vertices = mesh.vertices();
    let triangles = mesh.triangles();
    let mut referenced = filled_vec(mesh.vertex_count(), 0_u8)?;
    let mut cursors = filled_vec(mesh.vertex_count(), 0_u32)?;
    let mut report = TopologyReport {
        vertex_count: mesh.vertex_count(),
        triangle_count: mesh.triangle_count(),
        ..TopologyReport::default()
    };
    for &[a, b, c] in triangles {
        for (from, to) in [(a, b), (b, c), (c, a)] {
            referenced[from as usize] = 1;
            cursors[from.min(to) as usize] += 1;
        }
        report.degenerate_triangles += usize::from(triangle_is_degenerate_coordinates([
            vertices[a as usize],
            vertices[b as usize],
            vertices[c as usize],
        ]));
        report.signed_volume += level_set_volume_term(vertices, [a, b, c]);
    }
    let mut running = 0_u32;
    for cursor in &mut cursors {
        let count = *cursor;
        *cursor = running;
        running += count;
    }
    // Each event: the higher vertex, and whether it runs upward.
    let mut entries = filled_vec(edge_count, 0_u32)?;
    for &[a, b, c] in triangles {
        for (from, to) in [(a, b), (b, c), (c, a)] {
            let cursor = &mut cursors[from.min(to) as usize];
            entries[*cursor as usize] = (from.max(to) << 1) | u32::from(from < to);
            *cursor += 1;
        }
    }
    // Every cursor now ends its bucket, where the next bucket starts.
    let mut totals = [0_usize; 3];
    let mut start = 0_usize;
    for &end in &cursors {
        classify_edge_bucket(&mut entries[start..end as usize], &mut totals);
        start = end as usize;
    }
    report.boundary_edges = totals[0];
    report.orientation_conflicts = totals[1];
    report.non_manifold_edges = totals[2];
    report.unreferenced_vertices = referenced.iter().filter(|used| **used == 0).count();
    Ok(report)
}

fn triangle_volume_term(mesh: &Mesh, triangle: [u32; 3]) -> f64 {
    level_set_volume_term(mesh.vertices(), triangle)
}

/// One triangle's signed-volume term of the topology report.
pub(crate) fn level_set_volume_term(vertices: &[[f32; 3]], triangle: [u32; 3]) -> f64 {
    volume_term_of(triangle, triangle.map(|index| vertices[index as usize]))
}

/// [`level_set_volume_term`] of a triangle whose vertices are `positions`.
#[inline]
fn volume_term_of(triangle: [u32; 3], positions: [[f32; 3]; 3]) -> f64 {
    let [a, b, c] = triangle;
    let [pa, pb, pc] = positions;
    let [a, b, c] = if a <= b && a <= c {
        [pa, pb, pc]
    } else if b <= c {
        [pb, pc, pa]
    } else {
        [pc, pa, pb]
    };
    let a = DVec3::from_array(a.map(f64::from));
    let b = DVec3::from_array(b.map(f64::from));
    let c = DVec3::from_array(c.map(f64::from));
    a.dot(b.cross(c)) / 6.0
}

fn validate_bounds(bounds: Bounds) -> LevelSetResult<()> {
    if !bounds.min.is_finite() || !bounds.max.is_finite() || !bounds.min.cmplt(bounds.max).all() {
        return Err(LevelSetError::InvalidBounds);
    }
    Ok(())
}

fn validate_options(grid: LevelSetGrid, options: LevelSetOptions) -> LevelSetResult<()> {
    if !options.iso_value.is_finite() {
        return Err(LevelSetError::InvalidIsoValue);
    }
    validate_grid_limits(grid, options.limits)
}

fn validate_grid_limits(grid: LevelSetGrid, limits: LevelSetLimits) -> LevelSetResult<()> {
    validate_bounds(grid.bounds)?;
    if grid.dimensions.into_iter().any(|dimension| dimension < 2) {
        return Err(LevelSetError::InvalidDimensions {
            dimensions: grid.dimensions,
        });
    }
    let samples = checked_product(grid.dimensions)?;
    let cells = checked_product(grid.dimensions.map(|dimension| dimension - 1))?;
    check_count("grid samples", samples, limits.max_grid_samples)?;
    check_count("grid cells", cells, limits.max_grid_cells)?;
    check_count(
        "grid samples addressable by extraction",
        samples,
        u32::MAX as usize,
    )?;
    Ok(())
}

fn validate_sample(grid: LevelSetGrid, index: usize, value: f64) -> LevelSetResult<()> {
    if !value.is_finite() {
        return Err(LevelSetError::NonFiniteSample {
            index,
            position: grid.position(index).to_array(),
        });
    }
    Ok(())
}

fn check_extraction_workspace(
    field_samples: usize,
    vertices: usize,
    triangles: usize,
    edges: usize,
    limits: LevelSetLimits,
) -> LevelSetResult<()> {
    // Charge the hash table at four u64 words per entry to conservatively
    // include keys, values, control bytes, buckets, and ordinary spare space.
    let workspace = checked_sum(&[
        checked_bytes::<f64>(field_samples)?,
        checked_bytes::<[f64; 3]>(vertices)?,
        checked_bytes::<[u32; 3]>(triangles)?,
        checked_bytes::<u64>(
            edges
                .checked_mul(4)
                .ok_or(LevelSetError::CapacityOverflow)?,
        )?,
    ])?;
    check_workspace(workspace, limits)
}

/// Bytes a prepared field retains: its samples and the sample range of
/// every cell block.
fn prepared_bytes(grid: LevelSetGrid) -> LevelSetResult<usize> {
    checked_sum(&[
        checked_bytes::<f64>(grid.sample_count())?,
        checked_bytes::<[f64; 2]>(
            lattice::CellBlocks::count(grid.dimensions).ok_or(LevelSetError::CapacityOverflow)?,
        )?,
    ])
}

fn check_count(resource: &'static str, required: usize, limit: usize) -> LevelSetResult<()> {
    if required > limit {
        return Err(LevelSetError::CountLimitExceeded {
            resource,
            required,
            limit,
        });
    }
    Ok(())
}

fn check_workspace(required: usize, limits: LevelSetLimits) -> LevelSetResult<()> {
    if required > limits.max_workspace_bytes {
        return Err(LevelSetError::WorkspaceLimitExceeded {
            required,
            limit: limits.max_workspace_bytes,
        });
    }
    Ok(())
}

fn checked_product(values: [u32; 3]) -> LevelSetResult<usize> {
    values.into_iter().try_fold(1_usize, |product, value| {
        product
            .checked_mul(value as usize)
            .ok_or(LevelSetError::CapacityOverflow)
    })
}

fn checked_bytes<T>(count: usize) -> LevelSetResult<usize> {
    count
        .checked_mul(size_of::<T>())
        .ok_or(LevelSetError::CapacityOverflow)
}

fn checked_sum(values: &[usize]) -> LevelSetResult<usize> {
    values.iter().try_fold(0_usize, |sum, value| {
        sum.checked_add(*value)
            .ok_or(LevelSetError::CapacityOverflow)
    })
}

fn reserved_vec<T>(capacity: usize) -> LevelSetResult<Vec<T>> {
    let mut output = Vec::new();
    output
        .try_reserve_exact(capacity)
        .map_err(|_| LevelSetError::AllocationFailed)?;
    Ok(output)
}

fn filled_vec<T: Clone>(count: usize, value: T) -> LevelSetResult<Vec<T>> {
    let mut output = reserved_vec(count)?;
    output.resize(count, value);
    Ok(output)
}

fn component(vector: DVec3, axis: usize) -> f64 {
    match axis {
        0 => vector.x,
        1 => vector.y,
        _ => vector.z,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both bucketed reports (above and below the parallel threshold) on
    /// soups the extraction never emits: shared,
    /// repeated and reversed edges (non-manifold edges, orientation
    /// conflicts, buckets larger than the inline buffer), repeated indices
    /// and unreferenced vertices.
    #[test]
    fn parallel_topology_report_equals_the_sequential_one_on_soups() {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = |bound: u32| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % u64::from(bound)) as u32
        };
        let mut seen = [false; 4];
        for (vertex_count, pool, triangle_count) in
            [
                (4_000_u32, 4_000_u32, 40_000_usize),
                (2_000, 60, 30_000),
                (70_000, 50_000, 20_000),
                (900, 900, 3_000),
                (300, 40, 2_000),
                // Above the parallel threshold.
                (160_000, 160_000, 140_000),
                (20_000, 300, 140_000),
            ]
        {
            let vertices: Vec<[f32; 3]> = (0..vertex_count)
                .map(|_| [next(1000) as f32 * 0.01, next(1000) as f32 * 0.01, next(4) as f32])
                .collect();
            let triangles: Vec<[u32; 3]> = (0..triangle_count)
                .map(|_| {
                    let a = next(pool);
                    // Neighbors share edges; some triangles repeat an index.
                    let b = if next(50) == 0 { a } else { (a + 1 + next(3)) % pool };
                    let c = (a + 2 + next(5)) % pool;
                    if next(2) == 0 { [a, b, c] } else { [c, b, a] }
                })
                .collect();
            let mesh = Mesh::from_boolean_output(vertices, triangles, Default::default(), None);
            let limits = LevelSetLimits::default();
            let reference = topology_report_fallible(&mesh, 0, limits).unwrap();
            for report in [
                topology_report(&mesh, 0, limits).unwrap(),
                topology_report_sequential(&mesh, 0, limits).unwrap(),
            ] {
                assert_eq!(report, reference);
                assert_eq!(report.signed_volume.to_bits(), reference.signed_volume.to_bits());
            }
            let sequential = reference;
            seen[0] |= sequential.non_manifold_edges > 0;
            seen[1] |= sequential.orientation_conflicts > 0;
            seen[2] |= sequential.unreferenced_vertices > 0;
            seen[3] |= sequential.boundary_edges > 0;
        }
        assert_eq!(seen, [true; 4]);
    }
}
