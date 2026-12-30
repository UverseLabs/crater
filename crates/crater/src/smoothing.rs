//! Deterministic, topology-preserving smoothing for indexed triangle meshes.
//!
//! Smoothing changes positions only. Indices, vertex-channel values, and
//! triangle material IDs are preserved byte-for-byte. This makes the operation
//! suitable for open and non-manifold triangle soups without silently repairing
//! or deleting their topology. Since stored normals and tangents are preserved,
//! callers that need geometry-derived shading should recompute those channels
//! explicitly after smoothing.

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use glam::Vec3;
use parking_lot::Mutex;
use std::borrow::Cow;

use crate::topology::triangle_is_degenerate;
use crate::{Error, Mesh, Result, TopologyReport};

const PARALLEL_VERTEX_THRESHOLD: usize = 4_096;

fn reuses_prepared_scratch(vertex_count: usize) -> bool {
    cfg!(not(target_arch = "wasm32")) && vertex_count <= 524_288
}

#[cfg(not(target_arch = "wasm32"))]
fn bounded_smoothing_pool(count: usize) -> Option<&'static rayon::ThreadPool> {
    // Measurements favor a narrower pool for medium-sized stencils.
    // Enter this shared pool once per operation, not once per Jacobi pass. Keep
    // small callers' explicit thread budgets and larger meshes' parallelism.
    // Measurements and the limits of this heuristic are recorded in
    // benchmarks/reports/SMOOTHING_BOUNDED_POOL_SCREEN.md.
    if !(4_096..=65_536).contains(&count) || rayon::current_num_threads() <= 4 {
        return None;
    }
    static POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .thread_name(|i| format!("photonmesh-smoothing-{i}"))
            .build()
            .ok()
    })
    .as_ref()
}

/// Neighbor weighting used to form each Laplacian target.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SmoothingWeighting {
    /// Every distinct topological neighbor contributes equally.
    #[default]
    Uniform,
    /// Contributions are divided by current edge length. A coincident
    /// neighbor pins the target to the current position for that pass.
    InverseDistance,
}

/// How vertices on a diagnosed topological feature may move.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SmoothingConstraint {
    /// Apply the same Laplacian displacement as an interior vertex.
    Free,
    /// Preserve the source position exactly.
    #[default]
    Fixed,
    /// Project displacement onto a well-defined one-dimensional feature
    /// tangent. Endpoints slide along their sole feature edge, smooth chains
    /// slide along their chord, and junctions or sharp corners stay fixed.
    FeatureTangent,
}

/// Pass sequence applied during each smoothing iteration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SmoothingMethod {
    /// One conventional Laplacian pass.
    Laplacian {
        /// Fraction of the displacement to the weighted neighbor target.
        relaxation: f32,
    },
    /// A positive pass followed by a negative pass to reduce shrinkage.
    Taubin {
        /// Positive relaxation in `0..=1`.
        forward_relaxation: f32,
        /// Negative relaxation in `-1..=0`.
        reverse_relaxation: f32,
    },
}

impl Default for SmoothingMethod {
    fn default() -> Self {
        Self::Laplacian { relaxation: 0.5 }
    }
}

/// Explicit smoothing configuration.
///
/// Conservative defaults hold every diagnosed feature vertex fixed. A vertex
/// that belongs to several classes uses the most restrictive diagnostic order:
/// degenerate facet, non-manifold edge, winding-conflict edge, open boundary,
/// then ordinary interior. Unreferenced vertices always remain fixed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshSmoothingOptions {
    /// Number of Laplacian passes or Taubin pass pairs.
    pub iterations: u32,
    pub method: SmoothingMethod,
    pub weighting: SmoothingWeighting,
    pub boundary: SmoothingConstraint,
    pub non_manifold: SmoothingConstraint,
    pub orientation_conflict: SmoothingConstraint,
    pub degenerate: SmoothingConstraint,
    /// A two-edge feature chain is treated as a smooth tangent only when the
    /// opposing direction cosine is at least this value. `0` accepts a right
    /// angle; `1` requires an exactly straight chain.
    pub feature_tangent_minimum_opposition: f32,
    /// Stop after a complete iteration whose largest pass displacement is at
    /// most this value. Zero disables early convergence.
    pub convergence_threshold: f32,
}

impl Default for MeshSmoothingOptions {
    fn default() -> Self {
        Self {
            iterations: 1,
            method: SmoothingMethod::default(),
            weighting: SmoothingWeighting::default(),
            boundary: SmoothingConstraint::Fixed,
            non_manifold: SmoothingConstraint::Fixed,
            orientation_conflict: SmoothingConstraint::Fixed,
            degenerate: SmoothingConstraint::Fixed,
            feature_tangent_minimum_opposition: 0.5,
            convergence_threshold: 0.0,
        }
    }
}

/// Mutually exclusive vertex classifications used by smoothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SmoothingVertexClasses {
    pub interior: usize,
    pub boundary: usize,
    pub orientation_conflict: usize,
    pub non_manifold: usize,
    pub degenerate: usize,
    pub unreferenced: usize,
}

impl SmoothingVertexClasses {
    pub fn total(self) -> usize {
        self.interior
            + self.boundary
            + self.orientation_conflict
            + self.non_manifold
            + self.degenerate
            + self.unreferenced
    }
}

/// Auditable geometry and topology record for one smoothing operation.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshSmoothingReport {
    pub topology_before: TopologyReport,
    pub topology_after: TopologyReport,
    pub vertex_classes: SmoothingVertexClasses,
    pub requested_iterations: u32,
    pub completed_iterations: u32,
    pub completed_passes: u32,
    pub converged: bool,
    /// Vertices whose final position differs bitwise from their source.
    pub moved_vertices: usize,
    /// Vertices statically held by policy, including ambiguous feature
    /// tangents and unreferenced vertices.
    pub fixed_vertices: usize,
    /// Sum of source-to-final Euclidean displacement.
    pub total_displacement: f64,
    pub mean_displacement: f64,
    pub root_mean_square_displacement: f64,
    pub maximum_displacement: f64,
    /// Largest displacement made by any vertex in any individual pass.
    pub maximum_step_displacement: f64,
}

/// Smoothed immutable mesh and its complete operation report.
#[derive(Clone, Debug)]
pub struct MeshSmoothingResult {
    pub mesh: Mesh,
    pub report: MeshSmoothingReport,
}

/// Reusable smoothing preparation for one immutable source mesh.
///
/// Caches source topology diagnostics, the indexed smoothing stencil, and a
/// bounded source-derived uniform displacement field, not a result. The latter
/// works for arbitrary relaxation values and accelerates only the first pass.
/// Every call starts from the original source positions and produces the same
/// owned mesh and report as [`smooth_mesh`]. All weighting, feature constraints
/// and convergence options remain available. To smooth a previous output as a
/// new source, prepare that output separately: its geometric degeneracy
/// classifications may have changed even when indices have not.
/// Bounded native multi-pass position calls may retain one spare allocation;
/// concurrent callers use an uncached buffer instead of waiting.
pub struct PreparedMeshSmoothing {
    source: Mesh,
    topology_before: TopologyReport,
    stencil: SmoothingStencil,
    scratch: Mutex<Vec<[f32; 3]>>,
}

impl PreparedMeshSmoothing {
    /// Prepares an immutable source. Cloning the mesh retains its shared storage.
    ///
    /// On native targets, medium-sized sources may initialize a shared four-worker
    /// smoothing pool. Callers already using at most four Rayon workers retain
    /// their pool; larger sources retain the caller's parallelism. Preparation
    /// includes the shared pool's first initialization cost when applicable.
    pub fn new(source: &Mesh) -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        let _ = bounded_smoothing_pool(source.vertex_count());
        Self {
            source: source.clone(),
            topology_before: source.topology_report(),
            stencil: SmoothingStencil::build(source),
            scratch: Mutex::new(Vec::new()),
        }
    }

    /// Runs fresh smoothing from the retained source, without result caching.
    pub fn smooth(&self, options: MeshSmoothingOptions) -> Result<MeshSmoothingResult> {
        validate_options(options)?;
        smooth_prepared(
            &self.source,
            options,
            self.topology_before.clone(),
            &self.stencil,
        )
    }

    /// Returns owned source-indexed positions without constructing a mesh or
    /// computing an output topology/displacement report. All smoothing policies
    /// and convergence behavior match [`Self::smooth`]. Stored attributes remain
    /// on the source; geometry-derived normals are not recomputed by either API.
    pub fn smooth_positions(&self, options: MeshSmoothingOptions) -> Result<Vec<[f32; 3]>> {
        validate_options(options)?;
        let reuse_scratch = reuses_prepared_scratch(self.source.vertex_count())
            && (2..=50).contains(&options.iterations)
            && options.convergence_threshold == 0.0;
        let mut scratch = if reuse_scratch {
            self.scratch
                .try_lock()
                .map_or_else(Vec::new, |mut cached| std::mem::take(&mut *cached))
        } else {
            Vec::new()
        };
        if options.iterations > 0 && scratch.capacity() < self.source.vertex_count() {
            // Allocate caller-owned output storage before entering a bounded
            // worker pool. This avoids cross-thread heap allocation/free pairs
            // while keeping fresh output ownership inside the timed operation.
            scratch.reserve(self.source.vertex_count() - scratch.len());
        }
        let mut passes = if options.convergence_threshold > 0.0 {
            run_passes::<true>(&self.source, options, &self.stencil, scratch)
        } else {
            run_passes::<false>(&self.source, options, &self.stencil, scratch)
        };
        if reuse_scratch
            && let Some(mut cached) = self.scratch.try_lock()
            && passes.scratch.capacity() > cached.capacity()
        {
            *cached = std::mem::take(&mut passes.scratch);
        }
        let positions = passes.positions;
        let finite_by_construction = options.iterations == 0
            || (options.iterations == 1
                && matches!(options.method, SmoothingMethod::Laplacian { .. })
                && is_uniform_free(options)
                && self.stencil.uniform_source_displacements.len() == self.source.vertex_count());
        if !finite_by_construction && let Some(index) = first_nonfinite_position(&positions) {
            return Err(Error::NonFiniteVertex { index });
        }
        Ok(positions)
    }
}

/// The smoothing stencil flattened for the GPU path (`gpu_mesh_smoothing`):
/// sorted neighbor rows, feature-neighbor rows, and the vertex classes.
#[cfg(feature = "gpu-core")]
pub(crate) struct FlatSmoothingStencil {
    pub(crate) offsets: Vec<u32>,
    pub(crate) neighbors: Vec<u32>,
    pub(crate) feature_offsets: Vec<u32>,
    pub(crate) feature_neighbors: Vec<u32>,
}

#[cfg(feature = "gpu-core")]
impl PreparedMeshSmoothing {
    pub(crate) fn source(&self) -> &Mesh {
        &self.source
    }

    /// `None` when a row offset does not fit u32.
    pub(crate) fn flat_stencil(&self) -> Option<FlatSmoothingStencil> {
        let flat = |csr: &CsrNeighbors| match &csr.offsets {
            CsrOffsets::Compact(offsets) => Some((offsets.clone(), csr.indices.clone())),
            CsrOffsets::Wide(_) => None,
        };
        let (offsets, neighbors) = flat(&self.stencil.neighbors)?;
        let (feature_offsets, feature_neighbors) = flat(&self.stencil.feature_neighbors)?;
        Some(FlatSmoothingStencil {
            offsets,
            neighbors,
            feature_offsets,
            feature_neighbors,
        })
    }

    /// Per-vertex class: 0 interior, 1 boundary, 2 orientation conflict,
    /// 3 non-manifold, 4 degenerate, 5 unreferenced.
    pub(crate) fn class_codes(&self) -> Vec<u8> {
        self.stencil
            .classes
            .iter()
            .map(|class| match class {
                VertexClass::Interior => 0,
                VertexClass::Boundary => 1,
                VertexClass::OrientationConflict => 2,
                VertexClass::NonManifold => 3,
                VertexClass::Degenerate => 4,
                VertexClass::Unreferenced => 5,
            })
            .collect()
    }

    pub(crate) fn validate_gpu_options(options: MeshSmoothingOptions) -> Result<()> {
        validate_options(options)
    }
}

fn first_nonfinite_position(positions: &[[f32; 3]]) -> Option<usize> {
    // Reduce fixed-size blocks without a branch per coordinate. Only a block
    // containing an infinity or NaN needs a second scan to locate the first
    // invalid source index. Preserve signed zero and finite subnormal values.
    const BLOCK: usize = 256;
    for (block_index, block) in positions.chunks(BLOCK).enumerate() {
        let invalid = block.as_flattened().iter().fold(false, |invalid, value| {
            invalid | ((value.to_bits() & 0x7fff_ffff) >= 0x7f80_0000)
        });
        if invalid {
            return block
                .iter()
                .position(|position| !Vec3::from(*position).is_finite())
                .map(|index| block_index * BLOCK + index);
        }
    }
    None
}

#[cfg(test)]
mod finite_position_tests {
    use super::first_nonfinite_position;

    #[test]
    #[ignore = "manual serialized validation-only A/B; not competitor evidence"]
    fn finite_validation_cost_screen() {
        use std::hint::black_box;
        use std::time::Instant;
        for count in [482, 16_130, 261_634, 1_325_954] {
            let positions = (0..count)
                .map(|i| [i as f32, -(i as f32), f32::from_bits(1)])
                .collect::<Vec<_>>();
            for reverse in [false, true] {
                for block in if reverse {
                    [true, false]
                } else {
                    [false, true]
                } {
                    let mut samples = Vec::with_capacity(1001);
                    for iteration in 0..1022 {
                        let start = Instant::now();
                        let result = if block {
                            first_nonfinite_position(black_box(&positions))
                        } else {
                            black_box(&positions)
                                .iter()
                                .position(|p| !glam::Vec3::from(*p).is_finite())
                        };
                        black_box(result);
                        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                        assert_eq!(result, None);
                        if iteration >= 21 {
                            samples.push(elapsed);
                        }
                    }
                    samples.sort_by(f64::total_cmp);
                    eprintln!(
                        "validation count={count} reverse={reverse} block={block} median_ms={} p95_ms={} p99_ms={}",
                        samples[500], samples[950], samples[990]
                    );
                }
            }
        }
    }

    #[test]
    fn finite_block_scan_preserves_first_index_across_block_boundaries() {
        for count in [0, 1, 255, 256, 257, 511, 512, 513] {
            let mut positions = vec![[f32::MAX, -0.0, f32::from_bits(1)]; count];
            assert_eq!(first_nonfinite_position(&positions), None);
            for index in 0..count {
                for axis in 0..3 {
                    for bits in [0x7f80_0000, 0xff80_0000, 0x7f80_0001, 0xffff_ffff] {
                        let before = positions[index][axis];
                        positions[index][axis] = f32::from_bits(bits);
                        assert_eq!(first_nonfinite_position(&positions), Some(index));
                        positions[index][axis] = before;
                    }
                }
            }
            if count > 1 {
                positions[count - 1][2] = f32::INFINITY;
                positions[0][1] = f32::NAN;
                assert_eq!(first_nonfinite_position(&positions), Some(0));
            }
        }
    }

    #[test]
    fn finite_block_scan_matches_scalar_for_all_exponents_and_signs() {
        let mut positions = Vec::new();
        for sign in [0, 0x8000_0000] {
            for exponent in 0..=255 {
                for mantissa in [0, 1, 0x3f_ffff, 0x7f_ffff] {
                    let value = f32::from_bits(sign | (exponent << 23) | mantissa);
                    positions.push([value; 3]);
                }
            }
        }
        for start in 0..positions.len() {
            let tail = &positions[start..];
            assert_eq!(
                first_nonfinite_position(tail),
                tail.iter().position(|p| p.iter().any(|v| !v.is_finite()))
            );
        }
    }
}

/// Smooths mesh positions without changing indexed connectivity or channels.
///
/// Edge incidence is derived from indexed facets, not geometric coincidence.
/// Thus disconnected coincident sheets stay disconnected, edges with more than
/// two uses are explicitly non-manifold, and same-direction two-face edges are
/// explicitly orientation conflicts. Unique neighbor order is sorted, making
/// floating-point accumulation deterministic for a fixed target and options.
pub fn smooth_mesh(mesh: &Mesh, options: MeshSmoothingOptions) -> Result<MeshSmoothingResult> {
    validate_options(options)?;

    let topology_before = mesh.topology_report();
    let stencil = SmoothingStencil::build(mesh);
    smooth_prepared(mesh, options, topology_before, &stencil)
}

struct SmoothingPasses {
    positions: Vec<[f32; 3]>,
    scratch: Vec<[f32; 3]>,
    completed_iterations: u32,
    completed_passes: u32,
    converged: bool,
    maximum_step_displacement: f64,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
struct SharedPositionBuffer(*mut [f32; 3]);

#[cfg(not(target_arch = "wasm32"))]
impl SharedPositionBuffer {
    fn read(self) -> *const [f32; 3] {
        self.0.cast_const()
    }

    fn write(self) -> *mut [f32; 3] {
        self.0
    }
}

#[cfg(not(target_arch = "wasm32"))]
// SAFETY: the fused scheduler assigns every output block to exactly one worker
// and publishes a completed pass before any worker reads that buffer.
unsafe impl Send for SharedPositionBuffer {}
#[cfg(not(target_arch = "wasm32"))]
// SAFETY: see `Send`; shared pointer copies never imply overlapping writes.
unsafe impl Sync for SharedPositionBuffer {}

#[cfg(not(target_arch = "wasm32"))]
unsafe fn assume_initialized_positions(
    mut storage: Vec<std::mem::MaybeUninit<[f32; 3]>>,
) -> Vec<[f32; 3]> {
    let pointer = storage.as_mut_ptr().cast::<[f32; 3]>();
    let length = storage.len();
    let capacity = storage.capacity();
    std::mem::forget(storage);
    // SAFETY: the fused scheduler writes every vertex in every destination
    // pass and joins all workers before this ownership conversion.
    unsafe { Vec::from_raw_parts(pointer, length, capacity) }
}

#[cfg(not(target_arch = "wasm32"))]
fn try_run_fused_uniform_passes(
    mesh: &Mesh,
    options: MeshSmoothingOptions,
    stencil: &SmoothingStencil,
    mut scratch: Vec<[f32; 3]>,
    pool: Option<&rayon::ThreadPool>,
) -> std::result::Result<SmoothingPasses, Vec<[f32; 3]>> {
    let SmoothingMethod::Laplacian { relaxation } = options.method else {
        return Err(scratch);
    };
    let count = mesh.vertex_count();
    let medium = (4_096..=65_536).contains(&count) && pool.is_some();
    let huge = (65_537..=524_288).contains(&count) && pool.is_none();
    if (!medium && !huge)
        || (medium && options.iterations < 2)
        || (huge && options.iterations < 10)
        || options.convergence_threshold != 0.0
        || options.weighting != SmoothingWeighting::Uniform
        || options.boundary != SmoothingConstraint::Free
        || options.non_manifold != SmoothingConstraint::Free
        || options.orientation_conflict != SmoothingConstraint::Free
        || options.degenerate != SmoothingConstraint::Free
        || pool.map_or_else(
            rayon::current_num_threads,
            rayon::ThreadPool::current_num_threads,
        ) < 2
        || (pool.is_none() && rayon::current_thread_index().is_some())
    {
        return Err(scratch);
    }
    let CsrOffsets::Compact(offsets) = &stencil.neighbors.offsets else {
        return Err(scratch);
    };
    static FUSED_RUN: Mutex<()> = Mutex::new(());
    let Some(_exclusive_run) = FUSED_RUN.try_lock() else {
        // Concurrent callers retain the ordinary work-stealing path. This
        // avoids cross-call broadcast barriers while keeping their progress
        // independent instead of serializing on a global runtime lock.
        return Err(scratch);
    };

    scratch.resize(count, [0.0; 3]);
    let mut second = Vec::<std::mem::MaybeUninit<[f32; 3]>>::with_capacity(count);
    // SAFETY: every bit pattern is valid for `MaybeUninit`; all elements are
    // written by the joined fused schedule before conversion back to positions.
    unsafe { second.set_len(count) };
    let first_buffer = SharedPositionBuffer(scratch.as_mut_ptr());
    let second_buffer = SharedPositionBuffer(second.as_mut_ptr().cast());
    let source = SharedPositionBuffer(mesh.vertices().as_ptr().cast_mut());
    let workers = pool.map_or_else(
        rayon::current_num_threads,
        rayon::ThreadPool::current_num_threads,
    );
    let block_size = if medium {
        count.div_ceil(workers)
    } else {
        2_048
    };
    let block_count = count.div_ceil(block_size);
    let arrived = std::sync::atomic::AtomicUsize::new(0);
    let generation = std::sync::atomic::AtomicUsize::new(0);
    let indices = &stencil.neighbors.indices;
    let source_displacements = &stencil.uniform_source_displacements;

    let run_worker = |context: rayon::BroadcastContext<'_>| {
        let worker = context.index();
        for pass in 0..options.iterations {
            let input = if pass == 0 {
                source.read()
            } else if pass % 2 == 1 {
                first_buffer.read()
            } else {
                second_buffer.read()
            };
            let output = if pass % 2 == 0 {
                first_buffer.write()
            } else {
                second_buffer.write()
            };
            let mut block = worker;
            while block < block_count {
                let start = block * block_size;
                let end = (start + block_size).min(count);
                for vertex in start..end {
                    // SAFETY: compact offsets delimit validated source indices;
                    // strided block ownership gives this worker exclusive output.
                    unsafe {
                        let current = Vec3::from(*input.add(vertex));
                        let begin = *offsets.get_unchecked(vertex) as usize;
                        let finish = *offsets.get_unchecked(vertex + 1) as usize;
                        let result = if begin == finish {
                            current
                        } else if pass == 0 && source_displacements.len() == count {
                            current
                                + Vec3::from(*source_displacements.get_unchecked(vertex))
                                    * relaxation
                        } else {
                            let neighbors = indices.get_unchecked(begin..finish);
                            let sum = neighbors.iter().fold(Vec3::ZERO, |sum, &neighbor| {
                                sum + Vec3::from(*input.add(neighbor as usize))
                            });
                            current
                                + (sum / neighbors.len() as f32 - current) * relaxation
                        };
                        output.add(vertex).write(result.to_array());
                    }
                }
                block += workers;
            }

            // No worker reads the final destination as another pass. The
            // enclosing broadcast join is already the required completion
            // barrier, so avoid an additional atomic rendezvous here.
            if pass + 1 == options.iterations {
                break;
            }
            let observed = generation.load(std::sync::atomic::Ordering::Acquire);
            if arrived.fetch_add(1, std::sync::atomic::Ordering::AcqRel) + 1 == workers {
                arrived.store(0, std::sync::atomic::Ordering::Relaxed);
                generation.fetch_add(1, std::sync::atomic::Ordering::Release);
            } else {
                while generation.load(std::sync::atomic::Ordering::Acquire) == observed {
                    std::hint::spin_loop();
                }
            }
        }
    };
    if let Some(pool) = pool {
        drop(pool.broadcast(run_worker));
    } else {
        drop(rayon::broadcast(run_worker));
    }

    let second = unsafe { assume_initialized_positions(second) };
    let (positions, scratch) = if options.iterations % 2 == 1 {
        (scratch, second)
    } else {
        (second, scratch)
    };
    Ok(SmoothingPasses {
        positions,
        scratch,
        completed_iterations: options.iterations,
        completed_passes: options.iterations,
        converged: false,
        maximum_step_displacement: 0.0,
    })
}

fn run_passes<const MEASURE_DISPLACEMENT: bool>(
    mesh: &Mesh,
    options: MeshSmoothingOptions,
    stencil: &SmoothingStencil,
    scratch: Vec<[f32; 3]>,
) -> SmoothingPasses {
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(pool) = bounded_smoothing_pool(mesh.vertex_count()) {
        if !MEASURE_DISPLACEMENT {
            match try_run_fused_uniform_passes(mesh, options, stencil, scratch, Some(pool)) {
                Ok(passes) => return passes,
                Err(returned) => {
                    return pool.install(|| {
                        run_passes_inner::<MEASURE_DISPLACEMENT>(
                            mesh, options, stencil, returned,
                        )
                    });
                }
            }
        }
        return pool
            .install(|| run_passes_inner::<MEASURE_DISPLACEMENT>(mesh, options, stencil, scratch));
    }
    run_passes_inner::<MEASURE_DISPLACEMENT>(mesh, options, stencil, scratch)
}

fn run_passes_inner<const MEASURE_DISPLACEMENT: bool>(
    mesh: &Mesh,
    options: MeshSmoothingOptions,
    stencil: &SmoothingStencil,
    mut scratch: Vec<[f32; 3]>,
) -> SmoothingPasses {
    #[cfg(not(target_arch = "wasm32"))]
    if !MEASURE_DISPLACEMENT {
        match try_run_fused_uniform_passes(mesh, options, stencil, scratch, None) {
            Ok(passes) => return passes,
            Err(returned) => scratch = returned,
        }
    }

    // An interior vertex always takes the free displacement. Resolve that
    // policy once for an entirely interior stencil, before the repeated
    // vertex loop. Keep the original options for scheduling and validation.
    let options = if options.iterations != 0
        && options.weighting == SmoothingWeighting::Uniform
        && !is_uniform_free(options)
        && stencil.classes.iter().all(|&class| class == VertexClass::Interior)
    {
        MeshSmoothingOptions {
            boundary: SmoothingConstraint::Free,
            non_manifold: SmoothingConstraint::Free,
            orientation_conflict: SmoothingConstraint::Free,
            degenerate: SmoothingConstraint::Free,
            ..options
        }
    } else {
        options
    };

    // Laplacian passes begin directly from the immutable source. The first
    // pass never mutates it, and the fresh-output path initializes the one
    // required owned buffer without first copying source positions into it.
    let mut positions = if matches!(options.method, SmoothingMethod::Laplacian { .. }) {
        Cow::Borrowed(mesh.vertices())
    } else {
        Cow::Owned(mesh.vertices().to_vec())
    };
    let mut completed_iterations = 0_u32;
    let mut completed_passes = 0_u32;
    let mut converged = false;
    let mut maximum_step_displacement = 0.0_f64;

    for _ in 0..options.iterations {
        let iteration_maximum = match options.method {
            SmoothingMethod::Laplacian { relaxation } => {
                let (next, step) = if completed_passes == 0
                    && is_uniform_free(options)
                    && stencil.uniform_source_displacements.len() == mesh.vertex_count()
                {
                    apply_cached_source_uniform_pass::<MEASURE_DISPLACEMENT>(
                        mesh.vertices(),
                        stencil,
                        relaxation,
                        std::mem::take(&mut scratch),
                    )
                } else {
                    apply_pass::<MEASURE_DISPLACEMENT>(
                        &positions,
                        stencil,
                        options,
                        relaxation,
                        std::mem::take(&mut scratch),
                    )
                };
                scratch = replace_pass_positions(&mut positions, next);
                completed_passes += 1;
                step
            }
            SmoothingMethod::Taubin {
                forward_relaxation,
                reverse_relaxation,
            } => {
                let (next, forward_step) = apply_pass::<MEASURE_DISPLACEMENT>(
                    &positions,
                    stencil,
                    options,
                    forward_relaxation,
                    std::mem::take(&mut scratch),
                );
                scratch = replace_pass_positions(&mut positions, next);
                let (next, reverse_step) = apply_pass::<MEASURE_DISPLACEMENT>(
                    &positions,
                    stencil,
                    options,
                    reverse_relaxation,
                    std::mem::take(&mut scratch),
                );
                scratch = replace_pass_positions(&mut positions, next);
                completed_passes += 2;
                forward_step.max(reverse_step)
            }
        };
        completed_iterations += 1;
        maximum_step_displacement = maximum_step_displacement.max(iteration_maximum);
        if options.convergence_threshold > 0.0
            && iteration_maximum <= f64::from(options.convergence_threshold)
        {
            converged = true;
            break;
        }
    }

    SmoothingPasses {
        positions: positions.into_owned(),
        scratch,
        completed_iterations,
        completed_passes,
        converged,
        maximum_step_displacement,
    }
}

fn replace_pass_positions(
    positions: &mut Cow<'_, [[f32; 3]]>,
    next: Vec<[f32; 3]>,
) -> Vec<[f32; 3]> {
    match std::mem::replace(positions, Cow::Owned(next)) {
        Cow::Borrowed(_) => Vec::new(),
        Cow::Owned(previous) => previous,
    }
}

fn smooth_prepared(
    mesh: &Mesh,
    options: MeshSmoothingOptions,
    topology_before: TopologyReport,
    stencil: &SmoothingStencil,
) -> Result<MeshSmoothingResult> {
    let vertex_classes = stencil.class_counts();
    debug_assert_eq!(vertex_classes.total(), mesh.vertex_count());
    let source_positions = mesh.vertices();
    let SmoothingPasses {
        positions,
        completed_iterations,
        completed_passes,
        converged,
        maximum_step_displacement,
        scratch: _,
    } = run_passes::<true>(mesh, options, stencil, Vec::new());
    let displacement = displacement_statistics(source_positions, &positions);
    let unchanged = source_positions == positions;
    let output = if unchanged {
        mesh.clone()
    } else {
        Mesh::new_with_attributes(
            positions,
            mesh.triangles().to_vec(),
            mesh.attributes().clone(),
            mesh.triangle_materials().map(<[u32]>::to_vec),
        )?
    };
    let topology_after = if unchanged {
        topology_before.clone()
    } else {
        output.topology_report()
    };

    Ok(MeshSmoothingResult {
        mesh: output,
        report: MeshSmoothingReport {
            topology_before,
            topology_after,
            vertex_classes,
            requested_iterations: options.iterations,
            completed_iterations,
            completed_passes,
            converged,
            moved_vertices: displacement.moved_vertices,
            fixed_vertices: stencil.fixed_vertex_count(options, source_positions),
            total_displacement: displacement.total,
            mean_displacement: displacement.mean,
            root_mean_square_displacement: displacement.root_mean_square,
            maximum_displacement: displacement.maximum,
            maximum_step_displacement,
        },
    })
}

fn validate_options(options: MeshSmoothingOptions) -> Result<()> {
    let valid_method = match options.method {
        SmoothingMethod::Laplacian { relaxation } => {
            relaxation.is_finite() && (0.0..=1.0).contains(&relaxation)
        }
        SmoothingMethod::Taubin {
            forward_relaxation,
            reverse_relaxation,
        } => {
            forward_relaxation.is_finite()
                && reverse_relaxation.is_finite()
                && (0.0..=1.0).contains(&forward_relaxation)
                && (-1.0..=0.0).contains(&reverse_relaxation)
        }
    };
    let valid_opposition = options.feature_tangent_minimum_opposition.is_finite()
        && (0.0..=1.0).contains(&options.feature_tangent_minimum_opposition);
    let valid_convergence =
        options.convergence_threshold.is_finite() && options.convergence_threshold >= 0.0;
    if valid_method && valid_opposition && valid_convergence {
        Ok(())
    } else {
        Err(Error::InvalidOutput(
            "invalid mesh smoothing options: relaxation, convergence, and feature opposition must be finite and in their documented ranges"
                .to_owned(),
        ))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VertexClass {
    Interior,
    Boundary,
    OrientationConflict,
    NonManifold,
    Degenerate,
    Unreferenced,
}

impl VertexClass {
    fn constraint(self, options: MeshSmoothingOptions) -> SmoothingConstraint {
        match self {
            Self::Interior => SmoothingConstraint::Free,
            Self::Boundary => options.boundary,
            Self::OrientationConflict => options.orientation_conflict,
            Self::NonManifold => options.non_manifold,
            Self::Degenerate => options.degenerate,
            Self::Unreferenced => SmoothingConstraint::Fixed,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EdgeClass {
    Ordinary,
    Boundary,
    OrientationConflict,
    NonManifold,
}

#[derive(Clone, Copy)]
struct EdgeRecord {
    vertices: [u32; 2],
    class: EdgeClass,
}

struct CsrNeighbors {
    offsets: CsrOffsets,
    indices: Vec<u32>,
}

enum CsrOffsets {
    Compact(Vec<u32>),
    Wide(Vec<usize>),
}

impl CsrOffsets {
    // Input is the monotone CSR prefix sum. Only offsets are compacted: sorted
    // neighbor IDs and floating-point addition order remain unchanged. Preserve
    // a wide representation when the final offset cannot be represented.
    fn from_monotone(offsets: Vec<usize>) -> Self {
        if u32::try_from(offsets.last().copied().unwrap_or(0)).is_ok() {
            Self::Compact(offsets.into_iter().map(|offset| offset as u32).collect())
        } else {
            Self::Wide(offsets)
        }
    }

    fn range(&self, vertex: usize) -> std::ops::Range<usize> {
        match self {
            Self::Compact(offsets) => offsets[vertex] as usize..offsets[vertex + 1] as usize,
            Self::Wide(offsets) => offsets[vertex]..offsets[vertex + 1],
        }
    }

    /// Returns a row range without checking the two offset accesses.
    ///
    /// # Safety
    ///
    /// `vertex + 1` must be within the retained offset array.
    unsafe fn range_unchecked(&self, vertex: usize) -> std::ops::Range<usize> {
        match self {
            Self::Compact(offsets) => {
                // SAFETY: guaranteed by this method's caller.
                unsafe {
                    *offsets.get_unchecked(vertex) as usize
                        ..*offsets.get_unchecked(vertex + 1) as usize
                }
            }
            Self::Wide(offsets) => {
                // SAFETY: guaranteed by this method's caller.
                unsafe { *offsets.get_unchecked(vertex)..*offsets.get_unchecked(vertex + 1) }
            }
        }
    }
}

impl CsrNeighbors {
    fn from_edges(
        vertex_count: usize,
        edges: &[EdgeRecord],
        feature_classes: &[VertexClass],
    ) -> Self {
        let mut degrees = vec![0_usize; vertex_count];
        for edge in edges {
            let [a, b] = edge.vertices;
            if feature_classes.is_empty()
                || edge_matches_vertex(edge.class, feature_classes[a as usize])
            {
                degrees[a as usize] += 1;
            }
            if feature_classes.is_empty()
                || edge_matches_vertex(edge.class, feature_classes[b as usize])
            {
                degrees[b as usize] += 1;
            }
        }

        let mut offsets = Vec::with_capacity(vertex_count + 1);
        offsets.push(0);
        for degree in degrees {
            offsets.push(offsets.last().copied().unwrap_or(0) + degree);
        }
        let mut indices = vec![0_u32; *offsets.last().unwrap_or(&0)];
        let mut cursors = offsets[..vertex_count].to_vec();
        for edge in edges {
            let [a, b] = edge.vertices;
            if feature_classes.is_empty()
                || edge_matches_vertex(edge.class, feature_classes[a as usize])
            {
                indices[cursors[a as usize]] = b;
                cursors[a as usize] += 1;
            }
            if feature_classes.is_empty()
                || edge_matches_vertex(edge.class, feature_classes[b as usize])
            {
                indices[cursors[b as usize]] = a;
                cursors[b as usize] += 1;
            }
        }
        for vertex in 0..vertex_count {
            indices[offsets[vertex]..offsets[vertex + 1]].sort_unstable();
        }
        Self {
            offsets: CsrOffsets::from_monotone(offsets),
            indices,
        }
    }

    fn get(&self, vertex: usize) -> &[u32] {
        &self.indices[self.offsets.range(vertex)]
    }

    /// Returns one CSR row without repeating construction-time bounds checks.
    ///
    /// # Safety
    ///
    /// `vertex` must name a row in this CSR and all retained offsets must still
    /// delimit `indices`. Both invariants hold for immutable smoothing stencils.
    unsafe fn get_unchecked(&self, vertex: usize) -> &[u32] {
        // SAFETY: guaranteed by this method's caller.
        let range = unsafe { self.offsets.range_unchecked(vertex) };
        // SAFETY: CSR construction derives every offset from `indices.len()`;
        // neither collection is mutated after the stencil is built.
        unsafe { self.indices.get_unchecked(range) }
    }
}

#[cfg(test)]
mod compact_offset_tests {
    use super::CsrOffsets;

    #[test]
    fn compact_offsets_preserve_empty_and_maximum_rows() {
        let offsets = CsrOffsets::from_monotone(vec![0, 0, 3, u32::MAX as usize]);
        assert!(matches!(&offsets, CsrOffsets::Compact(_)));
        assert_eq!(offsets.range(0), 0..0);
        assert_eq!(offsets.range(1), 0..3);
        assert_eq!(offsets.range(2), 3..u32::MAX as usize);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn wide_offsets_preserve_rows_past_u32_without_large_allocation() {
        let end = u32::MAX as usize + 7;
        let offsets = CsrOffsets::from_monotone(vec![0, u32::MAX as usize, end]);
        assert!(matches!(&offsets, CsrOffsets::Wide(_)));
        assert_eq!(offsets.range(0), 0..u32::MAX as usize);
        assert_eq!(offsets.range(1), u32::MAX as usize..end);
    }
}

fn edge_matches_vertex(edge: EdgeClass, vertex: VertexClass) -> bool {
    matches!(
        (edge, vertex),
        (EdgeClass::Boundary, VertexClass::Boundary)
            | (
                EdgeClass::OrientationConflict,
                VertexClass::OrientationConflict
            )
            | (EdgeClass::NonManifold, VertexClass::NonManifold)
    )
}

struct SmoothingStencil {
    neighbors: CsrNeighbors,
    feature_neighbors: CsrNeighbors,
    classes: Vec<VertexClass>,
    uniform_source_displacements: Vec<[f32; 3]>,
}

impl SmoothingStencil {
    fn build(mesh: &Mesh) -> Self {
        let mut edge_events = Vec::with_capacity(mesh.triangle_count().saturating_mul(3));
        let mut referenced = vec![false; mesh.vertex_count()];
        let mut degenerate = vec![false; mesh.vertex_count()];

        for &[a, b, c] in mesh.triangles() {
            for vertex in [a, b, c] {
                referenced[vertex as usize] = true;
            }
            if triangle_is_degenerate(mesh, [a, b, c]) {
                for vertex in [a, b, c] {
                    degenerate[vertex as usize] = true;
                }
            }
            for (from, to) in [(a, b), (b, c), (c, a)] {
                if from == to {
                    continue;
                }
                let (minimum, maximum, direction) = if from < to {
                    (from, to, 1_i8)
                } else {
                    (to, from, -1_i8)
                };
                edge_events.push((edge_key(minimum, maximum), direction));
            }
        }
        edge_events.sort_unstable();

        let mut records = Vec::new();
        let mut boundary = vec![false; mesh.vertex_count()];
        let mut orientation = vec![false; mesh.vertex_count()];
        let mut non_manifold = vec![false; mesh.vertex_count()];
        let mut offset = 0;
        while offset < edge_events.len() {
            let key = edge_events[offset].0;
            let mut end = offset + 1;
            let mut direction_balance = i32::from(edge_events[offset].1);
            while end < edge_events.len() && edge_events[end].0 == key {
                direction_balance += i32::from(edge_events[end].1);
                end += 1;
            }
            let class = match end - offset {
                1 => EdgeClass::Boundary,
                2 if direction_balance != 0 => EdgeClass::OrientationConflict,
                2 => EdgeClass::Ordinary,
                _ => EdgeClass::NonManifold,
            };
            let vertices = [(key >> 32) as u32, key as u32];
            for &vertex in &vertices {
                match class {
                    EdgeClass::Ordinary => {}
                    EdgeClass::Boundary => boundary[vertex as usize] = true,
                    EdgeClass::OrientationConflict => orientation[vertex as usize] = true,
                    EdgeClass::NonManifold => non_manifold[vertex as usize] = true,
                }
            }
            records.push(EdgeRecord { vertices, class });
            offset = end;
        }

        let classes = (0..mesh.vertex_count())
            .map(|vertex| {
                if !referenced[vertex] {
                    VertexClass::Unreferenced
                } else if degenerate[vertex] {
                    VertexClass::Degenerate
                } else if non_manifold[vertex] {
                    VertexClass::NonManifold
                } else if orientation[vertex] {
                    VertexClass::OrientationConflict
                } else if boundary[vertex] {
                    VertexClass::Boundary
                } else {
                    VertexClass::Interior
                }
            })
            .collect::<Vec<_>>();
        let neighbors = CsrNeighbors::from_edges(mesh.vertex_count(), &records, &[]);
        let feature_neighbors = CsrNeighbors::from_edges(mesh.vertex_count(), &records, &classes);
        let uniform_source_displacements = if mesh.vertex_count() <= 65_536 {
            let displacements = (0..mesh.vertex_count())
                .map(|vertex| {
                    let current = Vec3::from(mesh.vertices()[vertex]);
                    let adjacent = neighbors.get(vertex);
                    if adjacent.is_empty() {
                        return [0.0; 3];
                    }
                    let sum = adjacent.iter().fold(Vec3::ZERO, |sum, &neighbor| {
                        sum + Vec3::from(mesh.vertices()[neighbor as usize])
                    });
                    (sum / adjacent.len() as f32 - current).to_array()
                })
                .collect::<Vec<_>>();
            // A finite source plus a finite source-to-neighbor-average
            // displacement and a relaxation in [0, 1] produces a finite point
            // on that segment. Extreme coordinates whose accumulation or
            // subtraction overflows deliberately use the general checked path.
            if displacements
                .iter()
                .all(|&displacement| Vec3::from(displacement).is_finite())
            {
                displacements
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        Self {
            neighbors,
            feature_neighbors,
            classes,
            uniform_source_displacements,
        }
    }

    fn class_counts(&self) -> SmoothingVertexClasses {
        let mut counts = SmoothingVertexClasses::default();
        for class in &self.classes {
            match class {
                VertexClass::Interior => counts.interior += 1,
                VertexClass::Boundary => counts.boundary += 1,
                VertexClass::OrientationConflict => counts.orientation_conflict += 1,
                VertexClass::NonManifold => counts.non_manifold += 1,
                VertexClass::Degenerate => counts.degenerate += 1,
                VertexClass::Unreferenced => counts.unreferenced += 1,
            }
        }
        counts
    }

    fn fixed_vertex_count(&self, options: MeshSmoothingOptions, positions: &[[f32; 3]]) -> usize {
        self.classes
            .iter()
            .enumerate()
            .filter(|&(vertex, class)| match class.constraint(options) {
                SmoothingConstraint::Free => self.neighbors.get(vertex).is_empty(),
                SmoothingConstraint::Fixed => true,
                SmoothingConstraint::FeatureTangent => feature_tangent_direction(
                    Vec3::from(positions[vertex]),
                    positions,
                    self.feature_neighbors.get(vertex),
                    options.feature_tangent_minimum_opposition,
                )
                .is_none(),
            })
            .count()
    }
}

fn edge_key(minimum: u32, maximum: u32) -> u64 {
    (u64::from(minimum) << 32) | u64::from(maximum)
}

fn is_uniform_free(options: MeshSmoothingOptions) -> bool {
    options.weighting == SmoothingWeighting::Uniform
        && options.boundary == SmoothingConstraint::Free
        && options.non_manifold == SmoothingConstraint::Free
        && options.orientation_conflict == SmoothingConstraint::Free
        && options.degenerate == SmoothingConstraint::Free
}

fn apply_cached_source_uniform_pass<const MEASURE_DISPLACEMENT: bool>(
    positions: &[[f32; 3]],
    stencil: &SmoothingStencil,
    relaxation: f32,
    mut next: Vec<[f32; 3]>,
) -> (Vec<[f32; 3]>, f64) {
    debug_assert_eq!(positions.len(), stencil.uniform_source_displacements.len());
    let CsrOffsets::Compact(offsets) = &stencil.neighbors.offsets else {
        unreachable!("cached source displacements require compact offsets")
    };
    fill_pass(positions.len(), &mut next, |vertex| {
        // SAFETY: preparation builds one offset and displacement per source
        // vertex; compact offsets delimit the same immutable stencil.
        let current = Vec3::from(unsafe { *positions.get_unchecked(vertex) });
        let begin = unsafe { *offsets.get_unchecked(vertex) };
        let end = unsafe { *offsets.get_unchecked(vertex + 1) };
        if begin == end {
            current.to_array()
        } else {
            (current
                + Vec3::from(unsafe {
                    *stencil.uniform_source_displacements.get_unchecked(vertex)
                }) * relaxation)
                .to_array()
        }
    });
    if !MEASURE_DISPLACEMENT {
        return (next, 0.0);
    }
    let maximum = positions
        .iter()
        .zip(&next)
        .map(|(&before, &after)| {
            let before = before.map(f64::from);
            let after = after.map(f64::from);
            ((after[0] - before[0]).powi(2)
                + (after[1] - before[1]).powi(2)
                + (after[2] - before[2]).powi(2))
            .sqrt()
        })
        .fold(0.0_f64, f64::max);
    (next, maximum)
}

fn apply_pass<const MEASURE_DISPLACEMENT: bool>(
    positions: &[[f32; 3]],
    stencil: &SmoothingStencil,
    options: MeshSmoothingOptions,
    relaxation: f32,
    mut next: Vec<[f32; 3]>,
) -> (Vec<[f32; 3]>, f64) {
    if is_uniform_free(options) {
        match &stencil.neighbors.offsets {
            CsrOffsets::Compact(offsets) => {
                let indices = &stencil.neighbors.indices;
                fill_pass(positions.len(), &mut next, |vertex| {
                    // SAFETY: the immutable stencil and positions share the
                    // source's vertex range; compact offsets delimit indices.
                    let current = Vec3::from(unsafe { *positions.get_unchecked(vertex) });
                    let start = unsafe { *offsets.get_unchecked(vertex) as usize };
                    let end = unsafe { *offsets.get_unchecked(vertex + 1) as usize };
                    if start == end {
                        return current.to_array();
                    }
                    let neighbors = unsafe { indices.get_unchecked(start..end) };
                    let sum = neighbors.iter().fold(Vec3::ZERO, |sum, &neighbor| {
                        sum + Vec3::from(unsafe {
                            *positions.get_unchecked(neighbor as usize)
                        })
                    });
                    (current + (sum / neighbors.len() as f32 - current) * relaxation).to_array()
                });
            }
            CsrOffsets::Wide(_) => {
                fill_pass(positions.len(), &mut next, |vertex| {
                    // SAFETY: `fill_pass` visits exactly the source-sized
                    // vertex range, and this stencil was built for that source.
                    let current = Vec3::from(unsafe { *positions.get_unchecked(vertex) });
                    let neighbors = unsafe { stencil.neighbors.get_unchecked(vertex) };
                    if neighbors.is_empty() {
                        return current.to_array();
                    }
                    let sum = neighbors.iter().fold(Vec3::ZERO, |sum, &neighbor| {
                        sum + Vec3::from(unsafe {
                            *positions.get_unchecked(neighbor as usize)
                        })
                    });
                    (current + (sum / neighbors.len() as f32 - current) * relaxation).to_array()
                });
            }
        }
    } else {
        fill_pass(positions.len(), &mut next, |vertex| {
            smooth_vertex(positions, stencil, options, relaxation, vertex)
        });
    }

    if !MEASURE_DISPLACEMENT {
        return (next, 0.0);
    }
    let maximum = positions
        .iter()
        .zip(&next)
        .map(|(&before, &after)| {
            let before = before.map(f64::from);
            let after = after.map(f64::from);
            ((after[0] - before[0]).powi(2)
                + (after[1] - before[1]).powi(2)
                + (after[2] - before[2]).powi(2))
            .sqrt()
        })
        .fold(0.0_f64, f64::max);
    (next, maximum)
}

fn fill_pass(
    count: usize,
    next: &mut Vec<[f32; 3]>,
    project: impl Fn(usize) -> [f32; 3] + Sync + Send,
) {
    #[cfg(not(target_arch = "wasm32"))]
    if count >= PARALLEL_VERTEX_THRESHOLD {
        // Later passes already own initialized storage. Overwrite it directly
        // instead of rebuilding the collection; never initialize an extra
        // scratch buffer merely to use this path on the first pass.
        if next.len() == count {
            if count <= 65_536 {
                // Bound repeated medium-pass scheduling to coarse disjoint
                // tasks. Do not force first-pass initialization or constrain
                // larger stencils, whose load balancing needs differ.
                fill_initialized_medium_pass(next, &project);
                return;
            }
            next.par_iter_mut()
                .enumerate()
                .for_each(|(vertex, output)| *output = project(vertex));
            return;
        }
        next.clear();
        if count <= 65_536 {
            fill_fresh_medium_pass(count, next, &project);
            return;
        }
        (0..count)
            .into_par_iter()
            .map(project)
            .collect_into_vec(next);
        return;
    }
    next.clear();
    next.extend((0..count).map(project));
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn fill_fresh_medium_pass(
    count: usize,
    next: &mut Vec<[f32; 3]>,
    project: &(impl Fn(usize) -> [f32; 3] + Sync + Send),
) {
    next.reserve(count);
    let outputs = &mut next.spare_capacity_mut()[..count];
    let chunk_size = count.div_ceil(rayon::current_num_threads());
    outputs
        .par_chunks_mut(chunk_size)
        .enumerate()
        .for_each(|(chunk, outputs)| {
            let start = chunk * chunk_size;
            for (offset, output) in outputs.iter_mut().enumerate() {
                output.write(project(start + offset));
            }
        });
    // SAFETY: every element in the claimed range was initialized above. A
    // projection panic skips this statement and leaves the vector length zero.
    unsafe { next.set_len(count) };
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn fill_initialized_medium_pass(
    next: &mut [[f32; 3]],
    project: &(impl Fn(usize) -> [f32; 3] + Sync + Send),
) {
    let chunk_size = next.len().div_ceil(rayon::current_num_threads());
    next.par_chunks_mut(chunk_size)
        .enumerate()
        .for_each(|(chunk, outputs)| {
            let start = chunk * chunk_size;
            for (offset, output) in outputs.iter_mut().enumerate() {
                *output = project(start + offset);
            }
        });
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod pass_partition_tests {
    use super::fill_pass;

    #[test]
    fn initialized_and_fresh_passes_cover_uneven_partitions() {
        for threads in [1, 2, 3, 4, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                for count in [4095, 4096, 4097, 8191, 65535, 65536, 65537] {
                    for initialized in [false, true] {
                        let mut next = if initialized {
                            vec![[f32::NAN; 3]; count]
                        } else {
                            Vec::new()
                        };
                        fill_pass(count, &mut next, |index| {
                            [index as f32, -(index as f32), (index % 7) as f32]
                        });
                        assert_eq!(next.len(), count);
                        for (index, position) in next.into_iter().enumerate() {
                            assert_eq!(
                                position,
                                [index as f32, -(index as f32), (index % 7) as f32]
                            );
                        }
                    }
                }
            });
        }
    }
}

fn smooth_vertex(
    positions: &[[f32; 3]],
    stencil: &SmoothingStencil,
    options: MeshSmoothingOptions,
    relaxation: f32,
    vertex: usize,
) -> [f32; 3] {
    let current = Vec3::from(positions[vertex]);
    let neighbors = stencil.neighbors.get(vertex);
    if neighbors.is_empty() {
        return current.to_array();
    }
    let target = match options.weighting {
        SmoothingWeighting::Uniform => {
            let sum = neighbors.iter().fold(Vec3::ZERO, |sum, &neighbor| {
                sum + Vec3::from(positions[neighbor as usize])
            });
            sum / neighbors.len() as f32
        }
        SmoothingWeighting::InverseDistance => {
            let mut weighted_sum = Vec3::ZERO;
            let mut weight_sum = 0.0_f32;
            for &neighbor in neighbors {
                let position = Vec3::from(positions[neighbor as usize]);
                let distance = position.distance(current);
                if distance == 0.0 {
                    return current.to_array();
                }
                let weight = distance.recip();
                weighted_sum += position * weight;
                weight_sum += weight;
            }
            weighted_sum / weight_sum
        }
    };
    let displacement = (target - current) * relaxation;
    let constrained = match stencil.classes[vertex].constraint(options) {
        SmoothingConstraint::Free => displacement,
        SmoothingConstraint::Fixed => Vec3::ZERO,
        SmoothingConstraint::FeatureTangent => project_onto_feature_tangent(
            displacement,
            current,
            positions,
            stencil.feature_neighbors.get(vertex),
            options.feature_tangent_minimum_opposition,
        ),
    };
    (current + constrained).to_array()
}

fn project_onto_feature_tangent(
    displacement: Vec3,
    current: Vec3,
    positions: &[[f32; 3]],
    feature_neighbors: &[u32],
    minimum_opposition: f32,
) -> Vec3 {
    feature_tangent_direction(current, positions, feature_neighbors, minimum_opposition)
        .map_or(Vec3::ZERO, |tangent| tangent * displacement.dot(tangent))
}

fn feature_tangent_direction(
    current: Vec3,
    positions: &[[f32; 3]],
    feature_neighbors: &[u32],
    minimum_opposition: f32,
) -> Option<Vec3> {
    let tangent = match *feature_neighbors {
        [neighbor] => (Vec3::from(positions[neighbor as usize]) - current).normalize_or_zero(),
        [first, second] => {
            let first_direction =
                (Vec3::from(positions[first as usize]) - current).normalize_or_zero();
            let second_direction =
                (Vec3::from(positions[second as usize]) - current).normalize_or_zero();
            if first_direction == Vec3::ZERO
                || second_direction == Vec3::ZERO
                || -first_direction.dot(second_direction) < minimum_opposition
            {
                Vec3::ZERO
            } else {
                (Vec3::from(positions[second as usize]) - Vec3::from(positions[first as usize]))
                    .normalize_or_zero()
            }
        }
        _ => Vec3::ZERO,
    };
    (tangent != Vec3::ZERO).then_some(tangent)
}

#[derive(Clone, Copy, Default)]
struct DisplacementStatistics {
    moved_vertices: usize,
    total: f64,
    mean: f64,
    root_mean_square: f64,
    maximum: f64,
}

fn displacement_statistics(source: &[[f32; 3]], output: &[[f32; 3]]) -> DisplacementStatistics {
    let mut result = DisplacementStatistics::default();
    let mut squared_total = 0.0_f64;
    for (&source, &output) in source.iter().zip(output) {
        if source != output {
            result.moved_vertices += 1;
        }
        let source = source.map(f64::from);
        let output = output.map(f64::from);
        let distance = ((output[0] - source[0]).powi(2)
            + (output[1] - source[1]).powi(2)
            + (output[2] - source[2]).powi(2))
        .sqrt();
        result.total += distance;
        squared_total += distance * distance;
        result.maximum = result.maximum.max(distance);
    }
    if !source.is_empty() {
        result.mean = result.total / source.len() as f64;
        result.root_mean_square = (squared_total / source.len() as f64).sqrt();
    }
    result
}
