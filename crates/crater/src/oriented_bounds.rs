//! Deterministic bounding boxes for finite, `f32`-stored 3D point sets.
//!
//! This module deliberately ignores triangle incidence. Consequently the mesh
//! entry point has the same semantics for closed, open, non-manifold,
//! inconsistently oriented, duplicate, and degenerate triangle soups, and it
//! includes unreferenced vertices. No repair or tolerance weld is performed.
//!
//! [`BoundsMethod::HullFacetFrames`] exhaustively evaluates the frame family
//! whose third axis is a convex-hull facet normal and whose first axis is one
//! of that facet's perimeter edges. It also evaluates the AABB and PCA frames,
//! so it cannot be worse under the selected metric. This is a useful and often
//! substantially tighter search, but it is **not** advertised as the globally
//! minimum-volume 3D oriented box.
//!
//! Positions remain stored as supplied `f32`; centering, covariance,
//! eigensolving, projection, metrics, and support comparisons use `f64`.
//! Facet projection is CPU-only. `Auto` uses the native deterministic Rayon
//! reduction selected by the ignored exact-equivalence A/B test and stays
//! serial on wasm. There is intentionally no GPU performance claim until an
//! equivalent resident-GPU implementation is measured; this API never hides a
//! device upload or readback.

use std::cmp::Ordering;
use std::mem::size_of;
use std::sync::OnceLock;

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use thiserror::Error;

use crate::Mesh;

// Private arithmetic research only; public PCA keeps historical reductions.
#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "oriented_bounds_centered_exact_sum_proof.rs"]
mod centered_exact_sum_proof;
#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "oriented_bounds_centered_rich_trial.rs"]
mod centered_rich_trial;
#[cfg(test)]
#[path = "oriented_bounds_profile.rs"]
mod profile;
#[cfg(target_pointer_width = "64")]
#[path = "oriented_bounds_radix.rs"]
mod radix;

#[path = "oriented_bounds_uninit_radix_trial.rs"]
#[cfg(test)]
mod uninit_radix_trial;

use crate::convex::{
    ConvexHull3d, ConvexHull3dDimension, ConvexHullError, ConvexHullOptions, convex_hull_3d,
};

const EXPANSION_SPLITTER: f64 = 134_217_729.0;

#[cfg(test)]
#[path = "oriented_bounds_anchor_tests.rs"]
mod anchor_tests;

// Architecture trial only: production entry points retain historical reductions.
#[cfg(test)]
#[path = "oriented_bounds_exact_moments_trial.rs"]
mod exact_moments_trial;

#[cfg(all(test, target_pointer_width = "64"))]
#[path = "oriented_bounds_msd_trial.rs"]
mod msd_trial;

#[cfg(all(test, target_arch = "x86_64", target_pointer_width = "64"))]
#[path = "oriented_bounds_axis_support_trial.rs"]
mod axis_support_trial;

/// The affine dimension of the finite input point set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundsDimension {
    Empty,
    Point,
    Segment,
    Planar,
    Solid,
}

/// The CPU algorithms exposed by this module.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BoundsMethod {
    /// World-axis bounds. This is an exact reduction of the stored points.
    AxisAligned,
    /// A covariance principal-axis frame. PCA is deterministic but is not a
    /// minimum-volume guarantee.
    #[default]
    PrincipalAxes,
    /// Exhaustive search over the documented convex-hull facet-edge family.
    HullFacetFrames(FacetFrameOptions),
}

/// Resource policy for the exhaustive hull-facet frame family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FacetFrameOptions {
    /// Maximum number of hull facet-edge frames to evaluate. AABB and PCA do
    /// not count toward this limit. No candidates are silently sampled.
    pub candidate_limit: usize,
    /// How independent frame projections are scheduled. Every mode uses the
    /// same candidates and total ordering, hence returns bit-identical output.
    pub execution: FacetFrameExecution,
}

impl Default for FacetFrameOptions {
    fn default() -> Self {
        Self {
            candidate_limit: 1_000_000,
            execution: FacetFrameExecution::Auto,
        }
    }
}

/// Scheduling policy for the CPU facet-frame reduction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FacetFrameExecution {
    Serial,
    /// Native Rayon evaluation. wasm targets return an explicit error rather
    /// than silently changing the requested execution policy.
    Parallel,
    /// Parallel on native targets above an internal grain threshold; serial on
    /// wasm and for small candidate sets.
    #[default]
    Auto,
}

/// Where the selected box frame came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameProvenance {
    WorldAxes,
    PrincipalAxes,
    /// The hull facet and original input indices defining its perimeter edge.
    HullFacetEdge {
        facet: u32,
        edge_source_points: [usize; 2],
    },
}

/// An input point attaining one local-coordinate support extreme.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SupportWitness {
    pub source_point: usize,
    pub position: [f32; 3],
    /// World-space dot product with the corresponding box axis.
    pub projection: f64,
}

/// Reconstructible intrinsic rectangle for a planar input. This is separate
/// from the enclosing 3D box because a world AABB of an oblique plane has
/// three nonzero extents even though the input's intrinsic dimension is two.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanarBounds {
    pub center: [f64; 3],
    pub axes: [[f64; 3]; 2],
    pub half_extents: [f64; 2],
    /// Min/max witness for the first axis, then the second axis.
    pub support_witnesses: [Option<SupportWitness>; 4],
    pub area: f64,
}

/// A right-handed oriented box. `axes[0..3]` are unit world-space directions.
/// Empty input uses the world frame, zero center/extents, and no witnesses.
#[derive(Clone, Debug, PartialEq)]
pub struct OrientedBox {
    pub center: [f64; 3],
    pub axes: [[f64; 3]; 3],
    pub half_extents: [f64; 3],
    pub dimension: BoundsDimension,
    pub provenance: FrameProvenance,
    /// Min/max witness for x, then y, then z.
    pub support_witnesses: [Option<SupportWitness>; 6],
    /// Present exactly when [`OrientedBox::dimension`] is planar. Its area is
    /// the source of [`OrientedBox::footprint_area`] and half its reported
    /// two-sided surface area.
    pub planar_bounds: Option<PlanarBounds>,
    /// Three-dimensional box volume. It is exactly zero for affine dimension
    /// below three, even if roundoff leaves a tiny normal projection span.
    pub volume: f64,
    /// Surface area of the full box formula for solids; twice the footprint
    /// area for planar sets; zero below dimension two.
    pub surface_area: f64,
    /// Largest box-face area for solids. For planar inputs this is the
    /// enclosing rectangle area recomputed in an intrinsic exact-plane frame,
    /// so floating-point normal thickness is not treated as in-plane width.
    pub footprint_area: f64,
    /// Largest full extent, useful for point and segment inputs.
    pub length: f64,
}

/// A PCA box without source witnesses, affine classification, or derived metrics.
/// Use [`oriented_bounds`] when those richer results are required. This form
/// performs fresh CPU fitting over every input point and retains no cache.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PcaGeometryBox {
    pub center: [f64; 3],
    pub axes: [[f64; 3]; 3],
    pub half_extents: [f64; 3],
}

impl OrientedBox {
    pub fn full_extents(&self) -> [f64; 3] {
        self.half_extents.map(|extent| extent * 2.0)
    }

    /// Tests containment with an explicit caller-owned absolute tolerance.
    pub fn contains(&self, point: [f32; 3], tolerance: f64) -> bool {
        if self.dimension == BoundsDimension::Empty || !tolerance.is_finite() || tolerance < 0.0 {
            return false;
        }
        let delta = sub(point.map(f64::from), self.center);
        (0..3).all(|axis| dot(delta, self.axes[axis]).abs() <= self.half_extents[axis] + tolerance)
    }
}

/// Oriented-bounds construction failures.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum OrientedBoundsError {
    #[error("point {index} contains a non-finite coordinate")]
    NonFinitePoint { index: usize },
    #[error("point count {count} exceeds the u32 provenance limit")]
    TooManyPoints { count: usize },
    #[error("could not reserve capacity for {count} entries in {collection}")]
    CapacityUnavailable {
        collection: &'static str,
        count: usize,
    },
    #[error("hull facet-frame candidate count overflowed usize")]
    CandidateCountOverflow,
    #[error("hull facet-frame search needs {count} candidates, above limit {limit}")]
    CandidateLimitExceeded { count: usize, limit: usize },
    #[cfg(target_arch = "wasm32")]
    #[error("parallel facet-frame execution is unavailable on this target")]
    ParallelUnavailable,
    #[error(transparent)]
    ConvexHull(#[from] ConvexHullError),
}

pub type OrientedBoundsResult<T> = Result<T, OrientedBoundsError>;

/// Cached immutable input. Common reductions, world-axis bounds, and the convex
/// hull are reused across calls. World-axis bounds and hull construction are
/// lazy, so PCA-only requests do not perform an unused world-axis support scan.
#[derive(Debug)]
pub struct PreparedOrientedBounds {
    points: Vec<[f32; 3]>,
    sorted_indices: Vec<usize>,
    anchor: [f64; 3],
    dimension: BoundsDimension,
    covariance: [[f64; 3]; 3],
    planar_normal: Option<[f64; 3]>,
    axis_aligned: OnceLock<OrientedBox>,
    hull: OnceLock<Result<ConvexHull3d, ConvexHullError>>,
    frame_cache: PreparedFrameCache,
}

/// Lazily cached derived frames: the principal-axes box and, for GPU
/// screening, the hull facet-edge frames with their f32 upload layouts.
#[derive(Debug, Default)]
pub(crate) struct PreparedFrameCache {
    principal_axes: OnceLock<OrientedBox>,
    #[cfg(feature = "gpu-core")]
    #[cfg_attr(test, allow(dead_code))]
    gpu_frames: OnceLock<GpuFrameData>,
}

/// Hull facet-edge frames of a solid set in the GPU screening layout.
#[cfg(feature = "gpu-core")]
#[derive(Debug)]
#[cfg_attr(test, allow(dead_code))]
pub(crate) struct GpuFrameData {
    /// Facet-vertex count, which the candidate limit bounds.
    unfiltered_count: usize,
    candidates: Vec<FrameCandidate>,
    /// Three f32 axis rows (`w = 0`) per candidate.
    pub(crate) rows: Vec<[f32; 4]>,
    /// Hull vertices relative to the anchor (f32, `w = 0`).
    pub(crate) hull_offsets: Vec<[f32; 4]>,
    /// GPU resources of the screen over these frames.
    gpu: GpuFrameSlot,
}

/// Opaque GPU resources kept with the frames (`gpu_oriented_bounds` owns
/// their type); a call takes them out while it runs. Native targets only.
#[cfg(feature = "gpu-core")]
#[derive(Debug, Default)]
#[cfg_attr(test, allow(dead_code))]
pub(crate) struct GpuFrameSlot {
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) cached: std::sync::Mutex<Option<Box<dyn std::any::Any + Send>>>,
}

impl PreparedOrientedBounds {
    /// Prepares all finite points. Exact duplicates are retained so witnesses
    /// can name the lowest original input index.
    pub fn from_points(points: &[[f32; 3]]) -> OrientedBoundsResult<Self> {
        validate_points(points)?;

        let mut stored = Vec::new();
        reserve_exact(&mut stored, points.len(), "stored points")?;
        stored.extend_from_slice(points);
        let reductions = prepare_reductions(points)?;
        Ok(Self {
            points: stored,
            sorted_indices: reductions.sorted_indices,
            anchor: reductions.anchor,
            dimension: reductions.dimension,
            covariance: reductions.covariance,
            planar_normal: reductions.planar_normal,
            axis_aligned: OnceLock::new(),
            hull: OnceLock::new(),
            frame_cache: Default::default(),
        })
    }

    /// Mesh topology is intentionally ignored; every stored vertex participates.
    pub fn from_mesh(mesh: &Mesh) -> OrientedBoundsResult<Self> {
        Self::from_points(mesh.vertices())
    }

    pub fn point_count(&self) -> usize {
        self.points.len()
    }

    pub fn dimension(&self) -> BoundsDimension {
        self.dimension
    }

    /// Rust element storage retained by this prepared object. Allocator
    /// metadata and the lazily cached convex hull are excluded.
    pub fn base_storage_bytes(&self) -> usize {
        self.points
            .len()
            .saturating_mul(size_of::<[f32; 3]>())
            .saturating_add(self.sorted_indices.len().saturating_mul(size_of::<usize>()))
    }

    pub fn bounds(&self, method: BoundsMethod) -> OrientedBoundsResult<OrientedBox> {
        match method {
            BoundsMethod::AxisAligned => Ok(self.axis_aligned().clone()),
            BoundsMethod::PrincipalAxes => Ok(self.principal_axes()),
            BoundsMethod::HullFacetFrames(options) => self.hull_facet_frames(options),
        }
    }

    fn axis_aligned(&self) -> &OrientedBox {
        self.axis_aligned.get_or_init(|| {
            evaluate_frame(
                &self.points,
                &self.sorted_indices,
                self.anchor,
                identity_axes(),
                self.dimension,
                self.planar_normal,
                FrameProvenance::WorldAxes,
            )
        })
    }

    fn principal_axes(&self) -> OrientedBox {
        if self.points.is_empty() {
            return self.axis_aligned().clone();
        }
        self.frame_cache
            .principal_axes
            .get_or_init(|| {
                let axes = principal_axes(self.covariance);
                evaluate_frame(
                    &self.points,
                    &self.sorted_indices,
                    self.anchor,
                    axes,
                    self.dimension,
                    self.planar_normal,
                    FrameProvenance::PrincipalAxes,
                )
            })
            .clone()
    }

    fn hull_facet_frames(&self, options: FacetFrameOptions) -> OrientedBoundsResult<OrientedBox> {
        let mut best = choose_better(self.axis_aligned().clone(), self.principal_axes());
        let Some(candidates) = self.facet_frame_candidates(options)? else {
            return Ok(best);
        };
        let candidate_best = self.evaluate_candidates(&candidates, options.execution)?;
        if let Some(candidate) = candidate_best {
            best = choose_better(best, candidate);
        }
        Ok(best)
    }

    /// The hull facet-edge frames, or `None` below the planar dimension.
    fn facet_frame_candidates(
        &self,
        options: FacetFrameOptions,
    ) -> OrientedBoundsResult<Option<Vec<FrameCandidate>>> {
        if self.dimension != BoundsDimension::Planar && self.dimension != BoundsDimension::Solid {
            return Ok(None);
        }
        let hull = self
            .hull
            .get_or_init(|| convex_hull_3d(&self.points, ConvexHullOptions::default()))
            .as_ref()
            .map_err(Clone::clone)?;
        let candidate_count = hull.facets.iter().try_fold(0usize, |sum, facet| {
            sum.checked_add(facet.vertices.len())
                .ok_or(OrientedBoundsError::CandidateCountOverflow)
        })?;
        if candidate_count > options.candidate_limit {
            return Err(OrientedBoundsError::CandidateLimitExceeded {
                count: candidate_count,
                limit: options.candidate_limit,
            });
        }

        let hull_vertices = hull.vertices();
        let mut candidates = Vec::new();
        reserve_exact(
            &mut candidates,
            candidate_count,
            "hull facet-frame candidates",
        )?;
        for (facet_index, facet) in hull.facets.iter().enumerate() {
            if facet.vertices.len() < 3 {
                continue;
            }
            let normal = facet_normal(hull, facet.vertices.as_slice());
            let Some(normal) = normal else { continue };
            for edge_index in 0..facet.vertices.len() {
                let next = (edge_index + 1) % facet.vertices.len();
                let from = facet.vertices[edge_index] as usize;
                let to = facet.vertices[next] as usize;
                let edge = sub(
                    hull_vertices[to].map(f64::from),
                    hull_vertices[from].map(f64::from),
                );
                let Some(edge) = normalize(edge) else {
                    continue;
                };
                let Some(axes) = canonical_frame(edge, normal) else {
                    continue;
                };
                let facet_id = u32::try_from(facet_index).map_err(|_| {
                    OrientedBoundsError::ConvexHull(ConvexHullError::TooManyFacets {
                        count: hull.facets.len(),
                    })
                })?;
                candidates.push(FrameCandidate {
                    axes,
                    provenance: FrameProvenance::HullFacetEdge {
                        facet: facet_id,
                        edge_source_points: [
                            facet.source_points[edge_index],
                            facet.source_points[next],
                        ],
                    },
                });
            }
        }
        Ok(Some(candidates))
    }

    fn evaluate_candidates(
        &self,
        candidates: &[FrameCandidate],
        execution: FacetFrameExecution,
    ) -> OrientedBoundsResult<Option<OrientedBox>> {
        let evaluate = |candidate: &FrameCandidate| {
            evaluate_frame(
                &self.points,
                &self.sorted_indices,
                self.anchor,
                candidate.axes,
                self.dimension,
                self.planar_normal,
                candidate.provenance,
            )
        };
        #[cfg(not(target_arch = "wasm32"))]
        if execution == FacetFrameExecution::Parallel
            || (execution == FacetFrameExecution::Auto && candidates.len() >= 128)
        {
            return Ok(candidates
                .par_iter()
                .map(evaluate)
                .reduce_with(choose_better));
        }
        #[cfg(target_arch = "wasm32")]
        if execution == FacetFrameExecution::Parallel {
            return Err(OrientedBoundsError::ParallelUnavailable);
        }
        Ok(candidates.iter().map(evaluate).reduce(choose_better))
    }
}

#[derive(Clone, Copy, Debug)]
struct FrameCandidate {
    axes: [[f64; 3]; 3],
    provenance: FrameProvenance,
}

/// Hull facet-edge frames of a solid point set for GPU screening
/// (`gpu_oriented_bounds`): each frame's f32 volume over the hull vertices
/// ranks it, and the CPU evaluates exactly every frame near the best. The
/// frames and their f32 layouts are cached by the prepared set.
#[cfg(feature = "gpu-core")]
#[cfg_attr(test, allow(dead_code))]
pub(crate) struct GpuFacetFrames<'a> {
    data: &'a GpuFrameData,
    best: OrientedBox,
}

#[cfg(feature = "gpu-core")]
#[cfg_attr(test, allow(dead_code))]
impl GpuFacetFrames<'_> {
    /// Three f32 axis rows per candidate frame.
    pub(crate) fn rows(&self) -> &[[f32; 4]] {
        &self.data.rows
    }

    /// Hull vertices relative to the anchor (f32).
    pub(crate) fn hull_offsets(&self) -> &[[f32; 4]] {
        &self.data.hull_offsets
    }

    pub(crate) fn candidate_count(&self) -> usize {
        self.data.candidates.len()
    }

    pub(crate) fn gpu_slot(&self) -> &GpuFrameSlot {
        &self.data.gpu
    }

    /// The AABB/PCA box volume, which a candidate must beat.
    pub(crate) fn best_volume(&self) -> f64 {
        self.best.volume
    }
}

#[cfg(feature = "gpu-core")]
#[cfg_attr(test, allow(dead_code))]
impl PreparedOrientedBounds {
    /// The GPU screening input for `HullFacetFrames`, or the finished CPU
    /// box when the set is not solid (planar frames rank by footprint).
    pub(crate) fn gpu_facet_frames(
        &self,
        options: FacetFrameOptions,
    ) -> OrientedBoundsResult<Result<GpuFacetFrames<'_>, OrientedBox>> {
        if self.dimension != BoundsDimension::Solid {
            return self.hull_facet_frames(options).map(Err);
        }
        let best = choose_better(self.axis_aligned().clone(), self.principal_axes());
        let data = match self.frame_cache.gpu_frames.get() {
            Some(data) => {
                if data.unfiltered_count > options.candidate_limit {
                    return Err(OrientedBoundsError::CandidateLimitExceeded {
                        count: data.unfiltered_count,
                        limit: options.candidate_limit,
                    });
                }
                data
            }
            None => {
                let Some(candidates) = self.facet_frame_candidates(options)? else {
                    return Ok(Err(best));
                };
                let hull = self
                    .hull
                    .get()
                    .expect("candidates built the hull")
                    .as_ref()
                    .map_err(Clone::clone)?;
                // The candidate builder checked this sum for overflow.
                let unfiltered_count = hull.facets.iter().map(|facet| facet.vertices.len()).sum();
                let mut rows = Vec::new();
                reserve_exact(&mut rows, candidates.len() * 3, "GPU facet-frame rows")?;
                rows.extend(candidates.iter().flat_map(|candidate| {
                    candidate
                        .axes
                        .map(|axis| [axis[0] as f32, axis[1] as f32, axis[2] as f32, 0.0])
                }));
                let mut hull_offsets = Vec::new();
                reserve_exact(
                    &mut hull_offsets,
                    hull.vertices().len(),
                    "GPU hull vertex offsets",
                )?;
                hull_offsets.extend(hull.vertices().iter().map(|point| {
                    let offset: [f32; 3] = std::array::from_fn(|axis| {
                        (f64::from(point[axis]) - self.anchor[axis]) as f32
                    });
                    [offset[0], offset[1], offset[2], 0.0]
                }));
                self.frame_cache.gpu_frames.get_or_init(|| GpuFrameData {
                    unfiltered_count,
                    candidates,
                    rows,
                    hull_offsets,
                    gpu: Default::default(),
                })
            }
        };
        Ok(Ok(GpuFacetFrames { data, best }))
    }

    /// [`Self::bounds`] from already built frames, scored on the CPU.
    pub(crate) fn cpu_finish_facet_frames(
        &self,
        frames: GpuFacetFrames<'_>,
        execution: FacetFrameExecution,
    ) -> OrientedBoundsResult<OrientedBox> {
        let candidate = self.evaluate_candidates(&frames.data.candidates, execution)?;
        Ok(match candidate {
            Some(candidate) => choose_better(frames.best, candidate),
            None => frames.best,
        })
    }

    /// The CPU's choice among the AABB/PCA box and the `selected` frames
    /// (ascending candidate indices), each evaluated exactly over every
    /// point and folded in index order.
    pub(crate) fn gpu_finish_facet_frames(
        &self,
        frames: GpuFacetFrames<'_>,
        selected: &[usize],
        execution: FacetFrameExecution,
    ) -> OrientedBox {
        let evaluate = |index: usize, parallel: bool| {
            let candidate = frames.data.candidates[index];
            #[cfg(not(target_arch = "wasm32"))]
            if parallel {
                return evaluate_frame_parallel(
                    &self.points,
                    &self.sorted_indices,
                    self.anchor,
                    candidate.axes,
                    self.dimension,
                    self.planar_normal,
                    candidate.provenance,
                );
            }
            let _ = parallel;
            evaluate_frame(
                &self.points,
                &self.sorted_indices,
                self.anchor,
                candidate.axes,
                self.dimension,
                self.planar_normal,
                candidate.provenance,
            )
        };
        if execution == FacetFrameExecution::Serial {
            return selected
                .iter()
                .map(|&index| evaluate(index, false))
                .fold(frames.best, choose_better);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if selected.len() >= 16 {
            // Many near-ties: evaluate the frames in parallel, fold in order.
            let boxes: Vec<_> = selected
                .par_iter()
                .map(|&index| evaluate(index, false))
                .collect();
            return boxes.into_iter().fold(frames.best, choose_better);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if selected.len() >= 2 {
            // A few near-ties: one parallel pass over the points for all.
            let candidates: Vec<_> = selected
                .iter()
                .map(|&index| frames.data.candidates[index])
                .collect();
            if let Some(boxes) = evaluate_frames_parallel(
                &self.points,
                &self.sorted_indices,
                self.anchor,
                &candidates,
                self.dimension,
                self.planar_normal,
            ) {
                return boxes.into_iter().fold(frames.best, choose_better);
            }
        }
        selected
            .iter()
            .map(|&index| evaluate(index, true))
            .fold(frames.best, choose_better)
    }
}

/// One-shot point-set convenience API. Reuse [`PreparedOrientedBounds`] when
/// requesting several methods for the same geometry.
pub fn oriented_bounds(
    points: &[[f32; 3]],
    method: BoundsMethod,
) -> OrientedBoundsResult<OrientedBox> {
    if let BoundsMethod::HullFacetFrames(_) = method {
        return PreparedOrientedBounds::from_points(points)?.bounds(method);
    }
    // A one-shot AABB/PCA call never retains the point set. Borrow it while
    // constructing the same reductions and witness-rich result; the reusable
    // PreparedOrientedBounds API still owns its immutable points.
    validate_points(points)?;
    let (reductions, sorted_points) =
        prepare_reductions_gathered(points, ONE_SHOT_GATHER_MINIMUM_POINTS)?;
    let (axes, provenance) = match method {
        BoundsMethod::AxisAligned => (identity_axes(), FrameProvenance::WorldAxes),
        BoundsMethod::PrincipalAxes => (
            if points.is_empty() {
                identity_axes()
            } else {
                principal_axes(reductions.covariance)
            },
            if points.is_empty() {
                FrameProvenance::WorldAxes
            } else {
                FrameProvenance::PrincipalAxes
            },
        ),
        BoundsMethod::HullFacetFrames(_) => unreachable!(),
    };
    Ok(match sorted_points {
        Some(sorted_points) => evaluate_frame_gathered(
            points,
            &sorted_points,
            &reductions.sorted_indices,
            reductions.anchor,
            axes,
            reductions.dimension,
            reductions.planar_normal,
            provenance,
        ),
        None => evaluate_frame(
            points,
            &reductions.sorted_indices,
            reductions.anchor,
            axes,
            reductions.dimension,
            reductions.planar_normal,
            provenance,
        ),
    })
}

/// Construct only the tight box in a covariance principal-axis frame.
///
/// The input is validated on every call. Coordinates, covariance, and support
/// projection use f64, while the stored f32 point multiplicity is preserved.
/// Source order is used for the reductions; unlike the witness-rich API this
/// does not sort points or allocate an index permutation. Axis signs may differ
/// from [`oriented_bounds`], but the geometric PCA box has the same contract.
pub fn pca_box_geometry(points: &[[f32; 3]]) -> OrientedBoundsResult<PcaGeometryBox> {
    if points.len() > u32::MAX as usize {
        return Err(OrientedBoundsError::TooManyPoints {
            count: points.len(),
        });
    }
    let Some(&first) = points.first() else {
        return Ok(PcaGeometryBox {
            center: [0.0; 3],
            axes: identity_axes(),
            half_extents: [0.0; 3],
        });
    };
    let anchor = first.map(f64::from);
    let moments = pca_geometry_moments(points, anchor)?;
    let mean_sum = [moments.sums[0], moments.sums[1], moments.sums[2]];
    let second_moment = [
        [moments.sums[3], moments.sums[4], moments.sums[5]],
        [0.0, moments.sums[6], moments.sums[7]],
        [0.0, 0.0, moments.sums[8]],
    ];
    let max_delta = moments.max_delta;
    let mut covariance = [[0.0; 3]; 3];
    if max_delta != 0.0 {
        let reciprocal = 1.0 / points.len() as f64;
        let inverse_scale = max_delta.recip();
        let mean = mean_sum.map(|sum| sum * reciprocal * inverse_scale);
        let mut unstable = false;
        for row in 0..3 {
            for column in row..3 {
                let raw = second_moment[row][column] * reciprocal * inverse_scale * inverse_scale;
                let centered = raw - mean[row] * mean[column];
                covariance[row][column] = centered;
                covariance[column][row] = centered;
                if row == column && raw > 0.0 && centered < raw * 1.0e-10 {
                    unstable = true;
                }
            }
        }
        if unstable {
            covariance = pca_geometry_centered_covariance(points, anchor, mean_sum, max_delta);
        }
    }
    let mut axes = principal_axes(covariance);
    let mut gram_error = pca_gram_row_errors(axes);
    // The principal frame is orthonormal to f64 roundoff. Retain the
    // existing world-axis fallback for a numerically singular frame.
    if gram_error.into_iter().fold(0.0_f64, f64::max) >= 0.5 {
        axes = identity_axes();
        gram_error = [0.0; 3];
    }
    let (support_min, support_max) = pca_geometry_supports(points, anchor, axes);
    let midpoint: [f64; 3] =
        std::array::from_fn(|axis| support_min[axis] * 0.5 + support_max[axis] * 0.5);
    let center = add(
        anchor,
        add(
            scale(axes[0], midpoint[0]),
            add(scale(axes[1], midpoint[1]), scale(axes[2], midpoint[2])),
        ),
    );
    let center_offset = sub(center, anchor);
    let coordinate_bound = center_offset.into_iter().map(f64::abs).fold(max_delta, f64::max);
    let projected: [f64; 3] = std::array::from_fn(|i| {
        let center_projection = dot(center_offset, axes[i]);
        let half = (support_max[i] - center_projection).abs()
            .max((support_min[i] - center_projection).abs());
        // For an exact coordinate axis each projection is just a subtraction.
        // This also preserves zero thickness for an axis-aligned planar input.
        let magnitude = if gram_error[i] == 0.0 {
            support_min[i].abs().max(support_max[i].abs()).max(center_projection.abs())
        } else {
            coordinate_bound
        };
        if magnitude == 0.0 {
            return 0.0;
        }
        // Bound both three-term dot products, their input subtractions and
        // the final difference. Each unit axis has L1 norm at most two.
        // The absolute floor covers underflow in products with tiny axes.
        (half + magnitude * (32.0 * f64::EPSILON) + f64::from_bits(32)).next_up()
    });
    // For the returned basis A, G=A^T A. Exact local coordinates obey
    // q=A^T(p-center)+(I-G)q. ||I-G||∞ < 1/2 bounds ||q||∞ by twice
    // the largest projected extent. Apply each row's correction separately.
    let coordinate_limit = 2.0 * projected.into_iter().fold(0.0_f64, f64::max);
    let half_extents = std::array::from_fn(|i| {
        if gram_error[i] == 0.0 {
            projected[i]
        } else {
            (projected[i] + (gram_error[i] * coordinate_limit).next_up()).next_up()
        }
    });
    Ok(PcaGeometryBox { center, axes, half_extents })
}

/// Componentwise row-sum bounds for the departure from an orthonormal basis.
fn pca_gram_row_errors(axes: [[f64; 3]; 3]) -> [f64; 3] {
    std::array::from_fn(|i| {
        if (0..3).any(|k| {
            axes[i][k].abs() == 1.0
                && (0..3).all(|j| j == k || axes[i][j] == 0.0)
                && (0..3).all(|j| j == i || axes[j][k] == 0.0)
        }) {
            return 0.0;
        }
        let mut row = 0.0;
        for j in 0..3 {
            let identity = if i == j { 1.0 } else { 0.0 };
            row += (dot(axes[i], axes[j]) - identity).abs();
        }
        // Three three-term dots on unit vectors, their subtractions and sum.
        (row + 32.0 * f64::EPSILON).next_up()
    })
}

fn geometry_supports(
    points: &[[f32; 3]],
    anchor: [f64; 3],
    axes: [[f64; 3]; 3],
) -> ([f64; 3], [f64; 3]) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if points.len() >= 128 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime feature detection guards this AVX2-only kernel.
        return unsafe { geometry_supports_avx2(points, anchor, axes) };
    }
    geometry_supports_scalar(points, anchor, axes)
}

fn geometry_supports_scalar(
    points: &[[f32; 3]],
    anchor: [f64; 3],
    axes: [[f64; 3]; 3],
) -> ([f64; 3], [f64; 3]) {
    let mut support_min = [f64::INFINITY; 3];
    let mut support_max = [f64::NEG_INFINITY; 3];
    for point in points {
        let delta = sub(point.map(f64::from), anchor);
        for axis in 0..3 {
            let projection = dot(delta, axes[axis]);
            support_min[axis] = support_min[axis].min(projection);
            support_max[axis] = support_max[axis].max(projection);
        }
    }
    (support_min, support_max)
}

#[cfg(all(test, any(target_arch = "x86", target_arch = "x86_64")))]
mod geometry_support_simd_tests {
    use super::*;

    #[test]
    fn chunk_moments_match_four_scalar_lanes_at_tails_and_chunk_boundary() {
        for length in [15, 16, 17, 8191, 8192] {
            let points: Vec<[f32; 3]> = (0..length).map(|i| [
                (i % 37) as f32 * 1.0e-17,
                -((i % 23) as f32) * 1.0e15,
                (i % 17) as f32 * 0.375,
            ]).collect();
            let anchor = points[3].map(f64::from);
            let mut lanes = [[0.0_f64; 9]; 4];
            let mut maximum = 0.0_f64;
            for (i, &point) in points.iter().enumerate() {
                let [x, y, z] = sub(point.map(f64::from), anchor);
                maximum = maximum.max(x.abs()).max(y.abs()).max(z.abs());
                for (sum, term) in lanes[i % 4].iter_mut().zip([
                    x, y, z, x*x, x*y, x*z, y*y, y*z, z*z,
                ]) {
                    *sum += term;
                }
            }
            let actual = pca_chunk_moments(&points, anchor);
            let expected = std::array::from_fn(|k| {
                ((lanes[0][k] + lanes[1][k]) + (lanes[2][k] + lanes[3][k])).to_bits()
            });
            assert_eq!(actual.sums.map(f64::to_bits), expected);
            assert_eq!(actual.max_delta.to_bits(), maximum.to_bits());
        }
    }

    #[test]
    fn avx2_supports_match_scalar_across_thresholds_tails_and_scales() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let axes = [[0.36, 0.8, -0.48], [-0.48, 0.6, 0.64], [0.8, 0.0, 0.6]];
        for size in [4, 127, 128, 129, 256, 257, 4_096, 4_097] {
            for scale in [1.0_f32, 1.0e-30, 1.0e30] {
                let points = (0..size)
                    .map(|index| {
                        let value = index as f32 / size as f32;
                        [
                            (value * 3.0 - 1.0) * scale,
                            (value * value - 0.25) * scale,
                            ((index % 7) as f32 - 3.0) * scale,
                        ]
                    })
                    .collect::<Vec<_>>();
                let anchor = [f64::from(scale) * 0.25, -f64::from(scale) * 0.5, 0.0];
                let expected = geometry_supports_scalar(&points, anchor, axes);
                // SAFETY: guarded by AVX2 feature detection above.
                let actual = unsafe { geometry_supports_avx2(&points, anchor, axes) };
                assert_eq!(actual, expected, "size={size}, scale={scale}");
            }
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn geometry_supports_avx2(
    points: &[[f32; 3]],
    anchor: [f64; 3],
    axes: [[f64; 3]; 3],
) -> ([f64; 3], [f64; 3]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let mut minimum = [_mm256_set1_pd(f64::INFINITY); 3];
    let mut maximum = [_mm256_set1_pd(f64::NEG_INFINITY); 3];
    let mut chunks = points.chunks_exact(4);
    for block in &mut chunks {
        let x = _mm256_sub_pd(
            _mm256_cvtps_pd(_mm_setr_ps(
                block[0][0],
                block[1][0],
                block[2][0],
                block[3][0],
            )),
            _mm256_set1_pd(anchor[0]),
        );
        let y = _mm256_sub_pd(
            _mm256_cvtps_pd(_mm_setr_ps(
                block[0][1],
                block[1][1],
                block[2][1],
                block[3][1],
            )),
            _mm256_set1_pd(anchor[1]),
        );
        let z = _mm256_sub_pd(
            _mm256_cvtps_pd(_mm_setr_ps(
                block[0][2],
                block[1][2],
                block[2][2],
                block[3][2],
            )),
            _mm256_set1_pd(anchor[2]),
        );
        for axis in 0..3 {
            let projection = _mm256_add_pd(
                _mm256_add_pd(
                    _mm256_mul_pd(x, _mm256_set1_pd(axes[axis][0])),
                    _mm256_mul_pd(y, _mm256_set1_pd(axes[axis][1])),
                ),
                _mm256_mul_pd(z, _mm256_set1_pd(axes[axis][2])),
            );
            minimum[axis] = _mm256_min_pd(minimum[axis], projection);
            maximum[axis] = _mm256_max_pd(maximum[axis], projection);
        }
    }
    let mut support_min = [f64::INFINITY; 3];
    let mut support_max = [f64::NEG_INFINITY; 3];
    for axis in 0..3 {
        let mut low = [0.0_f64; 4];
        let mut high = [0.0_f64; 4];
        // SAFETY: each stack array contains four writable f64 slots.
        unsafe {
            _mm256_storeu_pd(low.as_mut_ptr(), minimum[axis]);
            _mm256_storeu_pd(high.as_mut_ptr(), maximum[axis]);
        }
        for lane in 0..4 {
            support_min[axis] = support_min[axis].min(low[lane]);
            support_max[axis] = support_max[axis].max(high[lane]);
        }
    }
    for point in chunks.remainder() {
        let delta = sub(point.map(f64::from), anchor);
        for axis in 0..3 {
            let projection = dot(delta, axes[axis]);
            support_min[axis] = support_min[axis].min(projection);
            support_max[axis] = support_max[axis].max(projection);
        }
    }
    (support_min, support_max)
}

/// Points per fixed reduction chunk of the geometry-only PCA box. Chunk
/// boundaries depend only on the input length, never on the thread count, so
/// the serial, AVX2 and parallel evaluations produce identical bits.
const PCA_GEOMETRY_CHUNK: usize = 8_192;
/// Inputs below this size stay on the calling thread.
#[cfg(not(target_arch = "wasm32"))]
const PCA_GEOMETRY_PARALLEL_POINTS: usize = 4 * PCA_GEOMETRY_CHUNK;

/// Anchored first and second moments of one fixed chunk: `sums` holds
/// `x, y, z, xx, xy, xz, yy, yz, zz` of the anchored deltas.
#[derive(Clone, Copy)]
struct PcaChunkMoments {
    sums: [f64; 9],
    max_delta: f64,
}

/// Deterministic chunked moment reduction. Inside a chunk, point `i` feeds
/// accumulator lane `i % 4`; the lanes combine as `(l0 + l1) + (l2 + l3)`
/// and chunks combine in source order. The AVX2 kernel and the scalar kernel
/// perform the same IEEE operations in the same order (no fused multiply-add).
fn pca_geometry_moments(
    points: &[[f32; 3]],
    anchor: [f64; 3],
) -> OrientedBoundsResult<PcaChunkMoments> {
    let reduce = |(chunk_index, chunk): (usize, &[[f32; 3]])| {
        let moments = pca_chunk_moments(chunk, anchor);
        if moments.sums[..3].iter().all(|value| value.is_finite()) {
            Ok(moments)
        } else {
            // A non-finite coordinate makes its anchored coordinate sum
            // non-finite for the rest of the chunk; report the first one.
            let local = chunk
                .iter()
                .position(|point| point.iter().any(|value| !value.is_finite()))
                .unwrap_or(0);
            Err(chunk_index * PCA_GEOMETRY_CHUNK + local)
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    let chunks: Vec<Result<PcaChunkMoments, usize>> =
        if points.len() >= PCA_GEOMETRY_PARALLEL_POINTS {
            points
                .par_chunks(PCA_GEOMETRY_CHUNK)
                .enumerate()
                .map(reduce)
                .collect()
        } else {
            points.chunks(PCA_GEOMETRY_CHUNK).enumerate().map(reduce).collect()
        };
    #[cfg(target_arch = "wasm32")]
    let chunks: Vec<Result<PcaChunkMoments, usize>> =
        points.chunks(PCA_GEOMETRY_CHUNK).enumerate().map(reduce).collect();
    let mut total = PcaChunkMoments {
        sums: [0.0; 9],
        max_delta: 0.0,
    };
    for chunk in chunks {
        let chunk = chunk.map_err(|index| OrientedBoundsError::NonFinitePoint { index })?;
        for (sum, value) in total.sums.iter_mut().zip(chunk.sums) {
            *sum += value;
        }
        total.max_delta = total.max_delta.max(chunk.max_delta);
    }
    Ok(total)
}

fn pca_chunk_moments(points: &[[f32; 3]], anchor: [f64; 3]) -> PcaChunkMoments {
    let mut lanes = [[0.0_f64; 9]; 4];
    let mut max_delta = 0.0_f64;
    let mut start = 0;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if points.len() >= 16 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime feature detection guards this AVX2-only kernel.
        start = unsafe { pca_chunk_moments_avx2(points, anchor, &mut lanes, &mut max_delta) };
    }
    for (index, point) in points.iter().enumerate().skip(start) {
        let delta = sub(point.map(f64::from), anchor);
        max_delta = max_delta.max(delta[0].abs().max(delta[1].abs()).max(delta[2].abs()));
        let lane = &mut lanes[index & 3];
        lane[0] += delta[0];
        lane[1] += delta[1];
        lane[2] += delta[2];
        lane[3] += delta[0] * delta[0];
        lane[4] += delta[0] * delta[1];
        lane[5] += delta[0] * delta[2];
        lane[6] += delta[1] * delta[1];
        lane[7] += delta[1] * delta[2];
        lane[8] += delta[2] * delta[2];
    }
    PcaChunkMoments {
        sums: std::array::from_fn(|k| (lanes[0][k] + lanes[1][k]) + (lanes[2][k] + lanes[3][k])),
        max_delta,
    }
}

/// Processes every complete group of four points and returns the index of the
/// first unprocessed point. Lane `k` of each vector is accumulator lane `k`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn pca_chunk_moments_avx2(
    points: &[[f32; 3]],
    anchor: [f64; 3],
    lanes: &mut [[f64; 9]; 4],
    max_delta: &mut f64,
) -> usize {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let mut sums = [_mm256_setzero_pd(); 9];
    let mut maximum = _mm256_setzero_pd();
    let sign = _mm256_set1_pd(-0.0);
    let anchor_x = _mm256_set1_pd(anchor[0]);
    let anchor_y = _mm256_set1_pd(anchor[1]);
    let anchor_z = _mm256_set1_pd(anchor[2]);
    let mut chunks = points.chunks_exact(4);
    for block in &mut chunks {
        let x = _mm256_sub_pd(
            _mm256_cvtps_pd(_mm_setr_ps(block[0][0], block[1][0], block[2][0], block[3][0])),
            anchor_x,
        );
        let y = _mm256_sub_pd(
            _mm256_cvtps_pd(_mm_setr_ps(block[0][1], block[1][1], block[2][1], block[3][1])),
            anchor_y,
        );
        let z = _mm256_sub_pd(
            _mm256_cvtps_pd(_mm_setr_ps(block[0][2], block[1][2], block[2][2], block[3][2])),
            anchor_z,
        );
        maximum = _mm256_max_pd(maximum, _mm256_andnot_pd(sign, x));
        maximum = _mm256_max_pd(maximum, _mm256_andnot_pd(sign, y));
        maximum = _mm256_max_pd(maximum, _mm256_andnot_pd(sign, z));
        sums[0] = _mm256_add_pd(sums[0], x);
        sums[1] = _mm256_add_pd(sums[1], y);
        sums[2] = _mm256_add_pd(sums[2], z);
        sums[3] = _mm256_add_pd(sums[3], _mm256_mul_pd(x, x));
        sums[4] = _mm256_add_pd(sums[4], _mm256_mul_pd(x, y));
        sums[5] = _mm256_add_pd(sums[5], _mm256_mul_pd(x, z));
        sums[6] = _mm256_add_pd(sums[6], _mm256_mul_pd(y, y));
        sums[7] = _mm256_add_pd(sums[7], _mm256_mul_pd(y, z));
        sums[8] = _mm256_add_pd(sums[8], _mm256_mul_pd(z, z));
    }
    let mut stored = [0.0_f64; 4];
    for (k, sum) in sums.iter().enumerate() {
        // SAFETY: the stack array holds four writable f64 slots.
        unsafe { _mm256_storeu_pd(stored.as_mut_ptr(), *sum) };
        for lane in 0..4 {
            lanes[lane][k] = stored[lane];
        }
    }
    // SAFETY: the stack array holds four writable f64 slots.
    unsafe { _mm256_storeu_pd(stored.as_mut_ptr(), maximum) };
    // The maximum is exact and order-independent for finite deltas; a
    // non-finite chunk is rejected by the caller before this value is used.
    *max_delta = stored.into_iter().fold(*max_delta, f64::max);
    points.len() - chunks.remainder().len()
}

/// Centered covariance for the cancellation fallback, with the same fixed
/// chunk and lane order as [`pca_geometry_moments`].
fn pca_geometry_centered_covariance(
    points: &[[f32; 3]],
    anchor: [f64; 3],
    mean_sum: [f64; 3],
    max_delta: f64,
) -> [[f64; 3]; 3] {
    let reciprocal = 1.0 / points.len() as f64;
    let mean = mean_sum.map(|sum| sum * reciprocal);
    let inverse_scale = max_delta.recip();
    let reduce = |chunk: &[[f32; 3]]| {
        let mut lanes = [[0.0_f64; 6]; 4];
        for (index, point) in chunk.iter().enumerate() {
            let mut delta = sub(point.map(f64::from), anchor);
            for axis in 0..3 {
                delta[axis] = (delta[axis] - mean[axis]) * inverse_scale;
            }
            let lane = &mut lanes[index & 3];
            lane[0] += delta[0] * delta[0];
            lane[1] += delta[0] * delta[1];
            lane[2] += delta[0] * delta[2];
            lane[3] += delta[1] * delta[1];
            lane[4] += delta[1] * delta[2];
            lane[5] += delta[2] * delta[2];
        }
        std::array::from_fn::<f64, 6, _>(|k| {
            (lanes[0][k] + lanes[1][k]) + (lanes[2][k] + lanes[3][k])
        })
    };
    #[cfg(not(target_arch = "wasm32"))]
    let chunks: Vec<[f64; 6]> = if points.len() >= PCA_GEOMETRY_PARALLEL_POINTS {
        points.par_chunks(PCA_GEOMETRY_CHUNK).map(reduce).collect()
    } else {
        points.chunks(PCA_GEOMETRY_CHUNK).map(reduce).collect()
    };
    #[cfg(target_arch = "wasm32")]
    let chunks: Vec<[f64; 6]> = points.chunks(PCA_GEOMETRY_CHUNK).map(reduce).collect();
    let mut sums = [0.0_f64; 6];
    for chunk in chunks {
        for (sum, value) in sums.iter_mut().zip(chunk) {
            *sum += value;
        }
    }
    let [xx, xy, xz, yy, yz, zz] = sums.map(|sum| sum * reciprocal);
    [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]
}

/// Exact support interval along each axis. Minimum and maximum are
/// order-independent for finite projections; zero is canonicalised to `+0`
/// so the sign of an exactly zero support cannot depend on the reduction tree.
fn pca_geometry_supports(
    points: &[[f32; 3]],
    anchor: [f64; 3],
    axes: [[f64; 3]; 3],
) -> ([f64; 3], [f64; 3]) {
    #[cfg(not(target_arch = "wasm32"))]
    let (support_min, support_max) = if points.len() >= PCA_GEOMETRY_PARALLEL_POINTS {
        points
            .par_chunks(PCA_GEOMETRY_CHUNK)
            .map(|chunk| geometry_supports(chunk, anchor, axes))
            .reduce(
                || ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]),
                |left, right| {
                    (
                        std::array::from_fn(|axis| left.0[axis].min(right.0[axis])),
                        std::array::from_fn(|axis| left.1[axis].max(right.1[axis])),
                    )
                },
            )
    } else {
        geometry_supports(points, anchor, axes)
    };
    #[cfg(target_arch = "wasm32")]
    let (support_min, support_max) = geometry_supports(points, anchor, axes);
    (support_min.map(|value| value + 0.0), support_max.map(|value| value + 0.0))
}

/// One-shot topology-agnostic mesh convenience API.
pub fn mesh_oriented_bounds(
    mesh: &Mesh,
    method: BoundsMethod,
) -> OrientedBoundsResult<OrientedBox> {
    if let BoundsMethod::HullFacetFrames(_) = method {
        PreparedOrientedBounds::from_mesh(mesh)?.bounds(method)
    } else {
        oriented_bounds(mesh.vertices(), method)
    }
}

struct PointReductions {
    sorted_indices: Vec<usize>,
    anchor: [f64; 3],
    dimension: BoundsDimension,
    covariance: [[f64; 3]; 3],
    planar_normal: Option<[f64; 3]>,
}

fn validate_points(points: &[[f32; 3]]) -> OrientedBoundsResult<()> {
    if points.len() > u32::MAX as usize {
        return Err(OrientedBoundsError::TooManyPoints {
            count: points.len(),
        });
    }
    for (index, point) in points.iter().enumerate() {
        if point.iter().any(|coordinate| !coordinate.is_finite()) {
            return Err(OrientedBoundsError::NonFinitePoint { index });
        }
    }
    Ok(())
}

// The caller has validated every coordinate. Source indices and arithmetic
// traversal order are shared between borrowed one-shot and owned preparation.
fn prepare_reductions(points: &[[f32; 3]]) -> OrientedBoundsResult<PointReductions> {
    prepare_reductions_gathered(points, PREPARED_GATHER_MINIMUM_POINTS)
        .map(|(reductions, _)| reductions)
}

/// From this many points on, the one-shot box gathers the points into sorted
/// order for its reductions and its frame evaluation (see
/// [`prepare_reductions_gathered`]). Below it the indexed passes stay in
/// cache and the gather costs more than it saves (quiet same-hold A/B,
/// 2026-11-16, one-shot PCA box: 0.92x at 160k points, 1.06-1.13x at
/// 200k-262k, 1.73x at 1M).
const ONE_SHOT_GATHER_MINIMUM_POINTS: usize = 3 << 16;

/// The same for [`PreparedOrientedBounds`], whose preparation only gains on
/// the reductions (its frames read the retained points by index), so the
/// gather pays later (same-hold A/B, 2026-11-16, preparation: 0.86-0.95x at
/// 200k-262k points on a quiet machine, 0.98-1.32x at 359k in two holds,
/// 1.52-1.67x at 523k-722k and 1.30-1.48x at 1M-4.2M with other processes
/// at 28-59% CPU).
const PREPARED_GATHER_MINIMUM_POINTS: usize = 7 << 16;

/// [`prepare_reductions`] plus, from `minimum_points` on, the points
/// gathered into sorted order.
///
/// The anchor, affine analysis and covariance visit the points in sorted
/// order. Reading them through the index array is a random access per point
/// per pass, which leaves the cache once the points outgrow it (the per-point
/// cost of preparation stepped from about 18 to 45 ns at 0.5M points on a
/// Ryzen 9 7950X). One gather pass copies them into sorted order, and the
/// passes then read that copy sequentially. Every pass performs the same
/// operations on the same values in the same order as [`stable_anchor`],
/// [`affine_analysis`] and [`covariance`], so the results are bit-identical.
/// The copy is optional storage: when it cannot be allocated, or below the
/// threshold, the indexed passes run as before and `None` is returned.
fn prepare_reductions_gathered(
    points: &[[f32; 3]],
    minimum_points: usize,
) -> OrientedBoundsResult<(PointReductions, Option<Vec<[f32; 3]>>)> {
    let mut sorted_indices = Vec::new();
    reserve_exact(&mut sorted_indices, points.len(), "sorted point indices")?;
    sorted_indices.extend(0..points.len());
    sort_point_indices(points, &mut sorted_indices);
    let mut sorted_points = Vec::new();
    if points.len() < minimum_points || sorted_points.try_reserve_exact(points.len()).is_err() {
        let anchor = stable_anchor(points, &sorted_indices);
        let (dimension, planar_normal) = affine_analysis(points, &sorted_indices);
        let covariance = covariance(points, &sorted_indices, anchor);
        return Ok((
            PointReductions {
                sorted_indices,
                anchor,
                dimension,
                covariance,
                planar_normal,
            },
            None,
        ));
    }
    sorted_points.extend(sorted_indices.iter().map(|&index| points[index]));
    let anchor = stable_anchor_gathered(&sorted_points);
    let (dimension, planar_normal) = affine_analysis_gathered(&sorted_points);
    let covariance = covariance_gathered(&sorted_points, anchor);
    Ok((
        PointReductions {
            sorted_indices,
            anchor,
            dimension,
            covariance,
            planar_normal,
        },
        Some(sorted_points),
    ))
}

/// [`stable_anchor`] over points already in sorted order.
fn stable_anchor_gathered(sorted: &[[f32; 3]]) -> [f64; 3] {
    let Some(first) = sorted.first() else {
        return [0.0; 3];
    };
    let mut min = first.map(f64::from);
    let mut max = min;
    for point in &sorted[1..] {
        let point = point.map(f64::from);
        for axis in 0..3 {
            min[axis] = min[axis].min(point[axis]);
            max[axis] = max[axis].max(point[axis]);
        }
    }
    std::array::from_fn(|axis| min[axis] * 0.5 + max[axis] * 0.5)
}

/// [`covariance`] over points already in sorted order.
fn covariance_gathered(sorted: &[[f32; 3]], anchor: [f64; 3]) -> [[f64; 3]; 3] {
    if sorted.is_empty() {
        return [[0.0; 3]; 3];
    }
    let mut mean = [0.0; 3];
    let mut max_delta = 0.0_f64;
    for point in sorted {
        let delta = sub(point.map(f64::from), anchor);
        max_delta = max_delta.max(delta[0].abs().max(delta[1].abs()).max(delta[2].abs()));
        for axis in 0..3 {
            mean[axis] += delta[axis];
        }
    }
    let reciprocal = 1.0 / sorted.len() as f64;
    for coordinate in &mut mean {
        *coordinate *= reciprocal;
    }
    if max_delta == 0.0 {
        return [[0.0; 3]; 3];
    }
    let inverse_scale = max_delta.recip();
    let mut result = [[0.0; 3]; 3];
    for point in sorted {
        let mut delta = sub(point.map(f64::from), anchor);
        for axis in 0..3 {
            delta[axis] = (delta[axis] - mean[axis]) * inverse_scale;
        }
        for row in 0..3 {
            for column in row..3 {
                result[row][column] += delta[row] * delta[column];
            }
        }
    }
    result[0][0] *= reciprocal;
    result[0][1] *= reciprocal;
    result[0][2] *= reciprocal;
    result[1][1] *= reciprocal;
    result[1][2] *= reciprocal;
    result[2][2] *= reciprocal;
    result[1][0] = result[0][1];
    result[2][0] = result[0][2];
    result[2][1] = result[1][2];
    result
}

/// [`affine_analysis`] over points already in sorted order.
fn affine_analysis_gathered(sorted: &[[f32; 3]]) -> (BoundsDimension, Option<[f64; 3]>) {
    let Some(first) = sorted.first() else {
        return (BoundsDimension::Empty, None);
    };
    let first = first.map(f64::from);
    let Some(second) = sorted
        .iter()
        .map(|point| point.map(f64::from))
        .find(|&point| point != first)
    else {
        return (BoundsDimension::Point, None);
    };
    let mut third = None;
    for point in sorted {
        let point = point.map(f64::from);
        if !exact_collinear3(first, second, point) {
            third = Some(point);
            break;
        }
    }
    let Some(third) = third else {
        return (BoundsDimension::Segment, None);
    };
    for point in sorted {
        let point = point.map(f64::from);
        if exact_orient3(first, second, third, point) != 0 {
            return (BoundsDimension::Solid, None);
        }
    }
    (
        BoundsDimension::Planar,
        exact_plane_unit_normal(first, second, third),
    )
}

fn reserve_exact<T>(
    values: &mut Vec<T>,
    count: usize,
    collection: &'static str,
) -> OrientedBoundsResult<()> {
    values
        .try_reserve_exact(count)
        .map_err(|_| OrientedBoundsError::CapacityUnavailable { collection, count })
}

fn stable_anchor(points: &[[f32; 3]], order: &[usize]) -> [f64; 3] {
    let Some(&first) = order.first() else {
        return [0.0; 3];
    };
    let mut min = points[first].map(f64::from);
    let mut max = min;
    for &index in &order[1..] {
        let point = points[index].map(f64::from);
        for axis in 0..3 {
            min[axis] = min[axis].min(point[axis]);
            max[axis] = max[axis].max(point[axis]);
        }
    }
    std::array::from_fn(|axis| min[axis] * 0.5 + max[axis] * 0.5)
}

fn covariance(points: &[[f32; 3]], order: &[usize], anchor: [f64; 3]) -> [[f64; 3]; 3] {
    if order.is_empty() {
        return [[0.0; 3]; 3];
    }
    let mut mean = [0.0; 3];
    let mut max_delta = 0.0_f64;
    for &index in order {
        let delta = sub(points[index].map(f64::from), anchor);
        max_delta = max_delta.max(delta[0].abs().max(delta[1].abs()).max(delta[2].abs()));
        for axis in 0..3 {
            mean[axis] += delta[axis];
        }
    }
    let reciprocal = 1.0 / order.len() as f64;
    for coordinate in &mut mean {
        *coordinate *= reciprocal;
    }
    if max_delta == 0.0 {
        return [[0.0; 3]; 3];
    }
    let inverse_scale = max_delta.recip();
    let mut result = [[0.0; 3]; 3];
    for &index in order {
        let mut delta = sub(points[index].map(f64::from), anchor);
        for axis in 0..3 {
            delta[axis] = (delta[axis] - mean[axis]) * inverse_scale;
        }
        for row in 0..3 {
            for column in row..3 {
                result[row][column] += delta[row] * delta[column];
            }
        }
    }
    result[0][0] *= reciprocal;
    result[0][1] *= reciprocal;
    result[0][2] *= reciprocal;
    result[1][1] *= reciprocal;
    result[1][2] *= reciprocal;
    result[2][2] *= reciprocal;
    result[1][0] = result[0][1];
    result[2][0] = result[0][2];
    result[2][1] = result[1][2];
    result
}

// The geometry-only path intentionally has no index permutation. Keep the
// witness-rich sorted reduction above unchanged for bit-stable callers.
#[cfg(test)]
fn covariance_source_order(points: &[[f32; 3]], anchor: [f64; 3]) -> [[f64; 3]; 3] {
    let mut mean = [0.0; 3];
    let mut max_delta = 0.0_f64;
    for point in points {
        let delta = sub(point.map(f64::from), anchor);
        max_delta = max_delta.max(delta[0].abs().max(delta[1].abs()).max(delta[2].abs()));
        for axis in 0..3 {
            mean[axis] += delta[axis];
        }
    }
    if max_delta == 0.0 {
        return [[0.0; 3]; 3];
    }
    let reciprocal = 1.0 / points.len() as f64;
    for coordinate in &mut mean {
        *coordinate *= reciprocal;
    }
    let inverse_scale = max_delta.recip();
    let mut result = [[0.0; 3]; 3];
    for point in points {
        let mut delta = sub(point.map(f64::from), anchor);
        for axis in 0..3 {
            delta[axis] = (delta[axis] - mean[axis]) * inverse_scale;
        }
        for row in 0..3 {
            for column in row..3 {
                result[row][column] += delta[row] * delta[column];
            }
        }
    }
    result[0][0] *= reciprocal;
    result[0][1] *= reciprocal;
    result[0][2] *= reciprocal;
    result[1][1] *= reciprocal;
    result[1][2] *= reciprocal;
    result[2][2] *= reciprocal;
    result[1][0] = result[0][1];
    result[2][0] = result[0][2];
    result[2][1] = result[1][2];
    result
}

fn affine_analysis(points: &[[f32; 3]], order: &[usize]) -> (BoundsDimension, Option<[f64; 3]>) {
    if order.is_empty() {
        return (BoundsDimension::Empty, None);
    }
    let first = points[order[0]].map(f64::from);
    let Some(second) = order
        .iter()
        .copied()
        .map(|index| points[index].map(f64::from))
        .find(|&point| point != first)
    else {
        return (BoundsDimension::Point, None);
    };
    let mut third = None;
    for &index in order {
        let point = points[index].map(f64::from);
        if !exact_collinear3(first, second, point) {
            third = Some(point);
            break;
        }
    }
    let Some(third) = third else {
        return (BoundsDimension::Segment, None);
    };
    for &index in order {
        let point = points[index].map(f64::from);
        if exact_orient3(first, second, third, point) != 0 {
            return (BoundsDimension::Solid, None);
        }
    }
    (
        BoundsDimension::Planar,
        exact_plane_unit_normal(first, second, third),
    )
}

fn evaluate_frame(
    points: &[[f32; 3]],
    order: &[usize],
    anchor: [f64; 3],
    axes: [[f64; 3]; 3],
    dimension: BoundsDimension,
    planar_normal: Option<[f64; 3]>,
    provenance: FrameProvenance,
) -> OrientedBox {
    if order.is_empty() {
        return OrientedBox {
            center: [0.0; 3],
            axes: identity_axes(),
            half_extents: [0.0; 3],
            dimension,
            provenance: FrameProvenance::WorldAxes,
            support_witnesses: [None; 6],
            planar_bounds: None,
            volume: 0.0,
            surface_area: 0.0,
            footprint_area: 0.0,
            length: 0.0,
        };
    }
    let first_index = order[0];
    let first_delta = sub(points[first_index].map(f64::from), anchor);
    let mut min: [f64; 3] = std::array::from_fn(|axis| dot(first_delta, axes[axis]));
    let mut max = min;
    let mut min_source = [first_index; 3];
    let mut max_source = [first_index; 3];
    for &index in &order[1..] {
        let delta = sub(points[index].map(f64::from), anchor);
        for axis in 0..3 {
            let projection = dot(delta, axes[axis]);
            if projection < min[axis] || (projection == min[axis] && index < min_source[axis]) {
                min[axis] = projection;
                min_source[axis] = index;
            }
            if projection > max[axis] || (projection == max[axis] && index < max_source[axis]) {
                max[axis] = projection;
                max_source[axis] = index;
            }
        }
    }
    frame_box(
        points,
        order,
        axes,
        dimension,
        planar_normal,
        provenance,
        anchor,
        FrameSupports {
            min,
            max,
            min_source,
            max_source,
        },
    )
}

/// [`evaluate_frame`] with the support scan over `sorted`, the points
/// already gathered into `order` (`sorted[k] == points[order[k]]`): the same
/// projections and comparisons in the same order, read sequentially.
#[allow(clippy::too_many_arguments)]
fn evaluate_frame_gathered(
    points: &[[f32; 3]],
    sorted: &[[f32; 3]],
    order: &[usize],
    anchor: [f64; 3],
    axes: [[f64; 3]; 3],
    dimension: BoundsDimension,
    planar_normal: Option<[f64; 3]>,
    provenance: FrameProvenance,
) -> OrientedBox {
    debug_assert_eq!(sorted.len(), order.len());
    if order.is_empty() {
        return evaluate_frame(
            points,
            order,
            anchor,
            axes,
            dimension,
            planar_normal,
            provenance,
        );
    }
    let first_index = order[0];
    let first_delta = sub(sorted[0].map(f64::from), anchor);
    let mut min: [f64; 3] = std::array::from_fn(|axis| dot(first_delta, axes[axis]));
    let mut max = min;
    let mut min_source = [first_index; 3];
    let mut max_source = [first_index; 3];
    for (&index, point) in order[1..].iter().zip(&sorted[1..]) {
        let delta = sub(point.map(f64::from), anchor);
        for axis in 0..3 {
            let projection = dot(delta, axes[axis]);
            if projection < min[axis] || (projection == min[axis] && index < min_source[axis]) {
                min[axis] = projection;
                min_source[axis] = index;
            }
            if projection > max[axis] || (projection == max[axis] && index < max_source[axis]) {
                max[axis] = projection;
                max_source[axis] = index;
            }
        }
    }
    frame_box(
        points,
        order,
        axes,
        dimension,
        planar_normal,
        provenance,
        anchor,
        FrameSupports {
            min,
            max,
            min_source,
            max_source,
        },
    )
}

/// Per-axis projection extremes and their lowest attaining input indices.
#[derive(Clone, Copy)]
struct FrameSupports {
    min: [f64; 3],
    max: [f64; 3],
    min_source: [usize; 3],
    max_source: [usize; 3],
}

/// [`evaluate_frame`] with the support scan split over Rayon chunks of the
/// input. Each extreme is the least `(projection, index)` pair (greatest
/// projection, least index for maxima), and the attained value is that of
/// the least attaining index; that selection does not depend on scan order,
/// so the box is identical to the sequential sorted-order scan.
#[cfg(all(feature = "gpu-core", not(target_arch = "wasm32")))]
#[cfg_attr(test, allow(dead_code))]
fn evaluate_frame_parallel(
    points: &[[f32; 3]],
    order: &[usize],
    anchor: [f64; 3],
    axes: [[f64; 3]; 3],
    dimension: BoundsDimension,
    planar_normal: Option<[f64; 3]>,
    provenance: FrameProvenance,
) -> OrientedBox {
    const CHUNK: usize = 1 << 14;
    if order.len() < 4 * CHUNK || points.len() != order.len() {
        return evaluate_frame(
            points,
            order,
            anchor,
            axes,
            dimension,
            planar_normal,
            provenance,
        );
    }
    // `order` is a permutation of every input index, so the chunks scan
    // the points in storage order.
    let scan = |start: usize, chunk: &[[f32; 3]]| {
        let delta = sub(chunk[0].map(f64::from), anchor);
        let mut supports = FrameSupports {
            min: std::array::from_fn(|axis| dot(delta, axes[axis])),
            max: [0.0; 3],
            min_source: [start; 3],
            max_source: [start; 3],
        };
        supports.max = supports.min;
        for (offset, point) in chunk.iter().enumerate().skip(1) {
            let index = start + offset;
            let delta = sub(point.map(f64::from), anchor);
            for (axis, &direction) in axes.iter().enumerate() {
                let projection = dot(delta, direction);
                // Indices increase within a chunk: ties keep the first.
                if projection < supports.min[axis] {
                    supports.min[axis] = projection;
                    supports.min_source[axis] = index;
                }
                if projection > supports.max[axis] {
                    supports.max[axis] = projection;
                    supports.max_source[axis] = index;
                }
            }
        }
        supports
    };
    let merge = |mut left: FrameSupports, right: FrameSupports| {
        for axis in 0..3 {
            if right.min[axis] < left.min[axis]
                || (right.min[axis] == left.min[axis]
                    && right.min_source[axis] < left.min_source[axis])
            {
                left.min[axis] = right.min[axis];
                left.min_source[axis] = right.min_source[axis];
            }
            if right.max[axis] > left.max[axis]
                || (right.max[axis] == left.max[axis]
                    && right.max_source[axis] < left.max_source[axis])
            {
                left.max[axis] = right.max[axis];
                left.max_source[axis] = right.max_source[axis];
            }
        }
        left
    };
    let supports = points
        .par_chunks(CHUNK)
        .enumerate()
        .map(|(chunk_index, chunk)| scan(chunk_index * CHUNK, chunk))
        .reduce_with(merge)
        .expect("the input is not empty");
    frame_box(
        points,
        order,
        axes,
        dimension,
        planar_normal,
        provenance,
        anchor,
        supports,
    )
}

/// [`evaluate_frame_parallel`] for several frames in one pass over the
/// points (each point converted once); `None` where that function would scan
/// sequentially. Every frame's extremes use the same scan and merge rules,
/// so each box is identical to its own [`evaluate_frame_parallel`] result.
#[cfg(all(feature = "gpu-core", not(target_arch = "wasm32")))]
#[cfg_attr(test, allow(dead_code))]
fn evaluate_frames_parallel(
    points: &[[f32; 3]],
    order: &[usize],
    anchor: [f64; 3],
    candidates: &[FrameCandidate],
    dimension: BoundsDimension,
    planar_normal: Option<[f64; 3]>,
) -> Option<Vec<OrientedBox>> {
    const CHUNK: usize = 1 << 14;
    if order.len() < 4 * CHUNK || points.len() != order.len() {
        return None;
    }
    let scan = |start: usize, chunk: &[[f32; 3]]| -> Vec<FrameSupports> {
        let delta = sub(chunk[0].map(f64::from), anchor);
        let mut supports: Vec<_> = candidates
            .iter()
            .map(|candidate| {
                let min = std::array::from_fn(|axis| dot(delta, candidate.axes[axis]));
                FrameSupports {
                    min,
                    max: min,
                    min_source: [start; 3],
                    max_source: [start; 3],
                }
            })
            .collect();
        for (offset, point) in chunk.iter().enumerate().skip(1) {
            let index = start + offset;
            let delta = sub(point.map(f64::from), anchor);
            for (frame, candidate) in supports.iter_mut().zip(candidates) {
                for (axis, &direction) in candidate.axes.iter().enumerate() {
                    let projection = dot(delta, direction);
                    // Indices increase within a chunk: ties keep the first.
                    if projection < frame.min[axis] {
                        frame.min[axis] = projection;
                        frame.min_source[axis] = index;
                    }
                    if projection > frame.max[axis] {
                        frame.max[axis] = projection;
                        frame.max_source[axis] = index;
                    }
                }
            }
        }
        supports
    };
    let merge = |mut left: Vec<FrameSupports>, right: Vec<FrameSupports>| {
        for (left, right) in left.iter_mut().zip(right) {
            for axis in 0..3 {
                if right.min[axis] < left.min[axis]
                    || (right.min[axis] == left.min[axis]
                        && right.min_source[axis] < left.min_source[axis])
                {
                    left.min[axis] = right.min[axis];
                    left.min_source[axis] = right.min_source[axis];
                }
                if right.max[axis] > left.max[axis]
                    || (right.max[axis] == left.max[axis]
                        && right.max_source[axis] < left.max_source[axis])
                {
                    left.max[axis] = right.max[axis];
                    left.max_source[axis] = right.max_source[axis];
                }
            }
        }
        left
    };
    let supports = points
        .par_chunks(CHUNK)
        .enumerate()
        .map(|(chunk_index, chunk)| scan(chunk_index * CHUNK, chunk))
        .reduce_with(merge)
        .expect("the input is not empty");
    Some(
        supports
            .into_iter()
            .zip(candidates)
            .map(|(supports, candidate)| {
                frame_box(
                    points,
                    order,
                    candidate.axes,
                    dimension,
                    planar_normal,
                    candidate.provenance,
                    anchor,
                    supports,
                )
            })
            .collect(),
    )
}

/// The box of `axes` from its support extremes.
#[allow(clippy::too_many_arguments)]
fn frame_box(
    points: &[[f32; 3]],
    order: &[usize],
    axes: [[f64; 3]; 3],
    dimension: BoundsDimension,
    planar_normal: Option<[f64; 3]>,
    provenance: FrameProvenance,
    anchor: [f64; 3],
    supports: FrameSupports,
) -> OrientedBox {
    let FrameSupports {
        min,
        max,
        min_source,
        max_source,
    } = supports;
    let midpoint: [f64; 3] = std::array::from_fn(|axis| min[axis] * 0.5 + max[axis] * 0.5);
    let center = add(
        anchor,
        add(
            scale(axes[0], midpoint[0]),
            add(scale(axes[1], midpoint[1]), scale(axes[2], midpoint[2])),
        ),
    );
    let half_extents: [f64; 3] = std::array::from_fn(|axis| (max[axis] - min[axis]) * 0.5);
    let extents = half_extents.map(|extent| extent * 2.0);
    let pair_areas = [
        extents[0] * extents[1],
        extents[1] * extents[2],
        extents[2] * extents[0],
    ];
    let box_footprint_area = pair_areas.into_iter().fold(0.0_f64, f64::max);
    let planar_bounds = if dimension == BoundsDimension::Planar {
        Some(planar_footprint_bounds(
            points,
            order,
            axes,
            planar_normal.expect("planar affine analysis supplies a normal"),
        ))
    } else {
        None
    };
    let footprint_area = planar_bounds
        .as_ref()
        .map_or(box_footprint_area, |bounds| bounds.area);
    let length = extents.into_iter().fold(0.0_f64, f64::max);
    let (volume, surface_area) = match dimension {
        BoundsDimension::Solid => (
            extents[0] * extents[1] * extents[2],
            2.0 * (pair_areas[0] + pair_areas[1] + pair_areas[2]),
        ),
        BoundsDimension::Planar => (0.0, 2.0 * footprint_area),
        BoundsDimension::Empty | BoundsDimension::Point | BoundsDimension::Segment => (0.0, 0.0),
    };
    let mut witnesses = [None; 6];
    for axis in 0..3 {
        witnesses[axis * 2] = Some(SupportWitness {
            source_point: min_source[axis],
            position: points[min_source[axis]],
            projection: dot(points[min_source[axis]].map(f64::from), axes[axis]),
        });
        witnesses[axis * 2 + 1] = Some(SupportWitness {
            source_point: max_source[axis],
            position: points[max_source[axis]],
            projection: dot(points[max_source[axis]].map(f64::from), axes[axis]),
        });
    }
    OrientedBox {
        center,
        axes,
        half_extents,
        dimension,
        provenance,
        support_witnesses: witnesses,
        planar_bounds,
        volume,
        surface_area,
        footprint_area,
        length,
    }
}

fn planar_footprint_bounds(
    points: &[[f32; 3]],
    order: &[usize],
    axes: [[f64; 3]; 3],
    normal: [f64; 3],
) -> PlanarBounds {
    let in_plane = axes.map(|axis| sub(axis, scale(normal, dot(axis, normal))));
    let selected = (0..3)
        .max_by(|&left, &right| {
            dot(in_plane[left], in_plane[left])
                .total_cmp(&dot(in_plane[right], in_plane[right]))
                .then_with(|| right.cmp(&left))
        })
        .unwrap_or(0);
    let Some(first_axis) = normalize(in_plane[selected]) else {
        return degenerate_planar_bounds();
    };
    let Some(second_axis) = normalize(cross(normal, first_axis)) else {
        return degenerate_planar_bounds();
    };
    let Some(&first_index) = order.first() else {
        return degenerate_planar_bounds();
    };
    let plane_origin = points[first_index].map(f64::from);
    let mut min = [0.0; 2];
    let mut max = min;
    let mut min_source = [first_index; 2];
    let mut max_source = [first_index; 2];
    for &index in &order[1..] {
        let point = sub(points[index].map(f64::from), plane_origin);
        let projection = [dot(point, first_axis), dot(point, second_axis)];
        for axis in 0..2 {
            if projection[axis] < min[axis]
                || (projection[axis] == min[axis] && index < min_source[axis])
            {
                min[axis] = projection[axis];
                min_source[axis] = index;
            }
            if projection[axis] > max[axis]
                || (projection[axis] == max[axis] && index < max_source[axis])
            {
                max[axis] = projection[axis];
                max_source[axis] = index;
            }
        }
    }
    let midpoint = [min[0] * 0.5 + max[0] * 0.5, min[1] * 0.5 + max[1] * 0.5];
    let center = add(
        plane_origin,
        add(
            scale(first_axis, midpoint[0]),
            scale(second_axis, midpoint[1]),
        ),
    );
    let half_extents = [(max[0] - min[0]) * 0.5, (max[1] - min[1]) * 0.5];
    let mut witnesses = [None; 4];
    for axis in 0..2 {
        let direction = [first_axis, second_axis][axis];
        witnesses[axis * 2] = Some(SupportWitness {
            source_point: min_source[axis],
            position: points[min_source[axis]],
            projection: dot(points[min_source[axis]].map(f64::from), direction),
        });
        witnesses[axis * 2 + 1] = Some(SupportWitness {
            source_point: max_source[axis],
            position: points[max_source[axis]],
            projection: dot(points[max_source[axis]].map(f64::from), direction),
        });
    }
    PlanarBounds {
        center,
        axes: [first_axis, second_axis],
        half_extents,
        support_witnesses: witnesses,
        area: (max[0] - min[0]) * (max[1] - min[1]),
    }
}

fn degenerate_planar_bounds() -> PlanarBounds {
    PlanarBounds {
        center: [0.0; 3],
        axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        half_extents: [0.0; 2],
        support_witnesses: [None; 4],
        area: 0.0,
    }
}

fn choose_better(left: OrientedBox, right: OrientedBox) -> OrientedBox {
    match compare_boxes(&left, &right) {
        Ordering::Greater => right,
        Ordering::Less | Ordering::Equal => left,
    }
}

fn compare_boxes(left: &OrientedBox, right: &OrientedBox) -> Ordering {
    let primary = match left.dimension {
        BoundsDimension::Solid => left.volume.total_cmp(&right.volume),
        BoundsDimension::Planar => left.footprint_area.total_cmp(&right.footprint_area),
        BoundsDimension::Segment => left.length.total_cmp(&right.length),
        BoundsDimension::Empty | BoundsDimension::Point => Ordering::Equal,
    };
    primary
        .then_with(|| left.surface_area.total_cmp(&right.surface_area))
        .then_with(|| compare_axes(left.axes, right.axes))
        .then_with(|| compare_provenance(left.provenance, right.provenance))
}

fn compare_axes(left: [[f64; 3]; 3], right: [[f64; 3]; 3]) -> Ordering {
    left.into_iter()
        .flatten()
        .zip(right.into_iter().flatten())
        .find_map(|(left, right)| {
            let ordering = left.total_cmp(&right);
            (ordering != Ordering::Equal).then_some(ordering)
        })
        .unwrap_or(Ordering::Equal)
}

fn compare_provenance(left: FrameProvenance, right: FrameProvenance) -> Ordering {
    provenance_key(left).cmp(&provenance_key(right))
}

fn provenance_key(value: FrameProvenance) -> (u8, u32, usize, usize) {
    match value {
        FrameProvenance::WorldAxes => (0, 0, 0, 0),
        FrameProvenance::PrincipalAxes => (1, 0, 0, 0),
        FrameProvenance::HullFacetEdge {
            facet,
            edge_source_points,
        } => (2, facet, edge_source_points[0], edge_source_points[1]),
    }
}

fn principal_axes(matrix: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let (values, vectors) = symmetric_eigen(matrix);
    let scale = values.into_iter().map(f64::abs).fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return identity_axes();
    }
    let tied = |left: f64, right: f64| (left - right).abs() <= scale * 256.0 * f64::EPSILON;
    if tied(values[0], values[2]) {
        return identity_axes();
    }
    if tied(values[0], values[1]) {
        let z = canonical_direction(vectors[2]);
        return frame_from_unique_axis(z, 2);
    }
    if tied(values[1], values[2]) {
        let x = canonical_direction(vectors[0]);
        return frame_from_unique_axis(x, 0);
    }
    canonical_frame(vectors[0], vectors[2]).unwrap_or_else(identity_axes)
}

fn symmetric_eigen(mut matrix: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut vectors = identity_axes();
    for _ in 0..32 {
        let pairs = [(0, 1), (0, 2), (1, 2)];
        let &(p, q) = pairs
            .iter()
            .max_by(|&&(ap, aq), &&(bp, bq)| {
                matrix[ap][aq]
                    .abs()
                    .total_cmp(&matrix[bp][bq].abs())
                    .then_with(|| (bp, bq).cmp(&(ap, aq)))
            })
            .expect("three Jacobi pairs");
        let off = matrix[p][q];
        let diagonal_scale = matrix[p][p].abs().max(matrix[q][q].abs()).max(1.0);
        if off.abs() <= diagonal_scale * 8.0 * f64::EPSILON {
            break;
        }
        let tau = (matrix[q][q] - matrix[p][p]) / (2.0 * off);
        let tangent = tau.signum() / (tau.abs() + (1.0 + tau * tau).sqrt());
        let cosine = (1.0 + tangent * tangent).sqrt().recip();
        let sine = tangent * cosine;
        let app = matrix[p][p];
        let aqq = matrix[q][q];
        matrix[p][p] = cosine * cosine * app - 2.0 * sine * cosine * off + sine * sine * aqq;
        matrix[q][q] = sine * sine * app + 2.0 * sine * cosine * off + cosine * cosine * aqq;
        matrix[p][q] = 0.0;
        matrix[q][p] = 0.0;
        for index in 0..3 {
            if index != p && index != q {
                let aip = matrix[index][p];
                let aiq = matrix[index][q];
                matrix[index][p] = cosine * aip - sine * aiq;
                matrix[p][index] = matrix[index][p];
                matrix[index][q] = sine * aip + cosine * aiq;
                matrix[q][index] = matrix[index][q];
            }
            let vip = vectors[index][p];
            let viq = vectors[index][q];
            vectors[index][p] = cosine * vip - sine * viq;
            vectors[index][q] = sine * vip + cosine * viq;
        }
    }
    let values = [matrix[0][0], matrix[1][1], matrix[2][2]];
    let mut order = [0, 1, 2];
    order.sort_unstable_by(|&left, &right| {
        values[right]
            .total_cmp(&values[left])
            .then(left.cmp(&right))
    });
    let sorted_values = order.map(|index| values[index]);
    let sorted_vectors = order.map(|index| {
        canonical_direction([vectors[0][index], vectors[1][index], vectors[2][index]])
    });
    (sorted_values, sorted_vectors)
}

fn frame_from_unique_axis(unique: [f64; 3], position: usize) -> [[f64; 3]; 3] {
    let helper = least_parallel_world_axis(unique);
    if position == 0 {
        let y = normalize(cross(helper, unique)).unwrap_or([0.0, 1.0, 0.0]);
        let z = normalize(cross(unique, y)).unwrap_or([0.0, 0.0, 1.0]);
        canonical_frame(unique, z).unwrap_or_else(identity_axes)
    } else {
        let x = normalize(cross(helper, unique)).unwrap_or([1.0, 0.0, 0.0]);
        canonical_frame(x, unique).unwrap_or_else(identity_axes)
    }
}

fn canonical_frame(edge: [f64; 3], normal: [f64; 3]) -> Option<[[f64; 3]; 3]> {
    let z = canonical_direction(normalize(normal)?);
    let projected = sub(edge, scale(z, dot(edge, z)));
    let x = canonical_direction(normalize(projected)?);
    let y = normalize(cross(z, x))?;
    Some([x, y, z])
}

fn facet_normal(hull: &ConvexHull3d, vertices: &[u32]) -> Option<[f64; 3]> {
    if hull.dimension() == ConvexHull3dDimension::Planar {
        return hull.planar_normal.map(canonical_direction);
    }
    let points = hull.vertices();
    let origin = points[vertices[0] as usize].map(f64::from);
    for index in 1..vertices.len().saturating_sub(1) {
        let left = sub(points[vertices[index] as usize].map(f64::from), origin);
        let right = sub(points[vertices[index + 1] as usize].map(f64::from), origin);
        if let Some(normal) = normalize(cross(left, right)) {
            return Some(canonical_direction(normal));
        }
    }
    None
}

fn least_parallel_world_axis(axis: [f64; 3]) -> [f64; 3] {
    let index = (0..3)
        .min_by(|&left, &right| {
            axis[left]
                .abs()
                .total_cmp(&axis[right].abs())
                .then(left.cmp(&right))
        })
        .unwrap_or(0);
    let mut result = [0.0; 3];
    result[index] = 1.0;
    result
}

fn canonical_direction(mut direction: [f64; 3]) -> [f64; 3] {
    let dominant = (0..3)
        .max_by(|&left, &right| {
            direction[left]
                .abs()
                .total_cmp(&direction[right].abs())
                .then_with(|| right.cmp(&left))
        })
        .unwrap_or(0);
    if direction[dominant].is_sign_negative() {
        for coordinate in &mut direction {
            *coordinate = -*coordinate;
        }
    }
    direction
}

// The caller has validated finite coordinates and the u32 point-count limit.
// Reuse each existing index slot for a cached x key; no extra allocation or
// retained storage is needed. Equal x keys still use the original comparator,
// including its treatment of signed zero and completely equal coordinates.
#[cfg(target_pointer_width = "64")]
fn sort_point_indices(points: &[[f32; 3]], indices: &mut [usize]) {
    // The original sorter leaves an already ordered run untouched. Detect it
    // before encoding so sorted and all-equal inputs avoid both conversion passes.
    if indices
        .windows(2)
        .all(|pair| compare_points(points[pair[0]], points[pair[1]]) != Ordering::Greater)
    {
        return;
    }
    // Caching helps when x usually resolves comparisons. A fixed stack sample
    // selects only that sorting strategy; every point still participates in the
    // full original ordering, regardless of what the unsampled suffix contains.
    if !has_diverse_x_prefix(points, indices) {
        indices.sort_unstable_by(|&left, &right| compare_points(points[left], points[right]));
        return;
    }
    if indices.len() >= 4096 && radix::try_sort(points, indices) {
        return;
    }
    const INDEX_MASK: usize = u32::MAX as usize;
    for index in indices.iter_mut() {
        *index |= (normalized_bits(points[*index][0]) as usize) << 32;
    }
    indices.sort_unstable_by(|&left, &right| {
        (left >> 32)
            .cmp(&(right >> 32))
            .then_with(|| compare_points(points[left & INDEX_MASK], points[right & INDEX_MASK]))
    });
    for index in indices {
        *index &= INDEX_MASK;
    }
}

#[cfg(target_pointer_width = "64")]
fn has_diverse_x_prefix(points: &[[f32; 3]], indices: &[usize]) -> bool {
    const SAMPLE_SIZE: usize = 32;
    const MINIMUM_DISTINCT: usize = 24;
    if indices.len() < SAMPLE_SIZE {
        return false;
    }
    let mut keys = [0_u32; SAMPLE_SIZE];
    let mut distinct = 0;
    for &index in &indices[..SAMPLE_SIZE] {
        let key = normalized_bits(points[index][0]);
        if !keys[..distinct].contains(&key) {
            keys[distinct] = key;
            distinct += 1;
            if distinct == MINIMUM_DISTINCT {
                return true;
            }
        }
    }
    false
}

#[cfg(not(target_pointer_width = "64"))]
fn sort_point_indices(points: &[[f32; 3]], indices: &mut [usize]) {
    indices.sort_unstable_by(|&left, &right| compare_points(points[left], points[right]));
}

fn compare_points(left: [f32; 3], right: [f32; 3]) -> Ordering {
    left.into_iter()
        .zip(right)
        .find_map(|(left, right)| {
            let ordering = normalized_bits(left).cmp(&normalized_bits(right));
            (ordering != Ordering::Equal).then_some(ordering)
        })
        .unwrap_or(Ordering::Equal)
}

fn normalized_bits(value: f32) -> u32 {
    if value == 0.0 {
        0x8000_0000
    } else {
        let bits = value.to_bits();
        if bits & 0x8000_0000 != 0 {
            !bits
        } else {
            bits | 0x8000_0000
        }
    }
}

/// Exact affine predicates for finite f32 coordinates converted losslessly to
/// f64. The expansion fallback retains coordinate-subtraction roundoff.
fn exact_collinear3(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> bool {
    exact_orient2([a[0], a[1]], [b[0], b[1]], [c[0], c[1]]) == 0
        && exact_orient2([a[0], a[2]], [b[0], b[2]], [c[0], c[2]]) == 0
        && exact_orient2([a[1], a[2]], [b[1], b[2]], [c[1], c[2]]) == 0
}

fn exact_orient2(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> i8 {
    let acx = a[0] - c[0];
    let acy = a[1] - c[1];
    let bcx = b[0] - c[0];
    let bcy = b[1] - c[1];
    let left = acx * bcy;
    let right = acy * bcx;
    let determinant = left - right;
    if determinant.abs() > 3.330_669_062_177_372_2e-16 * (left.abs() + right.abs()) {
        return determinant.signum() as i8;
    }
    let expansion = exact_orient2_expansion(a, b, c);
    exact_expansion_sign(&expansion)
}

fn exact_orient2_expansion(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> Vec<f64> {
    let acx = exact_difference(a[0], c[0]);
    let acy = exact_difference(a[1], c[1]);
    let bcx = exact_difference(b[0], c[0]);
    let bcy = exact_difference(b[1], c[1]);
    let mut expansion = Vec::with_capacity(32);
    append_exact_product(&mut expansion, &acx, &bcy, 1.0);
    append_exact_product(&mut expansion, &acy, &bcx, -1.0);
    expansion
}

fn exact_plane_unit_normal(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> Option<[f64; 3]> {
    let components = [
        exact_orient2_expansion([a[1], a[2]], [b[1], b[2]], [c[1], c[2]]),
        exact_orient2_expansion([a[0], a[2]], [b[0], b[2]], [c[0], c[2]])
            .into_iter()
            .map(|component| -component)
            .collect(),
        exact_orient2_expansion([a[0], a[1]], [b[0], b[1]], [c[0], c[1]]),
    ];
    let mut normal = components.each_ref().map(|expansion| {
        let sign = exact_expansion_sign(expansion);
        let estimate = expansion.iter().copied().sum::<f64>().abs();
        let magnitude = if estimate == 0.0 {
            expansion
                .iter()
                .rev()
                .find(|&&component| component != 0.0)
                .map_or(0.0, |component| component.abs())
        } else {
            estimate
        };
        if sign < 0 { -magnitude } else { magnitude }
    });
    let dominant = (0..3)
        .filter(|&axis| exact_expansion_sign(&components[axis]) != 0)
        .max_by(|&left, &right| {
            normal[left]
                .abs()
                .total_cmp(&normal[right].abs())
                .then_with(|| right.cmp(&left))
        })?;
    if normal[dominant].is_sign_negative() {
        normal = normal.map(|component| -component);
    }
    normalize(normal)
}

fn exact_orient3(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> i8 {
    let ad = sub(a, d);
    let bd = sub(b, d);
    let cd = sub(c, d);
    let determinant = -(ad[0] * (bd[1] * cd[2] - bd[2] * cd[1])
        + ad[1] * (bd[2] * cd[0] - bd[0] * cd[2])
        + ad[2] * (bd[0] * cd[1] - bd[1] * cd[0]));
    let permanent = ((bd[1] * cd[2]).abs() + (bd[2] * cd[1]).abs()) * ad[0].abs()
        + ((bd[2] * cd[0]).abs() + (bd[0] * cd[2]).abs()) * ad[1].abs()
        + ((bd[0] * cd[1]).abs() + (bd[1] * cd[0]).abs()) * ad[2].abs();
    if determinant.abs() > 7.771_561_172_376_103e-16 * permanent {
        return determinant.signum() as i8;
    }
    let ad: [[f64; 2]; 3] = std::array::from_fn(|axis| exact_difference(a[axis], d[axis]));
    let bd: [[f64; 2]; 3] = std::array::from_fn(|axis| exact_difference(b[axis], d[axis]));
    let cd: [[f64; 2]; 3] = std::array::from_fn(|axis| exact_difference(c[axis], d[axis]));
    let terms = [
        (0, 1, 2, -1.0),
        (1, 2, 0, -1.0),
        (2, 0, 1, -1.0),
        (2, 1, 0, 1.0),
        (1, 0, 2, 1.0),
        (0, 2, 1, 1.0),
    ];
    let mut expansion = Vec::with_capacity(384);
    for (x, y, z, sign) in terms {
        append_exact_triple(&mut expansion, &ad[x], &bd[y], &cd[z], sign);
    }
    exact_expansion_sign(&expansion)
}

fn exact_difference(left: f64, right: f64) -> [f64; 2] {
    let (high, low) = exact_two_sum(left, -right);
    [low, high]
}

fn append_exact_product(expansion: &mut Vec<f64>, left: &[f64], right: &[f64], sign: f64) {
    for &left_component in left {
        for &right_component in right {
            append_exact_product_term(expansion, left_component, right_component, sign);
        }
    }
}

fn append_exact_triple(
    expansion: &mut Vec<f64>,
    first: &[f64],
    second: &[f64],
    third: &[f64],
    sign: f64,
) {
    for &first_component in first {
        for &second_component in second {
            for &third_component in third {
                if first_component == 0.0 || second_component == 0.0 || third_component == 0.0 {
                    continue;
                }
                let (high, low) = exact_two_product(first_component, second_component);
                append_exact_product_term(expansion, low, third_component, sign);
                append_exact_product_term(expansion, high, third_component, sign);
            }
        }
    }
}

fn append_exact_product_term(expansion: &mut Vec<f64>, left: f64, right: f64, sign: f64) {
    if left == 0.0 || right == 0.0 {
        return;
    }
    let (high, low) = exact_two_product(left, right);
    grow_exact_expansion(expansion, low * sign);
    grow_exact_expansion(expansion, high * sign);
}

fn grow_exact_expansion(expansion: &mut Vec<f64>, value: f64) {
    if value == 0.0 {
        return;
    }
    let old = std::mem::take(expansion);
    expansion.reserve(old.len() + 1);
    let mut accumulator = value;
    for component in old {
        let (sum, error) = exact_two_sum(accumulator, component);
        if error != 0.0 {
            expansion.push(error);
        }
        accumulator = sum;
    }
    if accumulator != 0.0 || expansion.is_empty() {
        expansion.push(accumulator);
    }
}

fn exact_expansion_sign(expansion: &[f64]) -> i8 {
    match expansion.iter().rev().find(|&&component| component != 0.0) {
        Some(&component) if component > 0.0 => 1,
        Some(_) => -1,
        None => 0,
    }
}

fn exact_two_sum(left: f64, right: f64) -> (f64, f64) {
    let sum = left + right;
    let right_virtual = sum - left;
    let left_virtual = sum - right_virtual;
    (sum, (left - left_virtual) + (right - right_virtual))
}

fn exact_two_product(left: f64, right: f64) -> (f64, f64) {
    let product = left * right;
    let (left_high, left_low) = exact_split(left);
    let (right_high, right_low) = exact_split(right);
    let error = left_low * right_low
        - (((product - left_high * right_high) - left_low * right_high) - left_high * right_low);
    (product, error)
}

fn exact_split(value: f64) -> (f64, f64) {
    let scaled = EXPANSION_SPLITTER * value;
    let high = scaled - (scaled - value);
    (high, value - high)
}

fn identity_axes() -> [[f64; 3]; 3] {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

fn dot(left: [f64; 3], right: [f64; 3]) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

fn cross(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

fn add(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|axis| left[axis] + right[axis])
}

fn sub(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|axis| left[axis] - right[axis])
}

fn scale(vector: [f64; 3], factor: f64) -> [f64; 3] {
    vector.map(|coordinate| coordinate * factor)
}

fn normalize(vector: [f64; 3]) -> Option<[f64; 3]> {
    let maximum = vector.into_iter().map(f64::abs).fold(0.0_f64, f64::max);
    if maximum == 0.0 || !maximum.is_finite() {
        return None;
    }
    let scaled = scale(vector, maximum.recip());
    let length = dot(scaled, scaled).sqrt();
    (length > 0.0 && length.is_finite()).then(|| scale(scaled, length.recip()))
}

#[cfg(test)]
mod support_reference_tests {
    use super::*;

    // Frozen evaluator: preserve rich support metadata and floating-point bits
    // across future ordering and projection optimizations.
    fn old_evaluate_frame(
        points: &[[f32; 3]],
        order: &[usize],
        anchor: [f64; 3],
        axes: [[f64; 3]; 3],
        dimension: BoundsDimension,
        planar_normal: Option<[f64; 3]>,
        provenance: FrameProvenance,
    ) -> OrientedBox {
        if order.is_empty() {
            return OrientedBox {
                center: [0.0; 3],
                axes: identity_axes(),
                half_extents: [0.0; 3],
                dimension,
                provenance: FrameProvenance::WorldAxes,
                support_witnesses: [None; 6],
                planar_bounds: None,
                volume: 0.0,
                surface_area: 0.0,
                footprint_area: 0.0,
                length: 0.0,
            };
        }
        let first_index = order[0];
        let first_delta = sub(points[first_index].map(f64::from), anchor);
        let mut min: [f64; 3] = std::array::from_fn(|axis| dot(first_delta, axes[axis]));
        let mut max = min;
        let mut min_source = [first_index; 3];
        let mut max_source = [first_index; 3];
        for &index in &order[1..] {
            let delta = sub(points[index].map(f64::from), anchor);
            for axis in 0..3 {
                let projection = dot(delta, axes[axis]);
                if projection < min[axis] || (projection == min[axis] && index < min_source[axis]) {
                    min[axis] = projection;
                    min_source[axis] = index;
                }
                if projection > max[axis] || (projection == max[axis] && index < max_source[axis]) {
                    max[axis] = projection;
                    max_source[axis] = index;
                }
            }
        }
        let midpoint: [f64; 3] = std::array::from_fn(|axis| min[axis] * 0.5 + max[axis] * 0.5);
        let center = add(
            anchor,
            add(
                scale(axes[0], midpoint[0]),
                add(scale(axes[1], midpoint[1]), scale(axes[2], midpoint[2])),
            ),
        );
        let half_extents: [f64; 3] = std::array::from_fn(|axis| (max[axis] - min[axis]) * 0.5);
        let extents = half_extents.map(|extent| extent * 2.0);
        let pair_areas = [
            extents[0] * extents[1],
            extents[1] * extents[2],
            extents[2] * extents[0],
        ];
        let box_footprint_area = pair_areas.into_iter().fold(0.0_f64, f64::max);
        let planar_bounds = if dimension == BoundsDimension::Planar {
            Some(planar_footprint_bounds(
                points,
                order,
                axes,
                planar_normal.expect("planar affine analysis supplies a normal"),
            ))
        } else {
            None
        };
        let footprint_area = planar_bounds
            .as_ref()
            .map_or(box_footprint_area, |bounds| bounds.area);
        let length = extents.into_iter().fold(0.0_f64, f64::max);
        let (volume, surface_area) = match dimension {
            BoundsDimension::Solid => (
                extents[0] * extents[1] * extents[2],
                2.0 * (pair_areas[0] + pair_areas[1] + pair_areas[2]),
            ),
            BoundsDimension::Planar => (0.0, 2.0 * footprint_area),
            BoundsDimension::Empty | BoundsDimension::Point | BoundsDimension::Segment => {
                (0.0, 0.0)
            }
        };
        let mut witnesses = [None; 6];
        for axis in 0..3 {
            witnesses[axis * 2] = Some(SupportWitness {
                source_point: min_source[axis],
                position: points[min_source[axis]],
                projection: dot(points[min_source[axis]].map(f64::from), axes[axis]),
            });
            witnesses[axis * 2 + 1] = Some(SupportWitness {
                source_point: max_source[axis],
                position: points[max_source[axis]],
                projection: dot(points[max_source[axis]].map(f64::from), axes[axis]),
            });
        }
        OrientedBox {
            center,
            axes,
            half_extents,
            dimension,
            provenance,
            support_witnesses: witnesses,
            planar_bounds,
            volume,
            surface_area,
            footprint_area,
            length,
        }
    }

    fn variants(points: &[[f32; 3]]) -> Vec<Vec<[f32; 3]>> {
        let mut sorted = points.to_vec();
        sorted.sort_unstable_by(|left, right| compare_points(*left, *right));
        let mut shuffled = points.to_vec();
        let mut state = 0xa61f_570d_93bc_240e_u64;
        for end in (1..shuffled.len()).rev() {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            shuffled.swap(end, ((state >> 32) as usize) % (end + 1));
        }
        vec![
            points.to_vec(),
            sorted.clone(),
            sorted.into_iter().rev().collect(),
            shuffled,
        ]
    }

    #[test]
    fn frame_evaluation_preserves_reference_rich_bits() {
        let mut cases = vec![
            vec![],
            vec![[0.0, -0.0, 0.0], [-0.0, 0.0, -0.0]],
            vec![[2.0, -3.0, 4.0]; 5],
            vec![[-2.0, -4.0, -6.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]],
            vec![
                [0.0, -0.0, 0.0],
                [-0.0, 0.0, -0.0],
                [2.0, 0.0, 2.0],
                [0.0, 1.0, 1.0],
                [2.0, 1.0, 3.0],
            ],
            // Several distinct points attain each support; lowest original
            // index, not lexicographic coordinate order, must select witnesses.
            vec![
                [1.0, 1.0, 1.0],
                [-1.0, 1.0, -1.0],
                [1.0, -1.0, -1.0],
                [-1.0, -1.0, 1.0],
                [1.0, 1.0, 1.0],
                [0.0, -0.0, 0.0],
                [-0.0, 0.0, -0.0],
            ],
            vec![
                [f32::MAX, 0.0, 0.0],
                [-f32::MAX, 0.0, 0.0],
                [0.0, f32::MAX, 0.0],
                [0.0, 0.0, -f32::MAX],
                [f32::from_bits(1), -f32::from_bits(1), f32::MIN_POSITIVE],
            ],
        ];
        for scale in [f32::from_bits(1), 1.0e-20_f32, 1.0e20_f32, f32::MAX / 8.0] {
            cases.push(vec![
                [-2.0 * scale, -scale, -0.0],
                [3.0 * scale, 0.0, scale],
                [0.0, 2.0 * scale, -scale],
                [scale, -scale, 2.0 * scale],
                [3.0 * scale, 0.0, scale],
            ]);
        }
        cases.push(
            (0..512)
                .map(|index| {
                    [
                        ((index * 17) % 19) as f32 - 9.0,
                        ((index * 7) % 13) as f32 - 6.0,
                        ((index * 11) % 23) as f32 - 11.0,
                    ]
                })
                .collect(),
        );
        for (case, points) in cases.iter().enumerate() {
            for input in variants(points) {
                let prepared = PreparedOrientedBounds::from_points(&input).unwrap();
                for axes in [
                    identity_axes(),
                    principal_axes(prepared.covariance),
                    [[0.0, -1.0, -0.0], [1.0, 0.0, 0.0], [-0.0, 0.0, 1.0]],
                    [[0.36, -0.48, 0.8], [0.8, 0.6, 0.0], [-0.48, 0.64, 0.6]],
                ] {
                    let expected = old_evaluate_frame(
                        &prepared.points,
                        &prepared.sorted_indices,
                        prepared.anchor,
                        axes,
                        prepared.dimension,
                        prepared.planar_normal,
                        FrameProvenance::PrincipalAxes,
                    );
                    let actual = evaluate_frame(
                        &prepared.points,
                        &prepared.sorted_indices,
                        prepared.anchor,
                        axes,
                        prepared.dimension,
                        prepared.planar_normal,
                        FrameProvenance::PrincipalAxes,
                    );
                    assert_eq!(actual, expected, "rich frame differs in case {case}");
                    // Debug's finite float representations round-trip exactly
                    // and retain signed zeros, including nested witness fields.
                    assert_eq!(
                        format!("{actual:?}"),
                        format!("{expected:?}"),
                        "rich frame bits differ in case {case}",
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod packed_x_sort_tests {
    use super::*;

    fn old_order(points: &[[f32; 3]]) -> Vec<usize> {
        let mut indices: Vec<_> = (0..points.len()).collect();
        indices.sort_unstable_by(|&left, &right| compare_points(points[left], points[right]));
        indices
    }

    fn random_bits(state: &mut u64) -> u32 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (*state >> 32) as u32
    }

    fn finite_random(state: &mut u64) -> f32 {
        let mut bits = random_bits(state);
        if bits & 0x7f80_0000 == 0x7f80_0000 {
            bits ^= 0x0080_0000;
        }
        f32::from_bits(bits)
    }

    fn variants(points: &[[f32; 3]]) -> Vec<Vec<[f32; 3]>> {
        let sorted: Vec<_> = old_order(points)
            .into_iter()
            .map(|index| points[index])
            .collect();
        let mut shuffled = points.to_vec();
        let mut state = 0x7c91_435a_d83e_a291;
        for end in (1..shuffled.len()).rev() {
            let other = random_bits(&mut state) as usize % (end + 1);
            shuffled.swap(end, other);
        }
        vec![
            points.to_vec(),
            sorted.clone(),
            sorted.into_iter().rev().collect(),
            shuffled,
        ]
    }

    #[test]
    fn coordinate_bits_and_unique_indices_match_original_for_finite_keys_and_ties() {
        let mut cases = Vec::new();
        let mut state = 0xf81e_2356_04b7_9acd;
        for count in [
            0, 1, 2, 7, 16, 23, 24, 25, 30, 31, 32, 33, 63, 64, 255, 256, 1024, 4096,
        ] {
            let mut cloud = Vec::new();
            for index in 0..count {
                let point = if index > 0 && index % 17 == 0 {
                    cloud[index - 1]
                } else {
                    std::array::from_fn(|_| finite_random(&mut state))
                };
                cloud.push(point);
            }
            cases.push(cloud);
        }
        cases.push(
            (0..256)
                .map(|index| {
                    [
                        match index % 3 {
                            0 => -0.0,
                            1 => 0.0,
                            _ => 1.0,
                        },
                        finite_random(&mut state),
                        finite_random(&mut state),
                    ]
                })
                .collect(),
        );
        cases.push(
            (0..256)
                .map(|index| [2.0, (index % 11) as f32, (index % 7) as f32])
                .collect(),
        );
        cases.push(
            (0..256)
                .map(|index| {
                    std::array::from_fn(|axis| if index & (1 << axis) == 0 { 0.0 } else { -0.0 })
                })
                .collect(),
        );
        cases.push(
            (0..256)
                .map(|index| {
                    if index % 11 == 0 {
                        [index as f32, 2.0, -1.0]
                    } else {
                        [0.0, -0.0, 0.0]
                    }
                })
                .collect(),
        );
        // A low-diversity prefix must not restrict how the suffix is sorted.
        let mut tied_prefix: Vec<_> = (0..32)
            .map(|index| {
                [
                    if index % 2 == 0 { -0.0 } else { 0.0 },
                    (32 - index) as f32,
                    0.0,
                ]
            })
            .collect();
        tied_prefix.extend((0..256).map(|_| std::array::from_fn(|_| finite_random(&mut state))));
        cases.push(tied_prefix);
        for distinct in [23, 24] {
            cases.push(
                (0..96)
                    .map(|index| {
                        [
                            (index % distinct) as f32,
                            (96 - index) as f32,
                            (index % 7) as f32,
                        ]
                    })
                    .collect(),
            );
        }
        let extremes = [
            -f32::MAX,
            -1.0,
            -f32::MIN_POSITIVE,
            -f32::from_bits(1),
            -0.0,
            0.0,
            f32::from_bits(1),
            f32::MIN_POSITIVE,
            1.0,
            f32::MAX,
        ];
        cases.push(
            (0..extremes.len() * 4)
                .map(|index| {
                    [
                        extremes[index % extremes.len()],
                        extremes[(index * 3) % extremes.len()],
                        extremes[(index * 7) % extremes.len()],
                    ]
                })
                .collect(),
        );
        for (case, points) in cases.iter().enumerate() {
            for input in variants(points) {
                let expected = old_order(&input);
                let mut actual: Vec<_> = (0..input.len()).collect();
                let original_capacity = actual.capacity();
                let original_pointer = actual.as_ptr();
                sort_point_indices(&input, &mut actual);
                let mut permutation = actual.clone();
                permutation.sort_unstable();
                assert_eq!(permutation, (0..input.len()).collect::<Vec<_>>());
                // Radix may permute private indices only when the points are
                // bit-identical. All sorted arithmetic operands stay identical.
                for (&new_index, &old_index) in actual.iter().zip(&expected) {
                    assert_eq!(
                        input[new_index].map(f32::to_bits),
                        input[old_index].map(f32::to_bits),
                        "sorted coordinate bits differ in case {case}"
                    );
                    if input.len() < 4096 {
                        assert_eq!(new_index, old_index);
                    }
                }
                assert_eq!(actual.capacity(), original_capacity);
                assert_eq!(actual.as_ptr(), original_pointer);
            }
        }
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn x_prefix_dispatch_has_fixed_boundary_and_treats_zero_signs_as_equal() {
        for count in 0..32 {
            let points: Vec<_> = (0..count).map(|index| [index as f32, 0.0, 0.0]).collect();
            let order: Vec<_> = (0..count).collect();
            assert!(!has_diverse_x_prefix(&points, &order));
        }
        for distinct in [23, 24] {
            let points: Vec<_> = (0..64)
                .map(|index| [(index % distinct) as f32, 0.0, 0.0])
                .collect();
            let order: Vec<_> = (0..points.len()).collect();
            assert_eq!(has_diverse_x_prefix(&points, &order), distinct == 24);
        }
        let mut points: Vec<_> = (0..32)
            .map(|index| [if index % 2 == 0 { -0.0 } else { 0.0 }, index as f32, 0.0])
            .collect();
        points.extend((1..65).map(|index| [index as f32, 0.0, 0.0]));
        let order: Vec<_> = (0..points.len()).collect();
        assert!(!has_diverse_x_prefix(&points, &order));
    }

    // Reconstruct the old prepared state from its original index sorter, so the
    // rich-output comparison covers accumulation order and source witnesses too.
    fn old_prepared(points: &[[f32; 3]]) -> PreparedOrientedBounds {
        let sorted_indices = old_order(points);
        let anchor = stable_anchor(points, &sorted_indices);
        let (dimension, planar_normal) = affine_analysis(points, &sorted_indices);
        let covariance = covariance(points, &sorted_indices, anchor);
        PreparedOrientedBounds {
            points: points.to_vec(),
            sorted_indices,
            anchor,
            dimension,
            covariance,
            planar_normal,
            axis_aligned: OnceLock::new(),
            hull: OnceLock::new(),
            frame_cache: Default::default(),
        }
    }

    #[test]
    fn rich_bounds_match_original_sort_including_signed_zero_witnesses() {
        let mut cases = vec![
            vec![],
            vec![[0.0, -0.0, 0.0], [-0.0, 0.0, -0.0]],
            vec![[-2.0, -4.0, -6.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]],
            vec![
                [0.0, -0.0, 0.0],
                [-0.0, 0.0, -0.0],
                [2.0, 0.0, 2.0],
                [0.0, 1.0, 1.0],
                [2.0, 1.0, 3.0],
            ],
            vec![
                [0.0, -0.0, 0.0],
                [-0.0, 0.0, -0.0],
                [3.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
                [0.0, 0.0, 1.0],
                [3.0, 0.0, 0.0],
                [1.0, -1.0, 2.0],
            ],
        ];
        // This larger cloud exercises cached-x as well as the sorted fast path.
        cases.push(
            (0..48)
                .map(|index| {
                    [
                        ((index * 17) % 48) as f32,
                        ((index * index) % 23) as f32,
                        ((index * 7) % 13) as f32,
                    ]
                })
                .collect(),
        );
        // Add full-rank clouds across the large-radix sorting threshold.
        for count in [256, 4096] {
            cases.push(
                (0..count)
                    .map(|index| {
                        [
                            (((index * 17) % count) as f32 + 0.25) * 0.1,
                            (((index * 37) % count) as f32 + 0.5) * -0.2,
                            (((index * 71) % count) as f32 + 0.75) * 0.3,
                        ]
                    })
                    .collect(),
            );
        }
        for points in cases {
            for input in variants(&points) {
                let expected = old_prepared(&input);
                let actual = PreparedOrientedBounds::from_points(&input).unwrap();
                assert_eq!(actual.sorted_indices, expected.sorted_indices);
                assert_eq!(
                    actual.anchor.map(f64::to_bits),
                    expected.anchor.map(f64::to_bits)
                );
                let methods = if input.len() > 256 {
                    vec![BoundsMethod::PrincipalAxes, BoundsMethod::AxisAligned]
                } else {
                    vec![
                        BoundsMethod::PrincipalAxes,
                        BoundsMethod::AxisAligned,
                        BoundsMethod::HullFacetFrames(FacetFrameOptions::default()),
                    ]
                };
                for method in methods {
                    let old_box = expected.bounds(method).unwrap();
                    let new_box = actual.bounds(method).unwrap();
                    assert_eq!(new_box, old_box);
                    // Finite float Debug is round-trippable and distinguishes
                    // zero signs throughout all nested witness/planar fields.
                    assert_eq!(format!("{new_box:?}"), format!("{old_box:?}"));
                    if !matches!(method, BoundsMethod::HullFacetFrames(_)) {
                        let one_shot = oriented_bounds(&input, method).unwrap();
                        assert_eq!(format!("{one_shot:?}"), format!("{old_box:?}"));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod gathered_reduction_tests {
    use super::*;

    fn next(state: &mut u64) -> u32 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*state >> 32) as u32
    }

    fn finite(state: &mut u64) -> f32 {
        let mut bits = next(state);
        if bits & 0x7f80_0000 == 0x7f80_0000 {
            bits ^= 0x0080_0000;
        }
        f32::from_bits(bits)
    }

    fn cases() -> Vec<Vec<[f32; 3]>> {
        let mut state = 0x5ca1_e0ff_1ce5_7a11;
        let mut cases = vec![
            vec![],
            vec![[0.0, -0.0, 0.0]],
            vec![[0.0, -0.0, 0.0], [-0.0, 0.0, -0.0]],
            vec![[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [3.0, 6.0, 9.0]],
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, -0.0]],
        ];
        // Signed zeros on every axis, exact duplicates, extreme magnitudes.
        cases.push(
            (0..512)
                .map(|index| {
                    std::array::from_fn(|axis| if index & (1 << axis) == 0 { 0.0 } else { -0.0 })
                })
                .collect(),
        );
        let extremes = [
            -f32::MAX, -1.0, -f32::MIN_POSITIVE, -f32::from_bits(1), -0.0, 0.0,
            f32::from_bits(1), f32::MIN_POSITIVE, 1.0, f32::MAX,
        ];
        cases.push(
            (0..400)
                .map(|index| {
                    [
                        extremes[index % 10],
                        extremes[(index * 3) % 10],
                        extremes[(index * 7) % 10],
                    ]
                })
                .collect(),
        );
        // A planar cloud (z = x + y, exact) and random clouds across the
        // radix threshold, with every 13th point duplicated.
        cases.push(
            (0..5000)
                .map(|_| {
                    let x = (next(&mut state) % 4096) as f32;
                    let y = (next(&mut state) % 4096) as f32;
                    [x, y, x + y]
                })
                .collect(),
        );
        for count in [31, 4095, 4096, 70_000] {
            let mut cloud: Vec<[f32; 3]> = Vec::new();
            for index in 0..count {
                let point = if index % 13 == 12 {
                    cloud[index - 1]
                } else if index % 2 == 0 {
                    std::array::from_fn(|_| finite(&mut state))
                } else {
                    std::array::from_fn(|_| (next(&mut state) as f32 / 4e9 - 0.5) * 3.0)
                };
                cloud.push(point);
            }
            cases.push(cloud);
        }
        cases
    }

    /// The gathered reductions and frame scan give exactly the bits of the
    /// index-order reductions they replace.
    #[test]
    fn gathered_reductions_are_bit_identical_to_index_order() {
        for (case, points) in cases().iter().enumerate() {
            let mut order = (0..points.len()).collect::<Vec<_>>();
            sort_point_indices(points, &mut order);
            let sorted = order.iter().map(|&index| points[index]).collect::<Vec<_>>();
            let reductions = PointReductions {
                anchor: stable_anchor_gathered(&sorted),
                dimension: affine_analysis_gathered(&sorted).0,
                planar_normal: affine_analysis_gathered(&sorted).1,
                covariance: covariance_gathered(&sorted, stable_anchor_gathered(&sorted)),
                sorted_indices: order.clone(),
            };
            let order = &reductions.sorted_indices;
            assert_eq!(sorted.len(), order.len());
            for (point, &index) in sorted.iter().zip(order) {
                assert_eq!(point.map(f32::to_bits), points[index].map(f32::to_bits));
            }
            let anchor = stable_anchor(points, order);
            assert_eq!(
                reductions.anchor.map(f64::to_bits),
                anchor.map(f64::to_bits),
                "case {case}"
            );
            let (dimension, normal) = affine_analysis(points, order);
            assert_eq!(reductions.dimension, dimension, "case {case}");
            assert_eq!(
                reductions.planar_normal.map(|n| n.map(f64::to_bits)),
                normal.map(|n| n.map(f64::to_bits)),
                "case {case}"
            );
            assert_eq!(
                reductions.covariance.map(|row| row.map(f64::to_bits)),
                covariance(points, order, anchor).map(|row| row.map(f64::to_bits)),
                "case {case}"
            );
            let principal = principal_axes(reductions.covariance);
            let tilted = [
                [0.6, 0.8, 0.0],
                [-0.8, 0.6, 0.0],
                [0.0, 0.0, 1.0],
            ];
            for (axes, provenance) in [
                (identity_axes(), FrameProvenance::WorldAxes),
                (principal, FrameProvenance::PrincipalAxes),
                (tilted, FrameProvenance::PrincipalAxes),
            ] {
                let expected = evaluate_frame(
                    points,
                    order,
                    reductions.anchor,
                    axes,
                    reductions.dimension,
                    reductions.planar_normal,
                    provenance,
                );
                let actual = evaluate_frame_gathered(
                    points,
                    &sorted,
                    order,
                    reductions.anchor,
                    axes,
                    reductions.dimension,
                    reductions.planar_normal,
                    provenance,
                );
                assert_eq!(format!("{actual:?}"), format!("{expected:?}"), "case {case}");
            }
        }
    }

    /// Prepared and one-shot bounds on both sides of both gather thresholds
    /// equal the indexed reductions and frames bit for bit (signed zeros and
    /// duplicates included).
    #[test]
    fn gather_threshold_dispatch_is_bit_identical() {
        let mut state = 0x0b0b_1e55_9a7e_4e11;
        let mut counts = Vec::new();
        for threshold in [ONE_SHOT_GATHER_MINIMUM_POINTS, PREPARED_GATHER_MINIMUM_POINTS] {
            counts.extend([threshold - 1, threshold, threshold + 7]);
        }
        for count in counts {
            let mut points: Vec<[f32; 3]> = Vec::with_capacity(count);
            for index in 0..count {
                let point = if index % 11 == 10 {
                    points[index - 3]
                } else if index % 97 == 0 {
                    [0.0, -0.0, if index % 2 == 0 { 0.0 } else { -0.0 }]
                } else {
                    std::array::from_fn(|_| (next(&mut state) as f32 / 4e9 - 0.5) * 7.0)
                };
                points.push(point);
            }
            let (reductions, sorted) =
                prepare_reductions_gathered(&points, ONE_SHOT_GATHER_MINIMUM_POINTS).unwrap();
            assert_eq!(sorted.is_some(), count >= ONE_SHOT_GATHER_MINIMUM_POINTS);
            let order = &reductions.sorted_indices;
            let anchor = stable_anchor(&points, order);
            let (dimension, normal) = affine_analysis(&points, order);
            let expected = covariance(&points, order, anchor);
            assert_eq!(reductions.anchor.map(f64::to_bits), anchor.map(f64::to_bits));
            assert_eq!(reductions.dimension, dimension);
            assert_eq!(
                reductions.planar_normal.map(|n| n.map(f64::to_bits)),
                normal.map(|n| n.map(f64::to_bits))
            );
            assert_eq!(
                reductions.covariance.map(|row| row.map(f64::to_bits)),
                expected.map(|row| row.map(f64::to_bits))
            );
            let (owned, owned_sorted) =
                prepare_reductions_gathered(&points, PREPARED_GATHER_MINIMUM_POINTS).unwrap();
            assert_eq!(owned_sorted.is_some(), count >= PREPARED_GATHER_MINIMUM_POINTS);
            assert_eq!(owned.sorted_indices, reductions.sorted_indices);
            assert_eq!(owned.anchor.map(f64::to_bits), anchor.map(f64::to_bits));
            assert_eq!(owned.dimension, dimension);
            assert_eq!(
                owned.covariance.map(|row| row.map(f64::to_bits)),
                expected.map(|row| row.map(f64::to_bits))
            );
            let prepared = PreparedOrientedBounds::from_points(&points).unwrap();
            for method in [BoundsMethod::PrincipalAxes, BoundsMethod::AxisAligned] {
                let (axes, provenance) = match method {
                    BoundsMethod::AxisAligned => (identity_axes(), FrameProvenance::WorldAxes),
                    _ => (principal_axes(expected), FrameProvenance::PrincipalAxes),
                };
                let reference = format!(
                    "{:?}",
                    evaluate_frame(&points, order, anchor, axes, dimension, normal, provenance)
                );
                let one_shot = oriented_bounds(&points, method).unwrap();
                assert_eq!(format!("{one_shot:?}"), reference, "{count} {method:?}");
                let from_prepared = prepared.bounds(method).unwrap();
                assert_eq!(format!("{from_prepared:?}"), reference, "{count} {method:?}");
            }
        }
    }
}

#[cfg(test)]
mod lazy_aabb_tests {
    use super::*;

    // The unchanged eager evaluation is an oracle for the deferred calculation.
    fn eager(prepared: &PreparedOrientedBounds) -> OrientedBox {
        evaluate_frame(
            &prepared.points,
            &prepared.sorted_indices,
            prepared.anchor,
            identity_axes(),
            prepared.dimension,
            prepared.planar_normal,
            FrameProvenance::WorldAxes,
        )
    }

    #[test]
    fn pca_only_skips_world_axis_scan_and_lazy_outputs_match_eager() {
        let cases = [
            vec![],
            vec![[0.0, -0.0, 0.0], [-0.0, 0.0, -0.0]],
            vec![[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]],
            vec![[0.0, 0.0, 0.0], [2.0, 0.0, 2.0], [0.0, 1.0, 1.0]],
            vec![
                [0.0, -0.0, 0.0],
                [3.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
        ];
        for points in cases {
            for mut input in [points.clone(), points.into_iter().rev().collect()] {
                if let Some(first) = input.first().copied() {
                    input.push(first);
                }
                let prepared = PreparedOrientedBounds::from_points(&input).unwrap();
                let expected = eager(&prepared);
                assert!(prepared.axis_aligned.get().is_none());
                let pca = prepared.bounds(BoundsMethod::PrincipalAxes).unwrap();
                if !input.is_empty() {
                    assert!(prepared.axis_aligned.get().is_none());
                }
                let actual = prepared.bounds(BoundsMethod::AxisAligned).unwrap();
                assert_eq!(actual, expected);
                // Debug uses round-trippable finite floats and distinguishes signed
                // zeros, covering all nested witness/planar metric values as well.
                assert_eq!(format!("{actual:?}"), format!("{expected:?}"));
                assert!(prepared.axis_aligned.get().is_some());
                assert_eq!(
                    format!("{pca:?}"),
                    format!("{:?}", prepared.principal_axes())
                );
                prepared
                    .bounds(BoundsMethod::HullFacetFrames(FacetFrameOptions::default()))
                    .unwrap();
                assert_eq!(
                    format!("{:?}", prepared.axis_aligned()),
                    format!("{expected:?}")
                );
                let hull_first = PreparedOrientedBounds::from_points(&input).unwrap();
                assert!(hull_first.axis_aligned.get().is_none());
                hull_first
                    .bounds(BoundsMethod::HullFacetFrames(FacetFrameOptions::default()))
                    .unwrap();
                assert_eq!(
                    format!("{:?}", hull_first.axis_aligned()),
                    format!("{expected:?}")
                );
                assert_eq!(
                    format!("{pca:?}"),
                    format!("{:?}", hull_first.principal_axes())
                );
            }
        }
    }

    #[test]
    fn simultaneous_first_world_axis_requests_match_eager() {
        let prepared = PreparedOrientedBounds::from_points(&[
            [-2.0, 1.0, 0.0],
            [3.0, -1.0, -0.0],
            [0.0, 2.0, 4.0],
            [0.0, 0.0, -3.0],
        ])
        .unwrap();
        let expected = format!("{:?}", eager(&prepared));
        assert!(prepared.axis_aligned.get().is_none());
        let barrier = std::sync::Barrier::new(8);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                let prepared = &prepared;
                let expected = &expected;
                let barrier = &barrier;
                scope.spawn(move || {
                    barrier.wait();
                    assert_eq!(&format!("{:?}", prepared.axis_aligned()), expected);
                });
            }
        });
    }
}

#[cfg(feature = "gpu-core")]
include!("oriented_bounds_resident_geometry.rs");
