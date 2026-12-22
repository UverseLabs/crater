//! Deterministic proper-rigid point and mesh registration.
//!
//! ICP correspondence search projects transformed source samples onto a
//! globally certified f64 triangle accelerator, then solves the resulting
//! point pairs with Horn's quaternion method. [`PreparedRegistrationSurface`]
//! reuses that accelerator across calls and is the intended path for moving
//! scans or game-engine assets. The [`MeshQuery`] entry points remain
//! compatibility conveniences, but prepare the f64 accelerator once per call.
//! No operation requires, repairs, or infers manifold topology: open sheets,
//! non-manifold triangle soups, and disconnected targets retain their supplied
//! geometry.

use std::fmt;

use glam::{Mat3, Mat4, Quat, Vec3};
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
use rayon::prelude::*;
use thiserror::Error;

use crate::exact_closest_tree::{ClosestCandidate, ExactTriangleTree};
use crate::{Mesh, MeshQuery};

const MINIMUM_RIGID_CORRESPONDENCES: usize = 3;
const MAXIMUM_ICP_ITERATIONS: usize = 100_000;
const RIGID_VALIDATION_TOLERANCE: f64 = 64.0 * f32::EPSILON as f64;
const SYMMETRIC_EIGENSOLVE_SWEEPS: usize = 64;
const SYMMETRIC_EIGENSOLVE_TOLERANCE: f64 = 128.0 * f64::EPSILON;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const PARALLEL_CORRESPONDENCE_THRESHOLD: usize = 128;
/// Points from which point validation runs on the pool threads.
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const PARALLEL_VALIDATION_POINTS: usize = 1 << 16;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const PARALLEL_RIGID_FIT_THRESHOLD: usize = 8_192;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const PARALLEL_RIGID_FIT_BLOCK_SIZE: usize = 512;
const NO_SURFACE_NODE: u32 = u32::MAX;

/// Identifies an input set in a registration error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegistrationPointSet {
    Source,
    Target,
}

impl fmt::Display for RegistrationPointSet {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Source => formatter.write_str("source"),
            Self::Target => formatter.write_str("target"),
        }
    }
}

/// Errors that make a deterministic proper-rigid solution undefined.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum RegistrationError {
    #[error("{set} point {index} is not finite")]
    NonFinitePoint {
        set: RegistrationPointSet,
        index: usize,
    },
    #[error("source has {source_count} points but target has {target_count}")]
    MismatchedPointCount {
        source_count: usize,
        target_count: usize,
    },
    #[error("there are {points} point pairs but {weights} weights")]
    MismatchedWeightCount { points: usize, weights: usize },
    #[error("weight {index} must be finite and non-negative")]
    InvalidWeight { index: usize },
    #[error("registration needs at least {required} usable correspondences, but found {found}")]
    InsufficientCorrespondences { required: usize, found: usize },
    #[error("source constraints are coincident or collinear")]
    DegenerateSourceConstraints,
    #[error("target constraints are coincident or collinear")]
    DegenerateTargetConstraints,
    #[error("the weighted point-pair cross covariance is rank deficient")]
    DegenerateCrossCovariance,
    #[error("the best unconstrained orthogonal fit is reflected")]
    ReflectedCorrespondences,
    #[error("reflection evidence exists but is below the requested rank tolerance")]
    IndeterminateReflectionConstraints,
    #[error("the initial transform contains a reflection")]
    ReflectedInitialTransform,
    #[error("the initial transform must be finite, affine, and proper rigid")]
    NonRigidInitialTransform,
    #[error("the solved rigid transform is not finite or representable as f32")]
    UnrepresentableTransform,
    #[error("source point {index} became non-finite in iteration {iteration}")]
    NonFiniteTransformedPoint { index: usize, iteration: usize },
    #[error("the target surface contains no triangles")]
    EmptyTargetSurface,
    #[error("target has {count} triangles, exceeding the u32 query ID limit")]
    TargetTriangleCountOverflow { count: usize },
    #[error("registration allocation failed while reserving {context}")]
    AllocationFailed { context: &'static str },
    #[error("the deterministic symmetric eigensolve did not converge")]
    EigenSolveFailed,
    #[error("invalid registration option: {0}")]
    InvalidOptions(&'static str),
    #[error("iteration {iteration} retained no usable target correspondences")]
    NoUsableCorrespondences { iteration: usize },
    #[error("registration resource limit {resource} is {limit}, but {required} is required")]
    ResourceLimitExceeded {
        resource: &'static str,
        limit: usize,
        required: usize,
    },
    #[error("the target does not provide usable normals under the selected normal policy")]
    MissingTargetNormals,
    #[error("the point-to-plane normal equations are rank deficient")]
    DegeneratePointToPlaneConstraints,
    #[error("the point-to-plane update exceeds the configured trust region")]
    PointToPlaneUpdateOutsideTrustRegion,
}

pub type RegistrationResult<T> = std::result::Result<T, RegistrationError>;

/// How a point-pair solver handles evidence that a reflection fits best.
///
/// Both modes always return a proper rotation (`determinant = +1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReflectionHandling {
    /// Fail instead of silently substituting a rotation for reflected data or
    /// for significant negative-determinant evidence below the rank tolerance.
    #[default]
    Reject,
    /// Return the closest proper rotation and expose reflected or indeterminate
    /// evidence in reports.
    ClosestProperRotation,
}

/// Controls the deterministic weighted point-pair rigid solve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigidFitOptions {
    pub reflection_handling: ReflectionHandling,
    /// Minimum weighted scatter/covariance eigenvalue ratio used to distinguish
    /// supported dimensions from numerically rank-deficient ones.
    pub degeneracy_tolerance: f64,
}

impl Default for RigidFitOptions {
    fn default() -> Self {
        Self {
            reflection_handling: ReflectionHandling::Reject,
            degeneracy_tolerance: 1.0e-10,
        }
    }
}

/// Result of fitting corresponding point pairs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigidFit {
    pub transform: Mat4,
    pub root_mean_square_error: f64,
    pub maximum_error: f64,
    pub correspondence_count: usize,
    /// True when a full-dimensional unconstrained orthogonal fit would reflect.
    pub reflection_candidate: bool,
    /// True when a negative determinant is numerically meaningful but the
    /// smallest covariance mode is below `degeneracy_tolerance`.
    pub reflection_indeterminate: bool,
}

/// Robust weight applied after distance rejection and deterministic trimming.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum RobustKernel {
    #[default]
    None,
    Huber {
        delta: f64,
    },
    Cauchy {
        scale: f64,
    },
    Tukey {
        cutoff: f64,
    },
}

impl RobustKernel {
    pub(crate) fn validate(self) -> RegistrationResult<()> {
        let parameter = match self {
            Self::None => return Ok(()),
            Self::Huber { delta } => delta,
            Self::Cauchy { scale } => scale,
            Self::Tukey { cutoff } => cutoff,
        };
        if !parameter.is_finite() || parameter <= 0.0 {
            return Err(RegistrationError::InvalidOptions(
                "robust-kernel scale must be finite and positive",
            ));
        }
        Ok(())
    }

    pub(crate) fn weight(self, distance: f64) -> f64 {
        match self {
            Self::None => 1.0,
            Self::Huber { delta } if distance > delta => delta / distance,
            Self::Huber { .. } => 1.0,
            Self::Cauchy { scale } => {
                let ratio = distance / scale;
                1.0 / ratio.mul_add(ratio, 1.0)
            }
            Self::Tukey { cutoff } if distance < cutoff => {
                let ratio = distance / cutoff;
                let residual = 1.0 - ratio * ratio;
                residual * residual
            }
            Self::Tukey { .. } => 0.0,
        }
    }
}

/// Deterministic point-to-surface ICP controls.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigidIcpOptions {
    /// Maps source-local points into target space before the first iteration.
    /// The linear part must be proper rigid within f32 roundoff and is
    /// canonicalized through a normalized quaternion before use.
    pub initial_transform: Mat4,
    /// Hard-capped at 100,000 to keep report storage and runtime bounded.
    pub maximum_iterations: usize,
    pub minimum_correspondences: usize,
    /// Evenly subsample this many source points. `None` uses all points.
    pub maximum_samples: Option<usize>,
    /// Reject correspondences farther than this target-space distance.
    pub maximum_correspondence_distance: f64,
    /// Fraction of distance-sorted candidates retained in `(0, 1]`.
    pub trim_fraction: f32,
    pub robust_kernel: RobustKernel,
    pub translation_tolerance: f64,
    pub rotation_tolerance_radians: f64,
    /// Absolute robust-weighted RMS target for `ConvergedError`. This is not a
    /// tolerance on the change between two different correspondence sets.
    pub root_mean_square_tolerance: f64,
    pub reflection_handling: ReflectionHandling,
    pub degeneracy_tolerance: f64,
}

impl Default for RigidIcpOptions {
    fn default() -> Self {
        Self {
            initial_transform: Mat4::IDENTITY,
            maximum_iterations: 50,
            minimum_correspondences: MINIMUM_RIGID_CORRESPONDENCES,
            maximum_samples: Some(4_096),
            maximum_correspondence_distance: f64::INFINITY,
            trim_fraction: 0.9,
            robust_kernel: RobustKernel::Huber { delta: 0.05 },
            translation_tolerance: 1.0e-5,
            rotation_tolerance_radians: 1.0e-5,
            root_mean_square_tolerance: 1.0e-7,
            reflection_handling: ReflectionHandling::Reject,
            degeneracy_tolerance: 1.0e-10,
        }
    }
}

impl RigidIcpOptions {
    pub(crate) fn validate(mut self) -> RegistrationResult<Self> {
        self.initial_transform = validate_initial_transform(self.initial_transform)?;
        if self.maximum_iterations == 0 {
            return Err(RegistrationError::InvalidOptions(
                "maximum_iterations must be nonzero",
            ));
        }
        if self.maximum_iterations > MAXIMUM_ICP_ITERATIONS {
            return Err(RegistrationError::InvalidOptions(
                "maximum_iterations exceeds the deterministic safety limit",
            ));
        }
        if self.minimum_correspondences < MINIMUM_RIGID_CORRESPONDENCES {
            return Err(RegistrationError::InvalidOptions(
                "minimum_correspondences must be at least three",
            ));
        }
        if self
            .maximum_samples
            .is_some_and(|count| count < self.minimum_correspondences)
        {
            return Err(RegistrationError::InvalidOptions(
                "maximum_samples is below minimum_correspondences",
            ));
        }
        if !self.trim_fraction.is_finite() || self.trim_fraction <= 0.0 || self.trim_fraction > 1.0
        {
            return Err(RegistrationError::InvalidOptions(
                "trim_fraction must be finite and in (0, 1]",
            ));
        }
        if self.maximum_correspondence_distance.is_nan()
            || self.maximum_correspondence_distance <= 0.0
        {
            return Err(RegistrationError::InvalidOptions(
                "maximum_correspondence_distance must be positive",
            ));
        }
        if !self.translation_tolerance.is_finite() || self.translation_tolerance < 0.0 {
            return Err(RegistrationError::InvalidOptions(
                "translation_tolerance must be finite and non-negative",
            ));
        }
        if !self.rotation_tolerance_radians.is_finite() || self.rotation_tolerance_radians < 0.0 {
            return Err(RegistrationError::InvalidOptions(
                "rotation_tolerance_radians must be finite and non-negative",
            ));
        }
        if !self.root_mean_square_tolerance.is_finite() || self.root_mean_square_tolerance < 0.0 {
            return Err(RegistrationError::InvalidOptions(
                "root_mean_square_tolerance must be finite and non-negative",
            ));
        }
        validate_degeneracy_tolerance(self.degeneracy_tolerance)?;
        self.robust_kernel.validate()?;
        Ok(self)
    }
}

/// Why an ICP run stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IcpTermination {
    /// Both translation and rotation updates met their configured tolerances.
    ConvergedStep,
    /// The updated fixed-pair robust RMS met `root_mean_square_tolerance`.
    ConvergedError,
    MaximumIterations,
}

/// Auditable metrics for one ICP update.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IcpIteration {
    pub iteration: usize,
    /// Samples that passed the maximum-distance gate before trimming.
    pub distance_candidates: usize,
    /// Pairs retained by trimming, including zero robust weights.
    pub retained_correspondences: usize,
    pub rejected_by_distance: usize,
    pub rejected_by_trimming: usize,
    pub zero_weight_correspondences: usize,
    pub positive_weight_correspondences: usize,
    /// Robust-weighted RMS over retained positive-weight correspondences before
    /// the rigid update.
    pub root_mean_square_error_before: f64,
    /// RMS against the same fixed targets and weights after the rigid update.
    /// The target surface is queried again for final report metrics.
    pub root_mean_square_error_after: f64,
    pub translation_step: f64,
    pub rotation_step_radians: f64,
    pub reflection_candidate: bool,
    pub reflection_indeterminate: bool,
}

/// Why one sampled source point was or was not used by the final rigid solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IcpCorrespondenceStatus {
    /// The closest surface point exceeded the configured distance cutoff.
    RejectedByDistance,
    /// The pair passed the distance cutoff but fell outside the retained
    /// distance-sorted trim fraction.
    RejectedByTrimming,
    /// The pair survived distance rejection and trimming, but its robust
    /// kernel evaluated to zero so it did not influence the rigid fit.
    RetainedZeroWeight,
    /// The pair survived rejection and contributed positive weight to the
    /// rigid fit.
    RetainedPositiveWeight,
}

/// Reproducible final source-to-surface correspondence provenance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IcpCorrespondenceProvenance {
    /// Index in the caller's complete source slice, not in the sampled subset.
    pub source_index: usize,
    /// Stable triangle ID from the target mesh supplied to [`MeshQuery`].
    pub target_triangle: u32,
    /// Barycentric coordinates on `target_triangle`.
    pub target_barycentric: Vec3,
    /// Barycentric coordinates used by the certified f64 narrow phase. The
    /// f32 value above is retained for direct rendering/attribute APIs.
    pub target_barycentric_f64: [f64; 3],
    /// Closest target-space position rounded to the public f32 geometry type.
    pub target_position: Vec3,
    /// Closest target-space position used for distance rejection, trimming,
    /// robust weights, and report metrics. Target vertices are stored f32, but
    /// their affine closest point is evaluated without first rounding to f32.
    pub target_position_f64: [f64; 3],
    /// Target-space source-to-closest-point distance recomputed in f64.
    pub distance: f64,
    /// Kernel value evaluated from `distance`. For either rejected status this
    /// is diagnostic only and was not applied to the fit; retained zero-weight
    /// entries expose the exact reason they did not influence the solve.
    pub robust_weight: f64,
    pub status: IcpCorrespondenceStatus,
}

/// Final quality and convergence report for a rigid ICP run.
#[derive(Clone, Debug, PartialEq)]
pub struct RigidIcpReport {
    pub termination: IcpTermination,
    pub iterations: Vec<IcpIteration>,
    pub source_point_count: usize,
    pub sampled_point_count: usize,
    /// Final retained correspondences, including zero robust weights.
    pub final_correspondence_count: usize,
    pub final_positive_weight_correspondence_count: usize,
    pub final_zero_weight_correspondence_count: usize,
    pub final_rejected_by_distance: usize,
    pub final_rejected_by_trimming: usize,
    /// First iteration's robust-weighted RMS after distance and trim rejection.
    pub initial_root_mean_square_error: f64,
    /// Robust-weighted RMS over final retained positive-weight pairs.
    pub final_root_mean_square_error: f64,
    /// Unweighted median over all final retained pairs, including zero weights.
    pub final_median_error: f64,
    /// Unweighted maximum over all final retained pairs, including zero
    /// weights. Trimmed and distance-rejected pairs remain available in
    /// `final_correspondences` but do not contribute to this value.
    pub final_maximum_error: f64,
    pub reflection_candidate_observed: bool,
    pub reflection_indeterminate_observed: bool,
    /// One entry per sampled source point, ordered by source index.
    pub final_correspondences: Vec<IcpCorrespondenceProvenance>,
}

impl RigidIcpReport {
    pub fn converged(&self) -> bool {
        self.termination != IcpTermination::MaximumIterations
    }
}

/// Proper-rigid source-to-target transform plus convergence evidence.
#[derive(Clone, Debug, PartialEq)]
pub struct RigidIcpResult {
    pub transform: Mat4,
    pub report: RigidIcpReport,
}

/// Hard bounds shared by registration modes whose scratch storage scales with
/// point or correspondence counts. Limits are checked before sized
/// allocations, making the APIs suitable for untrusted game-engine assets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegistrationModeResourceLimits {
    pub maximum_source_points: usize,
    pub maximum_target_points: usize,
    pub maximum_samples: usize,
    pub maximum_neighbors: usize,
    pub maximum_report_correspondences: usize,
    pub maximum_workspace_bytes: usize,
}

impl Default for RegistrationModeResourceLimits {
    fn default() -> Self {
        Self {
            maximum_source_points: 16_777_216,
            maximum_target_points: 16_777_216,
            maximum_samples: 1_048_576,
            maximum_neighbors: 64,
            maximum_report_correspondences: 1_048_576,
            maximum_workspace_bytes: 2 * 1024 * 1024 * 1024,
        }
    }
}

/// Selects the normal field used by point-to-plane ICP.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PointToPlaneNormalPolicy {
    /// Interpolate supplied vertex normals and reject targets without them.
    RequireVertexNormals,
    /// Use each triangle's finite nonzero geometric normal.
    GeometricFaces,
    /// Prefer interpolated vertex normals and fall back to geometric normals.
    #[default]
    PreferVertexNormals,
}

/// The linear system point-to-plane ICP solves for each update. The versions
/// are separate, stable definitions: a result is reproducible bit for bit
/// only together with the version that produced it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PointToPlaneSolve {
    /// Version 1, the default and the definition every earlier release used.
    /// Rows (p x n, n) about the world origin, with the rank test, the
    /// Levenberg damping and the pivot floor relative to the largest entry
    /// of that system. Far from the origin p x n is nearly a multiple of n,
    /// so a well-posed fit can be rejected as rank deficient, and the
    /// rotation and translation blocks scale differently with the
    /// coordinate unit.
    #[default]
    V1WorldOrigin,
    /// Version 2. Rows ((p - c) x n, n) about the robust-weighted mean c of
    /// the retained source points, each column scaled by the power of two
    /// 2^k with 4^k <= A'_jj < 4^(k+1); the rank test, the damping and the
    /// pivot floor apply to that scaled system, and the solution is mapped
    /// back exactly. The update rotates about c: x = R (p - c) + c + t',
    /// so the second-order error of the linearized rotation grows with the
    /// object's size, not with its distance from the origin (version 1
    /// rotates about the world origin). Neither the solved system nor the
    /// step depends on where the data sits or on the coordinate unit: a
    /// problem translated far from the origin converges like the same
    /// problem near it (up to the f32 rounding of its input), and a problem
    /// scaled by a power of two (tolerances and kernel scales with it) gives
    /// the scaled result bit for bit. Near the origin both versions converge
    /// to the same pose; their steps differ in second order (the centre of
    /// the rotation), so iteration records are not interchangeable.
    V2CentredRows,
}

/// Controls deterministic, prepared-target point-to-plane ICP.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointToPlaneIcpOptions {
    pub rigid: RigidIcpOptions,
    pub normal_policy: PointToPlaneNormalPolicy,
    /// The solve definition; [`PointToPlaneSolve::V1WorldOrigin`] unless
    /// chosen.
    pub solve: PointToPlaneSolve,
    /// Non-negative Levenberg damping relative to the normal-equation scale.
    ///
    /// The normal equations, their damping and the rank test below use the
    /// rows (p × n / u, n), where u is 1 while the target's largest
    /// |coordinate| lies in [2^-8, 2^8) and otherwise the power of two at or
    /// below it, so a mesh in micrometres or kilometres is solved like the
    /// same mesh in metres.
    pub damping: f64,
    /// Reject an update whose linearized rotation exceeds this angle.
    pub maximum_rotation_step_radians: f64,
    /// Reject an update whose translation exceeds this distance.
    pub maximum_translation_step: f64,
    /// Smallest accepted pivot relative to the largest equation entry.
    pub rank_tolerance: f64,
    /// Uses deterministic ordered Rayon batches above the production
    /// correspondence threshold. Disable for same-binary CPU A/B tests.
    pub parallel_correspondence_search: bool,
    pub resource_limits: RegistrationModeResourceLimits,
}

impl Default for PointToPlaneIcpOptions {
    fn default() -> Self {
        Self {
            rigid: RigidIcpOptions::default(),
            normal_policy: PointToPlaneNormalPolicy::default(),
            solve: PointToPlaneSolve::default(),
            damping: 1.0e-10,
            maximum_rotation_step_radians: 0.5,
            maximum_translation_step: f64::INFINITY,
            rank_tolerance: 1.0e-12,
            parallel_correspondence_search: true,
            resource_limits: RegistrationModeResourceLimits::default(),
        }
    }
}

impl PointToPlaneIcpOptions {
    pub(crate) fn validate(mut self) -> RegistrationResult<Self> {
        self.rigid = self.rigid.validate()?;
        if !self.damping.is_finite() || self.damping < 0.0 {
            return Err(RegistrationError::InvalidOptions(
                "point-to-plane damping must be finite and non-negative",
            ));
        }
        if !self.maximum_rotation_step_radians.is_finite()
            || self.maximum_rotation_step_radians <= 0.0
        {
            return Err(RegistrationError::InvalidOptions(
                "maximum_rotation_step_radians must be finite and positive",
            ));
        }
        if self.maximum_translation_step.is_nan() || self.maximum_translation_step <= 0.0 {
            return Err(RegistrationError::InvalidOptions(
                "maximum_translation_step must be positive",
            ));
        }
        if !self.rank_tolerance.is_finite() || self.rank_tolerance <= 0.0 {
            return Err(RegistrationError::InvalidOptions(
                "point-to-plane rank_tolerance must be finite and positive",
            ));
        }
        validate_mode_limits(self.resource_limits)?;
        Ok(self)
    }
}

/// Final point-to-plane correspondence evidence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointToPlaneCorrespondence {
    pub surface: IcpCorrespondenceProvenance,
    pub target_normal: Vec3,
    pub signed_plane_distance: f64,
}

/// Auditable point-to-plane result. `iterations` uses the same counters as
/// point-to-point ICP, while RMS fields contain absolute normal residuals.
#[derive(Clone, Debug, PartialEq)]
pub struct PointToPlaneIcpResult {
    pub transform: Mat4,
    pub termination: IcpTermination,
    pub iterations: Vec<IcpIteration>,
    pub source_point_count: usize,
    pub sampled_point_count: usize,
    pub final_root_mean_square_plane_error: f64,
    pub final_correspondences: Vec<PointToPlaneCorrespondence>,
}

/// Reusable exact target acceleration for rigid registration.
///
/// Construction validates the target triangle count before creating any
/// u32 triangle or node IDs and uses fallible reservations for every
/// target-sized allocation. Bounds conservatively enclose the exact f64
/// interpretation of stored f32 vertices, so traversal cannot prune a closer
/// triangle because an f32 closest-point query chose another facet.
///
/// This accelerator is independent of topology: duplicate, degenerate, open,
/// disconnected, and non-manifold triangles remain separate candidates.
#[derive(Debug)]
pub struct PreparedRegistrationSurface {
    /// Compact exact closest-triangle hierarchy (source `f32` corners in
    /// hierarchy order, `f32` boxes); projections are this module's `f64`.
    tree: ExactTriangleTree,
    vertex_normals: Option<Vec<Option<[f64; 3]>>>,
    normal_triangle_vertices: Option<Vec<[u32; 3]>>,
    /// [`point_to_plane_length_unit`] of the target.
    length_unit: f64,
}

/// The power of two by which point-to-plane ICP divides its rotation
/// columns (p × n, a length) so that the normal equations, their rank test
/// and their damping see the same numbers at every scale: 1 while the
/// largest |coordinate| of the target's triangles lies in [2^-8, 2^8), so
/// the solve is unchanged there, and otherwise 2^⌊log2 max|coordinate|⌋
/// (exponent clamped to ±120). Scaling a problem by a power of two scales
/// this unit by the same factor, so the rescaled solve is then the same
/// solve on the same numbers. The CPU and GPU paths both take it from the
/// target mesh.
pub(crate) fn point_to_plane_length_unit(target: &Mesh) -> f64 {
    let vertices = target.vertices();
    let largest = target
        .triangles()
        .iter()
        .flatten()
        .map(|&vertex| {
            vertices[vertex as usize]
                .into_iter()
                .fold(0.0_f32, |largest, value| largest.max(value.abs()))
        })
        .fold(0.0_f32, f32::max);
    length_unit_for(f64::from(largest))
}

pub(crate) fn length_unit_for(largest: f64) -> f64 {
    if !(largest.is_finite() && largest > 0.0) {
        return 1.0;
    }
    // `largest` is a widened f32, so it is a normal f64 and its biased
    // exponent field is ⌊log2⌋ + 1023.
    let exponent = ((largest.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    if (-8..8).contains(&exponent) {
        1.0
    } else {
        2.0_f64.powi(exponent.clamp(-120, 120))
    }
}

impl PreparedRegistrationSurface {
    /// Builds a reusable, globally certified f64 closest-triangle tree.
    pub fn new(target: &Mesh) -> RegistrationResult<Self> {
        validate_target_mesh(target)?;
        let length_unit = point_to_plane_length_unit(target);
        let triangle_count = target.triangle_count();
        let vertex_normals = target
            .attributes()
            .normals
            .as_ref()
            .map(|normals| {
                let mut prepared =
                    try_vec_with_capacity(normals.len(), "prepared registration vertex normals")?;
                prepared.extend(
                    normals
                        .iter()
                        .map(|normal| normalized3(vec3_to_f64(Vec3::from(*normal)))),
                );
                Ok(prepared)
            })
            .transpose()?;
        let normal_triangle_vertices = if vertex_normals.is_some() {
            let mut indices = try_vec_with_capacity(
                triangle_count,
                "prepared registration normal triangle indices",
            )?;
            indices.extend_from_slice(target.triangles());
            Some(indices)
        } else {
            None
        };
        if u32::try_from(triangle_count).is_err() {
            return Err(RegistrationError::TargetTriangleCountOverflow {
                count: triangle_count,
            });
        }
        let tree = ExactTriangleTree::new(target.vertices(), target.triangles())
            .map_err(|error| RegistrationError::AllocationFailed { context: error.buffer })?;
        Ok(Self {
            tree,
            vertex_normals,
            normal_triangle_vertices,
            length_unit,
        })
    }

    /// Builds from the immutable mesh retained by a generic [`MeshQuery`].
    /// Registration validates the mesh before reading or relying on query BVH
    /// IDs; the generic query's f32 BVH is not used by exact ICP projection.
    pub fn from_mesh_query(target: &MeshQuery) -> RegistrationResult<Self> {
        Self::new(target.mesh())
    }

    pub fn triangle_count(&self) -> usize {
        self.tree.triangle_count()
    }

    /// Heap bytes owned by the f64 triangle tree.
    pub fn acceleration_byte_size(&self) -> usize {
        (self.tree.byte_size() as usize)
            .saturating_add(self.vertex_normals.as_ref().map_or(0, |normals| {
                normals
                    .capacity()
                    .saturating_mul(std::mem::size_of::<Option<[f64; 3]>>())
            }))
            .saturating_add(
                self.normal_triangle_vertices
                    .as_ref()
                    .map_or(0, |triangles| {
                        triangles
                            .capacity()
                            .saturating_mul(std::mem::size_of::<[u32; 3]>())
                    }),
            )
    }

    pub(crate) fn closest(&self, point: [f64; 3]) -> RegistrationProjectionF64 {
        self.closest_seeded(point, u32::MAX)
    }

    /// [`Self::closest`] seeded by an earlier projection's `slot` (or
    /// `u32::MAX`). The seed never changes the result: the search still
    /// selects the first projection in (distance, triangle) order.
    #[inline]
    pub(crate) fn closest_seeded(&self, point: [f64; 3], seed: u32) -> RegistrationProjectionF64 {
        let (mut projection, slot) = self
            .tree
            .closest(point, seed, true, |triangle, [a, b, c]| {
                project_registration_triangle(point, triangle, a, b, c)
            })
            .expect("a prepared registration surface has at least one triangle");
        projection.slot = slot;
        projection
    }

    /// Every sample transformed to world space and, unless that is not
    /// finite, its closest projection (seeded by its entry of `seeds`, the
    /// slots of the previous iteration or `u32::MAX`, which is updated) and,
    /// with a normal policy, the projection's normal. In parallel, one pass
    /// transforms, searches and takes the normal of every sample. The first
    /// sample whose transformed point is not finite is an error. Seeds and
    /// threads never change a result.
    fn project_samples(
        &self,
        source_points: &[Vec3],
        sample_indices: &[usize],
        transform: Mat4,
        iteration: usize,
        seeds: &mut [u32],
        parallel: bool,
        normal_policy: Option<PointToPlaneNormalPolicy>,
    ) -> RegistrationResult<Vec<SampleProjection>> {
        debug_assert_eq!(sample_indices.len(), seeds.len());
        let count = sample_indices.len();
        let mut samples = try_vec_with_capacity(count, "transformed sample projections")?;
        samples.resize(count, SampleProjection::default());
        let world = |sample: usize| transform_point_f64(transform, source_points[sample_indices[sample]]);
        let finite = |point: &[f64; 3]| point.iter().all(|value| value.is_finite());
        let project = |point: [f64; 3], seed: u32| {
            let projection = self.closest_seeded(point, seed);
            let normal = normal_policy.and_then(|policy| self.projection_normal(projection, policy));
            (projection, normal)
        };
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if parallel {
            let seeds_read: &[u32] = seeds;
            samples.par_iter_mut().enumerate().for_each(|(sample, entry)| {
                entry.world = world(sample);
                if finite(&entry.world) {
                    (entry.projection, entry.normal) = project(entry.world, seeds_read[sample]);
                }
            });
            if let Some(sample) = samples.iter().position(|entry| !finite(&entry.world)) {
                return Err(RegistrationError::NonFiniteTransformedPoint {
                    index: sample_indices[sample],
                    iteration,
                });
            }
            for (seed, entry) in seeds.iter_mut().zip(&samples) {
                *seed = entry.projection.slot;
            }
            return Ok(samples);
        }
        #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
        let _ = parallel;
        for (sample, entry) in samples.iter_mut().enumerate() {
            entry.world = world(sample);
            if !finite(&entry.world) {
                return Err(RegistrationError::NonFiniteTransformedPoint {
                    index: sample_indices[sample],
                    iteration,
                });
            }
        }
        for (entry, seed) in samples.iter_mut().zip(seeds.iter_mut()) {
            (entry.projection, entry.normal) = project(entry.world, *seed);
            *seed = entry.projection.slot;
        }
        Ok(samples)
    }

    fn projection_normal(
        &self,
        projection: RegistrationProjectionF64,
        policy: PointToPlaneNormalPolicy,
    ) -> Option<[f64; 3]> {
        let interpolated = self.vertex_normals.as_ref().and_then(|normals| {
            let triangle_vertices =
                self.normal_triangle_vertices.as_ref()?[projection.triangle as usize];
            let values = triangle_vertices.map(|index| normals[index as usize]);
            values
                .iter()
                .all(Option::is_some)
                .then(|| values.map(Option::unwrap))
                .and_then(|normals| {
                    normalized3(std::array::from_fn(|axis| {
                        normals[0][axis] * projection.barycentric[0]
                            + normals[1][axis] * projection.barycentric[1]
                            + normals[2][axis] * projection.barycentric[2]
                    }))
                })
        });
        let geometric = || {
            let [a, b, c] = self.tree.slot_corners(projection.slot);
            normalized3(cross3(subtract3(b, a), subtract3(c, a)))
        };
        match policy {
            PointToPlaneNormalPolicy::RequireVertexNormals => interpolated,
            PointToPlaneNormalPolicy::GeometricFaces => geometric(),
            PointToPlaneNormalPolicy::PreferVertexNormals => interpolated.or_else(geometric),
        }
    }

}

fn project_registration_triangle(
    point: [f64; 3],
    triangle: u32,
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> RegistrationProjectionF64 {
    let barycentric = closest_triangle_barycentric_f64(point, a, b, c);
    let position = std::array::from_fn(|axis| {
        a[axis] * barycentric[0] + b[axis] * barycentric[1] + c[axis] * barycentric[2]
    });
    let distance_squared = squared_distance_f64(point, position);
    RegistrationProjectionF64 {
        triangle,
        slot: u32::MAX,
        barycentric,
        position,
        distance_squared,
        // At least the order's key: 1 + 2^-50 is exact and the product's
        // rounding cannot undo it; 1e-300 covers underflow.
        distance_squared_upper: distance_squared * (1.0 + 1.0 / 1_125_899_906_842_624.0)
            + 1.0e-300,
    }
}

impl ClosestCandidate for RegistrationProjectionF64 {
    #[inline(always)]
    fn distance_squared_upper(&self) -> f64 {
        self.distance_squared_upper
    }

    #[inline(always)]
    fn precedes(&self, other: &Self) -> bool {
        projection_precedes(*self, *other)
    }
}

/// A sample of one correspondence search: its transformed point, the
/// point's closest projection and (point-to-plane) the projection's normal.
#[derive(Clone, Copy, Debug)]
struct SampleProjection {
    world: [f64; 3],
    projection: RegistrationProjectionF64,
    normal: Option<[f64; 3]>,
}

impl Default for SampleProjection {
    fn default() -> Self {
        Self {
            world: [0.0; 3],
            projection: RegistrationProjectionF64 {
                triangle: u32::MAX,
                slot: u32::MAX,
                barycentric: [0.0; 3],
                position: [0.0; 3],
                distance_squared: f64::INFINITY,
                distance_squared_upper: f64::INFINITY,
            },
            normal: None,
        }
    }
}

const REGISTRATION_POINT_LEAF_SIZE: usize = 16;

/// Reusable deterministic f64 kd-tree for point-cloud registration and
/// distance metrics. Stable input IDs are retained through tree partitioning.
#[derive(Debug)]
pub struct PreparedRegistrationPointCloud {
    points: Vec<[f64; 3]>,
    point_order: Vec<u32>,
    nodes: Vec<RegistrationPointNodeF64>,
    root: u32,
}

impl PreparedRegistrationPointCloud {
    pub fn new(points: &[Vec3]) -> RegistrationResult<Self> {
        Self::new_with_limits(points, RegistrationModeResourceLimits::default())
    }

    pub fn new_with_limits(
        points: &[Vec3],
        limits: RegistrationModeResourceLimits,
    ) -> RegistrationResult<Self> {
        validate_mode_limits(limits)?;
        validate_count_limit("target points", points.len(), limits.maximum_target_points)?;
        if points.is_empty() {
            return Err(RegistrationError::InsufficientCorrespondences {
                required: 1,
                found: 0,
            });
        }
        if points.len() > u32::MAX as usize {
            return Err(RegistrationError::ResourceLimitExceeded {
                resource: "u32 target point IDs",
                limit: u32::MAX as usize,
                required: points.len(),
            });
        }
        validate_points(points, RegistrationPointSet::Target)?;
        let leaf_count = points.len().div_ceil(REGISTRATION_POINT_LEAF_SIZE);
        let node_capacity = leaf_count
            .checked_mul(2)
            .and_then(|count| count.checked_sub(1))
            .ok_or(RegistrationError::AllocationFailed {
                context: "prepared point-cloud nodes",
            })?;
        let workspace = checked_sum_bytes(&[
            checked_bytes::<[f64; 3]>(points.len())?,
            checked_bytes::<u32>(points.len())?,
            checked_bytes::<RegistrationPointNodeF64>(node_capacity)?,
        ])?;
        validate_count_limit(
            "point-cloud workspace bytes",
            workspace,
            limits.maximum_workspace_bytes,
        )?;

        let mut prepared = try_vec_with_capacity(points.len(), "prepared point-cloud points")?;
        prepared.extend(points.iter().copied().map(vec3_to_f64));
        let mut point_order = try_vec_with_capacity(points.len(), "prepared point-cloud order")?;
        for index in 0..points.len() {
            point_order.push(u32::try_from(index).map_err(|_| {
                RegistrationError::ResourceLimitExceeded {
                    resource: "u32 target point IDs",
                    limit: u32::MAX as usize,
                    required: points.len(),
                }
            })?);
        }
        // The workspace limit above keeps its packed-leaf accounting. The
        // reservation is the node count the median split really builds, so
        // the builder never grows the array one node at a time.
        let exact_node_capacity = registration_point_node_capacity(points.len()).ok_or(
            RegistrationError::AllocationFailed {
                context: "prepared point-cloud nodes",
            },
        )?;
        let mut nodes = try_vec_with_capacity(exact_node_capacity, "prepared point-cloud nodes")?;
        let root = build_registration_point_tree(&mut point_order, &prepared, 0, &mut nodes)?;
        debug_assert_eq!(nodes.len(), exact_node_capacity);
        Ok(Self {
            points: prepared,
            point_order,
            nodes,
            root,
        })
    }

    pub fn point_count(&self) -> usize {
        self.points.len()
    }

    pub fn acceleration_byte_size(&self) -> usize {
        self.points
            .capacity()
            .saturating_mul(std::mem::size_of::<[f64; 3]>())
            .saturating_add(
                self.point_order
                    .capacity()
                    .saturating_mul(std::mem::size_of::<u32>()),
            )
            .saturating_add(
                self.nodes
                    .capacity()
                    .saturating_mul(std::mem::size_of::<RegistrationPointNodeF64>()),
            )
    }

    fn closest(&self, point: [f64; 3]) -> PointNeighbor {
        let first = self.point_order[self.nodes[self.root as usize].start as usize];
        let mut best = PointNeighbor {
            point_index: first,
            distance_squared: squared_distance_f64(point, self.points[first as usize]),
        };
        self.search_closest(self.root, point, &mut best);
        best
    }

    fn closest_k(
        &self,
        point: [f64; 3],
        count: usize,
        output: &mut Vec<PointNeighbor>,
    ) -> RegistrationResult<()> {
        output.clear();
        output
            .try_reserve(count.saturating_sub(output.capacity()))
            .map_err(|_| RegistrationError::AllocationFailed {
                context: "k-nearest point candidates",
            })?;
        self.search_k(self.root, point, count, output);
        Ok(())
    }

    fn search_closest(&self, node_index: u32, point: [f64; 3], best: &mut PointNeighbor) {
        let node = self.nodes[node_index as usize];
        if point_bounds_distance_squared_lower(point, node.minimum, node.maximum)
            > best.distance_squared
        {
            return;
        }
        if node.count != 0 {
            for storage in node.start as usize..(node.start + node.count) as usize {
                let point_index = self.point_order[storage];
                let candidate = PointNeighbor {
                    point_index,
                    distance_squared: squared_distance_f64(
                        point,
                        self.points[point_index as usize],
                    ),
                };
                if point_neighbor_precedes(candidate, *best) {
                    *best = candidate;
                }
            }
            return;
        }
        self.visit_point_children(node, point, |child| {
            self.search_closest(child, point, best);
        });
    }

    fn search_k(
        &self,
        node_index: u32,
        point: [f64; 3],
        count: usize,
        output: &mut Vec<PointNeighbor>,
    ) {
        let node = self.nodes[node_index as usize];
        let cutoff = output
            .get(count.wrapping_sub(1))
            .map_or(f64::INFINITY, |neighbor| neighbor.distance_squared);
        if point_bounds_distance_squared_lower(point, node.minimum, node.maximum) > cutoff {
            return;
        }
        if node.count != 0 {
            for storage in node.start as usize..(node.start + node.count) as usize {
                let point_index = self.point_order[storage];
                insert_point_neighbor(
                    output,
                    count,
                    PointNeighbor {
                        point_index,
                        distance_squared: squared_distance_f64(
                            point,
                            self.points[point_index as usize],
                        ),
                    },
                );
            }
            return;
        }
        self.visit_point_children(node, point, |child| {
            self.search_k(child, point, count, output);
        });
    }

    fn visit_point_children(
        &self,
        node: RegistrationPointNodeF64,
        point: [f64; 3],
        mut visit: impl FnMut(u32),
    ) {
        let left_distance = point_bounds_distance_squared_lower(
            point,
            self.nodes[node.left as usize].minimum,
            self.nodes[node.left as usize].maximum,
        );
        let right_distance = point_bounds_distance_squared_lower(
            point,
            self.nodes[node.right as usize].minimum,
            self.nodes[node.right as usize].maximum,
        );
        if left_distance <= right_distance {
            visit(node.left);
            visit(node.right);
        } else {
            visit(node.right);
            visit(node.left);
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct RegistrationPointNodeF64 {
    start: u32,
    count: u32,
    left: u32,
    right: u32,
    minimum: [f64; 3],
    maximum: [f64; 3],
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct PointNeighbor {
    point_index: u32,
    distance_squared: f64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct RegistrationProjectionF64 {
    pub(crate) triangle: u32,
    /// The triangle's slot in the hierarchy (a seed for nearby queries).
    pub(crate) slot: u32,
    pub(crate) barycentric: [f64; 3],
    pub(crate) position: [f64; 3],
    pub(crate) distance_squared: f64,
    distance_squared_upper: f64,
}

#[derive(Clone, Copy)]
enum FitWeights<'a> {
    Unit,
    F32(&'a [f32]),
    F64(&'a [f64]),
}

impl FitWeights<'_> {
    fn len(self, point_count: usize) -> usize {
        match self {
            Self::Unit => point_count,
            Self::F32(values) => values.len(),
            Self::F64(values) => values.len(),
        }
    }

    fn value(self, index: usize) -> f64 {
        match self {
            Self::Unit => 1.0,
            Self::F32(values) => f64::from(values[index]),
            Self::F64(values) => values[index],
        }
    }
}

#[derive(Clone, Copy)]
enum FitPoints<'a> {
    F32(&'a [Vec3]),
    F64(&'a [[f64; 3]]),
}

impl FitPoints<'_> {
    fn len(self) -> usize {
        match self {
            Self::F32(points) => points.len(),
            Self::F64(points) => points.len(),
        }
    }

    fn point(self, index: usize) -> [f64; 3] {
        match self {
            Self::F32(points) => vec3_to_f64(points[index]),
            Self::F64(points) => points[index],
        }
    }
}

/// Fits one proper-rigid transform to paired source and target points.
///
/// Zero weights remove pairs. Three or more positive-weight, non-collinear
/// constraints are required. The solve is deterministic and uses f64
/// accumulation even though the public geometry is f32.
pub fn fit_rigid_correspondences(
    source: &[Vec3],
    target: &[Vec3],
    weights: Option<&[f32]>,
    options: RigidFitOptions,
) -> RegistrationResult<RigidFit> {
    fit_rigid_correspondences_impl(
        FitPoints::F32(source),
        FitPoints::F32(target),
        weights.map_or(FitWeights::Unit, FitWeights::F32),
        options,
    )
}

/// Fits only the proper-rigid transform for paired source and target points.
///
/// This is the transform-only counterpart to [`fit_rigid_correspondences`]. It
/// applies the same validation, rank, and reflection policy, but does not make
/// a final pass over the pairs to calculate RMS and maximum residuals. Use it
/// when the transform is the complete result required by a real-time pipeline.
pub fn fit_rigid_transform_correspondences(
    source: &[Vec3],
    target: &[Vec3],
    weights: Option<&[f32]>,
    options: RigidFitOptions,
) -> RegistrationResult<Mat4> {
    if weights.is_none() {
        return fit_unweighted_rigid_transform_f32(source, target, options);
    }
    let solved = solve_correspondence_rotation(
        FitPoints::F32(source),
        FitPoints::F32(target),
        weights.map_or(FitWeights::Unit, FitWeights::F32),
        options,
    )?;
    rigid_transform_from_rotation_fit(&solved)
}

fn fit_unweighted_rigid_transform_f32(
    source: &[Vec3],
    target: &[Vec3],
    options: RigidFitOptions,
) -> RegistrationResult<Mat4> {
    let solved = fit_unweighted_proper_rotation_moments_f32(source, target, options)?;
    rigid_transform_from_components(
        solved.source_centroid,
        solved.target_centroid,
        solved.rotation_quat,
    )
}

pub(crate) fn fit_unweighted_proper_rotation_moments_f32(
    source: &[Vec3],
    target: &[Vec3],
    options: RigidFitOptions,
) -> RegistrationResult<UnweightedProperRotationFit> {
    validate_degeneracy_tolerance(options.degeneracy_tolerance)?;
    if source.len() != target.len() {
        return Err(RegistrationError::MismatchedPointCount {
            source_count: source.len(),
            target_count: target.len(),
        });
    }
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if source.len() >= PARALLEL_RIGID_FIT_THRESHOLD {
        let moments = unweighted_rigid_moments_f32_parallel(source, target)?;
        return finish_unweighted_proper_rotation(source, target, moments, options);
    }

    let mut source_centroid = [0.0_f64; 3];
    let mut target_centroid = [0.0_f64; 3];
    for (index, (&source_point, &target_point)) in source.iter().zip(target).enumerate() {
        if !source_point.is_finite() {
            return Err(RegistrationError::NonFinitePoint {
                set: RegistrationPointSet::Source,
                index,
            });
        }
        if !target_point.is_finite() {
            return Err(RegistrationError::NonFinitePoint {
                set: RegistrationPointSet::Target,
                index,
            });
        }
        source_centroid[0] += f64::from(source_point.x);
        source_centroid[1] += f64::from(source_point.y);
        source_centroid[2] += f64::from(source_point.z);
        target_centroid[0] += f64::from(target_point.x);
        target_centroid[1] += f64::from(target_point.y);
        target_centroid[2] += f64::from(target_point.z);
    }
    if source.len() < MINIMUM_RIGID_CORRESPONDENCES {
        return Err(RegistrationError::InsufficientCorrespondences {
            required: MINIMUM_RIGID_CORRESPONDENCES,
            found: source.len(),
        });
    }
    let inverse_count = 1.0 / source.len() as f64;
    for component in &mut source_centroid {
        *component *= inverse_count;
    }
    for component in &mut target_centroid {
        *component *= inverse_count;
    }

    let mut source_scatter_trace = 0.0_f64;
    let mut target_scatter_trace = 0.0_f64;
    let mut covariance = [[0.0_f64; 3]; 3];
    for (&source_point, &target_point) in source.iter().zip(target) {
        let source_delta = [
            f64::from(source_point.x) - source_centroid[0],
            f64::from(source_point.y) - source_centroid[1],
            f64::from(source_point.z) - source_centroid[2],
        ];
        let target_delta = [
            f64::from(target_point.x) - target_centroid[0],
            f64::from(target_point.y) - target_centroid[1],
            f64::from(target_point.z) - target_centroid[2],
        ];
        source_scatter_trace += dot3(source_delta, source_delta);
        target_scatter_trace += dot3(target_delta, target_delta);
        for row in 0..3 {
            for column in 0..3 {
                covariance[row][column] += source_delta[row] * target_delta[column];
            }
        }
    }
    finish_unweighted_proper_rotation(
        source,
        target,
        UnweightedRigidMoments {
            count: source.len(),
            source_centroid,
            target_centroid,
            source_scatter_trace,
            target_scatter_trace,
            covariance,
        },
        options,
    )
}

#[derive(Clone, Copy)]
struct UnweightedRigidMoments {
    count: usize,
    source_centroid: [f64; 3],
    target_centroid: [f64; 3],
    source_scatter_trace: f64,
    target_scatter_trace: f64,
    covariance: [[f64; 3]; 3],
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn unweighted_rigid_moments_block(
    source: &[Vec3],
    target: &[Vec3],
    index_offset: usize,
) -> RegistrationResult<UnweightedRigidMoments> {
    let mut source_centroid = [0.0_f64; 3];
    let mut target_centroid = [0.0_f64; 3];
    for (local_index, (&source_point, &target_point)) in source.iter().zip(target).enumerate() {
        let index = index_offset + local_index;
        if !source_point.is_finite() {
            return Err(RegistrationError::NonFinitePoint {
                set: RegistrationPointSet::Source,
                index,
            });
        }
        if !target_point.is_finite() {
            return Err(RegistrationError::NonFinitePoint {
                set: RegistrationPointSet::Target,
                index,
            });
        }
        source_centroid[0] += f64::from(source_point.x);
        source_centroid[1] += f64::from(source_point.y);
        source_centroid[2] += f64::from(source_point.z);
        target_centroid[0] += f64::from(target_point.x);
        target_centroid[1] += f64::from(target_point.y);
        target_centroid[2] += f64::from(target_point.z);
    }
    let inverse_count = 1.0 / source.len() as f64;
    for component in &mut source_centroid {
        *component *= inverse_count;
    }
    for component in &mut target_centroid {
        *component *= inverse_count;
    }

    let mut source_scatter_trace = 0.0_f64;
    let mut target_scatter_trace = 0.0_f64;
    let mut covariance = [[0.0_f64; 3]; 3];
    for (&source_point, &target_point) in source.iter().zip(target) {
        let source_delta = [
            f64::from(source_point.x) - source_centroid[0],
            f64::from(source_point.y) - source_centroid[1],
            f64::from(source_point.z) - source_centroid[2],
        ];
        let target_delta = [
            f64::from(target_point.x) - target_centroid[0],
            f64::from(target_point.y) - target_centroid[1],
            f64::from(target_point.z) - target_centroid[2],
        ];
        source_scatter_trace += dot3(source_delta, source_delta);
        target_scatter_trace += dot3(target_delta, target_delta);
        for row in 0..3 {
            for column in 0..3 {
                covariance[row][column] += source_delta[row] * target_delta[column];
            }
        }
    }
    Ok(UnweightedRigidMoments {
        count: source.len(),
        source_centroid,
        target_centroid,
        source_scatter_trace,
        target_scatter_trace,
        covariance,
    })
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn merge_unweighted_rigid_moments(
    left: UnweightedRigidMoments,
    right: UnweightedRigidMoments,
) -> UnweightedRigidMoments {
    let count = left.count + right.count;
    let right_fraction = right.count as f64 / count as f64;
    let correction = left.count as f64 * right.count as f64 / count as f64;
    let source_delta = subtract_point(right.source_centroid, left.source_centroid);
    let target_delta = subtract_point(right.target_centroid, left.target_centroid);
    let source_centroid = std::array::from_fn(|axis| {
        left.source_centroid[axis] + source_delta[axis] * right_fraction
    });
    let target_centroid = std::array::from_fn(|axis| {
        left.target_centroid[axis] + target_delta[axis] * right_fraction
    });
    let source_scatter_trace = left.source_scatter_trace
        + right.source_scatter_trace
        + correction * dot3(source_delta, source_delta);
    let target_scatter_trace = left.target_scatter_trace
        + right.target_scatter_trace
        + correction * dot3(target_delta, target_delta);
    let covariance = std::array::from_fn(|row| {
        std::array::from_fn(|column| {
            left.covariance[row][column]
                + right.covariance[row][column]
                + correction * source_delta[row] * target_delta[column]
        })
    });
    UnweightedRigidMoments {
        count,
        source_centroid,
        target_centroid,
        source_scatter_trace,
        target_scatter_trace,
        covariance,
    }
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn unweighted_rigid_moments_f32_parallel(
    source: &[Vec3],
    target: &[Vec3],
) -> RegistrationResult<UnweightedRigidMoments> {
    let blocks: Vec<_> = source
        .par_chunks(PARALLEL_RIGID_FIT_BLOCK_SIZE)
        .zip(target.par_chunks(PARALLEL_RIGID_FIT_BLOCK_SIZE))
        .enumerate()
        .map(|(block, (source, target))| {
            unweighted_rigid_moments_block(source, target, block * PARALLEL_RIGID_FIT_BLOCK_SIZE)
        })
        .collect();
    let mut blocks = blocks.into_iter();
    let mut moments = blocks
        .next()
        .expect("parallel rigid-fit threshold guarantees a nonempty input")?;
    for block in blocks {
        moments = merge_unweighted_rigid_moments(moments, block?);
    }
    Ok(moments)
}

fn finish_unweighted_proper_rotation(
    source: &[Vec3],
    target: &[Vec3],
    moments: UnweightedRigidMoments,
    options: RigidFitOptions,
) -> RegistrationResult<UnweightedProperRotationFit> {
    let UnweightedRigidMoments {
        count: _,
        source_centroid,
        target_centroid,
        source_scatter_trace,
        target_scatter_trace,
        covariance,
    } = moments;
    let covariance_eigenvalues = sorted_symmetric_eigenvalues(covariance_gram(covariance))?;
    let cross_rank_two = covariance_eigenvalues[0] > 0.0
        && covariance_eigenvalues[1] > covariance_eigenvalues[0] * options.degeneracy_tolerance;
    // For centered matrices X and Y, sigma_2(X^T Y) is bounded by both
    // sigma_2(X) * sigma_1(Y) and sigma_1(X) * sigma_2(Y). Since each largest
    // eigenvalue is no greater than its scatter trace, this strict bound proves
    // both operand rank tests without constructing either scatter matrix. A
    // margin keeps the shortcut conservative near the configured threshold.
    let source_and_target_rank_proven = covariance_eigenvalues[1]
        > source_scatter_trace * target_scatter_trace * options.degeneracy_tolerance * 16.0;
    if !cross_rank_two || !source_and_target_rank_proven {
        if !has_unweighted_rank_two_support_f32(
            source,
            source_centroid,
            options.degeneracy_tolerance,
        )? {
            return Err(RegistrationError::DegenerateSourceConstraints);
        }
        if !has_unweighted_rank_two_support_f32(
            target,
            target_centroid,
            options.degeneracy_tolerance,
        )? {
            return Err(RegistrationError::DegenerateTargetConstraints);
        }
    }
    if !cross_rank_two {
        return Err(RegistrationError::DegenerateCrossCovariance);
    }
    let covariance_scale = maximum_absolute_entry(covariance);
    let normalized_covariance = covariance.map(|row| row.map(|value| value / covariance_scale));
    let determinant = determinant_3x3(normalized_covariance);
    let negative_determinant = determinant < -(256.0 * f64::EPSILON);
    let full_rank =
        covariance_eigenvalues[2] > covariance_eigenvalues[0] * options.degeneracy_tolerance;
    if options.reflection_handling == ReflectionHandling::Reject && negative_determinant {
        return Err(if full_rank {
            RegistrationError::ReflectedCorrespondences
        } else {
            RegistrationError::IndeterminateReflectionConstraints
        });
    }
    let rotation_components = horn_rotation(covariance, options.degeneracy_tolerance)?;
    let rotation_quat = quaternion_from_f64(rotation_components)?;
    Ok(UnweightedProperRotationFit {
        source_centroid,
        target_centroid,
        source_scatter_trace,
        target_scatter_trace,
        covariance,
        rotation: Mat4::from_quat(rotation_quat),
        rotation_quat,
        reflection_candidate: negative_determinant && full_rank,
        reflection_indeterminate: negative_determinant && !full_rank,
    })
}

/// Rotation-only result shared with proper-similarity fitting. Keeping this
/// crate-private prevents a second public registration contract while letting
/// similarity fitting avoid constructing a potentially unrepresentable
/// intermediate unit-scale translation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ProperRotationFit {
    pub rotation: Mat4,
    pub reflection_candidate: bool,
    pub reflection_indeterminate: bool,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct UnweightedProperRotationFit {
    pub source_centroid: [f64; 3],
    pub target_centroid: [f64; 3],
    pub source_scatter_trace: f64,
    pub target_scatter_trace: f64,
    pub covariance: [[f64; 3]; 3],
    pub rotation: Mat4,
    rotation_quat: Quat,
    pub reflection_candidate: bool,
    pub reflection_indeterminate: bool,
}

pub(crate) fn fit_proper_rotation_correspondences(
    source: &[Vec3],
    target: &[Vec3],
    weights: Option<&[f32]>,
    options: RigidFitOptions,
) -> RegistrationResult<ProperRotationFit> {
    let solved = solve_correspondence_rotation(
        FitPoints::F32(source),
        FitPoints::F32(target),
        weights.map_or(FitWeights::Unit, FitWeights::F32),
        options,
    )?;
    Ok(ProperRotationFit {
        rotation: Mat4::from_quat(solved.rotation),
        reflection_candidate: solved.reflection_candidate,
        reflection_indeterminate: solved.reflection_indeterminate,
    })
}

/// f64 counterpart used by similarity ICP after exact surface projection.
/// Keeping the Horn solve here guarantees that rigid and similarity
/// registration share rank, reflection, and deterministic eigensolve policy.
pub(crate) fn fit_proper_rotation_correspondences_f64(
    source: &[[f64; 3]],
    target: &[[f64; 3]],
    weights: &[f64],
    options: RigidFitOptions,
) -> RegistrationResult<ProperRotationFit> {
    let solved = solve_correspondence_rotation(
        FitPoints::F64(source),
        FitPoints::F64(target),
        FitWeights::F64(weights),
        options,
    )?;
    Ok(ProperRotationFit {
        rotation: Mat4::from_quat(solved.rotation),
        reflection_candidate: solved.reflection_candidate,
        reflection_indeterminate: solved.reflection_indeterminate,
    })
}

struct CorrespondenceRotationFit {
    active: Vec<(usize, f64)>,
    total_weight: f64,
    source_centroid: [f64; 3],
    target_centroid: [f64; 3],
    rotation: Quat,
    reflection_candidate: bool,
    reflection_indeterminate: bool,
}

fn fit_rigid_correspondences_impl(
    source: FitPoints<'_>,
    target: FitPoints<'_>,
    weights: FitWeights<'_>,
    options: RigidFitOptions,
) -> RegistrationResult<RigidFit> {
    let solved = solve_correspondence_rotation(source, target, weights, options)?;
    let transform = rigid_transform_from_rotation_fit(&solved)?;

    let mut squared_error = 0.0_f64;
    let mut maximum_error = 0.0_f64;
    for &(index, weight) in &solved.active {
        let transformed = transform_point_array_f64(transform, source.point(index));
        let residual = distance_f64(transformed, target.point(index));
        squared_error += weight * residual * residual;
        maximum_error = maximum_error.max(residual);
    }
    Ok(RigidFit {
        transform,
        root_mean_square_error: (squared_error / solved.total_weight).sqrt(),
        maximum_error,
        correspondence_count: solved.active.len(),
        reflection_candidate: solved.reflection_candidate,
        reflection_indeterminate: solved.reflection_indeterminate,
    })
}

fn rigid_transform_from_rotation_fit(
    solved: &CorrespondenceRotationFit,
) -> RegistrationResult<Mat4> {
    rigid_transform_from_components(
        solved.source_centroid,
        solved.target_centroid,
        solved.rotation,
    )
}

fn rigid_transform_from_components(
    source_centroid: [f64; 3],
    target_centroid: [f64; 3],
    rotation: Quat,
) -> RegistrationResult<Mat4> {
    let rotation_components = quaternion_to_f64(rotation);
    let rotated_source_centroid = rotate_f64(rotation_components, source_centroid);
    let translation_f64 = std::array::from_fn(|component| {
        target_centroid[component] - rotated_source_centroid[component]
    });
    let translation = checked_vec3(translation_f64)?;
    let transform = Mat4::from_rotation_translation(rotation, translation);
    validate_generated_transform(transform)?;
    Ok(transform)
}

fn solve_correspondence_rotation(
    source: FitPoints<'_>,
    target: FitPoints<'_>,
    weights: FitWeights<'_>,
    options: RigidFitOptions,
) -> RegistrationResult<CorrespondenceRotationFit> {
    validate_degeneracy_tolerance(options.degeneracy_tolerance)?;
    if source.len() != target.len() {
        return Err(RegistrationError::MismatchedPointCount {
            source_count: source.len(),
            target_count: target.len(),
        });
    }
    if weights.len(source.len()) != source.len() {
        return Err(RegistrationError::MismatchedWeightCount {
            points: source.len(),
            weights: weights.len(source.len()),
        });
    }

    let mut active = try_vec_with_capacity(source.len(), "active correspondence indices")?;
    let mut total_weight = 0.0_f64;
    let mut source_centroid = [0.0_f64; 3];
    let mut target_centroid = [0.0_f64; 3];
    for index in 0..source.len() {
        let weight = weights.value(index);
        if !weight.is_finite() || weight < 0.0 {
            return Err(RegistrationError::InvalidWeight { index });
        }
        if weight == 0.0 {
            continue;
        }
        let source_point = source.point(index);
        let target_point = target.point(index);
        if !source_point.iter().all(|value| value.is_finite()) {
            return Err(RegistrationError::NonFinitePoint {
                set: RegistrationPointSet::Source,
                index,
            });
        }
        if !target_point.iter().all(|value| value.is_finite()) {
            return Err(RegistrationError::NonFinitePoint {
                set: RegistrationPointSet::Target,
                index,
            });
        }
        active.push((index, weight));
        total_weight += weight;
        add_scaled(&mut source_centroid, source_point, weight);
        add_scaled(&mut target_centroid, target_point, weight);
    }
    if active.len() < MINIMUM_RIGID_CORRESPONDENCES {
        return Err(RegistrationError::InsufficientCorrespondences {
            required: MINIMUM_RIGID_CORRESPONDENCES,
            found: active.len(),
        });
    }
    for component in &mut source_centroid {
        *component /= total_weight;
    }
    for component in &mut target_centroid {
        *component /= total_weight;
    }

    if !has_weighted_rank_two_support(
        source,
        &active,
        source_centroid,
        options.degeneracy_tolerance,
    )? {
        return Err(RegistrationError::DegenerateSourceConstraints);
    }
    if !has_weighted_rank_two_support(
        target,
        &active,
        target_centroid,
        options.degeneracy_tolerance,
    )? {
        return Err(RegistrationError::DegenerateTargetConstraints);
    }

    let mut covariance = [[0.0_f64; 3]; 3];
    for &(index, weight) in &active {
        let source_delta = subtract_point(source.point(index), source_centroid);
        let target_delta = subtract_point(target.point(index), target_centroid);
        for row in 0..3 {
            for column in 0..3 {
                covariance[row][column] += weight * source_delta[row] * target_delta[column];
            }
        }
    }
    if !has_matrix_rank_two(covariance, options.degeneracy_tolerance)? {
        return Err(RegistrationError::DegenerateCrossCovariance);
    }
    let covariance_scale = maximum_absolute_entry(covariance);
    let normalized_covariance = covariance.map(|row| row.map(|value| value / covariance_scale));
    let determinant = determinant_3x3(normalized_covariance);
    let determinant_roundoff_limit = 256.0 * f64::EPSILON;
    let negative_determinant = determinant < -determinant_roundoff_limit;
    let full_rank = has_matrix_rank_three(covariance, options.degeneracy_tolerance)?;
    let reflection_candidate = negative_determinant && full_rank;
    let reflection_indeterminate = negative_determinant && !full_rank;
    if options.reflection_handling == ReflectionHandling::Reject {
        if reflection_candidate {
            return Err(RegistrationError::ReflectedCorrespondences);
        }
        if reflection_indeterminate {
            return Err(RegistrationError::IndeterminateReflectionConstraints);
        }
    }

    let rotation_components = horn_rotation(covariance, options.degeneracy_tolerance)?;
    let rotation = quaternion_from_f64(rotation_components)?;
    Ok(CorrespondenceRotationFit {
        active,
        total_weight,
        source_centroid,
        target_centroid,
        rotation,
        reflection_candidate,
        reflection_indeterminate,
    })
}

/// Registers arbitrary source points using the mesh retained by a generic
/// triangle-surface query.
///
/// The source points may come from a manifold mesh, a non-manifold triangle
/// soup, or a point cloud. Source sampling is stable by input index and target
/// closest-point batches preserve that order across CPU thread counts. This
/// compatibility entry point builds the certified f64 registration tree once
/// for this call; use [`register_points_to_prepared_surface`] across calls.
pub fn register_points_to_surface(
    source_points: &[Vec3],
    target: &MeshQuery,
    options: RigidIcpOptions,
) -> RegistrationResult<RigidIcpResult> {
    let target = PreparedRegistrationSurface::from_mesh_query(target)?;
    register_points_to_prepared_surface(source_points, &target, options)
}

/// Registers arbitrary source points against a reusable exact-registration
/// target. Unlike [`register_points_to_surface`], this path does not rebuild
/// target acceleration for each call.
pub fn register_points_to_prepared_surface(
    source_points: &[Vec3],
    target: &PreparedRegistrationSurface,
    options: RigidIcpOptions,
) -> RegistrationResult<RigidIcpResult> {
    let options = options.validate()?;
    if target.triangle_count() == 0 {
        return Err(RegistrationError::EmptyTargetSurface);
    }
    validate_points(source_points, RegistrationPointSet::Source)?;
    let sample_indices = sample_indices(source_points.len(), options.maximum_samples)?;
    if sample_indices.len() < options.minimum_correspondences {
        return Err(RegistrationError::InsufficientCorrespondences {
            required: options.minimum_correspondences,
            found: sample_indices.len(),
        });
    }

    let mut transform = options.initial_transform;
    // Each sample's closest-facet search starts from its facet of the
    // previous iteration (results do not depend on it).
    let mut seeds = try_vec_with_capacity(sample_indices.len(), "ICP search seeds")?;
    seeds.resize(sample_indices.len(), u32::MAX);
    let mut iterations = try_vec_with_capacity(options.maximum_iterations, "ICP iteration report")?;
    let mut initial_root_mean_square_error = None;
    let mut reflection_candidate_observed = false;
    let mut reflection_indeterminate_observed = false;
    let mut termination = IcpTermination::MaximumIterations;

    for iteration in 0..options.maximum_iterations {
        let selection = select_correspondences(
            source_points,
            &sample_indices,
            transform,
            target,
            options,
            iteration,
            false,
            &mut seeds,
        )?;
        initial_root_mean_square_error.get_or_insert(selection.root_mean_square_error);
        let retained_count = selection.retained.len();
        let mut source = try_vec_with_capacity(retained_count, "retained f64 source points")?;
        let mut targets = try_vec_with_capacity(retained_count, "retained f64 target points")?;
        let mut weights = try_vec_with_capacity(retained_count, "robust correspondence weights")?;
        for correspondence in &selection.retained {
            source.push(correspondence.source_world_f64);
            targets.push(correspondence.target_position_f64);
            weights.push(options.robust_kernel.weight(correspondence.distance()));
        }
        let zero_weight_correspondences = weights.iter().filter(|&&weight| weight == 0.0).count();
        let positive_weight_correspondences = weights.len() - zero_weight_correspondences;
        let fit = fit_rigid_correspondences_impl(
            FitPoints::F64(&source),
            FitPoints::F64(&targets),
            FitWeights::F64(&weights),
            RigidFitOptions {
                reflection_handling: options.reflection_handling,
                degeneracy_tolerance: options.degeneracy_tolerance,
            },
        )?;
        reflection_candidate_observed |= fit.reflection_candidate;
        reflection_indeterminate_observed |= fit.reflection_indeterminate;
        let translation_step = vector_length_f64(fit.transform.w_axis.truncate());
        let rotation_step_radians = rotation_angle(fit.transform);
        transform = compose_rigid_transforms(fit.transform, transform)?;

        iterations.push(IcpIteration {
            iteration,
            distance_candidates: selection.distance_candidates,
            retained_correspondences: selection.retained.len(),
            rejected_by_distance: selection.rejected_by_distance,
            rejected_by_trimming: selection.rejected_by_trimming,
            zero_weight_correspondences,
            positive_weight_correspondences,
            root_mean_square_error_before: selection.root_mean_square_error,
            root_mean_square_error_after: fit.root_mean_square_error,
            translation_step,
            rotation_step_radians,
            reflection_candidate: fit.reflection_candidate,
            reflection_indeterminate: fit.reflection_indeterminate,
        });

        let converged_step = translation_step <= options.translation_tolerance
            && rotation_step_radians <= options.rotation_tolerance_radians;
        let converged_error = fit.root_mean_square_error <= options.root_mean_square_tolerance;
        if converged_step || converged_error {
            termination = if converged_step {
                IcpTermination::ConvergedStep
            } else {
                IcpTermination::ConvergedError
            };
            break;
        }
    }

    let final_selection = select_correspondences(
        source_points,
        &sample_indices,
        transform,
        target,
        options,
        iterations.len(),
        true,
        &mut seeds,
    )?;
    validate_generated_transform(transform)?;
    Ok(RigidIcpResult {
        transform,
        report: RigidIcpReport {
            termination,
            source_point_count: source_points.len(),
            sampled_point_count: sample_indices.len(),
            final_correspondence_count: final_selection.retained.len(),
            final_positive_weight_correspondence_count: final_selection
                .positive_weight_correspondences,
            final_zero_weight_correspondence_count: final_selection.zero_weight_correspondences,
            final_rejected_by_distance: final_selection.rejected_by_distance,
            final_rejected_by_trimming: final_selection.rejected_by_trimming,
            initial_root_mean_square_error: initial_root_mean_square_error.unwrap_or(0.0),
            final_root_mean_square_error: final_selection.root_mean_square_error,
            final_median_error: final_selection.median_error,
            final_maximum_error: final_selection.maximum_error,
            reflection_candidate_observed,
            reflection_indeterminate_observed,
            final_correspondences: final_selection.provenance,
            iterations,
        },
    })
}

/// Registers every (or deterministically sampled) source mesh vertex using the
/// mesh retained by a generic query. Mesh topology is not a precondition. This
/// compatibility path prepares an exact tree per call; use
/// [`register_mesh_to_prepared_surface`] for a reused target.
pub fn register_mesh_to_surface(
    source: &Mesh,
    target: &MeshQuery,
    options: RigidIcpOptions,
) -> RegistrationResult<RigidIcpResult> {
    let target = PreparedRegistrationSurface::from_mesh_query(target)?;
    register_mesh_to_prepared_surface(source, &target, options)
}

/// Registers mesh vertices against a reusable globally certified f64 target.
pub fn register_mesh_to_prepared_surface(
    source: &Mesh,
    target: &PreparedRegistrationSurface,
    options: RigidIcpOptions,
) -> RegistrationResult<RigidIcpResult> {
    let mut source_points =
        try_vec_with_capacity(source.vertex_count(), "source mesh registration points")?;
    source_points.extend(source.vertices().iter().copied().map(Vec3::from));
    register_points_to_prepared_surface(&source_points, target, options)
}

/// One-shot mesh registration. Prepare [`PreparedRegistrationSurface`] and use
/// [`register_mesh_to_prepared_surface`] when the target is reused.
pub fn register_meshes_rigid(
    source: &Mesh,
    target: &Mesh,
    options: RigidIcpOptions,
) -> RegistrationResult<RigidIcpResult> {
    let target = PreparedRegistrationSurface::new(target)?;
    register_mesh_to_prepared_surface(source, &target, options)
}

/// The validation of [`register_points_point_to_plane_prepared`] before its
/// first iteration (shared with the GPU path): the validated options and the
/// evenly spaced sample indices.
pub(crate) fn preflight_point_to_plane(
    source_points: &[Vec3],
    target_triangle_count: usize,
    options: PointToPlaneIcpOptions,
) -> RegistrationResult<(PointToPlaneIcpOptions, Vec<usize>)> {
    let options = options.validate()?;
    validate_count_limit(
        "source points",
        source_points.len(),
        options.resource_limits.maximum_source_points,
    )?;
    validate_count_limit(
        "target triangles",
        target_triangle_count,
        options.resource_limits.maximum_target_points,
    )?;
    validate_points(source_points, RegistrationPointSet::Source)?;
    let sample_count = options.rigid.maximum_samples
        .map_or(source_points.len(), |limit| limit.min(source_points.len()));
    validate_count_limit(
        "source samples",
        sample_count,
        options.resource_limits.maximum_samples,
    )?;
    validate_count_limit(
        "report correspondences",
        sample_count,
        options.resource_limits.maximum_report_correspondences,
    )?;
    // In the final pass both the candidates and distance-rejected buffers
    // reserve one entry per sample. Projections are dropped before sorting.
    // Sorting holds the old and new candidate buffers and their keys.
    // Finally the trimmed candidates overlap the output correspondence report.
    let retained_if_all_pass =
        (sample_count as f64 * f64::from(options.rigid.trim_fraction)).ceil() as usize;
    let sort_scratch = checked_sum_bytes(&[
        checked_bytes::<PointPlaneCandidate>(sample_count)?,
        checked_bytes::<(f64, usize, usize)>(sample_count)?,
    ])?;
    let report_scratch = checked_sum_bytes(&[
        checked_bytes::<PointPlaneCandidate>(sample_count.saturating_sub(retained_if_all_pass))?,
        checked_bytes::<PointToPlaneCorrespondence>(sample_count)?,
    ])?;
    let workspace = checked_sum_bytes(&[
        checked_bytes::<usize>(sample_count)?,
        checked_bytes::<u32>(sample_count)?,
        checked_bytes::<IcpIteration>(options.rigid.maximum_iterations)?,
        checked_bytes::<PointPlaneCandidate>(sample_count)?,
        checked_bytes::<PointPlaneCandidate>(sample_count)?,
        checked_bytes::<SampleProjection>(sample_count)?.max(sort_scratch).max(report_scratch),
    ])?;
    validate_count_limit(
        "point-to-plane workspace bytes",
        workspace,
        options.resource_limits.maximum_workspace_bytes,
    )?;
    if sample_count < 6.max(options.rigid.minimum_correspondences) {
        return Err(RegistrationError::InsufficientCorrespondences {
            required: 6.max(options.rigid.minimum_correspondences),
            found: sample_count,
        });
    }
    let sample_indices = sample_indices(source_points.len(), options.rigid.maximum_samples)?;
    Ok((options, sample_indices))
}

/// The vertex normals as the prepared target holds them for point-to-plane
/// ICP: normalized in f64, `None` for a zero or non-finite normal (for the
/// GPU path's upload).
pub(crate) fn point_to_plane_vertex_normals(normals: &[[f32; 3]]) -> Vec<Option<[f64; 3]>> {
    normals
        .iter()
        .map(|normal| normalized3(vec3_to_f64(Vec3::from(*normal))))
        .collect()
}

/// Registers points with a linearized normal-residual solve against a reused
/// certified target surface. Unlike point-to-point ICP, tangential residuals
/// do not bias the update, which is useful for dense smooth scans.
pub fn register_points_point_to_plane_prepared(
    source_points: &[Vec3],
    target: &PreparedRegistrationSurface,
    options: PointToPlaneIcpOptions,
) -> RegistrationResult<PointToPlaneIcpResult> {
    let (options, sample_indices) =
        preflight_point_to_plane(source_points, target.triangle_count(), options)?;

    let mut transform = options.rigid.initial_transform;
    // Each sample's closest-facet search starts from its facet of the
    // previous iteration (results do not depend on it).
    let mut seeds = try_vec_with_capacity(sample_indices.len(), "point-to-plane search seeds")?;
    seeds.resize(sample_indices.len(), u32::MAX);
    let mut iterations = try_vec_with_capacity(
        options.rigid.maximum_iterations,
        "point-to-plane iterations",
    )?;
    let mut termination = IcpTermination::MaximumIterations;
    for iteration in 0..options.rigid.maximum_iterations {
        let selection = select_point_plane_correspondences(
            source_points,
            &sample_indices,
            transform,
            target,
            options,
            iteration,
            false,
            &mut seeds,
        )?;
        // Version 2 scales every column by its own power of two, which
        // subsumes the length unit (a common power of two of the rotation
        // columns), so it does not take it.
        let step = match options.solve {
            PointToPlaneSolve::V1WorldOrigin => {
                solve_point_to_plane_step(&selection.retained, options, target.length_unit)?
            }
            PointToPlaneSolve::V2CentredRows => {
                solve_point_to_plane_step_centred(&selection.retained, options)?
            }
        };
        let translation_step = distance_f64(step.translation, [0.0; 3]);
        let rotation_step_radians = distance_f64(step.rotation_vector, [0.0; 3]);
        if translation_step > options.maximum_translation_step
            || rotation_step_radians > options.maximum_rotation_step_radians
        {
            return Err(RegistrationError::PointToPlaneUpdateOutsideTrustRegion);
        }
        let update = rigid_transform_from_twist(step.rotation_vector, step.translation)?;
        let error_after =
            fixed_point_plane_rms(&selection.retained, update, options.rigid.robust_kernel);
        transform = compose_rigid_transforms(update, transform)?;
        iterations.push(IcpIteration {
            iteration,
            distance_candidates: selection.distance_candidates,
            retained_correspondences: selection.retained.len(),
            rejected_by_distance: selection.rejected_by_distance,
            rejected_by_trimming: selection.rejected_by_trimming,
            zero_weight_correspondences: selection.zero_weight_correspondences,
            positive_weight_correspondences: selection.positive_weight_correspondences,
            root_mean_square_error_before: selection.root_mean_square_error,
            root_mean_square_error_after: error_after,
            translation_step,
            rotation_step_radians,
            reflection_candidate: false,
            reflection_indeterminate: false,
        });
        let converged_step = translation_step <= options.rigid.translation_tolerance
            && rotation_step_radians <= options.rigid.rotation_tolerance_radians;
        let converged_error = error_after <= options.rigid.root_mean_square_tolerance;
        if converged_step || converged_error {
            termination = if converged_step {
                IcpTermination::ConvergedStep
            } else {
                IcpTermination::ConvergedError
            };
            break;
        }
    }
    let final_selection = select_point_plane_correspondences(
        source_points,
        &sample_indices,
        transform,
        target,
        options,
        iterations.len(),
        true,
        &mut seeds,
    )?;
    validate_generated_transform(transform)?;
    Ok(PointToPlaneIcpResult {
        transform,
        termination,
        iterations,
        source_point_count: source_points.len(),
        sampled_point_count: sample_indices.len(),
        final_root_mean_square_plane_error: final_selection.root_mean_square_error,
        final_correspondences: final_selection.provenance,
    })
}

/// One-shot point-to-plane registration.
pub fn register_points_point_to_plane(
    source_points: &[Vec3],
    target: &Mesh,
    options: PointToPlaneIcpOptions,
) -> RegistrationResult<PointToPlaneIcpResult> {
    let options = options.validate()?;
    validate_count_limit(
        "target triangles",
        target.triangle_count(),
        options.resource_limits.maximum_target_points,
    )?;
    let prepared = PreparedRegistrationSurface::new(target)?;
    register_points_point_to_plane_prepared(source_points, &prepared, options)
}

/// One-shot mesh-vertex point-to-plane registration. Mesh topology remains
/// input data, not an eligibility constraint.
pub fn register_meshes_point_to_plane(
    source: &Mesh,
    target: &Mesh,
    options: PointToPlaneIcpOptions,
) -> RegistrationResult<PointToPlaneIcpResult> {
    let options = options.validate()?;
    validate_count_limit(
        "source points",
        source.vertex_count(),
        options.resource_limits.maximum_source_points,
    )?;
    validate_count_limit(
        "target triangles",
        target.triangle_count(),
        options.resource_limits.maximum_target_points,
    )?;
    let mut points = try_vec_with_capacity(source.vertex_count(), "point-to-plane mesh points")?;
    points.extend(source.vertices().iter().copied().map(Vec3::from));
    register_points_point_to_plane(&points, target, options)
}

#[derive(Clone, Copy, Debug)]
struct PointPlaneCandidate {
    correspondence: Correspondence,
    normal: [f64; 3],
    signed_distance: f64,
}

#[derive(Debug)]
struct PointPlaneSelection {
    retained: Vec<PointPlaneCandidate>,
    distance_candidates: usize,
    rejected_by_distance: usize,
    rejected_by_trimming: usize,
    positive_weight_correspondences: usize,
    zero_weight_correspondences: usize,
    root_mean_square_error: f64,
    provenance: Vec<PointToPlaneCorrespondence>,
}

#[derive(Clone, Copy)]
struct PointPlaneStep {
    rotation_vector: [f64; 3],
    translation: [f64; 3],
}

/// Controls exact nearest-neighbor point-cloud distance with deterministic
/// rejection of the largest residuals in each direction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrimmedChamferOptions {
    pub trim_fraction: f32,
    pub maximum_distance: f64,
    pub maximum_samples_per_direction: Option<usize>,
    pub capture_provenance: bool,
    /// Uses deterministic ordered Rayon batches above the production query
    /// threshold. Disable for same-binary CPU A/B tests.
    pub parallel_correspondence_search: bool,
    pub resource_limits: RegistrationModeResourceLimits,
}

impl Default for TrimmedChamferOptions {
    fn default() -> Self {
        Self {
            trim_fraction: 1.0,
            maximum_distance: f64::INFINITY,
            maximum_samples_per_direction: None,
            capture_provenance: false,
            parallel_correspondence_search: true,
            resource_limits: RegistrationModeResourceLimits::default(),
        }
    }
}

impl TrimmedChamferOptions {
    fn validate(self) -> RegistrationResult<Self> {
        if !self.trim_fraction.is_finite() || self.trim_fraction <= 0.0 || self.trim_fraction > 1.0
        {
            return Err(RegistrationError::InvalidOptions(
                "Chamfer trim_fraction must be finite and in (0, 1]",
            ));
        }
        if self.maximum_distance.is_nan() || self.maximum_distance <= 0.0 {
            return Err(RegistrationError::InvalidOptions(
                "Chamfer maximum_distance must be positive",
            ));
        }
        if self.maximum_samples_per_direction == Some(0) {
            return Err(RegistrationError::InvalidOptions(
                "Chamfer maximum_samples_per_direction must be nonzero",
            ));
        }
        validate_mode_limits(self.resource_limits)?;
        Ok(self)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointCloudDistanceStatus {
    Retained,
    RejectedByDistance,
    RejectedByTrimming,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointCloudDistanceProvenance {
    pub source_index: usize,
    pub target_index: usize,
    pub distance: f64,
    pub status: PointCloudDistanceStatus,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DirectionalChamferReport {
    pub sampled_source_points: usize,
    pub retained_correspondences: usize,
    pub rejected_by_distance: usize,
    pub rejected_by_trimming: usize,
    pub mean_squared_distance: f64,
    pub root_mean_square_distance: f64,
    pub maximum_distance: f64,
    pub correspondences: Vec<PointCloudDistanceProvenance>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TrimmedChamferReport {
    pub symmetric_mean_squared_distance: f64,
    pub symmetric_root_mean_square_distance: f64,
    pub source_to_target: DirectionalChamferReport,
    pub target_to_source: DirectionalChamferReport,
}

/// Computes a symmetric, exact-nearest-neighbor trimmed Chamfer metric.
pub fn trimmed_point_cloud_chamfer(
    source: &[Vec3],
    target: &[Vec3],
    options: TrimmedChamferOptions,
) -> RegistrationResult<TrimmedChamferReport> {
    let options = options.validate()?;
    validate_count_limit(
        "source points",
        source.len(),
        options.resource_limits.maximum_source_points,
    )?;
    validate_count_limit(
        "target points",
        target.len(),
        options.resource_limits.maximum_target_points,
    )?;
    let prepared_source = PreparedRegistrationPointCloud::new_with_limits(
        source,
        limits_for_source_cloud(options.resource_limits),
    )?;
    let prepared_target =
        PreparedRegistrationPointCloud::new_with_limits(target, options.resource_limits)?;
    trimmed_point_cloud_chamfer_prepared(&prepared_source, &prepared_target, options)
}

/// Prepared/prepared variant for repeated Chamfer evaluation.
pub fn trimmed_point_cloud_chamfer_prepared(
    source: &PreparedRegistrationPointCloud,
    target: &PreparedRegistrationPointCloud,
    options: TrimmedChamferOptions,
) -> RegistrationResult<TrimmedChamferReport> {
    let options = options.validate()?;
    let source_to_target = directional_chamfer(source, target, options)?;
    let target_to_source = directional_chamfer(target, source, options)?;
    let symmetric_mean_squared_distance =
        0.5 * (source_to_target.mean_squared_distance + target_to_source.mean_squared_distance);
    Ok(TrimmedChamferReport {
        symmetric_mean_squared_distance,
        symmetric_root_mean_square_distance: symmetric_mean_squared_distance.sqrt(),
        source_to_target,
        target_to_source,
    })
}

/// Deterministic Gaussian soft k-nearest correspondence controls.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftKnnIcpOptions {
    pub rigid: RigidIcpOptions,
    pub neighbors: usize,
    pub gaussian_sigma: f64,
    pub capture_neighbor_provenance: bool,
    pub resource_limits: RegistrationModeResourceLimits,
}

impl Default for SoftKnnIcpOptions {
    fn default() -> Self {
        Self {
            rigid: RigidIcpOptions::default(),
            neighbors: 4,
            gaussian_sigma: 0.05,
            capture_neighbor_provenance: true,
            resource_limits: RegistrationModeResourceLimits::default(),
        }
    }
}

impl SoftKnnIcpOptions {
    pub(crate) fn validate(mut self) -> RegistrationResult<Self> {
        self.rigid = self.rigid.validate()?;
        validate_mode_limits(self.resource_limits)?;
        if self.neighbors == 0 {
            return Err(RegistrationError::InvalidOptions(
                "soft k-NN neighbors must be nonzero",
            ));
        }
        validate_count_limit(
            "soft k-NN neighbors",
            self.neighbors,
            self.resource_limits.maximum_neighbors,
        )?;
        if !self.gaussian_sigma.is_finite() || self.gaussian_sigma <= 0.0 {
            return Err(RegistrationError::InvalidOptions(
                "gaussian_sigma must be finite and positive",
            ));
        }
        let inverse_two_variance = 0.5 / (self.gaussian_sigma * self.gaussian_sigma);
        if !inverse_two_variance.is_finite() {
            return Err(RegistrationError::InvalidOptions(
                "gaussian_sigma is too small for finite f64 weighting",
            ));
        }
        Ok(self)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftKnnNeighborProvenance {
    pub target_index: usize,
    pub distance: f64,
    pub normalized_gaussian_weight: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SoftKnnCorrespondenceProvenance {
    pub source_index: usize,
    pub source_world: Vec3,
    pub soft_target: Vec3,
    pub residual_distance: f64,
    pub robust_weight: f64,
    pub status: IcpCorrespondenceStatus,
    pub neighbors: Vec<SoftKnnNeighborProvenance>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SoftKnnIcpReport {
    pub termination: IcpTermination,
    pub iterations: Vec<IcpIteration>,
    pub source_point_count: usize,
    pub sampled_point_count: usize,
    pub final_root_mean_square_error: f64,
    pub final_correspondences: Vec<SoftKnnCorrespondenceProvenance>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SoftKnnIcpResult {
    pub transform: Mat4,
    pub report: SoftKnnIcpReport,
}

pub fn register_points_soft_knn_prepared(
    source_points: &[Vec3],
    target: &PreparedRegistrationPointCloud,
    options: SoftKnnIcpOptions,
) -> RegistrationResult<SoftKnnIcpResult> {
    register_points_soft_knn_impl(source_points, target, options)
}

pub fn register_points_soft_knn(
    source_points: &[Vec3],
    target_points: &[Vec3],
    options: SoftKnnIcpOptions,
) -> RegistrationResult<SoftKnnIcpResult> {
    let options = options.validate()?;
    let target =
        PreparedRegistrationPointCloud::new_with_limits(target_points, options.resource_limits)?;
    register_points_soft_knn_impl(source_points, &target, options)
}

#[derive(Clone, Copy, Debug)]
struct SoftCandidate {
    source_index: usize,
    source_world: [f64; 3],
    soft_target: [f64; 3],
    distance_squared: f64,
}

/// Controls OBB/PCA coarse candidate generation and exact Chamfer symmetry
/// disambiguation. When scale estimation is enabled every candidate remains a
/// finite proper similarity with strictly positive uniform scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObbCoarseAlignmentOptions {
    pub estimate_uniform_scale: bool,
    pub minimum_scale: f64,
    pub maximum_scale: f64,
    pub trim_fraction: f32,
    pub maximum_samples_per_direction: Option<usize>,
    pub resource_limits: RegistrationModeResourceLimits,
}

impl Default for ObbCoarseAlignmentOptions {
    fn default() -> Self {
        Self {
            estimate_uniform_scale: false,
            minimum_scale: 0.01,
            maximum_scale: 100.0,
            trim_fraction: 0.9,
            maximum_samples_per_direction: Some(16_384),
            resource_limits: RegistrationModeResourceLimits::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObbAlignmentCandidate {
    pub candidate_index: usize,
    pub transform: Mat4,
    pub uniform_scale: f64,
    pub symmetric_trimmed_root_mean_square_distance: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ObbCoarseAlignmentResult {
    pub transform: Mat4,
    pub uniform_scale: f64,
    pub selected_candidate: usize,
    pub candidates: Vec<ObbAlignmentCandidate>,
}

pub fn align_point_clouds_obb_coarse(
    source: &[Vec3],
    target: &[Vec3],
    options: ObbCoarseAlignmentOptions,
) -> RegistrationResult<ObbCoarseAlignmentResult> {
    align_point_clouds_obb_coarse_impl(source, target, options)
}

#[derive(Clone, Copy, Debug)]
struct Correspondence {
    source_index: usize,
    source_world_f64: [f64; 3],
    target_triangle: u32,
    target_barycentric: Vec3,
    target_barycentric_f64: [f64; 3],
    target_position: Vec3,
    target_position_f64: [f64; 3],
    distance_squared: f64,
}

impl Correspondence {
    fn distance(self) -> f64 {
        self.distance_squared.sqrt()
    }

    fn provenance(
        self,
        robust_kernel: RobustKernel,
        status: IcpCorrespondenceStatus,
    ) -> IcpCorrespondenceProvenance {
        IcpCorrespondenceProvenance {
            source_index: self.source_index,
            target_triangle: self.target_triangle,
            target_barycentric: self.target_barycentric,
            target_barycentric_f64: self.target_barycentric_f64,
            target_position: self.target_position,
            target_position_f64: self.target_position_f64,
            distance: self.distance(),
            robust_weight: robust_kernel.weight(self.distance()),
            status,
        }
    }
}

#[derive(Debug)]
struct CorrespondenceSelection {
    retained: Vec<Correspondence>,
    distance_candidates: usize,
    rejected_by_distance: usize,
    rejected_by_trimming: usize,
    positive_weight_correspondences: usize,
    zero_weight_correspondences: usize,
    root_mean_square_error: f64,
    median_error: f64,
    maximum_error: f64,
    provenance: Vec<IcpCorrespondenceProvenance>,
}

fn select_correspondences(
    source_points: &[Vec3],
    sample_indices: &[usize],
    transform: Mat4,
    target: &PreparedRegistrationSurface,
    options: RigidIcpOptions,
    iteration: usize,
    capture_provenance: bool,
    seeds: &mut [u32],
) -> RegistrationResult<CorrespondenceSelection> {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    let parallel = sample_indices.len() >= PARALLEL_CORRESPONDENCE_THRESHOLD;
    #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
    let parallel = false;
    let samples = target.project_samples(
        source_points,
        sample_indices,
        transform,
        iteration,
        seeds,
        parallel,
        None,
    )?;
    let mut candidates = try_vec_with_capacity(sample_indices.len(), "distance candidates")?;
    let mut distance_rejected = if capture_provenance {
        try_vec_with_capacity(sample_indices.len(), "distance-rejected provenance")?
    } else {
        Vec::new()
    };
    for (sample, entry) in samples.into_iter().enumerate() {
        let (source_world_f64, closest) = (entry.world, entry.projection);
        if closest.triangle == u32::MAX
            || !closest.position.iter().all(|value| value.is_finite())
            || !closest.distance_squared.is_finite()
        {
            return Err(RegistrationError::NoUsableCorrespondences { iteration });
        }
        let target_position = vec3_from_f64(closest.position)
            .ok_or(RegistrationError::NoUsableCorrespondences { iteration })?;
        let target_barycentric = vec3_from_f64(closest.barycentric)
            .ok_or(RegistrationError::NoUsableCorrespondences { iteration })?;
        let correspondence = Correspondence {
            source_index: sample_indices[sample],
            source_world_f64,
            target_triangle: closest.triangle,
            target_barycentric,
            target_barycentric_f64: closest.barycentric,
            target_position,
            target_position_f64: closest.position,
            distance_squared: closest.distance_squared,
        };
        if correspondence.distance() <= options.maximum_correspondence_distance {
            candidates.push(correspondence);
        } else if capture_provenance {
            distance_rejected.push(correspondence);
        }
    }
    let distance_candidates = candidates.len();
    let rejected_by_distance = sample_indices.len() - distance_candidates;
    if distance_candidates == 0 {
        return Err(RegistrationError::NoUsableCorrespondences { iteration });
    }
    sort_by_key_then_source(&mut candidates, |candidate| {
        (candidate.distance_squared, candidate.source_index)
    })?;
    let retained_count = ((distance_candidates as f64) * f64::from(options.trim_fraction))
        .ceil()
        .min(distance_candidates as f64) as usize;
    if retained_count < options.minimum_correspondences {
        return Err(RegistrationError::InsufficientCorrespondences {
            required: options.minimum_correspondences,
            found: retained_count,
        });
    }
    let rejected_by_trimming = distance_candidates - retained_count;
    let mut trimmed = try_vec_with_capacity(rejected_by_trimming, "trimmed correspondences")?;
    trimmed.extend(candidates.drain(retained_count..));

    let mut total_weight = 0.0_f64;
    let mut squared_error = 0.0_f64;
    let mut errors = try_vec_with_capacity(candidates.len(), "retained correspondence errors")?;
    let mut zero_weight_correspondences = 0;
    for correspondence in &candidates {
        let error = correspondence.distance();
        let weight = options.robust_kernel.weight(error);
        zero_weight_correspondences += usize::from(weight == 0.0);
        total_weight += weight;
        squared_error += weight * error * error;
        errors.push(error);
    }
    let positive_weight_correspondences = candidates.len() - zero_weight_correspondences;
    if positive_weight_correspondences < options.minimum_correspondences {
        return Err(RegistrationError::InsufficientCorrespondences {
            required: options.minimum_correspondences,
            found: positive_weight_correspondences,
        });
    }
    let median_error = if errors.len() & 1 == 0 {
        (errors[errors.len() / 2 - 1] + errors[errors.len() / 2]) * 0.5
    } else {
        errors[errors.len() / 2]
    };
    let maximum_error = errors.last().copied().unwrap_or(0.0);
    let mut provenance = if capture_provenance {
        try_vec_with_capacity(sample_indices.len(), "final correspondence provenance")?
    } else {
        Vec::new()
    };
    if capture_provenance {
        provenance.extend(distance_rejected.into_iter().map(|correspondence| {
            correspondence.provenance(
                options.robust_kernel,
                IcpCorrespondenceStatus::RejectedByDistance,
            )
        }));
        provenance.extend(trimmed.into_iter().map(|correspondence| {
            correspondence.provenance(
                options.robust_kernel,
                IcpCorrespondenceStatus::RejectedByTrimming,
            )
        }));
        provenance.extend(candidates.iter().copied().map(|correspondence| {
            let status = if options.robust_kernel.weight(correspondence.distance()) == 0.0 {
                IcpCorrespondenceStatus::RetainedZeroWeight
            } else {
                IcpCorrespondenceStatus::RetainedPositiveWeight
            };
            correspondence.provenance(options.robust_kernel, status)
        }));
        provenance.sort_unstable_by_key(|correspondence| correspondence.source_index);
    }
    Ok(CorrespondenceSelection {
        retained: candidates,
        distance_candidates,
        rejected_by_distance,
        rejected_by_trimming,
        positive_weight_correspondences,
        zero_weight_correspondences,
        root_mean_square_error: (squared_error / total_weight).sqrt(),
        median_error,
        maximum_error,
        provenance,
    })
}

fn select_point_plane_correspondences(
    source_points: &[Vec3],
    sample_indices: &[usize],
    transform: Mat4,
    target: &PreparedRegistrationSurface,
    options: PointToPlaneIcpOptions,
    iteration: usize,
    capture_provenance: bool,
    seeds: &mut [u32],
) -> RegistrationResult<PointPlaneSelection> {
    let mut candidates = try_vec_with_capacity(sample_indices.len(), "point-to-plane candidates")?;
    let mut rejected = if capture_provenance {
        try_vec_with_capacity(sample_indices.len(), "point-to-plane rejected candidates")?
    } else {
        Vec::new()
    };
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    let parallel = options.parallel_correspondence_search
        && sample_indices.len() >= PARALLEL_CORRESPONDENCE_THRESHOLD;
    #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
    let parallel = false;
    let samples = target.project_samples(
        source_points,
        sample_indices,
        transform,
        iteration,
        seeds,
        parallel,
        Some(options.normal_policy),
    )?;
    let mut missing_normals = 0_usize;
    for (&source_index, entry) in sample_indices.iter().zip(samples) {
        let (source_world_f64, projection) = (entry.world, entry.projection);
        let Some(normal) = entry.normal else {
            missing_normals += 1;
            continue;
        };
        let target_position = vec3_from_f64(projection.position)
            .ok_or(RegistrationError::NoUsableCorrespondences { iteration })?;
        let target_barycentric = vec3_from_f64(projection.barycentric)
            .ok_or(RegistrationError::NoUsableCorrespondences { iteration })?;
        let correspondence = Correspondence {
            source_index,
            source_world_f64,
            target_triangle: projection.triangle,
            target_barycentric,
            target_barycentric_f64: projection.barycentric,
            target_position,
            target_position_f64: projection.position,
            distance_squared: projection.distance_squared,
        };
        let candidate = PointPlaneCandidate {
            correspondence,
            normal,
            signed_distance: dot3(subtract3(source_world_f64, projection.position), normal),
        };
        if correspondence.distance() <= options.rigid.maximum_correspondence_distance {
            candidates.push(candidate);
        } else if capture_provenance {
            rejected.push(candidate);
        }
    }
    if candidates.is_empty() && missing_normals != 0 {
        return Err(RegistrationError::MissingTargetNormals);
    }
    let distance_candidates = candidates.len();
    let rejected_by_distance = sample_indices.len() - distance_candidates - missing_normals;
    sort_by_key_then_source(&mut candidates, |candidate| {
        (candidate.signed_distance.abs(), candidate.correspondence.source_index)
    })?;
    let retained_count = ((candidates.len() as f64) * f64::from(options.rigid.trim_fraction))
        .ceil()
        .min(candidates.len() as f64) as usize;
    let required = 6.max(options.rigid.minimum_correspondences);
    if retained_count < required {
        return Err(RegistrationError::InsufficientCorrespondences {
            required,
            found: retained_count,
        });
    }
    let mut trimmed = if capture_provenance {
        try_vec_with_capacity(
            candidates.len() - retained_count,
            "trimmed point-to-plane candidates",
        )?
    } else {
        Vec::new()
    };
    if capture_provenance {
        trimmed.extend_from_slice(&candidates[retained_count..]);
    }
    candidates.truncate(retained_count);
    let mut total_weight = 0.0;
    let mut squared_error = 0.0;
    let mut zero_weight_correspondences = 0;
    for candidate in &candidates {
        let error = candidate.signed_distance.abs();
        let weight = options.rigid.robust_kernel.weight(error);
        zero_weight_correspondences += usize::from(weight == 0.0);
        total_weight += weight;
        squared_error += weight * error * error;
    }
    let positive_weight_correspondences = candidates.len() - zero_weight_correspondences;
    if positive_weight_correspondences < required || total_weight == 0.0 {
        return Err(RegistrationError::InsufficientCorrespondences {
            required,
            found: positive_weight_correspondences,
        });
    }
    let mut provenance = if capture_provenance {
        try_vec_with_capacity(sample_indices.len(), "point-to-plane provenance")?
    } else {
        Vec::new()
    };
    if capture_provenance {
        let make = |candidate: PointPlaneCandidate, status| {
            let mut surface = candidate
                .correspondence
                .provenance(options.rigid.robust_kernel, status);
            surface.robust_weight = options
                .rigid
                .robust_kernel
                .weight(candidate.signed_distance.abs());
            PointToPlaneCorrespondence {
                surface,
                target_normal: Vec3::from_array(candidate.normal.map(|value| value as f32)),
                signed_plane_distance: candidate.signed_distance,
            }
        };
        provenance.extend(
            rejected
                .into_iter()
                .map(|candidate| make(candidate, IcpCorrespondenceStatus::RejectedByDistance)),
        );
        provenance.extend(
            trimmed
                .into_iter()
                .map(|candidate| make(candidate, IcpCorrespondenceStatus::RejectedByTrimming)),
        );
        provenance.extend(candidates.iter().copied().map(|candidate| {
            let status = if options
                .rigid
                .robust_kernel
                .weight(candidate.signed_distance.abs())
                == 0.0
            {
                IcpCorrespondenceStatus::RetainedZeroWeight
            } else {
                IcpCorrespondenceStatus::RetainedPositiveWeight
            };
            make(candidate, status)
        }));
        provenance.sort_unstable_by_key(|entry| entry.surface.source_index);
    }
    Ok(PointPlaneSelection {
        retained: candidates,
        distance_candidates,
        rejected_by_distance: rejected_by_distance + missing_normals,
        rejected_by_trimming: distance_candidates - retained_count,
        positive_weight_correspondences,
        zero_weight_correspondences,
        root_mean_square_error: (squared_error / total_weight).sqrt(),
        provenance,
    })
}

/// The rows are (p × n / u, n) for the target's
/// [`point_to_plane_length_unit`] u, a power of two, so the unknowns are
/// (u ω, t); dividing by u is exact, and u = 1 leaves every operation as it
/// was.
fn solve_point_to_plane_step(
    correspondences: &[PointPlaneCandidate],
    options: PointToPlaneIcpOptions,
    length_unit: f64,
) -> RegistrationResult<PointPlaneStep> {
    let inverse_unit = length_unit.recip();
    let mut normal = [[0.0_f64; 6]; 6];
    let mut right = [0.0_f64; 6];
    for candidate in correspondences {
        let rotation = cross3(candidate.correspondence.source_world_f64, candidate.normal)
            .map(|value| value * inverse_unit);
        let row = [
            rotation[0],
            rotation[1],
            rotation[2],
            candidate.normal[0],
            candidate.normal[1],
            candidate.normal[2],
        ];
        let weight = options
            .rigid
            .robust_kernel
            .weight(candidate.signed_distance.abs());
        for i in 0..6 {
            right[i] -= weight * row[i] * candidate.signed_distance;
            for j in i..6 {
                normal[i][j] += weight * row[i] * row[j];
            }
        }
    }
    mirror_upper_triangle(&mut normal);
    let scale = normal
        .iter()
        .flatten()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max);
    if !scale.is_finite() || scale == 0.0 {
        return Err(RegistrationError::DegeneratePointToPlaneConstraints);
    }
    let eigenvalues = sorted_symmetric_eigenvalues(normal)?;
    if eigenvalues[5] <= eigenvalues[0] * options.rank_tolerance {
        return Err(RegistrationError::DegeneratePointToPlaneConstraints);
    }
    let damping = options.damping * scale;
    for (index, row) in normal.iter_mut().enumerate() {
        row[index] += damping;
    }
    let solution = solve_linear_system(normal, right, options.rank_tolerance * scale)?;
    Ok(PointPlaneStep {
        rotation_vector: [solution[0], solution[1], solution[2]].map(|value| value * inverse_unit),
        translation: [solution[3], solution[4], solution[5]],
    })
}

/// [`PointToPlaneSolve::V2CentredRows`]: rows ((p - c) x n, n) about the
/// robust-weighted source mean c, columns scaled by powers of two s_j with
/// s_j^2 <= A'_jj < 4 s_j^2, the rank test, damping and pivot floor on the
/// scaled system E = S^-1 A' S^-1, and the solution mapped back:
/// x' = S^-1 y, rotation = x'[0..3], and the update rotates about c, so
/// t = x'[3..6] - (R c - c). Every scaling is by a power of two, so it is
/// exact.
fn solve_point_to_plane_step_centred(
    correspondences: &[PointPlaneCandidate],
    options: PointToPlaneIcpOptions,
) -> RegistrationResult<PointPlaneStep> {
    let kernel = options.rigid.robust_kernel;
    let mut weight_sum = 0.0_f64;
    let mut weighted_sum = [0.0_f64; 3];
    for candidate in correspondences {
        let weight = kernel.weight(candidate.signed_distance.abs());
        let point = candidate.correspondence.source_world_f64;
        weight_sum += weight;
        for axis in 0..3 {
            weighted_sum[axis] += weight * point[axis];
        }
    }
    if !(weight_sum.is_finite() && weight_sum > 0.0) {
        return Err(RegistrationError::DegeneratePointToPlaneConstraints);
    }
    let centre = weighted_sum.map(|value| value / weight_sum);
    let mut normal = [[0.0_f64; 6]; 6];
    let mut right = [0.0_f64; 6];
    for candidate in correspondences {
        let point = candidate.correspondence.source_world_f64;
        let rotation = cross3(
            [
                point[0] - centre[0],
                point[1] - centre[1],
                point[2] - centre[2],
            ],
            candidate.normal,
        );
        let row = [
            rotation[0],
            rotation[1],
            rotation[2],
            candidate.normal[0],
            candidate.normal[1],
            candidate.normal[2],
        ];
        let weight = kernel.weight(candidate.signed_distance.abs());
        for i in 0..6 {
            right[i] -= weight * row[i] * candidate.signed_distance;
            for j in i..6 {
                normal[i][j] += weight * row[i] * row[j];
            }
        }
    }
    mirror_upper_triangle(&mut normal);
    let mut inverse_scale = [0.0_f64; 6];
    for (column, inverse) in inverse_scale.iter_mut().enumerate() {
        *inverse = power_of_two_inverse_root(normal[column][column])
            .ok_or(RegistrationError::DegeneratePointToPlaneConstraints)?;
    }
    for (row, values) in normal.iter_mut().enumerate() {
        for (column, value) in values.iter_mut().enumerate() {
            *value = *value * inverse_scale[row] * inverse_scale[column];
        }
        right[row] *= inverse_scale[row];
    }
    let scale = normal
        .iter()
        .flatten()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max);
    if !scale.is_finite() || scale == 0.0 {
        return Err(RegistrationError::DegeneratePointToPlaneConstraints);
    }
    let eigenvalues = sorted_symmetric_eigenvalues(normal)?;
    if eigenvalues[5] <= eigenvalues[0] * options.rank_tolerance {
        return Err(RegistrationError::DegeneratePointToPlaneConstraints);
    }
    let damping = options.damping * scale;
    for (index, row) in normal.iter_mut().enumerate() {
        row[index] += damping;
    }
    let solution = solve_linear_system(normal, right, options.rank_tolerance * scale)?;
    let unscaled: [f64; 6] = std::array::from_fn(|index| solution[index] * inverse_scale[index]);
    if !unscaled.iter().all(|value| value.is_finite()) {
        return Err(RegistrationError::UnrepresentableTransform);
    }
    let rotation_vector = [unscaled[0], unscaled[1], unscaled[2]];
    // The update rotates about the centre, x = R (p - c) + c + t', so its
    // translation is t' - (R c - c) with the rotation the update applies.
    let delta = twist_rotation_delta(rotation_vector, centre)?;
    let translation: [f64; 3] = std::array::from_fn(|axis| unscaled[3 + axis] - delta[axis]);
    if !translation.iter().all(|value| value.is_finite()) {
        return Err(RegistrationError::UnrepresentableTransform);
    }
    Ok(PointPlaneStep {
        rotation_vector,
        translation,
    })
}

/// R p - p in f64 for the rotation [`rigid_transform_from_twist`] builds
/// from `rotation_vector` (its f32 quaternion), without the cancellation of
/// subtracting p from R p.
fn twist_rotation_delta(
    rotation_vector: [f64; 3],
    point: [f64; 3],
) -> RegistrationResult<[f64; 3]> {
    let angle = distance_f64(rotation_vector, [0.0; 3]);
    if angle == 0.0 {
        return Ok([0.0; 3]);
    }
    let axis = checked_vec3(rotation_vector)?.normalize();
    let rotation = Quat::from_axis_angle(axis, angle as f32);
    let vector = [rotation.x, rotation.y, rotation.z].map(f64::from);
    let twice = cross3(vector, point).map(|value| 2.0 * value);
    let outer = cross3(vector, twice);
    let w = f64::from(rotation.w);
    Ok(std::array::from_fn(|axis| w * twice[axis] + outer[axis]))
}

/// 2^-k for the power of two 2^k with 4^k <= `value` < 4^(k+1), or `None`
/// for a value that is not finite and positive. Subnormal values are
/// handled exactly.
fn power_of_two_inverse_root(value: f64) -> Option<f64> {
    if !(value.is_finite() && value > 0.0) {
        return None;
    }
    let bits = value.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    let exponent = if biased == 0 {
        // Subnormal: the mantissa times 2^-1074.
        63 - (bits & ((1_u64 << 52) - 1)).leading_zeros() as i32 - 1074
    } else {
        biased - 1023
    };
    let half = exponent.div_euclid(2);
    // half lies in [-537, 511], so 2^-half is a normal f64.
    Some(f64::from_bits(((1023 - half) as u64) << 52))
}

fn fixed_point_plane_rms(
    correspondences: &[PointPlaneCandidate],
    update: Mat4,
    robust_kernel: RobustKernel,
) -> f64 {
    let mut weighted_squared_error = 0.0;
    let mut total_weight = 0.0;
    for candidate in correspondences {
        let updated = transform_point_array_f64(update, candidate.correspondence.source_world_f64);
        let error = dot3(
            subtract3(updated, candidate.correspondence.target_position_f64),
            candidate.normal,
        );
        let weight = robust_kernel.weight(candidate.signed_distance.abs());
        weighted_squared_error += weight * error * error;
        total_weight += weight;
    }
    (weighted_squared_error / total_weight).sqrt()
}

fn rigid_transform_from_twist(
    rotation_vector: [f64; 3],
    translation: [f64; 3],
) -> RegistrationResult<Mat4> {
    let angle = distance_f64(rotation_vector, [0.0; 3]);
    let rotation = if angle == 0.0 {
        Quat::IDENTITY
    } else {
        let axis = checked_vec3(rotation_vector)?.normalize();
        Quat::from_axis_angle(axis, angle as f32)
    };
    let result = Mat4::from_rotation_translation(rotation, checked_vec3(translation)?);
    validate_generated_transform(result)?;
    Ok(result)
}

fn solve_linear_system<const N: usize>(
    mut matrix: [[f64; N]; N],
    mut right: [f64; N],
    minimum_pivot: f64,
) -> RegistrationResult<[f64; N]> {
    for column in 0..N {
        let pivot = (column..N)
            .max_by(|&left, &right_index| {
                matrix[left][column]
                    .abs()
                    .total_cmp(&matrix[right_index][column].abs())
                    .then_with(|| right_index.cmp(&left))
            })
            .unwrap_or(column);
        if matrix[pivot][column].abs() <= minimum_pivot {
            return Err(RegistrationError::DegeneratePointToPlaneConstraints);
        }
        matrix.swap(column, pivot);
        right.swap(column, pivot);
        let inverse = matrix[column][column].recip();
        for value in &mut matrix[column][column..] {
            *value *= inverse;
        }
        right[column] *= inverse;
        let pivot_row = matrix[column];
        for row in 0..N {
            if row == column {
                continue;
            }
            let factor = matrix[row][column];
            for (offset, value) in matrix[row][column..].iter_mut().enumerate() {
                *value -= factor * pivot_row[column + offset];
            }
            right[row] -= factor * right[column];
        }
    }
    right
        .iter()
        .all(|value| value.is_finite())
        .then_some(right)
        .ok_or(RegistrationError::UnrepresentableTransform)
}

fn directional_chamfer(
    source: &PreparedRegistrationPointCloud,
    target: &PreparedRegistrationPointCloud,
    options: TrimmedChamferOptions,
) -> RegistrationResult<DirectionalChamferReport> {
    validate_count_limit(
        "source points",
        source.point_count(),
        options.resource_limits.maximum_source_points,
    )?;
    validate_count_limit(
        "target points",
        target.point_count(),
        options.resource_limits.maximum_target_points,
    )?;
    let indices = sample_indices(source.point_count(), options.maximum_samples_per_direction)?;
    validate_count_limit(
        "Chamfer samples",
        indices.len(),
        options.resource_limits.maximum_samples,
    )?;
    if options.capture_provenance {
        validate_count_limit(
            "report correspondences",
            indices.len(),
            options.resource_limits.maximum_report_correspondences,
        )?;
    }
    let workspace = checked_sum_bytes(&[
        checked_bytes::<PointCloudDistanceProvenance>(indices.len())?,
        checked_bytes::<usize>(indices.len())?,
    ])?;
    validate_count_limit(
        "Chamfer workspace bytes",
        workspace,
        options.resource_limits.maximum_workspace_bytes,
    )?;
    let mut correspondences =
        try_vec_with_capacity(indices.len(), "Chamfer directional correspondences")?;
    correspondences.resize(
        indices.len(),
        PointCloudDistanceProvenance {
            source_index: 0,
            target_index: 0,
            distance: f64::INFINITY,
            status: PointCloudDistanceStatus::Retained,
        },
    );
    let query = |source_index: usize| {
        let neighbor = target.closest(source.points[source_index]);
        PointCloudDistanceProvenance {
            source_index,
            target_index: neighbor.point_index as usize,
            distance: neighbor.distance_squared.sqrt(),
            status: PointCloudDistanceStatus::Retained,
        }
    };
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if options.parallel_correspondence_search && indices.len() >= PARALLEL_CORRESPONDENCE_THRESHOLD
    {
        correspondences
            .par_iter_mut()
            .zip(indices.par_iter())
            .for_each(|(output, &source_index)| *output = query(source_index));
    } else {
        for (output, &source_index) in correspondences.iter_mut().zip(&indices) {
            *output = query(source_index);
        }
    }
    #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
    for (output, &source_index) in correspondences.iter_mut().zip(&indices) {
        *output = query(source_index);
    }
    correspondences.sort_unstable_by(|left, right| {
        left.distance
            .total_cmp(&right.distance)
            .then_with(|| left.source_index.cmp(&right.source_index))
            .then_with(|| left.target_index.cmp(&right.target_index))
    });
    let distance_candidates =
        correspondences.partition_point(|entry| entry.distance <= options.maximum_distance);
    for entry in &mut correspondences[distance_candidates..] {
        entry.status = PointCloudDistanceStatus::RejectedByDistance;
    }
    if distance_candidates == 0 {
        return Err(RegistrationError::NoUsableCorrespondences { iteration: 0 });
    }
    let retained_count = ((distance_candidates as f64) * f64::from(options.trim_fraction))
        .ceil()
        .min(distance_candidates as f64) as usize;
    for entry in &mut correspondences[retained_count..distance_candidates] {
        entry.status = PointCloudDistanceStatus::RejectedByTrimming;
    }
    let retained = &correspondences[..retained_count];
    let mean_squared_distance = retained
        .iter()
        .map(|entry| entry.distance * entry.distance)
        .sum::<f64>()
        / retained_count as f64;
    let maximum_distance = retained.last().map_or(0.0, |entry| entry.distance);
    let sampled_source_points = correspondences.len();
    let rejected_by_distance = sampled_source_points - distance_candidates;
    if options.capture_provenance {
        correspondences.sort_unstable_by_key(|entry| entry.source_index);
    } else {
        correspondences.clear();
    }
    Ok(DirectionalChamferReport {
        sampled_source_points,
        retained_correspondences: retained_count,
        rejected_by_distance,
        rejected_by_trimming: distance_candidates - retained_count,
        mean_squared_distance,
        root_mean_square_distance: mean_squared_distance.sqrt(),
        maximum_distance,
        correspondences,
    })
}

fn register_points_soft_knn_impl(
    source_points: &[Vec3],
    target: &PreparedRegistrationPointCloud,
    options: SoftKnnIcpOptions,
) -> RegistrationResult<SoftKnnIcpResult> {
    let options = options.validate()?;
    validate_count_limit(
        "source points",
        source_points.len(),
        options.resource_limits.maximum_source_points,
    )?;
    validate_count_limit(
        "target points",
        target.point_count(),
        options.resource_limits.maximum_target_points,
    )?;
    validate_points(source_points, RegistrationPointSet::Source)?;
    let sample_indices = sample_indices(source_points.len(), options.rigid.maximum_samples)?;
    validate_count_limit(
        "source samples",
        sample_indices.len(),
        options.resource_limits.maximum_samples,
    )?;
    validate_count_limit(
        "report correspondences",
        sample_indices.len(),
        options.resource_limits.maximum_report_correspondences,
    )?;
    if sample_indices.len() < options.rigid.minimum_correspondences {
        return Err(RegistrationError::InsufficientCorrespondences {
            required: options.rigid.minimum_correspondences,
            found: sample_indices.len(),
        });
    }
    let k = options.neighbors.min(target.point_count());
    let workspace = checked_sum_bytes(&[
        checked_bytes::<SoftCandidate>(sample_indices.len())?,
        checked_bytes::<PointNeighbor>(k)?,
        checked_bytes::<[f64; 3]>(sample_indices.len())?
            .checked_mul(2)
            .ok_or(RegistrationError::AllocationFailed {
                context: "soft k-NN fit workspace bytes",
            })?,
        checked_bytes::<f64>(sample_indices.len())?,
        checked_bytes::<SoftKnnCorrespondenceProvenance>(sample_indices.len())?,
        checked_bytes::<SoftKnnNeighborProvenance>(sample_indices.len().checked_mul(k).ok_or(
            RegistrationError::AllocationFailed {
                context: "soft k-NN provenance count",
            },
        )?)?,
    ])?;
    validate_count_limit(
        "soft k-NN workspace bytes",
        workspace,
        options.resource_limits.maximum_workspace_bytes,
    )?;

    let mut transform = options.rigid.initial_transform;
    let mut iterations =
        try_vec_with_capacity(options.rigid.maximum_iterations, "soft k-NN iterations")?;
    let mut termination = IcpTermination::MaximumIterations;
    for iteration in 0..options.rigid.maximum_iterations {
        let selection = select_soft_knn_correspondences(
            source_points,
            &sample_indices,
            transform,
            target,
            options,
            iteration,
            false,
        )?;
        let mut source =
            try_vec_with_capacity(selection.retained.len(), "soft k-NN retained source")?;
        let mut targets =
            try_vec_with_capacity(selection.retained.len(), "soft k-NN retained targets")?;
        let mut weights =
            try_vec_with_capacity(selection.retained.len(), "soft k-NN robust weights")?;
        for candidate in &selection.retained {
            source.push(candidate.source_world);
            targets.push(candidate.soft_target);
            weights.push(
                options
                    .rigid
                    .robust_kernel
                    .weight(candidate.distance_squared.sqrt()),
            );
        }
        let fit = fit_rigid_correspondences_impl(
            FitPoints::F64(&source),
            FitPoints::F64(&targets),
            FitWeights::F64(&weights),
            RigidFitOptions {
                reflection_handling: options.rigid.reflection_handling,
                degeneracy_tolerance: options.rigid.degeneracy_tolerance,
            },
        )?;
        let translation_step = vector_length_f64(fit.transform.w_axis.truncate());
        let rotation_step_radians = rotation_angle(fit.transform);
        transform = compose_rigid_transforms(fit.transform, transform)?;
        iterations.push(IcpIteration {
            iteration,
            distance_candidates: selection.distance_candidates,
            retained_correspondences: selection.retained.len(),
            rejected_by_distance: selection.rejected_by_distance,
            rejected_by_trimming: selection.rejected_by_trimming,
            zero_weight_correspondences: selection.zero_weight_correspondences,
            positive_weight_correspondences: selection.positive_weight_correspondences,
            root_mean_square_error_before: selection.root_mean_square_error,
            root_mean_square_error_after: fit.root_mean_square_error,
            translation_step,
            rotation_step_radians,
            reflection_candidate: fit.reflection_candidate,
            reflection_indeterminate: fit.reflection_indeterminate,
        });
        let converged_step = translation_step <= options.rigid.translation_tolerance
            && rotation_step_radians <= options.rigid.rotation_tolerance_radians;
        let converged_error =
            fit.root_mean_square_error <= options.rigid.root_mean_square_tolerance;
        if converged_step || converged_error {
            termination = if converged_step {
                IcpTermination::ConvergedStep
            } else {
                IcpTermination::ConvergedError
            };
            break;
        }
    }
    let final_selection = select_soft_knn_correspondences(
        source_points,
        &sample_indices,
        transform,
        target,
        options,
        iterations.len(),
        true,
    )?;
    validate_generated_transform(transform)?;
    Ok(SoftKnnIcpResult {
        transform,
        report: SoftKnnIcpReport {
            termination,
            iterations,
            source_point_count: source_points.len(),
            sampled_point_count: sample_indices.len(),
            final_root_mean_square_error: final_selection.root_mean_square_error,
            final_correspondences: final_selection.provenance,
        },
    })
}

#[derive(Debug)]
struct SoftSelection {
    retained: Vec<SoftCandidate>,
    distance_candidates: usize,
    rejected_by_distance: usize,
    rejected_by_trimming: usize,
    positive_weight_correspondences: usize,
    zero_weight_correspondences: usize,
    root_mean_square_error: f64,
    provenance: Vec<SoftKnnCorrespondenceProvenance>,
}

fn select_soft_knn_correspondences(
    source_points: &[Vec3],
    sample_indices: &[usize],
    transform: Mat4,
    target: &PreparedRegistrationPointCloud,
    options: SoftKnnIcpOptions,
    iteration: usize,
    capture_provenance: bool,
) -> RegistrationResult<SoftSelection> {
    let k = options.neighbors.min(target.point_count());
    let mut nearest = try_vec_with_capacity(k, "soft k-NN query scratch")?;
    let mut candidates = try_vec_with_capacity(sample_indices.len(), "soft k-NN candidates")?;
    let mut rejected = if capture_provenance {
        try_vec_with_capacity(sample_indices.len(), "soft k-NN rejected candidates")?
    } else {
        Vec::new()
    };
    let mut provenance_neighbors = if capture_provenance {
        try_vec_with_capacity(sample_indices.len(), "soft k-NN neighbor provenance")?
    } else {
        Vec::new()
    };
    let inverse_two_variance = 0.5 / (options.gaussian_sigma * options.gaussian_sigma);
    for &source_index in sample_indices {
        let source_world = transform_point_f64(transform, source_points[source_index]);
        if !source_world.iter().all(|value| value.is_finite()) {
            return Err(RegistrationError::NonFiniteTransformedPoint {
                index: source_index,
                iteration,
            });
        }
        target.closest_k(source_world, k, &mut nearest)?;
        let baseline = nearest[0].distance_squared;
        let mut total_weight = 0.0;
        let mut soft_target = [0.0; 3];
        for neighbor in &nearest {
            let weight = (-(neighbor.distance_squared - baseline) * inverse_two_variance).exp();
            total_weight += weight;
            add_scaled(
                &mut soft_target,
                target.points[neighbor.point_index as usize],
                weight,
            );
        }
        if !total_weight.is_finite() || total_weight == 0.0 {
            return Err(RegistrationError::NoUsableCorrespondences { iteration });
        }
        for coordinate in &mut soft_target {
            *coordinate /= total_weight;
        }
        let distance_squared = squared_distance_f64(source_world, soft_target);
        let candidate = SoftCandidate {
            source_index,
            source_world,
            soft_target,
            distance_squared,
        };
        if capture_provenance {
            let mut entries = if options.capture_neighbor_provenance {
                try_vec_with_capacity(k, "soft k-NN neighbors for one sample")?
            } else {
                Vec::new()
            };
            if options.capture_neighbor_provenance {
                for neighbor in &nearest {
                    let weight = (-(neighbor.distance_squared - baseline) * inverse_two_variance)
                        .exp()
                        / total_weight;
                    entries.push(SoftKnnNeighborProvenance {
                        target_index: neighbor.point_index as usize,
                        distance: neighbor.distance_squared.sqrt(),
                        normalized_gaussian_weight: weight,
                    });
                }
            }
            provenance_neighbors.push((source_index, entries));
        }
        if distance_squared.sqrt() <= options.rigid.maximum_correspondence_distance {
            candidates.push(candidate);
        } else if capture_provenance {
            rejected.push(candidate);
        }
    }
    let distance_candidates = candidates.len();
    let rejected_by_distance = sample_indices.len() - distance_candidates;
    if candidates.is_empty() {
        return Err(RegistrationError::NoUsableCorrespondences { iteration });
    }
    candidates.sort_unstable_by(|left, right| {
        left.distance_squared
            .total_cmp(&right.distance_squared)
            .then_with(|| left.source_index.cmp(&right.source_index))
    });
    let retained_count = ((distance_candidates as f64) * f64::from(options.rigid.trim_fraction))
        .ceil()
        .min(distance_candidates as f64) as usize;
    if retained_count < options.rigid.minimum_correspondences {
        return Err(RegistrationError::InsufficientCorrespondences {
            required: options.rigid.minimum_correspondences,
            found: retained_count,
        });
    }
    let mut trimmed = if capture_provenance {
        try_vec_with_capacity(
            distance_candidates - retained_count,
            "soft k-NN trimmed candidates",
        )?
    } else {
        Vec::new()
    };
    if capture_provenance {
        trimmed.extend_from_slice(&candidates[retained_count..]);
    }
    candidates.truncate(retained_count);
    let mut total_weight = 0.0;
    let mut squared_error = 0.0;
    let mut zero_weight_correspondences = 0;
    for candidate in &candidates {
        let error = candidate.distance_squared.sqrt();
        let weight = options.rigid.robust_kernel.weight(error);
        total_weight += weight;
        squared_error += weight * candidate.distance_squared;
        zero_weight_correspondences += usize::from(weight == 0.0);
    }
    let positive_weight_correspondences = candidates.len() - zero_weight_correspondences;
    if positive_weight_correspondences < options.rigid.minimum_correspondences
        || total_weight == 0.0
    {
        return Err(RegistrationError::InsufficientCorrespondences {
            required: options.rigid.minimum_correspondences,
            found: positive_weight_correspondences,
        });
    }
    let mut provenance = if capture_provenance {
        try_vec_with_capacity(sample_indices.len(), "soft k-NN final provenance")?
    } else {
        Vec::new()
    };
    if capture_provenance {
        let mut neighbor_entries = |source_index: usize| {
            sample_indices
                .binary_search(&source_index)
                .ok()
                .map_or_else(Vec::new, |sample| {
                    std::mem::take(&mut provenance_neighbors[sample].1)
                })
        };
        let mut append = |candidate: SoftCandidate, status| -> RegistrationResult<()> {
            let error = candidate.distance_squared.sqrt();
            provenance.push(SoftKnnCorrespondenceProvenance {
                source_index: candidate.source_index,
                source_world: checked_vec3(candidate.source_world)?,
                soft_target: checked_vec3(candidate.soft_target)?,
                residual_distance: error,
                robust_weight: options.rigid.robust_kernel.weight(error),
                status,
                neighbors: neighbor_entries(candidate.source_index),
            });
            Ok(())
        };
        for candidate in rejected {
            append(candidate, IcpCorrespondenceStatus::RejectedByDistance)?;
        }
        for candidate in trimmed {
            append(candidate, IcpCorrespondenceStatus::RejectedByTrimming)?;
        }
        for &candidate in &candidates {
            let status = if options
                .rigid
                .robust_kernel
                .weight(candidate.distance_squared.sqrt())
                == 0.0
            {
                IcpCorrespondenceStatus::RetainedZeroWeight
            } else {
                IcpCorrespondenceStatus::RetainedPositiveWeight
            };
            append(candidate, status)?;
        }
        provenance.sort_unstable_by_key(|entry| entry.source_index);
    }
    Ok(SoftSelection {
        retained: candidates,
        distance_candidates,
        rejected_by_distance,
        rejected_by_trimming: distance_candidates - retained_count,
        positive_weight_correspondences,
        zero_weight_correspondences,
        root_mean_square_error: (squared_error / total_weight).sqrt(),
        provenance,
    })
}

#[derive(Clone, Copy)]
struct PointCloudFrame {
    centroid: [f64; 3],
    axes: [[f64; 3]; 3],
    root_mean_square_radius: f64,
}

fn align_point_clouds_obb_coarse_impl(
    source: &[Vec3],
    target: &[Vec3],
    options: ObbCoarseAlignmentOptions,
) -> RegistrationResult<ObbCoarseAlignmentResult> {
    validate_mode_limits(options.resource_limits)?;
    if !options.trim_fraction.is_finite()
        || options.trim_fraction <= 0.0
        || options.trim_fraction > 1.0
    {
        return Err(RegistrationError::InvalidOptions(
            "OBB trim_fraction must be finite and in (0, 1]",
        ));
    }
    if !options.minimum_scale.is_finite()
        || !options.maximum_scale.is_finite()
        || options.minimum_scale <= 0.0
        || options.maximum_scale < options.minimum_scale
    {
        return Err(RegistrationError::InvalidOptions(
            "OBB scale bounds must be finite, positive, and ordered",
        ));
    }
    if options.maximum_samples_per_direction == Some(0) {
        return Err(RegistrationError::InvalidOptions(
            "OBB maximum_samples_per_direction must be nonzero",
        ));
    }
    validate_count_limit(
        "source points",
        source.len(),
        options.resource_limits.maximum_source_points,
    )?;
    validate_count_limit(
        "target points",
        target.len(),
        options.resource_limits.maximum_target_points,
    )?;
    validate_points(source, RegistrationPointSet::Source)?;
    validate_points(target, RegistrationPointSet::Target)?;
    if source.len() < 3 || target.len() < 3 {
        return Err(RegistrationError::InsufficientCorrespondences {
            required: 3,
            found: source.len().min(target.len()),
        });
    }
    let prepared_source = PreparedRegistrationPointCloud::new_with_limits(
        source,
        limits_for_source_cloud(options.resource_limits),
    )?;
    let prepared_target =
        PreparedRegistrationPointCloud::new_with_limits(target, options.resource_limits)?;
    let source_frame = point_cloud_frame(&prepared_source.points, RegistrationPointSet::Source)?;
    let target_frame = point_cloud_frame(&prepared_target.points, RegistrationPointSet::Target)?;
    let scale = if options.estimate_uniform_scale {
        target_frame.root_mean_square_radius / source_frame.root_mean_square_radius
    } else {
        1.0
    };
    if !scale.is_finite()
        || scale <= 0.0
        || scale < options.minimum_scale
        || scale > options.maximum_scale
    {
        return Err(RegistrationError::InvalidOptions(
            "estimated OBB scale lies outside the configured proper-similarity bounds",
        ));
    }
    let representable_scale = f64::from(scale as f32);
    if !representable_scale.is_finite() || representable_scale <= 0.0 {
        return Err(RegistrationError::UnrepresentableTransform);
    }
    let source_basis = Mat3::from_cols(
        Vec3::from_array(source_frame.axes[0].map(|value| value as f32)),
        Vec3::from_array(source_frame.axes[1].map(|value| value as f32)),
        Vec3::from_array(source_frame.axes[2].map(|value| value as f32)),
    );
    let target_axes = target_frame
        .axes
        .map(|axis| Vec3::from_array(axis.map(|value| value as f32)));
    const PERMUTATIONS: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let source_samples = sample_indices(source.len(), options.maximum_samples_per_direction)?;
    let target_samples = sample_indices(target.len(), options.maximum_samples_per_direction)?;
    validate_count_limit(
        "OBB source samples",
        source_samples.len(),
        options.resource_limits.maximum_samples,
    )?;
    validate_count_limit(
        "OBB target samples",
        target_samples.len(),
        options.resource_limits.maximum_samples,
    )?;
    let workspace = checked_sum_bytes(&[
        checked_bytes::<f64>(source_samples.len())?,
        checked_bytes::<f64>(target_samples.len())?,
        checked_bytes::<ObbAlignmentCandidate>(24)?,
    ])?;
    validate_count_limit(
        "OBB scoring workspace bytes",
        workspace,
        options.resource_limits.maximum_workspace_bytes,
    )?;

    let mut candidates = try_vec_with_capacity(24, "OBB coarse candidates")?;
    for permutation in PERMUTATIONS {
        for sign_bits in 0_u8..8 {
            let signs = std::array::from_fn::<_, 3, _>(|axis| {
                if sign_bits & (1 << axis) == 0 {
                    1.0
                } else {
                    -1.0
                }
            });
            let mapped = Mat3::from_cols(
                target_axes[permutation[0]] * signs[0],
                target_axes[permutation[1]] * signs[1],
                target_axes[permutation[2]] * signs[2],
            );
            let rotation_matrix = mapped * source_basis.transpose();
            if rotation_matrix.determinant() <= 0.0 {
                continue;
            }
            let rotation = Quat::from_mat3(&rotation_matrix).normalize();
            if !rotation.is_finite() {
                return Err(RegistrationError::UnrepresentableTransform);
            }
            let rotated_centroid = rotate_f64(quaternion_to_f64(rotation), source_frame.centroid);
            let translation = std::array::from_fn(|axis| {
                target_frame.centroid[axis] - representable_scale * rotated_centroid[axis]
            });
            let transform = Mat4::from_scale_rotation_translation(
                Vec3::splat(representable_scale as f32),
                rotation,
                checked_vec3(translation)?,
            );
            validate_generated_similarity(transform, options.minimum_scale, options.maximum_scale)?;
            let actual_scale = similarity_components_for_registration(transform)?.0;
            let score = transformed_trimmed_chamfer_score(
                &prepared_source,
                &prepared_target,
                transform,
                &source_samples,
                &target_samples,
                options.trim_fraction,
            )?;
            candidates.push(ObbAlignmentCandidate {
                candidate_index: candidates.len(),
                transform,
                uniform_scale: actual_scale,
                symmetric_trimmed_root_mean_square_distance: score,
            });
        }
    }
    debug_assert_eq!(candidates.len(), 24);
    let selected = candidates
        .iter()
        .enumerate()
        .min_by(|(_, left), (_, right)| {
            left.symmetric_trimmed_root_mean_square_distance
                .total_cmp(&right.symmetric_trimmed_root_mean_square_distance)
                .then_with(|| left.candidate_index.cmp(&right.candidate_index))
        })
        .map(|(index, _)| index)
        .ok_or(RegistrationError::NoUsableCorrespondences { iteration: 0 })?;
    Ok(ObbCoarseAlignmentResult {
        transform: candidates[selected].transform,
        uniform_scale: candidates[selected].uniform_scale,
        selected_candidate: selected,
        candidates,
    })
}

fn point_cloud_frame(
    points: &[[f64; 3]],
    set: RegistrationPointSet,
) -> RegistrationResult<PointCloudFrame> {
    let inverse_count = (points.len() as f64).recip();
    let mut centroid = [0.0; 3];
    for &point in points {
        add_scaled(&mut centroid, point, inverse_count);
    }
    let mut covariance = [[0.0_f64; 3]; 3];
    let mut squared_radius = 0.0;
    for &point in points {
        let delta = subtract3(point, centroid);
        squared_radius += dot3(delta, delta);
        for row in 0..3 {
            for column in row..3 {
                covariance[row][column] += delta[row] * delta[column] * inverse_count;
            }
        }
    }
    mirror_upper_triangle(&mut covariance);
    let (eigenvalues, eigenvectors) = symmetric_eigendecomposition(covariance)?;
    let mut order = [0, 1, 2];
    order.sort_unstable_by(|&left, &right| {
        eigenvalues[right]
            .total_cmp(&eigenvalues[left])
            .then_with(|| left.cmp(&right))
    });
    if eigenvalues[order[0]] <= 0.0 || eigenvalues[order[1]] <= eigenvalues[order[0]] * 1.0e-14 {
        return Err(match set {
            RegistrationPointSet::Source => RegistrationError::DegenerateSourceConstraints,
            RegistrationPointSet::Target => RegistrationError::DegenerateTargetConstraints,
        });
    }
    let first = canonicalize_axis(std::array::from_fn(|row| eigenvectors[row][order[0]]))?;
    let mut second = canonicalize_axis(std::array::from_fn(|row| eigenvectors[row][order[1]]))?;
    let projection = dot3(first, second);
    second = normalized3(subtract3(second, first.map(|value| value * projection)))
        .ok_or(RegistrationError::EigenSolveFailed)?;
    let third = normalized3(cross3(first, second)).ok_or(RegistrationError::EigenSolveFailed)?;
    Ok(PointCloudFrame {
        centroid,
        axes: [first, second, third],
        root_mean_square_radius: (squared_radius * inverse_count).sqrt(),
    })
}

fn transformed_trimmed_chamfer_score(
    source: &PreparedRegistrationPointCloud,
    target: &PreparedRegistrationPointCloud,
    transform: Mat4,
    source_samples: &[usize],
    target_samples: &[usize],
    trim_fraction: f32,
) -> RegistrationResult<f64> {
    let (scale, rotation, translation) = similarity_components_for_registration(transform)?;
    let inverse_rotation = rotation.conjugate();
    let mut source_distances = try_vec_with_capacity(source_samples.len(), "OBB source scores")?;
    for &index in source_samples {
        let transformed = transform_point_array_f64(transform, source.points[index]);
        source_distances.push(target.closest(transformed).distance_squared);
    }
    let mut target_distances = try_vec_with_capacity(target_samples.len(), "OBB target scores")?;
    for &index in target_samples {
        let target_local = subtract3(target.points[index], translation);
        let source_local = rotate_f64(
            quaternion_to_f64(inverse_rotation),
            target_local.map(|value| value / scale),
        );
        target_distances.push(source.closest(source_local).distance_squared * scale * scale);
    }
    let first = trimmed_mean_squared(&mut source_distances, trim_fraction)?;
    let second = trimmed_mean_squared(&mut target_distances, trim_fraction)?;
    Ok((0.5 * (first + second)).sqrt())
}

fn trimmed_mean_squared(values: &mut [f64], trim_fraction: f32) -> RegistrationResult<f64> {
    if values.is_empty() || values.iter().any(|value| !value.is_finite()) {
        return Err(RegistrationError::NoUsableCorrespondences { iteration: 0 });
    }
    let retained = ((values.len() as f64) * f64::from(trim_fraction))
        .ceil()
        .min(values.len() as f64) as usize;
    if retained < values.len() {
        values.select_nth_unstable_by(retained, |left, right| left.total_cmp(right));
    }
    Ok(values[..retained].iter().sum::<f64>() / retained as f64)
}

fn canonicalize_axis(mut axis: [f64; 3]) -> RegistrationResult<[f64; 3]> {
    axis = normalized3(axis).ok_or(RegistrationError::EigenSolveFailed)?;
    let dominant = (0..3)
        .max_by(|&left, &right| {
            axis[left]
                .abs()
                .total_cmp(&axis[right].abs())
                .then_with(|| right.cmp(&left))
        })
        .unwrap_or(0);
    if axis[dominant].is_sign_negative() {
        axis = axis.map(|value| -value);
    }
    Ok(axis)
}

/// Sorts `values` by an `f64` key (`total_cmp`), then by a source index
/// that is distinct across `values`, so the order is unique; the keys are
/// sorted on their own and the values moved once.
fn sort_by_key_then_source<T: Copy>(
    values: &mut Vec<T>,
    key: impl Fn(&T) -> (f64, usize),
) -> RegistrationResult<()> {
    let mut keys = try_vec_with_capacity(values.len(), "correspondence sort keys")?;
    keys.extend(values.iter().enumerate().map(|(position, value)| {
        let (distance, source) = key(value);
        (distance, source, position)
    }));
    keys.sort_unstable_by(|left, right| left.0.total_cmp(&right.0).then(left.1.cmp(&right.1)));
    let mut sorted = try_vec_with_capacity(values.len(), "sorted correspondences")?;
    sorted.extend(keys.iter().map(|&(_, _, position)| values[position]));
    *values = sorted;
    Ok(())
}

pub(crate) fn validate_points(points: &[Vec3], set: RegistrationPointSet) -> RegistrationResult<()> {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if points.len() >= PARALLEL_VALIDATION_POINTS {
        return match points.par_iter().position_first(|point| !point.is_finite()) {
            Some(index) => Err(RegistrationError::NonFinitePoint { set, index }),
            None => Ok(()),
        };
    }
    for (index, point) in points.iter().enumerate() {
        if !point.is_finite() {
            return Err(RegistrationError::NonFinitePoint { set, index });
        }
    }
    Ok(())
}

fn validate_mode_limits(limits: RegistrationModeResourceLimits) -> RegistrationResult<()> {
    if limits.maximum_source_points == 0
        || limits.maximum_target_points == 0
        || limits.maximum_samples == 0
        || limits.maximum_neighbors == 0
        || limits.maximum_report_correspondences == 0
        || limits.maximum_workspace_bytes == 0
    {
        return Err(RegistrationError::InvalidOptions(
            "registration mode resource limits must be nonzero",
        ));
    }
    Ok(())
}

fn limits_for_source_cloud(
    limits: RegistrationModeResourceLimits,
) -> RegistrationModeResourceLimits {
    RegistrationModeResourceLimits {
        maximum_target_points: limits.maximum_source_points,
        ..limits
    }
}

fn validate_count_limit(
    resource: &'static str,
    required: usize,
    limit: usize,
) -> RegistrationResult<()> {
    if required > limit {
        return Err(RegistrationError::ResourceLimitExceeded {
            resource,
            limit,
            required,
        });
    }
    Ok(())
}

fn checked_bytes<T>(count: usize) -> RegistrationResult<usize> {
    count
        .checked_mul(std::mem::size_of::<T>())
        .ok_or(RegistrationError::AllocationFailed {
            context: "registration workspace byte count",
        })
}

fn checked_sum_bytes(values: &[usize]) -> RegistrationResult<usize> {
    values.iter().try_fold(0_usize, |sum, value| {
        sum.checked_add(*value)
            .ok_or(RegistrationError::AllocationFailed {
                context: "registration workspace byte count",
            })
    })
}

fn mirror_upper_triangle<const N: usize>(matrix: &mut [[f64; N]; N]) {
    for row in 1..N {
        let (previous, current) = matrix.split_at_mut(row);
        for (column, source) in previous.iter().enumerate() {
            current[0][column] = source[row];
        }
    }
}

fn validate_degeneracy_tolerance(tolerance: f64) -> RegistrationResult<()> {
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(RegistrationError::InvalidOptions(
            "degeneracy_tolerance must be finite and positive",
        ));
    }
    Ok(())
}

fn validate_initial_transform(transform: Mat4) -> RegistrationResult<Mat4> {
    if !transform.is_finite()
        || transform.x_axis.w != 0.0
        || transform.y_axis.w != 0.0
        || transform.z_axis.w != 0.0
        || transform.w_axis.w != 1.0
    {
        return Err(RegistrationError::NonRigidInitialTransform);
    }
    let x = vec3_to_f64(transform.x_axis.truncate());
    let y = vec3_to_f64(transform.y_axis.truncate());
    let z = vec3_to_f64(transform.z_axis.truncate());
    let determinant = dot3(x, cross3(y, z));
    if determinant < 0.0 {
        return Err(RegistrationError::ReflectedInitialTransform);
    }
    if (dot3(x, x) - 1.0).abs() > RIGID_VALIDATION_TOLERANCE
        || (dot3(y, y) - 1.0).abs() > RIGID_VALIDATION_TOLERANCE
        || (dot3(z, z) - 1.0).abs() > RIGID_VALIDATION_TOLERANCE
        || dot3(x, y).abs() > RIGID_VALIDATION_TOLERANCE
        || dot3(x, z).abs() > RIGID_VALIDATION_TOLERANCE
        || dot3(y, z).abs() > RIGID_VALIDATION_TOLERANCE
        || (determinant - 1.0).abs() > RIGID_VALIDATION_TOLERANCE
    {
        return Err(RegistrationError::NonRigidInitialTransform);
    }
    let rotation = Quat::from_mat4(&transform).normalize();
    if !rotation.is_finite() {
        return Err(RegistrationError::NonRigidInitialTransform);
    }
    let canonical = Mat4::from_rotation_translation(rotation, transform.w_axis.truncate());
    validate_generated_transform(canonical)
        .map_err(|_| RegistrationError::NonRigidInitialTransform)?;
    Ok(canonical)
}

fn validate_generated_transform(transform: Mat4) -> RegistrationResult<()> {
    if !transform.is_finite()
        || transform.x_axis.w != 0.0
        || transform.y_axis.w != 0.0
        || transform.z_axis.w != 0.0
        || transform.w_axis.w != 1.0
    {
        return Err(RegistrationError::UnrepresentableTransform);
    }
    let x = vec3_to_f64(transform.x_axis.truncate());
    let y = vec3_to_f64(transform.y_axis.truncate());
    let z = vec3_to_f64(transform.z_axis.truncate());
    let determinant = dot3(x, cross3(y, z));
    if determinant <= 0.0
        || (dot3(x, x) - 1.0).abs() > RIGID_VALIDATION_TOLERANCE
        || (dot3(y, y) - 1.0).abs() > RIGID_VALIDATION_TOLERANCE
        || (dot3(z, z) - 1.0).abs() > RIGID_VALIDATION_TOLERANCE
        || dot3(x, y).abs() > RIGID_VALIDATION_TOLERANCE
        || dot3(x, z).abs() > RIGID_VALIDATION_TOLERANCE
        || dot3(y, z).abs() > RIGID_VALIDATION_TOLERANCE
        || (determinant - 1.0).abs() > RIGID_VALIDATION_TOLERANCE
    {
        return Err(RegistrationError::UnrepresentableTransform);
    }
    Ok(())
}

fn similarity_components_for_registration(
    transform: Mat4,
) -> RegistrationResult<(f64, Quat, [f64; 3])> {
    if !transform.is_finite()
        || transform.x_axis.w != 0.0
        || transform.y_axis.w != 0.0
        || transform.z_axis.w != 0.0
        || transform.w_axis.w != 1.0
    {
        return Err(RegistrationError::UnrepresentableTransform);
    }
    let x = vec3_to_f64(transform.x_axis.truncate());
    let y = vec3_to_f64(transform.y_axis.truncate());
    let z = vec3_to_f64(transform.z_axis.truncate());
    let lengths = [dot3(x, x).sqrt(), dot3(y, y).sqrt(), dot3(z, z).sqrt()];
    let scale = (lengths[0] + lengths[1] + lengths[2]) / 3.0;
    let tolerance = RIGID_VALIDATION_TOLERANCE * scale.max(1.0);
    if !scale.is_finite()
        || scale <= 0.0
        || lengths
            .iter()
            .any(|length| (*length - scale).abs() > tolerance)
        || dot3(x, y).abs() > tolerance * scale
        || dot3(x, z).abs() > tolerance * scale
        || dot3(y, z).abs() > tolerance * scale
        || dot3(x, cross3(y, z)) <= 0.0
    {
        return Err(RegistrationError::UnrepresentableTransform);
    }
    let inverse = scale.recip();
    let rotation_matrix = Mat3::from_cols(
        Vec3::from_array(x.map(|value| (value * inverse) as f32)),
        Vec3::from_array(y.map(|value| (value * inverse) as f32)),
        Vec3::from_array(z.map(|value| (value * inverse) as f32)),
    );
    let rotation = Quat::from_mat3(&rotation_matrix).normalize();
    if !rotation.is_finite() {
        return Err(RegistrationError::UnrepresentableTransform);
    }
    Ok((scale, rotation, vec3_to_f64(transform.w_axis.truncate())))
}

fn validate_generated_similarity(
    transform: Mat4,
    minimum_scale: f64,
    maximum_scale: f64,
) -> RegistrationResult<()> {
    let (scale, _, _) = similarity_components_for_registration(transform)?;
    if scale < minimum_scale || scale > maximum_scale {
        return Err(RegistrationError::UnrepresentableTransform);
    }
    Ok(())
}

/// Exact node count of the point tree's median split, with leaves of at
/// most [`REGISTRATION_POINT_LEAF_SIZE`] points.
fn registration_point_node_capacity(point_count: usize) -> Option<usize> {
    median_split_node_capacity(point_count, REGISTRATION_POINT_LEAF_SIZE)
}

/// Nodes of a tree that halves `count` items at `count / 2` until a node
/// holds at most `leaf_size` (L) of them.
pub(crate) fn median_split_node_capacity(count: usize, leaf_size: usize) -> Option<usize> {
    if count <= leaf_size {
        return Some(usize::from(count != 0));
    }

    // At this complete level there are `groups` subtrees, each of size
    // floor(n / groups) or ceil(n / groups), between L and 2L inclusive.
    // A subtree of size L is already a leaf; every larger one splits once.
    // If floor(n / groups) == L, exactly n - L*groups subtrees split;
    // otherwise they all split. Hence leaves = min(2*groups, n-(L-1)*groups).
    let quotient = count / leaf_size;
    let groups = 1_usize.checked_shl(usize::BITS - 1 - quotient.leading_zeros())?;
    let leaves = groups
        .checked_mul(2)?
        .min(count.checked_sub(groups.checked_mul(leaf_size - 1)?)?);
    leaves.checked_mul(2)?.checked_sub(1)
}

#[cfg(test)]
thread_local! {
    /// Times a tree builder on this thread found its node array full and
    /// grew it by one node. Zero while the constructors reserve exactly.
    static NODE_GROWTHS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn build_registration_point_tree(
    point_order: &mut [u32],
    points: &[[f64; 3]],
    start: u32,
    nodes: &mut Vec<RegistrationPointNodeF64>,
) -> RegistrationResult<u32> {
    debug_assert!(!point_order.is_empty());
    if nodes.len() == nodes.capacity() {
        #[cfg(test)]
        NODE_GROWTHS.with(|growths| growths.set(growths.get() + 1));
        nodes
            .try_reserve_exact(1)
            .map_err(|_| RegistrationError::AllocationFailed {
                context: "prepared point-cloud nodes",
            })?;
    }
    let node_index =
        u32::try_from(nodes.len()).map_err(|_| RegistrationError::AllocationFailed {
            context: "prepared point-cloud node IDs",
        })?;
    nodes.push(RegistrationPointNodeF64 {
        start,
        count: u32::try_from(point_order.len()).map_err(|_| {
            RegistrationError::ResourceLimitExceeded {
                resource: "u32 target point IDs",
                limit: u32::MAX as usize,
                required: point_order.len(),
            }
        })?,
        left: NO_SURFACE_NODE,
        right: NO_SURFACE_NODE,
        minimum: [f64::INFINITY; 3],
        maximum: [f64::NEG_INFINITY; 3],
    });
    let mut minimum = [f64::INFINITY; 3];
    let mut maximum = [f64::NEG_INFINITY; 3];
    for &point_index in point_order.iter() {
        for axis in 0..3 {
            minimum[axis] = minimum[axis].min(points[point_index as usize][axis]);
            maximum[axis] = maximum[axis].max(points[point_index as usize][axis]);
        }
    }
    if point_order.len() <= REGISTRATION_POINT_LEAF_SIZE {
        nodes[node_index as usize].minimum = minimum.map(f64::next_down);
        nodes[node_index as usize].maximum = maximum.map(f64::next_up);
        return Ok(node_index);
    }
    let extent = std::array::from_fn::<_, 3, _>(|axis| maximum[axis] - minimum[axis]);
    let axis = if extent[1] > extent[0] && extent[1] >= extent[2] {
        1
    } else if extent[2] > extent[0] && extent[2] > extent[1] {
        2
    } else {
        0
    };
    let middle = point_order.len() / 2;
    point_order.select_nth_unstable_by(middle, |&left, &right| {
        points[left as usize][axis]
            .total_cmp(&points[right as usize][axis])
            .then_with(|| left.cmp(&right))
    });
    let total_count = point_order.len();
    let (left_order, right_order) = point_order.split_at_mut(middle);
    let middle_u32 =
        u32::try_from(middle).map_err(|_| RegistrationError::ResourceLimitExceeded {
            resource: "u32 target point IDs",
            limit: u32::MAX as usize,
            required: total_count,
        })?;
    let right_start =
        start
            .checked_add(middle_u32)
            .ok_or(RegistrationError::ResourceLimitExceeded {
                resource: "u32 target point IDs",
                limit: u32::MAX as usize,
                required: total_count,
            })?;
    let left = build_registration_point_tree(left_order, points, start, nodes)?;
    let right = build_registration_point_tree(right_order, points, right_start, nodes)?;
    let left_node = nodes[left as usize];
    let right_node = nodes[right as usize];
    let node = &mut nodes[node_index as usize];
    node.count = 0;
    node.left = left;
    node.right = right;
    node.minimum =
        std::array::from_fn(|axis| left_node.minimum[axis].min(right_node.minimum[axis]));
    node.maximum =
        std::array::from_fn(|axis| left_node.maximum[axis].max(right_node.maximum[axis]));
    Ok(node_index)
}

fn point_neighbor_precedes(candidate: PointNeighbor, current: PointNeighbor) -> bool {
    candidate.distance_squared < current.distance_squared
        || (candidate.distance_squared == current.distance_squared
            && candidate.point_index < current.point_index)
}

fn insert_point_neighbor(output: &mut Vec<PointNeighbor>, count: usize, candidate: PointNeighbor) {
    let insertion = output.partition_point(|current| point_neighbor_precedes(*current, candidate));
    if insertion >= count {
        return;
    }
    if output.len() == count {
        output.pop();
    }
    output.insert(insertion, candidate);
}

fn projection_precedes(
    candidate: RegistrationProjectionF64,
    current: RegistrationProjectionF64,
) -> bool {
    candidate.distance_squared < current.distance_squared
        || (candidate.distance_squared == current.distance_squared
            && candidate.triangle < current.triangle)
}

fn point_bounds_distance_squared_lower(
    point: [f64; 3],
    minimum: [f64; 3],
    maximum: [f64; 3],
) -> f64 {
    let mut result = 0.0_f64;
    for axis in 0..3 {
        let delta = if point[axis] < minimum[axis] {
            positive_difference_lower(minimum[axis], point[axis])
        } else if point[axis] > maximum[axis] {
            positive_difference_lower(point[axis], maximum[axis])
        } else {
            0.0
        };
        let squared = nonnegative_next_down(delta * delta);
        result = nonnegative_next_down(result + squared);
    }
    result
}

fn positive_difference_lower(larger: f64, smaller: f64) -> f64 {
    nonnegative_next_down(larger - smaller)
}

fn nonnegative_next_down(value: f64) -> f64 {
    if value > 0.0 {
        value.next_down().max(0.0)
    } else {
        0.0
    }
}

fn closest_triangle_barycentric_f64(
    point: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> [f64; 3] {
    let ab = subtract3(b, a);
    let ac = subtract3(c, a);
    let cross = cross3(ab, ac);
    // Products of finite f32 coordinates are exact in f64, so only a literal
    // zero-area facet takes the segment fallback. A scale-relative epsilon
    // would erase valid, extremely slender source triangles.
    if dot3(cross, cross) == 0.0 {
        return closest_triangle_edge_barycentric(point, a, b, c);
    }

    let ap = subtract3(point, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return [1.0, 0.0, 0.0];
    }
    let bp = subtract3(point, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return [0.0, 1.0, 0.0];
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        if d1 == d3 {
            return closest_triangle_edge_barycentric(point, a, b, c);
        }
        let interpolation = d1 / (d1 - d3);
        return [1.0 - interpolation, interpolation, 0.0];
    }
    let cp = subtract3(point, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return [0.0, 0.0, 1.0];
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        if d2 == d6 {
            return closest_triangle_edge_barycentric(point, a, b, c);
        }
        let interpolation = d2 / (d2 - d6);
        return [1.0 - interpolation, 0.0, interpolation];
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        if d4 == d3 && d5 == d6 {
            return closest_triangle_edge_barycentric(point, a, b, c);
        }
        let interpolation = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return [0.0, 1.0 - interpolation, interpolation];
    }
    let denominator = va + vb + vc;
    if denominator == 0.0 || !denominator.is_finite() {
        return closest_triangle_edge_barycentric(point, a, b, c);
    }
    let inverse = denominator.recip();
    let second = vb * inverse;
    let third = vc * inverse;
    [1.0 - second - third, second, third]
}

fn closest_triangle_edge_barycentric(
    point: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> [f64; 3] {
    let candidates = [
        closest_segment_barycentric_f64(point, a, b, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        closest_segment_barycentric_f64(point, b, c, [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        closest_segment_barycentric_f64(point, c, a, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
    ];
    candidates
        .into_iter()
        .min_by(|left, right| {
            let left_point = barycentric_position(a, b, c, *left);
            let right_point = barycentric_position(a, b, c, *right);
            squared_distance_f64(point, left_point)
                .total_cmp(&squared_distance_f64(point, right_point))
                .then_with(|| {
                    // At large offsets, both squared distances may round to
                    // the same value. Cancel the shared |point|² term.
                    let delta = subtract3(left_point, right_point);
                    let offsets = std::array::from_fn(|axis| {
                        (left_point[axis] - point[axis]) + (right_point[axis] - point[axis])
                    });
                    dot3(delta, offsets).partial_cmp(&0.0).unwrap_or(std::cmp::Ordering::Equal)
                })
        })
        .unwrap_or([1.0, 0.0, 0.0])
}

fn closest_segment_barycentric_f64(
    point: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    barycentric_a: [f64; 3],
    barycentric_b: [f64; 3],
) -> [f64; 3] {
    let edge = subtract3(b, a);
    let denominator = dot3(edge, edge);
    if denominator == 0.0 {
        return barycentric_a;
    }
    let interpolation = (dot3(subtract3(point, a), edge) / denominator).clamp(0.0, 1.0);
    std::array::from_fn(|axis| {
        barycentric_a[axis] + (barycentric_b[axis] - barycentric_a[axis]) * interpolation
    })
}

fn barycentric_position(a: [f64; 3], b: [f64; 3], c: [f64; 3], barycentric: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|axis| {
        a[axis] * barycentric[0] + b[axis] * barycentric[1] + c[axis] * barycentric[2]
    })
}

fn subtract3(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|axis| left[axis] - right[axis])
}

fn validate_target_mesh(target: &Mesh) -> RegistrationResult<()> {
    let triangle_count = target.triangle_count();
    if triangle_count == 0 {
        return Err(RegistrationError::EmptyTargetSurface);
    }
    if triangle_count > u32::MAX as usize {
        return Err(RegistrationError::TargetTriangleCountOverflow {
            count: triangle_count,
        });
    }
    Ok(())
}

fn try_vec_with_capacity<T>(capacity: usize, context: &'static str) -> RegistrationResult<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(|_| RegistrationError::AllocationFailed { context })?;
    Ok(values)
}

pub(crate) fn sample_indices(
    point_count: usize,
    maximum_samples: Option<usize>,
) -> RegistrationResult<Vec<usize>> {
    let sample_count = maximum_samples.map_or(point_count, |limit| limit.min(point_count));
    let mut indices = try_vec_with_capacity(sample_count, "source sample indices")?;
    if sample_count == point_count {
        indices.extend(0..point_count);
        return Ok(indices);
    }
    if sample_count == 0 {
        return Ok(indices);
    }
    if sample_count == 1 {
        indices.push(0);
        return Ok(indices);
    }
    let numerator_scale = (point_count - 1) as u128;
    let denominator = (sample_count - 1) as u128;
    for sample in 0..sample_count {
        let index = ((sample as u128) * numerator_scale / denominator) as usize;
        indices.push(index);
    }
    Ok(indices)
}

fn add_scaled(output: &mut [f64; 3], point: [f64; 3], weight: f64) {
    output[0] += weight * point[0];
    output[1] += weight * point[1];
    output[2] += weight * point[2];
}

fn subtract_point(point: [f64; 3], centroid: [f64; 3]) -> [f64; 3] {
    [
        point[0] - centroid[0],
        point[1] - centroid[1],
        point[2] - centroid[2],
    ]
}

fn has_weighted_rank_two_support(
    points: FitPoints<'_>,
    active: &[(usize, f64)],
    centroid: [f64; 3],
    tolerance: f64,
) -> RegistrationResult<bool> {
    let mut scatter = [[0.0_f64; 3]; 3];
    for &(index, weight) in active {
        let delta = subtract_point(points.point(index), centroid);
        for row in 0..3 {
            for column in row..3 {
                let contribution = weight * delta[row] * delta[column];
                scatter[row][column] += contribution;
                if row != column {
                    scatter[column][row] += contribution;
                }
            }
        }
    }
    has_scatter_rank_two(scatter, tolerance)
}

fn has_unweighted_rank_two_support_f32(
    points: &[Vec3],
    centroid: [f64; 3],
    tolerance: f64,
) -> RegistrationResult<bool> {
    let mut scatter = [[0.0_f64; 3]; 3];
    for &point in points {
        let delta = [
            f64::from(point.x) - centroid[0],
            f64::from(point.y) - centroid[1],
            f64::from(point.z) - centroid[2],
        ];
        for row in 0..3 {
            for column in row..3 {
                scatter[row][column] += delta[row] * delta[column];
            }
        }
    }
    mirror_upper_triangle(&mut scatter);
    has_scatter_rank_two(scatter, tolerance)
}

fn has_scatter_rank_two(scatter: [[f64; 3]; 3], tolerance: f64) -> RegistrationResult<bool> {
    let eigenvalues = sorted_symmetric_eigenvalues(scatter)?;
    Ok(eigenvalues[0] > 0.0 && eigenvalues[1] > eigenvalues[0] * tolerance)
}

fn covariance_gram(covariance: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|row| {
        std::array::from_fn(|column| {
            (0..3)
                .map(|component| covariance[row][component] * covariance[column][component])
                .sum()
        })
    })
}

fn has_matrix_rank_two(covariance: [[f64; 3]; 3], tolerance: f64) -> RegistrationResult<bool> {
    let eigenvalues = sorted_symmetric_eigenvalues(covariance_gram(covariance))?;
    Ok(eigenvalues[0] > 0.0 && eigenvalues[1] > eigenvalues[0] * tolerance)
}

fn has_matrix_rank_three(covariance: [[f64; 3]; 3], tolerance: f64) -> RegistrationResult<bool> {
    let eigenvalues = sorted_symmetric_eigenvalues(covariance_gram(covariance))?;
    Ok(eigenvalues[0] > 0.0 && eigenvalues[2] > eigenvalues[0] * tolerance)
}

fn dot3(left: [f64; 3], right: [f64; 3]) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

fn normalized3(value: [f64; 3]) -> Option<[f64; 3]> {
    let squared = dot3(value, value);
    if !squared.is_finite() || squared == 0.0 {
        return None;
    }
    let inverse = squared.sqrt().recip();
    let result = value.map(|component| component * inverse);
    result
        .iter()
        .all(|component| component.is_finite())
        .then_some(result)
}

fn cross3(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

fn maximum_absolute_entry(matrix: [[f64; 3]; 3]) -> f64 {
    matrix
        .into_iter()
        .flatten()
        .map(f64::abs)
        .fold(0.0, f64::max)
}

fn determinant_3x3(matrix: [[f64; 3]; 3]) -> f64 {
    matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
        + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
}

fn sorted_symmetric_eigenvalues<const N: usize>(
    matrix: [[f64; N]; N],
) -> RegistrationResult<[f64; N]> {
    let (mut eigenvalues, _) = symmetric_eigendecomposition(matrix)?;
    eigenvalues.sort_unstable_by(|left, right| right.total_cmp(left));
    for value in &mut eigenvalues {
        *value = value.max(0.0);
    }
    Ok(eigenvalues)
}

fn symmetric_eigendecomposition<const N: usize>(
    mut matrix: [[f64; N]; N],
) -> RegistrationResult<([f64; N], [[f64; N]; N])> {
    if !matrix.iter().flatten().all(|value| value.is_finite()) {
        return Err(RegistrationError::EigenSolveFailed);
    }
    let scale = matrix
        .iter()
        .flatten()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max);
    let mut eigenvectors = [[0.0_f64; N]; N];
    for (index, row) in eigenvectors.iter_mut().enumerate() {
        row[index] = 1.0;
    }
    if scale == 0.0 {
        return Ok(([0.0; N], eigenvectors));
    }
    for row in &mut matrix {
        for value in row {
            *value /= scale;
        }
    }

    let mut converged = false;
    for _ in 0..SYMMETRIC_EIGENSOLVE_SWEEPS {
        for p in 0..N {
            for q in (p + 1)..N {
                let off_diagonal = matrix[p][q];
                if off_diagonal == 0.0 {
                    continue;
                }
                let tau = (matrix[q][q] - matrix[p][p]) / (2.0 * off_diagonal);
                let tangent = if tau >= 0.0 {
                    1.0 / (tau + tau.hypot(1.0))
                } else {
                    -1.0 / (-tau + tau.hypot(1.0))
                };
                let cosine = 1.0 / tangent.hypot(1.0);
                let sine = tangent * cosine;

                matrix[p][p] -= tangent * off_diagonal;
                matrix[q][q] += tangent * off_diagonal;
                matrix[p][q] = 0.0;
                matrix[q][p] = 0.0;
                for index in 0..N {
                    if index != p && index != q {
                        let old_p = matrix[index][p];
                        let old_q = matrix[index][q];
                        let new_p = cosine * old_p - sine * old_q;
                        let new_q = sine * old_p + cosine * old_q;
                        matrix[index][p] = new_p;
                        matrix[p][index] = new_p;
                        matrix[index][q] = new_q;
                        matrix[q][index] = new_q;
                    }
                    let vector_p = eigenvectors[index][p];
                    let vector_q = eigenvectors[index][q];
                    eigenvectors[index][p] = cosine * vector_p - sine * vector_q;
                    eigenvectors[index][q] = sine * vector_p + cosine * vector_q;
                }
            }
        }
        let maximum_off_diagonal = (0..N)
            .flat_map(|row| ((row + 1)..N).map(move |column| matrix[row][column].abs()))
            .fold(0.0_f64, f64::max);
        let diagonal_scale = (0..N)
            .map(|index| matrix[index][index].abs())
            .fold(0.0_f64, f64::max)
            .max(1.0);
        if maximum_off_diagonal <= SYMMETRIC_EIGENSOLVE_TOLERANCE * diagonal_scale {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err(RegistrationError::EigenSolveFailed);
    }
    let eigenvalues = std::array::from_fn(|index| matrix[index][index] * scale);
    Ok((eigenvalues, eigenvectors))
}

fn horn_rotation(
    covariance: [[f64; 3]; 3],
    degeneracy_tolerance: f64,
) -> RegistrationResult<[f64; 4]> {
    let [[sxx, sxy, sxz], [syx, syy, syz], [szx, szy, szz]] = covariance;
    let trace = sxx + syy + szz;
    let matrix = [
        [trace, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];
    let (eigenvalues, eigenvectors) = symmetric_eigendecomposition(matrix)?;
    let mut order = [0, 1, 2, 3];
    order.sort_unstable_by(|&left, &right| eigenvalues[right].total_cmp(&eigenvalues[left]));
    let best_index = order[0];
    let eigen_scale = eigenvalues
        .iter()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max);
    if eigenvalues[best_index] - eigenvalues[order[1]] <= eigen_scale * degeneracy_tolerance {
        return Err(RegistrationError::DegenerateCrossCovariance);
    }
    let mut best = std::array::from_fn(|row| eigenvectors[row][best_index]);
    let length = dot4(best, best).sqrt();
    if !length.is_finite() || length == 0.0 {
        return Err(RegistrationError::EigenSolveFailed);
    }
    for component in &mut best {
        *component /= length;
    }
    let residual_vector = multiply_4x4(matrix, best);
    let eigenvalue = dot4(best, residual_vector);
    let residual = std::array::from_fn(|index| residual_vector[index] - eigenvalue * best[index]);
    let matrix_scale = matrix
        .iter()
        .map(|row| row.iter().map(|value| value.abs()).sum::<f64>())
        .fold(0.0_f64, f64::max)
        .max(eigenvalue.abs());
    if dot4(residual, residual).sqrt() > matrix_scale * 4_096.0 * f64::EPSILON {
        return Err(RegistrationError::EigenSolveFailed);
    }
    if best[0] < 0.0
        || (best[0] == 0.0
            && (best[1] < 0.0
                || (best[1] == 0.0 && (best[2] < 0.0 || (best[2] == 0.0 && best[3] < 0.0)))))
    {
        for component in &mut best {
            *component = -*component;
        }
    }
    Ok(best)
}

fn multiply_4x4(matrix: [[f64; 4]; 4], vector: [f64; 4]) -> [f64; 4] {
    std::array::from_fn(|row| {
        matrix[row][0] * vector[0]
            + matrix[row][1] * vector[1]
            + matrix[row][2] * vector[2]
            + matrix[row][3] * vector[3]
    })
}

fn dot4(left: [f64; 4], right: [f64; 4]) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2] + left[3] * right[3]
}

fn quaternion_from_f64(quaternion: [f64; 4]) -> RegistrationResult<Quat> {
    if !quaternion.iter().all(|value| value.is_finite()) {
        return Err(RegistrationError::UnrepresentableTransform);
    }
    let rotation = Quat::from_xyzw(
        quaternion[1] as f32,
        quaternion[2] as f32,
        quaternion[3] as f32,
        quaternion[0] as f32,
    )
    .normalize();
    rotation
        .is_finite()
        .then_some(rotation)
        .ok_or(RegistrationError::UnrepresentableTransform)
}

fn quaternion_to_f64(quaternion: Quat) -> [f64; 4] {
    [
        f64::from(quaternion.w),
        f64::from(quaternion.x),
        f64::from(quaternion.y),
        f64::from(quaternion.z),
    ]
}

fn rotate_f64(quaternion: [f64; 4], point: [f64; 3]) -> [f64; 3] {
    let [w, x, y, z] = quaternion;
    let vector = [x, y, z];
    let cross = cross3(vector, point);
    let double_cross = cross3(vector, cross);
    std::array::from_fn(|index| point[index] + 2.0 * (w * cross[index] + double_cross[index]))
}

fn checked_vec3(point: [f64; 3]) -> RegistrationResult<Vec3> {
    vec3_from_f64(point).ok_or(RegistrationError::UnrepresentableTransform)
}

fn vec3_from_f64(point: [f64; 3]) -> Option<Vec3> {
    if point
        .iter()
        .any(|value| !value.is_finite() || value.abs() > f64::from(f32::MAX))
    {
        return None;
    }
    let result = Vec3::new(point[0] as f32, point[1] as f32, point[2] as f32);
    result.is_finite().then_some(result)
}

fn vec3_to_f64(point: Vec3) -> [f64; 3] {
    [f64::from(point.x), f64::from(point.y), f64::from(point.z)]
}

fn transform_point_f64(transform: Mat4, point: Vec3) -> [f64; 3] {
    transform_point_array_f64(transform, vec3_to_f64(point))
}

fn transform_point_array_f64(transform: Mat4, point: [f64; 3]) -> [f64; 3] {
    [
        f64::from(transform.x_axis.x) * point[0]
            + f64::from(transform.y_axis.x) * point[1]
            + f64::from(transform.z_axis.x) * point[2]
            + f64::from(transform.w_axis.x),
        f64::from(transform.x_axis.y) * point[0]
            + f64::from(transform.y_axis.y) * point[1]
            + f64::from(transform.z_axis.y) * point[2]
            + f64::from(transform.w_axis.y),
        f64::from(transform.x_axis.z) * point[0]
            + f64::from(transform.y_axis.z) * point[1]
            + f64::from(transform.z_axis.z) * point[2]
            + f64::from(transform.w_axis.z),
    ]
}

fn squared_distance_f64(left: [f64; 3], right: [f64; 3]) -> f64 {
    (0..3)
        .map(|index| {
            let difference = left[index] - right[index];
            difference * difference
        })
        .sum()
}

fn distance_f64(left: [f64; 3], right: [f64; 3]) -> f64 {
    squared_distance_f64(left, right).sqrt()
}

fn vector_length_f64(vector: Vec3) -> f64 {
    let vector = vec3_to_f64(vector);
    dot3(vector, vector).sqrt()
}

fn compose_rigid_transforms(left: Mat4, right: Mat4) -> RegistrationResult<Mat4> {
    validate_generated_transform(left)?;
    validate_generated_transform(right)?;
    let left_rotation = Quat::from_mat4(&left).normalize();
    let right_rotation = Quat::from_mat4(&right).normalize();
    let rotation = (left_rotation * right_rotation).normalize();
    if !rotation.is_finite() {
        return Err(RegistrationError::UnrepresentableTransform);
    }
    let rotated_translation = rotate_f64(
        quaternion_to_f64(left_rotation),
        vec3_to_f64(right.w_axis.truncate()),
    );
    let left_translation = vec3_to_f64(left.w_axis.truncate());
    let translation = checked_vec3(std::array::from_fn(|index| {
        rotated_translation[index] + left_translation[index]
    }))?;
    let transform = Mat4::from_rotation_translation(rotation, translation);
    validate_generated_transform(transform)?;
    Ok(transform)
}

fn rotation_angle(transform: Mat4) -> f64 {
    let quaternion = Quat::from_mat4(&transform).normalize();
    let vector_length = vector_length_f64(Vec3::new(quaternion.x, quaternion.y, quaternion.z));
    2.0 * vector_length.atan2(f64::from(quaternion.w).abs())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distant_projection_keeps_the_nearest_vertex_when_endpoint_dots_coincide() {
        let far = 2.0_f64.powi(55);
        let [a, b, c] = [[0.0; 3], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        let barycentric = closest_triangle_barycentric_f64([-far, far, 0.0], a, b, c);
        assert_eq!(barycentric, [0.0, 0.0, 1.0]);
    }

    #[test]
    fn point_plane_preflight_bounds_overlapping_buffers_before_sampling() {
        use std::mem::size_of;

        let points = [Vec3::ZERO; 64];
        let count = 32;
        let iterations = 7;
        for (trim_fraction, trimmed) in [(1.0, 0), (0.5, 16)] {
            let mut options = PointToPlaneIcpOptions::default();
            options.rigid.maximum_samples = Some(count);
            options.rigid.maximum_iterations = iterations;
            options.rigid.trim_fraction = trim_fraction;
            let persistent = iterations * size_of::<IcpIteration>()
                + count * (size_of::<usize>() + size_of::<u32>());
            let candidates = count * size_of::<PointPlaneCandidate>();
            let projection_peak = candidates * 2 + count * size_of::<SampleProjection>();
            let sort_peak = candidates * 3 + count * size_of::<(f64, usize, usize)>();
            let report_peak = candidates * 2 + trimmed * size_of::<PointPlaneCandidate>()
                + count * size_of::<PointToPlaneCorrespondence>();
            let peak = persistent + projection_peak.max(sort_peak).max(report_peak);
            options.resource_limits.maximum_workspace_bytes = peak - 1;
            assert!(matches!(
                preflight_point_to_plane(&points, 1, options),
                Err(RegistrationError::ResourceLimitExceeded {
                    resource: "point-to-plane workspace bytes",
                    required,
                    limit,
                }) if required == peak && limit == peak - 1
            ));
            options.resource_limits.maximum_workspace_bytes = peak;
            let (_, indices) = preflight_point_to_plane(&points, 1, options).unwrap();
            assert_eq!(indices.len(), count);
        }
    }

    fn surface_nodes_by_recurrence(
        count: usize,
        memo: &mut std::collections::BTreeMap<usize, usize>,
    ) -> usize {
        if count == 0 {
            return 0;
        }
        if count <= 8 {
            return 1;
        }
        if let Some(&nodes) = memo.get(&count) {
            return nodes;
        }
        let left = surface_nodes_by_recurrence(count / 2, memo);
        let right = surface_nodes_by_recurrence(count - count / 2, memo);
        let nodes = 1_usize
            .checked_add(left)
            .unwrap()
            .checked_add(right)
            .unwrap();
        memo.insert(count, nodes);
        nodes
    }

    #[test]
    fn surface_capacity_matches_independent_split_recurrence() {
        let mut expected = vec![0_usize; 65_537];
        for count in 1..expected.len() {
            expected[count] = if count <= 8 {
                1
            } else {
                1 + expected[count / 2] + expected[count - count / 2]
            };
        }
        for (count, nodes) in expected.into_iter().enumerate() {
            assert_eq!(median_split_node_capacity(count, 8), Some(nodes), "{count}");
        }
        for (count, nodes) in [
            (960, 255),
            (30_400, 8_191),
            (523_264, 131_071),
            (2_651_904, 1_048_575),
        ] {
            assert_eq!(median_split_node_capacity(count, 8), Some(nodes));
        }
    }

    #[test]
    fn surface_capacity_is_exact_at_power_and_integer_boundaries() {
        let mut memo = std::collections::BTreeMap::new();
        let mut cases = vec![0, 1, usize::MAX - 1, usize::MAX, u32::MAX as usize];
        for bit in 0..usize::BITS {
            let power = 1_usize << bit;
            for factor in [1, 8, 9] {
                if let Some(center) = power.checked_mul(factor) {
                    cases.push(center);
                    cases.extend(center.checked_sub(1));
                    cases.extend(center.checked_add(1));
                }
            }
        }
        for count in cases {
            assert_eq!(
                median_split_node_capacity(count, 8),
                Some(surface_nodes_by_recurrence(count, &mut memo)),
                "{count}",
            );
        }
        assert_eq!(median_split_node_capacity(u32::MAX as usize, 8), Some(1_073_741_823));
    }

    /// The first projection in (distance, triangle) order over every
    /// triangle, the contract of [`PreparedRegistrationSurface::closest`].
    fn closest_by_scan(mesh: &Mesh, point: [f64; 3]) -> RegistrationProjectionF64 {
        (0..mesh.triangle_count() as u32)
            .map(|triangle| {
                let [a, b, c] = mesh.triangle_vertices(triangle).map(vec3_to_f64);
                project_registration_triangle(point, triangle, a, b, c)
            })
            .reduce(|best, candidate| {
                if projection_precedes(candidate, best) { candidate } else { best }
            })
            .unwrap()
    }

    fn assert_same_projection(found: RegistrationProjectionF64, scan: RegistrationProjectionF64) {
        assert_eq!(found.triangle, scan.triangle);
        assert_eq!(found.position.map(f64::to_bits), scan.position.map(f64::to_bits));
        assert_eq!(found.barycentric.map(f64::to_bits), scan.barycentric.map(f64::to_bits));
        assert_eq!(found.distance_squared.to_bits(), scan.distance_squared.to_bits());
        assert_eq!(
            found.distance_squared_upper.to_bits(),
            scan.distance_squared_upper.to_bits()
        );
    }

    #[test]
    fn surface_search_equals_a_scan_with_degenerate_and_repeated_triangles() {
        for count in [1_usize, 8, 9, 17, 33, 72, 960] {
            // Integer/f32-valued coordinates include repeated centroids and
            // degenerate faces, exercising deterministic ID tie-breaking.
            let mut vertices = Vec::new();
            let mut triangles = Vec::new();
            for index in 0..count {
                let x = ((index * 37) % 67) as f32;
                let y = ((index * 17) % 31) as f32;
                let first = vertices.len() as u32;
                vertices.push([x, y, -0.0]);
                vertices.push([x + 1.0, y, 0.0]);
                vertices.push(if index % 11 == 0 { [x, y, -0.0] } else { [x, y + 0.5, 0.25] });
                triangles.push([first, first + 1, first + 2]);
            }
            let mesh = Mesh::new(vertices, triangles).unwrap();
            let surface = PreparedRegistrationSurface::new(&mesh).unwrap();
            for query in [[0.25, 0.125, 1.0], [-1.0, -2.0, -3.0], [33.0, 15.0, 0.0], [10.5, 3.25, 0.125]] {
                let scan = closest_by_scan(&mesh, query);
                for seed in [u32::MAX, 0, (count as u32) / 2, count as u32 - 1] {
                    assert_same_projection(surface.closest_seeded(query, seed), scan);
                }
            }
        }
    }

    #[test]
    fn surface_search_equals_a_scan_on_the_screen_fixture() {
        // The ICP screens' Medium target (30,400 triangles, ellipsoid with
        // vertex normals) and the screen's source (its vertices moved by 6
        // degrees and a translation): every closest-triangle decision,
        // unseeded and seeded from a neighbor's slot, equals a full scan.
        let sphere = crate::primitives::deformed_sphere(1.0, 160, 96).unwrap();
        let axes = Vec3::new(1.4, 0.75, 1.1);
        let vertices: Vec<[f32; 3]> = sphere
            .vertices()
            .iter()
            .map(|&p| (Vec3::from(p) * axes).to_array())
            .collect();
        let mesh = Mesh::new(vertices, sphere.triangles().to_vec()).unwrap();
        let surface = PreparedRegistrationSurface::new(&mesh).unwrap();
        let moved = Mat4::from_rotation_translation(
            Quat::from_axis_angle(Vec3::new(0.3, 1.0, 0.2).normalize(), 6f32.to_radians()),
            Vec3::new(0.04, -0.03, 0.02),
        );
        let mut seed = u32::MAX;
        for &vertex in mesh.vertices().iter().step_by(37) {
            let query = vec3_to_f64(moved.transform_point3(Vec3::from(vertex)));
            let scan = closest_by_scan(&mesh, query);
            assert_same_projection(surface.closest(query), scan);
            let seeded = surface.closest_seeded(query, seed);
            assert_same_projection(seeded, scan);
            seed = seeded.slot;
        }
    }

    #[test]
    fn surface_capacity_keeps_allocation_errors_fallible() {
        assert_eq!(
            try_vec_with_capacity::<[f64; 8]>(usize::MAX, "prepared registration surface nodes")
                .unwrap_err(),
            RegistrationError::AllocationFailed {
                context: "prepared registration surface nodes"
            },
        );
    }

    #[test]
    fn point_capacity_matches_independent_split_recurrence() {
        let leaf = REGISTRATION_POINT_LEAF_SIZE;
        let mut expected = vec![0_usize; 65_537];
        for count in 1..expected.len() {
            expected[count] = if count <= leaf {
                1
            } else {
                1 + expected[count / 2] + expected[count - count / 2]
            };
        }
        for (count, nodes) in expected.into_iter().enumerate() {
            assert_eq!(registration_point_node_capacity(count), Some(nodes), "{count}");
        }
        // Powers of two times the leaf size and their neighbours, up to the
        // integer limits, against the memoized recurrence.
        fn recurrence(
            count: usize,
            leaf: usize,
            memo: &mut std::collections::BTreeMap<usize, usize>,
        ) -> usize {
            if count <= leaf {
                return usize::from(count != 0);
            }
            if let Some(&nodes) = memo.get(&count) {
                return nodes;
            }
            let nodes = 1
                + recurrence(count / 2, leaf, memo)
                + recurrence(count - count / 2, leaf, memo);
            memo.insert(count, nodes);
            nodes
        }
        let mut memo = std::collections::BTreeMap::new();
        let mut cases = vec![usize::MAX - 1, usize::MAX, u32::MAX as usize];
        for bit in 0..usize::BITS {
            let power = 1_usize << bit;
            for factor in [1, leaf, leaf + 1, 2 * leaf - 1] {
                if let Some(center) = power.checked_mul(factor) {
                    cases.push(center);
                    cases.extend(center.checked_sub(1));
                    cases.extend(center.checked_add(1));
                }
            }
        }
        for count in cases {
            assert_eq!(
                registration_point_node_capacity(count),
                Some(recurrence(count, leaf, &mut memo)),
                "{count}",
            );
        }
    }

    #[test]
    fn point_cloud_constructor_equals_old_reservation() {
        // The public constructor against the same builder started from the
        // previous reservation, `2 * ceil(n / 16) - 1` nodes, which grew one
        // node at a time: the ICP screens' Small and Medium sources (482 and
        // 15,202 points) and clouds with repeated points and coordinates.
        let moved = Mat4::from_rotation_translation(
            Quat::from_axis_angle(Vec3::new(0.3, 1.0, 0.2).normalize(), 6f32.to_radians()),
            Vec3::new(0.04, -0.03, 0.02),
        );
        let mut clouds = Vec::new();
        for (segments, rings) in [(32_u32, 16_u32), (160, 96)] {
            let sphere = crate::primitives::deformed_sphere(1.0, segments, rings).unwrap();
            let axes = Vec3::new(1.4, 0.75, 1.1);
            clouds.push(
                sphere
                    .vertices()
                    .iter()
                    .map(|&p| moved.transform_point3(Vec3::from(p) * axes))
                    .collect::<Vec<_>>(),
            );
        }
        for count in [1_usize, 16, 17, 33, 65, 144, 1_000, 4_609] {
            clouds.push(
                (0..count)
                    .map(|index| {
                        Vec3::new(
                            ((index * 37) % 67) as f32,
                            ((index * 17) % 31) as f32 * 0.5,
                            if index % 11 == 0 { -0.0 } else { 0.25 },
                        )
                    })
                    .collect(),
            );
        }
        for cloud in clouds {
            let count = cloud.len();
            NODE_GROWTHS.with(|growths| growths.set(0));
            let candidate = PreparedRegistrationPointCloud::new(&cloud).unwrap();
            // The constructor reserved the final node count: the builder
            // never found the array full. This fails if the reservation
            // goes back to the packed-leaf formula.
            assert_eq!(NODE_GROWTHS.with(|growths| growths.get()), 0, "{count}");
            assert_eq!(candidate.nodes.len(), candidate.nodes.capacity(), "{count}");
            assert_eq!(
                Some(candidate.nodes.len()),
                registration_point_node_capacity(count)
            );

            let old_capacity = count.div_ceil(REGISTRATION_POINT_LEAF_SIZE) * 2 - 1;
            let mut point_order = (0..count as u32).collect::<Vec<_>>();
            let mut nodes = try_vec_with_capacity(old_capacity, "test point nodes").unwrap();
            let root =
                build_registration_point_tree(&mut point_order, &candidate.points, 0, &mut nodes)
                    .unwrap();
            // The counter sees every one-node growth of the old reservation.
            assert_eq!(
                NODE_GROWTHS.with(|growths| growths.get()),
                candidate.nodes.len() - old_capacity,
                "{count}"
            );
            let baseline = PreparedRegistrationPointCloud {
                points: candidate.points.clone(),
                point_order,
                nodes,
                root,
            };
            assert_eq!(baseline.root, candidate.root);
            assert_eq!(baseline.point_order, candidate.point_order);
            assert_eq!(baseline.nodes.len(), candidate.nodes.len());
            for (before, after) in baseline.nodes.iter().zip(&candidate.nodes) {
                assert_eq!(
                    [before.start, before.count, before.left, before.right],
                    [after.start, after.count, after.left, after.right]
                );
                assert_eq!(
                    before.minimum.map(f64::to_bits),
                    after.minimum.map(f64::to_bits)
                );
                assert_eq!(
                    before.maximum.map(f64::to_bits),
                    after.maximum.map(f64::to_bits)
                );
            }
            // The whole prepared state, as text.
            assert_eq!(format!("{baseline:?}"), format!("{candidate:?}"));
            // Every nearest-point decision for the cloud moved once more.
            for &point in &cloud {
                let query = vec3_to_f64(moved.transform_point3(point));
                assert_eq!(baseline.closest(query), candidate.closest(query));
            }
        }
    }

    #[test]
    fn wasm_sized_default_sampling_is_overflow_free_and_covers_both_ends() {
        let indices = sample_indices(1_100_000, Some(4_096)).unwrap();
        assert_eq!(indices.len(), 4_096);
        assert_eq!(indices[0], 0);
        assert_eq!(indices[4_095], 1_099_999);
        assert!(indices.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn custom_dense_sampling_is_overflow_free_on_u32_targets() {
        let indices = sample_indices(100_001, Some(100_000)).unwrap();
        assert_eq!(indices[0], 0);
        assert_eq!(*indices.last().unwrap(), 100_000);
        assert!(indices.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn parallel_rigid_fit_is_deterministic_across_thread_counts() {
        let source = (0_u32..16_384)
            .map(|index| {
                Vec3::new(
                    (index.wrapping_mul(73) % 509) as f32,
                    (index.wrapping_mul(151) % 521) as f32,
                    (index.wrapping_mul(239) % 523) as f32,
                )
            })
            .collect::<Vec<_>>();
        let expected = Mat4::from_rotation_translation(
            Quat::from_rotation_y(-0.41),
            Vec3::new(0.7, -0.2, 1.1),
        );
        let target = source
            .iter()
            .map(|&point| expected.transform_point3(point))
            .collect::<Vec<_>>();
        let solve = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    fit_unweighted_rigid_transform_f32(&source, &target, RigidFitOptions::default())
                        .unwrap()
                })
        };
        assert_eq!(
            solve(1).to_cols_array().map(f32::to_bits),
            solve(8).to_cols_array().map(f32::to_bits)
        );
    }

    #[test]
    fn transform_only_fit_preserves_rank_error_specificity() {
        let full_rank = vec![
            Vec3::ZERO,
            Vec3::X,
            Vec3::Y,
            Vec3::Z,
            Vec3::new(1.0, 2.0, 3.0),
        ];
        let collinear = (0..full_rank.len())
            .map(|index| Vec3::X * index as f32)
            .collect::<Vec<_>>();

        assert_eq!(
            fit_unweighted_rigid_transform_f32(&collinear, &full_rank, RigidFitOptions::default(),)
                .unwrap_err(),
            RegistrationError::DegenerateSourceConstraints
        );
        assert_eq!(
            fit_unweighted_rigid_transform_f32(&full_rank, &collinear, RigidFitOptions::default(),)
                .unwrap_err(),
            RegistrationError::DegenerateTargetConstraints
        );

        let ill_conditioned_source = (-1..=1)
            .flat_map(|x| (-1..=1).map(move |y| Vec3::new(x as f32, y as f32 * 1.0e-6, 0.0)))
            .collect::<Vec<_>>();
        let scaled_target = ill_conditioned_source
            .iter()
            .map(|point| Vec3::new(point.x, point.y * 1.0e8, point.z))
            .collect::<Vec<_>>();
        assert_eq!(
            fit_unweighted_rigid_transform_f32(
                &ill_conditioned_source,
                &scaled_target,
                RigidFitOptions::default(),
            )
            .unwrap_err(),
            RegistrationError::DegenerateSourceConstraints
        );
    }

    #[test]
    fn certified_projection_retains_nonzero_ultra_slender_triangles() {
        let height = 1.0e-20_f32;
        let mesh = Mesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, height, 0.0]],
            vec![[0, 1, 2]],
        )
        .unwrap();
        let surface = PreparedRegistrationSurface::new(&mesh).unwrap();
        let projection = surface.closest([0.25, f64::from(height) * 0.25, 1.0e-4]);
        assert_eq!(projection.triangle, 0);
        assert!((projection.barycentric[0] - 0.5).abs() < 1.0e-12);
        assert!((projection.barycentric[1] - 0.25).abs() < 1.0e-12);
        assert!((projection.barycentric[2] - 0.25).abs() < 1.0e-12);
        assert!((projection.distance_squared - 1.0e-8).abs() < 1.0e-23);
    }
}
