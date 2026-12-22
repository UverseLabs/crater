//! Deterministic weighted proper-similarity registration.
//!
//! A proper similarity has one strictly positive uniform scale, one proper
//! rotation (determinant `+1`), and one translation. Corresponding-point and
//! corresponding-mesh-vertex fits are topology-neutral: open, closed,
//! disconnected, and non-manifold meshes are treated as indexed point sets.
//! Mesh connectivity and attributes are never changed or inferred because the
//! result is only a transform and an auditable report.
//!
//! Point-to-surface ICP reuses the same globally certified f64 triangle BVH as
//! rigid registration. It never constructs a second f32 projector. Scale bounds
//! constrain the composed source-to-target transform, not merely an individual
//! incremental update.

use glam::{Mat4, Quat, Vec3};
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
use rayon::prelude::*;
use thiserror::Error;

use crate::registration::{
    IcpCorrespondenceProvenance, IcpCorrespondenceStatus, IcpTermination,
    PreparedRegistrationSurface, ReflectionHandling, RegistrationError, RigidFitOptions,
    RobustKernel, fit_proper_rotation_correspondences, fit_proper_rotation_correspondences_f64,
    fit_unweighted_proper_rotation_moments_f32,
};
use crate::{Mesh, MeshQuery};

const MINIMUM_SIMILARITY_CORRESPONDENCES: usize = 3;
const MAXIMUM_SIMILARITY_ICP_ITERATIONS: usize = 100_000;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const PARALLEL_SIMILARITY_CORRESPONDENCE_THRESHOLD: usize = 512;
const SIMILARITY_VALIDATION_TOLERANCE: f64 = 128.0 * f32::EPSILON as f64;

/// Hard resource limits applied before correspondence-sized allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SimilarityResourceLimits {
    pub maximum_correspondences: usize,
}

impl Default for SimilarityResourceLimits {
    fn default() -> Self {
        Self {
            maximum_correspondences: 10_000_000,
        }
    }
}

/// How an otherwise valid optimum outside the requested scale interval is
/// handled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ScaleBoundHandling {
    /// Reject the fit so a caller cannot silently receive a constrained answer.
    #[default]
    Reject,
    /// Clamp to the nearest bound and report both scales.
    Clamp,
}

/// Controls a weighted proper-similarity fit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimilarityFitOptions {
    /// Passed through to the proper-rotation solve. Even in
    /// `ClosestProperRotation` mode, the returned transform never reflects.
    pub reflection_handling: ReflectionHandling,
    /// Relative rank tolerance used by the proper-rotation solve.
    pub degeneracy_tolerance: f64,
    /// Inclusive, finite, strictly positive lower bound.
    pub minimum_scale: f64,
    /// Inclusive upper bound. Positive infinity means unbounded.
    pub maximum_scale: f64,
    pub scale_bound_handling: ScaleBoundHandling,
    /// Relative positive-correlation threshold. The scale numerator must be
    /// greater than this value times `sqrt(source_scatter * target_scatter)`.
    /// This distinguishes a positive-scale solution from zero or negative
    /// correlation without rejecting an exact but very small positive scale.
    pub positive_scale_correlation_tolerance: f64,
    /// Include one residual/provenance item per input pair in the report.
    pub capture_correspondence_provenance: bool,
    pub resource_limits: SimilarityResourceLimits,
}

impl Default for SimilarityFitOptions {
    fn default() -> Self {
        Self {
            reflection_handling: ReflectionHandling::Reject,
            degeneracy_tolerance: 1.0e-10,
            minimum_scale: f64::from(f32::from_bits(1)),
            maximum_scale: f64::INFINITY,
            scale_bound_handling: ScaleBoundHandling::Reject,
            positive_scale_correlation_tolerance: 128.0 * f64::EPSILON,
            capture_correspondence_provenance: true,
            resource_limits: SimilarityResourceLimits::default(),
        }
    }
}

impl SimilarityFitOptions {
    fn validate(self) -> SimilarityResult<Self> {
        if !self.degeneracy_tolerance.is_finite()
            || self.degeneracy_tolerance <= 0.0
            || self.degeneracy_tolerance >= 1.0
        {
            return Err(SimilarityError::InvalidOptions(
                "degeneracy_tolerance must be finite and in (0, 1)",
            ));
        }
        if !self.minimum_scale.is_finite() || self.minimum_scale <= 0.0 {
            return Err(SimilarityError::InvalidOptions(
                "minimum_scale must be finite and strictly positive",
            ));
        }
        if self.maximum_scale.is_nan()
            || self.maximum_scale <= 0.0
            || self.maximum_scale < self.minimum_scale
        {
            return Err(SimilarityError::InvalidOptions(
                "maximum_scale must be positive and no smaller than minimum_scale",
            ));
        }
        if !self.positive_scale_correlation_tolerance.is_finite()
            || self.positive_scale_correlation_tolerance < 0.0
            || self.positive_scale_correlation_tolerance >= 1.0
        {
            return Err(SimilarityError::InvalidOptions(
                "positive_scale_correlation_tolerance must be finite and in [0, 1)",
            ));
        }
        if self.resource_limits.maximum_correspondences < MINIMUM_SIMILARITY_CORRESPONDENCES {
            return Err(SimilarityError::InvalidOptions(
                "maximum_correspondences must be at least three",
            ));
        }
        Ok(self)
    }
}

/// Errors that prevent a finite proper-similarity result.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum SimilarityError {
    #[error(transparent)]
    Registration(#[from] RegistrationError),
    #[error("correspondence count {count} exceeds the configured limit {limit}")]
    CorrespondenceLimitExceeded { count: usize, limit: usize },
    #[error("source point count {count} exceeds the configured ICP limit {limit}")]
    SourcePointLimitExceeded { count: usize, limit: usize },
    #[error("sampled point count {count} exceeds the configured ICP limit {limit}")]
    SampleLimitExceeded { count: usize, limit: usize },
    #[error("report correspondence count {count} exceeds the configured limit {limit}")]
    ReportLimitExceeded { count: usize, limit: usize },
    #[error("invalid similarity option: {0}")]
    InvalidOptions(&'static str),
    #[error("the unconstrained proper-rotation fit has no reliably positive scale")]
    NonPositiveScale,
    #[error("unconstrained scale {scale} is outside [{minimum}, {maximum}]")]
    ScaleOutsideBounds {
        scale: f64,
        minimum: f64,
        maximum: f64,
    },
    #[error("the solved similarity transform is not finite and representable as f32")]
    UnrepresentableTransform,
    #[error("the initial transform must be finite, affine, and a proper positive similarity")]
    InvalidInitialTransform,
    #[error("similarity allocation failed while reserving {context}")]
    AllocationFailed { context: &'static str },
}

pub type SimilarityResult<T> = std::result::Result<T, SimilarityError>;

/// Per-pair source-to-target evidence. Input index is the complete caller
/// index; zero-weight pairs remain present but do not influence the fit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimilarityCorrespondenceProvenance {
    pub input_index: usize,
    pub source: Vec3,
    pub target: Vec3,
    pub transformed_source: Vec3,
    pub weight: f64,
    pub used: bool,
    pub residual: f64,
}

/// Quality, constraint, and provenance evidence for a similarity fit.
#[derive(Clone, Debug, PartialEq)]
pub struct SimilarityFitReport {
    pub correspondence_count: usize,
    pub positive_weight_correspondence_count: usize,
    pub zero_weight_correspondence_count: usize,
    pub total_weight: f64,
    /// Rounded convenience value for rendering-facing callers.
    pub source_centroid: Vec3,
    /// Rounded convenience value for rendering-facing callers.
    pub target_centroid: Vec3,
    /// Centroid actually used by the f64 solve.
    pub source_centroid_f64: [f64; 3],
    /// Centroid actually used by the f64 solve.
    pub target_centroid_f64: [f64; 3],
    pub weighted_source_scatter: f64,
    pub weighted_target_scatter: f64,
    pub weighted_scale_numerator: f64,
    /// Positive optimum before applying configured scale bounds.
    pub unconstrained_scale: f64,
    /// Scale represented by the returned f32 transform.
    pub applied_scale: f64,
    pub scale_was_clamped: bool,
    pub root_mean_square_error: f64,
    pub maximum_error: f64,
    pub reflection_candidate: bool,
    pub reflection_indeterminate: bool,
    pub correspondences: Vec<SimilarityCorrespondenceProvenance>,
}

/// Proper-similarity source-to-target transform plus auditable fit evidence.
#[derive(Clone, Debug, PartialEq)]
pub struct SimilarityFit {
    pub transform: Mat4,
    pub report: SimilarityFitReport,
}

/// Hard limits checked before similarity-ICP allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SimilarityIcpResourceLimits {
    pub maximum_source_points: usize,
    pub maximum_sampled_points: usize,
    pub maximum_report_correspondences: usize,
}

impl Default for SimilarityIcpResourceLimits {
    fn default() -> Self {
        Self {
            maximum_source_points: 10_000_000,
            maximum_sampled_points: 1_000_000,
            maximum_report_correspondences: 1_000_000,
        }
    }
}

/// Deterministic point-to-surface proper-similarity ICP controls.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimilarityIcpOptions {
    /// Maps source-local points into target space before the first iteration.
    /// It must contain one finite, strictly positive uniform scale and a proper
    /// rotation. It is canonicalized before use.
    pub initial_transform: Mat4,
    pub maximum_iterations: usize,
    pub minimum_correspondences: usize,
    /// Stable even sampling by complete source index. `None` samples all.
    pub maximum_samples: Option<usize>,
    pub maximum_correspondence_distance: f64,
    /// Fraction of distance-sorted candidates retained in `(0, 1]`.
    pub trim_fraction: f32,
    pub robust_kernel: RobustKernel,
    pub translation_tolerance: f64,
    pub rotation_tolerance_radians: f64,
    /// Tolerance on `abs(ln(incremental_scale))`; this is symmetric for
    /// expansion and contraction and is dimensionless.
    pub scale_tolerance: f64,
    pub root_mean_square_tolerance: f64,
    pub reflection_handling: ReflectionHandling,
    pub degeneracy_tolerance: f64,
    pub minimum_scale: f64,
    pub maximum_scale: f64,
    pub scale_bound_handling: ScaleBoundHandling,
    pub positive_scale_correlation_tolerance: f64,
    /// Capture one final f64 projection/provenance item per sampled point.
    pub capture_correspondence_provenance: bool,
    pub resource_limits: SimilarityIcpResourceLimits,
}

impl Default for SimilarityIcpOptions {
    fn default() -> Self {
        Self {
            initial_transform: Mat4::IDENTITY,
            maximum_iterations: 50,
            minimum_correspondences: MINIMUM_SIMILARITY_CORRESPONDENCES,
            maximum_samples: Some(4_096),
            maximum_correspondence_distance: f64::INFINITY,
            trim_fraction: 0.9,
            robust_kernel: RobustKernel::Huber { delta: 0.05 },
            translation_tolerance: 1.0e-5,
            rotation_tolerance_radians: 1.0e-5,
            scale_tolerance: 1.0e-5,
            root_mean_square_tolerance: 1.0e-7,
            reflection_handling: ReflectionHandling::Reject,
            degeneracy_tolerance: 1.0e-10,
            minimum_scale: f64::from(f32::from_bits(1)),
            maximum_scale: f64::INFINITY,
            scale_bound_handling: ScaleBoundHandling::Reject,
            positive_scale_correlation_tolerance: 128.0 * f64::EPSILON,
            capture_correspondence_provenance: true,
            resource_limits: SimilarityIcpResourceLimits::default(),
        }
    }
}

impl SimilarityIcpOptions {
    pub(crate) fn validate(mut self) -> SimilarityResult<Self> {
        if self.maximum_iterations == 0 {
            return Err(SimilarityError::InvalidOptions(
                "maximum_iterations must be nonzero",
            ));
        }
        if self.maximum_iterations > MAXIMUM_SIMILARITY_ICP_ITERATIONS {
            return Err(SimilarityError::InvalidOptions(
                "maximum_iterations exceeds the deterministic safety limit",
            ));
        }
        if self.minimum_correspondences < MINIMUM_SIMILARITY_CORRESPONDENCES {
            return Err(SimilarityError::InvalidOptions(
                "minimum_correspondences must be at least three",
            ));
        }
        if self
            .maximum_samples
            .is_some_and(|count| count < self.minimum_correspondences)
        {
            return Err(SimilarityError::InvalidOptions(
                "maximum_samples is below minimum_correspondences",
            ));
        }
        if !self.trim_fraction.is_finite() || self.trim_fraction <= 0.0 || self.trim_fraction > 1.0
        {
            return Err(SimilarityError::InvalidOptions(
                "trim_fraction must be finite and in (0, 1]",
            ));
        }
        if self.maximum_correspondence_distance.is_nan()
            || self.maximum_correspondence_distance <= 0.0
        {
            return Err(SimilarityError::InvalidOptions(
                "maximum_correspondence_distance must be positive",
            ));
        }
        for (value, message) in [
            (
                self.translation_tolerance,
                "translation_tolerance must be finite and non-negative",
            ),
            (
                self.rotation_tolerance_radians,
                "rotation_tolerance_radians must be finite and non-negative",
            ),
            (
                self.scale_tolerance,
                "scale_tolerance must be finite and non-negative",
            ),
            (
                self.root_mean_square_tolerance,
                "root_mean_square_tolerance must be finite and non-negative",
            ),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(SimilarityError::InvalidOptions(message));
            }
        }
        SimilarityFitOptions {
            reflection_handling: self.reflection_handling,
            degeneracy_tolerance: self.degeneracy_tolerance,
            minimum_scale: self.minimum_scale,
            maximum_scale: self.maximum_scale,
            scale_bound_handling: self.scale_bound_handling,
            positive_scale_correlation_tolerance: self.positive_scale_correlation_tolerance,
            capture_correspondence_provenance: false,
            resource_limits: SimilarityResourceLimits {
                maximum_correspondences: self.resource_limits.maximum_sampled_points,
            },
        }
        .validate()?;
        self.robust_kernel.validate()?;
        if self.resource_limits.maximum_source_points < self.minimum_correspondences {
            return Err(SimilarityError::InvalidOptions(
                "maximum_source_points must be at least minimum_correspondences",
            ));
        }
        if self.resource_limits.maximum_sampled_points < self.minimum_correspondences {
            return Err(SimilarityError::InvalidOptions(
                "maximum_sampled_points must be at least minimum_correspondences",
            ));
        }
        if self.capture_correspondence_provenance
            && self.resource_limits.maximum_report_correspondences < self.minimum_correspondences
        {
            return Err(SimilarityError::InvalidOptions(
                "maximum_report_correspondences must be at least minimum_correspondences when provenance is enabled",
            ));
        }
        self.initial_transform = validate_initial_similarity_transform(
            self.initial_transform,
            self.minimum_scale,
            self.maximum_scale,
            self.scale_bound_handling,
        )?;
        Ok(self)
    }
}

/// Auditable metrics for one similarity ICP update.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimilarityIcpIteration {
    pub iteration: usize,
    pub distance_candidates: usize,
    pub retained_correspondences: usize,
    pub rejected_by_distance: usize,
    pub rejected_by_trimming: usize,
    pub zero_weight_correspondences: usize,
    pub positive_weight_correspondences: usize,
    pub root_mean_square_error_before: f64,
    /// Fixed-pair robust RMS after applying this similarity update.
    pub root_mean_square_error_after: f64,
    pub translation_step: f64,
    pub rotation_step_radians: f64,
    pub unconstrained_scale_step: f64,
    pub applied_scale_step: f64,
    pub scale_step_log_magnitude: f64,
    pub composed_scale: f64,
    pub scale_was_clamped: bool,
    pub reflection_candidate: bool,
    pub reflection_indeterminate: bool,
}

/// Final quality, convergence, and f64 projection evidence.
#[derive(Clone, Debug, PartialEq)]
pub struct SimilarityIcpReport {
    pub termination: IcpTermination,
    pub iterations: Vec<SimilarityIcpIteration>,
    pub source_point_count: usize,
    pub sampled_point_count: usize,
    pub final_correspondence_count: usize,
    pub final_positive_weight_correspondence_count: usize,
    pub final_zero_weight_correspondence_count: usize,
    pub final_rejected_by_distance: usize,
    pub final_rejected_by_trimming: usize,
    pub initial_root_mean_square_error: f64,
    pub final_root_mean_square_error: f64,
    pub final_median_error: f64,
    pub final_maximum_error: f64,
    pub final_scale: f64,
    pub scale_clamp_observed: bool,
    pub reflection_candidate_observed: bool,
    pub reflection_indeterminate_observed: bool,
    pub final_correspondences: Vec<IcpCorrespondenceProvenance>,
}

impl SimilarityIcpReport {
    pub fn converged(&self) -> bool {
        self.termination != IcpTermination::MaximumIterations
    }
}

/// Proper-similarity source-to-target transform plus convergence evidence.
#[derive(Clone, Debug, PartialEq)]
pub struct SimilarityIcpResult {
    pub transform: Mat4,
    pub report: SimilarityIcpReport,
}

/// Reusable corresponding target points and weights.
///
/// Preparing validates and copies the immutable target and weight arrays once.
/// Repeated fits avoid rebuilding those owned inputs. The closed-form solve is
/// otherwise identical to [`fit_similarity_correspondences`], so cold and
/// prepared results are bit-for-bit equal for the same options.
#[derive(Clone, Debug)]
pub struct PreparedSimilarityTarget {
    target: Vec<Vec3>,
    weights: Option<Vec<f32>>,
    target_centroid: [f64; 3],
    weighted_target_scatter: f64,
    total_weight: f64,
    positive_weight_count: usize,
}

impl PreparedSimilarityTarget {
    pub fn new(
        target: &[Vec3],
        weights: Option<&[f32]>,
        limits: SimilarityResourceLimits,
    ) -> SimilarityResult<Self> {
        validate_correspondence_count(target.len(), limits)?;
        validate_weight_count(target.len(), weights)?;

        let mut owned_target = try_vec_with_capacity(target.len(), "prepared target points")?;
        owned_target.extend_from_slice(target);
        let owned_weights = copy_weights(weights)?;
        Self::from_owned(owned_target, owned_weights)
    }

    fn from_owned(target: Vec<Vec3>, weights: Option<Vec<f32>>) -> SimilarityResult<Self> {
        debug_assert!(
            weights
                .as_ref()
                .is_none_or(|values| values.len() == target.len())
        );
        let statistics = weighted_statistics(&target, weights.as_deref(), true)?;
        Ok(Self {
            target,
            weights,
            target_centroid: statistics.centroid,
            weighted_target_scatter: statistics.scatter,
            total_weight: statistics.total_weight,
            positive_weight_count: statistics.positive_count,
        })
    }

    /// Prepares every stored mesh vertex. Triangle connectivity, winding,
    /// manifoldness, and attributes do not participate.
    pub fn from_mesh_vertices(
        target: &Mesh,
        weights: Option<&[f32]>,
        limits: SimilarityResourceLimits,
    ) -> SimilarityResult<Self> {
        validate_correspondence_count(target.vertex_count(), limits)?;
        validate_weight_count(target.vertex_count(), weights)?;
        let mut points = try_vec_with_capacity(target.vertex_count(), "target mesh vertices")?;
        points.extend(target.vertices().iter().copied().map(Vec3::from));
        let weights = copy_weights(weights)?;
        Self::from_owned(points, weights)
    }

    pub fn correspondence_count(&self) -> usize {
        self.target.len()
    }

    pub fn positive_weight_correspondence_count(&self) -> usize {
        self.positive_weight_count
    }

    pub fn allocation_byte_size(&self) -> usize {
        self.target
            .capacity()
            .saturating_mul(std::mem::size_of::<Vec3>())
            .saturating_add(self.weights.as_ref().map_or(0, |weights| {
                weights
                    .capacity()
                    .saturating_mul(std::mem::size_of::<f32>())
            }))
    }

    pub fn fit(
        &self,
        source: &[Vec3],
        options: SimilarityFitOptions,
    ) -> SimilarityResult<SimilarityFit> {
        let options = options.validate()?;
        validate_correspondence_count(source.len(), options.resource_limits)?;
        if source.len() != self.target.len() {
            return Err(RegistrationError::MismatchedPointCount {
                source_count: source.len(),
                target_count: self.target.len(),
            }
            .into());
        }
        let solved = solve_similarity_transform(
            source,
            &self.target,
            self.weights.as_deref(),
            options,
            self.target_centroid,
            self.weighted_target_scatter,
        )?;
        let source_statistics = solved.source_statistics;
        let target_statistics = solved.target_statistics;
        debug_assert_eq!(source_statistics.positive_count, self.positive_weight_count);
        debug_assert_eq!(source_statistics.total_weight, self.total_weight);
        debug_assert_eq!(target_statistics.positive_count, self.positive_weight_count);
        debug_assert_eq!(target_statistics.total_weight, self.total_weight);
        let numerator = solved.numerator;
        let scale = solved.scale;
        let transform = solved.transform;

        let mut squared_error = CompensatedSum::default();
        let mut maximum_error = 0.0_f64;
        let mut correspondences = if options.capture_correspondence_provenance {
            try_vec_with_capacity(source.len(), "similarity correspondence provenance")?
        } else {
            Vec::new()
        };
        for (index, &source_point) in source.iter().enumerate() {
            let target_point = self.target[index];
            let transformed_source = transform.transform_point3(source_point);
            if !transformed_source.is_finite() {
                return Err(SimilarityError::UnrepresentableTransform);
            }
            let residual = distance_f64(to_f64(transformed_source), to_f64(target_point));
            let weight = weight_at(self.weights.as_deref(), index);
            if weight > 0.0 {
                squared_error.add(weight * residual * residual);
                maximum_error = maximum_error.max(residual);
            }
            if options.capture_correspondence_provenance {
                correspondences.push(SimilarityCorrespondenceProvenance {
                    input_index: index,
                    source: source_point,
                    target: target_point,
                    transformed_source,
                    weight,
                    used: weight > 0.0,
                    residual,
                });
            }
        }

        Ok(SimilarityFit {
            transform,
            report: SimilarityFitReport {
                correspondence_count: source.len(),
                positive_weight_correspondence_count: source_statistics.positive_count,
                zero_weight_correspondence_count: source.len() - source_statistics.positive_count,
                total_weight: source_statistics.total_weight,
                source_centroid: checked_vec3(source_statistics.centroid)?,
                target_centroid: checked_vec3(target_statistics.centroid)?,
                source_centroid_f64: source_statistics.centroid,
                target_centroid_f64: target_statistics.centroid,
                weighted_source_scatter: source_statistics.scatter,
                weighted_target_scatter: target_statistics.scatter,
                weighted_scale_numerator: numerator,
                unconstrained_scale: scale.unconstrained,
                applied_scale: scale.applied,
                scale_was_clamped: scale.was_clamped,
                root_mean_square_error: (squared_error.total() / source_statistics.total_weight)
                    .sqrt(),
                maximum_error,
                reflection_candidate: solved.reflection_candidate,
                reflection_indeterminate: solved.reflection_indeterminate,
                correspondences,
            },
        })
    }

    pub fn fit_mesh_vertices(
        &self,
        source: &Mesh,
        options: SimilarityFitOptions,
    ) -> SimilarityResult<SimilarityFit> {
        let options = options.validate()?;
        validate_correspondence_count(source.vertex_count(), options.resource_limits)?;
        if source.vertex_count() != self.target.len() {
            return Err(RegistrationError::MismatchedPointCount {
                source_count: source.vertex_count(),
                target_count: self.target.len(),
            }
            .into());
        }
        let mut points = try_vec_with_capacity(source.vertex_count(), "source mesh vertices")?;
        points.extend(source.vertices().iter().copied().map(Vec3::from));
        self.fit(&points, options)
    }
}

/// Fits one finite proper-similarity transform to corresponding point pairs.
///
/// Positive weights influence centroids, rotation, scale, translation, and
/// reported RMS. Zero weights exclude a pair while retaining its provenance.
/// Weighted accumulation is sequential and compensated. Unweighted fitting
/// uses deterministic fixed-size moment blocks for large inputs, so results do
/// not depend on a Rayon pool size or scheduler.
pub fn fit_similarity_correspondences(
    source: &[Vec3],
    target: &[Vec3],
    weights: Option<&[f32]>,
    options: SimilarityFitOptions,
) -> SimilarityResult<SimilarityFit> {
    let options = options.validate()?;
    if source.len() != target.len() {
        return Err(RegistrationError::MismatchedPointCount {
            source_count: source.len(),
            target_count: target.len(),
        }
        .into());
    }
    let prepared = PreparedSimilarityTarget::new(target, weights, options.resource_limits)?;
    prepared.fit(source, options)
}

/// Fits only the finite proper-similarity transform for paired points.
///
/// This is the transform-only counterpart to [`fit_similarity_correspondences`].
/// It applies the same validation, proper-rotation policy, positive-scale
/// solve, and scale bounds without making the final residual/provenance pass.
pub fn fit_similarity_transform_correspondences(
    source: &[Vec3],
    target: &[Vec3],
    weights: Option<&[f32]>,
    options: SimilarityFitOptions,
) -> SimilarityResult<Mat4> {
    let options = options.validate()?;
    validate_correspondence_count(source.len(), options.resource_limits)?;
    validate_correspondence_count(target.len(), options.resource_limits)?;
    if source.len() != target.len() {
        return Err(RegistrationError::MismatchedPointCount {
            source_count: source.len(),
            target_count: target.len(),
        }
        .into());
    }
    validate_weight_count(target.len(), weights)?;
    if weights.is_none() {
        return Ok(solve_unweighted_similarity_transform(source, target, options)?.transform);
    }
    let target_statistics = weighted_statistics(target, weights, true)?;
    Ok(solve_similarity_transform(
        source,
        target,
        weights,
        options,
        target_statistics.centroid,
        target_statistics.scatter,
    )?
    .transform)
}

/// Fits corresponding mesh vertices. Connectivity, topology, winding,
/// materials, and vertex attributes are deliberately untouched.
pub fn fit_mesh_vertex_correspondences(
    source: &Mesh,
    target: &Mesh,
    weights: Option<&[f32]>,
    options: SimilarityFitOptions,
) -> SimilarityResult<SimilarityFit> {
    let options = options.validate()?;
    validate_correspondence_count(source.vertex_count(), options.resource_limits)?;
    validate_correspondence_count(target.vertex_count(), options.resource_limits)?;
    if source.vertex_count() != target.vertex_count() {
        return Err(RegistrationError::MismatchedPointCount {
            source_count: source.vertex_count(),
            target_count: target.vertex_count(),
        }
        .into());
    }
    validate_weight_count(target.vertex_count(), weights)?;
    let prepared =
        PreparedSimilarityTarget::from_mesh_vertices(target, weights, options.resource_limits)?;
    let mut source_points = try_vec_with_capacity(source.vertex_count(), "source mesh vertices")?;
    source_points.extend(source.vertices().iter().copied().map(Vec3::from));
    prepared.fit(&source_points, options)
}

/// Cold point-to-surface similarity ICP using the mesh retained by `target`.
/// Prepare [`PreparedRegistrationSurface`] for repeated calls.
pub fn register_points_similarity_to_surface(
    source_points: &[Vec3],
    target: &MeshQuery,
    options: SimilarityIcpOptions,
) -> SimilarityResult<SimilarityIcpResult> {
    let options = options.validate()?;
    preflight_icp_source_count(source_points.len(), options)?;
    let target = PreparedRegistrationSurface::from_mesh_query(target)?;
    register_points_similarity_to_prepared_surface(source_points, &target, options)
}

/// Registers arbitrary source points against reusable certified f64 target
/// acceleration. Sampling and parallel closest-point evaluation preserve input
/// order, so results are independent of the Rayon pool width.
pub fn register_points_similarity_to_prepared_surface(
    source_points: &[Vec3],
    target: &PreparedRegistrationSurface,
    options: SimilarityIcpOptions,
) -> SimilarityResult<SimilarityIcpResult> {
    let original_initial_transform = options.initial_transform;
    let options = options.validate()?;
    preflight_icp_source_count(source_points.len(), options)?;
    if target.triangle_count() == 0 {
        return Err(RegistrationError::EmptyTargetSurface.into());
    }
    validate_icp_source_points(source_points)?;
    let sample_indices = similarity_sample_indices(source_points.len(), options.maximum_samples)?;
    if sample_indices.len() < options.minimum_correspondences {
        return Err(RegistrationError::InsufficientCorrespondences {
            required: options.minimum_correspondences,
            found: sample_indices.len(),
        }
        .into());
    }
    if sample_indices.len() > options.resource_limits.maximum_sampled_points {
        return Err(SimilarityError::SampleLimitExceeded {
            count: sample_indices.len(),
            limit: options.resource_limits.maximum_sampled_points,
        });
    }
    if options.capture_correspondence_provenance
        && sample_indices.len() > options.resource_limits.maximum_report_correspondences
    {
        return Err(SimilarityError::ReportLimitExceeded {
            count: sample_indices.len(),
            limit: options.resource_limits.maximum_report_correspondences,
        });
    }

    let original_scale = similarity_components(original_initial_transform)
        .map(|components| components.scale)
        .ok();
    let mut transform = options.initial_transform;
    let mut scale_clamp_observed = original_scale
        .is_some_and(|scale| scale < options.minimum_scale || scale > options.maximum_scale);
    let mut iterations = try_vec_with_capacity(
        options.maximum_iterations,
        "similarity ICP iteration report",
    )?;
    let mut initial_root_mean_square_error = None;
    let mut reflection_candidate_observed = false;
    let mut reflection_indeterminate_observed = false;
    let mut termination = IcpTermination::MaximumIterations;

    for iteration in 0..options.maximum_iterations {
        let selection = select_similarity_correspondences(
            source_points,
            &sample_indices,
            transform,
            target,
            options,
            iteration,
            false,
        )?;
        initial_root_mean_square_error.get_or_insert(selection.root_mean_square_error);
        let retained_count = selection.retained.len();
        let mut source =
            try_vec_with_capacity(retained_count, "retained similarity f64 source points")?;
        let mut targets =
            try_vec_with_capacity(retained_count, "retained similarity f64 target points")?;
        let mut weights =
            try_vec_with_capacity(retained_count, "similarity robust correspondence weights")?;
        for correspondence in &selection.retained {
            source.push(correspondence.source_world_f64);
            targets.push(correspondence.target_position_f64);
            weights.push(options.robust_kernel.weight(correspondence.distance()));
        }
        let zero_weight_correspondences = weights.iter().filter(|&&weight| weight == 0.0).count();
        let positive_weight_correspondences = weights.len() - zero_weight_correspondences;
        let current_scale = similarity_components(transform)?.scale;
        let minimum_step_scale = options.minimum_scale / current_scale;
        let maximum_step_scale = options.maximum_scale / current_scale;
        let step = match fit_similarity_step_f64(
            &source,
            &targets,
            &weights,
            SimilarityStepOptions {
                reflection_handling: options.reflection_handling,
                degeneracy_tolerance: options.degeneracy_tolerance,
                minimum_scale: minimum_step_scale,
                maximum_scale: maximum_step_scale,
                scale_bound_handling: options.scale_bound_handling,
                positive_scale_correlation_tolerance: options.positive_scale_correlation_tolerance,
            },
        ) {
            Err(SimilarityError::ScaleOutsideBounds { scale, .. }) => {
                return Err(SimilarityError::ScaleOutsideBounds {
                    scale: scale * current_scale,
                    minimum: options.minimum_scale,
                    maximum: options.maximum_scale,
                });
            }
            result => result?,
        };
        reflection_candidate_observed |= step.reflection_candidate;
        reflection_indeterminate_observed |= step.reflection_indeterminate;
        scale_clamp_observed |= step.scale_was_clamped;
        let translation_step = vector_length_f64(step.transform.w_axis.truncate());
        let rotation_step_radians = similarity_rotation_angle(step.transform)?;
        let scale_step_log_magnitude = step.applied_scale.ln().abs();
        transform = compose_similarity_transforms(
            step.transform,
            transform,
            options.minimum_scale,
            options.maximum_scale,
        )?;
        let composed_scale = similarity_components(transform)?.scale;

        iterations.push(SimilarityIcpIteration {
            iteration,
            distance_candidates: selection.distance_candidates,
            retained_correspondences: selection.retained.len(),
            rejected_by_distance: selection.rejected_by_distance,
            rejected_by_trimming: selection.rejected_by_trimming,
            zero_weight_correspondences,
            positive_weight_correspondences,
            root_mean_square_error_before: selection.root_mean_square_error,
            root_mean_square_error_after: step.root_mean_square_error,
            translation_step,
            rotation_step_radians,
            unconstrained_scale_step: step.unconstrained_scale,
            applied_scale_step: step.applied_scale,
            scale_step_log_magnitude,
            composed_scale,
            scale_was_clamped: step.scale_was_clamped,
            reflection_candidate: step.reflection_candidate,
            reflection_indeterminate: step.reflection_indeterminate,
        });

        let converged_step = translation_step <= options.translation_tolerance
            && rotation_step_radians <= options.rotation_tolerance_radians
            && scale_step_log_magnitude <= options.scale_tolerance;
        let converged_error = step.root_mean_square_error <= options.root_mean_square_tolerance;
        if converged_step || converged_error {
            termination = if converged_step {
                IcpTermination::ConvergedStep
            } else {
                IcpTermination::ConvergedError
            };
            break;
        }
    }

    let final_selection = select_similarity_correspondences(
        source_points,
        &sample_indices,
        transform,
        target,
        options,
        iterations.len(),
        options.capture_correspondence_provenance,
    )?;
    let final_scale = similarity_components(transform)?.scale;
    Ok(SimilarityIcpResult {
        transform,
        report: SimilarityIcpReport {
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
            final_scale,
            scale_clamp_observed,
            reflection_candidate_observed,
            reflection_indeterminate_observed,
            final_correspondences: final_selection.provenance,
            iterations,
        },
    })
}

/// Cold mesh-to-surface compatibility path through a generic query.
pub fn register_mesh_similarity_to_surface(
    source: &Mesh,
    target: &MeshQuery,
    options: SimilarityIcpOptions,
) -> SimilarityResult<SimilarityIcpResult> {
    let options = options.validate()?;
    preflight_icp_source_count(source.vertex_count(), options)?;
    let target = PreparedRegistrationSurface::from_mesh_query(target)?;
    register_mesh_similarity_to_prepared_surface(source, &target, options)
}

/// Registers deterministically sampled source mesh vertices against a prepared
/// target. Source and target topology are never required or modified.
pub fn register_mesh_similarity_to_prepared_surface(
    source: &Mesh,
    target: &PreparedRegistrationSurface,
    options: SimilarityIcpOptions,
) -> SimilarityResult<SimilarityIcpResult> {
    let options = options.validate()?;
    preflight_icp_source_count(source.vertex_count(), options)?;
    let mut source_points =
        try_vec_with_capacity(source.vertex_count(), "source mesh similarity ICP points")?;
    source_points.extend(source.vertices().iter().copied().map(Vec3::from));
    register_points_similarity_to_prepared_surface(&source_points, target, options)
}

/// One-shot mesh-to-mesh proper-similarity registration.
pub fn register_meshes_similarity(
    source: &Mesh,
    target: &Mesh,
    options: SimilarityIcpOptions,
) -> SimilarityResult<SimilarityIcpResult> {
    let options = options.validate()?;
    preflight_icp_source_count(source.vertex_count(), options)?;
    let target = PreparedRegistrationSurface::new(target)?;
    register_mesh_similarity_to_prepared_surface(source, &target, options)
}

#[derive(Clone, Copy, Debug)]
struct SimilarityIcpCorrespondence {
    source_index: usize,
    source_world_f64: [f64; 3],
    target_triangle: u32,
    target_barycentric_f64: [f64; 3],
    target_position_f64: [f64; 3],
    distance_squared: f64,
}

impl SimilarityIcpCorrespondence {
    fn distance(self) -> f64 {
        self.distance_squared.sqrt()
    }

    fn provenance(
        self,
        robust_kernel: RobustKernel,
        status: IcpCorrespondenceStatus,
    ) -> SimilarityResult<IcpCorrespondenceProvenance> {
        Ok(IcpCorrespondenceProvenance {
            source_index: self.source_index,
            target_triangle: self.target_triangle,
            target_barycentric: checked_vec3(self.target_barycentric_f64)?,
            target_barycentric_f64: self.target_barycentric_f64,
            target_position: checked_vec3(self.target_position_f64)?,
            target_position_f64: self.target_position_f64,
            distance: self.distance(),
            robust_weight: robust_kernel.weight(self.distance()),
            status,
        })
    }
}

#[derive(Debug)]
struct SimilarityCorrespondenceSelection {
    retained: Vec<SimilarityIcpCorrespondence>,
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

fn select_similarity_correspondences(
    source_points: &[Vec3],
    sample_indices: &[usize],
    transform: Mat4,
    target: &PreparedRegistrationSurface,
    options: SimilarityIcpOptions,
    iteration: usize,
    capture_provenance: bool,
) -> SimilarityResult<SimilarityCorrespondenceSelection> {
    let mut transformed = try_vec_with_capacity(
        sample_indices.len(),
        "f64 transformed similarity source samples",
    )?;
    for &index in sample_indices {
        let point = transform_point_f64(transform, source_points[index]);
        if !point.iter().all(|value| value.is_finite()) {
            return Err(RegistrationError::NonFiniteTransformedPoint { index, iteration }.into());
        }
        transformed.push(point);
    }
    let mut closest = try_vec_with_capacity(
        sample_indices.len(),
        "certified f64 similarity closest-point results",
    )?;
    if transformed.is_empty() {
        return Err(RegistrationError::NoUsableCorrespondences { iteration }.into());
    }
    closest.resize(sample_indices.len(), target.closest(transformed[0]));
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if transformed.len() >= PARALLEL_SIMILARITY_CORRESPONDENCE_THRESHOLD {
        closest
            .par_iter_mut()
            .zip(transformed.par_iter())
            .for_each(|(output, &point)| *output = target.closest(point));
    } else {
        for (output, &point) in closest.iter_mut().zip(&transformed) {
            *output = target.closest(point);
        }
    }
    #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
    for (output, &point) in closest.iter_mut().zip(&transformed) {
        *output = target.closest(point);
    }

    let mut candidates =
        try_vec_with_capacity(sample_indices.len(), "similarity distance candidates")?;
    let mut distance_rejected = if capture_provenance {
        try_vec_with_capacity(
            sample_indices.len(),
            "similarity distance-rejected provenance",
        )?
    } else {
        Vec::new()
    };
    for (sample, (source_world_f64, projection)) in transformed.into_iter().zip(closest).enumerate()
    {
        if !projection.position.iter().all(|value| value.is_finite())
            || !projection.distance_squared.is_finite()
        {
            return Err(RegistrationError::NoUsableCorrespondences { iteration }.into());
        }
        let correspondence = SimilarityIcpCorrespondence {
            source_index: sample_indices[sample],
            source_world_f64,
            target_triangle: projection.triangle,
            target_barycentric_f64: projection.barycentric,
            target_position_f64: projection.position,
            distance_squared: projection.distance_squared,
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
        return Err(RegistrationError::NoUsableCorrespondences { iteration }.into());
    }
    candidates.sort_unstable_by(|left, right| {
        left.distance_squared
            .total_cmp(&right.distance_squared)
            .then_with(|| left.source_index.cmp(&right.source_index))
    });
    let retained_count = ((distance_candidates as f64) * f64::from(options.trim_fraction))
        .ceil()
        .min(distance_candidates as f64) as usize;
    if retained_count < options.minimum_correspondences {
        return Err(RegistrationError::InsufficientCorrespondences {
            required: options.minimum_correspondences,
            found: retained_count,
        }
        .into());
    }
    let rejected_by_trimming = distance_candidates - retained_count;
    let mut trimmed =
        try_vec_with_capacity(rejected_by_trimming, "trimmed similarity correspondences")?;
    trimmed.extend(candidates.drain(retained_count..));

    let mut total_weight = CompensatedSum::default();
    let mut squared_error = CompensatedSum::default();
    let mut errors = try_vec_with_capacity(
        candidates.len(),
        "retained similarity correspondence errors",
    )?;
    let mut zero_weight_correspondences = 0;
    for correspondence in &candidates {
        let error = correspondence.distance();
        let weight = options.robust_kernel.weight(error);
        zero_weight_correspondences += usize::from(weight == 0.0);
        total_weight.add(weight);
        squared_error.add(weight * error * error);
        errors.push(error);
    }
    let positive_weight_correspondences = candidates.len() - zero_weight_correspondences;
    if positive_weight_correspondences < options.minimum_correspondences {
        return Err(RegistrationError::InsufficientCorrespondences {
            required: options.minimum_correspondences,
            found: positive_weight_correspondences,
        }
        .into());
    }
    let median_error = if errors.len() & 1 == 0 {
        (errors[errors.len() / 2 - 1] + errors[errors.len() / 2]) * 0.5
    } else {
        errors[errors.len() / 2]
    };
    let maximum_error = errors.last().copied().unwrap_or(0.0);
    let mut provenance = if capture_provenance {
        try_vec_with_capacity(
            sample_indices.len(),
            "final similarity correspondence provenance",
        )?
    } else {
        Vec::new()
    };
    if capture_provenance {
        for correspondence in distance_rejected {
            provenance.push(correspondence.provenance(
                options.robust_kernel,
                IcpCorrespondenceStatus::RejectedByDistance,
            )?);
        }
        for correspondence in trimmed {
            provenance.push(correspondence.provenance(
                options.robust_kernel,
                IcpCorrespondenceStatus::RejectedByTrimming,
            )?);
        }
        for &correspondence in &candidates {
            let status = if options.robust_kernel.weight(correspondence.distance()) == 0.0 {
                IcpCorrespondenceStatus::RetainedZeroWeight
            } else {
                IcpCorrespondenceStatus::RetainedPositiveWeight
            };
            provenance.push(correspondence.provenance(options.robust_kernel, status)?);
        }
        provenance.sort_unstable_by_key(|item| item.source_index);
    }
    let total_weight = total_weight.total();
    Ok(SimilarityCorrespondenceSelection {
        retained: candidates,
        distance_candidates,
        rejected_by_distance,
        rejected_by_trimming,
        positive_weight_correspondences,
        zero_weight_correspondences,
        root_mean_square_error: (squared_error.total() / total_weight).sqrt(),
        median_error,
        maximum_error,
        provenance,
    })
}

#[derive(Clone, Copy, Debug)]
struct SimilarityStepOptions {
    reflection_handling: ReflectionHandling,
    degeneracy_tolerance: f64,
    minimum_scale: f64,
    maximum_scale: f64,
    scale_bound_handling: ScaleBoundHandling,
    positive_scale_correlation_tolerance: f64,
}

#[derive(Clone, Copy, Debug)]
struct SimilarityStepFit {
    transform: Mat4,
    unconstrained_scale: f64,
    applied_scale: f64,
    scale_was_clamped: bool,
    root_mean_square_error: f64,
    reflection_candidate: bool,
    reflection_indeterminate: bool,
}

fn fit_similarity_step_f64(
    source: &[[f64; 3]],
    target: &[[f64; 3]],
    weights: &[f64],
    options: SimilarityStepOptions,
) -> SimilarityResult<SimilarityStepFit> {
    if source.len() != target.len() {
        return Err(RegistrationError::MismatchedPointCount {
            source_count: source.len(),
            target_count: target.len(),
        }
        .into());
    }
    if weights.len() != source.len() {
        return Err(RegistrationError::MismatchedWeightCount {
            points: source.len(),
            weights: weights.len(),
        }
        .into());
    }
    let source_statistics = weighted_statistics_f64(source, weights, false)?;
    let target_statistics = weighted_statistics_f64(target, weights, true)?;
    let rotation = fit_proper_rotation_correspondences_f64(
        source,
        target,
        weights,
        RigidFitOptions {
            reflection_handling: options.reflection_handling,
            degeneracy_tolerance: options.degeneracy_tolerance,
        },
    )?;
    let mut numerator = CompensatedSum::default();
    for (index, source_point) in source.iter().enumerate() {
        let weight = weights[index];
        if weight == 0.0 {
            continue;
        }
        let source_delta = subtract(*source_point, source_statistics.centroid);
        let target_delta = subtract(target[index], target_statistics.centroid);
        let rotated = transform_direction_f64(rotation.rotation, source_delta);
        numerator.add(weight * dot(rotated, target_delta));
    }
    let scale = solve_scale(
        numerator.total(),
        source_statistics.scatter,
        target_statistics.scatter,
        options.minimum_scale,
        options.maximum_scale,
        options.scale_bound_handling,
        options.positive_scale_correlation_tolerance,
    )?;
    let transform = build_similarity_transform(
        rotation.rotation,
        source_statistics.centroid,
        target_statistics.centroid,
        scale.applied,
    )?;
    let mut squared_error = CompensatedSum::default();
    for (index, source_point) in source.iter().enumerate() {
        let weight = weights[index];
        if weight == 0.0 {
            continue;
        }
        let transformed = transform_point_array_f64(transform, *source_point);
        let residual = distance_f64(transformed, target[index]);
        squared_error.add(weight * residual * residual);
    }
    Ok(SimilarityStepFit {
        transform,
        unconstrained_scale: scale.unconstrained,
        applied_scale: scale.applied,
        scale_was_clamped: scale.was_clamped,
        root_mean_square_error: (squared_error.total() / source_statistics.total_weight).sqrt(),
        reflection_candidate: rotation.reflection_candidate,
        reflection_indeterminate: rotation.reflection_indeterminate,
    })
}

#[derive(Clone, Copy, Debug)]
struct ScaleSolve {
    unconstrained: f64,
    applied: f64,
    was_clamped: bool,
}

fn solve_scale(
    numerator: f64,
    source_scatter: f64,
    target_scatter: f64,
    minimum_scale: f64,
    maximum_scale: f64,
    bound_handling: ScaleBoundHandling,
    positive_correlation_tolerance: f64,
) -> SimilarityResult<ScaleSolve> {
    let correlation_norm = (source_scatter * target_scatter).sqrt();
    if !numerator.is_finite()
        || !correlation_norm.is_finite()
        || numerator <= positive_correlation_tolerance * correlation_norm
    {
        return Err(SimilarityError::NonPositiveScale);
    }
    let unconstrained = numerator / source_scatter;
    if !unconstrained.is_finite() || unconstrained <= 0.0 {
        return Err(SimilarityError::NonPositiveScale);
    }
    let outside_bounds = unconstrained < minimum_scale || unconstrained > maximum_scale;
    let constrained = if outside_bounds {
        match bound_handling {
            ScaleBoundHandling::Reject => {
                return Err(SimilarityError::ScaleOutsideBounds {
                    scale: unconstrained,
                    minimum: minimum_scale,
                    maximum: maximum_scale,
                });
            }
            ScaleBoundHandling::Clamp => unconstrained.clamp(minimum_scale, maximum_scale),
        }
    } else {
        unconstrained
    };
    Ok(ScaleSolve {
        unconstrained,
        applied: representable_scale_in_bounds(constrained, minimum_scale, maximum_scale)?,
        was_clamped: outside_bounds,
    })
}

fn representable_scale_in_bounds(
    requested: f64,
    minimum_scale: f64,
    maximum_scale: f64,
) -> SimilarityResult<f64> {
    let mut scale = requested as f32;
    if !scale.is_finite() || scale <= 0.0 {
        return Err(SimilarityError::UnrepresentableTransform);
    }
    if f64::from(scale) < minimum_scale {
        scale = next_up_positive_f32(scale);
    }
    if f64::from(scale) > maximum_scale {
        scale = next_down_positive_f32(scale);
    }
    let applied = f64::from(scale);
    if !scale.is_finite() || scale <= 0.0 || applied < minimum_scale || applied > maximum_scale {
        return Err(SimilarityError::UnrepresentableTransform);
    }
    Ok(applied)
}

fn build_similarity_transform(
    rotation: Mat4,
    source_centroid: [f64; 3],
    target_centroid: [f64; 3],
    applied_scale: f64,
) -> SimilarityResult<Mat4> {
    let scale = applied_scale as f32;
    if !scale.is_finite() || scale <= 0.0 || f64::from(scale) != applied_scale {
        return Err(SimilarityError::UnrepresentableTransform);
    }
    let rotated_source_centroid = transform_direction_f64(rotation, source_centroid);
    let translation_f64 = std::array::from_fn(|axis| {
        target_centroid[axis] - applied_scale * rotated_source_centroid[axis]
    });
    let translation = checked_vec3(translation_f64)?;
    let transform = Mat4::from_cols(
        rotation.x_axis * scale,
        rotation.y_axis * scale,
        rotation.z_axis * scale,
        translation.extend(1.0),
    );
    similarity_components(transform).map_err(|_| SimilarityError::UnrepresentableTransform)?;
    Ok(transform)
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SimilarityComponents {
    pub(crate) scale: f64,
    pub(crate) rotation: Quat,
    pub(crate) translation: Vec3,
}

pub(crate) fn similarity_components(transform: Mat4) -> SimilarityResult<SimilarityComponents> {
    if !transform.is_finite()
        || transform.x_axis.w != 0.0
        || transform.y_axis.w != 0.0
        || transform.z_axis.w != 0.0
        || transform.w_axis.w != 1.0
    {
        return Err(SimilarityError::InvalidInitialTransform);
    }
    let x = to_f64(transform.x_axis.truncate());
    let y = to_f64(transform.y_axis.truncate());
    let z = to_f64(transform.z_axis.truncate());
    let x_length = dot(x, x).sqrt();
    let y_length = dot(y, y).sqrt();
    let z_length = dot(z, z).sqrt();
    let scale = (x_length + y_length + z_length) / 3.0;
    if !scale.is_finite() || scale <= 0.0 {
        return Err(SimilarityError::InvalidInitialTransform);
    }
    let scale_squared = scale * scale;
    let relative = |value: f64| value.abs() / scale_squared;
    let determinant = x[0] * (y[1] * z[2] - y[2] * z[1]) - x[1] * (y[0] * z[2] - y[2] * z[0])
        + x[2] * (y[0] * z[1] - y[1] * z[0]);
    if determinant <= 0.0
        || (x_length / scale - 1.0).abs() > SIMILARITY_VALIDATION_TOLERANCE
        || (y_length / scale - 1.0).abs() > SIMILARITY_VALIDATION_TOLERANCE
        || (z_length / scale - 1.0).abs() > SIMILARITY_VALIDATION_TOLERANCE
        || relative(dot(x, y)) > SIMILARITY_VALIDATION_TOLERANCE
        || relative(dot(x, z)) > SIMILARITY_VALIDATION_TOLERANCE
        || relative(dot(y, z)) > SIMILARITY_VALIDATION_TOLERANCE
        || (determinant / (scale * scale_squared) - 1.0).abs()
            > 3.0 * SIMILARITY_VALIDATION_TOLERANCE
    {
        return Err(SimilarityError::InvalidInitialTransform);
    }
    let normalized_axis =
        |axis: [f64; 3]| checked_vec3(std::array::from_fn(|component| axis[component] / scale));
    let normalized = Mat4::from_cols(
        normalized_axis(x)?.extend(0.0),
        normalized_axis(y)?.extend(0.0),
        normalized_axis(z)?.extend(0.0),
        Vec3::ZERO.extend(1.0),
    );
    let rotation = Quat::from_mat4(&normalized).normalize();
    if !rotation.is_finite() {
        return Err(SimilarityError::InvalidInitialTransform);
    }
    Ok(SimilarityComponents {
        scale,
        rotation,
        translation: transform.w_axis.truncate(),
    })
}

fn validate_initial_similarity_transform(
    transform: Mat4,
    minimum_scale: f64,
    maximum_scale: f64,
    handling: ScaleBoundHandling,
) -> SimilarityResult<Mat4> {
    let components = similarity_components(transform)?;
    let scale = if components.scale < minimum_scale || components.scale > maximum_scale {
        match handling {
            ScaleBoundHandling::Reject => {
                return Err(SimilarityError::ScaleOutsideBounds {
                    scale: components.scale,
                    minimum: minimum_scale,
                    maximum: maximum_scale,
                });
            }
            ScaleBoundHandling::Clamp => components.scale.clamp(minimum_scale, maximum_scale),
        }
    } else {
        components.scale
    };
    let applied_scale = representable_scale_in_bounds(scale, minimum_scale, maximum_scale)? as f32;
    let canonical = Mat4::from_scale_rotation_translation(
        Vec3::splat(applied_scale),
        components.rotation,
        components.translation,
    );
    similarity_components(canonical)?;
    Ok(canonical)
}

fn compose_similarity_transforms(
    left: Mat4,
    right: Mat4,
    minimum_scale: f64,
    maximum_scale: f64,
) -> SimilarityResult<Mat4> {
    let left = similarity_components(left)?;
    let right = similarity_components(right)?;
    let scale =
        representable_scale_in_bounds(left.scale * right.scale, minimum_scale, maximum_scale)?
            as f32;
    let rotation = (left.rotation * right.rotation).normalize();
    if !rotation.is_finite() {
        return Err(SimilarityError::UnrepresentableTransform);
    }
    let translation_f64 = transform_point_array_f64(
        Mat4::from_scale_rotation_translation(
            Vec3::splat(left.scale as f32),
            left.rotation,
            left.translation,
        ),
        to_f64(right.translation),
    );
    let transform = Mat4::from_scale_rotation_translation(
        Vec3::splat(scale),
        rotation,
        checked_vec3(translation_f64)?,
    );
    similarity_components(transform).map_err(|_| SimilarityError::UnrepresentableTransform)?;
    Ok(transform)
}

fn similarity_rotation_angle(transform: Mat4) -> SimilarityResult<f64> {
    let rotation = similarity_components(transform)?.rotation;
    Ok(2.0 * f64::from(rotation.w.abs().clamp(0.0, 1.0)).acos())
}

fn vector_length_f64(vector: Vec3) -> f64 {
    dot(to_f64(vector), to_f64(vector)).sqrt()
}

fn transform_point_f64(transform: Mat4, point: Vec3) -> [f64; 3] {
    transform_point_array_f64(transform, to_f64(point))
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

pub(crate) fn preflight_icp_source_count(count: usize, options: SimilarityIcpOptions) -> SimilarityResult<()> {
    if count > options.resource_limits.maximum_source_points {
        return Err(SimilarityError::SourcePointLimitExceeded {
            count,
            limit: options.resource_limits.maximum_source_points,
        });
    }
    let sampled = options
        .maximum_samples
        .map_or(count, |limit| limit.min(count));
    if sampled > options.resource_limits.maximum_sampled_points {
        return Err(SimilarityError::SampleLimitExceeded {
            count: sampled,
            limit: options.resource_limits.maximum_sampled_points,
        });
    }
    if options.capture_correspondence_provenance
        && sampled > options.resource_limits.maximum_report_correspondences
    {
        return Err(SimilarityError::ReportLimitExceeded {
            count: sampled,
            limit: options.resource_limits.maximum_report_correspondences,
        });
    }
    Ok(())
}

pub(crate) fn validate_icp_source_points(points: &[Vec3]) -> SimilarityResult<()> {
    for (index, point) in points.iter().enumerate() {
        if !point.is_finite() {
            return Err(RegistrationError::NonFinitePoint {
                set: crate::registration::RegistrationPointSet::Source,
                index,
            }
            .into());
        }
    }
    Ok(())
}

pub(crate) fn similarity_sample_indices(
    point_count: usize,
    maximum_samples: Option<usize>,
) -> SimilarityResult<Vec<usize>> {
    let sample_count = maximum_samples.map_or(point_count, |limit| limit.min(point_count));
    let mut indices = try_vec_with_capacity(sample_count, "similarity source sample indices")?;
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
        indices.push(((sample as u128) * numerator_scale / denominator) as usize);
    }
    Ok(indices)
}

#[derive(Clone, Copy, Debug)]
struct WeightedStatistics {
    centroid: [f64; 3],
    scatter: f64,
    total_weight: f64,
    positive_count: usize,
}

#[derive(Clone, Copy, Debug)]
struct SimilarityTransformSolve {
    transform: Mat4,
    source_statistics: WeightedStatistics,
    target_statistics: WeightedStatistics,
    numerator: f64,
    scale: ScaleSolve,
    reflection_candidate: bool,
    reflection_indeterminate: bool,
}

fn solve_similarity_transform(
    source: &[Vec3],
    target: &[Vec3],
    weights: Option<&[f32]>,
    options: SimilarityFitOptions,
    target_centroid: [f64; 3],
    target_scatter: f64,
) -> SimilarityResult<SimilarityTransformSolve> {
    if weights.is_none() {
        return solve_unweighted_similarity_transform(source, target, options);
    }
    let source_statistics = weighted_statistics(source, weights, false)?;
    let rotation = fit_proper_rotation_correspondences(
        source,
        target,
        weights,
        RigidFitOptions {
            reflection_handling: options.reflection_handling,
            degeneracy_tolerance: options.degeneracy_tolerance,
        },
    )?;

    let mut numerator = CompensatedSum::default();
    for (index, &source_point) in source.iter().enumerate() {
        let weight = weight_at(weights, index);
        if weight == 0.0 {
            continue;
        }
        let source_delta = subtract(to_f64(source_point), source_statistics.centroid);
        let target_delta = subtract(to_f64(target[index]), target_centroid);
        let rotated = transform_direction_f64(rotation.rotation, source_delta);
        numerator.add(weight * dot(rotated, target_delta));
    }
    let numerator = numerator.total();
    let scale = solve_scale(
        numerator,
        source_statistics.scatter,
        target_scatter,
        options.minimum_scale,
        options.maximum_scale,
        options.scale_bound_handling,
        options.positive_scale_correlation_tolerance,
    )?;
    let transform = build_similarity_transform(
        rotation.rotation,
        source_statistics.centroid,
        target_centroid,
        scale.applied,
    )?;
    Ok(SimilarityTransformSolve {
        transform,
        source_statistics,
        target_statistics: WeightedStatistics {
            centroid: target_centroid,
            scatter: target_scatter,
            total_weight: source_statistics.total_weight,
            positive_count: source_statistics.positive_count,
        },
        numerator,
        scale,
        reflection_candidate: rotation.reflection_candidate,
        reflection_indeterminate: rotation.reflection_indeterminate,
    })
}

fn solve_unweighted_similarity_transform(
    source: &[Vec3],
    target: &[Vec3],
    options: SimilarityFitOptions,
) -> SimilarityResult<SimilarityTransformSolve> {
    let moments = fit_unweighted_proper_rotation_moments_f32(
        source,
        target,
        RigidFitOptions {
            reflection_handling: options.reflection_handling,
            degeneracy_tolerance: options.degeneracy_tolerance,
        },
    )?;
    let rotation_columns = moments.rotation.to_cols_array();
    let mut numerator = CompensatedSum::default();
    for source_axis in 0..3 {
        for target_axis in 0..3 {
            numerator.add(
                moments.covariance[source_axis][target_axis]
                    * f64::from(rotation_columns[source_axis * 4 + target_axis]),
            );
        }
    }
    let numerator = numerator.total();
    let scale = solve_scale(
        numerator,
        moments.source_scatter_trace,
        moments.target_scatter_trace,
        options.minimum_scale,
        options.maximum_scale,
        options.scale_bound_handling,
        options.positive_scale_correlation_tolerance,
    )?;
    let transform = build_similarity_transform(
        moments.rotation,
        moments.source_centroid,
        moments.target_centroid,
        scale.applied,
    )?;
    Ok(SimilarityTransformSolve {
        transform,
        source_statistics: WeightedStatistics {
            centroid: moments.source_centroid,
            scatter: moments.source_scatter_trace,
            total_weight: source.len() as f64,
            positive_count: source.len(),
        },
        target_statistics: WeightedStatistics {
            centroid: moments.target_centroid,
            scatter: moments.target_scatter_trace,
            total_weight: source.len() as f64,
            positive_count: source.len(),
        },
        numerator,
        scale,
        reflection_candidate: moments.reflection_candidate,
        reflection_indeterminate: moments.reflection_indeterminate,
    })
}

fn weighted_statistics(
    points: &[Vec3],
    weights: Option<&[f32]>,
    target: bool,
) -> SimilarityResult<WeightedStatistics> {
    let mut total_weight = CompensatedSum::default();
    let mut weighted_coordinates = [CompensatedSum::default(); 3];
    let mut positive_count = 0;
    for (index, &point) in points.iter().enumerate() {
        if !point.is_finite() {
            return Err(RegistrationError::NonFinitePoint {
                set: if target {
                    crate::registration::RegistrationPointSet::Target
                } else {
                    crate::registration::RegistrationPointSet::Source
                },
                index,
            }
            .into());
        }
        let weight = weight_at(weights, index);
        if !weight.is_finite() || weight < 0.0 {
            return Err(RegistrationError::InvalidWeight { index }.into());
        }
        if weight == 0.0 {
            continue;
        }
        positive_count += 1;
        total_weight.add(weight);
        for axis in 0..3 {
            weighted_coordinates[axis].add(weight * f64::from(point[axis]));
        }
    }
    if positive_count < MINIMUM_SIMILARITY_CORRESPONDENCES {
        return Err(RegistrationError::InsufficientCorrespondences {
            required: MINIMUM_SIMILARITY_CORRESPONDENCES,
            found: positive_count,
        }
        .into());
    }
    let total_weight = total_weight.total();
    if !total_weight.is_finite() || total_weight <= 0.0 {
        return Err(SimilarityError::UnrepresentableTransform);
    }
    let centroid = std::array::from_fn(|axis| weighted_coordinates[axis].total() / total_weight);
    let mut scatter = CompensatedSum::default();
    for (index, &point) in points.iter().enumerate() {
        let weight = weight_at(weights, index);
        if weight == 0.0 {
            continue;
        }
        let delta = subtract(to_f64(point), centroid);
        scatter.add(weight * dot(delta, delta));
    }
    let scatter = scatter.total();
    if !scatter.is_finite() || scatter <= 0.0 {
        return Err(if target {
            RegistrationError::DegenerateTargetConstraints
        } else {
            RegistrationError::DegenerateSourceConstraints
        }
        .into());
    }
    Ok(WeightedStatistics {
        centroid,
        scatter,
        total_weight,
        positive_count,
    })
}

fn weighted_statistics_f64(
    points: &[[f64; 3]],
    weights: &[f64],
    target: bool,
) -> SimilarityResult<WeightedStatistics> {
    let mut total_weight = CompensatedSum::default();
    let mut weighted_coordinates = [CompensatedSum::default(); 3];
    let mut positive_count = 0;
    for (index, (&point, &weight)) in points.iter().zip(weights).enumerate() {
        if !point.iter().all(|value| value.is_finite()) {
            return Err(RegistrationError::NonFinitePoint {
                set: if target {
                    crate::registration::RegistrationPointSet::Target
                } else {
                    crate::registration::RegistrationPointSet::Source
                },
                index,
            }
            .into());
        }
        if !weight.is_finite() || weight < 0.0 {
            return Err(RegistrationError::InvalidWeight { index }.into());
        }
        if weight == 0.0 {
            continue;
        }
        positive_count += 1;
        total_weight.add(weight);
        for axis in 0..3 {
            weighted_coordinates[axis].add(weight * point[axis]);
        }
    }
    if positive_count < MINIMUM_SIMILARITY_CORRESPONDENCES {
        return Err(RegistrationError::InsufficientCorrespondences {
            required: MINIMUM_SIMILARITY_CORRESPONDENCES,
            found: positive_count,
        }
        .into());
    }
    let total_weight = total_weight.total();
    if !total_weight.is_finite() || total_weight <= 0.0 {
        return Err(SimilarityError::UnrepresentableTransform);
    }
    let centroid = std::array::from_fn(|axis| weighted_coordinates[axis].total() / total_weight);
    let mut scatter = CompensatedSum::default();
    for (&point, &weight) in points.iter().zip(weights) {
        if weight == 0.0 {
            continue;
        }
        let delta = subtract(point, centroid);
        scatter.add(weight * dot(delta, delta));
    }
    let scatter = scatter.total();
    if !scatter.is_finite() || scatter <= 0.0 {
        return Err(if target {
            RegistrationError::DegenerateTargetConstraints
        } else {
            RegistrationError::DegenerateSourceConstraints
        }
        .into());
    }
    Ok(WeightedStatistics {
        centroid,
        scatter,
        total_weight,
        positive_count,
    })
}

#[derive(Clone, Copy, Debug, Default)]
struct CompensatedSum {
    sum: f64,
    correction: f64,
}

impl CompensatedSum {
    fn add(&mut self, value: f64) {
        let next = self.sum + value;
        self.correction += if self.sum.abs() >= value.abs() {
            (self.sum - next) + value
        } else {
            (value - next) + self.sum
        };
        self.sum = next;
    }

    fn total(self) -> f64 {
        self.sum + self.correction
    }
}

fn validate_correspondence_count(
    count: usize,
    limits: SimilarityResourceLimits,
) -> SimilarityResult<()> {
    if count > limits.maximum_correspondences {
        return Err(SimilarityError::CorrespondenceLimitExceeded {
            count,
            limit: limits.maximum_correspondences,
        });
    }
    Ok(())
}

fn validate_weight_count(point_count: usize, weights: Option<&[f32]>) -> SimilarityResult<()> {
    if let Some(weights) = weights
        && weights.len() != point_count
    {
        return Err(RegistrationError::MismatchedWeightCount {
            points: point_count,
            weights: weights.len(),
        }
        .into());
    }
    Ok(())
}

fn copy_weights(weights: Option<&[f32]>) -> SimilarityResult<Option<Vec<f32>>> {
    let Some(weights) = weights else {
        return Ok(None);
    };
    let mut owned = try_vec_with_capacity(weights.len(), "prepared correspondence weights")?;
    owned.extend_from_slice(weights);
    Ok(Some(owned))
}

fn try_vec_with_capacity<T>(capacity: usize, context: &'static str) -> SimilarityResult<Vec<T>> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(capacity)
        .map_err(|_| SimilarityError::AllocationFailed { context })?;
    Ok(result)
}

fn weight_at(weights: Option<&[f32]>, index: usize) -> f64 {
    weights.map_or(1.0, |weights| f64::from(weights[index]))
}

fn to_f64(point: Vec3) -> [f64; 3] {
    [f64::from(point.x), f64::from(point.y), f64::from(point.z)]
}

fn subtract(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|axis| left[axis] - right[axis])
}

fn dot(left: [f64; 3], right: [f64; 3]) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

fn transform_direction_f64(transform: Mat4, vector: [f64; 3]) -> [f64; 3] {
    [
        f64::from(transform.x_axis.x) * vector[0]
            + f64::from(transform.y_axis.x) * vector[1]
            + f64::from(transform.z_axis.x) * vector[2],
        f64::from(transform.x_axis.y) * vector[0]
            + f64::from(transform.y_axis.y) * vector[1]
            + f64::from(transform.z_axis.y) * vector[2],
        f64::from(transform.x_axis.z) * vector[0]
            + f64::from(transform.y_axis.z) * vector[1]
            + f64::from(transform.z_axis.z) * vector[2],
    ]
}

fn checked_vec3(value: [f64; 3]) -> SimilarityResult<Vec3> {
    let converted = Vec3::new(value[0] as f32, value[1] as f32, value[2] as f32);
    if converted.is_finite() {
        Ok(converted)
    } else {
        Err(SimilarityError::UnrepresentableTransform)
    }
}

fn distance_f64(left: [f64; 3], right: [f64; 3]) -> f64 {
    dot(subtract(left, right), subtract(left, right)).sqrt()
}

fn next_up_positive_f32(value: f32) -> f32 {
    debug_assert!(value.is_finite() && value > 0.0);
    f32::from_bits(value.to_bits() + 1)
}

fn next_down_positive_f32(value: f32) -> f32 {
    debug_assert!(value.is_finite() && value > 0.0);
    f32::from_bits(value.to_bits() - 1)
}
