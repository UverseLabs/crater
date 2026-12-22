//! Convex Minkowski operations on finite, `f32`-stored point sets.
//!
//! This module constructs the convex hull of every pairwise sum `a + b`, or
//! pairwise difference `a - b` (equivalently `a + (-b)`). Consequently the
//! result is the Minkowski operation on the **convex bodies** induced by the
//! stored vertices. Triangle incidence, winding, attributes, and manifoldness
//! are deliberately ignored by the mesh entry points; open, non-manifold, and
//! disconnected soups have exactly the same semantics as their stored point
//! sets, including unreferenced vertices.
//!
//! Candidate arithmetic is correctly rounded `f32`. The existing convex-hull
//! implementation then supplies exact orientation signs for those finite
//! stored candidates. No tolerance welding, topology repair, or non-convex
//! decomposition is hidden in this API. Empty, point, segment, planar, and
//! solid results remain explicit through [`ConvexHull3d::dimension`].
//!
//! This implementation runs on the CPU and is bounded by caller-visible
//! Cartesian-product, unique-candidate, provenance, and allocation limits;
//! `crate::gpu_minkowski` returns the same results with the candidate work
//! on the GPU. Every returned support vertex retains all original
//! input-index pairs that produce its stored coordinate; provenance is never
//! silently truncated.

use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};

use thiserror::Error;

use crate::Mesh;
use crate::fast_hash::MixedU64BuildHasher;
use crate::convex::{ConvexHull3d, ConvexHullError, ConvexHullOptions, convex_hull_3d};

/// Whether the right operand is added or reflected and added.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ConvexMinkowskiOperation {
    #[default]
    Sum,
    /// `A + (-B)`, commonly called the Minkowski difference. This is not a
    /// Boolean set difference and does not subtract a non-convex mesh volume.
    Difference,
}

/// Identifies an operand in validation diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MinkowskiOperand {
    Left,
    Right,
}

/// Explicit resource bounds. No candidate or provenance sampling is used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvexMinkowskiLimits {
    /// Maximum stored points accepted from either operand.
    pub maximum_points_per_operand: usize,
    /// Maximum Cartesian product of distinct, canonical operand coordinates.
    /// Exact-coordinate duplicates are consolidated during preparation, then
    /// expanded back into complete output provenance.
    pub maximum_candidate_pairs: usize,
    /// Maximum number of distinct rounded candidate coordinates.
    pub maximum_unique_candidates: usize,
    /// Maximum total source pairs attached to output support vertices.
    pub maximum_output_provenance_pairs: usize,
}

impl Default for ConvexMinkowskiLimits {
    fn default() -> Self {
        Self {
            maximum_points_per_operand: 1_000_000,
            maximum_candidate_pairs: 16_777_216,
            maximum_unique_candidates: 4_194_304,
            maximum_output_provenance_pairs: 16_777_216,
        }
    }
}

/// Convex Minkowski construction options.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConvexMinkowskiOptions {
    pub limits: ConvexMinkowskiLimits,
}

/// One original point pair that produces an output support vertex.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct MinkowskiSourcePair {
    pub left_point: usize,
    pub right_point: usize,
}

/// Complete reconstructible provenance for one output support vertex.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MinkowskiVertexProvenance {
    /// Index into [`ConvexHull3d::vertices`].
    pub output_vertex: u32,
    /// Every original input pair whose rounded sum/difference is this vertex.
    /// Pairs are ordered by left index, then right index.
    pub source_pairs: Vec<MinkowskiSourcePair>,
}

/// A convex-body result and its point-pair provenance.
#[derive(Clone, Debug, PartialEq)]
pub struct ConvexMinkowskiResult {
    pub operation: ConvexMinkowskiOperation,
    /// Hull of the distinct rounded pair candidates. Its `vertex_sources`
    /// refer to internal candidate IDs; use `vertex_provenance` for operand
    /// source indices.
    pub candidate_hull: ConvexHull3d,
    /// Aligned one-to-one with `candidate_hull.vertices()`.
    pub vertex_provenance: Vec<MinkowskiVertexProvenance>,
    /// Cartesian product of original stored-point counts. This is reported,
    /// but not enumerated when exact-coordinate consolidation makes that
    /// unnecessary.
    pub source_pair_count: usize,
    /// Cartesian product of distinct canonical coordinate counts.
    pub candidate_pair_count: usize,
    pub unique_candidate_count: usize,
}

/// A validated, owned operand for repeat convex Minkowski operations.
///
/// Preparation preserves the original point order and duplicates so later
/// provenance remains complete. It canonicalizes negative zero only, matching
/// the convex-hull duplicate contract.
#[derive(Clone, Debug, PartialEq)]
pub struct PreparedMinkowskiOperand {
    unique_points: Vec<[f32; 3]>,
    point_sources: Vec<Vec<usize>>,
    source_point_count: usize,
}

/// Failures are explicit rather than degrading to sampled candidates.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum ConvexMinkowskiError {
    #[error("{operand:?} point {index} contains a non-finite coordinate")]
    NonFinitePoint {
        operand: MinkowskiOperand,
        index: usize,
    },
    #[error("{operand:?} point count {count} exceeds the u32 source-index limit")]
    TooManyPoints {
        operand: MinkowskiOperand,
        count: usize,
    },
    #[error("all convex Minkowski resource limits must be non-zero")]
    InvalidLimits,
    #[error("{resource} count {actual} exceeds configured limit {limit}")]
    ResourceLimit {
        resource: &'static str,
        actual: usize,
        limit: usize,
    },
    #[error("candidate pair count overflows usize for {left_points} by {right_points} points")]
    CandidateProductOverflow {
        left_points: usize,
        right_points: usize,
    },
    #[error(
        "candidate arithmetic overflowed at left point {left_point}, right point {right_point}, axis {axis}"
    )]
    /// Point indices name the lowest original source index in each exact-
    /// coordinate group, rather than an internal canonical-group position.
    NonFiniteCandidate {
        left_point: usize,
        right_point: usize,
        axis: usize,
    },
    #[error("distinct candidate count {count} exceeds the u32 hull-index limit")]
    TooManyUniqueCandidates { count: usize },
    #[error("could not reserve capacity for {count} entries in {collection}")]
    CapacityUnavailable {
        collection: &'static str,
        count: usize,
    },
    #[error(transparent)]
    ConvexHull(#[from] ConvexHullError),
}

pub type ConvexMinkowskiResultValue<T> = std::result::Result<T, ConvexMinkowskiError>;

impl PreparedMinkowskiOperand {
    /// Validates and copies a point set once for repeat operations.
    pub fn from_points(
        points: &[[f32; 3]],
        operand: MinkowskiOperand,
        limits: ConvexMinkowskiLimits,
    ) -> ConvexMinkowskiResultValue<Self> {
        validate_limits(limits)?;
        check_operand_limit(points.len(), operand, limits)?;
        let mut entries = Vec::new();
        reserve_exact(&mut entries, "prepared operand entries", points.len())?;
        for (index, point) in points.iter().copied().enumerate() {
            if point.iter().any(|coordinate| !coordinate.is_finite()) {
                return Err(ConvexMinkowskiError::NonFinitePoint { operand, index });
            }
            entries.push((point.map(canonical_zero), index));
        }
        entries.sort_unstable_by(|left, right| {
            compare_points(&left.0, &right.0).then_with(|| left.1.cmp(&right.1))
        });
        let unique_count = entries
            .iter()
            .enumerate()
            .filter(|(index, entry)| {
                *index == 0 || compare_points(&entries[*index - 1].0, &entry.0).is_ne()
            })
            .count();
        let mut unique_points = Vec::new();
        let mut point_sources = Vec::<Vec<usize>>::new();
        reserve_exact(
            &mut unique_points,
            "prepared unique operand points",
            unique_count,
        )?;
        reserve_exact(
            &mut point_sources,
            "prepared operand source groups",
            unique_count,
        )?;
        for (point, source) in entries {
            if unique_points
                .last()
                .is_none_or(|previous| *previous != point)
            {
                unique_points.push(point);
                point_sources.push(Vec::new());
            }
            try_push(
                point_sources.last_mut().expect("source group was inserted"),
                source,
                "prepared operand source indices",
            )?;
        }
        Ok(Self {
            unique_points,
            point_sources,
            source_point_count: points.len(),
        })
    }

    /// Mesh topology and attributes are intentionally not inspected.
    pub fn from_mesh(
        mesh: &Mesh,
        operand: MinkowskiOperand,
        limits: ConvexMinkowskiLimits,
    ) -> ConvexMinkowskiResultValue<Self> {
        Self::from_points(mesh.vertices(), operand, limits)
    }

    /// Distinct canonical coordinates in numeric lexicographic order.
    pub fn unique_points(&self) -> &[[f32; 3]] {
        &self.unique_points
    }

    /// Original stored-point count, including exact duplicates.
    pub fn point_count(&self) -> usize {
        self.source_point_count
    }

    pub fn unique_point_count(&self) -> usize {
        self.unique_points.len()
    }

    /// Original point indices of every unique point, ascending.
    pub(crate) fn point_sources(&self) -> &[Vec<usize>] {
        &self.point_sources
    }
}

/// Constructs the convex Minkowski result of two finite stored point sets.
pub fn convex_minkowski_points(
    left: &[[f32; 3]],
    right: &[[f32; 3]],
    operation: ConvexMinkowskiOperation,
    options: ConvexMinkowskiOptions,
) -> ConvexMinkowskiResultValue<ConvexMinkowskiResult> {
    validate_limits(options.limits)?;
    check_operand_limit(left.len(), MinkowskiOperand::Left, options.limits)?;
    check_operand_limit(right.len(), MinkowskiOperand::Right, options.limits)?;
    let left = PreparedMinkowskiOperand::from_points(left, MinkowskiOperand::Left, options.limits)?;
    let right =
        PreparedMinkowskiOperand::from_points(right, MinkowskiOperand::Right, options.limits)?;
    convex_minkowski_prepared(&left, &right, operation, options)
}

/// Mesh convenience entry point. Every stored vertex participates, regardless
/// of whether it is referenced by a triangle.
pub fn convex_minkowski_mesh_vertices(
    left: &Mesh,
    right: &Mesh,
    operation: ConvexMinkowskiOperation,
    options: ConvexMinkowskiOptions,
) -> ConvexMinkowskiResultValue<ConvexMinkowskiResult> {
    validate_limits(options.limits)?;
    check_operand_limit(left.vertex_count(), MinkowskiOperand::Left, options.limits)?;
    check_operand_limit(
        right.vertex_count(),
        MinkowskiOperand::Right,
        options.limits,
    )?;
    let left = PreparedMinkowskiOperand::from_mesh(left, MinkowskiOperand::Left, options.limits)?;
    let right =
        PreparedMinkowskiOperand::from_mesh(right, MinkowskiOperand::Right, options.limits)?;
    convex_minkowski_prepared(&left, &right, operation, options)
}

/// Exact identity of a canonical, rounded candidate. Feed the three coordinate
/// words to the seeded integer hasher without making a padded key.
#[derive(Clone, Copy, PartialEq, Eq)]
struct CandidateBits([u32; 3]);

impl CandidateBits {
    fn new(point: [f32; 3]) -> Self {
        Self(point.map(f32::to_bits))
    }

    fn point(self) -> [f32; 3] {
        self.0.map(f32::from_bits)
    }
}

impl Hash for CandidateBits {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let [x, y, z] = self.0;
        state.write_u64((u64::from(x) << 32) | u64::from(y));
        state.write_u32(z);
    }
}

/// Repeat-operation path that reuses validated, canonical stored operands.
pub fn convex_minkowski_prepared(
    left: &PreparedMinkowskiOperand,
    right: &PreparedMinkowskiOperand,
    operation: ConvexMinkowskiOperation,
    options: ConvexMinkowskiOptions,
) -> ConvexMinkowskiResultValue<ConvexMinkowskiResult> {
    let (source_pair_count, pair_count) = prepared_pair_counts(left, right, options)?;

    let reserve_count = pair_count.min(options.limits.maximum_unique_candidates);
    let mut unique_keys = HashSet::<CandidateBits, MixedU64BuildHasher>::default();
    unique_keys.try_reserve(reserve_count).map_err(|_| {
        ConvexMinkowskiError::CapacityUnavailable {
            collection: "unique candidate set",
            count: reserve_count,
        }
    })?;
    for_each_candidate(left, right, operation, |_, _, point| {
        let key = CandidateBits::new(point);
        if unique_keys.len() == options.limits.maximum_unique_candidates
            && !unique_keys.contains(&key)
        {
            return Err(ConvexMinkowskiError::ResourceLimit {
                resource: "unique candidate",
                actual: unique_keys.len().saturating_add(1),
                limit: options.limits.maximum_unique_candidates,
            });
        }
        unique_keys.insert(key);
        Ok(())
    })?;
    if u32::try_from(unique_keys.len()).is_err() {
        return Err(ConvexMinkowskiError::TooManyUniqueCandidates {
            count: unique_keys.len(),
        });
    }

    let mut candidates = Vec::new();
    reserve_exact(
        &mut candidates,
        "sorted unique candidates",
        unique_keys.len(),
    )?;
    candidates.extend(unique_keys.into_iter().map(CandidateBits::point));
    // Separating the primary coordinate lets the integer sorter compare one
    // word at a time. Only points with equal x still need a y/z comparison.
    if candidates.len() < 65_536 {
        candidates.sort_unstable_by(|left, right| left[0].total_cmp(&right[0]));
        for same_x in candidates.chunk_by_mut(|left, right| left[0] == right[0]) {
            same_x.sort_unstable_by(|left, right| {
                left[1].total_cmp(&right[1]).then_with(|| left[2].total_cmp(&right[2]))
            });
        }
    } else {
        candidates.sort_unstable_by(compare_points);
    }
    let hull = convex_hull_3d(&candidates, ConvexHullOptions::default())?;

    let mut support_lookup = HashMap::<CandidateBits, usize, MixedU64BuildHasher>::default();
    support_lookup
        .try_reserve(hull.vertices().len())
        .map_err(|_| ConvexMinkowskiError::CapacityUnavailable {
            collection: "output support lookup",
            count: hull.vertices().len(),
        })?;
    let mut vertex_provenance = Vec::new();
    reserve_exact(
        &mut vertex_provenance,
        "output vertex provenance",
        hull.vertices().len(),
    )?;
    for (output_vertex, point) in hull.vertices().iter().copied().enumerate() {
        support_lookup.insert(CandidateBits::new(point), output_vertex);
        vertex_provenance.push(MinkowskiVertexProvenance {
            output_vertex: u32::try_from(output_vertex).map_err(|_| {
                ConvexMinkowskiError::TooManyUniqueCandidates {
                    count: hull.vertices().len(),
                }
            })?,
            source_pairs: Vec::new(),
        });
    }

    let mut provenance_count = 0_usize;
    for_each_candidate(left, right, operation, |left_group, right_group, point| {
        let Some(&output_vertex) = support_lookup.get(&CandidateBits::new(point)) else {
            return Ok(());
        };
        for &left_point in &left.point_sources[left_group] {
            for &right_point in &right.point_sources[right_group] {
                let requested = provenance_count.checked_add(1).ok_or(
                    ConvexMinkowskiError::CandidateProductOverflow {
                        left_points: left.point_count(),
                        right_points: right.point_count(),
                    },
                )?;
                if requested > options.limits.maximum_output_provenance_pairs {
                    return Err(ConvexMinkowskiError::ResourceLimit {
                        resource: "output provenance pair",
                        actual: requested,
                        limit: options.limits.maximum_output_provenance_pairs,
                    });
                }
                try_push(
                    &mut vertex_provenance[output_vertex].source_pairs,
                    MinkowskiSourcePair {
                        left_point,
                        right_point,
                    },
                    "support source pairs",
                )?;
                provenance_count = requested;
            }
        }
        Ok(())
    })?;
    for provenance in &mut vertex_provenance {
        provenance.source_pairs.sort_unstable();
    }

    Ok(ConvexMinkowskiResult {
        operation,
        candidate_hull: hull,
        vertex_provenance,
        source_pair_count,
        candidate_pair_count: pair_count,
        unique_candidate_count: candidates.len(),
    })
}

/// The validation that precedes candidate enumeration: `(source pairs,
/// candidate pairs)` or the first error [`convex_minkowski_prepared`] returns
/// before it enumerates a candidate.
pub(crate) fn prepared_pair_counts(
    left: &PreparedMinkowskiOperand,
    right: &PreparedMinkowskiOperand,
    options: ConvexMinkowskiOptions,
) -> ConvexMinkowskiResultValue<(usize, usize)> {
    validate_limits(options.limits)?;
    check_operand_limit(left.point_count(), MinkowskiOperand::Left, options.limits)?;
    check_operand_limit(right.point_count(), MinkowskiOperand::Right, options.limits)?;
    let source_pair_count = left.point_count().checked_mul(right.point_count()).ok_or(
        ConvexMinkowskiError::CandidateProductOverflow {
            left_points: left.point_count(),
            right_points: right.point_count(),
        },
    )?;
    let pair_count = left
        .unique_point_count()
        .checked_mul(right.unique_point_count())
        .ok_or(ConvexMinkowskiError::CandidateProductOverflow {
            left_points: left.unique_point_count(),
            right_points: right.unique_point_count(),
        })?;
    if pair_count > options.limits.maximum_candidate_pairs {
        return Err(ConvexMinkowskiError::ResourceLimit {
            resource: "candidate pair",
            actual: pair_count,
            limit: options.limits.maximum_candidate_pairs,
        });
    }
    Ok((source_pair_count, pair_count))
}

/// The rounded candidate `a + b` or `a - b` with canonical zeros (finite for
/// operand coordinates within 2^126).
pub(crate) fn candidate_point(
    a: [f32; 3],
    b: [f32; 3],
    operation: ConvexMinkowskiOperation,
) -> [f32; 3] {
    [0, 1, 2].map(|axis| {
        canonical_zero(match operation {
            ConvexMinkowskiOperation::Sum => a[axis] + b[axis],
            ConvexMinkowskiOperation::Difference => a[axis] - b[axis],
        })
    })
}

fn for_each_candidate(
    left: &PreparedMinkowskiOperand,
    right: &PreparedMinkowskiOperand,
    operation: ConvexMinkowskiOperation,
    mut visitor: impl FnMut(usize, usize, [f32; 3]) -> ConvexMinkowskiResultValue<()>,
) -> ConvexMinkowskiResultValue<()> {
    for (left_group, &a) in left.unique_points.iter().enumerate() {
        for (right_group, &b) in right.unique_points.iter().enumerate() {
            let mut point = [0.0_f32; 3];
            for axis in 0..3 {
                point[axis] = match operation {
                    ConvexMinkowskiOperation::Sum => a[axis] + b[axis],
                    ConvexMinkowskiOperation::Difference => a[axis] - b[axis],
                };
                if !point[axis].is_finite() {
                    return Err(ConvexMinkowskiError::NonFiniteCandidate {
                        left_point: left.point_sources[left_group][0],
                        right_point: right.point_sources[right_group][0],
                        axis,
                    });
                }
                point[axis] = canonical_zero(point[axis]);
            }
            visitor(left_group, right_group, point)?;
        }
    }
    Ok(())
}

pub(crate) fn compare_points(left: &[f32; 3], right: &[f32; 3]) -> std::cmp::Ordering {
    left[0]
        .total_cmp(&right[0])
        .then_with(|| left[1].total_cmp(&right[1]))
        .then_with(|| left[2].total_cmp(&right[2]))
}

fn canonical_zero(value: f32) -> f32 {
    if value == 0.0 { 0.0 } else { value }
}

fn validate_limits(limits: ConvexMinkowskiLimits) -> ConvexMinkowskiResultValue<()> {
    if limits.maximum_points_per_operand == 0
        || limits.maximum_candidate_pairs == 0
        || limits.maximum_unique_candidates == 0
        || limits.maximum_output_provenance_pairs == 0
    {
        Err(ConvexMinkowskiError::InvalidLimits)
    } else {
        Ok(())
    }
}

fn check_u32_point_count(
    count: usize,
    operand: MinkowskiOperand,
) -> ConvexMinkowskiResultValue<()> {
    if u32::try_from(count).is_err() {
        Err(ConvexMinkowskiError::TooManyPoints { operand, count })
    } else {
        Ok(())
    }
}

fn check_operand_limit(
    count: usize,
    operand: MinkowskiOperand,
    limits: ConvexMinkowskiLimits,
) -> ConvexMinkowskiResultValue<()> {
    check_u32_point_count(count, operand)?;
    if count > limits.maximum_points_per_operand {
        Err(ConvexMinkowskiError::ResourceLimit {
            resource: match operand {
                MinkowskiOperand::Left => "left operand point",
                MinkowskiOperand::Right => "right operand point",
            },
            actual: count,
            limit: limits.maximum_points_per_operand,
        })
    } else {
        Ok(())
    }
}

fn reserve_exact<T>(
    values: &mut Vec<T>,
    collection: &'static str,
    count: usize,
) -> ConvexMinkowskiResultValue<()> {
    values
        .try_reserve_exact(count)
        .map_err(|_| ConvexMinkowskiError::CapacityUnavailable { collection, count })
}

fn try_push<T>(
    values: &mut Vec<T>,
    value: T,
    collection: &'static str,
) -> ConvexMinkowskiResultValue<()> {
    if values.len() == values.capacity() {
        values
            .try_reserve(1)
            .map_err(|_| ConvexMinkowskiError::CapacityUnavailable {
                collection,
                count: values.len().saturating_add(1),
            })?;
    }
    values.push(value);
    Ok(())
}
