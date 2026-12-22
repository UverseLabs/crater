//! Deterministic sampling of immutable indexed triangle soups.
//!
//! Sampling is topology-neutral: boundaries, non-manifold edges, orientation
//! conflicts, disconnected components, and unreferenced vertices are accepted.
//! Every positive-area source triangle contributes its own area mass, so exact
//! duplicate facets contribute repeatedly unless explicitly rejected. Exact
//! zero-area facets are either skipped or rejected; no scale-dependent epsilon
//! silently removes a facet.

use std::cmp::Ordering;
use std::collections::HashMap;

use glam::DVec3;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
use rayon::prelude::*;
use smallvec::SmallVec;
use thiserror::Error;

use crate::{Mesh, MeshAttributes, MeshFingerprint};

const MAX_U32_INDEXED_COUNT: u64 = u32::MAX as u64 + 1;
const MAX_SEQUENCE_COUNT: u64 = 1_u64 << 53;
const SPLITTER: f64 = 134_217_729.0;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const PARALLEL_SAMPLE_THRESHOLD: usize = 4_096;
/// Source triangles from which the preparation builds, sorts and scans its
/// records in parallel (the result is identical either way).
const PARALLEL_PREPARATION_THRESHOLD: usize = 4_096;
const PREPARATION_GRAIN: usize = 16_384;
const TWO_POW_53: f64 = 9_007_199_254_740_992.0;

/// Treatment of source triangles whose exact `f64` cross product is zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ZeroAreaTrianglePolicy {
    /// Omit exact-zero facets from the area distribution and report them.
    #[default]
    Skip,
    /// Reject preparation if any exact-zero facet is present.
    Reject,
}

/// Treatment of positive-area facets with the same three geometric corners.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DuplicateTriangleSamplingPolicy {
    /// Every source-triangle occurrence contributes its full area mass.
    #[default]
    IncludeIndependently,
    /// Reject the source soup if a repeated geometric facet is found. Winding
    /// and cyclic index order do not make a repeated facet distinct.
    Reject,
}

/// Preparation policies for a reusable triangle-area distribution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SurfaceSamplerPreparationOptions {
    pub zero_area_triangles: ZeroAreaTrianglePolicy,
    pub duplicate_triangles: DuplicateTriangleSamplingPolicy,
}

/// Counter-based proposal sequence. Both variants are deterministic for a
/// fixed seed and independent of worker scheduling.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SurfaceSamplingPattern {
    /// Stratifies the area-distribution coordinate across the complete
    /// proposal budget and uses digitally generated coordinates within faces.
    #[default]
    Stratified,
    /// Uses Cranley-rotated Halton coordinates in bases 2, 3, 5, and 7.
    QuasiRandom,
}

/// CPU execution policy. `gpu_sampling` (feature `gpu`) replays unfiltered
/// requests bitwise on the GPU with resident output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SurfaceSamplingExecution {
    #[default]
    Auto,
    Sequential,
    /// Equivalent to [`Self::Sequential`] on wasm without `wasm-threads`.
    Parallel,
}

/// Behavior when the finite proposal budget cannot fill a spaced sample set.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MinimumDistanceGuarantee {
    /// Return all accepted samples, which can be fewer than requested. Every
    /// returned pair still has distance at least the requested minimum.
    #[default]
    BestEffort,
    /// Return exactly the requested count or fail without returning a partial
    /// sample set. On success the same pairwise-distance guarantee holds.
    RequireExactCount,
}

/// Greedy Poisson-like rejection settings.
///
/// Proposals remain area-weighted, but conditioning on earlier accepted
/// samples means the final set is not an unbiased independent surface sample
/// and is not a maximal Poisson-disk set. `attempts_per_sample` is a finite,
/// auditable work bound rather than a convergence guarantee.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MinimumDistanceOptions {
    pub distance: f64,
    pub attempts_per_sample: u32,
    pub guarantee: MinimumDistanceGuarantee,
}

impl Default for MinimumDistanceOptions {
    fn default() -> Self {
        Self {
            distance: 0.01,
            attempts_per_sample: 32,
            guarantee: MinimumDistanceGuarantee::BestEffort,
        }
    }
}

/// Options for one sampling request.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceSamplingOptions {
    pub count: usize,
    pub seed: u64,
    pub pattern: SurfaceSamplingPattern,
    pub execution: SurfaceSamplingExecution,
    pub minimum_distance: Option<MinimumDistanceOptions>,
}

impl Default for SurfaceSamplingOptions {
    fn default() -> Self {
        Self {
            count: 1,
            seed: 0,
            pattern: SurfaceSamplingPattern::Stratified,
            execution: SurfaceSamplingExecution::Auto,
            minimum_distance: None,
        }
    }
}

/// Failures are separate from mesh-construction errors because sampling does
/// not modify or repair the source mesh.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum SurfaceSamplingError {
    #[error(
        "source triangle count {count} exceeds the u32 provenance capacity of {maximum_count} items"
    )]
    TriangleIndexCapacityExceeded { count: usize, maximum_count: u64 },
    #[error("source contains {count} exact-zero-area triangles and policy rejects them")]
    ZeroAreaTrianglesRejected { count: usize },
    #[error(
        "source contains {count} duplicate positive-area triangle occurrences and policy rejects them"
    )]
    DuplicateTrianglesRejected { count: usize },
    #[error("the source has no positive-area triangles")]
    NoSampleableArea,
    #[error("certified positive-area triangle {triangle} did not yield a finite positive area")]
    CertifiedAreaEvaluationFailed { triangle: usize },
    #[error("minimum distance must be finite and strictly positive, got {distance}")]
    InvalidMinimumDistance { distance: f64 },
    #[error("attempts_per_sample must be greater than zero")]
    ZeroAttemptBudget,
    #[error(
        "proposal count overflows usize for {count} samples and {attempts_per_sample} attempts per sample"
    )]
    ProposalCountOverflow {
        count: usize,
        attempts_per_sample: u32,
    },
    #[error(
        "proposal count {count} exceeds the deterministic sequence capacity of {maximum_count}"
    )]
    ProposalSequenceCapacityExceeded { count: usize, maximum_count: u64 },
    #[error(
        "{collection} allocation for {count} elements of {element_size} bytes exceeds the {maximum_bytes}-byte Vec capacity"
    )]
    AllocationByteSizeOverflow {
        collection: &'static str,
        count: usize,
        element_size: usize,
        maximum_bytes: usize,
    },
    #[error("could not reserve {count} entries for {collection}")]
    CapacityUnavailable {
        collection: &'static str,
        count: usize,
    },
    #[error(
        "minimum-distance proposal budget exhausted after accepting {accepted} of {requested} samples from {candidates} candidates"
    )]
    ExactCountUnavailable {
        requested: usize,
        accepted: usize,
        candidates: usize,
    },
}

pub type SurfaceSamplingResult<T> = std::result::Result<T, SurfaceSamplingError>;

/// Immutable preparation statistics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceSamplerStatistics {
    pub source_triangle_count: usize,
    pub sampleable_triangle_count: usize,
    pub zero_area_triangle_count: usize,
    /// Occurrences beyond the first facet in every exact geometric group.
    pub duplicate_triangle_count: usize,
    pub total_area: f64,
    pub minimum_positive_triangle_area: Option<f64>,
    pub maximum_triangle_area: Option<f64>,
    /// Compact area records plus alias probabilities and alias indices.
    pub acceleration_bytes: usize,
}

/// Source provenance for one surface sample. Barycentric weights align with
/// `vertices` and reconstruct the point before its final `f32` rounding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceSampleProvenance {
    pub triangle: u32,
    pub vertices: [u32; 3],
    pub barycentric: [f64; 3],
}

/// One fully interpolated surface sample.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceSample {
    pub position: [f32; 3],
    /// Unit source-winding normal of the selected positive-area facet.
    pub geometric_normal: [f32; 3],
    /// Interpolated and normalized vertex normal, or zero when interpolation
    /// cancels exactly.
    pub normal: Option<[f32; 3]>,
    /// Interpolated tangent with normalized xyz and signed handedness.
    pub tangent: Option<[f32; 4]>,
    pub tex_coords_0: Option<[f32; 2]>,
    pub color_0: Option<[f32; 4]>,
    pub material: Option<u32>,
    pub provenance: SurfaceSampleProvenance,
}

/// Samples and auditable request behavior.
#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceSampleSet {
    pub samples: Vec<SurfaceSample>,
    pub requested_count: usize,
    pub candidate_count: usize,
    pub rejected_by_minimum_distance: usize,
    pub exact_count: bool,
    /// `Some(d)` means every pair of returned, exposed `f32` positions is at
    /// least `d` apart in Euclidean distance.
    pub guaranteed_minimum_distance: Option<f64>,
    pub used_parallel_execution: bool,
}

/// Reusable positive-area distribution and immutable source ownership.
#[derive(Clone, Debug)]
pub struct PreparedSurfaceSampler {
    mesh: Mesh,
    fingerprint: MeshFingerprint,
    records: Vec<TriangleRecord>,
    alias_probability: Vec<f64>,
    alias_index: Vec<u32>,
    statistics: SurfaceSamplerStatistics,
}

#[derive(Clone, Debug)]
pub(crate) struct TriangleRecord {
    pub(crate) source_triangle: u32,
    pub(crate) vertices: [u32; 3],
    pub(crate) canonical_corners: [u8; 3],
    area: f64,
    pub(crate) geometric_normal: [f32; 3],
}

impl PreparedSurfaceSampler {
    /// Builds an O(n) Walker-alias area distribution. Source triangles are
    /// sorted by canonical geometry, making proposal positions invariant to a
    /// permutation of distinct source-triangle rows. Provenance always refers
    /// to the supplied row indices.
    pub fn new(
        mesh: &Mesh,
        options: SurfaceSamplerPreparationOptions,
    ) -> SurfaceSamplingResult<Self> {
        let parallel = cfg!(any(not(target_arch = "wasm32"), feature = "wasm-threads"))
            && mesh.triangle_count() >= PARALLEL_PREPARATION_THRESHOLD;
        Self::prepare(mesh, options, parallel)
    }

    /// [`Self::new`] with the record build, sort and duplicate scan run in
    /// parallel or not; the result is identical either way.
    fn prepare(
        mesh: &Mesh,
        options: SurfaceSamplerPreparationOptions,
        parallel: bool,
    ) -> SurfaceSamplingResult<Self> {
        check_triangle_capacity(mesh.triangle_count())?;
        checked_allocation::<TriangleRecord>("triangle area records", mesh.triangle_count())?;

        let mut records = try_vec("triangle area records", mesh.triangle_count())?;
        let mut zero_area_triangle_count = 0usize;
        // Large meshes build their records in parallel blocks, appended in
        // triangle order; the first failing triangle is reported either way.
        let blocks: Vec<(usize, &[[u32; 3]])> = if parallel {
            mesh.triangles()
                .chunks(PREPARATION_GRAIN)
                .enumerate()
                .map(|(block, triangles)| (block * PREPARATION_GRAIN, triangles))
                .collect()
        } else {
            vec![(0, mesh.triangles())]
        };
        let build = |&(first, triangles): &(usize, &[[u32; 3]])| {
            let mut block = Vec::with_capacity(triangles.len());
            let mut zero_area = 0usize;
            for (offset, &vertices) in triangles.iter().enumerate() {
                match triangle_record(mesh, first + offset, vertices) {
                    Ok(Some(record)) => block.push(record),
                    Ok(None) => zero_area += 1,
                    Err(error) => return (block, zero_area, Some(error)),
                }
            }
            (block, zero_area, None)
        };
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        let built: Vec<_> = if parallel {
            blocks.par_iter().map(build).collect()
        } else {
            blocks.iter().map(build).collect()
        };
        #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
        let built: Vec<_> = blocks.iter().map(build).collect();
        for (block, zero_area, failure) in built {
            if let Some(error) = failure {
                return Err(error);
            }
            zero_area_triangle_count = zero_area_triangle_count.saturating_add(zero_area);
            records.extend(block);
        }
        if zero_area_triangle_count != 0
            && options.zero_area_triangles == ZeroAreaTrianglePolicy::Reject
        {
            return Err(SurfaceSamplingError::ZeroAreaTrianglesRejected {
                count: zero_area_triangle_count,
            });
        }

        // `compare_records` is a strict total order (ties broken by the
        // unique source triangle), so every sort yields the same order.
        let sequential = |records: &mut Vec<TriangleRecord>| {
            records.sort_unstable_by(|left, right| compare_records(mesh, left, right));
            records
                .windows(2)
                .filter(|pair| same_geometry(mesh, &pair[0], &pair[1]))
                .count()
        };
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        let duplicate_triangle_count = if parallel {
            records.par_sort_unstable_by(|left, right| compare_records(mesh, left, right));
            records
                .par_windows(2)
                .filter(|pair| same_geometry(mesh, &pair[0], &pair[1]))
                .count()
        } else {
            sequential(&mut records)
        };
        #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
        let duplicate_triangle_count = sequential(&mut records);
        if duplicate_triangle_count != 0
            && options.duplicate_triangles == DuplicateTriangleSamplingPolicy::Reject
        {
            return Err(SurfaceSamplingError::DuplicateTrianglesRejected {
                count: duplicate_triangle_count,
            });
        }

        let (alias_probability, alias_index) = build_alias_table(&records)?;
        let total_area = compensated_sum(records.iter().map(|record| record.area));
        let minimum_positive_triangle_area = records
            .iter()
            .map(|record| record.area)
            .min_by(f64::total_cmp);
        let maximum_triangle_area = records
            .iter()
            .map(|record| record.area)
            .max_by(f64::total_cmp);
        let acceleration_bytes = checked_byte_sum(&[
            (records.len(), std::mem::size_of::<TriangleRecord>()),
            (alias_probability.len(), std::mem::size_of::<f64>()),
            (alias_index.len(), std::mem::size_of::<u32>()),
        ])?;
        let statistics = SurfaceSamplerStatistics {
            source_triangle_count: mesh.triangle_count(),
            sampleable_triangle_count: records.len(),
            zero_area_triangle_count,
            duplicate_triangle_count,
            total_area,
            minimum_positive_triangle_area,
            maximum_triangle_area,
            acceleration_bytes,
        };
        Ok(Self {
            mesh: mesh.clone(),
            fingerprint: mesh.fingerprint(),
            records,
            alias_probability,
            alias_index,
            statistics,
        })
    }

    pub fn source_mesh(&self) -> &Mesh {
        &self.mesh
    }

    pub fn source_fingerprint(&self) -> MeshFingerprint {
        self.fingerprint
    }

    pub fn statistics(&self) -> SurfaceSamplerStatistics {
        self.statistics
    }

    /// Samples the prepared soup. Without minimum-distance filtering, exactly
    /// `count` records are returned. Filtered requests are sequential because
    /// greedy acceptance is order-dependent; unfiltered parallel requests
    /// write fixed output slots and are bitwise identical to sequential ones.
    pub fn sample(
        &self,
        options: SurfaceSamplingOptions,
    ) -> SurfaceSamplingResult<SurfaceSampleSet> {
        if let Some(minimum) = options.minimum_distance {
            return self.sample_minimum_distance(options, minimum);
        }
        if options.count == 0 {
            return Ok(empty_set(options.count));
        }
        if self.records.is_empty() {
            return Err(SurfaceSamplingError::NoSampleableArea);
        }
        check_sequence_capacity(options.count)?;
        let mut samples = try_filled_samples(options.count)?;
        let use_parallel = parallel_requested(options.execution, options.count);
        let sequence = SequenceSpec::new(options.count, options.seed);
        if use_parallel {
            #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
            samples
                .par_iter_mut()
                .enumerate()
                .for_each(|(index, destination)| {
                    *destination = self.sample_candidate(index as u64, sequence, options);
                });
        } else {
            for (index, destination) in samples.iter_mut().enumerate() {
                *destination = self.sample_candidate(index as u64, sequence, options);
            }
        }
        Ok(SurfaceSampleSet {
            samples,
            requested_count: options.count,
            candidate_count: options.count,
            rejected_by_minimum_distance: 0,
            exact_count: true,
            guaranteed_minimum_distance: None,
            used_parallel_execution: use_parallel,
        })
    }

    fn sample_minimum_distance(
        &self,
        options: SurfaceSamplingOptions,
        minimum: MinimumDistanceOptions,
    ) -> SurfaceSamplingResult<SurfaceSampleSet> {
        if !minimum.distance.is_finite() || minimum.distance <= 0.0 {
            return Err(SurfaceSamplingError::InvalidMinimumDistance {
                distance: minimum.distance,
            });
        }
        if minimum.attempts_per_sample == 0 {
            return Err(SurfaceSamplingError::ZeroAttemptBudget);
        }
        if options.count == 0 {
            let mut set = empty_set(0);
            set.guaranteed_minimum_distance = Some(minimum.distance);
            return Ok(set);
        }
        if self.records.is_empty() {
            return Err(SurfaceSamplingError::NoSampleableArea);
        }
        let candidate_budget = options
            .count
            .checked_mul(minimum.attempts_per_sample as usize)
            .ok_or(SurfaceSamplingError::ProposalCountOverflow {
                count: options.count,
                attempts_per_sample: minimum.attempts_per_sample,
            })?;
        check_sequence_capacity(candidate_budget)?;
        checked_allocation::<SurfaceSample>("surface samples", options.count)?;
        let mut accepted = try_vec("surface samples", options.count)?;
        let mut grid_spec = GridSpec::new(&self.records, &self.mesh, minimum.distance);
        let mut grid = HashMap::<[i64; 3], SmallVec<[usize; 8]>>::new();
        if grid_spec.is_some() {
            grid.try_reserve(options.count).map_err(|_| {
                SurfaceSamplingError::CapacityUnavailable {
                    collection: "minimum-distance spatial grid",
                    count: options.count,
                }
            })?;
        }
        let mut candidates = 0usize;
        let sequence = SequenceSpec::new(candidate_budget, options.seed);
        for candidate_index in 0..candidate_budget {
            if accepted.len() == options.count {
                break;
            }
            let candidate = self.sample_candidate(candidate_index as u64, sequence, options);
            candidates += 1;
            if separated_from_all(&candidate, &accepted, minimum.distance, grid_spec, &grid) {
                let accepted_index = accepted.len();
                if let Some(spec) = grid_spec {
                    if let Some(key) = spec.key(candidate.position) {
                        let bucket = grid.entry(key).or_default();
                        // Partitioning one half-open cell into eight half-size
                        // cubes proves that at most eight points separated by
                        // the cell side can inhabit it. Keep the impossible
                        // numerical fallback allocation-free and correct.
                        if bucket.len() < 8 {
                            bucket.push(accepted_index);
                        } else {
                            grid_spec = None;
                            grid.clear();
                        }
                    } else {
                        // A convex f32 interpolation should remain inside the
                        // prepared bounds. If final rounding ever violates
                        // that premise, permanently fall back to the complete
                        // scan rather than leaving one accepted point outside
                        // the acceleration structure.
                        grid_spec = None;
                        grid.clear();
                    }
                }
                accepted.push(candidate);
            }
        }
        if accepted.len() != options.count
            && minimum.guarantee == MinimumDistanceGuarantee::RequireExactCount
        {
            return Err(SurfaceSamplingError::ExactCountUnavailable {
                requested: options.count,
                accepted: accepted.len(),
                candidates,
            });
        }
        let exact_count = accepted.len() == options.count;
        Ok(SurfaceSampleSet {
            rejected_by_minimum_distance: candidates - accepted.len(),
            samples: accepted,
            requested_count: options.count,
            candidate_count: candidates,
            exact_count,
            guaranteed_minimum_distance: Some(minimum.distance),
            used_parallel_execution: false,
        })
    }

    fn sample_candidate(
        &self,
        candidate_index: u64,
        sequence: SequenceSpec,
        options: SurfaceSamplingOptions,
    ) -> SurfaceSample {
        let coordinates =
            sequence_coordinates(candidate_index, sequence, options.seed, options.pattern);
        let record_index = self.select_record(coordinates[0], coordinates[1]);
        let radial = coordinates[2].sqrt();
        let canonical_barycentric = [
            1.0 - radial,
            radial * (1.0 - coordinates[3]),
            radial * coordinates[3],
        ];
        self.interpolate(record_index, canonical_barycentric)
    }

    /// Area records in alias-column order, for exact GPU replay.
    #[allow(dead_code)]
    pub(crate) fn replay_records(&self) -> &[TriangleRecord] {
        &self.records
    }

    /// Alias probabilities and indices per column, for exact GPU replay.
    #[allow(dead_code)]
    pub(crate) fn replay_alias(&self) -> (&[f64], &[u32]) {
        (&self.alias_probability, &self.alias_index)
    }

    /// The sample [`Self::sample_candidate`] interpolates once a replay has
    /// selected `record_index` and evaluated `radial = sqrt(coordinates[2])`
    /// and `coordinates[3]`; the same f64 operations in the same order.
    #[allow(dead_code)]
    pub(crate) fn replay_sample(
        &self,
        record_index: usize,
        radial: f64,
        third: f64,
    ) -> SurfaceSample {
        self.interpolate(
            record_index,
            [1.0 - radial, radial * (1.0 - third), radial * third],
        )
    }

    /// Whether samples carry interpolated vertex attributes (normals,
    /// tangents, texture coordinates or colors).
    #[allow(dead_code)]
    pub(crate) fn has_interpolated_attributes(&self) -> bool {
        let attributes = self.mesh.attributes();
        attributes.normals.is_some()
            || attributes.tangents.is_some()
            || attributes.tex_coords_0.is_some()
            || attributes.colors_0.is_some()
    }

    /// [`Self::replay_sample`] with the position given (the GPU's bitwise
    /// equal one), so the three vertex positions are not fetched. Only for
    /// meshes without [`Self::has_interpolated_attributes`].
    #[allow(dead_code)]
    pub(crate) fn replay_sample_at(
        &self,
        record_index: usize,
        radial: f64,
        third: f64,
        position: [f32; 3],
    ) -> SurfaceSample {
        debug_assert!(!self.has_interpolated_attributes());
        let record = &self.records[record_index];
        let canonical_barycentric = [1.0 - radial, radial * (1.0 - third), radial * third];
        let mut barycentric = [0.0; 3];
        for canonical in 0..3 {
            barycentric[usize::from(record.canonical_corners[canonical])] =
                canonical_barycentric[canonical];
        }
        SurfaceSample {
            position,
            geometric_normal: record.geometric_normal,
            normal: None,
            tangent: None,
            tex_coords_0: None,
            color_0: None,
            material: self
                .mesh
                .triangle_materials()
                .map(|values| values[record.source_triangle as usize]),
            provenance: SurfaceSampleProvenance {
                triangle: record.source_triangle,
                vertices: record.vertices,
                barycentric,
            },
        }
    }

    fn select_record(&self, column_coordinate: f64, alias_coordinate: f64) -> usize {
        let count = self.records.len();
        let scaled = column_coordinate * count as f64;
        let column = (scaled.floor() as usize).min(count - 1);
        if alias_coordinate < self.alias_probability[column] {
            column
        } else {
            self.alias_index[column] as usize
        }
    }

    fn interpolate(&self, record_index: usize, canonical_barycentric: [f64; 3]) -> SurfaceSample {
        let record = &self.records[record_index];
        let mut barycentric = [0.0; 3];
        for canonical in 0..3 {
            barycentric[usize::from(record.canonical_corners[canonical])] =
                canonical_barycentric[canonical];
        }
        let points = record
            .vertices
            .map(|vertex| source_vertex(&self.mesh, vertex));
        let position_f64 = weighted_vec3(points, barycentric);
        let position = position_f64.as_vec3().to_array();
        let attributes = self.mesh.attributes();
        SurfaceSample {
            position,
            geometric_normal: record.geometric_normal,
            normal: attributes.normals.as_ref().map(|values| {
                normalize(weighted_vec3(
                    record
                        .vertices
                        .map(|vertex| DVec3::from_array(values[vertex as usize].map(f64::from))),
                    barycentric,
                ))
            }),
            tangent: attributes
                .tangents
                .as_ref()
                .map(|values| interpolate_tangent(values, record.vertices, barycentric)),
            tex_coords_0: attributes
                .tex_coords_0
                .as_ref()
                .map(|values| interpolate_array(values, record.vertices, barycentric)),
            color_0: attributes
                .colors_0
                .as_ref()
                .map(|values| interpolate_array(values, record.vertices, barycentric)),
            material: self
                .mesh
                .triangle_materials()
                .map(|values| values[record.source_triangle as usize]),
            provenance: SurfaceSampleProvenance {
                triangle: record.source_triangle,
                vertices: record.vertices,
                barycentric,
            },
        }
    }
}

/// Convenience one-shot preparation and sampling call.
pub fn sample_surface(
    mesh: &Mesh,
    preparation: SurfaceSamplerPreparationOptions,
    sampling: SurfaceSamplingOptions,
) -> SurfaceSamplingResult<SurfaceSampleSet> {
    PreparedSurfaceSampler::new(mesh, preparation)?.sample(sampling)
}

fn build_alias_table(records: &[TriangleRecord]) -> SurfaceSamplingResult<(Vec<f64>, Vec<u32>)> {
    if records.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let count = records.len();
    checked_allocation::<f64>("alias probabilities", count)?;
    checked_allocation::<u32>("alias indices", count)?;
    let maximum = records
        .iter()
        .map(|record| record.area)
        .max_by(f64::total_cmp)
        .expect("non-empty records");
    let normalized_total = compensated_sum(records.iter().map(|record| record.area / maximum));
    let factor = count as f64 / normalized_total;

    let mut scaled = try_vec("scaled area probabilities", count)?;
    let mut small = try_vec("small alias worklist", count)?;
    let mut large = try_vec("large alias worklist", count)?;
    for record in records {
        let probability = (record.area / maximum) * factor;
        scaled.push(probability);
        if probability < 1.0 {
            small.push(scaled.len() - 1);
        } else {
            large.push(scaled.len() - 1);
        }
    }
    let mut probability = try_filled("alias probabilities", count, 1.0_f64)?;
    let mut alias = try_filled("alias indices", count, 0_u32)?;
    while let (Some(small_index), Some(large_index)) = (small.pop(), large.pop()) {
        probability[small_index] = scaled[small_index].clamp(0.0, 1.0);
        alias[small_index] = large_index as u32;
        scaled[large_index] = (scaled[large_index] + scaled[small_index]) - 1.0;
        if scaled[large_index] < 1.0 {
            small.push(large_index);
        } else {
            large.push(large_index);
        }
    }
    for index in small.into_iter().chain(large) {
        probability[index] = 1.0;
        alias[index] = index as u32;
    }
    Ok((probability, alias))
}

/// Per-request constants of the counter-based proposal sequence, so a GPU
/// replay evaluates exactly [`sequence_coordinates`].
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub(crate) struct SequenceReplayConstants {
    pub(crate) multiplier: u64,
    pub(crate) offset: u64,
    pub(crate) jitter: f64,
    /// XORed with the index to hash the alias coordinate.
    pub(crate) alias_key: u64,
    /// `rotated_radical_inverse` rotations of dimensions 0..4.
    pub(crate) rotations: [f64; 4],
}

#[allow(dead_code)]
pub(crate) fn sequence_replay_constants(count: usize, seed: u64) -> SequenceReplayConstants {
    let spec = SequenceSpec::new(count, seed);
    SequenceReplayConstants {
        multiplier: spec.multiplier,
        offset: spec.offset,
        jitter: spec.jitter,
        alias_key: seed.rotate_left(13) ^ 0x1319_8a2e_0370_7344,
        rotations: [0_u64, 1, 2, 3]
            .map(|dimension| hash_unit(seed ^ dimension.wrapping_mul(0x9e37_79b9_7f4a_7c15))),
    }
}

/// The exact `digit as f64 * factor` terms of [`rotated_radical_inverse`] for
/// digit positions `0..levels`, `base` entries per position.
#[allow(dead_code)]
pub(crate) fn radical_inverse_terms(base: u64, levels: usize) -> Vec<f64> {
    let inverse_base = 1.0 / base as f64;
    let mut factor = inverse_base;
    let mut terms = Vec::with_capacity(levels * base as usize);
    for _ in 0..levels {
        for digit in 0..base {
            terms.push(digit as f64 * factor);
        }
        factor *= inverse_base;
    }
    terms
}

#[derive(Clone, Copy)]
struct SequenceSpec {
    count: u64,
    multiplier: u64,
    offset: u64,
    jitter: f64,
}

impl SequenceSpec {
    fn new(count: usize, seed: u64) -> Self {
        let count = count as u64;
        if count <= 1 {
            return Self {
                count,
                multiplier: 0,
                offset: 0,
                jitter: hash_unit(seed ^ 0x243f_6a88_85a3_08d3),
            };
        }
        let mut multiplier = splitmix64(seed ^ 0xa409_3822_299f_31d0) % count;
        while greatest_common_divisor(multiplier, count) != 1 {
            multiplier = (multiplier + 1) % count;
        }
        Self {
            count,
            multiplier,
            offset: splitmix64(seed ^ 0x082e_fa98_ec4e_6c89) % count,
            jitter: hash_unit(seed ^ 0x243f_6a88_85a3_08d3),
        }
    }

    fn stratified_coordinate(self, index: u64) -> f64 {
        debug_assert!(self.count != 0);
        let stratum = ((u128::from(self.multiplier) * u128::from(index) + u128::from(self.offset))
            % u128::from(self.count)) as u64;
        (stratum as f64 + self.jitter) / self.count as f64
    }
}

fn greatest_common_divisor(mut left: u64, mut right: u64) -> u64 {
    while right != 0 {
        (left, right) = (right, left % right);
    }
    left
}

fn sequence_coordinates(
    index: u64,
    sequence: SequenceSpec,
    seed: u64,
    pattern: SurfaceSamplingPattern,
) -> [f64; 4] {
    match pattern {
        SurfaceSamplingPattern::Stratified => [
            sequence.stratified_coordinate(index),
            hash_unit(index ^ seed.rotate_left(13) ^ 0x1319_8a2e_0370_7344),
            rotated_radical_inverse(index + 1, 2, seed, 2),
            rotated_radical_inverse(index + 1, 3, seed, 3),
        ],
        SurfaceSamplingPattern::QuasiRandom => [
            rotated_radical_inverse(index + 1, 2, seed, 0),
            rotated_radical_inverse(index + 1, 3, seed, 1),
            rotated_radical_inverse(index + 1, 5, seed, 2),
            rotated_radical_inverse(index + 1, 7, seed, 3),
        ],
    }
}

fn rotated_radical_inverse(index: u64, base: u64, seed: u64, dimension: u64) -> f64 {
    let mut value = index;
    let inverse_base = 1.0 / base as f64;
    let mut factor = inverse_base;
    let mut result = 0.0;
    while value != 0 {
        result += (value % base) as f64 * factor;
        value /= base;
        factor *= inverse_base;
    }
    let rotation = hash_unit(seed ^ dimension.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    (result + rotation).fract()
}

fn hash_unit(value: u64) -> f64 {
    let bits = splitmix64(value) >> 11;
    bits as f64 / TWO_POW_53
}

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

#[derive(Clone, Copy)]
struct GridSpec {
    origin: DVec3,
    inverse_cell: f64,
}

impl GridSpec {
    fn new(records: &[TriangleRecord], mesh: &Mesh, distance: f64) -> Option<Self> {
        let mut minimum = DVec3::splat(f64::INFINITY);
        let mut maximum = DVec3::splat(f64::NEG_INFINITY);
        for record in records {
            for vertex in record.vertices {
                let point = source_vertex(mesh, vertex);
                minimum = minimum.min(point);
                maximum = maximum.max(point);
            }
        }
        let inverse_cell = distance.recip();
        let cell_extent = (maximum - minimum) * inverse_cell;
        // Keep scaled coordinates below 2^48, where the complete sequence of
        // subtraction, multiplication, and floor has less than one cell of
        // absolute roundoff. The neighbor search uses a two-cell halo, so a
        // pair less than one cell apart cannot be separated by numeric key
        // rounding. More extreme ratios use the exact complete-scan fallback.
        let limit = (1_u64 << 48) as f64;
        (inverse_cell.is_finite()
            && inverse_cell > 0.0
            && cell_extent.is_finite()
            && cell_extent.cmple(DVec3::splat(limit)).all())
        .then_some(Self {
            origin: minimum,
            inverse_cell,
        })
    }

    fn key(self, point: [f32; 3]) -> Option<[i64; 3]> {
        let coordinate =
            (DVec3::from_array(point.map(f64::from)) - self.origin) * self.inverse_cell;
        if !coordinate.is_finite() || coordinate.min_element() < 0.0 {
            return None;
        }
        Some([
            coordinate.x.floor() as i64,
            coordinate.y.floor() as i64,
            coordinate.z.floor() as i64,
        ])
    }
}

fn separated_from_all(
    candidate: &SurfaceSample,
    accepted: &[SurfaceSample],
    minimum_distance: f64,
    grid_spec: Option<GridSpec>,
    grid: &HashMap<[i64; 3], SmallVec<[usize; 8]>>,
) -> bool {
    let candidate_position = DVec3::from_array(candidate.position.map(f64::from));
    if let Some(key) = grid_spec.and_then(|spec| spec.key(candidate.position)) {
        for dx in -2_i64..=2 {
            for dy in -2_i64..=2 {
                for dz in -2_i64..=2 {
                    let Some(neighbor) = key[0]
                        .checked_add(dx)
                        .zip(key[1].checked_add(dy))
                        .zip(key[2].checked_add(dz))
                        .map(|((x, y), z)| [x, y, z])
                    else {
                        continue;
                    };
                    if grid.get(&neighbor).is_some_and(|indices| {
                        indices.iter().any(|&index| {
                            point_distance(candidate_position, accepted[index].position)
                                < minimum_distance
                        })
                    }) {
                        return false;
                    }
                }
            }
        }
        true
    } else {
        accepted
            .iter()
            .all(|sample| point_distance(candidate_position, sample.position) >= minimum_distance)
    }
}

fn point_distance(left: DVec3, right: [f32; 3]) -> f64 {
    let delta = left - DVec3::from_array(right.map(f64::from));
    delta.x.abs().hypot(delta.y.abs()).hypot(delta.z.abs())
}

/// The area record of one source triangle, `None` for a zero-area facet.
fn triangle_record(
    mesh: &Mesh,
    triangle_index: usize,
    vertices: [u32; 3],
) -> SurfaceSamplingResult<Option<TriangleRecord>> {
    let points = vertices.map(|vertex| source_vertex(mesh, vertex));
    let approximate_cross = (points[1] - points[0]).cross(points[2] - points[0]);
    let Some(cross) = certified_triangle_cross(points, approximate_cross) else {
        return Ok(None);
    };
    let twice_area = cross.length();
    // Finite f32 coordinates bound a non-zero f64 cross magnitude to
    // roughly 2^-298..2^258, so neither length underflow nor overflow
    // is possible after exact-sign collinearity rejection.
    if !(twice_area > 0.0 && twice_area.is_finite()) {
        return Err(SurfaceSamplingError::CertifiedAreaEvaluationFailed {
            triangle: triangle_index,
        });
    }
    let mut canonical_corners = [0_u8, 1, 2];
    canonical_corners.sort_by(|&left, &right| {
        compare_point(points[usize::from(left)], points[usize::from(right)])
            .then_with(|| left.cmp(&right))
    });
    Ok(Some(TriangleRecord {
        source_triangle: triangle_index as u32,
        vertices,
        canonical_corners,
        area: twice_area * 0.5,
        geometric_normal: normalize(cross),
    }))
}

fn compare_records(mesh: &Mesh, left: &TriangleRecord, right: &TriangleRecord) -> Ordering {
    for corner in 0..3 {
        let left_point = source_vertex(
            mesh,
            left.vertices[usize::from(left.canonical_corners[corner])],
        );
        let right_point = source_vertex(
            mesh,
            right.vertices[usize::from(right.canonical_corners[corner])],
        );
        let ordering = compare_point(left_point, right_point);
        if ordering != Ordering::Equal {
            return ordering;
        }
    }
    left.source_triangle.cmp(&right.source_triangle)
}

fn same_geometry(mesh: &Mesh, left: &TriangleRecord, right: &TriangleRecord) -> bool {
    (0..3).all(|corner| {
        source_vertex(
            mesh,
            left.vertices[usize::from(left.canonical_corners[corner])],
        ) == source_vertex(
            mesh,
            right.vertices[usize::from(right.canonical_corners[corner])],
        )
    })
}

fn compare_point(left: DVec3, right: DVec3) -> Ordering {
    compare_scalar(left.x, right.x)
        .then_with(|| compare_scalar(left.y, right.y))
        .then_with(|| compare_scalar(left.z, right.z))
}

fn compare_scalar(left: f64, right: f64) -> Ordering {
    if left == right {
        Ordering::Equal
    } else {
        left.total_cmp(&right)
    }
}

/// Certifies a finite-f32 triangle and returns a usable cross product. The
/// dominant approximate component gets an adaptive exact 2D orientation test.
/// A reliable fast-filter result certifies the ordinary cross; any cancellation
/// path reconstructs all three components from fixed-inline expansions. Thus a
/// positive facet cannot enter the area table with zero area or a zero normal.
fn certified_triangle_cross(points: [DVec3; 3], approximate_cross: DVec3) -> Option<DVec3> {
    let mut axes = [0_usize, 1, 2];
    axes.sort_unstable_by(|&left, &right| {
        approximate_cross[right]
            .abs()
            .total_cmp(&approximate_cross[left].abs())
            .then_with(|| left.cmp(&right))
    });
    let mut cancellation_seen = approximate_cross.length_squared() == 0.0;
    for axis in axes {
        let determinant = exact_projected_determinant(points, axis);
        if determinant.sign != 0 {
            return if determinant.fast_filter && !cancellation_seen {
                Some(approximate_cross)
            } else {
                Some(exact_plane_cross(points))
            };
        }
        cancellation_seen |= approximate_cross[axis] != 0.0;
    }
    None
}

#[derive(Clone, Copy)]
struct ExactDeterminant {
    sign: i8,
    estimate: f64,
    fast_filter: bool,
}

fn exact_projected_determinant(points: [DVec3; 3], axis: usize) -> ExactDeterminant {
    let projected = match axis {
        0 => [
            [points[0].y, points[0].z],
            [points[1].y, points[1].z],
            [points[2].y, points[2].z],
        ],
        1 => [
            [points[0].x, points[0].z],
            [points[1].x, points[1].z],
            [points[2].x, points[2].z],
        ],
        _ => [
            [points[0].x, points[0].y],
            [points[1].x, points[1].y],
            [points[2].x, points[2].y],
        ],
    };
    orient2_exact(projected[0], projected[1], projected[2])
}

fn exact_plane_cross(points: [DVec3; 3]) -> DVec3 {
    let x = exact_projected_determinant(points, 0).estimate;
    let y = -exact_projected_determinant(points, 1).estimate;
    let z = exact_projected_determinant(points, 2).estimate;
    DVec3::new(x, y, z)
}

fn orient2_exact(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> ExactDeterminant {
    let acx = a[0] - c[0];
    let acy = a[1] - c[1];
    let bcx = b[0] - c[0];
    let bcy = b[1] - c[1];
    let left = acx * bcy;
    let right = acy * bcx;
    let determinant = left - right;
    let error_bound = 3.330_669_062_177_372_2e-16 * (left.abs() + right.abs());
    if determinant.abs() > error_bound {
        return ExactDeterminant {
            sign: if determinant > 0.0 { 1 } else { -1 },
            estimate: determinant,
            fast_filter: true,
        };
    }

    let acx = difference_expansion(a[0], c[0]);
    let acy = difference_expansion(a[1], c[1]);
    let bcx = difference_expansion(b[0], c[0]);
    let bcy = difference_expansion(b[1], c[1]);
    let mut expansion = SmallVec::<[f64; 16]>::new();
    append_expansion_product(&mut expansion, &acx, &bcy, 1.0);
    append_expansion_product(&mut expansion, &acy, &bcx, -1.0);
    let most_significant = expansion
        .iter()
        .rev()
        .find(|&&component| component != 0.0)
        .copied();
    let sign = match most_significant {
        Some(component) if component > 0.0 => 1,
        Some(_) => -1,
        None => 0,
    };
    let raw_estimate = expansion.iter().copied().sum::<f64>();
    let estimate = if sign == 0 {
        0.0
    } else if raw_estimate == 0.0 {
        most_significant.expect("non-zero expansion sign")
    } else {
        raw_estimate.abs().copysign(f64::from(sign))
    };
    ExactDeterminant {
        sign,
        estimate,
        fast_filter: false,
    }
}

fn difference_expansion(left: f64, right: f64) -> [f64; 2] {
    let (high, low) = two_sum(left, -right);
    [low, high]
}

fn append_expansion_product(
    expansion: &mut SmallVec<[f64; 16]>,
    left: &[f64],
    right: &[f64],
    sign: f64,
) {
    for &left_component in left {
        for &right_component in right {
            if left_component == 0.0 || right_component == 0.0 {
                continue;
            }
            let (high, low) = two_product(left_component, right_component);
            grow_expansion(expansion, low * sign);
            grow_expansion(expansion, high * sign);
        }
    }
}

fn grow_expansion(expansion: &mut SmallVec<[f64; 16]>, value: f64) {
    if value == 0.0 {
        return;
    }
    let old = std::mem::take(expansion);
    let mut accumulator = value;
    for component in old {
        let (sum, error) = two_sum(accumulator, component);
        if error != 0.0 {
            expansion.push(error);
        }
        accumulator = sum;
    }
    if accumulator != 0.0 || expansion.is_empty() {
        expansion.push(accumulator);
    }
    debug_assert!(!expansion.spilled());
}

fn two_sum(left: f64, right: f64) -> (f64, f64) {
    let sum = left + right;
    let right_virtual = sum - left;
    let left_virtual = sum - right_virtual;
    let right_roundoff = right - right_virtual;
    let left_roundoff = left - left_virtual;
    (sum, left_roundoff + right_roundoff)
}

fn two_product(left: f64, right: f64) -> (f64, f64) {
    let product = left * right;
    let (left_high, left_low) = split(left);
    let (right_high, right_low) = split(right);
    let error = left_low * right_low
        - (((product - left_high * right_high) - left_low * right_high) - left_high * right_low);
    (product, error)
}

fn split(value: f64) -> (f64, f64) {
    let scaled = SPLITTER * value;
    let high = scaled - (scaled - value);
    (high, value - high)
}

fn source_vertex(mesh: &Mesh, vertex: u32) -> DVec3 {
    DVec3::from_array(mesh.vertices()[vertex as usize].map(f64::from))
}

fn weighted_vec3(values: [DVec3; 3], weights: [f64; 3]) -> DVec3 {
    values[0] * weights[0] + values[1] * weights[1] + values[2] * weights[2]
}

fn normalize(value: DVec3) -> [f32; 3] {
    let maximum = value.abs().max_element();
    if maximum == 0.0 {
        return [0.0; 3];
    }
    let scaled = value / maximum;
    (scaled / scaled.length()).as_vec3().to_array()
}

/// The sum starts from std's `-0.0` neutral element (so all-`-0.0` terms
/// stay `-0.0`); `gpu_surface_sampling.wgsl` starts from the first product
/// instead. Both agree; keep them in step when changing either.
fn interpolate_array<const N: usize>(
    values: &[[f32; N]],
    vertices: [u32; 3],
    weights: [f64; 3],
) -> [f32; N] {
    std::array::from_fn(|component| {
        (0..3)
            .map(|corner| f64::from(values[vertices[corner] as usize][component]) * weights[corner])
            .sum::<f64>() as f32
    })
}

fn interpolate_tangent(values: &[[f32; 4]], vertices: [u32; 3], weights: [f64; 3]) -> [f32; 4] {
    let weighted = interpolate_array(values, vertices, weights);
    let direction = normalize(DVec3::new(
        f64::from(weighted[0]),
        f64::from(weighted[1]),
        f64::from(weighted[2]),
    ));
    let handedness = if weighted[3] == 0.0 {
        values[vertices[0] as usize][3]
    } else {
        weighted[3].signum()
    };
    [direction[0], direction[1], direction[2], handedness]
}

fn compensated_sum(values: impl Iterator<Item = f64>) -> f64 {
    let mut sum = 0.0;
    let mut correction = 0.0;
    for value in values {
        let next = sum + value;
        correction += if sum.abs() >= value.abs() {
            (sum - next) + value
        } else {
            (value - next) + sum
        };
        sum = next;
    }
    sum + correction
}

fn check_triangle_capacity(count: usize) -> SurfaceSamplingResult<()> {
    if u64::try_from(count).is_ok_and(|value| value <= MAX_U32_INDEXED_COUNT) {
        Ok(())
    } else {
        Err(SurfaceSamplingError::TriangleIndexCapacityExceeded {
            count,
            maximum_count: MAX_U32_INDEXED_COUNT,
        })
    }
}

fn check_sequence_capacity(count: usize) -> SurfaceSamplingResult<()> {
    if u64::try_from(count).is_ok_and(|count| count <= MAX_SEQUENCE_COUNT) {
        Ok(())
    } else {
        Err(SurfaceSamplingError::ProposalSequenceCapacityExceeded {
            count,
            maximum_count: MAX_SEQUENCE_COUNT,
        })
    }
}

fn checked_allocation<T>(collection: &'static str, count: usize) -> SurfaceSamplingResult<()> {
    let element_size = std::mem::size_of::<T>();
    let maximum_bytes = isize::MAX as usize;
    if element_size != 0 && count > maximum_bytes / element_size {
        return Err(SurfaceSamplingError::AllocationByteSizeOverflow {
            collection,
            count,
            element_size,
            maximum_bytes,
        });
    }
    Ok(())
}

fn checked_byte_sum(parts: &[(usize, usize)]) -> SurfaceSamplingResult<usize> {
    let mut total = 0usize;
    for &(count, element_size) in parts {
        let bytes = count.checked_mul(element_size).ok_or(
            SurfaceSamplingError::AllocationByteSizeOverflow {
                collection: "sampler acceleration",
                count,
                element_size,
                maximum_bytes: isize::MAX as usize,
            },
        )?;
        total =
            total
                .checked_add(bytes)
                .ok_or(SurfaceSamplingError::AllocationByteSizeOverflow {
                    collection: "sampler acceleration",
                    count,
                    element_size,
                    maximum_bytes: isize::MAX as usize,
                })?;
    }
    Ok(total)
}

fn try_vec<T>(collection: &'static str, count: usize) -> SurfaceSamplingResult<Vec<T>> {
    checked_allocation::<T>(collection, count)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| SurfaceSamplingError::CapacityUnavailable { collection, count })?;
    Ok(values)
}

fn try_filled<T: Clone>(
    collection: &'static str,
    count: usize,
    value: T,
) -> SurfaceSamplingResult<Vec<T>> {
    let mut values = try_vec(collection, count)?;
    values.resize(count, value);
    Ok(values)
}

fn try_filled_samples(count: usize) -> SurfaceSamplingResult<Vec<SurfaceSample>> {
    try_filled("surface samples", count, empty_sample())
}

fn empty_sample() -> SurfaceSample {
    SurfaceSample {
        position: [0.0; 3],
        geometric_normal: [0.0; 3],
        normal: None,
        tangent: None,
        tex_coords_0: None,
        color_0: None,
        material: None,
        provenance: SurfaceSampleProvenance {
            triangle: 0,
            vertices: [0; 3],
            barycentric: [0.0; 3],
        },
    }
}

fn empty_set(requested_count: usize) -> SurfaceSampleSet {
    SurfaceSampleSet {
        samples: Vec::new(),
        requested_count,
        candidate_count: 0,
        rejected_by_minimum_distance: 0,
        exact_count: true,
        guaranteed_minimum_distance: None,
        used_parallel_execution: false,
    }
}

pub(crate) fn parallel_requested(execution: SurfaceSamplingExecution, count: usize) -> bool {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    {
        match execution {
            SurfaceSamplingExecution::Auto => count >= PARALLEL_SAMPLE_THRESHOLD,
            SurfaceSamplingExecution::Sequential => false,
            SurfaceSamplingExecution::Parallel => true,
        }
    }
    #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
    {
        let _ = (execution, count);
        false
    }
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn validate_sampling_layout_for_test(
    triangle_count: usize,
    sample_count: usize,
) -> SurfaceSamplingResult<()> {
    check_triangle_capacity(triangle_count)?;
    checked_allocation::<TriangleRecord>("triangle area records", triangle_count)?;
    checked_allocation::<SurfaceSample>("surface samples", sample_count)
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn sampling_record_element_size_for_test() -> usize {
    std::mem::size_of::<TriangleRecord>()
}

/// Straightforward O(triangles) weighted selection used only as an independent
/// manual benchmark control. It has the same area-weighted proposal contract,
/// but not the same finite-seed sample sequence as the alias selector.
#[cfg(all(test, not(target_arch = "wasm32")))]
#[allow(dead_code)]
pub(crate) fn sample_surface_linear_reference_for_test(
    prepared: &PreparedSurfaceSampler,
    options: SurfaceSamplingOptions,
) -> SurfaceSamplingResult<SurfaceSampleSet> {
    if options.minimum_distance.is_some() {
        return prepared.sample(options);
    }
    if options.count == 0 {
        return Ok(empty_set(0));
    }
    if prepared.records.is_empty() {
        return Err(SurfaceSamplingError::NoSampleableArea);
    }
    check_sequence_capacity(options.count)?;
    let mut samples = try_vec("linear-reference samples", options.count)?;
    let total = prepared.statistics.total_area;
    let sequence = SequenceSpec::new(options.count, options.seed);
    for index in 0..options.count {
        let coordinates =
            sequence_coordinates(index as u64, sequence, options.seed, options.pattern);
        let target = coordinates[0] * total;
        let mut cumulative = 0.0;
        let mut selected = prepared.records.len() - 1;
        for (record_index, record) in prepared.records.iter().enumerate() {
            cumulative += record.area;
            if target < cumulative {
                selected = record_index;
                break;
            }
        }
        let radial = coordinates[2].sqrt();
        samples.push(prepared.interpolate(
            selected,
            [
                1.0 - radial,
                radial * (1.0 - coordinates[3]),
                radial * coordinates[3],
            ],
        ));
    }
    Ok(SurfaceSampleSet {
        samples,
        requested_count: options.count,
        candidate_count: options.count,
        rejected_by_minimum_distance: 0,
        exact_count: true,
        guaranteed_minimum_distance: None,
        used_parallel_execution: false,
    })
}

#[allow(dead_code)]
fn _attributes_are_exhaustive(attributes: &MeshAttributes) {
    let MeshAttributes {
        normals: _,
        tangents: _,
        tex_coords_0: _,
        colors_0: _,
    } = attributes;
}

#[cfg(test)]
mod preparation_tests {
    use super::*;

    fn assert_same(label: &str, left: &PreparedSurfaceSampler, right: &PreparedSurfaceSampler) {
        assert_eq!(left.records.len(), right.records.len(), "{label}: record count");
        for (index, (a, b)) in left.records.iter().zip(&right.records).enumerate() {
            assert!(
                a.source_triangle == b.source_triangle
                    && a.vertices == b.vertices
                    && a.canonical_corners == b.canonical_corners
                    && a.area.to_bits() == b.area.to_bits()
                    && a.geometric_normal.map(f32::to_bits) == b.geometric_normal.map(f32::to_bits),
                "{label}: record {index} differs: {a:?} vs {b:?}"
            );
        }
        assert_eq!(
            left.alias_probability.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
            right.alias_probability.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
            "{label}: alias probabilities"
        );
        assert_eq!(left.alias_index, right.alias_index, "{label}: alias indices");
        assert_eq!(left.statistics, right.statistics, "{label}: statistics");
    }

    /// Several parallel blocks with exact duplicates (same and reversed
    /// winding), zero-area facets, -0.0 coordinates and unequal areas.
    #[test]
    fn parallel_preparation_matches_sequential() {
        // An irregular height field (unequal areas, repeated coordinates).
        let side = 140_u32;
        let mut vertices = Vec::new();
        for row in 0..=side {
            for column in 0..=side {
                let height = ((row * 7_919 + column * 104_729) % 1_013) as f32 * 1.0e-3;
                vertices.push([column as f32 * 0.5, row as f32 * 0.25, height]);
            }
        }
        let mut triangles = Vec::new();
        for row in 0..side {
            for column in 0..side {
                let at = row * (side + 1) + column;
                triangles.push([at, at + 1, at + side + 1]);
                triangles.push([at + 1, at + side + 2, at + side + 1]);
            }
        }
        vertices.push([-0.0, 0.0, -0.0]);
        vertices.push([0.0, -0.0, 0.0]);
        let extra = vertices.len() as u32;
        let original = triangles.len();
        assert!(original > 2 * PREPARATION_GRAIN);
        for index in (0..original).step_by(7) {
            let [a, b, c] = triangles[index];
            triangles.push([a, b, c]);
            triangles.push([c, b, a]);
            triangles.push([a, a, b]);
            triangles.push([a, extra - 2, extra - 1]);
        }
        let mesh = Mesh::new(vertices, triangles).unwrap();
        let options = SurfaceSamplerPreparationOptions::default();
        let sequential = PreparedSurfaceSampler::prepare(&mesh, options, false).unwrap();
        let parallel = PreparedSurfaceSampler::prepare(&mesh, options, true).unwrap();
        assert!(sequential.statistics.duplicate_triangle_count > 0);
        assert!(sequential.statistics.zero_area_triangle_count > 0);
        assert_same("mixed mesh", &sequential, &parallel);
        assert_same("public constructor", &sequential, &PreparedSurfaceSampler::new(&mesh, options).unwrap());

        // The rejection errors (and their counts) match too.
        for options in [
            SurfaceSamplerPreparationOptions {
                zero_area_triangles: ZeroAreaTrianglePolicy::Reject,
                ..Default::default()
            },
            SurfaceSamplerPreparationOptions {
                duplicate_triangles: DuplicateTriangleSamplingPolicy::Reject,
                ..Default::default()
            },
        ] {
            assert_eq!(
                PreparedSurfaceSampler::prepare(&mesh, options, false).unwrap_err(),
                PreparedSurfaceSampler::prepare(&mesh, options, true).unwrap_err(),
            );
        }
    }
}
