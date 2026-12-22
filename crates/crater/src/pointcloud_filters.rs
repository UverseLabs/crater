//! Deterministic, topology-neutral point-cloud filtering.
//!
//! These operations never infer connectivity. Samples originating from closed,
//! open, non-manifold, or unstructured geometry have identical semantics.
//! Exact duplicates remain independent samples unless the caller explicitly
//! invokes [`consolidate_exact_duplicates`].
//!
//! The current implementation is intentionally CPU-side. Radius cells and the
//! existing point-cloud k-d tree avoid quadratic search, while the returned
//! source provenance is CPU-resident. A GPU dispatch plus readback would not be
//! an equivalent win for this contract; a future resident-only filter belongs
//! in a separately benchmarked lane.

use std::mem::size_of;

use glam::{DVec3, Vec3};
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
use rayon::prelude::*;
use thiserror::Error;

use crate::pointcloud::{PointCloud, PointCloudError};

const MAX_EXACT_F64_INTEGER: f64 = 9_007_199_254_740_992.0;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const PARALLEL_THRESHOLD: usize = 256;

/// Construction, filtering, or resource-limit failure.
#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum PointCloudFilterError {
    #[error(transparent)]
    PointCloud(#[from] PointCloudError),
    #[error("point-cloud sample {index} contains a non-finite coordinate")]
    NonFinitePoint { index: usize },
    #[error("point cloud contains {count} samples, exceeding the configured limit {limit}")]
    TooManyPoints { count: usize, limit: usize },
    #[error("voxel size must be finite and strictly positive")]
    InvalidVoxelSize,
    #[error("voxel-grid origin must be finite")]
    InvalidGridOrigin,
    #[error(
        "voxel coordinate for sample {index}, axis {axis} exceeds the exact signed-integer range"
    )]
    VoxelCoordinateOverflow { index: usize, axis: usize },
    #[error("radius must be finite and non-negative")]
    InvalidRadius,
    #[error("statistical neighbor count must be greater than zero")]
    InvalidNeighborCount,
    #[error("standard-deviation multiplier must be finite and non-negative")]
    InvalidDeviationMultiplier,
    #[error("statistical threshold overflowed the finite f64 range")]
    StatisticalThresholdOverflow,
    #[error("normal count {actual} does not match point count {expected}")]
    NormalCountMismatch { expected: usize, actual: usize },
    #[error("normal {index} contains a non-finite coordinate")]
    NonFiniteNormal { index: usize },
    #[error("normal {index} has zero length")]
    ZeroNormal { index: usize },
    #[error("normal merge angle must be finite and inside [0, pi]")]
    InvalidNormalAngle,
    #[error("classification count {actual} does not match point count {expected}")]
    ClassificationCountMismatch { expected: usize, actual: usize },
    #[error("required neighbor work {required} exceeds the configured limit {limit}")]
    WorkLimitExceeded { required: u64, limit: u64 },
    #[error("required workspace {required} bytes exceeds the configured limit {limit} bytes")]
    AllocationLimitExceeded { required: usize, limit: usize },
    #[error("an allocation request could not be satisfied")]
    AllocationFailed,
    #[error("an integer capacity calculation overflowed")]
    CapacityOverflow,
}

pub type PointCloudFilterResult<T> = Result<T, PointCloudFilterError>;

/// Explicit resource ceilings. They make hostile dense-radius and enormous
/// provenance requests fail before parallel dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PointCloudFilterLimits {
    pub max_points: usize,
    /// Candidate point relations, including self-candidates in prepared radius
    /// cells and requested k-d-tree candidates for statistical filtering.
    pub max_neighbor_relations: u64,
    /// Conservative peak bytes for module-owned result and scratch vectors.
    /// Retained [`PointCloud`] storage and allocations performed inside its
    /// public query methods (including returned kNN batches) are excluded.
    /// Those existing query APIs are infallible-allocation boundaries.
    pub max_workspace_bytes: usize,
}

impl Default for PointCloudFilterLimits {
    fn default() -> Self {
        Self {
            max_points: u32::MAX as usize,
            max_neighbor_relations: 1_000_000_000,
            #[cfg(target_arch = "wasm32")]
            max_workspace_bytes: 512 * 1024 * 1024,
            #[cfg(not(target_arch = "wasm32"))]
            max_workspace_bytes: 2 * 1024 * 1024 * 1024,
        }
    }
}

/// Position selected for one occupied voxel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VoxelRepresentativePolicy {
    /// A compensated f64 centroid, rounded once to the public f32 position.
    #[default]
    Centroid,
    /// The lowest source index in the cell.
    FirstSource,
    /// The source position nearest the f64 centroid; exact ties select the
    /// lower source index.
    NearestToCentroid,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoxelDownsampleOptions {
    pub voxel_size: f64,
    pub grid_origin: DVec3,
    pub representative: VoxelRepresentativePolicy,
    pub limits: PointCloudFilterLimits,
}

impl VoxelDownsampleOptions {
    pub fn new(voxel_size: f64) -> Self {
        Self {
            voxel_size,
            grid_origin: DVec3::ZERO,
            representative: VoxelRepresentativePolicy::Centroid,
            limits: PointCloudFilterLimits::default(),
        }
    }
}

/// One occupied grid cell. Source indices are ascending and exhaustive.
#[derive(Clone, Debug, PartialEq)]
pub struct DownsampledPoint {
    pub position: Vec3,
    pub cell: [i64; 3],
    pub source_indices: Vec<u32>,
    /// `None` for a generated centroid; otherwise the selected source sample.
    pub representative_source: Option<u32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct VoxelDownsampleResult {
    pub points: Vec<Vec3>,
    pub samples: Vec<DownsampledPoint>,
    /// Output sample for every input source index.
    pub source_to_output: Vec<u32>,
}

impl VoxelDownsampleResult {
    pub fn input_count(&self) -> usize {
        self.source_to_output.len()
    }

    pub fn output_count(&self) -> usize {
        self.points.len()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RadiusOutlierOptions {
    pub radius: f64,
    /// Other indexed samples required for an inlier. The anchor itself is
    /// excluded; exact duplicates with another source index count.
    pub minimum_neighbors: usize,
    pub limits: PointCloudFilterLimits,
}

impl RadiusOutlierOptions {
    pub fn new(radius: f64, minimum_neighbors: usize) -> Self {
        Self {
            radius,
            minimum_neighbors,
            limits: PointCloudFilterLimits::default(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RadiusOutlierClassification {
    /// Exact count of other samples at or inside the radius.
    pub neighbor_counts: Vec<u32>,
    pub inlier_indices: Vec<u32>,
    pub outlier_indices: Vec<u32>,
    pub radius_bits: u64,
    pub minimum_neighbors: usize,
}

impl RadiusOutlierClassification {
    pub fn is_outlier(&self, source_index: usize) -> Option<bool> {
        self.neighbor_counts
            .get(source_index)
            .map(|&count| usize::try_from(count).unwrap_or(usize::MAX) < self.minimum_neighbors)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StatisticalOutlierOptions {
    /// Requested other indexed samples. If fewer exist, all others are used.
    pub neighbor_count: usize,
    /// A sample is an outlier only when its mean neighbor distance is strictly
    /// greater than `global_mean + multiplier * population_standard_deviation`.
    pub standard_deviation_multiplier: f64,
    pub limits: PointCloudFilterLimits,
}

impl StatisticalOutlierOptions {
    pub fn new(neighbor_count: usize, standard_deviation_multiplier: f64) -> Self {
        Self {
            neighbor_count,
            standard_deviation_multiplier,
            limits: PointCloudFilterLimits::default(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct StatisticalOutlierClassification {
    pub mean_neighbor_distances: Vec<f64>,
    pub global_mean: f64,
    pub population_standard_deviation: f64,
    pub threshold: f64,
    pub requested_neighbors: usize,
    pub effective_neighbors: usize,
    pub inlier_indices: Vec<u32>,
    pub outlier_indices: Vec<u32>,
}

impl StatisticalOutlierClassification {
    pub fn is_outlier(&self, source_index: usize) -> Option<bool> {
        self.mean_neighbor_distances
            .get(source_index)
            .map(|&score| score > self.threshold)
    }
}

/// Source-order-preserving classification removal.
#[derive(Clone, Debug, PartialEq)]
pub struct FilteredPointCloud {
    pub points: Vec<Vec3>,
    pub source_indices: Vec<u32>,
    pub removed_source_indices: Vec<u32>,
}

/// A cheap retained handle to BoolCompute's immutable point k-d tree.
#[derive(Clone, Debug)]
pub struct PreparedPointCloudFilters {
    cloud: PointCloud,
}

impl PreparedPointCloudFilters {
    pub fn new(cloud: &PointCloud) -> Self {
        Self {
            cloud: cloud.clone(),
        }
    }

    pub fn from_points(points: Vec<Vec3>) -> PointCloudFilterResult<Self> {
        Ok(Self {
            cloud: PointCloud::new(points)?,
        })
    }

    pub fn point_cloud(&self) -> &PointCloud {
        &self.cloud
    }

    /// Builds a radius-specific immutable cell index which can be reused with
    /// different minimum-neighbor thresholds.
    pub fn prepare_radius(
        &self,
        radius: f64,
        limits: PointCloudFilterLimits,
    ) -> PointCloudFilterResult<PreparedRadiusOutlierQuery> {
        PreparedRadiusOutlierQuery::new(&self.cloud, radius, limits)
    }

    pub fn classify_radius_outliers(
        &self,
        options: RadiusOutlierOptions,
    ) -> PointCloudFilterResult<RadiusOutlierClassification> {
        // The retained point cloud already has a spatial tree. For a fresh
        // bounded-size query, count directly in that tree instead of building
        // a second radius-cell index and searching 27 cells per source.
        // Keep the indexed path for exact-zero radius and tighter limits.
        let count = self.cloud.len();
        let potential_relations = (count as u64).saturating_mul(count as u64);
        if options.radius > 0.0
            && options.radius.is_finite()
            && count <= 4096
            && potential_relations <= options.limits.max_neighbor_relations
        {
            let scratch = radius_index_workspace_upper_bound(count)?;
            let output = workspace_bytes::<u32>(count)?
                .checked_mul(3)
                .ok_or(PointCloudFilterError::CapacityOverflow)?;
            if scratch.saturating_add(output) <= options.limits.max_workspace_bytes {
                return classify_radius_with_tree(&self.cloud, options);
            }
        }
        self.prepare_radius(options.radius, options.limits)?
            .classify(options.minimum_neighbors)
    }

    pub fn classify_statistical_outliers(
        &self,
        options: StatisticalOutlierOptions,
    ) -> PointCloudFilterResult<StatisticalOutlierClassification> {
        classify_statistical_impl(&self.cloud, options)
    }
}

fn classify_radius_with_tree(
    cloud: &PointCloud,
    options: RadiusOutlierOptions,
) -> PointCloudFilterResult<RadiusOutlierClassification> {
    validate_count(cloud.len(), options.limits)?;
    let mut neighbor_counts = reserved_vec(cloud.len())?;
    neighbor_counts.resize(cloud.len(), 0_u32);
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if cloud.len() >= 1024 {
        neighbor_counts
            .par_iter_mut()
            .enumerate()
            .with_min_len(64)
            .for_each(|(index, count)| {
                *count = cloud.count_other_samples_within_radius(index, options.radius);
            });
    // At the compact boundary, Rayon scheduling adds a large p99 tail to a
    // short query. Keep that size serial while larger clouds use workers.
    } else if cloud.len() > PARALLEL_THRESHOLD {
        neighbor_counts
            .par_iter_mut()
            .enumerate()
            .with_min_len(16)
            .for_each(|(index, count)| {
                *count = cloud.count_other_samples_within_radius(index, options.radius);
            });
    } else {
        for (index, count) in neighbor_counts.iter_mut().enumerate() {
            *count = cloud.count_other_samples_within_radius(index, options.radius);
        }
    }
    #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
    for (index, count) in neighbor_counts.iter_mut().enumerate() {
        *count = cloud.count_other_samples_within_radius(index, options.radius);
    }
    let mut inlier_indices = reserved_vec(cloud.len())?;
    let mut outlier_indices = reserved_vec(cloud.len())?;
    for (index, &neighbors) in neighbor_counts.iter().enumerate() {
        if usize::try_from(neighbors).unwrap_or(usize::MAX) < options.minimum_neighbors {
            outlier_indices.push(index as u32);
        } else {
            inlier_indices.push(index as u32);
        }
    }
    Ok(RadiusOutlierClassification {
        neighbor_counts,
        inlier_indices,
        outlier_indices,
        radius_bits: options.radius.to_bits(),
        minimum_neighbors: options.minimum_neighbors,
    })
}

/// Radius-specific immutable index. Grid construction and its deterministic
/// work proof are amortized across classifications.
#[derive(Debug)]
pub struct PreparedRadiusOutlierQuery {
    cloud: PointCloud,
    radius: f64,
    limits: PointCloudFilterLimits,
    candidate_relations: u64,
    index: RadiusIndex,
}

#[derive(Debug)]
enum RadiusIndex {
    Exact {
        entries: Vec<ExactEntry>,
        ranges: Vec<ExactRange>,
    },
    Grid {
        entries: Vec<GridEntry>,
        ranges: Vec<GridRange>,
        keys_by_source: Vec<GridKey>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct GridKey([i64; 3]);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ExactKey([u32; 3]);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GridEntry {
    key: GridKey,
    index: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ExactEntry {
    key: ExactKey,
    index: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GridRange {
    key: GridKey,
    start: u32,
    end: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ExactRange {
    key: ExactKey,
    start: u32,
    end: u32,
}

impl PreparedRadiusOutlierQuery {
    pub fn new(
        cloud: &PointCloud,
        radius: f64,
        limits: PointCloudFilterLimits,
    ) -> PointCloudFilterResult<Self> {
        if !radius.is_finite() || radius < 0.0 {
            return Err(PointCloudFilterError::InvalidRadius);
        }
        validate_count(cloud.len(), limits)?;
        let scratch = radius_index_workspace_upper_bound(cloud.len())?;
        check_workspace(scratch, limits)?;

        let (index, candidate_relations) = if radius == 0.0 {
            build_exact_radius_index(cloud.points(), limits)?
        } else {
            build_grid_radius_index(cloud.points(), radius, limits)?
        };
        check_work(candidate_relations, limits)?;
        Ok(Self {
            cloud: cloud.clone(),
            radius,
            limits,
            candidate_relations,
            index,
        })
    }

    pub fn radius(&self) -> f64 {
        self.radius
    }

    pub fn candidate_relations(&self) -> u64 {
        self.candidate_relations
    }

    pub fn acceleration_byte_size(&self) -> usize {
        match &self.index {
            RadiusIndex::Exact { entries, ranges } => {
                entries.capacity() * size_of::<ExactEntry>()
                    + ranges.capacity() * size_of::<ExactRange>()
            }
            RadiusIndex::Grid {
                entries,
                ranges,
                keys_by_source,
            } => {
                entries.capacity() * size_of::<GridEntry>()
                    + ranges.capacity() * size_of::<GridRange>()
                    + keys_by_source.capacity() * size_of::<GridKey>()
            }
        }
    }

    pub fn classify(
        &self,
        minimum_neighbors: usize,
    ) -> PointCloudFilterResult<RadiusOutlierClassification> {
        check_work(self.candidate_relations, self.limits)?;
        let count = self.cloud.len();
        let output_bytes = workspace_bytes::<u32>(count)?
            .checked_mul(3)
            .ok_or(PointCloudFilterError::CapacityOverflow)?;
        let peak_bytes = output_bytes
            .checked_add(self.acceleration_byte_size())
            .ok_or(PointCloudFilterError::CapacityOverflow)?;
        check_workspace(peak_bytes, self.limits)?;

        let mut neighbor_counts = reserved_vec(count)?;
        neighbor_counts.resize(count, 0_u32);
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if count >= PARALLEL_THRESHOLD {
            neighbor_counts
                .par_iter_mut()
                .enumerate()
                .for_each(|(index, output)| *output = self.count_neighbors(index));
        } else {
            for (index, output) in neighbor_counts.iter_mut().enumerate() {
                *output = self.count_neighbors(index);
            }
        }
        #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
        for (index, output) in neighbor_counts.iter_mut().enumerate() {
            *output = self.count_neighbors(index);
        }

        let mut inlier_indices = reserved_vec(count)?;
        let mut outlier_indices = reserved_vec(count)?;
        for (index, &neighbors) in neighbor_counts.iter().enumerate() {
            if usize::try_from(neighbors).unwrap_or(usize::MAX) < minimum_neighbors {
                outlier_indices.push(index as u32);
            } else {
                inlier_indices.push(index as u32);
            }
        }
        Ok(RadiusOutlierClassification {
            neighbor_counts,
            inlier_indices,
            outlier_indices,
            radius_bits: self.radius.to_bits(),
            minimum_neighbors,
        })
    }

    fn count_neighbors(&self, source_index: usize) -> u32 {
        match &self.index {
            RadiusIndex::Exact {
                entries: _entries,
                ranges,
            } => {
                let key = exact_key(self.cloud.points()[source_index]);
                let range = ranges
                    .binary_search_by_key(&key, |range| range.key)
                    .map(|index| ranges[index])
                    .expect("every source point has an exact range");
                range.end - range.start - 1
            }
            RadiusIndex::Grid {
                entries,
                ranges,
                keys_by_source,
            } => {
                let key = keys_by_source[source_index];
                let anchor = self.cloud.points()[source_index].as_dvec3();
                let radius_squared = self.radius * self.radius;
                let mut count = 0_u32;
                for_each_neighbor_key(key, |neighbor_key| {
                    if let Ok(range_index) =
                        ranges.binary_search_by_key(&neighbor_key, |range| range.key)
                    {
                        let range = ranges[range_index];
                        for entry in &entries[range.start as usize..range.end as usize] {
                            if entry.index as usize == source_index {
                                continue;
                            }
                            let point = self.cloud.points()[entry.index as usize].as_dvec3();
                            if (point - anchor).length_squared() <= radius_squared {
                                count += 1;
                            }
                        }
                    }
                });
                count
            }
        }
    }
}

/// Conservative radius-index payload requested for `point_count` samples.
/// The upper bound retains full-capacity entry, range, and source-key vectors;
/// construction performs no shrinking conversion or reallocation afterward.
pub fn radius_index_workspace_upper_bound(point_count: usize) -> PointCloudFilterResult<usize> {
    if point_count > u32::MAX as usize {
        return Err(PointCloudFilterError::TooManyPoints {
            count: point_count,
            limit: u32::MAX as usize,
        });
    }
    workspace_bytes::<GridEntry>(point_count)?
        .checked_add(workspace_bytes::<GridRange>(point_count)?)
        .and_then(|value| value.checked_add(workspace_bytes::<GridKey>(point_count).ok()?))
        .ok_or(PointCloudFilterError::CapacityOverflow)
}

/// Module-owned statistical-filter payload for means and the worst-case two
/// classification index vectors. This deliberately excludes storage allocated
/// inside [`PointCloud::knn_batch`]; see
/// [`PointCloudFilterLimits::max_workspace_bytes`].
pub fn statistical_filter_workspace_upper_bound(
    point_count: usize,
) -> PointCloudFilterResult<usize> {
    if point_count > u32::MAX as usize {
        return Err(PointCloudFilterError::TooManyPoints {
            count: point_count,
            limit: u32::MAX as usize,
        });
    }
    workspace_bytes::<f64>(point_count)?
        .checked_add(
            workspace_bytes::<u32>(point_count)?
                .checked_mul(2)
                .ok_or(PointCloudFilterError::CapacityOverflow)?,
        )
        .ok_or(PointCloudFilterError::CapacityOverflow)
}

/// Peak bytes [`voxel_downsample`] checks against the workspace limit.
pub(crate) fn voxel_workspace_bytes(point_count: usize) -> PointCloudFilterResult<usize> {
    let bytes_per_source = size_of::<GridEntry>()
        .checked_add(size_of::<u32>() * 2)
        .and_then(|value| value.checked_add(size_of::<Vec3>()))
        .and_then(|value| value.checked_add(size_of::<DownsampledPoint>()))
        .ok_or(PointCloudFilterError::CapacityOverflow)?;
    point_count
        .checked_mul(bytes_per_source)
        .ok_or(PointCloudFilterError::CapacityOverflow)
}

/// Empty input is valid and produces an empty result. Every non-empty source
/// sample must be finite and remains represented exactly once in provenance.
pub fn voxel_downsample(
    points: &[Vec3],
    options: VoxelDownsampleOptions,
) -> PointCloudFilterResult<VoxelDownsampleResult> {
    if !options.voxel_size.is_finite() || options.voxel_size <= 0.0 {
        return Err(PointCloudFilterError::InvalidVoxelSize);
    }
    if !options.grid_origin.is_finite() {
        return Err(PointCloudFilterError::InvalidGridOrigin);
    }
    validate_points(points, options.limits)?;
    if points.is_empty() {
        return Ok(VoxelDownsampleResult {
            points: Vec::new(),
            samples: Vec::new(),
            source_to_output: Vec::new(),
        });
    }
    check_workspace(voxel_workspace_bytes(points.len())?, options.limits)?;

    let mut entries = reserved_vec(points.len())?;
    populate_voxel_entries(points, options.grid_origin, options.voxel_size, &mut entries)?;
    let mut source_to_output = reserved_vec(points.len())?;
    source_to_output.resize(points.len(), u32::MAX);
    let mut samples = reserved_vec(points.len())?;
    let layout = dense_voxel_layout(&entries);
    #[cfg(target_arch = "x86_64")]
    if let Some(dense) = layout {
        pack_dense_voxels(points, options, &mut entries, &mut source_to_output, &mut samples, dense)?;
        let mut output_points = reserved_vec(samples.len())?;
        output_points.extend(samples.iter().map(|sample| sample.position));
        return Ok(VoxelDownsampleResult { points: output_points, samples, source_to_output });
    }
    if let Some((origin, strides, cells)) = layout {
        // Reverse insertion makes each cell's list ascend by source index.
        // Keep the cell key on every entry until its sample is emitted.
        for base in (0..cells).step_by(points.len()) {
            let heads = &mut source_to_output[..(cells - base).min(points.len())];
            if base != 0 {
                heads.fill(u32::MAX);
            }
            for (source, entry) in entries.iter_mut().enumerate().rev() {
                let [x, y, z] = entry.key.0;
                let cell = (x - origin[0]) as usize * strides[0]
                    + (y - origin[1]) as usize * strides[1]
                    + (z - origin[2]) as usize;
                if cell >= base && cell - base < heads.len() {
                    entry.index = std::mem::replace(&mut heads[cell - base], source as u32);
                }
            }
            for &first in heads.iter() {
                if first == u32::MAX {
                    continue;
                }
                let members = std::iter::successors(Some(first), |&source| {
                    let next = entries[source as usize].index;
                    (next != u32::MAX).then_some(next)
                });
                let mut indices = reserved_vec(members.clone().count())?;
                indices.extend(members);
                samples.push(voxel_sample(points, entries[first as usize].key, indices, options));
            }
        }
    } else {
        entries.sort_unstable_by_key(|entry| (entry.key, entry.index));
        let mut cursor = 0;
        while cursor < entries.len() {
            let start = cursor;
            let key = entries[start].key;
            while cursor < entries.len() && entries[cursor].key == key {
                cursor += 1;
            }
            let mut indices = reserved_vec(cursor - start)?;
            indices.extend(entries[start..cursor].iter().map(|entry| entry.index));
            samples.push(voxel_sample(points, key, indices, options));
        }
    }
    // Visit the first source of each voxel in ascending order. After moving a
    // sample, update the lookup for the sample displaced from the next slot.
    source_to_output.fill(u32::MAX);
    for (slot, sample) in samples.iter().enumerate() {
        source_to_output[sample.source_indices[0] as usize] = slot as u32;
    }
    let mut next = 0;
    for source in 0..source_to_output.len() {
        let slot = source_to_output[source];
        if slot != u32::MAX {
            let slot = slot as usize;
            if slot != next {
                source_to_output[samples[next].source_indices[0] as usize] = slot as u32;
                samples.swap(slot, next);
            }
            next += 1;
        }
    }
    for (output_index, sample) in samples.iter().enumerate() {
        for &source in &sample.source_indices {
            source_to_output[source as usize] = output_index as u32;
        }
    }
    let mut output_points = reserved_vec(samples.len())?;
    output_points.extend(samples.iter().map(|sample| sample.position));
    Ok(VoxelDownsampleResult {
        points: output_points,
        samples,
        source_to_output,
    })
}

// Pack complete dense cells in source order while keeping each membership
// reservation in the same lexicographic cell order as the sorted fallback.
#[cfg(target_arch = "x86_64")]
fn pack_dense_voxels(
    points: &[Vec3],
    options: VoxelDownsampleOptions,
    entries: &mut [GridEntry],
    source_to_output: &mut [u32],
    samples: &mut Vec<DownsampledPoint>,
    (origin, strides, cells): ([i64; 3], [usize; 2], usize),
) -> PointCloudFilterResult<()> {
    let n = entries.len();
    let overflow = cells.saturating_sub(n);
    // The dense layout has at most two cells per point. Source indices are
    // implicit until we emit memberships, leaving the entry index available.
    for entry in &mut entries[..overflow] {
        entry.index = u32::MAX;
    }
    for source in 0..n {
        let key = entries[source].key.0;
        let cell = (key[0] - origin[0]) as usize * strides[0]
            + (key[1] - origin[1]) as usize * strides[1]
            + (key[2] - origin[2]) as usize;
        let slot = if cell < n {
            &mut source_to_output[cell]
        } else {
            &mut entries[cell - n].index
        };
        if *slot == u32::MAX {
            *slot = samples.len() as u32;
            samples.push(DownsampledPoint {
                position: Vec3::ZERO,
                cell: key,
                source_indices: Vec::new(),
                representative_source: Some(0),
            });
        }
        let output = *slot;
        // Hold the number of members here until the actual representative
        // has been computed. The validated source count bounds every group.
        *samples[output as usize].representative_source.as_mut().unwrap() += 1;
        entries[source].key.0[0] = i64::from(output);
    }

    let slots = source_to_output.iter().take(cells).copied()
        .chain(entries[..overflow].iter().map(|entry| entry.index));
    for (cell, slot) in slots.clone().enumerate() {
        if slot == u32::MAX {
            continue;
        }
        let sample = &mut samples[slot as usize];
        let count = sample.representative_source.take().unwrap() as usize;
        match reserved_vec(count) {
            Ok(members) => sample.source_indices = members,
            Err(error) => {
                // Release previous member allocations in their original cell
                // order if this reservation fails before any output is returned.
                for prior in slots.clone().take(cell).filter(|&s| s != u32::MAX) {
                    drop(std::mem::take(&mut samples[prior as usize].source_indices));
                }
                return Err(error);
            }
        }
    }
    for (source, entry) in entries.iter().enumerate() {
        let slot = entry.key.0[0] as usize;
        samples[slot].source_indices.push(source as u32);
        source_to_output[source] = slot as u32;
    }
    for sample in samples {
        let members = std::mem::take(&mut sample.source_indices);
        *sample = voxel_sample(points, GridKey(sample.cell), members, options);
    }
    Ok(())
}

// Reuse the source map for at most two slabs of a compact grid. Linear cell
// order matches the lexicographic sort, including the order of reservations.
fn dense_voxel_layout(entries: &[GridEntry]) -> Option<([i64; 3], [usize; 2], usize)> {
    let mut low = entries.first()?.key.0;
    let mut high = low;
    for entry in entries {
        for axis in 0..3 {
            low[axis] = low[axis].min(entry.key.0[axis]);
            high[axis] = high[axis].max(entry.key.0[axis]);
        }
    }
    // Validated cell coordinates are exact f64 integers, so these spans fit i64.
    let width = |axis: usize| usize::try_from(high[axis] - low[axis] + 1).ok();
    let z = width(2)?;
    let yz = width(1)?.checked_mul(z)?;
    let cells = width(0)?.checked_mul(yz)?;
    (cells.div_ceil(entries.len()) <= 2).then_some((low, [yz, z], cells))
}

fn voxel_sample(
    points: &[Vec3],
    key: GridKey,
    source_indices: Vec<u32>,
    options: VoxelDownsampleOptions,
) -> DownsampledPoint {
    // A zero-origin cell outside the two cells adjacent to zero bounds the
    // largest/smallest magnitude ratio on that axis by < 4, even after the
    // rounded cell division. Each binary32 coordinate then spans at most
    // 26 significand bits on a common scale. With at most 2^27 members,
    // every ordered partial sum fits all 53 binary64 significand bits.
    let plain_sum_is_exact = options.representative == VoxelRepresentativePolicy::Centroid
        && options.grid_origin == DVec3::ZERO
        && source_indices.len() <= 1 << 27
        && key.0.iter().all(|&axis| axis < -1 || axis > 0);
    let (position, representative_source) = if plain_sum_is_exact {
        let mut sum = DVec3::ZERO;
        for &index in &source_indices {
            sum += points[index as usize].as_dvec3();
        }
        ((sum / source_indices.len() as f64).as_vec3(), None)
    } else {
        voxel_representative(points, source_indices.iter().copied(), options.representative)
    };
    DownsampledPoint { position, cell: key.0, source_indices, representative_source }
}

pub fn classify_radius_outliers(
    cloud: &PointCloud,
    options: RadiusOutlierOptions,
) -> PointCloudFilterResult<RadiusOutlierClassification> {
    PreparedPointCloudFilters::new(cloud).classify_radius_outliers(options)
}

pub fn classify_statistical_outliers(
    cloud: &PointCloud,
    options: StatisticalOutlierOptions,
) -> PointCloudFilterResult<StatisticalOutlierClassification> {
    classify_statistical_impl(cloud, options)
}

pub fn retain_radius_inliers(
    cloud: &PointCloud,
    classification: &RadiusOutlierClassification,
) -> PointCloudFilterResult<FilteredPointCloud> {
    retain_masked(
        cloud.points(),
        &classification.inlier_indices,
        &classification.outlier_indices,
        classification.neighbor_counts.len(),
    )
}

pub fn retain_statistical_inliers(
    cloud: &PointCloud,
    classification: &StatisticalOutlierClassification,
) -> PointCloudFilterResult<FilteredPointCloud> {
    retain_masked(
        cloud.points(),
        &classification.inlier_indices,
        &classification.outlier_indices,
        classification.mean_neighbor_distances.len(),
    )
}

/// Normal discontinuities can be preserved while consolidating only exact-bit
/// duplicate positions. Angular groups use deterministic source-order
/// complete-link clustering: every pair in a merged group satisfies the angle.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum DuplicateNormalPolicy {
    #[default]
    Ignore,
    ExactBits,
    /// Complete-link merge when every pair's normalized f64 angle is less
    /// than or equal to this inclusive radian threshold.
    WithinAngle {
        maximum_radians: f64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DuplicateConsolidationOptions {
    pub normal_policy: DuplicateNormalPolicy,
    pub limits: PointCloudFilterLimits,
}

impl Default for DuplicateConsolidationOptions {
    fn default() -> Self {
        Self {
            normal_policy: DuplicateNormalPolicy::Ignore,
            limits: PointCloudFilterLimits::default(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConsolidatedPoint {
    pub position: Vec3,
    pub representative_source: u32,
    pub representative_normal: Option<Vec3>,
    pub source_indices: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DuplicateConsolidationResult {
    pub points: Vec<Vec3>,
    pub samples: Vec<ConsolidatedPoint>,
    pub source_to_output: Vec<u32>,
}

/// Conservative peak vector payload requested by
/// [`consolidate_exact_duplicates`].
///
/// Borrowed inputs and allocator bookkeeping are excluded. The bound includes
/// sorted entries, the full-capacity result table, the largest current-group
/// flat current-group head/tail/next links, every provenance index, final
/// source mapping/positions, and f64 normalized normals for angular merging.
pub fn duplicate_consolidation_workspace_upper_bound(
    point_count: usize,
    normal_policy: DuplicateNormalPolicy,
) -> PointCloudFilterResult<usize> {
    if point_count > u32::MAX as usize {
        return Err(PointCloudFilterError::TooManyPoints {
            count: point_count,
            limit: u32::MAX as usize,
        });
    }
    let retained_per_source = size_of::<ExactEntry>()
        .checked_add(size_of::<ConsolidatedPoint>())
        .ok_or(PointCloudFilterError::CapacityOverflow)?;
    // Current-group complete-link clustering retains one u32 each for head,
    // tail, and next. It emits no nested provenance allocation until tails are
    // dropped, so this is an exact conservative requested-payload bound.
    let clustering_extra = size_of::<u32>()
        .checked_mul(3)
        .ok_or(PointCloudFilterError::CapacityOverflow)?;
    // After clustering, provenance coexists with the source map and positions.
    let output_extra = (size_of::<u32>() * 2)
        .checked_add(size_of::<Vec3>())
        .ok_or(PointCloudFilterError::CapacityOverflow)?;
    let normalized_extra = if matches!(normal_policy, DuplicateNormalPolicy::WithinAngle { .. }) {
        size_of::<DVec3>()
    } else {
        0
    };
    point_count
        .checked_mul(
            retained_per_source
                .checked_add(clustering_extra.max(output_extra))
                .and_then(|value| value.checked_add(normalized_extra))
                .ok_or(PointCloudFilterError::CapacityOverflow)?,
        )
        .ok_or(PointCloudFilterError::CapacityOverflow)
}

pub fn consolidate_exact_duplicates(
    points: &[Vec3],
    normals: Option<&[Vec3]>,
    options: DuplicateConsolidationOptions,
) -> PointCloudFilterResult<DuplicateConsolidationResult> {
    validate_points(points, options.limits)?;
    validate_normals(points.len(), normals, options.normal_policy)?;
    if points.is_empty() {
        return Ok(DuplicateConsolidationResult {
            points: Vec::new(),
            samples: Vec::new(),
            source_to_output: Vec::new(),
        });
    }
    let required =
        duplicate_consolidation_workspace_upper_bound(points.len(), options.normal_policy)?;
    check_workspace(required, options.limits)?;

    let mut entries = reserved_vec(points.len())?;
    for (index, &point) in points.iter().enumerate() {
        entries.push(ExactEntry {
            key: exact_key(point),
            index: index as u32,
        });
    }
    entries.sort_unstable_by(|left, right| {
        left.key
            .cmp(&right.key)
            .then_with(|| left.index.cmp(&right.index))
    });

    let grouping_work = if !matches!(options.normal_policy, DuplicateNormalPolicy::Ignore) {
        exact_group_relation_bound(&entries)?
    } else {
        points.len() as u64
    };
    check_work(grouping_work, options.limits)?;

    let normalized = if matches!(
        options.normal_policy,
        DuplicateNormalPolicy::WithinAngle { .. }
    ) {
        let source = normals.expect("angular policy validated normals");
        let mut output = reserved_vec(source.len())?;
        output.extend(
            source
                .iter()
                .map(|&normal| robust_normalize(normal).expect("normal validation preceded use")),
        );
        Some(output)
    } else {
        None
    };

    let mut samples = reserved_vec(points.len())?;
    let mut cursor = 0;
    while cursor < entries.len() {
        let start = cursor;
        let key = entries[start].key;
        while cursor < entries.len() && entries[cursor].key == key {
            cursor += 1;
        }
        let members = &entries[start..cursor];
        let mut cluster_heads = reserved_vec(members.len())?;
        let mut cluster_tails = reserved_vec(members.len())?;
        let mut next_member = reserved_vec(members.len())?;
        let ignore_normals = matches!(options.normal_policy, DuplicateNormalPolicy::Ignore);
        if ignore_normals {
            // The sorted key group is already in source order. Keep the original
            // scratch reservations so allocation failures have the same boundary.
            cluster_heads.push(0);
        } else {
            for entry in members {
                let destination = match options.normal_policy {
                    DuplicateNormalPolicy::Ignore => unreachable!(),
                    DuplicateNormalPolicy::ExactBits => cluster_heads.iter().position(|&head| {
                        let first = members[head as usize].index as usize;
                        normal_key(normals.expect("normal policy validated normals")[first])
                            == normal_key(
                                normals.expect("normal policy validated normals")[entry.index as usize],
                            )
                    }),
                    DuplicateNormalPolicy::WithinAngle { maximum_radians } => (0..cluster_heads.len())
                        .find(|&cluster| {
                            let mut member = cluster_heads[cluster];
                            while member != u32::MAX {
                                let source = members[member as usize].index as usize;
                                let compatible = within_inclusive_angle(
                                    normalized.as_ref().expect("normalized angular normals")[source],
                                    normalized.as_ref().expect("normalized angular normals")
                                        [entry.index as usize],
                                    maximum_radians,
                                );
                                if !compatible {
                                    return false;
                                }
                                member = next_member[member as usize];
                            }
                            true
                        }),
                };
                let local_index = next_member.len() as u32;
                next_member.push(u32::MAX);
                if let Some(destination) = destination {
                    next_member[cluster_tails[destination] as usize] = local_index;
                    cluster_tails[destination] = local_index;
                } else {
                    cluster_heads.push(local_index);
                    cluster_tails.push(local_index);
                }
            }
        }
        drop(cluster_tails);
        for head in cluster_heads {
            let sources = if ignore_normals {
                let mut sources = reserved_vec(members.len())?;
                sources.extend(members.iter().map(|entry| entry.index));
                sources
            } else {
                let mut member = head;
                let mut member_count = 0;
                while member != u32::MAX {
                    member_count += 1;
                    member = next_member[member as usize];
                }
                let mut sources = reserved_vec(member_count)?;
                member = head;
                while member != u32::MAX {
                    sources.push(members[member as usize].index);
                    member = next_member[member as usize];
                }
                sources
            };
            let representative_source = sources[0];
            samples.push(ConsolidatedPoint {
                position: points[representative_source as usize],
                representative_source,
                representative_normal: normals.map(|values| values[representative_source as usize]),
                source_indices: sources,
            });
        }
    }
    let mut source_to_output = match reserved_vec(points.len()) {
        Ok(map) => map,
        Err(error) => {
            // Match the released destruction order when allocating the map fails.
            samples.sort_unstable_by_key(|sample| sample.representative_source);
            return Err(error);
        }
    };
    source_to_output.resize(points.len(), u32::MAX);
    if samples.len() >= 64 && samples.len() >= points.len().div_ceil(4) {
        // Every representative is a distinct source index. The output remap can
        // locate its current sample until the final membership pass fills it.
        for (slot, sample) in samples.iter().enumerate() {
            source_to_output[sample.representative_source as usize] = slot as u32;
        }
        let mut next = 0;
        for source in 0..source_to_output.len() {
            let slot = source_to_output[source];
            if slot == u32::MAX {
                continue;
            }
            let slot = slot as usize;
            if slot != next {
                source_to_output[samples[next].representative_source as usize] = slot as u32;
                samples.swap(next, slot);
            }
            next += 1;
        }
    } else {
        samples.sort_unstable_by_key(|sample| sample.representative_source);
    }
    let mut output_points = reserved_vec(samples.len())?;
    for (output_index, sample) in samples.iter().enumerate() {
        output_points.push(sample.position);
        for &source in &sample.source_indices {
            source_to_output[source as usize] = output_index as u32;
        }
    }
    Ok(DuplicateConsolidationResult {
        points: output_points,
        samples,
        source_to_output,
    })
}

fn classify_statistical_impl(
    cloud: &PointCloud,
    options: StatisticalOutlierOptions,
) -> PointCloudFilterResult<StatisticalOutlierClassification> {
    validate_count(cloud.len(), options.limits)?;
    if options.neighbor_count == 0 {
        return Err(PointCloudFilterError::InvalidNeighborCount);
    }
    if !options.standard_deviation_multiplier.is_finite()
        || options.standard_deviation_multiplier < 0.0
    {
        return Err(PointCloudFilterError::InvalidDeviationMultiplier);
    }
    let effective_neighbors = options.neighbor_count.min(cloud.len().saturating_sub(1));
    let requested_with_anchor = effective_neighbors
        .checked_add(1)
        .ok_or(PointCloudFilterError::CapacityOverflow)?;
    let relation_work = u64::try_from(cloud.len())
        .ok()
        .and_then(|count| count.checked_mul(requested_with_anchor as u64))
        .ok_or(PointCloudFilterError::CapacityOverflow)?;
    check_work(relation_work, options.limits)?;
    let result_bytes = statistical_filter_workspace_upper_bound(cloud.len())?;
    check_workspace(result_bytes, options.limits)?;

    let neighbors = if effective_neighbors == 0 {
        Vec::new()
    } else {
        cloud.knn_batch(cloud.points(), requested_with_anchor)?
    };
    let mut means = reserved_vec(cloud.len())?;
    if effective_neighbors == 0 {
        means.resize(cloud.len(), 0.0);
    } else {
        for (source_index, nearest) in neighbors.iter().enumerate() {
            let mut sum = CompensatedSum::default();
            let mut retained = 0;
            for neighbor in nearest {
                if neighbor.index as usize == source_index {
                    continue;
                }
                sum.add(neighbor.distance());
                retained += 1;
                if retained == effective_neighbors {
                    break;
                }
            }
            debug_assert_eq!(retained, effective_neighbors);
            means.push(sum.total() / effective_neighbors as f64);
        }
    }

    let (global_mean, population_standard_deviation, threshold) =
        statistical_threshold(&means, options.standard_deviation_multiplier)?;

    let mut inlier_indices = reserved_vec(cloud.len())?;
    let mut outlier_indices = reserved_vec(cloud.len())?;
    for (index, &mean) in means.iter().enumerate() {
        if mean > threshold {
            outlier_indices.push(index as u32);
        } else {
            inlier_indices.push(index as u32);
        }
    }
    Ok(StatisticalOutlierClassification {
        mean_neighbor_distances: means,
        global_mean,
        population_standard_deviation,
        threshold,
        requested_neighbors: options.neighbor_count,
        effective_neighbors,
        inlier_indices,
        outlier_indices,
    })
}

/// The statistical-outlier global mean, population standard deviation and
/// threshold of the per-sample means: sequential compensated sums in index
/// order. The GPU path falls back to this exact arithmetic when its
/// certified threshold interval cannot decide a sample.
pub(crate) fn statistical_threshold(
    means: &[f64],
    standard_deviation_multiplier: f64,
) -> PointCloudFilterResult<(f64, f64, f64)> {
    let mut global_sum = CompensatedSum::default();
    for &mean in means {
        global_sum.add(mean);
    }
    let global_mean = if means.is_empty() {
        0.0
    } else {
        global_sum.total() / means.len() as f64
    };
    let mut variance_sum = CompensatedSum::default();
    for &mean in means {
        let delta = mean - global_mean;
        variance_sum.add(delta * delta);
    }
    let population_standard_deviation = if means.is_empty() {
        0.0
    } else {
        (variance_sum.total() / means.len() as f64).sqrt()
    };
    let threshold = global_mean + standard_deviation_multiplier * population_standard_deviation;
    if !threshold.is_finite() {
        return Err(PointCloudFilterError::StatisticalThresholdOverflow);
    }
    Ok((global_mean, population_standard_deviation, threshold))
}

fn retain_masked(
    points: &[Vec3],
    inliers: &[u32],
    outliers: &[u32],
    classification_count: usize,
) -> PointCloudFilterResult<FilteredPointCloud> {
    if classification_count != points.len()
        || inliers.len().saturating_add(outliers.len()) != points.len()
    {
        return Err(PointCloudFilterError::ClassificationCountMismatch {
            expected: points.len(),
            actual: classification_count,
        });
    }
    let mut seen = reserved_vec(points.len())?;
    seen.resize(points.len(), false);
    for &source in inliers.iter().chain(outliers) {
        let index = source as usize;
        if index >= points.len() || seen[index] {
            return Err(PointCloudFilterError::ClassificationCountMismatch {
                expected: points.len(),
                actual: classification_count,
            });
        }
        seen[index] = true;
    }
    let mut ordered_inliers = reserved_vec(inliers.len())?;
    ordered_inliers.extend_from_slice(inliers);
    let mut ordered_outliers = reserved_vec(outliers.len())?;
    ordered_outliers.extend_from_slice(outliers);
    ordered_inliers.sort_unstable();
    ordered_outliers.sort_unstable();
    let mut output = reserved_vec(ordered_inliers.len())?;
    output.extend(ordered_inliers.iter().map(|&index| points[index as usize]));
    Ok(FilteredPointCloud {
        points: output,
        source_indices: ordered_inliers,
        removed_source_indices: ordered_outliers,
    })
}

fn build_exact_radius_index(
    points: &[Vec3],
    limits: PointCloudFilterLimits,
) -> PointCloudFilterResult<(RadiusIndex, u64)> {
    let mut entries = reserved_vec(points.len())?;
    for (index, &point) in points.iter().enumerate() {
        entries.push(ExactEntry {
            key: exact_key(point),
            index: index as u32,
        });
    }
    entries.sort_unstable_by(|left, right| {
        left.key
            .cmp(&right.key)
            .then_with(|| left.index.cmp(&right.index))
    });
    let mut ranges = reserved_vec(points.len())?;
    let mut cursor = 0;
    let mut candidate_relations = 0_u64;
    while cursor < entries.len() {
        let start = cursor;
        let key = entries[start].key;
        while cursor < entries.len() && entries[cursor].key == key {
            cursor += 1;
        }
        let count = (cursor - start) as u64;
        candidate_relations = candidate_relations
            .checked_add(
                count
                    .checked_mul(count)
                    .ok_or(PointCloudFilterError::CapacityOverflow)?,
            )
            .ok_or(PointCloudFilterError::CapacityOverflow)?;
        if candidate_relations > limits.max_neighbor_relations {
            return Err(PointCloudFilterError::WorkLimitExceeded {
                required: candidate_relations,
                limit: limits.max_neighbor_relations,
            });
        }
        ranges.push(ExactRange {
            key,
            start: start as u32,
            end: cursor as u32,
        });
    }
    Ok((RadiusIndex::Exact { entries, ranges }, candidate_relations))
}

fn build_grid_radius_index(
    points: &[Vec3],
    radius: f64,
    limits: PointCloudFilterLimits,
) -> PointCloudFilterResult<(RadiusIndex, u64)> {
    let origin = points
        .iter()
        .fold(DVec3::splat(f64::INFINITY), |minimum, point| {
            minimum.min(point.as_dvec3())
        });
    let mut entries = reserved_vec(points.len())?;
    let mut keys_by_source = reserved_vec(points.len())?;
    keys_by_source.resize(points.len(), GridKey([0; 3]));
    for (index, &point) in points.iter().enumerate() {
        let key = voxel_key(point, origin, radius, index)?;
        keys_by_source[index] = key;
        entries.push(GridEntry {
            key,
            index: index as u32,
        });
    }
    entries.sort_unstable_by(|left, right| {
        left.key
            .cmp(&right.key)
            .then_with(|| left.index.cmp(&right.index))
    });
    let mut ranges = reserved_vec(points.len())?;
    let mut cursor = 0;
    while cursor < entries.len() {
        let start = cursor;
        let key = entries[start].key;
        while cursor < entries.len() && entries[cursor].key == key {
            cursor += 1;
        }
        ranges.push(GridRange {
            key,
            start: start as u32,
            end: cursor as u32,
        });
    }
    let mut candidate_relations = 0_u64;
    for range in &ranges {
        let source_count = u64::from(range.end - range.start);
        for_each_neighbor_key(range.key, |neighbor_key| {
            if let Ok(neighbor_index) =
                ranges.binary_search_by_key(&neighbor_key, |candidate| candidate.key)
            {
                let neighbor = ranges[neighbor_index];
                let neighbor_count = u64::from(neighbor.end - neighbor.start);
                candidate_relations =
                    candidate_relations.saturating_add(source_count.saturating_mul(neighbor_count));
            }
        });
        if candidate_relations > limits.max_neighbor_relations {
            return Err(PointCloudFilterError::WorkLimitExceeded {
                required: candidate_relations,
                limit: limits.max_neighbor_relations,
            });
        }
    }
    if candidate_relations == u64::MAX {
        return Err(PointCloudFilterError::CapacityOverflow);
    }
    Ok((
        RadiusIndex::Grid {
            entries,
            ranges,
            keys_by_source,
        },
        candidate_relations,
    ))
}

fn for_each_neighbor_key(key: GridKey, mut visit: impl FnMut(GridKey)) {
    for x in -1_i64..=1 {
        for y in -1_i64..=1 {
            for z in -1_i64..=1 {
                if let (Some(x), Some(y), Some(z)) = (
                    key.0[0].checked_add(x),
                    key.0[1].checked_add(y),
                    key.0[2].checked_add(z),
                ) {
                    visit(GridKey([x, y, z]));
                }
            }
        }
    }
}

fn populate_voxel_entries(
    points: &[Vec3],
    origin: DVec3,
    voxel_size: f64,
    entries: &mut Vec<GridEntry>,
) -> PointCloudFilterResult<()> {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: the runtime guard establishes the required CPU feature.
        return unsafe { populate_voxel_entries_avx2(points, origin, voxel_size, entries) };
    }
    for (index, &point) in points.iter().enumerate() {
        entries.push(GridEntry {
            key: voxel_key(point, origin, voxel_size, index)?,
            index: index as u32,
        });
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn populate_voxel_entries_avx2(
    points: &[Vec3],
    origin: DVec3,
    voxel_size: f64,
    entries: &mut Vec<GridEntry>,
) -> PointCloudFilterResult<()> {
    use std::arch::x86_64::*;
    let offset = _mm256_setr_pd(origin.x, origin.y, origin.z, 0.0);
    let width = _mm256_set1_pd(voxel_size);
    let min = _mm256_set1_pd(f64::from(i32::MIN));
    let max = _mm256_set1_pd(f64::from(i32::MAX));
    for (index, &point) in points.iter().enumerate() {
        let coordinates = _mm256_cvtps_pd(_mm_setr_ps(point.x, point.y, point.z, 0.0));
        let cells = _mm256_floor_pd(_mm256_div_pd(_mm256_sub_pd(coordinates, offset), width));
        let within = _mm256_and_pd(
            _mm256_cmp_pd::<_CMP_GE_OQ>(cells, min),
            _mm256_cmp_pd::<_CMP_LE_OQ>(cells, max),
        );
        let key = if _mm256_movemask_pd(within) == 0b1111 {
            let narrow = _mm256_cvttpd_epi32(cells);
            let wide = _mm256_cvtepi32_epi64(narrow);
            // SAFETY: all four i64 lanes are initialized by sign extension.
            let [x, y, z, _]: [i64; 4] = unsafe { std::mem::transmute(wide) };
            GridKey([x, y, z])
        } else {
            voxel_key(point, origin, voxel_size, index)?
        };
        entries.push(GridEntry { key, index: index as u32 });
    }
    Ok(())
}

fn voxel_key(
    point: Vec3,
    origin: DVec3,
    voxel_size: f64,
    index: usize,
) -> PointCloudFilterResult<GridKey> {
    let coordinate = (point.as_dvec3() - origin) / voxel_size;
    let mut key = [0_i64; 3];
    for axis in 0..3 {
        let value = coordinate[axis].floor();
        if !value.is_finite() || value.abs() > MAX_EXACT_F64_INTEGER {
            return Err(PointCloudFilterError::VoxelCoordinateOverflow { index, axis });
        }
        key[axis] = value as i64;
    }
    Ok(GridKey(key))
}

/// The CPU voxel cell of one sample (shared with the GPU download).
pub(crate) fn voxel_cell(
    point: Vec3,
    origin: DVec3,
    voxel_size: f64,
    index: usize,
) -> PointCloudFilterResult<[i64; 3]> {
    Ok(voxel_key(point, origin, voxel_size, index)?.0)
}

fn exact_key(point: Vec3) -> ExactKey {
    ExactKey([point.x.to_bits(), point.y.to_bits(), point.z.to_bits()])
}

fn normal_key(normal: Vec3) -> [u32; 3] {
    [normal.x.to_bits(), normal.y.to_bits(), normal.z.to_bits()]
}

fn exact_group_relation_bound(entries: &[ExactEntry]) -> PointCloudFilterResult<u64> {
    let mut cursor = 0;
    let mut total = 0_u64;
    while cursor < entries.len() {
        let start = cursor;
        let key = entries[start].key;
        while cursor < entries.len() && entries[cursor].key == key {
            cursor += 1;
        }
        let count = (cursor - start) as u64;
        total = total
            .checked_add(
                count
                    .checked_mul(count)
                    .ok_or(PointCloudFilterError::CapacityOverflow)?,
            )
            .ok_or(PointCloudFilterError::CapacityOverflow)?;
    }
    Ok(total)
}

/// The position and representative source of one occupied voxel whose
/// `members` (ascending sources) are summed in this order.
pub(crate) fn voxel_representative(
    points: &[Vec3],
    members: impl Iterator<Item = u32> + Clone,
    policy: VoxelRepresentativePolicy,
) -> (Vec3, Option<u32>) {
    if policy == VoxelRepresentativePolicy::FirstSource {
        let source = members.clone().next().expect("occupied voxel");
        return (points[source as usize], Some(source));
    }
    let centroid = centroid(points, members.clone());
    if policy == VoxelRepresentativePolicy::Centroid {
        return (centroid.as_vec3(), None);
    }
    let source = members
        .min_by(|&left, &right| {
            let left_distance = (points[left as usize].as_dvec3() - centroid).length_squared();
            let right_distance = (points[right as usize].as_dvec3() - centroid).length_squared();
            left_distance
                .total_cmp(&right_distance)
                .then_with(|| left.cmp(&right))
        })
        .expect("occupied voxel");
    (points[source as usize], Some(source))
}

fn centroid(points: &[Vec3], sources: impl Iterator<Item = u32>) -> DVec3 {
    let mut x = CompensatedSum::default();
    let mut y = CompensatedSum::default();
    let mut z = CompensatedSum::default();
    let mut count = 0_u64;
    for source in sources {
        let point = points[source as usize];
        x.add(f64::from(point.x));
        y.add(f64::from(point.y));
        z.add(f64::from(point.z));
        count += 1;
    }
    DVec3::new(x.total(), y.total(), z.total()) / count as f64
}

#[derive(Clone, Copy, Debug, Default)]
struct CompensatedSum {
    sum: f64,
    compensation: f64,
}

impl CompensatedSum {
    fn add(&mut self, value: f64) {
        let combined = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.compensation += (self.sum - combined) + value;
        } else {
            self.compensation += (value - combined) + self.sum;
        }
        self.sum = combined;
    }

    fn total(self) -> f64 {
        self.sum + self.compensation
    }
}

fn validate_points(points: &[Vec3], limits: PointCloudFilterLimits) -> PointCloudFilterResult<()> {
    validate_count(points.len(), limits)?;
    if let Some((index, _)) = points
        .iter()
        .enumerate()
        .find(|(_, point)| !point.is_finite())
    {
        return Err(PointCloudFilterError::NonFinitePoint { index });
    }
    Ok(())
}

pub(crate) fn validate_count(
    count: usize,
    limits: PointCloudFilterLimits,
) -> PointCloudFilterResult<()> {
    let limit = limits.max_points.min(u32::MAX as usize);
    if count > limit {
        return Err(PointCloudFilterError::TooManyPoints { count, limit });
    }
    Ok(())
}

pub(crate) fn validate_normals(
    point_count: usize,
    normals: Option<&[Vec3]>,
    policy: DuplicateNormalPolicy,
) -> PointCloudFilterResult<()> {
    let requires_normals = !matches!(policy, DuplicateNormalPolicy::Ignore);
    if requires_normals && normals.is_none() {
        return Err(PointCloudFilterError::NormalCountMismatch {
            expected: point_count,
            actual: 0,
        });
    }
    if let Some(normals) = normals {
        if normals.len() != point_count {
            return Err(PointCloudFilterError::NormalCountMismatch {
                expected: point_count,
                actual: normals.len(),
            });
        }
        for (index, normal) in normals.iter().enumerate() {
            if !normal.is_finite() {
                return Err(PointCloudFilterError::NonFiniteNormal { index });
            }
            if requires_normals && robust_normalize(*normal).is_none() {
                return Err(PointCloudFilterError::ZeroNormal { index });
            }
        }
    }
    if let DuplicateNormalPolicy::WithinAngle { maximum_radians } = policy
        && (!maximum_radians.is_finite()
            || !(0.0..=std::f64::consts::PI).contains(&maximum_radians))
    {
        return Err(PointCloudFilterError::InvalidNormalAngle);
    }
    Ok(())
}

/// Scales before taking a norm so both subnormal f32 directions and maximum
/// finite f32 components normalize without f32 underflow or overflow.
pub(crate) fn robust_normalize(normal: Vec3) -> Option<DVec3> {
    let value = normal.as_dvec3();
    let scale = value.abs().max_element();
    if scale == 0.0 {
        return None;
    }
    let scaled = value / scale;
    Some(scaled / scaled.length())
}

fn within_inclusive_angle(left: DVec3, right: DVec3, maximum_radians: f64) -> bool {
    // `cos(FRAC_PI_2)` is slightly positive, so a cosine half-space test
    // rejects exact orthogonal vectors at an inclusive pi/2 threshold. atan2
    // expresses the public angle directly and stays conditioned near 0 and pi.
    let sine = left.cross(right).length().clamp(0.0, 1.0);
    let cosine = left.dot(right).clamp(-1.0, 1.0);
    sine.atan2(cosine) <= maximum_radians
}

pub(crate) fn check_work(
    required: u64,
    limits: PointCloudFilterLimits,
) -> PointCloudFilterResult<()> {
    if required > limits.max_neighbor_relations {
        return Err(PointCloudFilterError::WorkLimitExceeded {
            required,
            limit: limits.max_neighbor_relations,
        });
    }
    Ok(())
}

pub(crate) fn check_workspace(
    required: usize,
    limits: PointCloudFilterLimits,
) -> PointCloudFilterResult<()> {
    if required > limits.max_workspace_bytes {
        return Err(PointCloudFilterError::AllocationLimitExceeded {
            required,
            limit: limits.max_workspace_bytes,
        });
    }
    Ok(())
}

fn workspace_bytes<T>(count: usize) -> PointCloudFilterResult<usize> {
    count
        .checked_mul(size_of::<T>())
        .ok_or(PointCloudFilterError::CapacityOverflow)
}

fn reserved_vec<T>(capacity: usize) -> PointCloudFilterResult<Vec<T>> {
    let mut output = Vec::new();
    output
        .try_reserve_exact(capacity)
        .map_err(|_| PointCloudFilterError::AllocationFailed)?;
    Ok(output)
}
