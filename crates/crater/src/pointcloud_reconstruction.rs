//! Deterministic reconstruction of an indexed triangle mesh from oriented points.
//!
//! This module consumes positions and caller-supplied normal directions. It does
//! not infer source connectivity, watertightness, winding, or manifoldness. Exact
//! duplicate positions follow an explicit policy and every retained or merged
//! sample keeps exhaustive source-index provenance.
//!
//! **This is an approximating reconstruction, not an exact one.** The output
//! is a fitted surface: it does not interpolate the input points, and its
//! accuracy depends on the grid resolution, the support radius and the
//! normals. It must not be described as exact.
//!
//! The implicit function is a distance-weighted average of local tangent-plane
//! distances, evaluated in `f64` through one reusable deterministic k-d tree.
//! A fixed six-tetrahedra decomposition extracts the configured isovalue. This
//! avoids ambiguous marching-cubes face cases, but is still a finite rectilinear
//! sampling approximation: features below a cell, limited support radii, and
//! inconsistent normals can create boundaries, extra sheets, or non-manifold
//! output. [`TopologyReport`] is therefore measured from the final mesh and is
//! never treated as a certificate.
//!
//! The extraction's combinatorial decisions are exact and take no geometry
//! from rounded coordinates. Each grid sample is classified once (`field <
//! iso`), so neighbouring tetrahedra agree on every crossing edge. A
//! tetrahedron's crossing polygon follows the tetrahedron's own edge cycle
//! (for two inside corners `p, q` and two outside corners `r, s`:
//! `pr, ps, qs, qr`), never an angular sort of rounded points. Its winding
//! is decided once per polygon, in exact integer arithmetic on the
//! tetrahedron's lattice coordinates (crossings at edge midpoints, welded
//! crossings at their grid sample), so that its normal points from the inside
//! corners to the outside corners. Within one tetrahedron every fan triangle
//! follows that one cycle, and the cycle's edges lie on tetrahedron faces, so
//! triangles of neighbouring tetrahedra share each crossing edge in opposite
//! directions. Only vertex positions (the interpolated crossings, rounded to
//! `f32`) are approximate.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::mem::size_of;

use glam::{DVec3, Vec3};
use smallvec::SmallVec;
use thiserror::Error;

use crate::{Mesh, TopologyReport};

const NO_NODE: u32 = u32::MAX;
const TETRAHEDRA: [[usize; 4]; 6] = [
    [0, 1, 3, 7],
    [0, 3, 2, 7],
    [0, 2, 6, 7],
    [0, 6, 4, 7],
    [0, 4, 5, 7],
    [0, 5, 1, 7],
];
const TETRA_EDGES: [[usize; 2]; 6] = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]];

/// One explicitly oriented input sample. Normals are normalized robustly in
/// `f64` during preparation; their original magnitudes have no weighting role.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrientedPoint {
    pub position: Vec3,
    pub normal: Vec3,
}

impl OrientedPoint {
    pub const fn new(position: Vec3, normal: Vec3) -> Self {
        Self { position, normal }
    }
}

/// Policy for positions equal by finite IEEE value (`-0.0` equals `+0.0`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExactDuplicatePolicy {
    /// Each input remains an independent contributor. Equal-distance ties are
    /// resolved by the lowest source index.
    Retain,
    /// One contributor is formed per position. Its unit normal is the robustly
    /// normalized source-order sum, and provenance retains every source index.
    #[default]
    Consolidate,
    /// Reject the first exact duplicate pair.
    Reject,
}

/// Explicit ceilings for reconstruction-owned logical vector/hash payloads and
/// spatial work. Allocator bookkeeping, spare allocator capacity, `Mesh`
/// wrapper allocation, topology-auditor internals, and the final `Mesh` content
/// hash are not included in `max_workspace_bytes`. Every allocation performed
/// directly by this module is nevertheless requested through a fallible reserve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PointCloudReconstructionLimits {
    pub max_input_points: usize,
    pub max_grid_samples: usize,
    pub max_grid_cells: usize,
    pub max_output_vertices: usize,
    pub max_output_triangles: usize,
    /// Source memberships stored in prepared-sample lists, output-vertex
    /// weights, and output-triangle unions. The fixed source-to-prepared array
    /// is governed by `max_input_points` and the workspace limit instead.
    pub max_provenance_entries: usize,
    /// K-d-tree node visits across field evaluation, fidelity evaluation, and
    /// output-vertex provenance queries.
    pub max_neighbor_visits: u64,
    /// Conservative module-owned vector/hash payload limit.
    pub max_workspace_bytes: usize,
}

impl Default for PointCloudReconstructionLimits {
    fn default() -> Self {
        Self {
            max_input_points: u32::MAX as usize,
            max_grid_samples: 256 * 256 * 256,
            max_grid_cells: 255 * 255 * 255,
            max_output_vertices: 20_000_000,
            max_output_triangles: 20_000_000,
            max_provenance_entries: 200_000_000,
            max_neighbor_visits: 2_000_000_000,
            #[cfg(target_arch = "wasm32")]
            max_workspace_bytes: 384 * 1024 * 1024,
            #[cfg(not(target_arch = "wasm32"))]
            max_workspace_bytes: 2 * 1024 * 1024 * 1024,
        }
    }
}

/// Field and grid controls. All three dimensions count samples, not cells.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointCloudReconstructionOptions {
    pub resolution: [u32; 3],
    pub neighbor_count: usize,
    /// Optional inclusive support cutoff. `None` uses the nearest configured
    /// contributors everywhere. An empty finite-radius support is classified
    /// as positive exterior and can itself introduce a cutoff surface.
    pub support_radius: Option<f64>,
    /// Gaussian falloff length. Weights are evaluated relative to the nearest
    /// selected sample, avoiding needless exponential underflow.
    pub falloff: f64,
    pub iso_value: f64,
    /// Padding on every bounds side, measured in cells of the longest source
    /// extent. Fractional values are allowed.
    pub padding_cells: f64,
    /// Characteristic extent used only when every source position coincides.
    pub degenerate_scale: f64,
    pub duplicate_policy: ExactDuplicatePolicy,
    pub limits: PointCloudReconstructionLimits,
}

impl Default for PointCloudReconstructionOptions {
    fn default() -> Self {
        Self {
            resolution: [64; 3],
            neighbor_count: 12,
            support_radius: None,
            falloff: 0.15,
            iso_value: 0.0,
            padding_cells: 2.5,
            degenerate_scale: 1.0,
            duplicate_policy: ExactDuplicatePolicy::Consolidate,
            limits: PointCloudReconstructionLimits::default(),
        }
    }
}

/// Preparation or reconstruction failure. Every malformed input and arithmetic
/// or configured resource boundary is reported before an unchecked conversion.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum PointCloudReconstructionError {
    #[error("oriented point cloud contains no samples")]
    EmptyInput,
    #[error("point-cloud sample {index} contains a non-finite position")]
    NonFinitePoint { index: usize },
    #[error("point-cloud normal {index} contains a non-finite coordinate")]
    NonFiniteNormal { index: usize },
    #[error("point-cloud normal {index} has zero length")]
    ZeroNormal { index: usize },
    #[error("samples {first} and {duplicate} have the same exact position")]
    DuplicatePosition { first: usize, duplicate: usize },
    #[error("the consolidated normal at the position first used by sample {first} cancels to zero")]
    DuplicateNormalCancellation { first: usize },
    #[error("input contains {count} samples, exceeding the configured limit {limit}")]
    InputLimitExceeded { count: usize, limit: usize },
    #[error("each grid resolution must be at least 2")]
    InvalidResolution,
    #[error("neighbor count must be greater than zero")]
    InvalidNeighborCount,
    #[error("support radius must be finite and strictly positive")]
    InvalidSupportRadius,
    #[error("falloff must be finite and strictly positive")]
    InvalidFalloff,
    #[error("isovalue must be finite")]
    InvalidIsoValue,
    #[error("padding must be finite and non-negative")]
    InvalidPadding,
    #[error("degenerate scale must be finite and strictly positive")]
    InvalidDegenerateScale,
    #[error("prepared duplicate policy {prepared:?} does not match requested policy {requested:?}")]
    PreparedPolicyMismatch {
        prepared: ExactDuplicatePolicy,
        requested: ExactDuplicatePolicy,
    },
    #[error("{resource} requires {required} entries, exceeding the configured limit {limit}")]
    CountLimitExceeded {
        resource: &'static str,
        required: usize,
        limit: usize,
    },
    #[error("neighbor work exceeded the configured limit {limit} after {consumed} node visits")]
    WorkLimitExceeded { consumed: u64, limit: u64 },
    #[error(
        "workspace requires at least {required} bytes, exceeding the configured limit {limit} bytes"
    )]
    WorkspaceLimitExceeded { required: usize, limit: usize },
    #[error("an integer capacity calculation overflowed")]
    CapacityOverflow,
    #[error("a reconstruction allocation could not be satisfied")]
    AllocationFailed,
    #[error("grid bounds overflowed the finite f64 range")]
    BoundsOverflow,
    #[error("implicit-field arithmetic overflowed the finite f64 range")]
    FieldArithmeticOverflow,
    #[error("surface extraction produced no triangles at the requested isovalue")]
    NoSurface,
    #[error("surface extraction produced a coordinate outside finite f32 range")]
    OutputCoordinateOverflow,
    #[error("mesh construction failed after checked extraction: {message}")]
    MeshConstruction { message: &'static str },
}

pub type PointCloudReconstructionResult<T> = Result<T, PointCloudReconstructionError>;

/// Exact source membership of one prepared contributor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedSampleProvenance {
    pub prepared_index: u32,
    pub representative_source: u32,
    pub source_indices: Vec<u32>,
}

/// Normalized contribution of one original source to one output vertex. Entries
/// are ascending by source index and weights sum to one within rounding error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReconstructionSourceWeight {
    pub source_index: u32,
    pub weight: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ReconstructionVertexProvenance {
    pub output_vertex: u32,
    pub source_weights: Vec<ReconstructionSourceWeight>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReconstructionTriangleProvenance {
    pub output_triangle: u32,
    /// Sorted union of the three vertex source sets. This describes implicit
    /// support only; it is not source-face or source-connectivity provenance.
    pub source_indices: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PointCloudReconstructionProvenance {
    pub prepared_samples: Vec<PreparedSampleProvenance>,
    pub source_to_prepared: Vec<u32>,
    pub vertices: Vec<ReconstructionVertexProvenance>,
    pub triangles: Vec<ReconstructionTriangleProvenance>,
}

/// Residuals against the same implicit field used for extraction. They are not
/// Hausdorff distances and make no assumption about source topology.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImplicitFidelityReport {
    pub source_root_mean_square_residual: f64,
    pub source_maximum_absolute_residual: f64,
    pub output_root_mean_square_residual: f64,
    pub output_maximum_absolute_residual: f64,
    pub source_samples_without_radius_support: usize,
    pub output_vertices_without_radius_support: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PointCloudReconstructionReport {
    pub input_sample_count: usize,
    pub prepared_sample_count: usize,
    pub duplicate_sample_count: usize,
    pub duplicate_group_count: usize,
    pub grid_samples: usize,
    pub grid_cells: usize,
    pub grid_bounds: [[f64; 3]; 2],
    pub grid_step: [f64; 3],
    pub used_degenerate_scale: bool,
    pub neighbor_visits: u64,
    pub field_minimum: f64,
    pub field_maximum: f64,
    pub fidelity: ImplicitFidelityReport,
    /// Directed source-to-support relations with opposing normal directions,
    /// counted during source fidelity evaluation. No automatic flipping occurs.
    pub opposed_normal_relations: u64,
    pub extraction: &'static str,
}

#[derive(Clone, Debug)]
pub struct PointCloudReconstruction {
    pub mesh: Mesh,
    pub topology: TopologyReport,
    pub report: PointCloudReconstructionReport,
    pub provenance: PointCloudReconstructionProvenance,
}

/// Reusable validated samples and deterministic balanced spatial index.
#[derive(Clone, Debug)]
pub struct PreparedOrientedPointCloud {
    // Keep fallibly reserved vectors instead of `into_boxed_slice`: shrinking a
    // boxed slice is permitted to allocate through an infallible path.
    input: Vec<OrientedPoint>,
    source_normals: Vec<DVec3>,
    samples: Vec<PreparedSample>,
    nodes: KdTree,
    provenance: Vec<PreparedSampleProvenance>,
    source_to_prepared: Vec<u32>,
    duplicate_policy: ExactDuplicatePolicy,
    duplicate_sample_count: usize,
    duplicate_group_count: usize,
    bounds_min: DVec3,
    bounds_max: DVec3,
}

#[derive(Clone, Copy, Debug)]
struct PreparedSample {
    position: DVec3,
    normal: DVec3,
    representative_source: u32,
}

// Preorder storage makes both children implicit. The four original u32-sized
// slots can hold the pivot coordinates and a point index with its split axis.
const PACKED_POINT_LIMIT: usize = 1 << 30;

#[derive(Clone, Copy)]
struct KdNode([u32; 4]);

// A compact tree occupies at most 32 KiB, or 2,048 packed pivots. Adjacent
// field queries share these pivots, while individual queries keep the scalar search.
const COMPACT_TREE_NODES: usize = 32 * 1024 / std::mem::size_of::<KdNode>();

impl KdNode {
    fn new(point: u32, axis: usize, position: DVec3, packed: bool) -> Self {
        if packed {
            // Prepared positions come directly from f32 input, including signed zero.
            let [x, y, z] = position.as_vec3().to_array().map(f32::to_bits);
            Self([point | (axis as u32) << 30, x, y, z])
        } else {
            // Very large clouds need the full original u32 range for sample indices.
            Self([point, axis as u32, 0, 0])
        }
    }

    fn point_axis(self, packed: bool) -> (u32, usize) {
        if packed {
            (self.0[0] & ((1 << 30) - 1), (self.0[0] >> 30) as usize)
        } else {
            (self.0[0], self.0[1] as usize)
        }
    }
}

#[derive(Clone, Copy)]
struct KdRange {
    first: u32,
    count: u32,
}

impl KdRange {
    fn children(self) -> [Self; 2] {
        let left = self.count / 2;
        [
            Self {
                first: self.first + 1,
                count: left,
            },
            Self {
                first: self.first + 1 + left,
                count: self.count - left - 1,
            },
        ]
    }
}

#[derive(Clone)]
struct KdTree(Vec<KdNode>);

// Keep the logical node representation in PreparedOrientedPointCloud's public Debug output.
impl std::fmt::Debug for KdTree {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        struct Entry(KdNode, KdRange, bool);
        impl std::fmt::Debug for Entry {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                let (point, axis) = self.0.point_axis(self.2);
                let [left, right] = self.1.children().map(|range| {
                    if range.count == 0 {
                        NO_NODE
                    } else {
                        range.first
                    }
                });
                formatter
                    .debug_struct("KdNode")
                    .field("point", &point)
                    .field("left", &left)
                    .field("right", &right)
                    .field("axis", &axis)
                    .finish()
            }
        }

        fn add_subtree(
            list: &mut std::fmt::DebugList<'_, '_>,
            nodes: &[KdNode],
            range: KdRange,
            packed: bool,
        ) {
            if range.count == 0 {
                return;
            }
            list.entry(&Entry(nodes[range.first as usize], range, packed));
            for child in range.children() {
                add_subtree(list, nodes, child, packed);
            }
        }

        let mut list = formatter.debug_list();
        let root = KdRange {
            first: 0,
            count: self.0.len() as u32,
        };
        add_subtree(&mut list, &self.0, root, self.0.len() <= PACKED_POINT_LIMIT);
        list.finish()
    }
}

#[derive(Clone, Copy, Debug)]
struct Grid {
    dimensions: [u32; 3],
    min: DVec3,
    max: DVec3,
    step: DVec3,
}

impl Grid {
    fn position(self, index: usize) -> DVec3 {
        let width = self.dimensions[0] as usize;
        let height = self.dimensions[1] as usize;
        let x = index % width;
        let y = (index / width) % height;
        let z = index / (width * height);
        self.min + self.step * DVec3::new(x as f64, y as f64, z as f64)
    }
}

#[derive(Clone, Copy, Debug)]
struct Candidate {
    index: u32,
    distance: f64,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index && self.distance.to_bits() == other.distance.to_bits()
    }
}

impl Eq for Candidate {}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then_with(|| self.index.cmp(&other.index))
    }
}

#[derive(Debug)]
struct WorkBudget {
    consumed: u64,
    limit: u64,
}

impl WorkBudget {
    fn visit(&mut self) -> PointCloudReconstructionResult<()> {
        self.consumed = self
            .consumed
            .checked_add(1)
            .ok_or(PointCloudReconstructionError::CapacityOverflow)?;
        if self.consumed > self.limit {
            return Err(PointCloudReconstructionError::WorkLimitExceeded {
                consumed: self.consumed,
                limit: self.limit,
            });
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct FieldSample {
    value: f64,
    candidates: Vec<Candidate>,
    weights: Vec<f64>,
    unsupported: bool,
}

type SurfaceBuffers = (Vec<[f32; 3]>, Vec<[u32; 3]>);

/// Evaluate the small oriented-cloud viewer's fitted field in f64. Return
/// one sign per lattice point and the two directed interpolations for each
/// crossing. The GPU selects ordered crossings, welds them and triangulates.
/// An exact-isovalue endpoint needs the ordinary welded-endpoint algorithm.
#[cfg(target_arch = "wasm32")]
#[doc(hidden)]
pub fn preview_reconstruction_grid(
    points: &[OrientedPoint],
    size: u32,
) -> PointCloudReconstructionResult<Option<Vec<u32>>> {
    check_count("preview grid width", size as usize, 16)?;
    check_count("preview input points", points.len(), 128)?;
    let options = PointCloudReconstructionOptions {
        resolution: [size; 3],
        ..Default::default()
    };
    let cloud = PreparedOrientedPointCloud::new(points, options)?;
    let (grid, _) = cloud.make_grid(options)?;
    let n = checked_product_u32(grid.dimensions)?;
    let mut field = reserved_vec(n)?;
    let mut work = WorkBudget { consumed: 0, limit: options.limits.max_neighbor_visits };
    let mut packed = filled_vec(n * (1 + 7 * 6), 0_u32)?;
    for (index, sign) in packed[..n].iter_mut().enumerate() {
        let value = cloud.evaluate(grid.position(index), options, &mut work)?.value;
        if value == options.iso_value {
            return Ok(None);
        }
        *sign = u32::from(value < options.iso_value);
        field.push(value);
    }
    if packed[..n].iter().all(|&sign| sign == packed[0]) {
        return Err(PointCloudReconstructionError::NoSurface);
    }
    // The six tetrahedra use the seven positive-axis grid offsets. Keep
    // both endpoint orders because the final f64 interpolation can differ.
    for a in 0..n as u32 {
        let x = a % size;
        let y = a / size % size;
        let z = a / (size * size);
        for mask in 1..8_u32 {
            let dx = mask & 1;
            let dy = (mask >> 1) & 1;
            let dz = mask >> 2;
            if x + dx >= size || y + dy >= size || z + dz >= size {
                continue;
            }
            let b = a + dx + size * (dy + size * dz);
            if packed[a as usize] == packed[b as usize] {
                continue;
            }
            let base = n + 6 * (7 * a + mask - 1) as usize;
            for (offset, left, right) in [(base, a, b), (base + 3, b, a)] {
                let p = interpolate_edge(left, right, &field, grid, options.iso_value)?.as_vec3();
                if !p.is_finite() {
                    return Err(PointCloudReconstructionError::OutputCoordinateOverflow);
                }
                packed[offset..offset + 3].copy_from_slice(&p.to_array().map(f32::to_bits));
            }
        }
    }
    Ok(Some(packed))
}

/// Cold convenience path. Preparing once and calling
/// [`PreparedOrientedPointCloud::reconstruct`] is exactly equivalent.
pub fn reconstruct_oriented_point_cloud(
    points: &[OrientedPoint],
    options: PointCloudReconstructionOptions,
) -> PointCloudReconstructionResult<PointCloudReconstruction> {
    PreparedOrientedPointCloud::new(points, options)?.reconstruct(options)
}

impl PreparedOrientedPointCloud {
    pub fn new(
        points: &[OrientedPoint],
        options: PointCloudReconstructionOptions,
    ) -> PointCloudReconstructionResult<Self> {
        validate_options(options)?;
        if points.is_empty() {
            return Err(PointCloudReconstructionError::EmptyInput);
        }
        if points.len() > options.limits.max_input_points || points.len() > u32::MAX as usize {
            return Err(PointCloudReconstructionError::InputLimitExceeded {
                count: points.len(),
                limit: options.limits.max_input_points.min(u32::MAX as usize),
            });
        }
        check_count(
            "prepared provenance entries",
            points.len(),
            options.limits.max_provenance_entries,
        )?;

        let preparation_bytes = checked_sum(&[
            checked_bytes::<OrientedPoint>(points.len())?,
            checked_bytes::<DVec3>(points.len())?,
            checked_bytes::<PreparedSample>(points.len())?,
            checked_bytes::<KdNode>(points.len())?,
            checked_bytes::<PreparedSampleProvenance>(points.len())?,
            // Sorted sources, first-group offsets, source-to-prepared, nested
            // provenance indices, and the mutable k-d-tree permutation.
            checked_bytes::<u32>(
                points
                    .len()
                    .checked_mul(5)
                    .ok_or(PointCloudReconstructionError::CapacityOverflow)?,
            )?,
        ])?;
        check_workspace(preparation_bytes, options.limits)?;

        let mut input = reserved_vec(points.len())?;
        input.extend_from_slice(points);
        let mut normalized = reserved_vec(points.len())?;
        for (index, point) in points.iter().enumerate() {
            if !point.position.is_finite() {
                return Err(PointCloudReconstructionError::NonFinitePoint { index });
            }
            if !point.normal.is_finite() {
                return Err(PointCloudReconstructionError::NonFiniteNormal { index });
            }
            normalized.push(
                robust_normalize(point.normal.as_dvec3())
                    .ok_or(PointCloudReconstructionError::ZeroNormal { index })?,
            );
        }

        // Sorting an already fallibly reserved source permutation provides
        // allocation-free grouping. Within one position, source indices stay
        // ascending so "first duplicate" means first encountered by the caller.
        let mut sorted_sources = reserved_vec(points.len())?;
        sorted_sources.extend((0..points.len()).map(|index| index as u32));
        sorted_sources.sort_unstable_by(|&left, &right| {
            position_key(points[left as usize].position)
                .cmp(&position_key(points[right as usize].position))
                .then_with(|| left.cmp(&right))
        });
        let mut group_start_by_first = filled_vec(points.len(), u32::MAX)?;
        let mut duplicate_group_count = 0_usize;
        let mut duplicate_sample_count = 0_usize;
        let mut first_duplicate = None::<(u32, u32)>;
        let mut group_start = 0_usize;
        while group_start < sorted_sources.len() {
            let key = position_key(points[sorted_sources[group_start] as usize].position);
            let mut group_end = group_start + 1;
            while group_end < sorted_sources.len()
                && position_key(points[sorted_sources[group_end] as usize].position) == key
            {
                group_end += 1;
            }
            let first = sorted_sources[group_start];
            group_start_by_first[first as usize] = group_start as u32;
            let group_len = group_end - group_start;
            if group_len > 1 {
                duplicate_group_count += 1;
                duplicate_sample_count = duplicate_sample_count
                    .checked_add(group_len - 1)
                    .ok_or(PointCloudReconstructionError::CapacityOverflow)?;
                let duplicate = sorted_sources[group_start + 1];
                if first_duplicate.is_none_or(|(_, current)| duplicate < current) {
                    first_duplicate = Some((first, duplicate));
                }
            }
            group_start = group_end;
        }
        if options.duplicate_policy == ExactDuplicatePolicy::Reject
            && let Some((first, duplicate)) = first_duplicate
        {
            return Err(PointCloudReconstructionError::DuplicatePosition {
                first: first as usize,
                duplicate: duplicate as usize,
            });
        }

        let prepared_count = match options.duplicate_policy {
            ExactDuplicatePolicy::Retain => points.len(),
            ExactDuplicatePolicy::Consolidate | ExactDuplicatePolicy::Reject => {
                points.len() - duplicate_sample_count
            }
        };
        let mut samples = reserved_vec(prepared_count)?;
        let mut provenance = reserved_vec(prepared_count)?;
        let mut source_to_prepared = filled_vec(points.len(), u32::MAX)?;
        match options.duplicate_policy {
            ExactDuplicatePolicy::Retain => {
                for (source, point) in points.iter().enumerate() {
                    let prepared_index = samples.len() as u32;
                    samples.push(PreparedSample {
                        position: point.position.as_dvec3(),
                        normal: normalized[source],
                        representative_source: source as u32,
                    });
                    let mut source_indices = reserved_vec(1)?;
                    source_indices.push(source as u32);
                    provenance.push(PreparedSampleProvenance {
                        prepared_index,
                        representative_source: source as u32,
                        source_indices,
                    });
                    source_to_prepared[source] = prepared_index;
                }
            }
            ExactDuplicatePolicy::Consolidate | ExactDuplicatePolicy::Reject => {
                for first in 0..points.len() {
                    let start = group_start_by_first[first];
                    if start == u32::MAX {
                        continue;
                    }
                    let start = start as usize;
                    let key = position_key(points[first].position);
                    let mut end = start + 1;
                    while end < sorted_sources.len()
                        && position_key(points[sorted_sources[end] as usize].position) == key
                    {
                        end += 1;
                    }
                    let sources = &sorted_sources[start..end];
                    let mut sum = DVec3::ZERO;
                    let mut correction = DVec3::ZERO;
                    for &source in sources {
                        compensated_add_vec(&mut sum, &mut correction, normalized[source as usize]);
                    }
                    let normal = robust_normalize(sum + correction).ok_or(
                        PointCloudReconstructionError::DuplicateNormalCancellation { first },
                    )?;
                    let prepared_index = samples.len() as u32;
                    samples.push(PreparedSample {
                        position: points[first].position.as_dvec3(),
                        normal,
                        representative_source: first as u32,
                    });
                    for &source in sources {
                        source_to_prepared[source as usize] = prepared_index;
                    }
                    let mut source_indices = reserved_vec(sources.len())?;
                    source_indices.extend_from_slice(sources);
                    provenance.push(PreparedSampleProvenance {
                        prepared_index,
                        representative_source: first as u32,
                        source_indices,
                    });
                }
            }
        }

        let mut indices = reserved_vec(samples.len())?;
        indices.extend(0..samples.len() as u32);
        let mut nodes = reserved_vec(samples.len())?;
        let root = build_tree(&samples, &mut indices, &mut nodes);
        debug_assert_eq!(root, 0);
        debug_assert_eq!(nodes.len(), samples.len());

        let mut bounds_min = samples[0].position;
        let mut bounds_max = samples[0].position;
        for sample in &samples[1..] {
            bounds_min = bounds_min.min(sample.position);
            bounds_max = bounds_max.max(sample.position);
        }
        Ok(Self {
            input,
            source_normals: normalized,
            samples,
            nodes: KdTree(nodes),
            provenance,
            source_to_prepared,
            duplicate_policy: options.duplicate_policy,
            duplicate_sample_count,
            duplicate_group_count,
            bounds_min,
            bounds_max,
        })
    }

    pub fn source_samples(&self) -> &[OrientedPoint] {
        &self.input
    }

    pub fn prepared_sample_provenance(&self) -> &[PreparedSampleProvenance] {
        &self.provenance
    }

    pub fn source_to_prepared(&self) -> &[u32] {
        &self.source_to_prepared
    }

    pub fn reconstruct(
        &self,
        options: PointCloudReconstructionOptions,
    ) -> PointCloudReconstructionResult<PointCloudReconstruction> {
        validate_options(options)?;
        if options.duplicate_policy != self.duplicate_policy {
            return Err(PointCloudReconstructionError::PreparedPolicyMismatch {
                prepared: self.duplicate_policy,
                requested: options.duplicate_policy,
            });
        }
        if self.input.len() > options.limits.max_input_points {
            return Err(PointCloudReconstructionError::InputLimitExceeded {
                count: self.input.len(),
                limit: options.limits.max_input_points,
            });
        }
        check_count(
            "prepared provenance entries",
            self.input.len(),
            options.limits.max_provenance_entries,
        )?;
        let (grid, used_degenerate_scale) = self.make_grid(options)?;
        let grid_samples = checked_product_u32(grid.dimensions)?;
        let grid_cells = checked_product_u32(grid.dimensions.map(|dimension| dimension - 1))?;
        check_count(
            "grid samples",
            grid_samples,
            options.limits.max_grid_samples,
        )?;
        check_count("grid cells", grid_cells, options.limits.max_grid_cells)?;
        if grid_samples > u32::MAX as usize {
            return Err(PointCloudReconstructionError::CountLimitExceeded {
                resource: "grid samples addressable by extraction",
                required: grid_samples,
                limit: u32::MAX as usize,
            });
        }
        let prepared_workspace = prepared_workspace(
            self.input.len(),
            self.samples.len(),
            self.provenance.iter().try_fold(0_usize, |count, entry| {
                count
                    .checked_add(entry.source_indices.len())
                    .ok_or(PointCloudReconstructionError::CapacityOverflow)
            })?,
        )?;
        let requested_neighbors = options.neighbor_count.min(self.samples.len());
        let resident_workspace = checked_sum(&[
            prepared_workspace,
            checked_bytes::<Candidate>(requested_neighbors)?,
            checked_bytes::<f64>(requested_neighbors)?,
        ])?;
        let field_workspace =
            checked_sum(&[resident_workspace, checked_bytes::<f64>(grid_samples)?])?;
        check_workspace(field_workspace, options.limits)?;

        let mut work = WorkBudget {
            consumed: 0,
            limit: options.limits.max_neighbor_visits,
        };
        let mut field = reserved_vec(grid_samples)?;
        let mut field_minimum = f64::INFINITY;
        let mut field_maximum = f64::NEG_INFINITY;
        let groups = field_groups(self.nodes.0.len(), grid_samples, work.limit);
        let prefix = if groups > 0 {
            field.resize(grid_samples, 0.0);
            let front = grid_samples - groups * GRID_GROUP_WORDS;
            let (values, cache) = field.split_at_mut(front);
            let root = KdRange { first: 0, count: self.nodes.0.len() as u32 };
            prepare_field_groups(&self.nodes.0, root, cache);
            for (index, value) in values.iter_mut().enumerate() {
                *value = self
                    .evaluate_hint(grid.position(index), options, &mut work, None, cache)?
                    .value;
                field_minimum = field_minimum.min(*value);
                field_maximum = field_maximum.max(*value);
            }
            field.truncate(front);
            front
        } else {
            0
        };
        let mut store = |sample: FieldSample| {
            field_minimum = field_minimum.min(sample.value);
            field_maximum = field_maximum.max(sample.value);
            field.push(sample.value);
        };
        let width = grid.dimensions[0] as usize;
        let compact_grid = cfg!(all(target_arch = "x86_64", target_pointer_width = "64"))
            && self.nodes.0.len() <= COMPACT_TREE_NODES
            && requested_neighbors <= GRID_NEIGHBORS
            && width >= GRID_LANES;
        if compact_grid {
            let mut index = 0;
            while index < grid_samples {
                // In a single row, all four queries have identical Y and Z.
                if width - index % width >= GRID_LANES {
                    let queries = std::array::from_fn(|i| grid.position(index + i));
                    if let Some(tile) = GridQuartet::try_search(&self.nodes.0, queries, options, &work) {
                        for (lane, query) in tile.lanes.iter().zip(queries) {
                            let hint = lane.valid.then_some(lane);
                            store(self.evaluate_hint(query, options, &mut work, hint, &[])?);
                        }
                        index += GRID_LANES;
                        continue;
                    }
                }
                store(self.evaluate(grid.position(index), options, &mut work)?);
                index += 1;
            }
        } else {
            for index in prefix..grid_samples {
                store(self.evaluate(grid.position(index), options, &mut work)?);
            }
        }

        let (vertices, triangles) = extract_surface(
            &field,
            grid,
            options.iso_value,
            options.limits,
            field_workspace,
        )?;
        drop(field);
        if triangles.is_empty() {
            return Err(PointCloudReconstructionError::NoSurface);
        }
        let mesh = Mesh::new(vertices, triangles).map_err(|_error| {
            PointCloudReconstructionError::MeshConstruction {
                message: "the mesh validator rejected finite, bounded indexed buffers",
            }
        })?;

        let topology_workspace = checked_sum(&[
            resident_workspace,
            checked_bytes::<[f32; 3]>(mesh.vertex_count())?,
            checked_bytes::<[u32; 3]>(mesh.triangle_count())?,
            checked_bytes::<(u64, u64)>(
                mesh.triangle_count()
                    .checked_mul(3)
                    .ok_or(PointCloudReconstructionError::CapacityOverflow)?,
            )?,
            checked_bytes::<bool>(mesh.vertex_count())?,
        ])?;
        check_workspace(topology_workspace, options.limits)?;
        let topology = mesh.topology_report();

        let (vertex_provenance, output_residuals, output_unsupported, provenance_entries) = self
            .output_provenance(
                &mesh,
                options,
                resident_workspace,
                self.input.len(),
                &mut work,
            )?;
        check_count(
            "provenance entries",
            provenance_entries,
            options.limits.max_provenance_entries,
        )?;
        let triangle_provenance = triangle_provenance(
            &mesh,
            &vertex_provenance,
            self.input.len(),
            self.samples.len(),
            options.limits,
            resident_workspace,
            provenance_entries,
        )?;

        let mut source_residuals = reserved_vec(self.input.len())?;
        let mut source_unsupported = 0;
        let mut opposed_normal_relations = 0_u64;
        for (source_index, source) in self.input.iter().enumerate() {
            let evaluated = self.evaluate(source.position.as_dvec3(), options, &mut work)?;
            source_unsupported += usize::from(evaluated.unsupported);
            source_residuals.push(evaluated.value - options.iso_value);
            let source_normal = self.source_normals[source_index];
            for candidate in evaluated.candidates {
                if self.samples[candidate.index as usize].representative_source
                    != source_index as u32
                    && source_normal.dot(self.samples[candidate.index as usize].normal) < 0.0
                {
                    opposed_normal_relations = opposed_normal_relations
                        .checked_add(1)
                        .ok_or(PointCloudReconstructionError::CapacityOverflow)?;
                }
            }
        }

        let fidelity = ImplicitFidelityReport {
            source_root_mean_square_residual: rms(&source_residuals),
            source_maximum_absolute_residual: maximum_absolute(&source_residuals),
            output_root_mean_square_residual: rms(&output_residuals),
            output_maximum_absolute_residual: maximum_absolute(&output_residuals),
            source_samples_without_radius_support: source_unsupported,
            output_vertices_without_radius_support: output_unsupported,
        };
        drop(source_residuals);
        drop(output_residuals);
        let prepared_samples = clone_prepared_provenance(&self.provenance)?;
        let mut source_to_prepared = reserved_vec(self.source_to_prepared.len())?;
        source_to_prepared.extend_from_slice(&self.source_to_prepared);
        let provenance = PointCloudReconstructionProvenance {
            prepared_samples,
            source_to_prepared,
            vertices: vertex_provenance,
            triangles: triangle_provenance,
        };
        let report = PointCloudReconstructionReport {
            input_sample_count: self.input.len(),
            prepared_sample_count: self.samples.len(),
            duplicate_sample_count: self.duplicate_sample_count,
            duplicate_group_count: self.duplicate_group_count,
            grid_samples,
            grid_cells,
            grid_bounds: [grid.min.to_array(), grid.max.to_array()],
            grid_step: grid.step.to_array(),
            used_degenerate_scale,
            neighbor_visits: work.consumed,
            field_minimum,
            field_maximum,
            fidelity,
            opposed_normal_relations,
            extraction: "fixed six-tetrahedra rectilinear isosurface; audited, not certified manifold",
        };
        Ok(PointCloudReconstruction {
            mesh,
            topology,
            report,
            provenance,
        })
    }

    fn make_grid(
        &self,
        options: PointCloudReconstructionOptions,
    ) -> PointCloudReconstructionResult<(Grid, bool)> {
        let extent = self.bounds_max - self.bounds_min;
        let longest = extent.max_element();
        let used_degenerate_scale = longest == 0.0;
        let characteristic = if used_degenerate_scale {
            options.degenerate_scale
        } else {
            longest
        };
        let longest_cells = options
            .resolution
            .into_iter()
            .max()
            .expect("fixed-size resolution")
            .saturating_sub(1) as f64;
        let cell = characteristic / longest_cells.max(1.0);
        let padding = cell * options.padding_cells;
        if !cell.is_finite() || !padding.is_finite() {
            return Err(PointCloudReconstructionError::BoundsOverflow);
        }
        let mut min = self.bounds_min - DVec3::splat(padding);
        let mut max = self.bounds_max + DVec3::splat(padding);
        for axis in 0..3 {
            if component(max - min, axis) == 0.0 {
                let axis_min = component(min, axis);
                let axis_max = component(max, axis);
                set_component(&mut min, axis, axis_min - cell * 0.5);
                set_component(&mut max, axis, axis_max + cell * 0.5);
            }
        }
        if !min.is_finite() || !max.is_finite() {
            return Err(PointCloudReconstructionError::BoundsOverflow);
        }
        let divisors = DVec3::new(
            (options.resolution[0] - 1) as f64,
            (options.resolution[1] - 1) as f64,
            (options.resolution[2] - 1) as f64,
        );
        let step = (max - min) / divisors;
        if !step.is_finite() || step.cmple(DVec3::ZERO).any() {
            return Err(PointCloudReconstructionError::BoundsOverflow);
        }
        Ok((
            Grid {
                dimensions: options.resolution,
                min,
                max,
                step,
            },
            used_degenerate_scale,
        ))
    }

    fn evaluate(
        &self,
        query: DVec3,
        options: PointCloudReconstructionOptions,
        work: &mut WorkBudget,
    ) -> PointCloudReconstructionResult<FieldSample> {
        self.evaluate_hint(query, options, work, None, &[])
    }

    fn evaluate_hint(
        &self,
        query: DVec3,
        options: PointCloudReconstructionOptions,
        work: &mut WorkBudget,
        hint: Option<&GridLane>,
        cache: &[f64],
    ) -> PointCloudReconstructionResult<FieldSample> {
        let requested = options.neighbor_count.min(self.samples.len());
        let mut heap = BinaryHeap::new();
        heap.try_reserve_exact(requested)
            .map_err(|_| PointCloudReconstructionError::AllocationFailed)?;
        let mut neighbors = NeighborHeap {
            heap,
            requested,
            cutoff: options.support_radius.unwrap_or(f64::INFINITY),
        };
        let nodes = &self.nodes.0;
        let root = KdRange {
            first: 0,
            count: nodes.len() as u32,
        };
        let from_grid = if let Some(lane) = hint {
            // Preserve the public query's heap reservation and commit visits in source order.
            for &candidate in &lane.values[..lane.len] {
                neighbors.heap.push(candidate);
            }
            work.consumed += u64::from(lane.visits);
            true
        } else { false };
        let squared = from_grid || cfg!(all(target_arch = "x86_64", target_pointer_width = "64"))
            && nodes.len() > COMPACT_TREE_NODES
            && nodes.len() <= PACKED_POINT_LIMIT
            && u64::from(root.count) <= work.limit - work.consumed
            && try_squared_neighbors(nodes, root, query, &mut neighbors, work, cache);
        if !squared && nodes.len() <= PACKED_POINT_LIMIT {
            search_knn::<true>(&self.samples, nodes, root, query, &mut neighbors, work)?;
        } else if !squared {
            search_knn::<false>(&self.samples, nodes, root, query, &mut neighbors, work)?;
        }
        let mut candidates = neighbors.heap.into_vec();
        if squared {
            for candidate in &mut candidates {
                let offset = query - self.samples[candidate.index as usize].position;
                candidate.distance = robust_length(offset, offset.abs().max_element());
            }
        }
        candidates.sort_unstable_by(|left, right| {
            left.distance
                .total_cmp(&right.distance)
                .then_with(|| left.index.cmp(&right.index))
        });
        if candidates.is_empty() {
            let exterior_scale = options
                .support_radius
                .unwrap_or(options.falloff)
                .max(options.falloff);
            let exterior_sum = options.iso_value.abs() + exterior_scale;
            let exterior = if exterior_sum.is_finite() {
                exterior_sum.max(exterior_scale)
            } else {
                f64::MAX
            };
            return Ok(FieldSample {
                value: exterior,
                candidates,
                weights: Vec::new(),
                unsupported: true,
            });
        }
        let nearest = candidates[0].distance;
        let mut weight_sum = 0.0;
        let mut weight_correction = 0.0;
        let mut weights = reserved_vec(candidates.len())?;
        for candidate in &candidates {
            // Taking the square root before division avoids `0 / 0` when a
            // valid, extremely small falloff makes `falloff * falloff`
            // underflow. Equal (including saturated infinite) distances retain
            // exact equal weights.
            let weight = if candidate.distance == nearest {
                1.0
            } else if !candidate.distance.is_finite() {
                0.0
            } else {
                let ratio = (nearest / candidate.distance).clamp(0.0, 1.0);
                let squared_factor = ((1.0 - ratio) * (1.0 + ratio)).max(0.0);
                let relative_distance =
                    candidate.distance * squared_factor.sqrt() / options.falloff;
                (-0.5 * relative_distance * relative_distance).exp()
            };
            compensated_add(&mut weight_sum, &mut weight_correction, weight);
            weights.push(weight);
        }
        let total_weight = weight_sum + weight_correction;
        if !total_weight.is_finite() || total_weight <= 0.0 {
            return Err(PointCloudReconstructionError::FieldArithmeticOverflow);
        }
        for weight in &mut weights {
            *weight /= total_weight;
        }
        let mut weighted = 0.0;
        let mut weighted_correction = 0.0;
        for (candidate, &weight) in candidates.iter().zip(&weights) {
            if weight == 0.0 {
                continue;
            }
            let sample = self.samples[candidate.index as usize];
            let plane_distance = sample.normal.dot(query - sample.position);
            if !plane_distance.is_finite() {
                return Err(PointCloudReconstructionError::FieldArithmeticOverflow);
            }
            compensated_add(
                &mut weighted,
                &mut weighted_correction,
                weight * plane_distance,
            );
        }
        let value = weighted + weighted_correction;
        if !value.is_finite() {
            return Err(PointCloudReconstructionError::FieldArithmeticOverflow);
        }
        Ok(FieldSample {
            value,
            candidates,
            weights,
            unsupported: false,
        })
    }

    fn output_provenance(
        &self,
        mesh: &Mesh,
        options: PointCloudReconstructionOptions,
        base_workspace: usize,
        initial_entries: usize,
        work: &mut WorkBudget,
    ) -> PointCloudReconstructionResult<(Vec<ReconstructionVertexProvenance>, Vec<f64>, usize, usize)>
    {
        check_provenance_workspace(
            base_workspace,
            self.input.len(),
            self.samples.len(),
            mesh,
            0,
            options.limits,
        )?;
        let mut output = reserved_vec(mesh.vertex_count())?;
        let mut residuals = reserved_vec(mesh.vertex_count())?;
        let mut unsupported = 0;
        let mut entries = initial_entries;
        for (output_vertex, vertex) in mesh.vertices().iter().enumerate() {
            let evaluated = self.evaluate(Vec3::from(*vertex).as_dvec3(), options, work)?;
            unsupported += usize::from(evaluated.unsupported);
            residuals.push(evaluated.value - options.iso_value);
            // Prepared provenance partitions the original sources, so selected
            // contributors cannot overlap. Their exact combined membership is
            // known before allocation and needs neither a map nor coalescing.
            let source_count = evaluated
                .candidates
                .iter()
                .zip(&evaluated.weights)
                .try_fold(0_usize, |count, (candidate, &prepared_weight)| {
                    if prepared_weight == 0.0 {
                        Ok(count)
                    } else {
                        count
                            .checked_add(
                                self.provenance[candidate.index as usize]
                                    .source_indices
                                    .len(),
                            )
                            .ok_or(PointCloudReconstructionError::CapacityOverflow)
                    }
                })?;
            entries = entries
                .checked_add(source_count)
                .ok_or(PointCloudReconstructionError::CapacityOverflow)?;
            check_count(
                "provenance entries",
                entries,
                options.limits.max_provenance_entries,
            )?;
            check_provenance_workspace(
                base_workspace,
                self.input.len(),
                self.samples.len(),
                mesh,
                entries,
                options.limits,
            )?;
            let mut source_weights = reserved_vec(source_count)?;
            for (candidate, &prepared_weight) in evaluated.candidates.iter().zip(&evaluated.weights)
            {
                if prepared_weight == 0.0 {
                    continue;
                }
                let sources = &self.provenance[candidate.index as usize].source_indices;
                let source_weight = prepared_weight / sources.len() as f64;
                source_weights.extend(sources.iter().map(|&source_index| {
                    ReconstructionSourceWeight {
                        source_index,
                        weight: source_weight,
                    }
                }));
            }
            source_weights.sort_unstable_by_key(|entry| entry.source_index);
            let mut weight_sum = 0.0;
            let mut weight_correction = 0.0;
            for entry in &source_weights {
                compensated_add(&mut weight_sum, &mut weight_correction, entry.weight);
            }
            let total_weight = weight_sum + weight_correction;
            if !source_weights.is_empty() && (!total_weight.is_finite() || total_weight <= 0.0) {
                return Err(PointCloudReconstructionError::FieldArithmeticOverflow);
            }
            for entry in &mut source_weights {
                entry.weight /= total_weight;
            }
            output.push(ReconstructionVertexProvenance {
                output_vertex: output_vertex as u32,
                source_weights,
            });
        }
        Ok((output, residuals, unsupported, entries))
    }
}

fn validate_options(
    options: PointCloudReconstructionOptions,
) -> PointCloudReconstructionResult<()> {
    if options
        .resolution
        .into_iter()
        .any(|dimension| dimension < 2)
    {
        return Err(PointCloudReconstructionError::InvalidResolution);
    }
    if options.neighbor_count == 0 {
        return Err(PointCloudReconstructionError::InvalidNeighborCount);
    }
    if options
        .support_radius
        .is_some_and(|radius| !radius.is_finite() || radius <= 0.0)
    {
        return Err(PointCloudReconstructionError::InvalidSupportRadius);
    }
    if !options.falloff.is_finite() || options.falloff <= 0.0 {
        return Err(PointCloudReconstructionError::InvalidFalloff);
    }
    if !options.iso_value.is_finite() {
        return Err(PointCloudReconstructionError::InvalidIsoValue);
    }
    if !options.padding_cells.is_finite() || options.padding_cells < 0.0 {
        return Err(PointCloudReconstructionError::InvalidPadding);
    }
    if !options.degenerate_scale.is_finite() || options.degenerate_scale <= 0.0 {
        return Err(PointCloudReconstructionError::InvalidDegenerateScale);
    }
    Ok(())
}

fn build_tree(samples: &[PreparedSample], indices: &mut [u32], nodes: &mut Vec<KdNode>) -> u32 {
    if indices.is_empty() {
        return NO_NODE;
    }
    let axis = widest_axis(samples, indices);
    indices.sort_unstable_by(|&left, &right| {
        component(samples[left as usize].position, axis)
            .total_cmp(&component(samples[right as usize].position, axis))
            .then_with(|| {
                samples[left as usize]
                    .representative_source
                    .cmp(&samples[right as usize].representative_source)
            })
    });
    let middle = indices.len() / 2;
    let (left_indices, tail) = indices.split_at_mut(middle);
    let (middle_index, right_indices) = tail.split_first_mut().expect("non-empty tree partition");
    let node_index = nodes.len() as u32;
    nodes.push(KdNode::new(
        *middle_index,
        axis,
        samples[*middle_index as usize].position,
        samples.len() <= PACKED_POINT_LIMIT,
    ));
    build_tree(samples, left_indices, nodes);
    build_tree(samples, right_indices, nodes);
    node_index
}

fn widest_axis(samples: &[PreparedSample], indices: &[u32]) -> usize {
    let mut min = samples[indices[0] as usize].position;
    let mut max = min;
    for &index in &indices[1..] {
        min = min.min(samples[index as usize].position);
        max = max.max(samples[index as usize].position);
    }
    let extent = max - min;
    if extent.x >= extent.y && extent.x >= extent.z {
        0
    } else if extent.y >= extent.z {
        1
    } else {
        2
    }
}

struct NeighborHeap {
    heap: BinaryHeap<Candidate>,
    requested: usize,
    // Starts at the inclusive radius, then tracks the farthest retained
    // distance. Every heap member already satisfies the radius.
    cutoff: f64,
}

// The released norm is scale * sqrt(sum((offset / scale)^2)). Its exact and
// direct-square orderings agree outside the error envelope below. One scaled
// component is exactly one. The remaining divisions, squares and sum and the
// final sqrt/rescaling contribute under 32 binary64 roundoff units to the
// squared result. Subnormal scaled terms contribute at most a few absolute
// subnormal units to a sum >= 1. The admitted squared key is normal and well
// away from overflow. Widen both sides to cover the errors in both keys.
const SQUARED_MARGIN: f64 = 128.0 * f64::EPSILON;

// Each lane owns its own membership, original visit counter and certificate.
const GRID_LANES: usize = 4;
const GRID_NEIGHBORS: usize = 16;

struct GridLane {
    values: [Candidate; GRID_NEIGHBORS],
    len: usize,
    cutoff: SquaredCutoff,
    visits: u32,
    valid: bool,
}

impl GridLane {
    fn new(square: f64) -> Self {
        Self {
            values: [Candidate { distance: 0.0, index: 0 }; GRID_NEIGHBORS],
            len: 0,
            cutoff: SquaredCutoff::new(square),
            visits: 0,
            valid: true,
        }
    }

    #[inline]
    fn consider(&mut self, index: u32, squared: f64, requested: usize) {
        match self.cutoff.admits(squared) {
            Some(false) => return,
            None => { self.valid = false; return; }
            Some(true) => {}
        }
        if squared < 1e-240 {
            self.valid = false;
            return;
        }
        let candidate = Candidate { index, distance: squared };
        if self.len < requested {
            let mut at = self.len;
            self.len += 1;
            while at > 0 {
                let parent = (at - 1) / 2;
                if candidate <= self.values[parent] { break; }
                self.values[at] = self.values[parent];
                at = parent;
            }
            self.values[at] = candidate;
        } else {
            for child in &self.values[1..self.len.min(3)] {
                if child.distance >= self.cutoff.lower {
                    self.valid = false;
                    return;
                }
            }
            let mut at = 0;
            while 2 * at + 1 < self.len {
                let mut child = 2 * at + 1;
                if child + 1 < self.len && self.values[child] < self.values[child + 1] {
                    child += 1;
                }
                if self.values[child] <= candidate { break; }
                self.values[at] = self.values[child];
                at = child;
            }
            self.values[at] = candidate;
        }
        if self.len == requested {
            self.cutoff = SquaredCutoff::new(self.values[0].distance);
        }
    }
}

struct GridQuartet {
    x: [f64; GRID_LANES],
    y: f64,
    z: f64,
    lanes: [GridLane; GRID_LANES],
    requested: usize,
}

impl GridQuartet {
    fn try_search(
        nodes: &[KdNode],
        queries: [DVec3; GRID_LANES],
        options: PointCloudReconstructionOptions,
        work: &WorkBudget,
    ) -> Option<Self> {
        let requested = options.neighbor_count.min(nodes.len());
        let radius = options.support_radius.unwrap_or(f64::INFINITY);
        let square = radius * radius;
        if requested == 0
            || requested > GRID_NEIGHBORS
            || nodes.len() > PACKED_POINT_LIMIT
            || GRID_LANES as u64 * nodes.len() as u64 > work.limit - work.consumed
            || (radius.is_finite() && !(1e-240..=1e240).contains(&square))
            || queries.iter().any(|q| q.abs().max_element() > 1e110)
        {
            return None;
        }
        let mut result = Self {
            x: queries.map(|q| q.x),
            y: queries[0].y,
            z: queries[0].z,
            lanes: std::array::from_fn(|_| GridLane::new(square)),
            requested,
        };
        result.search(nodes, KdRange { first: 0, count: nodes.len() as u32 }, (1 << GRID_LANES) - 1);
        Some(result)
    }

    fn search(&mut self, nodes: &[KdNode], range: KdRange, active: u8) {
        let node = nodes[range.first as usize];
        let (point, axis) = node.point_axis(true);
        let px = f32::from_bits(node.0[1]) as f64;
        let dy = self.y - f32::from_bits(node.0[2]) as f64;
        let dz = self.z - f32::from_bits(node.0[3]) as f64;
        let dy2 = dy * dy;
        let dz2 = dz * dz;
        let dx = self.x.map(|x| x - px);
        let delta = match axis { 0 => dx, 1 => [dy; GRID_LANES], _ => [dz; GRID_LANES] };
        let mut left_first = 0;
        let mut right_first = 0;
        for i in 0..GRID_LANES {
            let bit = 1 << i;
            if active & bit == 0 { continue; }
            let lane = &mut self.lanes[i];
            lane.visits += 1;
            lane.consider(point, (dx[i] * dx[i] + dy2) + dz2, self.requested);
            if lane.valid {
                if delta[i] <= 0.0 { left_first |= bit; } else { right_first |= bit; }
            }
        }
        if range.count == 1 { return; }
        let [left, right] = range.children();
        // Different lanes can choose different near children. Each lane must
        // finish its near subtree before testing the far side against its new cutoff.
        for (mask, near, far) in [(left_first, left, right), (right_first, right, left)] {
            if mask == 0 { continue; }
            if near.count != 0 { self.search(nodes, near, mask); }
            if far.count == 0 { continue; }
            let mut remaining = 0;
            for (i, &d) in delta.iter().enumerate() {
                let bit = 1 << i;
                let lane = &mut self.lanes[i];
                if mask & bit != 0 && lane.valid {
                    match lane.cutoff.admits(d * d) {
                        Some(true) => remaining |= bit,
                        Some(false) => {}
                        None => lane.valid = false,
                    }
                }
            }
            if remaining != 0 { self.search(nodes, far, remaining); }
        }
    }
}

struct SquaredCutoff {
    lower: f64,
    upper: f64,
}

impl SquaredCutoff {
    fn new(squared: f64) -> Self {
        Self {
            lower: squared * (1.0 - SQUARED_MARGIN),
            upper: squared * (1.0 + SQUARED_MARGIN),
        }
    }

    fn admits(&self, squared: f64) -> Option<bool> {
        if squared < self.lower {
            Some(true)
        } else if squared > self.upper {
            Some(false)
        } else {
            None
        }
    }
}

fn try_squared_neighbors(
    nodes: &[KdNode],
    root: KdRange,
    query: DVec3,
    neighbors: &mut NeighborHeap,
    work: &mut WorkBudget,
    cache: &[f64],
) -> bool {
    let radius = neighbors.cutoff;
    let square = radius * radius;
    // All packed pivot positions originated as finite f32. This bound also
    // keeps the direct square of any query-to-pivot difference finite.
    if query.abs().max_element() > 1.0e110
        || (radius.is_finite() && !(1.0e-240..=1.0e240).contains(&square))
    {
        return false;
    }
    let mut cutoff = SquaredCutoff::new(square);
    let mut visits = 0;
    let success = if cache.is_empty() {
        search_squared(nodes, root, query, neighbors, &mut cutoff, &mut visits)
    } else {
        search_field_groups(nodes, root, query, neighbors, &mut cutoff, &mut visits, cache)
    };
    if success.is_some() {
        // The caller admitted this query only when even a complete tree walk
        // fits the remaining budget. Every accepted pivot decision was exact.
        work.consumed += u64::from(visits);
        true
    } else {
        // Preserve the original reservation and replay the original charged
        // traversal when any cutoff or farthest-member decision is ambiguous.
        neighbors.heap.clear();
        false
    }
}

const GRID_GROUP_WORDS: usize = 10;
// A power-of-two-sized cloud can put 32 pivots in its leftmost group.
const GRID_GROUP_SIZE: usize = 32;

// The last words in the field reservation are temporary until the final grid samples.
// For each balanced subtree keep its coordinate bounds and fixed-routing visit counts.
fn field_groups(nodes: usize, samples: usize, budget: u64) -> usize {
    if !cfg!(all(target_arch = "x86_64", target_pointer_width = "64"))
        || !(COMPACT_TREE_NODES + 1..=PACKED_POINT_LIMIT).contains(&nodes)
        || (nodes as u64) > budget
    {
        return 0;
    }
    // There are between 15 and 32 pivots per group; all 27 visit counts fit in a byte.
    let groups = nodes.next_power_of_two() / GRID_GROUP_SIZE;
    if groups == 0 || groups * GRID_GROUP_WORDS > samples / 8 {
        0
    } else {
        groups
    }
}

fn prepare_field_groups(nodes: &[KdNode], range: KdRange, cache: &mut [f64]) {
    if cache.len() > GRID_GROUP_WORDS {
        let [left, right] = range.children();
        let (a, b) = cache.split_at_mut(cache.len() / 2);
        prepare_field_groups(nodes, left, a);
        prepare_field_groups(nodes, right, b);
        return;
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for node in &nodes[range.first as usize..][..range.count as usize] {
        for axis in 0..3 {
            let p = f32::from_bits(node.0[1 + axis]) as f64;
            lo[axis] = lo[axis].min(p);
            hi[axis] = hi[axis].max(p);
        }
    }
    cache[..3].copy_from_slice(&lo);
    cache[3..6].copy_from_slice(&hi);
    let mut counts = [0u8; 32];
    for (code, count) in counts[..27].iter_mut().enumerate() {
        let directions = [code % 3, code / 3 % 3, code / 9];
        *count = fixed_route_count(nodes, range, directions);
    }
    for (word, values) in cache[6..].iter_mut().zip(counts.chunks_exact(8)) {
        *word = f64::from_bits(u64::from_le_bytes(values.try_into().unwrap()));
    }
}

fn fixed_route_count(nodes: &[KdNode], range: KdRange, directions: [usize; 3]) -> u8 {
    if range.count <= 1 {
        return range.count as u8;
    }
    let [left, right] = range.children();
    let dir = directions[nodes[range.first as usize].point_axis(true).1];
    let mut count = 1;
    if dir != 2 {
        count += fixed_route_count(nodes, left, directions);
    }
    if dir != 1 {
        count += fixed_route_count(nodes, right, directions);
    }
    count
}

fn certified_group_count(cache: &[f64], query: DVec3, cutoff: &SquaredCutoff) -> Option<u32> {
    let lo = DVec3::from_slice(cache) - query;
    let hi = DVec3::from_slice(&cache[3..]) - query;
    let nearest = lo.max(-hi).max(DVec3::ZERO);
    if nearest.length_squared() <= cutoff.upper {
        return None;
    }
    // No point can change membership, so the cutoff remains fixed. If every
    // split on one axis visits the same children, the count is query-independent.
    let far = lo.abs().max(hi.abs());
    let mut code = 0;
    for axis in (0..3).rev() {
        let d = far[axis];
        let n = nearest[axis];
        let direction = if d * d < cutoff.lower {
            0
        } else if n * n > cutoff.upper {
            if lo[axis] > 0.0 { 1 } else { 2 }
        } else {
            return None;
        };
        code = 3 * code + direction;
    }
    Some(u32::from(
        cache[6 + code / 8].to_bits().to_le_bytes()[code % 8],
    ))
}

fn search_field_groups(
    nodes: &[KdNode],
    range: KdRange,
    query: DVec3,
    neighbors: &mut NeighborHeap,
    cutoff: &mut SquaredCutoff,
    visits: &mut u32,
    cache: &[f64],
) -> Option<()> {
    if cache.len() == GRID_GROUP_WORDS {
        if let Some(count) = certified_group_count(cache, query, cutoff) {
            *visits += count;
            return Some(());
        }
        return search_squared(nodes, range, query, neighbors, cutoff, visits);
    }
    *visits += 1;
    let node = nodes[range.first as usize];
    let offset = consider_squared(node, query, neighbors, cutoff)?;
    let delta = component(offset, node.point_axis(true).1);
    let [left, right] = range.children();
    let children = [
        (left, &cache[..cache.len() / 2]),
        (right, &cache[cache.len() / 2..]),
    ];
    let near = usize::from(delta > 0.0);
    let far = 1 - near;
    search_field_groups(
        nodes,
        children[near].0,
        query,
        neighbors,
        cutoff,
        visits,
        children[near].1,
    )?;
    if cutoff.admits(delta * delta)? {
        search_field_groups(
            nodes,
            children[far].0,
            query,
            neighbors,
            cutoff,
            visits,
            children[far].1,
        )?;
    }
    Some(())
}

fn search_squared(
    nodes: &[KdNode],
    range: KdRange,
    query: DVec3,
    neighbors: &mut NeighborHeap,
    cutoff: &mut SquaredCutoff,
    visits: &mut u32,
) -> Option<()> {
    *visits += 1;
    let node = nodes[range.first as usize];
    let offset = consider_squared(node, query, neighbors, cutoff)?;
    if range.count == 1 {
        return Some(());
    }
    let delta = component(offset, node.point_axis(true).1);
    let [left, right] = range.children();
    let (near, far) = if delta <= 0.0 { (left, right) } else { (right, left) };
    if range.count <= 3 {
        // Each nonempty child is a leaf. Its visit only updates the heap.
        if near.count > 0 {
            *visits += 1;
            consider_squared(nodes[near.first as usize], query, neighbors, cutoff)?;
        }
        if far.count > 0 && cutoff.admits(delta * delta)? {
            *visits += 1;
            consider_squared(nodes[far.first as usize], query, neighbors, cutoff)?;
        }
    } else {
        search_squared(nodes, near, query, neighbors, cutoff, visits)?;
        if cutoff.admits(delta * delta)? {
            search_squared(nodes, far, query, neighbors, cutoff, visits)?;
        }
    }
    Some(())
}

#[inline]
fn consider_squared(
    node: KdNode,
    query: DVec3,
    neighbors: &mut NeighborHeap,
    cutoff: &mut SquaredCutoff,
) -> Option<DVec3> {
    let [_, x, y, z] = node.0;
    let position = DVec3::new(
        f32::from_bits(x) as f64,
        f32::from_bits(y) as f64,
        f32::from_bits(z) as f64,
    );
    let offset = query - position;
    // The original norm is at least its largest component. A certified norm
    // comparison therefore settles candidate membership on its own.
    let squared = offset.length_squared();
    if cutoff.admits(squared)? {
        if squared < 1.0e-240 {
            return None;
        }
        let candidate = Candidate {
            index: node.point_axis(true).0,
            distance: squared,
        };
        if neighbors.heap.len() < neighbors.requested {
            neighbors.heap.push(candidate);
        } else {
            // The root must be the same unique farthest neighbor in both orders.
            let keys = neighbors.heap.as_slice();
            for child in &keys[1..keys.len().min(3)] {
                if child.distance >= cutoff.lower {
                    return None;
                }
            }
            *neighbors.heap.peek_mut()? = candidate;
        }
        if neighbors.heap.len() == neighbors.requested {
            *cutoff = SquaredCutoff::new(neighbors.heap.peek()?.distance);
        }
    }
    Some(offset)
}

fn search_knn<const PACKED: bool>(
    samples: &[PreparedSample],
    nodes: &[KdNode],
    range: KdRange,
    query: DVec3,
    neighbors: &mut NeighborHeap,
    work: &mut WorkBudget,
) -> PointCloudReconstructionResult<()> {
    work.visit()?;
    let node = nodes[range.first as usize];
    let (point, axis) = node.point_axis(PACKED);
    let position = if PACKED {
        let [_, x, y, z] = node.0;
        DVec3::new(
            f32::from_bits(x) as f64,
            f32::from_bits(y) as f64,
            f32::from_bits(z) as f64,
        )
    } else {
        samples[point as usize].position
    };
    let offset = query - position;
    let scale = offset.abs().max_element();
    // Dividing by the largest component gives at least one exact unit
    // component, so the original rounded norm is never smaller than scale.
    // Keep equality for both radius inclusion and source-index ties.
    if scale <= neighbors.cutoff {
        let distance = robust_length(offset, scale);
        if distance <= neighbors.cutoff {
            let candidate = Candidate {
                index: point,
                distance,
            };
            if neighbors.heap.len() < neighbors.requested {
                neighbors.heap.push(candidate);
            } else if candidate < *neighbors.heap.peek().unwrap() {
                *neighbors.heap.peek_mut().unwrap() = candidate;
            }
            if neighbors.heap.len() == neighbors.requested {
                neighbors.cutoff = neighbors.heap.peek().unwrap().distance;
            }
        }
    }
    if range.count > 1 {
        let delta = component(offset, axis);
        let [left, right] = range.children();
        let (near, far) = if delta <= 0.0 {
            (left, right)
        } else {
            (right, left)
        };
        if near.count > 0 {
            search_knn::<PACKED>(samples, nodes, near, query, neighbors, work)?;
        }
        if far.count > 0 && delta.abs() <= neighbors.cutoff {
            search_knn::<PACKED>(samples, nodes, far, query, neighbors, work)?;
        }
    }
    Ok(())
}

fn extract_surface(
    field: &[f64],
    grid: Grid,
    iso: f64,
    limits: PointCloudReconstructionLimits,
    base_workspace: usize,
) -> PointCloudReconstructionResult<SurfaceBuffers> {
    let mut vertices = Vec::<[f32; 3]>::new();
    let mut triangles = Vec::<[u32; 3]>::new();
    let mut edge_vertices = HashMap::<u64, u32>::new();
    let [width, height, depth] = grid.dimensions;
    for z in 0..depth - 1 {
        for y in 0..height - 1 {
            for x in 0..width - 1 {
                let ids = cube_ids(x, y, z, width, height);
                let inside = field[ids[0] as usize] < iso;
                if ids[1..]
                    .iter()
                    .all(|&id| (field[id as usize] < iso) == inside)
                {
                    continue;
                }
                for tetrahedron in TETRAHEDRA {
                    polygonize_tetrahedron(
                        tetrahedron,
                        ids,
                        field,
                        grid,
                        iso,
                        &mut edge_vertices,
                        &mut vertices,
                        &mut triangles,
                        limits,
                        base_workspace,
                    )?;
                }
            }
        }
    }
    Ok((vertices, triangles))
}

#[allow(clippy::too_many_arguments)]
fn polygonize_tetrahedron(
    tetrahedron: [usize; 4],
    cube_ids: [u32; 8],
    field: &[f64],
    grid: Grid,
    iso: f64,
    edge_vertices: &mut HashMap<u64, u32>,
    vertices: &mut Vec<[f32; 3]>,
    triangles: &mut Vec<[u32; 3]>,
    limits: PointCloudReconstructionLimits,
    base_workspace: usize,
) -> PointCloudReconstructionResult<()> {
    let ids = tetrahedron.map(|corner| cube_ids[corner]);
    let inside = ids.map(|id| field[id as usize] < iso);
    let inside_count = inside.into_iter().filter(|inside| *inside).count();
    if inside_count == 0 || inside_count == 4 {
        return Ok(());
    }
    // The crossing edges in the tetrahedron's own cycle: with one corner on
    // its side, the three edges at that corner; with two inside corners
    // `p, q` and two outside `r, s`, the quadrilateral `pr, ps, qs, qr`,
    // whose consecutive edges share a tetrahedron face.
    let mut crossings = SmallVec::<[[usize; 2]; 4]>::new();
    if inside_count == 2 {
        let mut ins = (0..4).filter(|&local| inside[local]);
        let mut outs = (0..4).filter(|&local| !inside[local]);
        let (p, q) = (ins.next().unwrap(), ins.next().unwrap());
        let (r, s) = (outs.next().unwrap(), outs.next().unwrap());
        crossings.extend([[p, r], [p, s], [q, s], [q, r]]);
    } else {
        crossings.extend(
            TETRA_EDGES
                .into_iter()
                .filter(|&[left, right]| inside[left] != inside[right]),
        );
    }
    // Lattice coordinates of the corners, doubled so edge midpoints are
    // integers.
    let lattice = tetrahedron.map(|corner| {
        [
            2 * (corner as i64 & 1),
            2 * ((corner as i64 >> 1) & 1),
            2 * ((corner as i64 >> 2) & 1),
        ]
    });
    // Polygon entries: (edge key, output vertex, doubled lattice position).
    let mut polygon = SmallVec::<[(u64, u32, [i64; 3]); 4]>::new();
    for [left, right] in crossings {
        let a = ids[left];
        let b = ids[right];
        // An exact-isovalue grid endpoint is shared by every incident edge.
        // Key it as `(id, id)` so those crossings weld to one indexed vertex
        // instead of producing coincident, disconnected copies per edge.
        let (key, place) = if field[a as usize] == iso {
            (edge_key(a, a), lattice[left])
        } else if field[b as usize] == iso {
            (edge_key(b, b), lattice[right])
        } else {
            (
                edge_key(a, b),
                std::array::from_fn(|k| (lattice[left][k] + lattice[right][k]) / 2),
            )
        };
        let vertex = if let Some(&existing) = edge_vertices.get(&key) {
            existing
        } else {
            check_count(
                "output vertices",
                vertices
                    .len()
                    .checked_add(1)
                    .ok_or(PointCloudReconstructionError::CapacityOverflow)?,
                limits.max_output_vertices.min(u32::MAX as usize),
            )?;
            check_extraction_workspace(
                base_workspace,
                vertices.len() + 1,
                triangles.len(),
                edge_vertices.len() + 1,
                limits,
            )?;
            let position = interpolate_edge(a, b, field, grid, iso)?;
            let as_f32 = position.as_vec3();
            if !as_f32.is_finite() {
                return Err(PointCloudReconstructionError::OutputCoordinateOverflow);
            }
            let output = vertices.len() as u32;
            vertices
                .try_reserve(1)
                .map_err(|_| PointCloudReconstructionError::AllocationFailed)?;
            vertices.push(as_f32.to_array());
            edge_vertices
                .try_reserve(1)
                .map_err(|_| PointCloudReconstructionError::AllocationFailed)?;
            edge_vertices.insert(key, output);
            output
        };
        // Welded crossings repeat only between cycle neighbours (they share
        // the welded outside corner), so dropping repeats keeps the cycle.
        if !polygon.iter().any(|entry| entry.1 == vertex) {
            polygon.push((key, vertex, place));
        }
    }
    if polygon.len() < 3 {
        return Ok(());
    }
    debug_assert!(polygon.len() == 3 || polygon.len() == 4);
    // Deterministic fan start: the lowest edge key.
    if let Some(start) = polygon
        .iter()
        .enumerate()
        .min_by_key(|(_, entry)| entry.0)
        .map(|(index, _)| index)
    {
        polygon.rotate_left(start);
    }
    // Winding: the first fan triangle's lattice normal must point from the
    // inside corners towards the outside corners (exact integers). At these
    // positions the polygon is planar and non-degenerate, so the sign is
    // never zero; the whole cycle follows it.
    let count_in = inside_count as i64;
    let count_out = 4 - count_in;
    let mut direction = [0i64; 3];
    for local in 0..4 {
        for k in 0..3 {
            direction[k] += if inside[local] {
                -count_out * lattice[local][k]
            } else {
                count_in * lattice[local][k]
            };
        }
    }
    let [p0, p1, p2] = [polygon[0].2, polygon[1].2, polygon[2].2];
    let u: [i64; 3] = std::array::from_fn(|k| p1[k] - p0[k]);
    let v: [i64; 3] = std::array::from_fn(|k| p2[k] - p0[k]);
    let normal = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    let winding: i64 = (0..3).map(|k| normal[k] * direction[k]).sum();
    debug_assert_ne!(winding, 0, "lattice crossing polygon is degenerate");
    if winding < 0 {
        polygon[1..].reverse();
    }
    for offset in 1..polygon.len() - 1 {
        let triangle = [polygon[0].1, polygon[offset].1, polygon[offset + 1].1];
        check_count(
            "output triangles",
            triangles
                .len()
                .checked_add(1)
                .ok_or(PointCloudReconstructionError::CapacityOverflow)?,
            limits.max_output_triangles.min(u32::MAX as usize),
        )?;
        check_extraction_workspace(
            base_workspace,
            vertices.len(),
            triangles.len() + 1,
            edge_vertices.len(),
            limits,
        )?;
        triangles
            .try_reserve(1)
            .map_err(|_| PointCloudReconstructionError::AllocationFailed)?;
        triangles.push(triangle);
    }
    Ok(())
}

fn interpolate_edge(
    a: u32,
    b: u32,
    field: &[f64],
    grid: Grid,
    iso: f64,
) -> PointCloudReconstructionResult<DVec3> {
    let va = field[a as usize];
    let vb = field[b as usize];
    let scale = va.abs().max(vb.abs()).max(iso.abs());
    let (scaled_a, scaled_b, scaled_iso) = if scale == 0.0 {
        (va, vb, iso)
    } else {
        (va / scale, vb / scale, iso / scale)
    };
    let denominator = scaled_b - scaled_a;
    let t = if va == iso {
        0.0
    } else if vb == iso {
        1.0
    } else if denominator == 0.0 {
        0.5
    } else {
        ((scaled_iso - scaled_a) / denominator).clamp(0.0, 1.0)
    };
    let position = grid.position(a as usize) * (1.0 - t) + grid.position(b as usize) * t;
    if !position.is_finite() {
        return Err(PointCloudReconstructionError::OutputCoordinateOverflow);
    }
    Ok(position)
}

fn triangle_provenance(
    mesh: &Mesh,
    vertices: &[ReconstructionVertexProvenance],
    source_count: usize,
    prepared_count: usize,
    limits: PointCloudReconstructionLimits,
    base_workspace: usize,
    mut entry_count: usize,
) -> PointCloudReconstructionResult<Vec<ReconstructionTriangleProvenance>> {
    check_provenance_workspace(
        base_workspace,
        source_count,
        prepared_count,
        mesh,
        entry_count,
        limits,
    )?;
    let mut output = reserved_vec(mesh.triangle_count())?;
    for (output_triangle, triangle) in mesh.triangles().iter().enumerate() {
        let triangle_source_count = triangle_source_union_count(*triangle, vertices);
        entry_count = entry_count
            .checked_add(triangle_source_count)
            .ok_or(PointCloudReconstructionError::CapacityOverflow)?;
        check_count(
            "provenance entries",
            entry_count,
            limits.max_provenance_entries,
        )?;
        check_provenance_workspace(
            base_workspace,
            source_count,
            prepared_count,
            mesh,
            entry_count,
            limits,
        )?;
        let sources = triangle_source_union(*triangle, vertices, triangle_source_count)?;
        output.push(ReconstructionTriangleProvenance {
            output_triangle: output_triangle as u32,
            source_indices: sources,
        });
    }
    Ok(output)
}

fn check_provenance_workspace(
    base: usize,
    source_count: usize,
    prepared_count: usize,
    mesh: &Mesh,
    entries: usize,
    limits: PointCloudReconstructionLimits,
) -> PointCloudReconstructionResult<()> {
    let required = checked_sum(&[
        base,
        checked_bytes::<[f32; 3]>(mesh.vertex_count())?,
        checked_bytes::<[u32; 3]>(mesh.triangle_count())?,
        // Both output record arrays are reserved to their final record counts.
        checked_bytes::<ReconstructionVertexProvenance>(mesh.vertex_count())?,
        checked_bytes::<ReconstructionTriangleProvenance>(mesh.triangle_count())?,
        // Conservatively charge every membership at the larger vertex-weight
        // record size even though prepared/triangle memberships store only u32.
        checked_bytes::<ReconstructionSourceWeight>(entries)?,
        checked_bytes::<f64>(mesh.vertex_count())?,
        checked_bytes::<f64>(source_count)?,
        // Fallible deep copy included in the returned provenance while the
        // reusable prepared object remains alive.
        checked_bytes::<PreparedSampleProvenance>(prepared_count)?,
        checked_bytes::<u32>(
            source_count
                .checked_mul(2)
                .ok_or(PointCloudReconstructionError::CapacityOverflow)?,
        )?,
    ])?;
    check_workspace(required, limits)
}

fn triangle_source_union_count(
    triangle: [u32; 3],
    vertices: &[ReconstructionVertexProvenance],
) -> usize {
    let lists = triangle.map(|vertex| vertices[vertex as usize].source_weights.as_slice());
    let mut offsets = [0_usize; 3];
    let mut count = 0_usize;
    while take_next_source(lists, &mut offsets).is_some() {
        count += 1;
    }
    count
}

fn triangle_source_union(
    triangle: [u32; 3],
    vertices: &[ReconstructionVertexProvenance],
    source_count: usize,
) -> PointCloudReconstructionResult<Vec<u32>> {
    let lists = triangle.map(|vertex| vertices[vertex as usize].source_weights.as_slice());
    let mut offsets = [0_usize; 3];
    let mut sources = reserved_vec(source_count)?;
    while let Some(source) = take_next_source(lists, &mut offsets) {
        sources.push(source);
    }
    debug_assert_eq!(sources.len(), source_count);
    Ok(sources)
}

fn take_next_source(
    lists: [&[ReconstructionSourceWeight]; 3],
    offsets: &mut [usize; 3],
) -> Option<u32> {
    let source = (0..3)
        .filter_map(|list| {
            lists[list]
                .get(offsets[list])
                .map(|entry| entry.source_index)
        })
        .min()?;
    for list in 0..3 {
        while lists[list]
            .get(offsets[list])
            .is_some_and(|entry| entry.source_index == source)
        {
            offsets[list] += 1;
        }
    }
    Some(source)
}

fn cube_ids(x: u32, y: u32, z: u32, width: u32, height: u32) -> [u32; 8] {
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

fn edge_key(a: u32, b: u32) -> u64 {
    let (min, max) = if a <= b { (a, b) } else { (b, a) };
    (u64::from(min) << 32) | u64::from(max)
}

fn check_extraction_workspace(
    base: usize,
    vertices: usize,
    triangles: usize,
    edges: usize,
    limits: PointCloudReconstructionLimits,
) -> PointCloudReconstructionResult<()> {
    let required = checked_sum(&[
        base,
        checked_bytes::<[f32; 3]>(vertices)?,
        checked_bytes::<[u32; 3]>(triangles)?,
        // Conservative key/value/hash-table control payload estimate.
        checked_bytes::<u64>(
            edges
                .checked_mul(4)
                .ok_or(PointCloudReconstructionError::CapacityOverflow)?,
        )?,
    ])?;
    check_workspace(required, limits)
}

fn checked_product_u32(values: [u32; 3]) -> PointCloudReconstructionResult<usize> {
    values.into_iter().try_fold(1_usize, |product, value| {
        product
            .checked_mul(value as usize)
            .ok_or(PointCloudReconstructionError::CapacityOverflow)
    })
}

fn prepared_workspace(
    source_count: usize,
    prepared_count: usize,
    membership_count: usize,
) -> PointCloudReconstructionResult<usize> {
    checked_sum(&[
        checked_bytes::<OrientedPoint>(source_count)?,
        checked_bytes::<DVec3>(source_count)?,
        checked_bytes::<PreparedSample>(prepared_count)?,
        checked_bytes::<KdNode>(prepared_count)?,
        checked_bytes::<PreparedSampleProvenance>(prepared_count)?,
        checked_bytes::<u32>(membership_count)?,
        checked_bytes::<u32>(source_count)?,
    ])
}

fn clone_prepared_provenance(
    source: &[PreparedSampleProvenance],
) -> PointCloudReconstructionResult<Vec<PreparedSampleProvenance>> {
    let mut output = reserved_vec(source.len())?;
    for entry in source {
        let mut source_indices = reserved_vec(entry.source_indices.len())?;
        source_indices.extend_from_slice(&entry.source_indices);
        output.push(PreparedSampleProvenance {
            prepared_index: entry.prepared_index,
            representative_source: entry.representative_source,
            source_indices,
        });
    }
    Ok(output)
}

fn checked_bytes<T>(count: usize) -> PointCloudReconstructionResult<usize> {
    count
        .checked_mul(size_of::<T>())
        .ok_or(PointCloudReconstructionError::CapacityOverflow)
}

fn checked_sum(values: &[usize]) -> PointCloudReconstructionResult<usize> {
    values.iter().try_fold(0_usize, |sum, value| {
        sum.checked_add(*value)
            .ok_or(PointCloudReconstructionError::CapacityOverflow)
    })
}

fn check_count(
    resource: &'static str,
    required: usize,
    limit: usize,
) -> PointCloudReconstructionResult<()> {
    if required > limit {
        return Err(PointCloudReconstructionError::CountLimitExceeded {
            resource,
            required,
            limit,
        });
    }
    Ok(())
}

fn check_workspace(
    required: usize,
    limits: PointCloudReconstructionLimits,
) -> PointCloudReconstructionResult<()> {
    if required > limits.max_workspace_bytes {
        return Err(PointCloudReconstructionError::WorkspaceLimitExceeded {
            required,
            limit: limits.max_workspace_bytes,
        });
    }
    Ok(())
}

fn reserved_vec<T>(capacity: usize) -> PointCloudReconstructionResult<Vec<T>> {
    let mut output = Vec::new();
    output
        .try_reserve_exact(capacity)
        .map_err(|_| PointCloudReconstructionError::AllocationFailed)?;
    Ok(output)
}

fn filled_vec<T: Clone>(length: usize, value: T) -> PointCloudReconstructionResult<Vec<T>> {
    let mut output = reserved_vec(length)?;
    output.resize(length, value);
    Ok(output)
}

fn robust_normalize(vector: DVec3) -> Option<DVec3> {
    let scale = vector.abs().max_element();
    if !scale.is_finite() || scale == 0.0 {
        return None;
    }
    let scaled = vector / scale;
    let length = scaled.length();
    (length.is_finite() && length > 0.0).then_some(scaled / length)
}

fn robust_length(vector: DVec3, scale: f64) -> f64 {
    if scale == 0.0 {
        return 0.0;
    }
    if !scale.is_finite() {
        return f64::INFINITY;
    }
    scale * (vector / scale).length()
}

fn compensated_add(sum: &mut f64, correction: &mut f64, value: f64) {
    let next = *sum + value;
    if sum.abs() >= value.abs() {
        *correction += (*sum - next) + value;
    } else {
        *correction += (value - next) + *sum;
    }
    *sum = next;
}

fn compensated_add_vec(sum: &mut DVec3, correction: &mut DVec3, value: DVec3) {
    for axis in 0..3 {
        let mut scalar_sum = component(*sum, axis);
        let mut scalar_correction = component(*correction, axis);
        compensated_add(
            &mut scalar_sum,
            &mut scalar_correction,
            component(value, axis),
        );
        set_component(sum, axis, scalar_sum);
        set_component(correction, axis, scalar_correction);
    }
}

fn component(vector: DVec3, axis: usize) -> f64 {
    vector.to_array()[axis]
}

fn set_component(vector: &mut DVec3, axis: usize, value: f64) {
    let mut values = vector.to_array();
    values[axis] = value;
    *vector = DVec3::from_array(values);
}

fn position_key(point: Vec3) -> [u32; 3] {
    point.to_array().map(|component| {
        if component == 0.0 {
            0.0_f32.to_bits()
        } else {
            component.to_bits()
        }
    })
}

fn rms(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let scale = maximum_absolute(values);
    if scale == 0.0 || !scale.is_finite() {
        return scale;
    }
    let mut sum = 0.0;
    let mut correction = 0.0;
    for &value in values {
        let scaled = value / scale;
        compensated_add(&mut sum, &mut correction, scaled * scaled);
    }
    scale * ((sum + correction) / values.len() as f64).sqrt()
}

fn maximum_absolute(values: &[f64]) -> f64 {
    values.iter().map(|value| value.abs()).fold(0.0, f64::max)
}

#[cfg(test)]
mod kd_node_tests {
    use super::*;

    #[test]
    fn bulk_grid_visits_match_the_original_search_for_each_route() {
        let samples = (0..32).map(|i| PreparedSample {
            position: DVec3::new(1.0 + (i % 4) as f64 / 16.0,
                                 1.0 + (i / 4 % 4) as f64 / 16.0,
                                 1.0 + (i / 16) as f64 / 16.0),
            normal: DVec3::Y,
            representative_source: i,
        }).collect::<Vec<_>>();
        let mut ids = (0..samples.len() as u32).collect::<Vec<_>>();
        let mut nodes = Vec::new();
        build_tree(&samples, &mut ids, &mut nodes);
        let range = KdRange { first: 0, count: nodes.len() as u32 };
        let mut group = [0.0; GRID_GROUP_WORDS];
        prepare_field_groups(&nodes, range, &mut group);
        for x in [-4.0, 0.0, 5.0] {
            for y in [-4.0, 0.0, 5.0] {
                for z in [-4.0, 0.0, 5.0] {
                    let query = DVec3::new(x, y, z);
                    let mut heap = NeighborHeap {
                        heap: BinaryHeap::with_capacity(1), requested: 1, cutoff: 1.5,
                    };
                    let mut work = WorkBudget { consumed: 0, limit: 32 };
                    search_knn::<true>(&samples, &nodes, range, query, &mut heap, &mut work).unwrap();
                    assert!(heap.heap.is_empty());
                    assert_eq!(certified_group_count(&group, query, &SquaredCutoff::new(2.25)),
                               Some(work.consumed as u32));
                }
            }
        }
        assert_eq!(certified_group_count(&group, samples[0].position, &SquaredCutoff::new(2.25)), None);
    }

    #[test]
    fn grid_row_preserves_each_lanes_membership_and_visit_count() {
        let samples = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0].map(|x| PreparedSample {
            position: DVec3::new(x, if x == 0.0 { 0.125 } else { 0.0 }, 0.0),
            normal: DVec3::Y,
            representative_source: 0,
        });
        let nodes = [3, 1, 0, 2, 5, 4, 6]
            .map(|id| KdNode::new(id, 0, samples[id as usize].position, true));
        let queries = [-1.37, 0.0, 1.13, 2.29].map(|x| DVec3::new(x, 0.125, 0.0));
        let options = PointCloudReconstructionOptions { neighbor_count: 2, ..Default::default() };
        let budget = WorkBudget { consumed: 0, limit: 28 };
        let tile = GridQuartet::try_search(&nodes, queries, options, &budget).unwrap();
        assert!(!tile.lanes[1].valid); // The query exactly at the root replays independently.
        assert!(tile.lanes.iter().any(|lane| lane.valid));
        assert!(GridQuartet::try_search(&nodes, queries, options, &WorkBudget { consumed: 1, limit: 28 }).is_none());
        for (query, lane) in queries.into_iter().zip(tile.lanes) {
            if !lane.valid { continue; }
            let mut reference = NeighborHeap {
                heap: BinaryHeap::with_capacity(2), requested: 2, cutoff: f64::INFINITY,
            };
            let mut work = WorkBudget { consumed: 0, limit: 7 };
            search_knn::<true>(&samples, &nodes, KdRange { first: 0, count: 7 }, query, &mut reference, &mut work).unwrap();
            let mut candidates = lane.values[..lane.len].to_vec();
            for value in &mut candidates {
                let delta = query - samples[value.index as usize].position;
                value.distance = robust_length(delta, delta.abs().max_element());
            }
            candidates.sort_unstable();
            assert_eq!(candidates, reference.heap.into_sorted_vec());
            assert_eq!(u64::from(lane.visits), work.consumed);
        }
    }

    #[test]
    fn both_node_encodings_preserve_pivots_and_visit_limits() {
        let samples = [-1.5_f32, -0.0, f32::from_bits(1), 2.0].map(|x| PreparedSample {
            position: DVec3::new(f64::from(x), -0.0, f64::from(f32::from_bits(3))),
            normal: DVec3::Y,
            representative_source: 0,
        });
        let encoded = |packed| {
            [2, 1, 0, 3]
                .map(|point| KdNode::new(point, 0, samples[point as usize].position, packed))
        };
        let packed = encoded(true);
        let wide = encoded(false);
        assert_eq!(size_of::<KdNode>(), 16);
        assert_eq!(std::mem::align_of::<KdNode>(), 4);
        let wide_index = KdNode::new(u32::MAX - 1, 2, DVec3::ZERO, false);
        assert_eq!(wide_index.point_axis(false), (u32::MAX - 1, 2));
        assert_eq!(packed[1].0[1], (-0.0_f32).to_bits());
        assert_eq!(packed[1].0[3], 3);

        let root = KdRange { first: 0, count: 4 };
        for query in [DVec3::ZERO, DVec3::X * 0.5, -DVec3::X * 8.0] {
            for limit in 0..=4 {
                let mut work = WorkBudget { consumed: 0, limit };
                let mut neighbors = NeighborHeap {
                    heap: BinaryHeap::with_capacity(2),
                    requested: 2,
                    cutoff: f64::INFINITY,
                };
                let result =
                    search_knn::<true>(&samples, &packed, root, query, &mut neighbors, &mut work);
                let expected = (result, work.consumed, neighbors.heap.into_sorted_vec());
                work.consumed = 0;
                neighbors.heap = BinaryHeap::with_capacity(2);
                neighbors.cutoff = f64::INFINITY;
                let result =
                    search_knn::<false>(&samples, &wide, root, query, &mut neighbors, &mut work);
                assert_eq!(
                    expected,
                    (result, work.consumed, neighbors.heap.into_sorted_vec())
                );
            }
        }
    }
}
