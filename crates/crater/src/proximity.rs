//! Deterministic mesh-to-mesh proximity and sampled surface-fidelity queries.
//!
//! [`minimum_surface_distance`] is exhaustive over the supplied triangle soups:
//! it minimizes over complete triangle domains rather than vertices or samples.
//! The accelerated and complete-pair implementations use the same f64 narrow
//! phase and deterministic `(distance, triangle_a, triangle_b)` tie break.
//! [`ProximityInstance::minimum_distance_exact`] compares candidate distances
//! in the original dyadic geometry. It rounds the selected distance, squared
//! distance and witness components independently to IEEE-754 binary64.
//!
//! Fidelity metrics are deliberately named *sampled*. They use deterministic
//! equal-area barycentric strata. Their Hausdorff interval combines the largest
//! sampled distance (a lower bound) with a 1-Lipschitz covering-radius bound.
//! The upper bound is a geometric certificate under exact arithmetic, but this
//! implementation does not use interval arithmetic and therefore reports that
//! floating-point limitation explicitly.
//!
//! None of the unsigned APIs assumes or repairs manifold topology. Degenerate,
//! duplicated, open, inconsistently oriented, and non-manifold facets all stay
//! observable. Signed solid separation is a separate, topology-gated query.
//! The CPU implementation is authoritative. No GPU path is exposed because an
//! equivalent end-to-end win (including dispatch and readback) has not been
//! demonstrated for this workload.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fmt;
use std::mem::size_of;
use std::sync::{Arc, OnceLock};

use glam::{DMat3, DVec3, Mat4};
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
use rayon::prelude::*;
use smallvec::SmallVec;

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "proximity_relative_endpoint_trial.rs"]
mod relative_endpoint_trial;

use crate::{Mesh, MeshInstance, TopologyReport};
#[path = "proximity_contact.rs"]
mod exact_contact;

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "proximity_previous_projection_trial.rs"]
mod previous_projection_trial;

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "proximity_single_axis_edge_proof.rs"]
mod single_axis_edge_proof;

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "proximity_upper_bound_trial.rs"]
mod upper_bound_trial;

#[cfg(test)]
#[path = "proximity_endpoint_division_tests.rs"]
mod endpoint_division_tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "proximity_child_bound_trial.rs"]
mod child_bound_trial;

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "proximity_child_bound_query_trial.rs"]
mod child_bound_query_trial;

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "proximity_child_bound_query_reference.rs"]
mod child_bound_query_reference;

const LEAF_TRIANGLES: usize = 8;
const NO_NODE: u32 = u32::MAX;
const SIMILARITY_TOLERANCE: f64 = 64.0 * f32::EPSILON as f64;
const PARALLEL_SAMPLE_THRESHOLD: usize = 512;
/// Source triangles per fixed fidelity work chunk (thread-count independent).
const FIDELITY_CHUNK_TRIANGLES: usize = 32;
const PARALLEL_PROXIMITY_PAIR_THRESHOLD: usize = 256;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const PARALLEL_PROXIMITY_FRONTIER_LIMIT: usize = 16;
const WINDING_INTEGER_TOLERANCE: f64 = 2.0e-6;

/// Failure modes that are specific to proximity preparation or sampling.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProximityError {
    EmptySurface,
    VertexCountOverflow {
        count: usize,
    },
    TriangleCountOverflow {
        count: usize,
    },
    NodeCountOverflow {
        count: usize,
    },
    UnsupportedTransform,
    TransformedGeometryNotFinite,
    InvalidSubdivisions,
    SampleCountOverflow,
    ResourceLimit {
        resource: &'static str,
        required: usize,
        limit: usize,
    },
    AllocationFailed {
        context: &'static str,
    },
    NonFiniteComputation,
}

impl fmt::Display for ProximityError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptySurface => write!(formatter, "surface contains no triangles"),
            Self::VertexCountOverflow { count } => write!(
                formatter,
                "surface has {count} vertices, above the complete u32 source-ID domain"
            ),
            Self::TriangleCountOverflow { count } => write!(
                formatter,
                "surface has {count} triangles, above the u32 source-ID domain"
            ),
            Self::NodeCountOverflow { count } => write!(
                formatter,
                "surface acceleration requires {count} nodes, above the u32 node-ID domain"
            ),
            Self::UnsupportedTransform => write!(
                formatter,
                "proximity instances require a finite invertible similarity transform"
            ),
            Self::TransformedGeometryNotFinite => {
                write!(formatter, "referenced transformed geometry is not finite")
            }
            Self::InvalidSubdivisions => {
                write!(formatter, "surface sampling subdivisions must be non-zero")
            }
            Self::SampleCountOverflow => write!(formatter, "surface sample count overflow"),
            Self::ResourceLimit {
                resource,
                required,
                limit,
            } => write!(
                formatter,
                "{resource} requires {required} bytes/items, above the configured limit {limit}"
            ),
            Self::AllocationFailed { context } => {
                write!(formatter, "allocation failed while preparing {context}")
            }
            Self::NonFiniteComputation => {
                write!(
                    formatter,
                    "proximity computation produced a non-finite value"
                )
            }
        }
    }
}

impl std::error::Error for ProximityError {}

pub type ProximityResult<T> = std::result::Result<T, ProximityError>;

/// Resource limits for reusable f64 acceleration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProximityBuildOptions {
    /// Maximum persistent bytes owned by the prepared f64 tree.
    pub maximum_acceleration_bytes: usize,
    /// Maximum estimated peak bytes used while building the tree.
    pub maximum_build_bytes: usize,
}

/// Exact payload-byte and node-count preflight for the current deterministic
/// median tree. Allocator metadata/alignment outside Rust element storage is
/// intentionally not included.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProximityMemoryRequirements {
    pub triangle_count: usize,
    pub node_count: usize,
    pub acceleration_bytes: usize,
    /// Peak element payload while `Vec<T>` storage is converted into shared
    /// immutable slices. The triangle array is the largest conversion copy.
    pub peak_build_bytes: usize,
}

impl Default for ProximityBuildOptions {
    fn default() -> Self {
        Self {
            maximum_acceleration_bytes: usize::try_from(4_u64 * 1024 * 1024 * 1024)
                .unwrap_or(usize::MAX),
            maximum_build_bytes: usize::try_from(8_u64 * 1024 * 1024 * 1024).unwrap_or(usize::MAX),
        }
    }
}

/// Pair enumeration strategy. `CompletePairs` is an auditable reference path,
/// not a production recommendation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ProximityBroadPhase {
    #[default]
    Bvh,
    CompletePairs,
}

/// Controls minimum-distance enumeration and the explicit contact threshold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProximityOptions {
    pub broad_phase: ProximityBroadPhase,
    /// A non-negative world-space threshold. Positive thresholds compare
    /// the surface distance in the original affine geometry before rounding.
    /// The threshold never changes witness minimization.
    pub contact_tolerance: f64,
}

impl Default for ProximityOptions {
    fn default() -> Self {
        Self {
            broad_phase: ProximityBroadPhase::Bvh,
            contact_tolerance: 0.0,
        }
    }
}

impl ProximityOptions {
    fn contact_tolerance(self) -> f64 {
        if self.contact_tolerance.is_finite() {
            self.contact_tolerance.max(0.0)
        } else {
            0.0
        }
    }
}

/// Unsigned surface relation. Triangle soups do not define an inside, so an
/// unsigned query intentionally does not call contact "penetration".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnsignedSurfaceRelation {
    Separated,
    ContactOrOverlap,
}

/// One closest source-triangle witness in world space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceWitness {
    pub triangle: u32,
    pub position: [f64; 3],
    /// Convex source-vertex weights. They are finite, non-negative up to f64
    /// roundoff, and sum to one up to f64 roundoff.
    pub barycentric: [f64; 3],
}

/// Exhaustive minimum triangle-soup distance.
///
/// `distance` is evaluated in a translation-free common local frame. At an
/// extreme scale ratio, subtracting the separately materialized world-space
/// witness positions can lose a sub-ULP separation; source barycentrics and
/// the metric distance remain authoritative in that case.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshProximity {
    pub distance: f64,
    pub squared_distance: f64,
    pub witness_a: SurfaceWitness,
    pub witness_b: SurfaceWitness,
    pub relation: UnsignedSurfaceRelation,
    pub node_pair_tests: usize,
    pub triangle_pair_tests: usize,
    pub broad_phase: ProximityBroadPhase,
}

impl MeshProximity {
    pub fn has_surface_contact(self) -> bool {
        self.relation == UnsignedSurfaceRelation::ContactOrOverlap
    }
}

/// Why a solid signed-separation interpretation was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SignedSeparationIndeterminacy {
    OperandAOpen,
    OperandBOpen,
    OperandANonManifold,
    OperandBNonManifold,
    OperandAInconsistentlyOriented,
    OperandBInconsistentlyOriented,
    OperandADegenerate,
    OperandBDegenerate,
    OperandAZeroOrientedVolume,
    OperandBZeroOrientedVolume,
    NumericalWindingAmbiguity,
}

/// Topology-qualified signed solid relation. A negative distance means one or
/// more closed components are nested, a positive distance means disjoint
/// exteriors, and zero means surface contact under the selected tolerance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SignedSolidRelation {
    ExteriorSeparated,
    NestedOrSolidOverlap,
    SurfaceContact,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SignedSeparation {
    Determinate {
        signed_distance: f64,
        relation: SignedSolidRelation,
        unsigned: MeshProximity,
    },
    Indeterminate {
        reason: SignedSeparationIndeterminacy,
        unsigned: MeshProximity,
    },
}

/// Deterministic surface-stratification controls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfaceFidelityOptions {
    /// Each source triangle is split into `n^2` equal-area barycentric strata.
    /// One centroid is evaluated per stratum.
    pub subdivisions_per_edge: u32,
    pub maximum_samples: usize,
    pub maximum_working_bytes: usize,
}

impl Default for SurfaceFidelityOptions {
    fn default() -> Self {
        Self {
            subdivisions_per_edge: 1,
            maximum_samples: 16_000_000,
            maximum_working_bytes: 2_usize * 1024 * 1024 * 1024,
        }
    }
}

/// Meaning of a directed sampled Hausdorff interval.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HausdorffCertification {
    /// The upper bound follows from a deterministic source-surface cover and
    /// the 1-Lipschitz distance function under exact arithmetic. IEEE f64
    /// roundoff is not enclosed by interval arithmetic.
    CoveringRadiusUnderExactArithmetic,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectedHausdorffBounds {
    /// Largest evaluated source-sample distance: a lower bound on directed
    /// Hausdorff distance (subject to f64 evaluation).
    pub sampled_lower_bound: f64,
    /// `sampled_lower_bound + source_covering_radius`.
    pub covering_upper_bound: f64,
    pub source_covering_radius: f64,
    pub certification: HausdorffCertification,
}

/// One-way deterministic surface-fidelity estimate from `source` to `target`.
/// Mean/RMS values are equal-area quadrature estimates, not exact integrals.
/// Duplicate positive-area source facets contribute repeatedly, matching raw
/// triangle-soup area measure. Degenerate facets still participate in sampled
/// Hausdorff bounds but have zero Chamfer weight when any positive-area facet
/// exists; an entirely degenerate source falls back to uniform sample weights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectedSurfaceFidelity {
    pub sample_count: usize,
    pub positive_area_sample_count: usize,
    pub source_surface_area: f64,
    pub sampled_chamfer_mean_distance: f64,
    pub sampled_chamfer_root_mean_square_distance: f64,
    pub hausdorff: DirectedHausdorffBounds,
}

/// Symmetric sampled fidelity. Both directions retain their separate evidence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SymmetricSurfaceFidelity {
    pub a_to_b: DirectedSurfaceFidelity,
    pub b_to_a: DirectedSurfaceFidelity,
    pub sampled_symmetric_chamfer_mean_distance: f64,
    pub sampled_symmetric_chamfer_root_mean_square_distance: f64,
    pub sampled_symmetric_hausdorff_lower_bound: f64,
    pub covering_symmetric_hausdorff_upper_bound: f64,
}

/// Reusable immutable f64 triangle tree.
#[derive(Clone, Debug)]
pub struct PreparedProximityMesh {
    mesh: Mesh,
    triangles: Arc<[Triangle64]>,
    nodes: Arc<[Node64]>,
    source_to_storage: Arc<[u32]>,
    root: u32,
    topology: Arc<OnceLock<TopologyReport>>,
    /// One deterministic vertex per connected component, in source vertex
    /// coordinates (signed-separation nesting test).
    components: Arc<OnceLock<ProximityResult<Arc<[DVec3]>>>>,
}

/// Cheap finite rigid/reflected-rigid/uniform-scale instance. Validation admits
/// the documented f32 matrix roundoff band; metric queries still evaluate the
/// actual accepted linear transform rather than replacing it with mean scale.
#[derive(Clone, Copy, Debug)]
pub struct ProximityInstance<'a> {
    prepared: &'a PreparedProximityMesh,
    transform: Affine64,
    inverse: Affine64,
    uniform_scale: f64,
}

impl PreparedProximityMesh {
    pub fn new(mesh: &Mesh) -> ProximityResult<Self> {
        Self::with_options(mesh, ProximityBuildOptions::default())
    }

    pub fn with_options(mesh: &Mesh, options: ProximityBuildOptions) -> ProximityResult<Self> {
        if mesh.triangle_count() == 0 {
            return Err(ProximityError::EmptySurface);
        }
        let triangle_count = mesh.triangle_count();
        u32::try_from(triangle_count).map_err(|_| ProximityError::TriangleCountOverflow {
            count: triangle_count,
        })?;
        let requirements = proximity_memory_requirements(triangle_count)?;
        let node_capacity = requirements.node_count;
        if requirements.acceleration_bytes > options.maximum_acceleration_bytes {
            return Err(ProximityError::ResourceLimit {
                resource: "acceleration bytes",
                required: requirements.acceleration_bytes,
                limit: options.maximum_acceleration_bytes,
            });
        }
        if requirements.peak_build_bytes > options.maximum_build_bytes {
            return Err(ProximityError::ResourceLimit {
                resource: "peak build bytes",
                required: requirements.peak_build_bytes,
                limit: options.maximum_build_bytes,
            });
        }

        let mut triangles = try_vec_with_capacity(triangle_count, "proximity triangles")?;
        for triangle in 0..triangle_count {
            let source = mesh.triangles()[triangle];
            let a = point64(mesh.vertices()[source[0] as usize]);
            let b = point64(mesh.vertices()[source[1] as usize]);
            let c = point64(mesh.vertices()[source[2] as usize]);
            triangles.push(Triangle64::new(triangle as u32, a, b, c));
        }
        let mut nodes = try_vec_with_capacity(node_capacity, "proximity nodes")?;
        let root = build_tree(&mut triangles, 0, &mut nodes)?;
        debug_assert_eq!(nodes.len(), node_capacity);
        let mut source_to_storage = try_vec_with_capacity(triangle_count, "source triangle map")?;
        source_to_storage.resize(triangle_count, 0);
        for (storage, triangle) in triangles.iter().enumerate() {
            source_to_storage[triangle.index as usize] = storage as u32;
        }
        Ok(Self {
            mesh: mesh.clone(),
            triangles: triangles.into(),
            nodes: nodes.into(),
            source_to_storage: source_to_storage.into(),
            root,
            topology: Arc::new(OnceLock::new()),
            components: Arc::new(OnceLock::new()),
        })
    }

    pub fn mesh(&self) -> &Mesh {
        &self.mesh
    }

    /// Preflights exact element payload for this implementation without
    /// allocating acceleration structures.
    pub fn memory_requirements(mesh: &Mesh) -> ProximityResult<ProximityMemoryRequirements> {
        if mesh.triangle_count() == 0 {
            return Err(ProximityError::EmptySurface);
        }
        let triangle_count = mesh.triangle_count();
        u32::try_from(triangle_count).map_err(|_| ProximityError::TriangleCountOverflow {
            count: triangle_count,
        })?;
        proximity_memory_requirements(triangle_count)
    }

    pub fn topology(&self) -> &TopologyReport {
        self.topology.get_or_init(|| self.mesh.topology_report())
    }

    /// Computes and caches the per-mesh state of signed separation: the
    /// topology certificate and one representative vertex per connected
    /// component. Both are pure functions of the mesh, so caching never
    /// changes a result; without this call the first signed query computes
    /// them. Errors are cached and returned by every later signed query.
    pub fn prepare_signed_separation(&self) -> ProximityResult<()> {
        self.topology();
        self.component_representatives().map(|_| ())
    }

    fn component_representatives(&self) -> ProximityResult<&[DVec3]> {
        match self
            .components
            .get_or_init(|| component_representatives(&self.mesh).map(Arc::from))
        {
            Ok(representatives) => Ok(representatives),
            Err(error) => Err(error.clone()),
        }
    }

    pub fn acceleration_byte_size(&self) -> usize {
        self.triangles.len() * size_of::<Triangle64>()
            + self.nodes.len() * size_of::<Node64>()
            + self.source_to_storage.len() * size_of::<u32>()
    }

    pub fn identity(&self) -> ProximityInstance<'_> {
        ProximityInstance {
            prepared: self,
            transform: Affine64::IDENTITY,
            inverse: Affine64::IDENTITY,
            uniform_scale: 1.0,
        }
    }

    pub fn instance(&self, transform: Mat4) -> ProximityResult<ProximityInstance<'_>> {
        let (transform, inverse, uniform_scale) = Affine64::validated_similarity(transform)?;
        if !transform
            .transform_bounds(self.nodes[self.root as usize].bounds)
            .is_finite()
        {
            return Err(ProximityError::TransformedGeometryNotFinite);
        }
        Ok(ProximityInstance {
            prepared: self,
            transform,
            inverse,
            uniform_scale,
        })
    }
}

impl<'a> ProximityInstance<'a> {
    pub const fn prepared(self) -> &'a PreparedProximityMesh {
        self.prepared
    }

    pub fn transform(self) -> Mat4 {
        self.transform.to_mat4()
    }

    /// Mean column scale used to describe the validated similarity. This is
    /// informational: distance and fidelity evaluate the actual matrix.
    pub const fn uniform_scale(self) -> f64 {
        self.uniform_scale
    }

    pub fn minimum_distance(
        self,
        other: ProximityInstance<'_>,
        options: ProximityOptions,
    ) -> ProximityResult<MeshProximity> {
        minimum_instance_distance(self, other, options)
    }

    /// Computes the minimum in the original binary32 mesh and instance geometry.
    /// Both the distance and its square are independently rounded to binary64.
    /// Equal minima use the lexicographically smallest source triangle pair.
    /// Multiple closest points within that pair use a fixed feature order.
    /// `triangle_pair_tests` includes both floating-point feature evaluations
    /// used for traversal or separating directions and exact feature searches.
    pub fn minimum_distance_exact(
        self,
        other: ProximityInstance<'_>,
        options: ProximityOptions,
    ) -> ProximityResult<MeshProximity> {
        minimum_instance_query::<true, PARALLEL_PROXIMITY_PAIR_THRESHOLD, true>(self, other, options)
    }

    /// Topology-gated signed separation. The structural certificate rejects
    /// open, edge-non-manifold, inconsistently wound, degenerate, and zero-net-
    /// volume inputs. As with ordinary indexed topology reports, it does not by
    /// itself prove that an embedding is free of geometric self-intersection;
    /// applications requiring that stronger solid certificate should run
    /// self-collision validation before interpreting this result physically.
    pub fn signed_separation(
        self,
        other: ProximityInstance<'_>,
        options: ProximityOptions,
    ) -> ProximityResult<SignedSeparation> {
        let unsigned = self.minimum_distance(other, options)?;
        if let Some(reason) = topology_indeterminacy(self.prepared.topology(), true) {
            return Ok(SignedSeparation::Indeterminate { reason, unsigned });
        }
        if let Some(reason) = topology_indeterminacy(other.prepared.topology(), false) {
            return Ok(SignedSeparation::Indeterminate { reason, unsigned });
        }
        if unsigned.relation == UnsignedSurfaceRelation::ContactOrOverlap {
            return Ok(SignedSeparation::Determinate {
                signed_distance: 0.0,
                relation: SignedSolidRelation::SurfaceContact,
                unsigned,
            });
        }
        let Some(a_inside_b) = any_component_inside(self, other)? else {
            return Ok(SignedSeparation::Indeterminate {
                reason: SignedSeparationIndeterminacy::NumericalWindingAmbiguity,
                unsigned,
            });
        };
        let Some(b_inside_a) = any_component_inside(other, self)? else {
            return Ok(SignedSeparation::Indeterminate {
                reason: SignedSeparationIndeterminacy::NumericalWindingAmbiguity,
                unsigned,
            });
        };
        if a_inside_b || b_inside_a {
            Ok(SignedSeparation::Determinate {
                signed_distance: -unsigned.distance,
                relation: SignedSolidRelation::NestedOrSolidOverlap,
                unsigned,
            })
        } else {
            Ok(SignedSeparation::Determinate {
                signed_distance: unsigned.distance,
                relation: SignedSolidRelation::ExteriorSeparated,
                unsigned,
            })
        }
    }

    pub fn directed_fidelity_to(
        self,
        target: ProximityInstance<'_>,
        options: SurfaceFidelityOptions,
    ) -> ProximityResult<DirectedSurfaceFidelity> {
        directed_fidelity(self, target, options)
    }

    pub fn symmetric_fidelity(
        self,
        other: ProximityInstance<'_>,
        options: SurfaceFidelityOptions,
    ) -> ProximityResult<SymmetricSurfaceFidelity> {
        let a_to_b = directed_fidelity(self, other, options)?;
        let b_to_a = directed_fidelity(other, self, options)?;
        Ok(combine_fidelity(a_to_b, b_to_a))
    }
}

/// One-shot exhaustive minimum. Repeated/moving callers should retain two
/// [`PreparedProximityMesh`] values and create cheap instances.
pub fn minimum_surface_distance(
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
    options: ProximityOptions,
) -> ProximityResult<MeshProximity> {
    let prepared_a = PreparedProximityMesh::new(a.mesh)?;
    let prepared_b = PreparedProximityMesh::new(b.mesh)?;
    prepared_a
        .instance(a.transform)?
        .minimum_distance(prepared_b.instance(b.transform)?, options)
}

/// One-shot symmetric sampled fidelity.
pub fn sampled_symmetric_surface_fidelity(
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
    options: SurfaceFidelityOptions,
) -> ProximityResult<SymmetricSurfaceFidelity> {
    let prepared_a = PreparedProximityMesh::new(a.mesh)?;
    let prepared_b = PreparedProximityMesh::new(b.mesh)?;
    prepared_a
        .instance(a.transform)?
        .symmetric_fidelity(prepared_b.instance(b.transform)?, options)
}

/// One-shot deterministic one-way sampled fidelity from `source` to `target`.
pub fn sampled_directed_surface_fidelity(
    source: MeshInstance<'_>,
    target: MeshInstance<'_>,
    options: SurfaceFidelityOptions,
) -> ProximityResult<DirectedSurfaceFidelity> {
    let prepared_source = PreparedProximityMesh::new(source.mesh)?;
    let prepared_target = PreparedProximityMesh::new(target.mesh)?;
    prepared_source
        .instance(source.transform)?
        .directed_fidelity_to(prepared_target.instance(target.transform)?, options)
}

/// One-shot topology-gated signed solid separation.
pub fn signed_surface_separation(
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
    options: ProximityOptions,
) -> ProximityResult<SignedSeparation> {
    let prepared_a = PreparedProximityMesh::new(a.mesh)?;
    let prepared_b = PreparedProximityMesh::new(b.mesh)?;
    prepared_a
        .instance(a.transform)?
        .signed_separation(prepared_b.instance(b.transform)?, options)
}

#[derive(Clone, Copy, Debug)]
struct Triangle64 {
    index: u32,
    vertices: [DVec3; 3],
    centroid: DVec3,
    bounds: Bounds64,
}

impl Triangle64 {
    fn new(index: u32, a: DVec3, b: DVec3, c: DVec3) -> Self {
        Self {
            index,
            vertices: [a, b, c],
            centroid: (a + b + c) / 3.0,
            bounds: Bounds64::from_points([a, b, c]),
        }
    }

    fn transformed(self, transform: Affine64) -> [DVec3; 3] {
        if transform.linear == DMat3::IDENTITY {
            // `I * p + t` evaluates `((1 p) + 0 q) + 0 r + t` per component:
            // for finite input that is bitwise `p + t` (a zero component of
            // `p` becomes `t`, or `+0` when `t` is `+0`), without the nine
            // products.
            return self.vertices.map(|point| point + transform.translation);
        }
        self.vertices.map(|point| transform.transform_point(point))
    }
}

#[derive(Clone, Copy, Debug)]
struct Node64 {
    bounds: Bounds64,
    start: u32,
    count: u32,
    left: u32,
    right: u32,
}

impl Node64 {
    fn is_leaf(self) -> bool {
        self.left == NO_NODE
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Bounds64 {
    minimum: DVec3,
    maximum: DVec3,
}

impl Bounds64 {
    fn empty() -> Self {
        Self {
            minimum: DVec3::splat(f64::INFINITY),
            maximum: DVec3::splat(f64::NEG_INFINITY),
        }
    }

    fn from_points(points: [DVec3; 3]) -> Self {
        let mut result = Self::empty();
        for point in points {
            result.include(point);
        }
        result.outward()
    }

    fn include(&mut self, point: DVec3) {
        self.minimum = self.minimum.min(point);
        self.maximum = self.maximum.max(point);
    }

    fn union(self, other: Self) -> Self {
        Self {
            minimum: self.minimum.min(other.minimum),
            maximum: self.maximum.max(other.maximum),
        }
        .outward()
    }

    fn outward(self) -> Self {
        Self {
            minimum: DVec3::new(
                self.minimum.x.next_down(),
                self.minimum.y.next_down(),
                self.minimum.z.next_down(),
            ),
            maximum: DVec3::new(
                self.maximum.x.next_up(),
                self.maximum.y.next_up(),
                self.maximum.z.next_up(),
            ),
        }
    }

    fn is_finite(self) -> bool {
        self.minimum.is_finite() && self.maximum.is_finite()
    }

    /// Lower bound for the kernel's rounded witnesses. Its barycentric sum
    /// uses three nonnegative normalized weights, three products and two
    /// adds; an edge lerp uses two products and an add. Allow 64 eps times
    /// each operand's coordinate magnitude (plus a subnormal floor) before
    /// squaring. Even a constant-coordinate face can produce a witness one
    /// ulp outside its vertex box. This expansion only admits extra work.
    fn squared_distance_lower_fast(self, other: Self) -> f64 {
        self.squared_distance_with_magnitude(other, self.magnitude() + other.magnitude())
    }

    fn magnitude(self) -> DVec3 {
        self.minimum.abs().max(self.maximum.abs())
    }

    fn squared_distance_with_magnitude(self, other: Self, magnitude: DVec3) -> f64 {
        let allowance = magnitude * (64.0 * f64::EPSILON) + DVec3::splat(f64::from_bits(128));
        let gap = (other.minimum - self.maximum).max(self.minimum - other.maximum);
        let squared = (gap - allowance).max(DVec3::ZERO).length_squared();
        if squared < f64::MIN_POSITIVE {
            return 0.0;
        }
        squared * (1.0 - 8.0 * f64::EPSILON)
    }

    fn squared_distance_lower(self, other: Self) -> f64 {
        let mut total = 0.0;
        for axis in 0..3 {
            let delta = if self.maximum[axis] < other.minimum[axis] {
                positive_difference_lower(other.minimum[axis], self.maximum[axis])
            } else if other.maximum[axis] < self.minimum[axis] {
                positive_difference_lower(self.minimum[axis], other.maximum[axis])
            } else {
                0.0
            };
            total = nonnegative_next_down(total + nonnegative_next_down(delta * delta));
        }
        total
    }
}

#[derive(Clone, Copy, Debug)]
struct Affine64 {
    linear: DMat3,
    translation: DVec3,
}

impl Affine64 {
    const IDENTITY: Self = Self {
        linear: DMat3::IDENTITY,
        translation: DVec3::ZERO,
    };

    fn from_mat4(value: Mat4) -> Self {
        Self {
            linear: DMat3::from_cols(
                value.x_axis.truncate().as_dvec3(),
                value.y_axis.truncate().as_dvec3(),
                value.z_axis.truncate().as_dvec3(),
            ),
            translation: value.w_axis.truncate().as_dvec3(),
        }
    }

    fn validated_similarity(value: Mat4) -> ProximityResult<(Self, Self, f64)> {
        if !value.is_finite()
            || value.x_axis.w != 0.0
            || value.y_axis.w != 0.0
            || value.z_axis.w != 0.0
            || value.w_axis.w != 1.0
        {
            return Err(ProximityError::UnsupportedTransform);
        }
        let x = value.x_axis.truncate().as_dvec3();
        let y = value.y_axis.truncate().as_dvec3();
        let z = value.z_axis.truncate().as_dvec3();
        let squared = DVec3::new(x.length_squared(), y.length_squared(), z.length_squared());
        let scale_squared = squared.element_sum() / 3.0;
        if !scale_squared.is_finite() || scale_squared <= 0.0 {
            return Err(ProximityError::UnsupportedTransform);
        }
        let tolerance = scale_squared * SIMILARITY_TOLERANCE;
        if (squared - DVec3::splat(scale_squared)).abs().max_element() > tolerance
            || x.dot(y).abs() > tolerance
            || x.dot(z).abs() > tolerance
            || y.dot(z).abs() > tolerance
        {
            return Err(ProximityError::UnsupportedTransform);
        }
        let transform = Self::from_mat4(value);
        // Use the actual f64 inverse after validating similarity. This retains
        // the tiny orthogonality roundoff of a rotation materialized in f32,
        // rather than magnifying it through a transpose approximation.
        let inverse_linear = transform.linear.inverse();
        let inverse_translation = -(inverse_linear * transform.translation);
        let inverse = Self {
            linear: inverse_linear,
            translation: inverse_translation,
        };
        if !inverse.translation.is_finite() || !inverse.linear.is_finite() {
            return Err(ProximityError::UnsupportedTransform);
        }
        Ok((transform, inverse, scale_squared.sqrt()))
    }

    fn transform_point(self, point: DVec3) -> DVec3 {
        self.linear * point + self.translation
    }

    fn transform_bounds(self, bounds: Bounds64) -> Bounds64 {
        if self.linear == DMat3::IDENTITY {
            // Pure translation (the common frame of identity instances). The
            // stored bounds are already outward-rounded; a zero translation
            // returns them unchanged and any other translation is applied
            // with directed outward rounding. Bounds only prune, so any
            // conservative enclosure keeps every result bit unchanged.
            if self.translation == DVec3::ZERO {
                return bounds;
            }
            return Bounds64 {
                minimum: bounds.minimum + self.translation,
                maximum: bounds.maximum + self.translation,
            }
            .outward();
        }
        // Bound the same multiply/add sequence as transform_point. Each
        // rounded addition is monotone. Converting through a center and
        // half-extent can erase a small negative endpoint of a large box.
        let x0 = self.linear.x_axis * bounds.minimum.x;
        let x1 = self.linear.x_axis * bounds.maximum.x;
        let y0 = self.linear.y_axis * bounds.minimum.y;
        let y1 = self.linear.y_axis * bounds.maximum.y;
        let z0 = self.linear.z_axis * bounds.minimum.z;
        let z1 = self.linear.z_axis * bounds.maximum.z;
        Bounds64 {
            minimum: x0.min(x1) + y0.min(y1) + z0.min(z1) + self.translation,
            maximum: x0.max(x1) + y0.max(y1) + z0.max(z1) + self.translation,
        }
        .outward()
    }

    fn to_mat4(self) -> Mat4 {
        Mat4::from_cols(
            self.linear.x_axis.as_vec3().extend(0.0),
            self.linear.y_axis.as_vec3().extend(0.0),
            self.linear.z_axis.as_vec3().extend(0.0),
            self.translation.as_vec3().extend(1.0),
        )
    }
}

#[derive(Clone, Copy)]
struct PairCandidate {
    squared_distance: f64,
    triangle_a: u32,
    triangle_b: u32,
    local_a: DVec3,
    local_b: DVec3,
    barycentric_a: [f64; 3],
    barycentric_b: [f64; 3],
}

impl PairCandidate {
    fn precedes(self, other: Self) -> bool {
        self.squared_distance
            .total_cmp(&other.squared_distance)
            .then_with(|| self.triangle_a.cmp(&other.triangle_a))
            .then_with(|| self.triangle_b.cmp(&other.triangle_b))
            == Ordering::Less
    }
}

fn checked_bytes<T>(count: usize) -> ProximityResult<usize> {
    let bytes = count
        .checked_mul(size_of::<T>())
        .ok_or(ProximityError::ResourceLimit {
            resource: "allocation bytes",
            required: usize::MAX,
            limit: isize::MAX as usize,
        })?;
    if bytes > isize::MAX as usize {
        return Err(ProximityError::ResourceLimit {
            resource: "allocation bytes",
            required: bytes,
            limit: isize::MAX as usize,
        });
    }
    Ok(bytes)
}

fn try_vec_with_capacity<T>(capacity: usize, context: &'static str) -> ProximityResult<Vec<T>> {
    checked_bytes::<T>(capacity)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(|_| ProximityError::AllocationFailed { context })?;
    Ok(values)
}

fn point64(point: [f32; 3]) -> DVec3 {
    DVec3::new(
        f64::from(point[0]),
        f64::from(point[1]),
        f64::from(point[2]),
    )
}

fn proximity_memory_requirements(
    triangle_count: usize,
) -> ProximityResult<ProximityMemoryRequirements> {
    let leaf_count = exact_median_leaf_count(triangle_count)?;
    let node_count = leaf_count
        .checked_mul(2)
        .and_then(|value| value.checked_sub(1))
        .ok_or(ProximityError::NodeCountOverflow { count: usize::MAX })?;
    if node_count > u32::MAX as usize {
        return Err(ProximityError::NodeCountOverflow { count: node_count });
    }
    let triangle_bytes = checked_bytes::<Triangle64>(triangle_count)?;
    let node_bytes = checked_bytes::<Node64>(node_count)?;
    let source_map_bytes = checked_bytes::<u32>(triangle_count)?;
    let acceleration_bytes = triangle_bytes
        .checked_add(node_bytes)
        .and_then(|bytes| bytes.checked_add(source_map_bytes))
        .ok_or(ProximityError::ResourceLimit {
            resource: "acceleration bytes",
            required: usize::MAX,
            limit: isize::MAX as usize,
        })?;
    if acceleration_bytes > isize::MAX as usize {
        return Err(ProximityError::ResourceLimit {
            resource: "acceleration bytes",
            required: acceleration_bytes,
            limit: isize::MAX as usize,
        });
    }
    let peak_build_bytes =
        acceleration_bytes
            .checked_add(triangle_bytes)
            .ok_or(ProximityError::ResourceLimit {
                resource: "peak build bytes",
                required: usize::MAX,
                limit: isize::MAX as usize,
            })?;
    if peak_build_bytes > isize::MAX as usize {
        return Err(ProximityError::ResourceLimit {
            resource: "peak build bytes",
            required: peak_build_bytes,
            limit: isize::MAX as usize,
        });
    }
    Ok(ProximityMemoryRequirements {
        triangle_count,
        node_count,
        acceleration_bytes,
        peak_build_bytes,
    })
}

/// Exact leaf count for the recurrence
/// `L(n)=1 (n<=8), L(n)=L(floor(n/2))+L(ceil(n/2))` otherwise.
///
/// At depth `d=floor(log2(n/8))`, balanced median partitions have only sizes
/// `floor(n/2^d)` and `ceil(n/2^d)`, both in `8..=16`. Size-eight partitions
/// are leaves; every larger partition splits exactly once more. Counting the
/// remainder partitions therefore evaluates the recurrence in O(1).
fn exact_median_leaf_count(triangle_count: usize) -> ProximityResult<usize> {
    debug_assert!(triangle_count != 0);
    if triangle_count <= LEAF_TRIANGLES {
        return Ok(1);
    }
    let quotient = triangle_count / LEAF_TRIANGLES;
    debug_assert!(quotient != 0);
    let highest_bit = usize::BITS - 1 - quotient.leading_zeros();
    let partitions = 1_usize
        .checked_shl(highest_bit)
        .ok_or(ProximityError::NodeCountOverflow { count: usize::MAX })?;
    let base_size = triangle_count / partitions;
    let larger_partition_count = triangle_count % partitions;
    if base_size == LEAF_TRIANGLES {
        partitions
            .checked_add(larger_partition_count)
            .ok_or(ProximityError::NodeCountOverflow { count: usize::MAX })
    } else {
        debug_assert!((LEAF_TRIANGLES + 1..=LEAF_TRIANGLES * 2 - 1).contains(&base_size));
        partitions
            .checked_mul(2)
            .ok_or(ProximityError::NodeCountOverflow { count: usize::MAX })
    }
}

fn build_tree(
    triangles: &mut [Triangle64],
    start: u32,
    nodes: &mut Vec<Node64>,
) -> ProximityResult<u32> {
    debug_assert!(!triangles.is_empty());
    let mut bounds = Bounds64::empty();
    let mut centroid_minimum = DVec3::splat(f64::INFINITY);
    let mut centroid_maximum = DVec3::splat(f64::NEG_INFINITY);
    for triangle in triangles.iter() {
        bounds = bounds.union(triangle.bounds);
        centroid_minimum = centroid_minimum.min(triangle.centroid);
        centroid_maximum = centroid_maximum.max(triangle.centroid);
    }
    let node_index = u32::try_from(nodes.len())
        .map_err(|_| ProximityError::NodeCountOverflow { count: nodes.len() })?;
    let count =
        u32::try_from(triangles.len()).map_err(|_| ProximityError::TriangleCountOverflow {
            count: triangles.len(),
        })?;
    if nodes.len() == nodes.capacity() {
        // Capacity is preflighted from the exact recurrence. Never grow past
        // the caller's resource limit if that invariant is violated.
        return Err(ProximityError::AllocationFailed {
            context: "preflighted proximity tree nodes",
        });
    }
    nodes.push(Node64 {
        bounds,
        start,
        count,
        left: NO_NODE,
        right: NO_NODE,
    });
    if triangles.len() <= LEAF_TRIANGLES {
        return Ok(node_index);
    }

    let extent = centroid_maximum - centroid_minimum;
    let axis = if extent.y > extent.x && extent.y >= extent.z {
        1
    } else if extent.z > extent.x && extent.z > extent.y {
        2
    } else {
        0
    };
    let middle = triangles.len() / 2;
    triangles.select_nth_unstable_by(middle, |left, right| {
        left.centroid[axis]
            .total_cmp(&right.centroid[axis])
            .then_with(|| left.index.cmp(&right.index))
    });
    let triangle_count = triangles.len();
    let (left_triangles, right_triangles) = triangles.split_at_mut(middle);
    let right_start = start
        .checked_add(
            u32::try_from(middle).map_err(|_| ProximityError::TriangleCountOverflow {
                count: triangle_count,
            })?,
        )
        .ok_or(ProximityError::TriangleCountOverflow {
            count: triangle_count,
        })?;
    let left = build_tree(left_triangles, start, nodes)?;
    let right = build_tree(right_triangles, right_start, nodes)?;
    let node = &mut nodes[node_index as usize];
    // Retain the full subtree range for deterministic frontier balancing.
    // Leaf identity comes from the child sentinel; storage size is unchanged.
    node.left = left;
    node.right = right;
    Ok(node_index)
}

fn minimum_instance_distance(
    a: ProximityInstance<'_>,
    b: ProximityInstance<'_>,
    options: ProximityOptions,
) -> ProximityResult<MeshProximity> {
    minimum_instance_distance_mode::<true, PARALLEL_PROXIMITY_PAIR_THRESHOLD>(a, b, options)
}

fn minimum_instance_distance_mode<const ALLOW_PARALLEL: bool, const HANDOFF_TESTS: usize>(
    a: ProximityInstance<'_>,
    b: ProximityInstance<'_>,
    options: ProximityOptions,
) -> ProximityResult<MeshProximity> {
    minimum_instance_query::<ALLOW_PARALLEL, HANDOFF_TESTS, false>(a, b, options)
}

fn minimum_instance_query<const ALLOW_PARALLEL: bool, const HANDOFF_TESTS: usize, const EXACT: bool>(
    a: ProximityInstance<'_>,
    b: ProximityInstance<'_>,
    options: ProximityOptions,
) -> ProximityResult<MeshProximity> {
    // Remove a canonical component-wise common origin before materializing
    // either operand. This is symmetric under operand swap and retains small
    // features after huge shared translations without choosing one operand's
    // scale as the numeric frame.
    let common_origin = a.transform.translation.min(b.transform.translation);
    let common_from_a = Affine64 {
        linear: a.transform.linear,
        translation: a.transform.translation - common_origin,
    };
    let common_from_b = Affine64 {
        linear: b.transform.linear,
        translation: b.transform.translation - common_origin,
    };
    let first_a = a.prepared.triangles[0];
    let first_b = b.prepared.triangles[0];
    let mut best = triangle_pair_distance(first_a, first_b, common_from_a, common_from_b, false);
    let mut triangle_pair_tests = 1_usize;
    let mut node_pair_tests = 0_usize;

    match options.broad_phase {
        ProximityBroadPhase::CompletePairs => {
            for triangle_a in a.prepared.triangles.iter().copied() {
                for triangle_b in b.prepared.triangles.iter().copied() {
                    if triangle_a.index == first_a.index && triangle_b.index == first_b.index {
                        continue;
                    }
                    triangle_pair_tests = triangle_pair_tests.saturating_add(1);
                    let candidate = triangle_pair_distance(
                        triangle_a,
                        triangle_b,
                        common_from_a,
                        common_from_b,
                        false,
                    );
                    if candidate.precedes(best) {
                        best = candidate;
                    }
                }
            }
        }
        ProximityBroadPhase::Bvh => {
            // A balanced binary tree over the complete u32 triangle domain is
            // at most 30 levels deep; four-way DFS needs fewer than 3*depth+1
            // pending node pairs. Reserve that bound fallibly up front.
            let mut stack = try_vec_with_capacity(128, "proximity traversal stack")?;
            let root_a = a.prepared.root;
            let root_b = b.prepared.root;
            stack.push(NodePair {
                a: root_a,
                b: root_b,
                lower: node_pair_lower(root_a, root_b, a, b, common_from_a, common_from_b),
            });
            let work = traverse_proximity_pairs::<ALLOW_PARALLEL, HANDOFF_TESTS>(
                ProximityTraversalContext {
                    a,
                    b,
                    common_from_a,
                    common_from_b,
                    first_pair: (first_a.index, first_b.index),
                },
                &mut stack,
                ProximityTraversalWork::new(best, 1),
            )?;
            best = work.best;
            triangle_pair_tests = work.triangle_pair_tests;
            node_pair_tests = work.node_pair_tests;
        }
    }

    if EXACT {
        return exact_contact::refine::<true>(a, b, options, best, node_pair_tests, triangle_pair_tests);
    }
    if !best.squared_distance.is_finite() {
        return Err(ProximityError::NonFiniteComputation);
    }
    // Qualify a coincident or affine-roundoff-scale seed in the original
    // dyadic inputs. Choosing this path before consulting the tolerance keeps
    // metric and witness selection independent of the relation threshold.
    let source_a = triangle_by_source_index(a.prepared, best.triangle_a);
    let source_b = triangle_by_source_index(b.prepared, best.triangle_b);
    if best.squared_distance == 0.0
        || exact_contact::gap_within_affine_roundoff(a, b, source_a, source_b, best.squared_distance)
    {
        return exact_contact::refine::<false>(a, b, options, best, node_pair_tests, triangle_pair_tests);
    }
    let local_a_source = barycentric_position(source_a.vertices, best.barycentric_a);
    let local_b_source = barycentric_position(source_b.vertices, best.barycentric_b);
    let world_a = a.transform.transform_point(local_a_source);
    let world_b = b.transform.transform_point(local_b_source);
    if !world_a.is_finite() || !world_b.is_finite() {
        return Err(ProximityError::TransformedGeometryNotFinite);
    }
    // Compute metric separation in the translation-free common frame. Subtracting the
    // two world witnesses can catastrophically erase microscopic separation
    // after a huge common translation, even in f64.
    let distance = best.squared_distance.sqrt();
    let squared_distance = distance * distance;
    if !distance.is_finite() || !squared_distance.is_finite() {
        return Err(ProximityError::NonFiniteComputation);
    }
    let tolerance = options.contact_tolerance();
    let relation = if tolerance > 0.0 {
        exact_contact::positive_threshold_relation(
            a, b, best, options.broad_phase, distance, tolerance, &mut node_pair_tests, &mut triangle_pair_tests,
        )?
    } else {
        UnsignedSurfaceRelation::Separated
    };
    Ok(MeshProximity {
        distance,
        squared_distance,
        witness_a: SurfaceWitness {
            triangle: best.triangle_a,
            position: world_a.to_array(),
            barycentric: normalize_barycentric(best.barycentric_a),
        },
        witness_b: SurfaceWitness {
            triangle: best.triangle_b,
            position: world_b.to_array(),
            barycentric: normalize_barycentric(best.barycentric_b),
        },
        relation,
        node_pair_tests,
        triangle_pair_tests,
        broad_phase: options.broad_phase,
    })
}

#[derive(Clone, Copy)]
struct ProximityTraversalContext<'a, 'b> {
    a: ProximityInstance<'a>,
    b: ProximityInstance<'b>,
    common_from_a: Affine64,
    common_from_b: Affine64,
    first_pair: (u32, u32),
}

#[derive(Clone, Copy)]
struct ProximityTraversalWork {
    best: PairCandidate,
    triangle_pair_tests: usize,
    node_pair_tests: usize,
    #[cfg(test)]
    handoff: Option<(usize, usize)>,
    #[cfg(test)]
    handoff_tasks: usize,
    #[cfg(test)]
    used_depth_first_overflow: bool,
}

impl ProximityTraversalWork {
    fn new(best: PairCandidate, triangle_pair_tests: usize) -> Self {
        Self {
            best,
            triangle_pair_tests,
            node_pair_tests: 0,
            #[cfg(test)]
            handoff: None,
            #[cfg(test)]
            handoff_tasks: 0,
            #[cfg(test)]
            used_depth_first_overflow: false,
        }
    }
}

fn traverse_proximity_pairs<const ALLOW_PARALLEL: bool, const HANDOFF_TESTS: usize>(
    context: ProximityTraversalContext<'_, '_>,
    stack: &mut Vec<NodePair>,
    mut work: ProximityTraversalWork,
) -> ProximityResult<ProximityTraversalWork> {
    let ProximityTraversalContext {
        a,
        b,
        common_from_a,
        common_from_b,
        first_pair,
    } = context;
    let mut best = work.best;
    let mut triangle_pair_tests = work.triangle_pair_tests;
    let mut node_pair_tests = work.node_pair_tests;
    let coordinate_bound = common_coordinate_bound(context);
    let shared_frame = common_from_a.linear == DMat3::IDENTITY && common_from_b.linear == DMat3::IDENTITY
        && common_from_a.translation == DVec3::ZERO && common_from_b.translation == DVec3::ZERO;
    let mut traversal_upper = squared_distance_upper(best.local_a, best.local_b);
    let mut feature_radius = rounded_witness_radius(traversal_upper, coordinate_bound);
    // Best-first order: the pending pair with the smallest conservative lower
    // bound is expanded next (ties by node ids), so the witness bound
    // tightens as early as possible and far regions are never opened.
    let mut heap = BinaryHeap::new();
    heap.try_reserve(stack.len().max(64))
        .map_err(|_| ProximityError::AllocationFailed {
            context: "proximity traversal queue",
        })?;
    heap.extend(stack.drain(..).map(QueuedPair));
    loop {
        let pair = if let Some(pair) = stack.pop() {
            pair
        } else {
            let Some(QueuedPair(closest)) = heap.peek() else { break };
            if closest.lower > traversal_upper {
                // Every remaining key is at least this large. Account for the
                // same rejected node pairs without repeatedly sifting the heap.
                node_pair_tests = node_pair_tests.saturating_add(heap.len());
                break;
            }
            heap.pop().unwrap().0
        };
        let NodePair { a: node_a_index, b: node_b_index, lower } = pair;
        node_pair_tests = node_pair_tests.saturating_add(1);
        if lower > traversal_upper {
            continue;
        }
        let node_a = a.prepared.nodes[node_a_index as usize];
        let node_b = b.prepared.nodes[node_b_index as usize];
        match (node_a.is_leaf(), node_b.is_leaf()) {
            (true, true) => {
                let start_a = node_a.start as usize;
                let end_a = start_a + node_a.count as usize;
                let start_b = node_b.start as usize;
                let end_b = start_b + node_b.count as usize;
                let mut best_upper = traversal_upper;
                let leaf_a = common_from_a.transform_bounds(node_a.bounds);
                let leaf_b = common_from_b.transform_bounds(node_b.bounds);
                // Every B triangle participates in up to eight A
                // comparisons in this leaf pair. Materialize its
                // common-frame vertices and exact vertex box once; a B
                // triangle whose box is already beyond the bound from the
                // whole A leaf is dropped before any pair work.
                let mut transformed_b: SmallVec<
                    [(&Triangle64, Bounds64, [DVec3; 3], Option<SeparatingAxis>); LEAF_TRIANGLES],
                > = SmallVec::new();
                for triangle in &b.prepared.triangles[start_b..end_b] {
                    let vertices = triangle.transformed(common_from_b);
                    let bounds = vertex_bounds(vertices);
                    if leaf_a.squared_distance_lower_fast(bounds) <= best_upper {
                        transformed_b.push((triangle, bounds, vertices, None));
                    }
                }
                if transformed_b.is_empty() {
                    continue;
                }
                for triangle_a in a.prepared.triangles[start_a..end_a].iter().copied() {
                    let vertices_a = triangle_a.transformed(common_from_a);
                    let triangle_bounds_a = vertex_bounds(vertices_a);
                    if triangle_bounds_a.squared_distance_lower_fast(leaf_b) > best_upper {
                        continue;
                    }
                    let mut axis_a: Option<SeparatingAxis> = None;
                    #[cfg(all(test, not(target_arch = "wasm32")))]
                    let mut projection_observer =
                        previous_projection_trial::original_leaf_observer::begin_row(
                            triangle_a, vertices_a, start_b, end_b,
                        );
                    for (triangle_b, triangle_bounds_b, vertices_b, axis_b) in
                        transformed_b.iter_mut()
                    {
                        let (triangle_b, triangle_bounds_b, vertices_b) =
                            (**triangle_b, *triangle_bounds_b, *vertices_b);
                        if triangle_a.index == first_pair.0 && triangle_b.index == first_pair.1 {
                            continue;
                        }
                        let pair_lower =
                            triangle_bounds_a.squared_distance_lower_fast(triangle_bounds_b);
                        if pair_lower > best_upper {
                            continue;
                        }
                        // Separating axes (both facet planes and the current
                        // witness direction) reject the many near-parallel
                        // facing pairs whose boxes overlap laterally. A
                        // rejected pair's true distance exceeds the witness
                        // bound by a margin far above f64 evaluation error,
                        // so no candidate is lost.
                        if pair_lower > 0.0 {
                            let axis_a =
                                *axis_a.get_or_insert_with(|| SeparatingAxis::from_triangle(vertices_a));
                            if axis_a.separates(vertices_b, coordinate_bound, best_upper)
                                || axis_b.get_or_insert_with(|| SeparatingAxis::from_triangle(vertices_b))
                                    .separates(vertices_a, coordinate_bound, best_upper)
                                || separated_along(
                                    best.local_b - best.local_a,
                                    vertices_a,
                                    vertices_b,
                                    coordinate_bound,
                                    best_upper,
                                )
                            {
                                continue;
                            }
                        }
                        triangle_pair_tests = triangle_pair_tests.saturating_add(1);
                        // A strictly positive conservative AABB gap
                        // proves the two triangles cannot intersect.
                        let candidate = if pair_lower > 0.0 {
                            #[cfg(all(test, not(target_arch = "wasm32")))]
                            kernel_profile_tests::trace_pair(triangle_a, triangle_b, vertices_a, vertices_b, true);
                            let axis = FeatureAxis::new(vertices_a, vertices_b, triangle_bounds_a, triangle_bounds_b, best_upper);
                            closest_pair_features::<true>(
                                triangle_a.index, triangle_b.index, vertices_a, vertices_b, best, axis, feature_radius,
                            )
                        } else {
                            triangle_pair_distance_transformed(triangle_a, triangle_b, vertices_a, vertices_b, false)
                        };
                        #[cfg(all(test, not(target_arch = "wasm32")))]
                        if let Some(observer) = &mut projection_observer {
                            observer.observe(
                                triangle_b,
                                vertices_b,
                                b.prepared.mesh.triangles()[triangle_b.index as usize],
                                pair_lower > 0.0,
                                triangle_pair_distance_transformed(triangle_a, triangle_b, vertices_a, vertices_b, pair_lower > 0.0),
                            );
                        }
                        if candidate.precedes(best) {
                            best = candidate;
                            best_upper = squared_distance_upper(best.local_a, best.local_b);
                            traversal_upper = best_upper;
                            feature_radius = rounded_witness_radius(best_upper, coordinate_bound);
                        }
                    }
                }
            }
            (true, false) => queue_node_pairs(
                &mut heap,
                stack,
                [(node_a_index, node_b.left), (node_a_index, node_b.right)],
                context,
                shared_frame,
                traversal_upper,
                &mut node_pair_tests,
            )?,
            (false, true) => queue_node_pairs(
                &mut heap,
                stack,
                [(node_a.left, node_b_index), (node_a.right, node_b_index)],
                context,
                shared_frame,
                traversal_upper,
                &mut node_pair_tests,
            )?,
            (false, false) => queue_node_pairs(
                &mut heap,
                stack,
                [
                    (node_a.left, node_b.left),
                    (node_a.left, node_b.right),
                    (node_a.right, node_b.left),
                    (node_a.right, node_b.right),
                ],
                context,
                shared_frame,
                traversal_upper,
                &mut node_pair_tests,
            )?,
        }

        #[cfg(test)]
        {
            work.used_depth_first_overflow |= !stack.is_empty();
        }
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if ALLOW_PARALLEL && triangle_pair_tests >= HANDOFF_TESTS && heap.len() > 1 && stack.is_empty() {
            // Handoff only between complete nodes (never inside a leaf): the
            // frontier partitions disjoint, still-unvisited pair regions.
            // Fixed seeds and task partitions make both witnesses and actual
            // work counters independent of thread count and scheduling.
            stack
                .try_reserve(heap.len())
                .map_err(|_| ProximityError::AllocationFailed {
                    context: "proximity frontier",
                })?;
            stack.extend(heap.drain().map(|QueuedPair(pair)| pair));
            // The heap's internal order is deterministic, but sort anyway so
            // the frontier is a pure function of its contents.
            stack.sort_unstable_by(|left, right| {
                left.lower
                    .total_cmp(&right.lower)
                    .then_with(|| left.a.cmp(&right.a))
                    .then_with(|| left.b.cmp(&right.b))
            });
            #[cfg(test)]
            let original_frontier_length = stack.len();
            balance_proximity_frontier(context, stack, best, &mut node_pair_tests);
            if stack.len() < 2 {
                heap.extend(stack.drain(..).map(QueuedPair));
                continue;
            }
            // A deep pre-existing frontier can already exceed the split
            // budget. Assign its disjoint regions to at most sixteen tasks
            // by deterministic largest-first, least-loaded partitioning.
            let task_count = stack.len().min(PARALLEL_PROXIMITY_FRONTIER_LIMIT);
            let potential = |pair: &NodePair| {
                u64::from(a.prepared.nodes[pair.a as usize].count)
                    * u64::from(b.prepared.nodes[pair.b as usize].count)
            };
            stack.sort_unstable_by(|left, right| {
                potential(right)
                    .cmp(&potential(left))
                    .then_with(|| left.a.cmp(&right.a))
                    .then_with(|| left.b.cmp(&right.b))
            });
            let mut assignments = try_vec_with_capacity(stack.len(), "proximity frontier tasks")?;
            assignments.resize(stack.len(), 0_usize);
            let mut loads = [0_u64; PARALLEL_PROXIMITY_FRONTIER_LIMIT];
            for (index, pair) in stack.iter().enumerate() {
                let task = (0..task_count)
                    .min_by_key(|&task| (loads[task], task))
                    .unwrap();
                assignments[index] = task;
                loads[task] = loads[task].saturating_add(potential(pair));
            }
            #[cfg(test)]
            {
                work.handoff = Some((triangle_pair_tests, original_frontier_length));
                work.handoff_tasks = task_count;
            }
            let mut results = try_vec_with_capacity(task_count, "proximity frontier results")?;
            results.resize_with(task_count, || None);
            results
                .par_iter_mut()
                .enumerate()
                .for_each(|(task, result)| {
                    *result = Some((|| {
                        let region_count = assignments[..stack.len()]
                            .iter()
                            .filter(|&&assigned| assigned == task)
                            .count();
                        // The assigned roots plus fewer than 128 pending DFS
                        // descendants fit without any infallible vector growth.
                        let mut local_stack =
                            try_vec_with_capacity(128 + region_count, "proximity task stack")?;
                        local_stack.extend(stack.iter().copied().enumerate().filter_map(
                            |(index, pair)| (assignments[index] == task).then_some(pair),
                        ));
                        local_stack.sort_unstable_by(|left, right| {
                            right
                                .lower
                                .total_cmp(&left.lower)
                                .then_with(|| right.a.cmp(&left.a))
                                .then_with(|| right.b.cmp(&left.b))
                        });
                        traverse_proximity_pairs::<false, HANDOFF_TESTS>(
                            context,
                            &mut local_stack,
                            ProximityTraversalWork::new(best, 0),
                        )
                    })());
                });
            for result in results {
                let result = result.expect("every frontier result slot is initialized")?;
                #[cfg(test)]
                {
                    work.used_depth_first_overflow |= result.used_depth_first_overflow;
                }
                if result.best.precedes(best) {
                    best = result.best;
                }
                triangle_pair_tests =
                    triangle_pair_tests.saturating_add(result.triangle_pair_tests);
                node_pair_tests = node_pair_tests.saturating_add(result.node_pair_tests);
            }
            stack.clear();
            break;
        }
    }
    stack.clear();
    work.best = best;
    work.triangle_pair_tests = triangle_pair_tests;
    work.node_pair_tests = node_pair_tests;
    Ok(work)
}

/// Largest absolute common-frame coordinate of either operand (from the
/// conservative transformed root bounds). It scales the evaluation margin of
/// the separating-axis test.
fn common_coordinate_bound(context: ProximityTraversalContext<'_, '_>) -> f64 {
    let root_a = context
        .common_from_a
        .transform_bounds(context.a.prepared.nodes[context.a.prepared.root as usize].bounds);
    let root_b = context
        .common_from_b
        .transform_bounds(context.b.prepared.nodes[context.b.prepared.root as usize].bounds);
    root_a
        .minimum
        .abs()
        .max(root_a.maximum.abs())
        .max(root_b.minimum.abs())
        .max(root_b.maximum.abs())
        .max_element()
}

/// Exact box of three materialized vertices (the kernel's actual inputs).
fn vertex_bounds(vertices: [DVec3; 3]) -> Bounds64 {
    Bounds64 {
        minimum: vertices[0].min(vertices[1]).min(vertices[2]),
        maximum: vertices[0].max(vertices[1]).max(vertices[2]),
    }
}

/// Separating-axis rejection along an arbitrary (unnormalized) direction,
/// with the same rounding margin as [`SeparatingAxis::separates`].
fn separated_along(
    direction: DVec3,
    a: [DVec3; 3],
    b: [DVec3; 3],
    coordinate_bound: f64,
    best_upper: f64,
) -> bool {
    let length_squared = direction.length_squared();
    if !length_squared.is_normal() {
        return false;
    }
    let length = length_squared.sqrt();
    let projections_a = a.map(|vertex| vertex.dot(direction));
    let projections_b = b.map(|vertex| vertex.dot(direction));
    let a_minimum = projections_a[0].min(projections_a[1]).min(projections_a[2]);
    let a_maximum = projections_a[0].max(projections_a[1]).max(projections_a[2]);
    let b_minimum = projections_b[0].min(projections_b[1]).min(projections_b[2]);
    let b_maximum = projections_b[0].max(projections_b[1]).max(projections_b[2]);
    let gap = (b_minimum - a_maximum).max(a_minimum - b_maximum);
    let margin = SEPARATING_AXIS_MARGIN * (coordinate_bound * direction.abs().element_sum() + gap.abs());
    let lower = (gap - margin) / length * (1.0 - SEPARATING_AXIS_MARGIN);
    lower > 0.0 && lower.is_finite() && lower * lower * (1.0 - SEPARATING_AXIS_MARGIN) > best_upper
}

/// Relative cushion of the separating-axis rejection. A dot product of
/// three terms errs by at most `3 eps` of `|v| |n|_1`; this margin is about
/// 4,500 times larger, and it also dominates the kernel's own witness
/// rounding, so a rejected pair could never have produced a preceding
/// candidate even after f64 evaluation of both sides.
const SEPARATING_AXIS_MARGIN: f64 = 1.0e-12;

/// Plane of one common-frame triangle: an unnormalized normal and the
/// interval of the triangle's own vertices along it.
#[derive(Clone, Copy)]
struct SeparatingAxis {
    normal: DVec3,
    minimum: f64,
    maximum: f64,
    inverse_length: f64,
    normal_l1: f64,
}

impl SeparatingAxis {
    fn from_triangle(vertices: [DVec3; 3]) -> Self {
        let normal = (vertices[1] - vertices[0]).cross(vertices[2] - vertices[0]);
        let projections = vertices.map(|vertex| vertex.dot(normal));
        let length_squared = normal.length_squared();
        Self {
            normal,
            minimum: projections[0].min(projections[1]).min(projections[2]),
            maximum: projections[0].max(projections[1]).max(projections[2]),
            // The relative-error margin requires a normal squared length.
            // A subnormal sum of squares can substantially understate the norm.
            inverse_length: if length_squared.is_normal() {
                1.0 / length_squared.sqrt()
            } else {
                0.0
            },
            normal_l1: normal.abs().element_sum(),
        }
    }

    /// True when the other triangle lies beyond this plane interval by more
    /// than `sqrt(best_upper)`, with a margin covering all rounding.
    fn separates(self, other: [DVec3; 3], coordinate_bound: f64, best_upper: f64) -> bool {
        if self.inverse_length == 0.0 {
            return false;
        }
        let projections = other.map(|vertex| vertex.dot(self.normal));
        let other_minimum = projections[0].min(projections[1]).min(projections[2]);
        let other_maximum = projections[0].max(projections[1]).max(projections[2]);
        let gap = (other_minimum - self.maximum).max(self.minimum - other_maximum);
        let margin = SEPARATING_AXIS_MARGIN * (coordinate_bound * self.normal_l1 + gap.abs());
        let lower = (gap - margin) * self.inverse_length * (1.0 - SEPARATING_AXIS_MARGIN);
        // Comparisons reject NaN; require a finite strict win.
        lower > 0.0
            && lower.is_finite()
            && lower * lower * (1.0 - SEPARATING_AXIS_MARGIN) > best_upper
    }
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn balance_proximity_frontier(
    context: ProximityTraversalContext<'_, '_>,
    stack: &mut Vec<NodePair>,
    best: PairCandidate,
    node_pair_tests: &mut usize,
) {
    let ProximityTraversalContext {
        a,
        b,
        common_from_a,
        common_from_b,
        ..
    } = context;
    let upper = squared_distance_upper(best.local_a, best.local_b);
    loop {
        // Count each eliminated or expanded parent once, just as a traversal
        // pop would. No candidate can improve across this strict bound.
        stack.retain(|pair| {
            if pair.lower > upper {
                *node_pair_tests = node_pair_tests.saturating_add(1);
                false
            } else {
                true
            }
        });
        if stack.len() >= PARALLEL_PROXIMITY_FRONTIER_LIMIT {
            break;
        }
        let largest = stack
            .iter()
            .enumerate()
            .filter_map(|(index, pair)| {
                let node_a = a.prepared.nodes[pair.a as usize];
                let node_b = b.prepared.nodes[pair.b as usize];
                if node_a.is_leaf() && node_b.is_leaf() {
                    None
                } else {
                    Some((
                        u64::from(node_a.count) * u64::from(node_b.count),
                        std::cmp::Reverse(index),
                    ))
                }
            })
            .max();
        let Some((_, std::cmp::Reverse(index))) = largest else {
            break;
        };
        let pair = stack.remove(index);
        *node_pair_tests = node_pair_tests.saturating_add(1);
        let node_a = a.prepared.nodes[pair.a as usize];
        let node_b = b.prepared.nodes[pair.b as usize];
        // Splitting one operand adds exactly one region and never exceeds the
        // fixed task budget. Counts are geometry-derived, not pool-dependent.
        let children = if node_b.is_leaf() || (!node_a.is_leaf() && node_a.count >= node_b.count) {
            [(node_a.left, pair.b), (node_a.right, pair.b)]
        } else {
            [(pair.a, node_b.left), (pair.a, node_b.right)]
        };
        push_node_pairs_near_first(stack, children, a, b, common_from_a, common_from_b);
    }
}

fn triangle_by_source_index(prepared: &PreparedProximityMesh, source: u32) -> Triangle64 {
    prepared.triangles[prepared.source_to_storage[source as usize] as usize]
}

#[derive(Clone, Copy)]
struct NodePair {
    a: u32,
    b: u32,
    lower: f64,
}

/// Min-queue entry: smallest lower bound first, then node ids.
#[derive(Clone, Copy)]
struct QueuedPair(NodePair);

impl QueuedPair {
    fn key_cmp(&self, other: &Self) -> Ordering {
        // Reversed so `BinaryHeap` (a max-heap) pops the nearest pair first.
        other
            .0
            .lower
            .total_cmp(&self.0.lower)
            .then_with(|| other.0.a.cmp(&self.0.a))
            .then_with(|| other.0.b.cmp(&self.0.b))
    }
}

impl PartialEq for QueuedPair {
    fn eq(&self, other: &Self) -> bool {
        self.key_cmp(other) == Ordering::Equal
    }
}

impl Eq for QueuedPair {}

impl PartialOrd for QueuedPair {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.key_cmp(other))
    }
}

impl Ord for QueuedPair {
    fn cmp(&self, other: &Self) -> Ordering {
        self.key_cmp(other)
    }
}

// Equal or nearly equal bounds can otherwise put the entire Cartesian leaf
// product into the queue before the first leaf is visited. Spill to the
// original bounded DFS stack until that subtree is consumed.
const PROXIMITY_QUEUE_LIMIT: usize = 1_024;

/// Queues child pairs whose lower bound does not already exceed the witness
/// bound (a pruned child is counted as visited, exactly like a popped one).
fn queue_node_pairs<const N: usize>(
    heap: &mut BinaryHeap<QueuedPair>,
    stack: &mut Vec<NodePair>,
    pairs: [(u32, u32); N],
    context: ProximityTraversalContext<'_, '_>,
    shared_frame: bool,
    upper: f64,
    node_pair_tests: &mut usize,
) -> ProximityResult<()> {
    let spill = heap.len() + N > PROXIMITY_QUEUE_LIMIT;
    if !spill && heap.len() + N > heap.capacity() {
        let capacity = (heap.capacity() * 2).max(heap.len() + N).min(PROXIMITY_QUEUE_LIMIT);
        heap.try_reserve_exact(capacity - heap.len())
            .map_err(|_| ProximityError::AllocationFailed {
                context: "proximity traversal queue",
            })?;
    }
    let quartet = if N == 4 {
        let boxes = |first: Bounds64, last: Bounds64, transform: Affine64| {
            if shared_frame { [first, last] } else { [transform.transform_bounds(first), transform.transform_bounds(last)] }
        };
        let a = boxes(context.a.prepared.nodes[pairs[0].0 as usize].bounds, context.a.prepared.nodes[pairs[3].0 as usize].bounds, context.common_from_a);
        let b = boxes(context.b.prepared.nodes[pairs[0].1 as usize].bounds, context.b.prepared.nodes[pairs[3].1 as usize].bounds, context.common_from_b);
        quartet_lower(&a, &b)
    } else {
        [0.0; 4]
    };
    for (i, (node_a, node_b)) in pairs.into_iter().enumerate() {
        let lower = if N == 4 {
            quartet[i]
        } else if shared_frame {
            context.a.prepared.nodes[node_a as usize].bounds.squared_distance_lower_fast(context.b.prepared.nodes[node_b as usize].bounds)
        } else {
            node_pair_lower(node_a, node_b, context.a, context.b, context.common_from_a, context.common_from_b)
        };
        if lower > upper {
            *node_pair_tests = node_pair_tests.saturating_add(1);
            continue;
        }
        let pair = NodePair {
            a: node_a,
            b: node_b,
            lower,
        };
        if spill {
            stack.push(pair);
        } else {
            heap.push(QueuedPair(pair));
        }
    }
    Ok(())
}

fn quartet_lower(a: &[Bounds64; 2], b: &[Bounds64; 2]) -> [f64; 4] {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the run-time feature check covers the complete four-lane call.
        return unsafe { quartet_lower_avx2(a, b) };
    }
    let ma = a.map(Bounds64::magnitude);
    let mb = b.map(Bounds64::magnitude);
    std::array::from_fn(|i| a[i / 2].squared_distance_with_magnitude(b[i % 2], ma[i / 2] + mb[i % 2]))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quartet_lower_avx2(a: &[Bounds64; 2], b: &[Bounds64; 2]) -> [f64; 4] {
    use glam::DVec4;
    let aa = |x, y| DVec4::new(x, x, y, y);
    let bb = |x, y| DVec4::new(x, y, x, y);
    let term = |axis: usize| {
        let amin = aa(a[0].minimum[axis], a[1].minimum[axis]);
        let amax = aa(a[0].maximum[axis], a[1].maximum[axis]);
        let bmin = bb(b[0].minimum[axis], b[1].minimum[axis]);
        let bmax = bb(b[0].maximum[axis], b[1].maximum[axis]);
        let magnitude = amin.abs().max(amax.abs()) + bmin.abs().max(bmax.abs());
        let allowance = magnitude * (64.0 * f64::EPSILON) + DVec4::splat(f64::from_bits(128));
        let gap = ((bmin - amax).max(amin - bmax) - allowance).max(DVec4::ZERO);
        gap * gap
    };
    (term(0) + term(1) + term(2)).to_array().map(|squared| {
        if squared < f64::MIN_POSITIVE { 0.0 } else { squared * (1.0 - 8.0 * f64::EPSILON) }
    })
}

fn node_pair_lower(
    node_a: u32,
    node_b: u32,
    a: ProximityInstance<'_>,
    b: ProximityInstance<'_>,
    common_from_a: Affine64,
    common_from_b: Affine64,
) -> f64 {
    common_from_a
        .transform_bounds(a.prepared.nodes[node_a as usize].bounds)
        .squared_distance_lower_fast(
            common_from_b.transform_bounds(b.prepared.nodes[node_b as usize].bounds),
        )
}

fn push_node_pairs_near_first<const N: usize>(
    stack: &mut Vec<NodePair>,
    pairs: [(u32, u32); N],
    a: ProximityInstance<'_>,
    b: ProximityInstance<'_>,
    common_from_a: Affine64,
    common_from_b: Affine64,
) {
    let mut pairs = pairs.map(|(node_a, node_b)| NodePair {
        a: node_a,
        b: node_b,
        lower: node_pair_lower(node_a, node_b, a, b, common_from_a, common_from_b),
    });
    pairs.sort_unstable_by(|left, right| {
        right
            .lower
            .total_cmp(&left.lower)
            .then_with(|| right.a.cmp(&left.a))
            .then_with(|| right.b.cmp(&left.b))
    });
    stack.extend(pairs);
}

/// Enclose the coordinate separation of any pair of rounded feature witnesses
/// capable of tying the incumbent. Each barycentric or segment interpolation can
/// leave its vertex interval by 64 eps of coordinate magnitude (see Bounds64).
fn rounded_witness_radius(upper: f64, coordinate_bound: f64) -> f64 {
    let allowance = coordinate_bound * (256.0 * f64::EPSILON) + f64::from_bits(512);
    (upper.sqrt().next_up() + allowance).next_up()
}

/// Conservative feature enclosures for paid pairs. The native x86 kernel
/// shares one rounding allowance across all subfeatures of the two triangles.
/// The scalar path projects features on the selected Cartesian axis.
#[derive(Clone, Copy, Default)]
struct FeatureAxis {
    #[cfg(target_arch = "x86_64")]
    box_a: Bounds64,
    #[cfg(target_arch = "x86_64")]
    box_b: Bounds64,
    #[cfg(target_arch = "x86_64")]
    allowance: DVec3,
    #[cfg(target_arch = "x86_64")]
    upper: f64,
    #[cfg(not(target_arch = "x86_64"))]
    a: [f64; 3],
    #[cfg(not(target_arch = "x86_64"))]
    b: [f64; 3],
    #[cfg(not(target_arch = "x86_64"))]
    a_max: f64,
    #[cfg(not(target_arch = "x86_64"))]
    b_min: f64,
}

impl FeatureAxis {
    #[cfg(target_arch = "x86_64")]
    fn new(_: [DVec3; 3], _: [DVec3; 3], box_a: Bounds64, box_b: Bounds64, upper: f64) -> Self {
        let allowance = (box_a.magnitude() + box_b.magnitude()) * (64.0 * f64::EPSILON)
            + DVec3::splat(f64::from_bits(128));
        Self { box_a, box_b, allowance, upper }
    }

    #[cfg(not(target_arch = "x86_64"))]
    fn new(a: [DVec3; 3], b: [DVec3; 3], box_a: Bounds64, box_b: Bounds64, _: f64) -> Self {
        let forward = box_b.minimum - box_a.maximum;
        let reverse = box_a.minimum - box_b.maximum;
        let gap = forward.max(reverse);
        let axis = if gap.x >= gap.y && gap.x >= gap.z { 0 } else if gap.y >= gap.z { 1 } else { 2 };
        if forward[axis] >= reverse[axis] {
            Self { a: a.map(|v| v[axis]), b: b.map(|v| v[axis]), a_max: box_a.maximum[axis], b_min: box_b.minimum[axis] }
        } else {
            Self { a: a.map(|v| -v[axis]), b: b.map(|v| -v[axis]), a_max: -box_a.minimum[axis], b_min: -box_b.maximum[axis] }
        }
    }
}

fn triangle_pair_distance(
    triangle_a: Triangle64,
    triangle_b: Triangle64,
    common_from_a: Affine64,
    common_from_b: Affine64,
    guaranteed_disjoint: bool,
) -> PairCandidate {
    let a = triangle_a.transformed(common_from_a);
    let b = triangle_b.transformed(common_from_b);
    triangle_pair_distance_transformed(triangle_a, triangle_b, a, b, guaranteed_disjoint)
}

fn triangle_pair_distance_transformed(
    triangle_a: Triangle64,
    triangle_b: Triangle64,
    a: [DVec3; 3],
    b: [DVec3; 3],
    guaranteed_disjoint: bool,
) -> PairCandidate {
    #[cfg(all(test, not(target_arch = "wasm32")))]
    kernel_profile_tests::trace_pair(triangle_a, triangle_b, a, b, guaranteed_disjoint);
    let edges = [(0, 1), (1, 2), (2, 0)];
    let mut intersection: Option<PairCandidate> = None;
    if !guaranteed_disjoint {
        for &(first, second) in &edges {
            if let Some((parameter, barycentric_b)) =
                segment_triangle_intersection(a[first], a[second], b)
            {
                let mut barycentric_a = [0.0; 3];
                barycentric_a[first] = 1.0 - parameter;
                barycentric_a[second] = parameter;
                let position = a[first].lerp(a[second], parameter);
                let candidate = PairCandidate {
                    squared_distance: 0.0,
                    triangle_a: triangle_a.index,
                    triangle_b: triangle_b.index,
                    local_a: position,
                    local_b: position,
                    barycentric_a,
                    barycentric_b,
                };
                if intersection.is_none_or(|best| candidate.precedes(best)) {
                    intersection = Some(candidate);
                }
            }
            if let Some((parameter, barycentric_a)) =
                segment_triangle_intersection(b[first], b[second], a)
            {
                let mut barycentric_b = [0.0; 3];
                barycentric_b[first] = 1.0 - parameter;
                barycentric_b[second] = parameter;
                let position = b[first].lerp(b[second], parameter);
                let candidate = PairCandidate {
                    squared_distance: 0.0,
                    triangle_a: triangle_a.index,
                    triangle_b: triangle_b.index,
                    local_a: position,
                    local_b: position,
                    barycentric_a,
                    barycentric_b,
                };
                if intersection.is_none_or(|best| candidate.precedes(best)) {
                    intersection = Some(candidate);
                }
            }
        }
        if let Some(intersection) = intersection {
            return intersection;
        }
    }
    let best = pair_from_point_triangle(
        a[0],
        [1.0, 0.0, 0.0],
        b,
        triangle_a.index,
        triangle_b.index,
        true,
    );
    closest_pair_features::<false>(triangle_a.index, triangle_b.index, a, b, best, FeatureAxis::default(), 0.0)
}

/// Tests the lower distance from a feature box using the original incumbent.
#[cfg(target_arch = "x86_64")]
fn feature_beyond_upper(gap: DVec3, envelope: &FeatureAxis) -> bool {
    // Each subfeature's coordinate magnitude is bounded by the full
    // triangle. This is the same downward squared bound as the leaf test,
    // with a possibly larger allowance and thus a weaker rejection.
    let squared = (gap - envelope.allowance).max(DVec3::ZERO).length_squared();
    squared >= f64::MIN_POSITIVE && squared * (1.0 - 8.0 * f64::EPSILON) > envelope.upper
}

fn closest_pair_features<const BOUNDED: bool>(
    triangle_a: u32, triangle_b: u32, a: [DVec3; 3], b: [DVec3; 3],
    mut best: PairCandidate, axis: FeatureAxis, radius: f64,
) -> PairCandidate {
    #[cfg(target_arch = "x86_64")]
    let _ = radius;
    let edges = [(0, 1), (1, 2), (2, 0)];
    for (index, barycentric) in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        .into_iter()
        .enumerate()
        .skip(usize::from(!BOUNDED))
    {
        #[cfg(target_arch = "x86_64")]
        if BOUNDED && feature_beyond_upper((axis.box_b.minimum - a[index]).max(a[index] - axis.box_b.maximum), &axis) {
            continue;
        }
        #[cfg(not(target_arch = "x86_64"))]
        if BOUNDED && axis.b_min - axis.a[index] > radius {
            continue;
        }
        let candidate = pair_from_point_triangle(
            a[index],
            barycentric,
            b,
            triangle_a,
            triangle_b,
            true,
        );
        if candidate.precedes(best) {
            best = candidate;
        }
    }
    for (index, barycentric) in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        .into_iter()
        .enumerate()
    {
        #[cfg(target_arch = "x86_64")]
        if BOUNDED && feature_beyond_upper((axis.box_a.minimum - b[index]).max(b[index] - axis.box_a.maximum), &axis) {
            continue;
        }
        #[cfg(not(target_arch = "x86_64"))]
        if BOUNDED && axis.b[index] - axis.a_max > radius {
            continue;
        }
        let candidate = pair_from_point_triangle(
            b[index],
            barycentric,
            a,
            triangle_a,
            triangle_b,
            false,
        );
        if candidate.precedes(best) {
            best = candidate;
        }
    }
    for &(a0, a1) in &edges {
        #[cfg(target_arch = "x86_64")]
        let (a_min, a_max) = (a[a0].min(a[a1]), a[a0].max(a[a1]));
        for &(b0, b1) in &edges {
            #[cfg(target_arch = "x86_64")]
            if BOUNDED {
                let gap = (b[b0].min(b[b1]) - a_max).max(a_min - b[b0].max(b[b1]));
                if feature_beyond_upper(gap, &axis) {
                    continue;
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            if BOUNDED && axis.b[b0].min(axis.b[b1]) - axis.a[a0].max(axis.a[a1]) > radius {
                continue;
            }
            let (parameter_a, parameter_b) = closest_segment_parameters(a[a0], a[a1], b[b0], b[b1]);
            let local_a = a[a0].lerp(a[a1], parameter_a);
            let local_b = b[b0].lerp(b[b1], parameter_b);
            let mut barycentric_a = [0.0; 3];
            barycentric_a[a0] = 1.0 - parameter_a;
            barycentric_a[a1] = parameter_a;
            let mut barycentric_b = [0.0; 3];
            barycentric_b[b0] = 1.0 - parameter_b;
            barycentric_b[b1] = parameter_b;
            let candidate = PairCandidate {
                squared_distance: squared_distance(local_a, local_b),
                triangle_a,
                triangle_b,
                local_a,
                local_b,
                barycentric_a,
                barycentric_b,
            };
            if candidate.precedes(best) {
                best = candidate;
            }
        }
    }
    best
}

fn segment_triangle_intersection(
    segment_a: DVec3,
    segment_b: DVec3,
    triangle: [DVec3; 3],
) -> Option<(f64, [f64; 3])> {
    // Min/max select exact materialized endpoints: disjoint convex AABBs
    // cannot intersect. Do this before conditioning/cancellation can round a
    // nearly endpoint-plane parameter onto the endpoint and produce projected
    // barycentrics for a point which is still outside the triangle's plane.
    let triangle_minimum = triangle[0].min(triangle[1]).min(triangle[2]);
    let triangle_maximum = triangle[0].max(triangle[1]).max(triangle[2]);
    if segment_a.min(segment_b).cmpgt(triangle_maximum).any()
        || triangle_minimum.cmpgt(segment_a.max(segment_b)).any()
    {
        return None;
    }
    let origin = triangle[0];
    let segment_a = segment_a - origin;
    let segment_b = segment_b - origin;
    let triangle_b = triangle[1] - origin;
    let triangle_c = triangle[2] - origin;
    let triangle_scale = triangle_b.abs().max(triangle_c.abs()).max_element();
    if triangle_scale == 0.0 || !triangle_scale.is_finite() {
        return None;
    }
    let b = triangle_b / triangle_scale;
    let c = triangle_c / triangle_scale;
    let normal = b.cross(c);
    if normal.length_squared() == 0.0 {
        return None;
    }
    // Condition segment and triangle independently. A shared global scale can
    // make a valid subnormal-size face disappear beside a world-scale segment.
    let segment_scale = segment_a.abs().max(segment_b.abs()).max_element();
    if segment_scale == 0.0 || !segment_scale.is_finite() {
        return None;
    }
    let p = segment_a / segment_scale;
    let q = segment_b / segment_scale;
    let direction = q - p;
    let denominator = normal.dot(direction);
    if denominator == 0.0 {
        return None;
    }
    let parameter = -normal.dot(p) / denominator;
    if !(0.0..=1.0).contains(&parameter) {
        return None;
    }
    let hit = (p + direction * parameter) * (segment_scale / triangle_scale);
    let barycentric = dominant_axis_barycentric(DVec3::ZERO, b, c, hit)?;
    // Comparisons such as `weight < 0` do not reject NaN. Extreme but finite
    // accepted scales can overflow the projected hit arithmetic; never turn
    // invalid weights into a fabricated zero-distance intersection through
    // normalize_barycentric's fallback vertex.
    if !barycentric
        .into_iter()
        .all(|weight| weight.is_finite() && weight >= 0.0)
    {
        return None;
    }
    Some((parameter, normalize_barycentric(barycentric)))
}

fn pair_from_point_triangle(
    point: DVec3,
    point_barycentric: [f64; 3],
    triangle: [DVec3; 3],
    triangle_a: u32,
    triangle_b: u32,
    point_is_a: bool,
) -> PairCandidate {
    let triangle_barycentric = closest_triangle_barycentric(point, triangle);
    let triangle_point = barycentric_position(triangle, triangle_barycentric);
    let (local_a, local_b, barycentric_a, barycentric_b) = if point_is_a {
        (
            point,
            triangle_point,
            point_barycentric,
            triangle_barycentric,
        )
    } else {
        (
            triangle_point,
            point,
            triangle_barycentric,
            point_barycentric,
        )
    };
    PairCandidate {
        squared_distance: squared_distance(local_a, local_b),
        triangle_a,
        triangle_b,
        local_a,
        local_b,
        barycentric_a,
        barycentric_b,
    }
}

fn closest_triangle_barycentric(point: DVec3, triangle: [DVec3; 3]) -> [f64; 3] {
    let [a, b, c] = triangle;
    let ab = b - a;
    let ac = c - a;
    let triangle_scale = ab.abs().max(ac.abs()).max_element();
    if triangle_scale > 0.0 && triangle_scale.is_finite() {
        let normalized_b = ab / triangle_scale;
        let normalized_c = ac / triangle_scale;
        let normal = normalized_b.cross(normalized_c);
        let normal_squared = normal.length_squared();
        if normal_squared > 0.0 && normal_squared.is_finite() {
            let point_scaled = (point - a) / triangle_scale;
            let projected = point_scaled - normal * (normal.dot(point_scaled) / normal_squared);
            if let Some(barycentric) =
                dominant_axis_barycentric(DVec3::ZERO, normalized_b, normalized_c, projected)
                && barycentric.into_iter().all(|weight| weight >= 0.0)
            {
                return normalize_barycentric(barycentric);
            }
        }
    }

    // Outside the projected face, or for an exactly degenerate facet, the
    // closest feature is one of its three closed segments. Fixed edge order is
    // the deterministic tie break for coincident/duplicate features.
    closest_triangle_edge_barycentric(point, triangle)
}

fn closest_triangle_edge_barycentric(point: DVec3, triangle: [DVec3; 3]) -> [f64; 3] {
    let [a, b, c] = triangle;
    let candidates = [
        closest_point_segment_barycentric(point, a, b, 0, 1),
        closest_point_segment_barycentric(point, b, c, 1, 2),
        closest_point_segment_barycentric(point, c, a, 2, 0),
    ];
    // Score each closed-edge witness once instead of re-scoring the current
    // winner in min_by. Keep the original arithmetic and first-edge tie break.
    let mut best = candidates[0];
    let mut best_distance = squared_distance(point, barycentric_position(triangle, best));
    for candidate in candidates.into_iter().skip(1) {
        let distance = squared_distance(point, barycentric_position(triangle, candidate));
        if distance.total_cmp(&best_distance).is_lt() {
            best = candidate;
            best_distance = distance;
        }
    }
    best
}

fn dominant_axis_barycentric(a: DVec3, b: DVec3, c: DVec3, point: DVec3) -> Option<[f64; 3]> {
    let ab = b - a;
    let ac = c - a;
    let ap = point - a;
    let normal = ab.cross(ac).abs();
    let axis = if normal.y > normal.x && normal.y >= normal.z {
        1
    } else if normal.z > normal.x && normal.z > normal.y {
        2
    } else {
        0
    };
    let project = |value: DVec3| match axis {
        0 => [value.y, value.z],
        1 => [value.x, value.z],
        _ => [value.x, value.y],
    };
    let ab = project(ab);
    let ac = project(ac);
    let ap = project(ap);
    let cross = |left: [f64; 2], right: [f64; 2]| left[0] * right[1] - left[1] * right[0];
    let denominator = cross(ab, ac);
    if denominator == 0.0 || !denominator.is_finite() {
        return None;
    }
    let second = cross(ap, ac) / denominator;
    let third = cross(ab, ap) / denominator;
    Some([1.0 - second - third, second, third])
}

fn closest_point_segment_barycentric(
    point: DVec3,
    a: DVec3,
    b: DVec3,
    index_a: usize,
    index_b: usize,
) -> [f64; 3] {
    let edge = b - a;
    let scale = edge.abs().max_element();
    let parameter = if scale > 0.0 && scale.is_finite() {
        let edge = edge / scale;
        let denominator = edge.length_squared();
        (((point - a) / scale).dot(edge) / denominator).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut barycentric = [0.0; 3];
    barycentric[index_a] = 1.0 - parameter;
    barycentric[index_b] = parameter;
    barycentric
}

fn closest_segment_parameters(p1: DVec3, q1: DVec3, p2: DVec3, q2: DVec3) -> (f64, f64) {
    let scale = (q1 - p1)
        .abs()
        .max((p2 - p1).abs())
        .max((q2 - p1).abs())
        .max_element();
    if scale > 0.0 && scale.is_finite() {
        return closest_segment_parameters_raw(
            DVec3::ZERO,
            (q1 - p1) / scale,
            (p2 - p1) / scale,
            (q2 - p1) / scale,
        );
    }
    closest_segment_parameters_raw(p1, q1, p2, q2)
}

fn closest_segment_parameters_raw(p1: DVec3, q1: DVec3, p2: DVec3, q2: DVec3) -> (f64, f64) {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.length_squared();
    let e = d2.length_squared();
    if a == 0.0 && e == 0.0 {
        return (0.0, 0.0);
    }
    if a == 0.0 {
        return (0.0, (d2.dot(r) / e).clamp(0.0, 1.0));
    }
    let c = d1.dot(r);
    if e == 0.0 {
        return ((-c / a).clamp(0.0, 1.0), 0.0);
    }
    let b = d1.dot(d2);
    let f = d2.dot(r);
    let denominator = a * e - b * b;
    let mut first = if denominator > 0.0 {
        ((b * f - c * e) / denominator).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut second = (b * first + f) / e;
    if second < 0.0 {
        second = 0.0;
        first = (-c / a).clamp(0.0, 1.0);
    } else if second > 1.0 {
        second = 1.0;
        first = ((b - c) / a).clamp(0.0, 1.0);
    }
    (first, second)
}

fn barycentric_position(triangle: [DVec3; 3], barycentric: [f64; 3]) -> DVec3 {
    triangle[0] * barycentric[0] + triangle[1] * barycentric[1] + triangle[2] * barycentric[2]
}

fn normalize_barycentric(mut barycentric: [f64; 3]) -> [f64; 3] {
    for value in &mut barycentric {
        if *value < 0.0 && *value > -64.0 * f64::EPSILON {
            *value = 0.0;
        }
        if *value > 1.0 && *value < 1.0 + 64.0 * f64::EPSILON {
            *value = 1.0;
        }
    }
    let sum = barycentric.iter().sum::<f64>();
    if sum != 0.0 && sum.is_finite() {
        barycentric.map(|value| value / sum)
    } else {
        [1.0, 0.0, 0.0]
    }
}

fn squared_distance(a: DVec3, b: DVec3) -> f64 {
    (a - b).length_squared().max(0.0)
}

fn robust_length(vector: DVec3) -> f64 {
    let scale = vector.abs().max_element();
    if scale == 0.0 {
        0.0
    } else if scale.is_finite() {
        scale * (vector / scale).length()
    } else {
        f64::INFINITY
    }
}

fn squared_distance_upper(a: DVec3, b: DVec3) -> f64 {
    let delta = (a - b).abs();
    let mut result = 0.0_f64;
    for value in [delta.x, delta.y, delta.z] {
        let outward = value.next_up();
        result = (result + (outward * outward).next_up()).next_up();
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

#[derive(Clone, Copy)]
struct PointProjection {
    squared_distance: f64,
    triangle: u32,
    position: DVec3,
}

impl PointProjection {
    fn precedes(self, other: Self) -> bool {
        self.squared_distance
            .total_cmp(&other.squared_distance)
            .then_with(|| self.triangle.cmp(&other.triangle))
            == Ordering::Less
    }
}

/// Exhaustive closest point with the traversal seeded by the triangle at
/// storage index `seed`. Any seed yields the same projection: the result is
/// the minimum of the same per-triangle arithmetic under the
/// `(distance, source id)` order, and boxes only prune when their
/// conservative lower bound strictly exceeds the current witness bound.
fn closest_point_transformed_from(
    prepared: &PreparedProximityMesh,
    transform: Affine64,
    point: DVec3,
    seed: usize,
) -> PointProjection {
    let first = prepared.triangles[seed];
    let first_vertices = first.transformed(transform);
    let barycentric = closest_triangle_barycentric(point, first_vertices);
    let position = barycentric_position(first_vertices, barycentric);
    let mut best = PointProjection {
        squared_distance: squared_distance(point, position),
        triangle: first.index,
        position,
    };
    let point_bounds = Bounds64 { minimum: point, maximum: point };
    let mut upper = squared_distance_upper(point, best.position);
    let mut stack = SmallVec::<[(u32, f64); 64]>::new();
    stack.push((prepared.root, 0.0));
    while let Some((node_index, lower)) = stack.pop() {
        if lower > upper {
            continue;
        }
        let node = prepared.nodes[node_index as usize];
        if node.is_leaf() {
            let start = node.start as usize;
            let end = start + node.count as usize;
            for triangle in prepared.triangles[start..end].iter().copied() {
                if triangle.index == first.index
                    || transform.transform_bounds(triangle.bounds).squared_distance_lower_fast(point_bounds) > upper
                {
                    continue;
                }
                let vertices = triangle.transformed(transform);
                let barycentric = closest_triangle_barycentric(point, vertices);
                let position = barycentric_position(vertices, barycentric);
                let candidate = PointProjection {
                    squared_distance: squared_distance(point, position),
                    triangle: triangle.index,
                    position,
                };
                if candidate.precedes(best) {
                    best = candidate;
                    upper = squared_distance_upper(point, best.position);
                }
            }
        } else {
            let left = prepared.nodes[node.left as usize];
            let right = prepared.nodes[node.right as usize];
            let left_distance = transform
                .transform_bounds(left.bounds)
                .squared_distance_lower_fast(point_bounds);
            let right_distance = transform
                .transform_bounds(right.bounds)
                .squared_distance_lower_fast(point_bounds);
            if left_distance <= right_distance {
                if right_distance <= upper { stack.push((node.right, right_distance)); }
                if left_distance <= upper { stack.push((node.left, left_distance)); }
            } else {
                if left_distance <= upper { stack.push((node.left, left_distance)); }
                if right_distance <= upper { stack.push((node.right, right_distance)); }
            }
        }
    }
    best
}

#[derive(Clone, Copy)]
struct SampleEvaluation {
    distance: f64,
    area_weight: f64,
}

fn directed_fidelity(
    source: ProximityInstance<'_>,
    target: ProximityInstance<'_>,
    options: SurfaceFidelityOptions,
) -> ProximityResult<DirectedSurfaceFidelity> {
    let subdivisions = usize::try_from(options.subdivisions_per_edge)
        .map_err(|_| ProximityError::SampleCountOverflow)?;
    if subdivisions == 0 {
        return Err(ProximityError::InvalidSubdivisions);
    }
    let samples_per_triangle = subdivisions
        .checked_mul(subdivisions)
        .ok_or(ProximityError::SampleCountOverflow)?;
    let sample_count = source
        .prepared
        .triangles
        .len()
        .checked_mul(samples_per_triangle)
        .ok_or(ProximityError::SampleCountOverflow)?;
    if sample_count > options.maximum_samples {
        return Err(ProximityError::ResourceLimit {
            resource: "surface samples",
            required: sample_count,
            limit: options.maximum_samples,
        });
    }
    let triangle_count = source.prepared.triangles.len();
    let working_bytes = checked_bytes::<SampleEvaluation>(sample_count)?
        .checked_add(checked_bytes::<f64>(triangle_count)?)
        .ok_or(ProximityError::ResourceLimit {
            resource: "fidelity working bytes",
            required: usize::MAX,
            limit: options.maximum_working_bytes,
        })?;
    if working_bytes > options.maximum_working_bytes {
        return Err(ProximityError::ResourceLimit {
            resource: "fidelity working bytes",
            required: working_bytes,
            limit: options.maximum_working_bytes,
        });
    }

    let common_origin = source
        .transform
        .translation
        .min(target.transform.translation);
    let common_from_source = Affine64 {
        linear: source.transform.linear,
        translation: source.transform.translation - common_origin,
    };
    let common_from_target = Affine64 {
        linear: target.transform.linear,
        translation: target.transform.translation - common_origin,
    };
    let mut evaluations = try_vec_with_capacity(sample_count, "surface fidelity evaluations")?;
    evaluations.resize(
        sample_count,
        SampleEvaluation {
            distance: 0.0,
            area_weight: 0.0,
        },
    );
    let mut areas = try_vec_with_capacity(triangle_count, "surface fidelity areas")?;
    areas.resize(triangle_count, 0.0_f64);
    // Source triangles are processed in fixed chunks of consecutive source
    // ids. Inside a chunk each projection is seeded with the previous
    // sample's closest target triangle (spatially coherent strata), which
    // only shortens the exhaustive traversal. Areas are reduced afterwards in
    // source order, so every output bit is independent of the thread count.
    let evaluate_chunk = |chunk_index: usize,
                          evaluations: &mut [SampleEvaluation],
                          areas: &mut [f64]|
     -> f64 {
        let mut maximum_edge = 0.0_f64;
        let mut seed = 0_usize;
        let first_source = chunk_index * FIDELITY_CHUNK_TRIANGLES;
        for (offset, (area_slot, outputs)) in areas
            .iter_mut()
            .zip(evaluations.chunks_mut(samples_per_triangle))
            .enumerate()
        {
            let triangle = triangle_by_source_index(source.prepared, (first_source + offset) as u32);
            let world_triangle = triangle.transformed(common_from_source);
            let [a, b, c] = world_triangle;
            let doubled_area = robust_length((b - a).cross(c - a));
            let area = 0.5 * doubled_area;
            *area_slot = area;
            let area_weight = area / samples_per_triangle as f64;
            maximum_edge = maximum_edge
                .max(a.distance(b))
                .max(b.distance(c))
                .max(c.distance(a));
            evaluate_triangle_strata(outputs, subdivisions, |barycentric| {
                let position = common_from_source
                    .transform_point(barycentric_position(triangle.vertices, barycentric));
                let projection = closest_point_transformed_from(
                    target.prepared,
                    common_from_target,
                    position,
                    seed,
                );
                seed = target.prepared.source_to_storage[projection.triangle as usize] as usize;
                SampleEvaluation {
                    distance: projection.squared_distance.sqrt(),
                    area_weight,
                }
            });
        }
        maximum_edge
    };
    let evaluation_chunk = FIDELITY_CHUNK_TRIANGLES.min(triangle_count) * samples_per_triangle;
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    let maximum_edge = if sample_count >= PARALLEL_SAMPLE_THRESHOLD {
        evaluations
            .par_chunks_mut(evaluation_chunk)
            .zip(areas.par_chunks_mut(FIDELITY_CHUNK_TRIANGLES))
            .enumerate()
            .map(|(index, (evaluations, areas))| evaluate_chunk(index, evaluations, areas))
            .reduce(|| 0.0_f64, f64::max)
    } else {
        evaluations
            .chunks_mut(evaluation_chunk)
            .zip(areas.chunks_mut(FIDELITY_CHUNK_TRIANGLES))
            .enumerate()
            .map(|(index, (evaluations, areas))| evaluate_chunk(index, evaluations, areas))
            .fold(0.0_f64, f64::max)
    };
    #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
    let maximum_edge = evaluations
        .chunks_mut(evaluation_chunk)
        .zip(areas.chunks_mut(FIDELITY_CHUNK_TRIANGLES))
        .enumerate()
        .map(|(index, (evaluations, areas))| evaluate_chunk(index, evaluations, areas))
        .fold(0.0_f64, f64::max);
    let mut source_area = CompensatedSum::default();
    for &area in &areas {
        if !area.is_finite() {
            return Err(ProximityError::NonFiniteComputation);
        }
        source_area.add(area);
    }

    let total_area = source_area.total();
    let use_area_weights = total_area > 0.0 && total_area.is_finite();
    let mut weighted_distance = CompensatedSum::default();
    let mut weighted_squared = CompensatedSum::default();
    let mut total_weight = CompensatedSum::default();
    let mut maximum_distance = 0.0_f64;
    let mut positive_area_sample_count = 0_usize;
    for evaluation in evaluations {
        if !evaluation.distance.is_finite() {
            return Err(ProximityError::NonFiniteComputation);
        }
        let weight = if use_area_weights {
            // Normalize before multiplying by distance so a finite RMS does
            // not overflow through an avoidable area*distance^2 intermediate.
            evaluation.area_weight / total_area
        } else {
            1.0
        };
        positive_area_sample_count += usize::from(evaluation.area_weight > 0.0);
        weighted_distance.add(weight * evaluation.distance);
        weighted_squared.add(weight * evaluation.distance * evaluation.distance);
        total_weight.add(weight);
        maximum_distance = maximum_distance.max(evaluation.distance);
    }
    let total_weight = total_weight.total();
    if total_weight <= 0.0 || !total_weight.is_finite() {
        return Err(ProximityError::NonFiniteComputation);
    }
    let covering_radius = maximum_edge / subdivisions as f64;
    let upper = maximum_distance + covering_radius;
    if !upper.is_finite() {
        return Err(ProximityError::NonFiniteComputation);
    }
    let sampled_mean = weighted_distance.total() / total_weight;
    let sampled_rms = (weighted_squared.total() / total_weight).sqrt();
    if !total_area.is_finite()
        || !sampled_mean.is_finite()
        || !sampled_rms.is_finite()
        || !maximum_distance.is_finite()
        || !covering_radius.is_finite()
    {
        return Err(ProximityError::NonFiniteComputation);
    }
    Ok(DirectedSurfaceFidelity {
        sample_count,
        positive_area_sample_count,
        source_surface_area: total_area,
        sampled_chamfer_mean_distance: sampled_mean,
        sampled_chamfer_root_mean_square_distance: sampled_rms,
        hausdorff: DirectedHausdorffBounds {
            sampled_lower_bound: maximum_distance,
            covering_upper_bound: upper,
            source_covering_radius: covering_radius,
            certification: HausdorffCertification::CoveringRadiusUnderExactArithmetic,
        },
    })
}

fn evaluate_triangle_strata(
    output: &mut [SampleEvaluation],
    subdivisions: usize,
    mut evaluate: impl FnMut([f64; 3]) -> SampleEvaluation,
) {
    debug_assert_eq!(output.len(), subdivisions * subdivisions);
    let mut index = 0;
    let n = subdivisions as f64;
    let lattice = |i: usize, j: usize| [1.0 - (i + j) as f64 / n, i as f64 / n, j as f64 / n];
    let centroid = |points: [[f64; 3]; 3]| {
        normalize_barycentric(std::array::from_fn(|axis| {
            (points[0][axis] + points[1][axis] + points[2][axis]) / 3.0
        }))
    };
    for i in 0..subdivisions {
        for j in 0..(subdivisions - i) {
            let barycentric = centroid([lattice(i, j), lattice(i + 1, j), lattice(i, j + 1)]);
            output[index] = evaluate(barycentric);
            index += 1;
            if i + j + 1 < subdivisions {
                let barycentric =
                    centroid([lattice(i + 1, j), lattice(i + 1, j + 1), lattice(i, j + 1)]);
                output[index] = evaluate(barycentric);
                index += 1;
            }
        }
    }
}

fn combine_fidelity(
    a_to_b: DirectedSurfaceFidelity,
    b_to_a: DirectedSurfaceFidelity,
) -> SymmetricSurfaceFidelity {
    SymmetricSurfaceFidelity {
        sampled_symmetric_chamfer_mean_distance: 0.5
            * (a_to_b.sampled_chamfer_mean_distance + b_to_a.sampled_chamfer_mean_distance),
        sampled_symmetric_chamfer_root_mean_square_distance: (0.5
            * (a_to_b.sampled_chamfer_root_mean_square_distance.powi(2)
                + b_to_a.sampled_chamfer_root_mean_square_distance.powi(2)))
        .sqrt(),
        sampled_symmetric_hausdorff_lower_bound: a_to_b
            .hausdorff
            .sampled_lower_bound
            .max(b_to_a.hausdorff.sampled_lower_bound),
        covering_symmetric_hausdorff_upper_bound: a_to_b
            .hausdorff
            .covering_upper_bound
            .max(b_to_a.hausdorff.covering_upper_bound),
        a_to_b,
        b_to_a,
    }
}

#[derive(Default)]
struct CompensatedSum {
    sum: f64,
    compensation: f64,
}

impl CompensatedSum {
    fn add(&mut self, value: f64) {
        let tentative = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.compensation += (self.sum - tentative) + value;
        } else {
            self.compensation += (value - tentative) + self.sum;
        }
        self.sum = tentative;
    }

    fn total(&self) -> f64 {
        self.sum + self.compensation
    }
}

fn topology_indeterminacy(
    topology: &TopologyReport,
    operand_a: bool,
) -> Option<SignedSeparationIndeterminacy> {
    if topology.non_manifold_edges != 0 {
        return Some(if operand_a {
            SignedSeparationIndeterminacy::OperandANonManifold
        } else {
            SignedSeparationIndeterminacy::OperandBNonManifold
        });
    }
    if topology.boundary_edges != 0 {
        return Some(if operand_a {
            SignedSeparationIndeterminacy::OperandAOpen
        } else {
            SignedSeparationIndeterminacy::OperandBOpen
        });
    }
    if topology.orientation_conflicts != 0 {
        return Some(if operand_a {
            SignedSeparationIndeterminacy::OperandAInconsistentlyOriented
        } else {
            SignedSeparationIndeterminacy::OperandBInconsistentlyOriented
        });
    }
    if topology.degenerate_triangles != 0 {
        return Some(if operand_a {
            SignedSeparationIndeterminacy::OperandADegenerate
        } else {
            SignedSeparationIndeterminacy::OperandBDegenerate
        });
    }
    if topology.signed_volume == 0.0 || !topology.signed_volume.is_finite() {
        return Some(if operand_a {
            SignedSeparationIndeterminacy::OperandAZeroOrientedVolume
        } else {
            SignedSeparationIndeterminacy::OperandBZeroOrientedVolume
        });
    }
    None
}

fn component_representatives(mesh: &Mesh) -> ProximityResult<Vec<DVec3>> {
    // Reject an unsupported vertex-ID domain before reserving the union-find
    // arrays. A `Mesh` may contain unreferenced vertices above the u32 domain,
    // so discovering this while filling `parent` could otherwise attempt a
    // many-gigabyte allocation before returning the defined count error.
    let vertex_count = checked_vertex_count(mesh.vertex_count())?;
    let mut parent = try_vec_with_capacity(mesh.vertex_count(), "solid component parents")?;
    for vertex in 0..vertex_count {
        parent.push(vertex);
    }
    let mut referenced = try_vec_with_capacity(mesh.vertex_count(), "solid referenced vertices")?;
    referenced.resize(mesh.vertex_count(), false);
    for &[a, b, c] in mesh.triangles() {
        referenced[a as usize] = true;
        referenced[b as usize] = true;
        referenced[c as usize] = true;
        union_vertices(&mut parent, a, b);
        union_vertices(&mut parent, b, c);
    }
    let root_capacity = mesh
        .triangle_count()
        .saturating_mul(3)
        .min(mesh.vertex_count());
    let mut roots = try_vec_with_capacity(root_capacity, "solid component roots")?;
    for (vertex, &is_referenced) in referenced.iter().enumerate() {
        if is_referenced {
            let root = find_vertex(&mut parent, vertex as u32);
            roots.push((root, vertex as u32));
        }
    }
    roots.sort_unstable();
    roots.dedup_by_key(|entry| entry.0);
    let mut representatives =
        try_vec_with_capacity(roots.len(), "solid component representatives")?;
    for (_, vertex) in roots {
        representatives.push(point64(mesh.vertices()[vertex as usize]));
    }
    Ok(representatives)
}

fn checked_vertex_count(count: usize) -> ProximityResult<u32> {
    u32::try_from(count).map_err(|_| ProximityError::VertexCountOverflow { count })
}

fn find_vertex(parent: &mut [u32], mut vertex: u32) -> u32 {
    let mut root = vertex;
    while parent[root as usize] != root {
        root = parent[root as usize];
    }
    while parent[vertex as usize] != vertex {
        let next = parent[vertex as usize];
        parent[vertex as usize] = root;
        vertex = next;
    }
    root
}

fn union_vertices(parent: &mut [u32], a: u32, b: u32) {
    let root_a = find_vertex(parent, a);
    let root_b = find_vertex(parent, b);
    if root_a == root_b {
        return;
    }
    let (lower, higher) = if root_a < root_b {
        (root_a, root_b)
    } else {
        (root_b, root_a)
    };
    parent[higher as usize] = lower;
}

fn any_component_inside(
    source: ProximityInstance<'_>,
    target: ProximityInstance<'_>,
) -> ProximityResult<Option<bool>> {
    let representatives = source.prepared.component_representatives()?;
    let target_from_source = relative_instance_transform(target, source);
    let target_bounds = target.prepared.nodes[target.prepared.root as usize].bounds;
    let mut any_inside = false;
    for &representative in representatives {
        let target_local = target_from_source.transform_point(representative);
        // The topology gate has certified the target as a closed, consistently
        // oriented edge-manifold surface. Its winding number is exactly zero
        // outside the (outward-rounded) bounds of its vertices, so a point
        // strictly outside them is exterior without summing solid angles.
        if target_local.cmplt(target_bounds.minimum).any()
            || target_local.cmpgt(target_bounds.maximum).any()
        {
            continue;
        }
        match winding_location(target.prepared, target_local) {
            WindingLocation::Inside => any_inside = true,
            WindingLocation::Outside => {}
            WindingLocation::Ambiguous => return Ok(None),
        }
    }
    Ok(Some(any_inside))
}

fn relative_instance_transform(
    target: ProximityInstance<'_>,
    source: ProximityInstance<'_>,
) -> Affine64 {
    Affine64 {
        linear: target.inverse.linear * source.transform.linear,
        // Subtract translations before applying the inverse linear map. The
        // algebraically equivalent generic affine composition can erase this
        // delta after a huge common translation.
        translation: target.inverse.linear
            * (source.transform.translation - target.transform.translation),
    }
}

#[cfg(test)]
#[path = "proximity_numeric_feature_tests.rs"]
mod numeric_feature_tests;

#[cfg(test)]
#[path = "proximity_segment_conditioning_trial.rs"]
mod segment_conditioning_trial;

#[cfg(test)]
#[path = "proximity_edge_reduction_tests.rs"]
mod edge_reduction_tests;

#[cfg(test)]
#[path = "proximity_parallel_tests.rs"]
mod parallel_tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "proximity_kernel_profile_tests.rs"]
mod kernel_profile_tests;

#[cfg(test)]
mod internal_tests {
    use std::collections::BTreeMap;

    use super::*;

    #[test]
    fn within_pair_distance_order_preserves_full_comparator_and_first_feature_ties() {
        let fixed = [
            0.0,
            -0.0,
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            -f64::NAN,
            f64::from_bits(1),
            f64::from_bits(u64::MAX),
            1.0,
            -1.0,
        ];
        let mut state = 0x1234_5678_9abc_def0_u64;
        let mut distances = fixed.to_vec();
        for _ in 0..2_048 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            distances.push(f64::from_bits(state));
        }
        for ids in [(0, 0), (u32::MAX, 0), (1, u32::MAX)] {
            let candidate = |distance| PairCandidate {
                squared_distance: distance,
                triangle_a: ids.0,
                triangle_b: ids.1,
                local_a: DVec3::ZERO,
                local_b: DVec3::ONE,
                barycentric_a: [1.0, 0.0, 0.0],
                barycentric_b: [0.0, 1.0, 0.0],
            };
            for (index, &distance) in distances.iter().enumerate() {
                let first = candidate(distance);
                assert!(!first.precedes(first), "ties must keep first feature");
                for other in fixed
                    .into_iter()
                    .chain([distances[(index + 1) % distances.len()]])
                {
                    let second = candidate(other);
                    assert_eq!(
                        first
                            .squared_distance
                            .total_cmp(&second.squared_distance)
                            .is_lt(),
                        first.precedes(second)
                    );
                    assert_eq!(
                        second
                            .squared_distance
                            .total_cmp(&first.squared_distance)
                            .is_lt(),
                        second.precedes(first)
                    );
                }
            }
        }
    }

    // Freeze the pre-optimization projection arithmetic for future reuse trials.
    fn uncached_triangle_barycentric(point: DVec3, triangle: [DVec3; 3]) -> [f64; 3] {
        let [a, b, c] = triangle;
        let ab = b - a;
        let ac = c - a;
        let triangle_scale = ab.abs().max(ac.abs()).max_element();
        if triangle_scale > 0.0 && triangle_scale.is_finite() {
            let normalized_b = ab / triangle_scale;
            let normalized_c = ac / triangle_scale;
            let normal = normalized_b.cross(normalized_c);
            let normal_squared = normal.length_squared();
            if normal_squared > 0.0 && normal_squared.is_finite() {
                let point_scaled = (point - a) / triangle_scale;
                let projected = point_scaled - normal * (normal.dot(point_scaled) / normal_squared);
                if let Some(barycentric) =
                    dominant_axis_barycentric(DVec3::ZERO, normalized_b, normalized_c, projected)
                    && barycentric.into_iter().all(|weight| weight >= 0.0)
                {
                    return normalize_barycentric(barycentric);
                }
            }
        }
        [
            closest_point_segment_barycentric(point, a, b, 0, 1),
            closest_point_segment_barycentric(point, b, c, 1, 2),
            closest_point_segment_barycentric(point, c, a, 2, 0),
        ]
        .into_iter()
        .min_by(|left, right| {
            squared_distance(point, barycentric_position(triangle, *left)).total_cmp(
                &squared_distance(point, barycentric_position(triangle, *right)),
            )
        })
        .unwrap_or([1.0, 0.0, 0.0])
    }

    #[test]
    fn triangle_projection_matches_original_arithmetic_bitwise() {
        let mut state = 0x87fe_f20f_84c7_3bfd_u64;
        let mut next_coordinate = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 32) as i32 as f64) / 65_536.0
        };
        let mut triangles = vec![
            [DVec3::ZERO, DVec3::X, DVec3::Y],
            [DVec3::ZERO; 3],
            [DVec3::ZERO, DVec3::X, DVec3::X * 2.0],
            [DVec3::new(-0.0, 0.0, -0.0), DVec3::X, DVec3::Y],
            [DVec3::ZERO, DVec3::X * f32::MAX as f64, DVec3::Y * f32::MAX as f64],
            [DVec3::ZERO, DVec3::X * f32::from_bits(1) as f64,
                DVec3::Y * f32::from_bits(1) as f64],
            [DVec3::ZERO, DVec3::X * 1e30, DVec3::Y * 1e-30],
        ];
        for _ in 0..256 {
            triangles.push(std::array::from_fn(|_| {
                DVec3::new(next_coordinate(), next_coordinate(), next_coordinate())
            }));
        }
        for triangle in triangles {
            let points = [triangle[0], triangle[1], triangle[2],
                triangle[0] * 0.5 + triangle[1] * 0.25 + triangle[2] * 0.25,
                DVec3::ZERO, DVec3::new(-0.0, 0.0, -0.0),
                DVec3::new(next_coordinate(), next_coordinate(), next_coordinate())];
            for point in points {
                assert_eq!(closest_triangle_barycentric(point, triangle).map(f64::to_bits),
                    uncached_triangle_barycentric(point, triangle).map(f64::to_bits),
                    "triangle={triangle:?}, point={point:?}");
            }
        }
    }

    fn recurrence(triangles: usize, memo: &mut BTreeMap<usize, usize>) -> usize {
        if let Some(&leaves) = memo.get(&triangles) {
            return leaves;
        }
        let leaves = if triangles <= LEAF_TRIANGLES {
            1
        } else {
            recurrence(triangles / 2, memo) + recurrence(triangles - triangles / 2, memo)
        };
        memo.insert(triangles, leaves);
        leaves
    }

    #[test]
    fn constant_time_leaf_formula_matches_median_recurrence() {
        let mut memo = BTreeMap::new();
        for triangles in 1..=10_000 {
            assert_eq!(
                exact_median_leaf_count(triangles).unwrap(),
                recurrence(triangles, &mut memo),
                "triangles={triangles}"
            );
        }
        for triangles in [
            u16::MAX as usize,
            1_000_000,
            u32::MAX as usize - 1,
            u32::MAX as usize,
        ] {
            assert_eq!(
                exact_median_leaf_count(triangles).unwrap(),
                recurrence(triangles, &mut memo),
                "triangles={triangles}"
            );
        }
    }

    #[test]
    fn vertex_count_domain_is_checked_before_component_allocation() {
        assert_eq!(checked_vertex_count(0), Ok(0));
        assert_eq!(checked_vertex_count(u32::MAX as usize), Ok(u32::MAX));
        #[cfg(target_pointer_width = "64")]
        assert_eq!(
            checked_vertex_count(u32::MAX as usize + 1),
            Err(ProximityError::VertexCountOverflow {
                count: u32::MAX as usize + 1,
            })
        );
    }
}

#[derive(Clone, Copy)]
enum WindingLocation {
    Inside,
    Outside,
    Ambiguous,
}

/// Triangles per fixed solid-angle chunk. Chunks are summed independently
/// (compensated, in storage order) and combined in chunk order, so the winding
/// value does not depend on the thread count.
const WINDING_CHUNK_TRIANGLES: usize = 16_384;

/// Compensated solid-angle sum of one chunk, or `None` when the point
/// coincides with a vertex (or the arithmetic is not finite).
fn solid_angle_chunk(triangles: &[Triangle64], point: DVec3) -> Option<CompensatedSum> {
    let mut solid_angle = CompensatedSum::default();
    for triangle in triangles.iter().copied() {
        let mut a = triangle.vertices[0] - point;
        let mut b = triangle.vertices[1] - point;
        let mut c = triangle.vertices[2] - point;
        let scale = a.abs().max(b.abs()).max(c.abs()).max_element();
        if scale == 0.0 || !scale.is_finite() {
            return None;
        }
        a /= scale;
        b /= scale;
        c /= scale;
        let lengths = a.length() * b.length() * c.length();
        let denominator =
            lengths + a.dot(b) * c.length() + b.dot(c) * a.length() + c.dot(a) * b.length();
        let numerator = a.dot(b.cross(c));
        solid_angle.add(2.0 * numerator.atan2(denominator));
    }
    Some(solid_angle)
}

fn winding_location(prepared: &PreparedProximityMesh, point: DVec3) -> WindingLocation {
    let triangles = &prepared.triangles[..];
    let total = if triangles.len() <= WINDING_CHUNK_TRIANGLES {
        // One chunk: exactly the serial storage-order compensated sum.
        match solid_angle_chunk(triangles, point) {
            Some(sum) => sum.total(),
            None => return WindingLocation::Ambiguous,
        }
    } else {
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        let chunks: Vec<Option<CompensatedSum>> = triangles
            .par_chunks(WINDING_CHUNK_TRIANGLES)
            .map(|chunk| solid_angle_chunk(chunk, point))
            .collect();
        #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
        let chunks: Vec<Option<CompensatedSum>> = triangles
            .chunks(WINDING_CHUNK_TRIANGLES)
            .map(|chunk| solid_angle_chunk(chunk, point))
            .collect();
        let mut combined = CompensatedSum::default();
        for chunk in chunks {
            let Some(chunk) = chunk else {
                return WindingLocation::Ambiguous;
            };
            combined.add(chunk.sum);
            combined.add(chunk.compensation);
        }
        combined.total()
    };
    let winding = total / (4.0 * std::f64::consts::PI);
    if !winding.is_finite() {
        return WindingLocation::Ambiguous;
    }
    let magnitude = winding.abs();
    let nearest_integer = magnitude.round();
    if (magnitude - nearest_integer).abs() > WINDING_INTEGER_TOLERANCE {
        WindingLocation::Ambiguous
    } else if nearest_integer >= 1.0 {
        WindingLocation::Inside
    } else {
        WindingLocation::Outside
    }
}
