//! Conforming, provenance-preserving intersection arrangements on triangle meshes.
//!
//! Unlike a Boolean, an arrangement retains every source facet and embeds the
//! intersection geometry into both operand triangulations.  The output meshes
//! are world-space and keep every original vertex as an index-preserving
//! prefix.  Geometrically coincident but differently indexed triangle soups
//! are not welded together.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::mem::size_of;

use glam::{DVec3, Mat3, Mat4, Vec3};
use thiserror::Error;

use smallvec::SmallVec;

use crate::exact::implicit::{Point as ExactPoint, PointDef, TriangleWeights};
use crate::exact::predicates::{P3, dominant_axis, orient3d};
use crate::exact::triangulate::{LocalConstraint, triangulate};
use crate::exact::tritri::{Key, KeyKind, Support};
use crate::surface_split::{CutSegment, SurfaceFragment, SurfaceVertex, split_triangle_into};
use crate::{
    IntersectionError, IntersectionFeature, IntersectionOptions, IntersectionSegmentKind, Mesh,
    MeshAttributes, MeshCollider, MeshColliderInstance, MeshInstance, TriangleContactKind,
    TrianglePair,
};

/// Resource ceilings for arrangement-specific splitting and materialization.
/// Intersection discovery is independently bounded by
/// [`IntersectionOptions::limits`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArrangementLimits {
    pub max_constraint_references: usize,
    pub max_constraints_per_triangle: usize,
    /// Conservative number of pairwise planar-constraint comparisons.
    pub max_planar_pair_tests: u64,
    pub max_output_vertices_per_operand: usize,
    pub max_output_triangles_per_operand: usize,
    pub max_embedded_edges_per_operand: usize,
    pub max_provenance_records_per_operand: usize,
    /// Conservative logical bytes owned while materializing one operand.  It
    /// excludes the immutable inputs, prepared collider BVHs, and the bounded
    /// intersection graph used as the query input.
    pub max_workspace_bytes_per_operand: usize,
}

impl Default for ArrangementLimits {
    fn default() -> Self {
        Self {
            max_constraint_references: 16_000_000,
            max_constraints_per_triangle: 16_384,
            max_planar_pair_tests: 1_000_000_000,
            max_output_vertices_per_operand: 32_000_000,
            max_output_triangles_per_operand: 64_000_000,
            max_embedded_edges_per_operand: 32_000_000,
            max_provenance_records_per_operand: 128_000_000,
            #[cfg(target_arch = "wasm32")]
            max_workspace_bytes_per_operand: 512 * 1024 * 1024,
            #[cfg(not(target_arch = "wasm32"))]
            max_workspace_bytes_per_operand: 4 * 1024 * 1024 * 1024,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ArrangementOptions {
    pub intersection: IntersectionOptions,
    pub limits: ArrangementLimits,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArrangementOperand {
    A,
    B,
    SelfMesh,
}

#[derive(Debug, Error)]
pub enum ArrangementError {
    #[error(transparent)]
    Intersection(#[from] IntersectionError),
    #[error("arrangement {resource} requires {required}, exceeding its configured limit {limit}")]
    LimitExceeded {
        resource: &'static str,
        required: usize,
        limit: usize,
    },
    #[error(
        "arrangement planar work requires at least {required} comparisons, exceeding its configured limit {limit}"
    )]
    WorkLimitExceeded { required: u64, limit: u64 },
    #[error("arrangement {entity} count {count} cannot be represented by 32-bit IDs")]
    IndexOverflow { entity: &'static str, count: usize },
    #[error("arrangement allocation failed")]
    AllocationFailed,
    #[error("an intersection position cannot be represented as finite f32 output")]
    UnrepresentablePosition,
    #[error("cannot certify the materialized {operand:?} arrangement: {message}")]
    UncertifiableMaterialization {
        operand: ArrangementOperand,
        message: String,
    },
    #[error("failed to arrange {operand:?} source triangle {triangle}: {message}")]
    LocalTriangle {
        operand: ArrangementOperand,
        triangle: u32,
        message: String,
    },
    #[error(transparent)]
    Source(#[from] crate::Error),
}

pub type ArrangementResultValue<T> = Result<T, ArrangementError>;

/// One source occurrence of an arranged output vertex.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ArrangementVertexOccurrence {
    SourceVertex {
        vertex: u32,
    },
    SourceTriangle {
        triangle: u32,
        barycentric: [f64; 3],
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArrangementTriangleProvenance {
    pub source_triangle: u32,
    pub material_id: Option<u32>,
}

/// Contact provenance shared by embedded points and atomic edges.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum EmbeddedIntersectionSource {
    Contact {
        pair: TrianglePair,
        kind: TriangleContactKind,
    },
    CoplanarOverlapVertex {
        pair: TrianglePair,
        vertex: u32,
    },
    CoplanarOverlapEdge {
        pair: TrianglePair,
        edge: u32,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbeddedIntersectionPoint {
    pub vertex: u32,
    pub sources: Vec<EmbeddedIntersectionSource>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbeddedIntersectionEdge {
    /// Canonical ascending output vertex IDs.
    pub vertices: [u32; 2],
    pub sources: Vec<EmbeddedIntersectionSource>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ArrangedMesh {
    /// World-space f32 mesh with the source vertex prefix. Exact cuts on the
    /// same source facet that round to a common position share one output
    /// vertex. Their point and edge provenance retains every source contact.
    pub mesh: Mesh,
    /// Aligned with `mesh.vertices()`; one output vertex may occur on several
    /// source triangles or intersection records.
    pub vertex_provenance: Vec<Vec<ArrangementVertexOccurrence>>,
    /// Aligned with `mesh.triangles()`.
    pub triangle_provenance: Vec<ArrangementTriangleProvenance>,
    pub intersection_points: Vec<EmbeddedIntersectionPoint>,
    pub intersection_edges: Vec<EmbeddedIntersectionEdge>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArrangementDiagnostics {
    pub source_triangles_a: usize,
    pub source_triangles_b: usize,
    pub split_source_triangles_a: usize,
    pub split_source_triangles_b: usize,
    pub output_vertices_a: usize,
    pub output_vertices_b: usize,
    pub output_triangles_a: usize,
    pub output_triangles_b: usize,
    pub embedded_points_a: usize,
    pub embedded_points_b: usize,
    pub embedded_edges_a: usize,
    pub embedded_edges_b: usize,
    pub planar_pair_tests: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BinaryMeshArrangement {
    pub a: ArrangedMesh,
    pub b: ArrangedMesh,
    pub diagnostics: ArrangementDiagnostics,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SelfMeshArrangement {
    pub arranged: ArrangedMesh,
    /// Distinct arranged vertex IDs that represent the same exact
    /// self-intersection point on different indexed source sheets.
    ///
    /// This is an intersection-identity sidecar, not a geometric-proximity
    /// weld. Every group contains at least two sorted, unique vertex IDs, and
    /// the groups are sorted lexicographically.
    pub contact_vertex_equivalence: Vec<Vec<u32>>,
    pub diagnostics: ArrangementDiagnostics,
}

/// One-shot binary arrangement. Repeated queries should prepare both
/// [`MeshCollider`] values and call [`MeshColliderInstance::arrange_intersection`].
pub fn arrange_mesh_intersection(
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
    options: ArrangementOptions,
) -> ArrangementResultValue<BinaryMeshArrangement> {
    validate_mesh_counts(a.mesh, ArrangementOperand::A)?;
    validate_mesh_counts(b.mesh, ArrangementOperand::B)?;
    let collider_a = MeshCollider::new(a.mesh);
    let collider_b = MeshCollider::new(b.mesh);
    let instance_a = collider_a.instance(a.transform)?;
    let instance_b = collider_b.instance(b.transform)?;
    arrange_instances(instance_a, instance_b, options, false)
}

impl MeshColliderInstance<'_> {
    /// Embed the complete binary intersection while reusing both collider
    /// acceleration structures.
    pub fn arrange_intersection(
        self,
        other: MeshColliderInstance<'_>,
        options: ArrangementOptions,
    ) -> ArrangementResultValue<BinaryMeshArrangement> {
        arrange_instances(self, other, options, false)
    }

    /// Like [`Self::arrange_intersection`], for output where the shape counts
    /// more than the proof.
    ///
    /// `f32` output can put two different intersection points at one place,
    /// above all where the inputs are aligned with each other. The strict form
    /// refuses to answer then. This form lets such points share one output
    /// vertex, and an intersection segment between them has no output edge.
    /// Points merge only within the tolerance of the materializer. Where that
    /// is not enough, the placed meshes are rounded to `f32` first. Meshes that
    /// the strict form accepts come out the same.
    pub fn arrange_intersection_rounded(
        self,
        other: MeshColliderInstance<'_>,
        options: ArrangementOptions,
    ) -> ArrangementResultValue<BinaryMeshArrangement> {
        match arrange_instances(self, other, options, true) {
            Err(
                ArrangementError::UncertifiableMaterialization { .. }
                | ArrangementError::LocalTriangle { .. },
            ) if self.transform() != other.transform() => {}
            result => return result,
        }
        // Exact points need one common space, so both move there first.
        let placed = |instance: MeshColliderInstance<'_>| {
            instance.collider().mesh().transformed(instance.transform())
        };
        let (a, b) = (placed(self)?, placed(other)?);
        let (a, b) = (MeshCollider::new(&a), MeshCollider::new(&b));
        let (a, b) = (a.instance(Mat4::IDENTITY)?, b.instance(Mat4::IDENTITY)?);
        arrange_instances(a, b, options, true)
    }
}

impl MeshCollider {
    /// Embed self-intersection curves into one mesh. A disabled self filter is
    /// promoted to `DistinctTriangles`; contacts proven to be confined to an
    /// existing shared vertex or edge are removed after exact contact
    /// discovery. This retains overlap extending beyond shared topology.
    /// The two sheets receive distinct copies of newly embedded contact
    /// vertices, preserving disconnected and non-manifold source topology;
    /// source vertices already shared by index remain shared.
    pub fn arrange_self_intersection(
        &self,
        transform: Mat4,
        options: ArrangementOptions,
    ) -> ArrangementResultValue<SelfMeshArrangement> {
        self.arrange_self(transform, options, false)
    }

    /// Like [`Self::arrange_self_intersection`], but points that become one
    /// place in `f32` may share an output vertex; see
    /// [`MeshColliderInstance::arrange_intersection_rounded`].
    pub fn arrange_self_intersection_rounded(
        &self,
        transform: Mat4,
        options: ArrangementOptions,
    ) -> ArrangementResultValue<SelfMeshArrangement> {
        self.arrange_self(transform, options, true)
    }

    fn arrange_self(
        &self,
        transform: Mat4,
        mut options: ArrangementOptions,
        rounded: bool,
    ) -> ArrangementResultValue<SelfMeshArrangement> {
        if options.intersection.self_collision == crate::SelfCollisionFilter::Disabled {
            options.intersection.self_collision = crate::SelfCollisionFilter::DistinctTriangles;
        }
        let instance = self.instance(transform)?;
        arrange_self_instance(instance, options, rounded)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum PointKey {
    Graph {
        point: u32,
        sheet: u8,
    },
    Feature {
        feature_a: IntersectionFeature,
        feature_b: IntersectionFeature,
        disambiguator: Option<[u64; 3]>,
        sheet: u8,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum ExactContactKey {
    Graph(u32),
    Feature {
        feature_a: IntersectionFeature,
        feature_b: IntersectionFeature,
        disambiguator: Option<[u64; 3]>,
    },
    /// The unique zero-dimensional intersection of three transverse source
    /// triangle planes. Unlike a positional weld, this identity follows from
    /// the two pairwise intersection curves incident on each source sheet.
    TransverseTriple([u32; 3]),
}

impl PointKey {
    fn exact_contact(self) -> ExactContactKey {
        match self {
            Self::Graph { point, .. } => ExactContactKey::Graph(point),
            Self::Feature {
                feature_a,
                feature_b,
                disambiguator,
                ..
            } => ExactContactKey::Feature {
                feature_a,
                feature_b,
                disambiguator,
            },
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct TaggedPoint {
    key: PointKey,
    exact_position: [f64; 3],
    position: Vec3,
}

#[derive(Clone, Copy, Debug)]
struct TaggedConstraint {
    endpoints: [TaggedPoint; 2],
    source: EmbeddedIntersectionSource,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct EmbeddedEdgeRecord {
    vertices: [u32; 2],
    owner: u32,
    source: EmbeddedIntersectionSource,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct VertexSegmentSupport {
    owner: u32,
    vertex: u32,
    pair: TrianglePair,
}

#[derive(Clone, Debug, Default)]
struct TriangleInput {
    constraints: Vec<TaggedConstraint>,
    points: Vec<TaggedPoint>,
}

struct OperandInputs {
    triangles: Vec<TriangleInput>,
    point_sources: Vec<(PointKey, EmbeddedIntersectionSource)>,
    constraint_references: usize,
}

#[derive(Clone, Copy)]
struct SelfTopology<'a> {
    mesh: &'a Mesh,
    transform: Mat4,
    tolerance: f64,
    /// Exact graph points: existing topology is then decided by the
    /// points' exact source features instead of distances.
    exact: Option<&'a ExactGraph<'a>>,
}

impl SelfTopology<'_> {
    /// Exact features of graph point `point`, when it is exactly defined.
    fn exact_features(self, point: u32) -> Option<(IntersectionFeature, IntersectionFeature)> {
        let graph = self.exact?;
        graph.points.get(point as usize)?.as_ref()?;
        graph.feature(point)
    }

    fn point_is_existing_topology(self, pair: TrianglePair, point_id: u32, point: Vec3) -> bool {
        let left = self.mesh.triangles()[pair.triangle_a as usize];
        let right = self.mesh.triangles()[pair.triangle_b as usize];
        if let Some(features) = self.exact_features(point_id) {
            return matches!(
                features,
                (
                    IntersectionFeature::Vertex { vertex: first },
                    IntersectionFeature::Vertex { vertex: second },
                ) if first == second && left.contains(&first) && right.contains(&first)
            );
        }
        left.into_iter().any(|vertex| {
            right.contains(&vertex)
                && point.distance(transform_position(
                    self.transform,
                    Vec3::from(self.mesh.vertices()[vertex as usize]),
                )) as f64
                    <= materialization_tolerance(point, self.tolerance)
        })
    }

    fn segment_is_existing_topology(
        self,
        pair: TrianglePair,
        points: [u32; 2],
        start: Vec3,
        end: Vec3,
    ) -> bool {
        let left = self.mesh.triangles()[pair.triangle_a as usize];
        let right = self.mesh.triangles()[pair.triangle_b as usize];
        let mut shared = [u32::MAX; 3];
        let mut count = 0;
        for vertex in left {
            if right.contains(&vertex) {
                shared[count] = vertex;
                count += 1;
            }
        }
        if count != 2 {
            return false;
        }
        if let (Some(first), Some(second)) =
            (self.exact_features(points[0]), self.exact_features(points[1]))
        {
            let on_shared_edge = |feature: IntersectionFeature| match feature {
                IntersectionFeature::Vertex { vertex } => shared[..2].contains(&vertex),
                IntersectionFeature::Edge { vertices } => {
                    shared[..2].contains(&vertices[0]) && shared[..2].contains(&vertices[1])
                }
                IntersectionFeature::Triangle { .. } => false,
            };
            return [first.0, first.1, second.0, second.1]
                .into_iter()
                .all(on_shared_edge);
        }
        let edge = [shared[0], shared[1]].map(|vertex| {
            transform_position(
                self.transform,
                Vec3::from(self.mesh.vertices()[vertex as usize]),
            )
        });
        point_on_segment(start, edge[0], edge[1], self.tolerance)
            && point_on_segment(end, edge[0], edge[1], self.tolerance)
    }
}

fn touched_triangle_count(inputs: &OperandInputs) -> usize {
    inputs
        .triangles
        .iter()
        .filter(|input| !input.constraints.is_empty() || !input.points.is_empty())
        .count()
}

impl OperandInputs {
    fn new(triangle_count: usize, limits: ArrangementLimits) -> ArrangementResultValue<Self> {
        let required = triangle_count
            .checked_mul(size_of::<TriangleInput>())
            .ok_or(ArrangementError::AllocationFailed)?;
        check_limit(
            "workspace bytes per operand",
            required,
            limits.max_workspace_bytes_per_operand,
        )?;
        let mut triangles = Vec::new();
        triangles
            .try_reserve_exact(triangle_count)
            .map_err(|_| ArrangementError::AllocationFailed)?;
        triangles.resize_with(triangle_count, TriangleInput::default);
        Ok(Self {
            triangles,
            point_sources: Vec::new(),
            constraint_references: 0,
        })
    }

    fn add_point_source(
        &mut self,
        key: PointKey,
        source: EmbeddedIntersectionSource,
        limits: ArrangementLimits,
    ) -> ArrangementResultValue<()> {
        self.check_input_workspace(
            self.constraint_references,
            self.point_sources.len().saturating_add(1),
            limits,
        )?;
        try_push(&mut self.point_sources, (key, source))
    }

    fn add_point(
        &mut self,
        triangle: u32,
        point: TaggedPoint,
        source: EmbeddedIntersectionSource,
        limits: ArrangementLimits,
    ) -> ArrangementResultValue<()> {
        self.charge_constraint_reference(limits)?;
        let input =
            self.triangles
                .get_mut(triangle as usize)
                .ok_or(ArrangementError::IndexOverflow {
                    entity: "source triangle",
                    count: triangle as usize,
                })?;
        check_limit(
            "constraints on one source triangle",
            input
                .constraints
                .len()
                .saturating_add(input.points.len())
                .saturating_add(1),
            limits.max_constraints_per_triangle,
        )?;
        try_push(&mut input.points, point)?;
        self.add_point_source(point.key, source, limits)
    }

    fn add_constraint(
        &mut self,
        triangle: u32,
        constraint: TaggedConstraint,
        limits: ArrangementLimits,
    ) -> ArrangementResultValue<()> {
        self.charge_constraint_reference(limits)?;
        let input =
            self.triangles
                .get_mut(triangle as usize)
                .ok_or(ArrangementError::IndexOverflow {
                    entity: "source triangle",
                    count: triangle as usize,
                })?;
        check_limit(
            "constraints on one source triangle",
            input
                .constraints
                .len()
                .saturating_add(input.points.len())
                .saturating_add(1),
            limits.max_constraints_per_triangle,
        )?;
        try_push(&mut input.constraints, constraint)?;
        for endpoint in constraint.endpoints {
            self.add_point_source(endpoint.key, constraint.source, limits)?;
        }
        Ok(())
    }

    fn charge_constraint_reference(
        &mut self,
        limits: ArrangementLimits,
    ) -> ArrangementResultValue<()> {
        let required = self
            .constraint_references
            .checked_add(1)
            .ok_or(ArrangementError::AllocationFailed)?;
        check_limit(
            "constraint references",
            required,
            limits.max_constraint_references,
        )?;
        self.check_input_workspace(required, self.point_sources.len(), limits)?;
        self.constraint_references = required;
        Ok(())
    }

    fn check_input_workspace(
        &self,
        constraint_references: usize,
        point_sources: usize,
        limits: ArrangementLimits,
    ) -> ArrangementResultValue<()> {
        let required = self
            .triangles
            .len()
            .checked_mul(size_of::<TriangleInput>())
            .and_then(|bytes| {
                bytes.checked_add(constraint_references.checked_mul(size_of::<TaggedConstraint>())?)
            })
            .and_then(|bytes| {
                bytes.checked_add(
                    point_sources
                        .checked_mul(size_of::<(PointKey, EmbeddedIntersectionSource)>())?,
                )
            })
            .ok_or(ArrangementError::AllocationFailed)?;
        check_limit(
            "workspace bytes per operand",
            required,
            limits.max_workspace_bytes_per_operand,
        )
    }

    fn logical_bytes(&self) -> ArrangementResultValue<usize> {
        self.triangles
            .len()
            .checked_mul(size_of::<TriangleInput>())
            .and_then(|bytes| {
                bytes.checked_add(
                    self.constraint_references
                        .checked_mul(size_of::<TaggedConstraint>())?,
                )
            })
            .and_then(|bytes| {
                bytes.checked_add(
                    self.point_sources
                        .len()
                        .checked_mul(size_of::<(PointKey, EmbeddedIntersectionSource)>())?,
                )
            })
            .ok_or(ArrangementError::AllocationFailed)
    }

    fn canonicalize(&mut self) {
        self.point_sources.sort_unstable_by_key(|entry| *entry);
        self.point_sources.dedup();
        for input in &mut self.triangles {
            input.points.sort_unstable_by(compare_tagged_points);
            input
                .points
                .dedup_by(|left, right| left.key == right.key && left.position == right.position);
            input.constraints.sort_unstable_by(compare_constraints);
            input.constraints.dedup_by(|left, right| {
                canonical_constraint_key(*left) == canonical_constraint_key(*right)
                    && left.source == right.source
            });
        }
    }
}

fn arrange_instances(
    a: MeshColliderInstance<'_>,
    b: MeshColliderInstance<'_>,
    options: ArrangementOptions,
    rounded: bool,
) -> ArrangementResultValue<BinaryMeshArrangement> {
    validate_mesh_counts(a.collider().mesh(), ArrangementOperand::A)?;
    validate_mesh_counts(b.collider().mesh(), ArrangementOperand::B)?;
    let intersection = a.trace_intersection(b, options.intersection)?;
    let (mut inputs_a, mut inputs_b) = build_binary_inputs(
        a.collider().mesh().triangle_count(),
        b.collider().mesh().triangle_count(),
        &intersection,
        options.limits,
    )?;
    inputs_a.canonicalize();
    inputs_b.canonicalize();
    let split_source_triangles_a = touched_triangle_count(&inputs_a);
    let split_source_triangles_b = touched_triangle_count(&inputs_b);
    let tolerance = arrangement_tolerance(a, b, options.intersection);
    let planar_pair_tests = preflight_planar_work(&inputs_a, &inputs_b, options.limits)?;
    let exact = if a.transform() == b.transform() && exact_contacts(options.intersection) {
        Some(ExactGraph::new(
            [a.collider().mesh(), b.collider().mesh()],
            false,
            &intersection,
            inputs_a.logical_bytes()?.max(inputs_b.logical_bytes()?),
            options.limits,
        )?)
    } else {
        None
    };
    let arranged_a = arrange_operand(
        MeshInstance::with_transform(a.collider().mesh(), a.transform()),
        inputs_a,
        ArrangementOperand::A,
        tolerance,
        options.limits,
        exact.as_ref().map(|graph| (graph, 0)),
        rounded,
    )?
    .arranged;
    let arranged_b = arrange_operand(
        MeshInstance::with_transform(b.collider().mesh(), b.transform()),
        inputs_b,
        ArrangementOperand::B,
        tolerance,
        options.limits,
        exact.as_ref().map(|graph| (graph, 1)),
        rounded,
    )?
    .arranged;
    let diagnostics = ArrangementDiagnostics {
        source_triangles_a: a.collider().mesh().triangle_count(),
        source_triangles_b: b.collider().mesh().triangle_count(),
        split_source_triangles_a,
        split_source_triangles_b,
        output_vertices_a: arranged_a.mesh.vertex_count(),
        output_vertices_b: arranged_b.mesh.vertex_count(),
        output_triangles_a: arranged_a.mesh.triangle_count(),
        output_triangles_b: arranged_b.mesh.triangle_count(),
        embedded_points_a: arranged_a.intersection_points.len(),
        embedded_points_b: arranged_b.intersection_points.len(),
        embedded_edges_a: arranged_a.intersection_edges.len(),
        embedded_edges_b: arranged_b.intersection_edges.len(),
        planar_pair_tests,
    };
    Ok(BinaryMeshArrangement {
        a: arranged_a,
        b: arranged_b,
        diagnostics,
    })
}

fn arrange_self_instance(
    instance: MeshColliderInstance<'_>,
    options: ArrangementOptions,
    rounded: bool,
) -> ArrangementResultValue<SelfMeshArrangement> {
    validate_mesh_counts(instance.collider().mesh(), ArrangementOperand::SelfMesh)?;
    let intersection = instance.trace_self_for_arrangement(options.intersection)?;
    let tolerance = arrangement_tolerance(instance, instance, options.intersection);
    let mesh = instance.collider().mesh();
    let exact = if exact_contacts(options.intersection) {
        Some(ExactGraph::new([mesh, mesh], true, &intersection, 0, options.limits)?)
    } else {
        None
    };
    // The graph remains live while canonicalizing both sides of the self input.
    let graph_bytes = exact.as_ref().map_or(0, ExactGraph::logical_bytes);
    let input_limits = ArrangementLimits {
        max_workspace_bytes_per_operand: options.limits.max_workspace_bytes_per_operand - graph_bytes,
        ..options.limits
    };
    let mut inputs = build_self_inputs(
        mesh,
        instance.transform(),
        &intersection,
        tolerance,
        input_limits,
        exact.as_ref(),
    ).map_err(|error| match error {
        ArrangementError::LimitExceeded { resource: "workspace bytes per operand", required, .. } =>
            ArrangementError::LimitExceeded {
                resource: "workspace bytes per operand",
                required: required.saturating_add(graph_bytes),
                limit: options.limits.max_workspace_bytes_per_operand,
            },
        other => other,
    })?;

    inputs.canonicalize();
    let split_source_triangles_a = touched_triangle_count(&inputs);
    let planar_pair_tests = preflight_planar_work_one(&inputs, options.limits)?;
    let materialized = arrange_operand(
        MeshInstance::with_transform(instance.collider().mesh(), instance.transform()),
        inputs,
        ArrangementOperand::SelfMesh,
        tolerance,
        options.limits,
        exact.as_ref().map(|graph| (graph, 0)),
        rounded,
    )?;
    let arranged = materialized.arranged;
    let diagnostics = ArrangementDiagnostics {
        source_triangles_a: instance.collider().mesh().triangle_count(),
        source_triangles_b: 0,
        split_source_triangles_a,
        output_vertices_a: arranged.mesh.vertex_count(),
        output_triangles_a: arranged.mesh.triangle_count(),
        embedded_points_a: arranged.intersection_points.len(),
        embedded_edges_a: arranged.intersection_edges.len(),
        planar_pair_tests,
        ..ArrangementDiagnostics::default()
    };
    Ok(SelfMeshArrangement {
        arranged,
        contact_vertex_equivalence: materialized.contact_vertex_equivalence,
        diagnostics,
    })
}

fn build_binary_inputs(
    triangles_a: usize,
    triangles_b: usize,
    intersection: &crate::MeshIntersection,
    limits: ArrangementLimits,
) -> ArrangementResultValue<(OperandInputs, OperandInputs)> {
    let mut a = OperandInputs::new(triangles_a, limits)?;
    let mut b = OperandInputs::new(triangles_b, limits)?;
    add_graph_inputs(intersection, &mut a, Some(&mut b), limits, None, [0, 0])?;
    Ok((a, b))
}

fn build_self_inputs(
    mesh: &Mesh,
    transform: Mat4,
    intersection: &crate::MeshIntersection,
    tolerance: f64,
    limits: ArrangementLimits,
    exact: Option<&ExactGraph<'_>>,
) -> ArrangementResultValue<OperandInputs> {
    let triangles = mesh.triangle_count();
    let mut output = OperandInputs::new(triangles, limits)?;
    // Both sheets subdivide the same operand. Their tags keep coincident
    // contacts distinct without copying the per-triangle input array.
    add_graph_inputs(
        intersection,
        &mut output,
        None,
        limits,
        Some(SelfTopology {
            mesh,
            transform,
            tolerance,
            exact,
        }),
        [0, 1],
    )?;
    Ok(output)
}

fn add_graph_inputs(
    intersection: &crate::MeshIntersection,
    a: &mut OperandInputs,
    mut b: Option<&mut OperandInputs>,
    limits: ArrangementLimits,
    self_topology: Option<SelfTopology<'_>>,
    sheets: [u8; 2],
) -> ArrangementResultValue<()> {
    let graph_points = |point: u32| -> ArrangementResultValue<[TaggedPoint; 2]> {
        let occurrence = intersection.points[point as usize].occurrences.first()
            .expect("intersection points always retain at least one occurrence");
        Ok([
            tagged_point(PointKey::Graph { point, sheet: sheets[0] }, occurrence.position_a)?,
            tagged_point(PointKey::Graph { point, sheet: sheets[1] }, occurrence.position_b)?,
        ])
    };
    for segment in &intersection.segments {
        let [a0, b0] = graph_points(segment.points[0])?;
        let [a1, b1] = graph_points(segment.points[1])?;
        for &pair in &segment.source_pairs {
            if self_topology.is_some_and(|topology| {
                topology.segment_is_existing_topology(
                    pair,
                    segment.points,
                    a0.position,
                    a1.position,
                )
            }) {
                continue;
            }
            let source = EmbeddedIntersectionSource::Contact {
                pair,
                kind: if segment.kind == IntersectionSegmentKind::CoplanarBoundary {
                    TriangleContactKind::CoplanarTouch
                } else {
                    TriangleContactKind::Segment
                },
            };
            a.add_constraint(
                pair.triangle_a,
                TaggedConstraint {
                    endpoints: [a0, a1],
                    source,
                },
                limits,
            )?;
            b.as_deref_mut().unwrap_or(a).add_constraint(
                pair.triangle_b,
                TaggedConstraint {
                    endpoints: [b0, b1],
                    source,
                },
                limits,
            )?;
        }
    }

    for contact in &intersection.point_contacts {
        let [point_a, point_b] = graph_points(contact.point)?;
        if self_topology.is_some_and(|topology| {
            topology.point_is_existing_topology(
                contact.pair,
                contact.point,
                point_a.position,
            )
        }) {
            continue;
        }
        let source = EmbeddedIntersectionSource::Contact {
            pair: contact.pair,
            kind: contact.kind,
        };
        a.add_point(
            contact.pair.triangle_a,
            point_a,
            source,
            limits,
        )?;
        b.as_deref_mut().unwrap_or(a).add_point(
            contact.pair.triangle_b,
            point_b,
            source,
            limits,
        )?;
    }

    for overlap in &intersection.coplanar_overlaps {
        let count = overlap.points.len();
        for (vertex, occurrence) in overlap.points.iter().enumerate() {
            let [key_a, key_b] = coplanar_keys(overlap, vertex, sheets);
            let source = EmbeddedIntersectionSource::CoplanarOverlapVertex {
                pair: overlap.pair,
                vertex: checked_u32(vertex, "coplanar polygon vertex")?,
            };
            a.add_point_source(key_a, source, limits)?;
            b.as_deref_mut().unwrap_or(a).add_point_source(key_b, source, limits)?;
            if count == 1 {
                a.add_point(
                    overlap.pair.triangle_a,
                    tagged_point(key_a, occurrence.position_a)?,
                    source,
                    limits,
                )?;
                b.as_deref_mut().unwrap_or(a).add_point(
                    overlap.pair.triangle_b,
                    tagged_point(key_b, occurrence.position_b)?,
                    source,
                    limits,
                )?;
            }
        }
        if count >= 2 {
            for edge in 0..count {
                let next = (edge + 1) % count;
                let [a0, b0] = coplanar_keys(overlap, edge, sheets);
                let [a1, b1] = coplanar_keys(overlap, next, sheets);
                let source = EmbeddedIntersectionSource::CoplanarOverlapEdge {
                    pair: overlap.pair,
                    edge: checked_u32(edge, "coplanar polygon edge")?,
                };
                a.add_constraint(
                    overlap.pair.triangle_a,
                    TaggedConstraint {
                        endpoints: [
                            tagged_point(a0, overlap.points[edge].position_a)?,
                            tagged_point(a1, overlap.points[next].position_a)?,
                        ],
                        source,
                    },
                    limits,
                )?;
                b.as_deref_mut().unwrap_or(a).add_constraint(
                    overlap.pair.triangle_b,
                    TaggedConstraint {
                        endpoints: [
                            tagged_point(b0, overlap.points[edge].position_b)?,
                            tagged_point(b1, overlap.points[next].position_b)?,
                        ],
                        source,
                    },
                    limits,
                )?;
            }
        }
    }
    Ok(())
}

fn coplanar_keys(overlap: &crate::CoplanarOverlap, vertex: usize, sheets: [u8; 2]) -> [PointKey; 2] {
    let point = &overlap.points[vertex];
    let duplicate = overlap.points.iter().enumerate().any(|(i, other)| {
        i != vertex && other.feature_a == point.feature_a && other.feature_b == point.feature_b
    });
    let disambiguator = duplicate.then(|| position_bits(point.position));
    sheets.map(|sheet| PointKey::Feature {
        feature_a: point.feature_a,
        feature_b: point.feature_b,
        disambiguator,
        sheet,
    })
}

struct MaterializedOperand {
    arranged: ArrangedMesh,
    contact_vertex_equivalence: Vec<Vec<u32>>,
}

#[derive(Default)]
struct ContactVertexEquivalenceBuilder {
    vertices_by_contact: HashMap<ExactContactKey, Vec<u32>>,
    record_count: usize,
    key_capacity: usize,
    approved_record_count: usize,
    approved_key_count: usize,
}

impl ContactVertexEquivalenceBuilder {
    fn with_capacity(capacity: usize) -> ArrangementResultValue<Self> {
        let mut vertices_by_contact = HashMap::new();
        vertices_by_contact
            .try_reserve(capacity)
            .map_err(|_| ArrangementError::AllocationFailed)?;
        Ok(Self {
            vertices_by_contact,
            record_count: 0,
            key_capacity: capacity,
            approved_record_count: 0,
            approved_key_count: capacity,
        })
    }

    fn record(
        &mut self,
        keys: &[PointKey],
        vertex: u32,
        limits: ArrangementLimits,
    ) -> ArrangementResultValue<()> {
        for key in keys.iter().copied().map(PointKey::exact_contact) {
            self.record_exact(key, vertex, limits)?;
        }
        Ok(())
    }

    fn record_exact(
        &mut self,
        key: ExactContactKey,
        vertex: u32,
        limits: ArrangementLimits,
    ) -> ArrangementResultValue<()> {
        if let Some(vertices) = self.vertices_by_contact.get_mut(&key) {
            if vertices.contains(&vertex) {
                return Ok(());
            }
            let required = self
                .record_count
                .checked_add(1)
                .ok_or(ArrangementError::AllocationFailed)?;
            check_limit(
                "provenance records per operand",
                required,
                self.approved_record_count
                    .min(limits.max_provenance_records_per_operand),
            )?;
            try_push(vertices, vertex)?;
            self.record_count = required;
            return Ok(());
        }

        let required_keys = self
            .vertices_by_contact
            .len()
            .checked_add(1)
            .ok_or(ArrangementError::AllocationFailed)?;
        check_limit(
            "arrangement contact-equivalence keys per operand",
            required_keys,
            self.approved_key_count,
        )?;
        let required = self
            .record_count
            .checked_add(1)
            .ok_or(ArrangementError::AllocationFailed)?;
        check_limit(
            "provenance records per operand",
            required,
            self.approved_record_count
                .min(limits.max_provenance_records_per_operand),
        )?;
        let mut vertices = Vec::new();
        try_push(&mut vertices, vertex)?;
        self.vertices_by_contact.insert(key, vertices);
        self.record_count = required;
        Ok(())
    }

    fn logical_bytes(&self) -> ArrangementResultValue<usize> {
        Self::logical_bytes_bound(
            self.key_capacity,
            self.vertices_by_contact.len(),
            self.record_count,
        )
    }

    fn logical_bytes_bound(
        key_capacity: usize,
        active_keys: usize,
        record_count: usize,
    ) -> ArrangementResultValue<usize> {
        let retained = key_capacity
            .checked_mul(
                size_of::<ExactContactKey>() + size_of::<Vec<u32>>() + 2 * size_of::<usize>(),
            )
            .and_then(|bytes| bytes.checked_add(record_count.checked_mul(size_of::<u32>())?))
            .ok_or(ArrangementError::AllocationFailed)?;
        // `finish` transposes the retained contact map into candidates, a
        // sorted member set, union-find parents, a member-index map, and final
        // root groups. Account for a conservative simultaneous peak before
        // any of those scratch allocations are attempted.
        let finish_group_scratch = active_keys
            .checked_mul(2 * size_of::<Vec<u32>>())
            .ok_or(ArrangementError::AllocationFailed)?;
        let finish_member_scratch = record_count
            .checked_mul(size_of::<([u32; 4], [usize; 8])>())
            .ok_or(ArrangementError::AllocationFailed)?;
        retained
            .checked_add(finish_group_scratch)
            .and_then(|bytes| bytes.checked_add(finish_member_scratch))
            .ok_or(ArrangementError::AllocationFailed)
    }

    fn preflight_growth(
        &self,
        maximum_additional_records: usize,
    ) -> ArrangementResultValue<(usize, usize)> {
        let records = self
            .record_count
            .checked_add(maximum_additional_records)
            .ok_or(ArrangementError::AllocationFailed)?;
        let active_keys = self
            .vertices_by_contact
            .len()
            .checked_add(maximum_additional_records)
            .ok_or(ArrangementError::AllocationFailed)?
            .min(self.key_capacity);
        Ok((
            records,
            Self::logical_bytes_bound(self.key_capacity, active_keys, records)?,
        ))
    }

    fn approve_exact_growth(
        &mut self,
        maximum_additional_records: usize,
        maximum_additional_keys: usize,
    ) -> ArrangementResultValue<(usize, usize)> {
        let (records, key_capacity, active_keys, bytes) =
            self.exact_growth_bound(maximum_additional_records, maximum_additional_keys)?;
        self.vertices_by_contact
            .try_reserve(maximum_additional_keys)
            .map_err(|_| ArrangementError::AllocationFailed)?;
        self.key_capacity = key_capacity;
        self.approved_key_count = active_keys;
        self.approved_record_count = records;
        Ok((records, bytes))
    }

    fn exact_growth_bound(
        &self,
        maximum_additional_records: usize,
        maximum_additional_keys: usize,
    ) -> ArrangementResultValue<(usize, usize, usize, usize)> {
        let records = self
            .record_count
            .checked_add(maximum_additional_records)
            .ok_or(ArrangementError::AllocationFailed)?;
        let key_capacity = self
            .key_capacity
            .checked_add(maximum_additional_keys)
            .ok_or(ArrangementError::AllocationFailed)?;
        let active_keys = self
            .vertices_by_contact
            .len()
            .checked_add(maximum_additional_keys)
            .ok_or(ArrangementError::AllocationFailed)?;
        let bytes = Self::logical_bytes_bound(key_capacity, active_keys, records)?;
        Ok((records, key_capacity, active_keys, bytes))
    }

    fn finish(self) -> ArrangementResultValue<Vec<Vec<u32>>> {
        let mut candidates = Vec::new();
        candidates
            .try_reserve(self.vertices_by_contact.len())
            .map_err(|_| ArrangementError::AllocationFailed)?;
        for mut vertices in self.vertices_by_contact.into_values() {
            vertices.sort_unstable();
            vertices.dedup();
            if vertices.len() >= 2 {
                candidates.push(vertices);
            }
        }
        if candidates.is_empty() {
            return Ok(Vec::new());
        }

        let member_count = candidates.iter().try_fold(0_usize, |count, vertices| {
            count
                .checked_add(vertices.len())
                .ok_or(ArrangementError::AllocationFailed)
        })?;
        let mut members = Vec::new();
        members
            .try_reserve(member_count)
            .map_err(|_| ArrangementError::AllocationFailed)?;
        members.extend(candidates.iter().flatten().copied());
        members.sort_unstable();
        members.dedup();

        let mut member_indices = HashMap::new();
        member_indices
            .try_reserve(members.len())
            .map_err(|_| ArrangementError::AllocationFailed)?;
        for (index, &vertex) in members.iter().enumerate() {
            member_indices.insert(vertex, index);
        }
        let mut parents = Vec::new();
        parents
            .try_reserve_exact(members.len())
            .map_err(|_| ArrangementError::AllocationFailed)?;
        parents.extend(0..members.len());
        for vertices in candidates {
            let first = member_indices[&vertices[0]];
            for vertex in vertices.into_iter().skip(1) {
                union_equivalent_vertices(&mut parents, first, member_indices[&vertex]);
            }
        }

        let mut groups_by_root = HashMap::<usize, Vec<u32>>::new();
        groups_by_root
            .try_reserve(members.len())
            .map_err(|_| ArrangementError::AllocationFailed)?;
        for (index, vertex) in members.into_iter().enumerate() {
            let root = equivalent_vertex_root(&mut parents, index);
            if let Some(group) = groups_by_root.get_mut(&root) {
                try_push(group, vertex)?;
            } else {
                let mut group = Vec::new();
                try_push(&mut group, vertex)?;
                groups_by_root.insert(root, group);
            }
        }
        let mut groups = Vec::new();
        groups
            .try_reserve(groups_by_root.len())
            .map_err(|_| ArrangementError::AllocationFailed)?;
        groups.extend(
            groups_by_root
                .into_values()
                .filter(|vertices| vertices.len() >= 2),
        );
        groups.sort_unstable();
        Ok(groups)
    }
}

fn equivalent_vertex_root(parents: &mut [usize], vertex: usize) -> usize {
    let mut root = vertex;
    while parents[root] != root {
        root = parents[root];
    }
    let mut current = vertex;
    while parents[current] != current {
        let next = parents[current];
        parents[current] = root;
        current = next;
    }
    root
}

fn union_equivalent_vertices(parents: &mut [usize], left: usize, right: usize) {
    let left = equivalent_vertex_root(parents, left);
    let right = equivalent_vertex_root(parents, right);
    if left != right {
        parents[right] = left;
    }
}

fn arrange_operand(
    instance: MeshInstance<'_>,
    inputs: OperandInputs,
    operand: ArrangementOperand,
    tolerance: f64,
    limits: ArrangementLimits,
    exact: Option<(&ExactGraph<'_>, usize)>,
    rounded: bool,
) -> ArrangementResultValue<MaterializedOperand> {
    let source = instance.mesh;
    let input_bytes = inputs.logical_bytes()?
        .checked_add(exact.map_or(0, |(graph, _)| graph.logical_bytes()))
        .ok_or(ArrangementError::AllocationFailed)?;
    check_limit(
        "output vertices per operand",
        source.vertex_count(),
        limits.max_output_vertices_per_operand,
    )?;
    check_limit(
        "output triangles per operand",
        source.triangle_count(),
        limits.max_output_triangles_per_operand,
    )?;

    let touched = inputs
        .triangles
        .iter()
        .filter(|input| !input.constraints.is_empty() || !input.points.is_empty())
        .count();
    if touched == 0 && instance.transform == Mat4::IDENTITY {
        return identity_arrangement(source, inputs, input_bytes, limits);
    }

    let minimum_provenance = source
        .vertex_count()
        .checked_add(source.triangle_count())
        .ok_or(ArrangementError::AllocationFailed)?;
    check_limit(
        "provenance records per operand",
        minimum_provenance,
        limits.max_provenance_records_per_operand,
    )?;
    let initial_equivalence_bytes = if operand == ArrangementOperand::SelfMesh {
        ContactVertexEquivalenceBuilder::logical_bytes_bound(inputs.point_sources.len(), 0, 0)?
    } else {
        0
    };
    let initial_extra_bytes = input_bytes
        .checked_add(hash_map_logical_bytes(0, inputs.point_sources.len())?)
        .and_then(|bytes| bytes.checked_add(initial_equivalence_bytes))
        .ok_or(ArrangementError::AllocationFailed)?;
    check_workspace(
        source.vertex_count(),
        source.triangle_count(),
        minimum_provenance,
        0,
        source.attributes(),
        initial_extra_bytes,
        limits,
    )?;

    let channel_transform = ChannelTransform::new(instance.transform, operand)?;
    let mut vertices = Vec::new();
    vertices
        .try_reserve(source.vertex_count())
        .map_err(|_| ArrangementError::AllocationFailed)?;
    for &vertex in source.vertices() {
        let position = transform_position(instance.transform, Vec3::from(vertex));
        if !position.is_finite() {
            return Err(ArrangementError::UncertifiableMaterialization {
                operand,
                message: "an instance vertex becomes non-finite in world-space f32".into(),
            });
        }
        vertices.push(position.to_array());
    }
    validate_transformed_triangles(source, &vertices, operand)?;
    let mut channels = transformed_source_channels(source, channel_transform)?;
    let mut triangles = Vec::new();
    let triangle_reserve = source
        .triangle_count()
        .checked_add(
            touched
                .checked_mul(2)
                .ok_or(ArrangementError::AllocationFailed)?,
        )
        .ok_or(ArrangementError::AllocationFailed)?;
    triangles
        .try_reserve(triangle_reserve)
        .map_err(|_| ArrangementError::AllocationFailed)?;
    let mut vertex_provenance = Vec::new();
    vertex_provenance
        .try_reserve(source.vertex_count())
        .map_err(|_| ArrangementError::AllocationFailed)?;
    for vertex in 0..source.vertex_count() {
        vertex_provenance.push(vec![ArrangementVertexOccurrence::SourceVertex {
            vertex: checked_u32(vertex, "source vertex")?,
        }]);
    }
    let mut triangle_provenance = Vec::new();
    triangle_provenance
        .try_reserve(triangle_reserve)
        .map_err(|_| ArrangementError::AllocationFailed)?;
    let mut generated_vertices = HashMap::<GeneratedVertexKey, u32>::new();
    let mut contact_vertices = HashMap::<PointKey, u32>::new();
    contact_vertices
        .try_reserve(inputs.point_sources.len())
        .map_err(|_| ArrangementError::AllocationFailed)?;
    let mut contact_vertex_equivalence = if operand == ArrangementOperand::SelfMesh {
        Some(ContactVertexEquivalenceBuilder::with_capacity(
            inputs.point_sources.len(),
        )?)
    } else {
        None
    };
    let mut embedded_edge_records = Vec::<EmbeddedEdgeRecord>::new();
    let mut exact_vertices = HashMap::<ExactVertexKey, u32>::new();
    let mut exact_keys = HashSet::<PointKey>::new();
    let mut rounded_aliases = RoundedVertexAliases::default();
    let mut untouched_remaining = source.triangle_count() - touched;

    for (triangle_index, (&source_indices, input)) in
        source.triangles().iter().zip(&inputs.triangles).enumerate()
    {
        let source_triangle = checked_u32(triangle_index, "source triangle")?;
        if input.constraints.is_empty() && input.points.is_empty() {
            untouched_remaining -= 1;
            try_push(&mut triangles, source_indices)?;
            try_push(
                &mut triangle_provenance,
                triangle_provenance_for(source, source_triangle),
            )?;
            continue;
        }
        let triangle = source_indices.map(|index| Vec3::from(vertices[index as usize]));
        let mut local_bounds = local_arrangement_bounds(input)?;
        let mut budgeted_triangles = triangles.len();
        if exact.is_some() {
            // The alias map lives through any trailing untouched triangles and
            // coexists with its sorted remap during final compaction.
            budgeted_triangles = budgeted_triangles.checked_add(untouched_remaining)
                .ok_or(ArrangementError::AllocationFailed)?;
            let extra = exact_local_workspace(
                input, &local_bounds, exact_vertices.len(), exact_keys.len(), rounded_aliases.0.len(),
            ).ok_or(ArrangementError::AllocationFailed)?;
            local_bounds.scratch_bytes = local_bounds.scratch_bytes.checked_add(extra)
                .ok_or(ArrangementError::AllocationFailed)?;
        }
        preflight_local_materialization(
            vertices.len(),
            budgeted_triangles,
            embedded_edge_records.len(),
            source.vertex_count(),
            source.attributes(),
            input_bytes,
            inputs.point_sources.len(),
            input
                .constraints
                .len()
                .checked_mul(2)
                .and_then(|count| count.checked_add(input.points.len()))
                .ok_or(ArrangementError::AllocationFailed)?,
            local_bounds,
            &mut contact_vertex_equivalence,
            limits,
        )?;
        if let Some((graph, side)) = exact
            && let Some(split) = graph.split(side, source_triangle, input, instance.transform, rounded)
                .transpose().map_err(|message| ArrangementError::LocalTriangle {
                    operand,
                    triangle: source_triangle,
                    message,
                })?
        {
            if split.triangles.len() > local_bounds.fragments {
                return Err(ArrangementError::UncertifiableMaterialization {
                    operand,
                    message: format!(
                        "source triangle {source_triangle} emitted {} fragments beyond its conservative bound {}",
                        split.triangles.len(),
                        local_bounds.fragments
                    ),
                });
            }
            let mut outputs: Vec<Option<u32>> = vec![None; split.vertices.len()];
            let mut output_of = |local: u32,
                                 vertices: &mut Vec<[f32; 3]>,
                                 channels: &mut AttributeChannels,
                                 vertex_provenance: &mut Vec<Vec<ArrangementVertexOccurrence>>,
                                 contact_vertices: &HashMap<PointKey, u32>|
             -> ArrangementResultValue<u32> {
                if let Some(output) = outputs[local as usize] {
                    return Ok(output);
                }
                let output = match split.vertices[local as usize] {
                    ExactLocalVertex::Corner(vertex) => vertex,
                    ExactLocalVertex::Generated {
                        key,
                        world_position,
                        barycentric,
                        channels: inherited,
                    } => {
                        let existing = exact_vertices.get(&key).copied().or_else(|| {
                            split
                                .keys
                                .iter()
                                .filter(|entry| entry.1 == local)
                                .find_map(|entry| contact_vertices.get(&entry.0).copied())
                        });
                        if let Some(existing) = existing {
                            push_vertex_occurrence(
                                &mut vertex_provenance[existing as usize],
                                source_triangle,
                                barycentric,
                            )?;
                            exact_vertices.insert(key, existing);
                            existing
                        } else {
                            check_limit(
                                "output vertices per operand",
                                vertices.len().saturating_add(1),
                                limits.max_output_vertices_per_operand,
                            )?;
                            let position = Vec3::from(world_position);
                            if !position.is_finite() {
                                return Err(ArrangementError::UncertifiableMaterialization {
                                    operand,
                                    message: "an exact contact vertex becomes non-finite in world-space f32".into(),
                                });
                            }
                            let output = checked_u32(vertices.len(), "output vertex")?;
                            try_push(vertices, position.to_array())?;
                            channels.push(transform_channels(inherited, channel_transform))?;
                            let mut provenance = Vec::new();
                            push_vertex_occurrence(&mut provenance, source_triangle, barycentric)?;
                            try_push(vertex_provenance, provenance)?;
                            exact_vertices
                                .try_reserve(1)
                                .map_err(|_| ArrangementError::AllocationFailed)?;
                            exact_vertices.insert(key, output);
                            output
                        }
                    }
                };
                outputs[local as usize] = Some(output);
                Ok(output)
            };
            for &(key, local) in &split.keys {
                let output = output_of(
                    local,
                    &mut vertices,
                    &mut channels,
                    &mut vertex_provenance,
                    &contact_vertices,
                )?;
                contact_vertices.insert(key, output);
                exact_keys.insert(key);
                record_contact_vertex_equivalence(
                    &mut contact_vertex_equivalence,
                    &[key],
                    output,
                    limits,
                )?;
            }
            for local_triangle in &split.triangles {
                let mut output_triangle = [0_u32; 3];
                for (corner, output_vertex) in output_triangle.iter_mut().enumerate() {
                    *output_vertex = output_of(
                        local_triangle[corner],
                        &mut vertices,
                        &mut channels,
                        &mut vertex_provenance,
                        &contact_vertices,
                    )?;
                }
                if output_triangle[0] == output_triangle[1]
                    || output_triangle[1] == output_triangle[2]
                    || output_triangle[2] == output_triangle[0]
                {
                    continue;
                }
                try_push(&mut triangles, output_triangle)?;
                try_push(
                    &mut triangle_provenance,
                    triangle_provenance_for(source, source_triangle),
                )?;
                check_limit(
                    "output triangles per operand",
                    triangles.len(),
                    limits.max_output_triangles_per_operand,
                )?;
            }
            for &(u, v, edge_source) in &split.edges {
                let mut edge = [
                    output_of(
                        u,
                        &mut vertices,
                        &mut channels,
                        &mut vertex_provenance,
                        &contact_vertices,
                    )?,
                    output_of(
                        v,
                        &mut vertices,
                        &mut channels,
                        &mut vertex_provenance,
                        &contact_vertices,
                    )?,
                ];
                edge.sort_unstable();
                check_limit(
                    "embedded edge records per operand",
                    embedded_edge_records.len().saturating_add(1),
                    limits.max_provenance_records_per_operand,
                )?;
                try_push(
                    &mut embedded_edge_records,
                    EmbeddedEdgeRecord {
                        vertices: edge,
                        owner: source_triangle,
                        source: edge_source,
                    },
                )?;
            }
            // Only compare vertices that belong to this same source facet.
            // Distinct input sheets can intentionally occupy identical positions.
            let mut placed: SmallVec<[([u32; 3], u32); 12]> = source_indices.into_iter()
                .chain(outputs.into_iter().skip(3).flatten())
                .map(|id| (position_bits_f32(vertices[id as usize]), id))
                .collect();
            placed.sort_unstable();
            for endpoints in placed.windows(2) {
                if endpoints[0].0 == endpoints[1].0 {
                    rounded_aliases.join(endpoints[0].1, endpoints[1].1, source.vertex_count())?;
                }
            }
            continue;
        }
        let cuts = unique_cuts(input)?;
        let mut fragments = Vec::<SurfaceFragment>::new();
        fragments
            .try_reserve_exact(local_bounds.fragments)
            .map_err(|_| ArrangementError::AllocationFailed)?;
        split_triangle_into(
            triangle,
            source_indices,
            source_triangle,
            &cuts,
            tolerance,
            false,
            &mut fragments,
        )
        .map_err(|message| ArrangementError::LocalTriangle {
            operand,
            triangle: source_triangle,
            message,
        })?;
        if fragments.len() > local_bounds.fragments {
            return Err(ArrangementError::UncertifiableMaterialization {
                operand,
                message: format!(
                    "source triangle {source_triangle} emitted {} fragments beyond its conservative bound {}",
                    fragments.len(),
                    local_bounds.fragments
                ),
            });
        }
        for fragment in fragments {
            let mut output_triangle = [0_u32; 3];
            for (corner, output_vertex) in output_triangle.iter_mut().enumerate() {
                *output_vertex = materialize_vertex(
                    fragment.vertices[corner],
                    source,
                    source_triangle,
                    input,
                    tolerance,
                    channel_transform,
                    &mut vertices,
                    &mut channels,
                    &mut vertex_provenance,
                    &mut generated_vertices,
                    &mut contact_vertices,
                    &mut contact_vertex_equivalence,
                    limits,
                )?;
            }
            if output_triangle[0] == output_triangle[1]
                || output_triangle[1] == output_triangle[2]
                || output_triangle[2] == output_triangle[0]
            {
                continue;
            }
            try_push(&mut triangles, output_triangle)?;
            try_push(
                &mut triangle_provenance,
                triangle_provenance_for(source, source_triangle),
            )?;
            check_limit(
                "output triangles per operand",
                triangles.len(),
                limits.max_output_triangles_per_operand,
            )?;
            record_embedded_edges(
                output_triangle,
                &vertices,
                source_triangle,
                input,
                tolerance,
                &mut embedded_edge_records,
                limits,
            )?;
        }
    }

    drop(exact_vertices);
    if !rounded_aliases.0.is_empty() {
        let aliases = rounded_aliases.into_sorted()?;
        // Roots always have a smaller ID. Preserve the original vertex prefix
        // and keep the first interpolated channel sample at a rounded vertex.
        for &(old, root) in &aliases {
            let occurrences = std::mem::take(&mut vertex_provenance[old as usize]);
            let target = &mut vertex_provenance[root as usize];
            target.try_reserve(occurrences.len()).map_err(|_| ArrangementError::AllocationFailed)?;
            target.extend(occurrences);
        }
        let removed = |id: u32| aliases.binary_search_by_key(&id, |entry| entry.0).is_ok();
        let removed_before = |id: u32| aliases.partition_point(|entry| entry.0 < id);
        let remap = |id: u32| {
            let root = aliases.binary_search_by_key(&id, |entry| entry.0)
                .map_or(id, |index| aliases[index].1);
            root - removed_before(root) as u32
        };
        retain_indexed(&mut vertices, |id| !removed(id));
        retain_indexed(&mut vertex_provenance, |id| !removed(id));
        channels.retain_indices(|id| !removed(id));
        for triangle in &mut triangles {
            *triangle = triangle.map(remap);
        }
        for vertex in contact_vertices.values_mut() {
            *vertex = remap(*vertex);
        }
        embedded_edge_records.retain_mut(|edge| {
            edge.vertices = edge.vertices.map(remap);
            edge.vertices.sort_unstable();
            edge.vertices[0] != edge.vertices[1]
        });
        if let Some(equivalence) = &mut contact_vertex_equivalence {
            for group in equivalence.vertices_by_contact.values_mut() {
                for vertex in group {
                    *vertex = remap(*vertex);
                }
            }
        }
    }
    canonicalize_vertex_provenance(&mut vertex_provenance);
    validate_materialization(
        &inputs,
        &contact_vertices,
        &exact_keys,
        &embedded_edge_records,
        operand,
        rounded,
    )?;
    drop(exact_keys);
    let provenance_count = vertex_provenance
        .iter()
        .map(Vec::len)
        .sum::<usize>()
        .checked_add(triangle_provenance.len())
        .ok_or(ArrangementError::AllocationFailed)?;
    record_transverse_triple_equivalence(
        source,
        &vertices,
        &embedded_edge_records,
        provenance_count,
        triangles.len(),
        source.attributes(),
        input_bytes
            .checked_add(hash_map_logical_bytes(
                generated_vertices.len(),
                contact_vertices.len(),
            )?)
            .ok_or(ArrangementError::AllocationFailed)?,
        tolerance,
        &mut contact_vertex_equivalence,
        limits,
    )?;
    let equivalence_bytes = contact_vertex_equivalence
        .as_ref()
        .map_or(Ok(0), ContactVertexEquivalenceBuilder::logical_bytes)?;
    let total_provenance_records = provenance_count
        .checked_add(
            contact_vertex_equivalence
                .as_ref()
                .map_or(0, |builder| builder.record_count),
        )
        .ok_or(ArrangementError::AllocationFailed)?;
    check_limit(
        "provenance records per operand",
        total_provenance_records,
        limits.max_provenance_records_per_operand,
    )?;
    check_workspace(
        vertices.len(),
        triangles.len(),
        provenance_count,
        embedded_edge_records.len(),
        source.attributes(),
        input_bytes
            .checked_add(hash_map_logical_bytes(
                generated_vertices.len(),
                contact_vertices.len(),
            )?)
            .and_then(|bytes| bytes.checked_add(equivalence_bytes))
            .ok_or(ArrangementError::AllocationFailed)?,
        limits,
    )?;

    let triangle_materials = if source.triangle_materials().is_some() {
        let mut materials = Vec::new();
        materials
            .try_reserve_exact(triangle_provenance.len())
            .map_err(|_| ArrangementError::AllocationFailed)?;
        materials.extend(triangle_provenance.iter().map(|entry| {
            entry
                .material_id
                .expect("source material must remain present")
        }));
        Some(materials)
    } else {
        None
    };
    let mesh = Mesh::new_with_attributes(
        vertices,
        triangles,
        channels.into_attributes(),
        triangle_materials,
    )?;
    let intersection_edges = canonicalize_embedded_edges(embedded_edge_records, limits)?;
    let intersection_points =
        materialize_embedded_points(inputs.point_sources, &contact_vertices, operand, limits)?;
    let contact_vertex_equivalence = match contact_vertex_equivalence {
        Some(builder) => builder.finish()?,
        None => Vec::new(),
    };
    Ok(MaterializedOperand {
        arranged: ArrangedMesh {
            mesh,
            vertex_provenance,
            triangle_provenance,
            intersection_points,
            intersection_edges,
        },
        contact_vertex_equivalence,
    })
}

fn identity_arrangement(
    source: &Mesh,
    inputs: OperandInputs,
    input_bytes: usize,
    limits: ArrangementLimits,
) -> ArrangementResultValue<MaterializedOperand> {
    let provenance_count = source
        .vertex_count()
        .checked_add(source.triangle_count())
        .ok_or(ArrangementError::AllocationFailed)?;
    check_limit(
        "provenance records per operand",
        provenance_count,
        limits.max_provenance_records_per_operand,
    )?;
    check_workspace(
        source.vertex_count(),
        source.triangle_count(),
        provenance_count,
        0,
        source.attributes(),
        input_bytes,
        limits,
    )?;
    let mut vertex_provenance = Vec::new();
    vertex_provenance
        .try_reserve_exact(source.vertex_count())
        .map_err(|_| ArrangementError::AllocationFailed)?;
    for vertex in 0..source.vertex_count() {
        vertex_provenance.push(vec![ArrangementVertexOccurrence::SourceVertex {
            vertex: checked_u32(vertex, "source vertex")?,
        }]);
    }
    let mut triangle_provenance = Vec::new();
    triangle_provenance
        .try_reserve_exact(source.triangle_count())
        .map_err(|_| ArrangementError::AllocationFailed)?;
    for triangle in 0..source.triangle_count() {
        triangle_provenance.push(triangle_provenance_for(
            source,
            checked_u32(triangle, "source triangle")?,
        ));
    }
    debug_assert!(inputs.point_sources.is_empty());
    Ok(MaterializedOperand {
        arranged: ArrangedMesh {
            mesh: source.clone(),
            vertex_provenance,
            triangle_provenance,
            intersection_points: Vec::new(),
            intersection_edges: Vec::new(),
        },
        contact_vertex_equivalence: Vec::new(),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum GeneratedVertexKey {
    SourceEdge {
        vertices: [u32; 2],
        position: [u32; 3],
    },
    SourceTriangle {
        triangle: u32,
        position: [u32; 3],
    },
}

#[allow(clippy::too_many_arguments)]
fn materialize_vertex(
    vertex: SurfaceVertex,
    source: &Mesh,
    source_triangle: u32,
    input: &TriangleInput,
    tolerance: f64,
    channel_transform: ChannelTransform,
    vertices: &mut Vec<[f32; 3]>,
    channels: &mut AttributeChannels,
    vertex_provenance: &mut Vec<Vec<ArrangementVertexOccurrence>>,
    generated_vertices: &mut HashMap<GeneratedVertexKey, u32>,
    contact_vertices: &mut HashMap<PointKey, u32>,
    contact_vertex_equivalence: &mut Option<ContactVertexEquivalenceBuilder>,
    limits: ArrangementLimits,
) -> ArrangementResultValue<u32> {
    if let Some(source_vertex) = vertex.source_vertex() {
        let matching = matching_point_keys(vertex.position, input, tolerance);
        for &key in &matching {
            contact_vertices.insert(key, source_vertex);
        }
        record_contact_vertex_equivalence(
            contact_vertex_equivalence,
            &matching,
            source_vertex,
            limits,
        )?;
        return Ok(source_vertex);
    }
    let matching = matching_point_keys(vertex.position, input, tolerance);
    // Indexed source topology, rather than intersection-pair role, owns
    // vertex identity. This joins a cut across an already-shared source edge
    // even when triangle ordering swaps its self-collision sheet, while
    // disconnected coincident facets retain distinct edge/triangle keys. A
    // sheet-scoped contact alias is the fallback when independent planar
    // reconstructions do not agree on that structural classification.
    let key = generated_key(source, source_triangle, vertex);
    if let Some(existing) = generated_vertices.get(&key).copied().or_else(|| {
        matching
            .iter()
            .find_map(|point_key| contact_vertices.get(point_key).copied())
    }) {
        generated_vertices
            .try_reserve(1)
            .map_err(|_| ArrangementError::AllocationFailed)?;
        generated_vertices.insert(key, existing);
        for &point_key in &matching {
            contact_vertices.insert(point_key, existing);
        }
        push_vertex_occurrence(
            &mut vertex_provenance[existing as usize],
            source_triangle,
            vertex.barycentric.map(f64::from),
        )?;
        record_contact_vertex_equivalence(contact_vertex_equivalence, &matching, existing, limits)?;
        return Ok(existing);
    }
    check_limit(
        "output vertices per operand",
        vertices.len().saturating_add(1),
        limits.max_output_vertices_per_operand,
    )?;
    let output = checked_u32(vertices.len(), "output vertex")?;
    try_push(vertices, vertex.position.to_array())?;
    channels.push(interpolated_channels(
        source,
        source_triangle,
        vertex.barycentric,
        channel_transform,
    ))?;
    let mut provenance = Vec::new();
    push_vertex_occurrence(&mut provenance, source_triangle, vertex.barycentric.map(f64::from))?;
    try_push(vertex_provenance, provenance)?;
    generated_vertices
        .try_reserve(1_usize.saturating_add(matching.len()))
        .map_err(|_| ArrangementError::AllocationFailed)?;
    generated_vertices.insert(key, output);
    for &point_key in &matching {
        contact_vertices.insert(point_key, output);
    }
    record_contact_vertex_equivalence(contact_vertex_equivalence, &matching, output, limits)?;
    Ok(output)
}

fn record_contact_vertex_equivalence(
    builder: &mut Option<ContactVertexEquivalenceBuilder>,
    keys: &[PointKey],
    vertex: u32,
    limits: ArrangementLimits,
) -> ArrangementResultValue<()> {
    if let Some(builder) = builder {
        builder.record(keys, vertex, limits)?;
    }
    Ok(())
}

fn generated_key(source: &Mesh, source_triangle: u32, vertex: SurfaceVertex) -> GeneratedVertexKey {
    let barycentric = vertex.barycentric;
    let source_indices = source.triangles()[source_triangle as usize];
    let position = position_bits_f32(vertex.position.to_array());
    let zero = barycentric
        .iter()
        .enumerate()
        .min_by(|left, right| left.1.abs().total_cmp(&right.1.abs()))
        .filter(|(_, value)| value.abs() <= 32.0 * f32::EPSILON)
        .map(|(index, _)| index);
    if let Some(opposite) = zero {
        let mut vertices = [
            source_indices[(opposite + 1) % 3],
            source_indices[(opposite + 2) % 3],
        ];
        vertices.sort_unstable();
        GeneratedVertexKey::SourceEdge { vertices, position }
    } else {
        GeneratedVertexKey::SourceTriangle {
            triangle: source_triangle,
            position,
        }
    }
}

fn matching_point_keys(position: Vec3, input: &TriangleInput, tolerance: f64) -> Vec<PointKey> {
    let local_tolerance = materialization_tolerance(position, tolerance);
    let mut keys = Vec::new();
    for point in input.points.iter().copied().chain(
        input
            .constraints
            .iter()
            .flat_map(|constraint| constraint.endpoints),
    ) {
        if f64::from(position.distance(point.position)) <= local_tolerance {
            keys.push(point.key);
        }
    }
    keys.sort_unstable();
    keys.dedup();
    keys
}

fn unique_cuts(input: &TriangleInput) -> ArrangementResultValue<Vec<CutSegment>> {
    let count = input
        .constraints
        .len()
        .checked_add(input.points.len())
        .ok_or(ArrangementError::AllocationFailed)?;
    let mut cuts = Vec::new();
    cuts.try_reserve_exact(count)
        .map_err(|_| ArrangementError::AllocationFailed)?;
    cuts.extend(input.constraints.iter().map(|constraint| CutSegment {
        start: constraint.endpoints[0].position,
        end: constraint.endpoints[1].position,
    }));
    cuts.extend(input.points.iter().map(|point| CutSegment {
        start: point.position,
        end: point.position,
    }));
    cuts.sort_unstable_by_key(|cut| canonical_cut_key(*cut));
    cuts.dedup_by(|left, right| canonical_cut_key(*left) == canonical_cut_key(*right));
    Ok(cuts)
}

fn record_embedded_edges(
    triangle: [u32; 3],
    vertices: &[[f32; 3]],
    owner: u32,
    input: &TriangleInput,
    tolerance: f64,
    records: &mut Vec<EmbeddedEdgeRecord>,
    limits: ArrangementLimits,
) -> ArrangementResultValue<()> {
    for mut edge in [
        [triangle[0], triangle[1]],
        [triangle[1], triangle[2]],
        [triangle[2], triangle[0]],
    ] {
        edge.sort_unstable();
        let endpoints = edge.map(|vertex| Vec3::from(vertices[vertex as usize]));
        for constraint in &input.constraints {
            if point_on_segment(
                endpoints[0],
                constraint.endpoints[0].position,
                constraint.endpoints[1].position,
                tolerance,
            ) && point_on_segment(
                endpoints[1],
                constraint.endpoints[0].position,
                constraint.endpoints[1].position,
                tolerance,
            ) {
                check_limit(
                    "embedded edge records per operand",
                    records.len().saturating_add(1),
                    limits.max_provenance_records_per_operand,
                )?;
                try_push(
                    records,
                    EmbeddedEdgeRecord {
                        vertices: edge,
                        owner,
                        source: constraint.source,
                    },
                )?;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn record_transverse_triple_equivalence(
    source: &Mesh,
    vertices: &[[f32; 3]],
    embedded_edges: &[EmbeddedEdgeRecord],
    provenance_count: usize,
    triangle_count: usize,
    attributes: &MeshAttributes,
    base_extra_bytes: usize,
    tolerance: f64,
    builder: &mut Option<ContactVertexEquivalenceBuilder>,
    limits: ArrangementLimits,
) -> ArrangementResultValue<()> {
    let Some(builder) = builder else {
        return Ok(());
    };
    let segment_edge_count = embedded_edges
        .iter()
        .filter(|record| {
            matches!(
                record.source,
                EmbeddedIntersectionSource::Contact {
                    kind: TriangleContactKind::Segment,
                    ..
                }
            )
        })
        .count();
    let support_bound = segment_edge_count
        .checked_mul(2)
        .ok_or(ArrangementError::AllocationFailed)?;
    if support_bound < 2 {
        return Ok(());
    }
    let triple_record_bound = support_bound / 2;
    let (_, _, _, equivalence_bound_bytes) =
        builder.exact_growth_bound(triple_record_bound, triple_record_bound)?;
    let scratch_bytes = support_bound
        .checked_mul(size_of::<VertexSegmentSupport>())
        .and_then(|bytes| {
            bytes.checked_add(triple_record_bound.checked_mul(size_of::<([u32; 3], u32)>())?)
        })
        .ok_or(ArrangementError::AllocationFailed)?;
    let provenance_bound = provenance_count
        .checked_add(builder.record_count)
        .and_then(|count| count.checked_add(triple_record_bound))
        .ok_or(ArrangementError::AllocationFailed)?;
    check_limit(
        "provenance records per operand",
        provenance_bound,
        limits.max_provenance_records_per_operand,
    )?;
    check_workspace(
        vertices.len(),
        triangle_count,
        provenance_count,
        embedded_edges.len(),
        attributes,
        base_extra_bytes
            .checked_add(scratch_bytes)
            .and_then(|bytes| bytes.checked_add(equivalence_bound_bytes))
            .ok_or(ArrangementError::AllocationFailed)?,
        limits,
    )?;

    let mut supports = Vec::new();
    supports
        .try_reserve_exact(support_bound)
        .map_err(|_| ArrangementError::AllocationFailed)?;
    for record in embedded_edges {
        let EmbeddedIntersectionSource::Contact {
            pair,
            kind: TriangleContactKind::Segment,
        } = record.source
        else {
            continue;
        };
        for vertex in record.vertices {
            supports.push(VertexSegmentSupport {
                owner: record.owner,
                vertex,
                pair,
            });
        }
    }
    supports.sort_unstable();
    supports.dedup();

    let mut triples = Vec::<([u32; 3], u32)>::new();
    triples
        .try_reserve_exact(triple_record_bound)
        .map_err(|_| ArrangementError::AllocationFailed)?;
    let mut start = 0;
    while start < supports.len() {
        let owner = supports[start].owner;
        let vertex = supports[start].vertex;
        let mut end = start + 1;
        while end < supports.len() && supports[end].owner == owner && supports[end].vertex == vertex
        {
            end += 1;
        }
        if end - start == 2 {
            let position =
                vertices
                    .get(vertex as usize)
                    .copied()
                    .ok_or(ArrangementError::IndexOverflow {
                        entity: "arranged vertex",
                        count: vertex as usize,
                    })?;
            if let Some(key) = certified_transverse_triple(
                source,
                vertices,
                owner,
                supports[start].pair,
                supports[start + 1].pair,
                position,
                tolerance,
            ) {
                triples.push((key, vertex));
            }
        }
        start = end;
    }
    triples.sort_unstable();
    triples.dedup();
    if triples.is_empty() {
        return Ok(());
    }
    let key_count = triples
        .iter()
        .enumerate()
        .filter(|&(index, record)| index == 0 || triples[index - 1].0 != record.0)
        .count();
    builder.approve_exact_growth(triples.len(), key_count)?;
    for (key, vertex) in triples {
        builder.record_exact(ExactContactKey::TransverseTriple(key), vertex, limits)?;
    }
    Ok(())
}

fn certified_transverse_triple(
    source: &Mesh,
    vertices: &[[f32; 3]],
    owner: u32,
    left: TrianglePair,
    right: TrianglePair,
    materialized_position: [f32; 3],
    tolerance: f64,
) -> Option<[u32; 3]> {
    let left_other = other_triangle(left, owner)?;
    let right_other = other_triangle(right, owner)?;
    if left_other == right_other {
        return None;
    }
    let mut key = [owner, left_other, right_other];
    key.sort_unstable();
    if key[0] == key[1] || key[1] == key[2] {
        return None;
    }

    let triangle_points = |triangle: u32| {
        let indices = source.triangles().get(triangle as usize)?;
        Some([
            DVec3::from_array((*vertices.get(indices[0] as usize)?).map(f64::from)),
            DVec3::from_array((*vertices.get(indices[1] as usize)?).map(f64::from)),
            DVec3::from_array((*vertices.get(indices[2] as usize)?).map(f64::from)),
        ])
    };
    let triangles = [
        triangle_points(key[0])?,
        triangle_points(key[1])?,
        triangle_points(key[2])?,
    ];
    let normals =
        triangles.map(|triangle| (triangle[1] - triangle[0]).cross(triangle[2] - triangle[0]));
    if normals.iter().any(|normal| !normal.is_finite()) {
        return None;
    }
    let terms = [
        normals[0].x * normals[1].y * normals[2].z,
        normals[0].y * normals[1].z * normals[2].x,
        normals[0].z * normals[1].x * normals[2].y,
        -(normals[0].z * normals[1].y * normals[2].x),
        -(normals[0].y * normals[1].x * normals[2].z),
        -(normals[0].x * normals[1].z * normals[2].y),
    ];
    let determinant = terms.into_iter().sum::<f64>();
    let permanent = terms.into_iter().map(f64::abs).sum::<f64>();
    // Conservative floating-point filter. An uncertain result is rejected;
    // only a determinant separated from zero becomes an equivalence key.
    if !determinant.is_finite()
        || !permanent.is_finite()
        || determinant.abs() <= permanent * 4_096.0 * f64::EPSILON
    {
        return None;
    }
    let offsets = [0, 1, 2].map(|index| normals[index].dot(triangles[index][0]));
    let exact_position = (normals[1].cross(normals[2]) * offsets[0]
        + normals[2].cross(normals[0]) * offsets[1]
        + normals[0].cross(normals[1]) * offsets[2])
        / determinant;
    if !exact_position.is_finite() {
        return None;
    }
    let local_scale = triangles
        .iter()
        .flat_map(|triangle| {
            [
                (triangle[1] - triangle[0]).length(),
                (triangle[2] - triangle[1]).length(),
                (triangle[0] - triangle[2]).length(),
            ]
        })
        .fold(0.0_f64, f64::max);
    let coordinate_scale = triangles
        .iter()
        .flatten()
        .flat_map(|point| [point.x.abs(), point.y.abs(), point.z.abs()])
        .fold(0.0_f64, f64::max);
    let condition = (permanent / determinant.abs()).max(1.0);
    let reconstruction_envelope = tolerance.max(
        local_scale * 128.0 * f64::from(f32::EPSILON)
            + coordinate_scale * condition * 4_096.0 * f64::EPSILON,
    );
    if !reconstruction_envelope.is_finite() {
        return None;
    }
    let materialized = DVec3::from_array(materialized_position.map(f64::from));
    if materialized.distance(exact_position) > reconstruction_envelope {
        return None;
    }
    if !triangles.iter().all(|triangle| {
        point_in_triangle_envelope(exact_position, *triangle, reconstruction_envelope)
    }) {
        return None;
    }
    Some(key)
}

fn other_triangle(pair: TrianglePair, owner: u32) -> Option<u32> {
    match (pair.triangle_a == owner, pair.triangle_b == owner) {
        (true, false) => Some(pair.triangle_b),
        (false, true) => Some(pair.triangle_a),
        _ => None,
    }
}

fn point_in_triangle_envelope(point: DVec3, triangle: [DVec3; 3], envelope: f64) -> bool {
    let edge_a = triangle[1] - triangle[0];
    let edge_b = triangle[2] - triangle[0];
    let normal = edge_a.cross(edge_b);
    let denominator = normal.length_squared();
    if !denominator.is_finite() || denominator == 0.0 {
        return false;
    }
    if normal.dot(point - triangle[0]).abs() > envelope * denominator.sqrt() {
        return false;
    }
    let dot_aa = edge_a.dot(edge_a);
    let dot_ab = edge_a.dot(edge_b);
    let dot_bb = edge_b.dot(edge_b);
    let offset = point - triangle[0];
    let dot_pa = offset.dot(edge_a);
    let dot_pb = offset.dot(edge_b);
    let barycentric_denominator = dot_aa * dot_bb - dot_ab * dot_ab;
    if !barycentric_denominator.is_finite() || barycentric_denominator <= 0.0 {
        return false;
    }
    let u = (dot_bb * dot_pa - dot_ab * dot_pb) / barycentric_denominator;
    let v = (dot_aa * dot_pb - dot_ab * dot_pa) / barycentric_denominator;
    let scale = dot_aa.sqrt().max(dot_bb.sqrt());
    let barycentric_envelope = if scale == 0.0 {
        return false;
    } else {
        (envelope / scale).max(4_096.0 * f64::EPSILON)
    };
    u >= -barycentric_envelope && v >= -barycentric_envelope && u + v <= 1.0 + barycentric_envelope
}

fn canonicalize_embedded_edges(
    mut records: Vec<EmbeddedEdgeRecord>,
    limits: ArrangementLimits,
) -> ArrangementResultValue<Vec<EmbeddedIntersectionEdge>> {
    records.sort_unstable();
    records.dedup();
    let edge_count = records
        .iter()
        .map(|record| record.vertices)
        .enumerate()
        .filter(|(index, edge)| *index == 0 || records[*index - 1].vertices != *edge)
        .count();
    check_limit(
        "embedded edges per operand",
        edge_count,
        limits.max_embedded_edges_per_operand,
    )?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(edge_count)
        .map_err(|_| ArrangementError::AllocationFailed)?;
    let mut start = 0;
    while start < records.len() {
        let edge = records[start].vertices;
        let mut end = start + 1;
        while end < records.len() && records[end].vertices == edge {
            end += 1;
        }
        let mut sources = Vec::new();
        sources
            .try_reserve_exact(end - start)
            .map_err(|_| ArrangementError::AllocationFailed)?;
        sources.extend(records[start..end].iter().map(|record| record.source));
        sources.sort_unstable();
        sources.dedup();
        output.push(EmbeddedIntersectionEdge {
            vertices: edge,
            sources,
        });
        start = end;
    }
    Ok(output)
}

fn validate_materialization(
    inputs: &OperandInputs,
    vertices: &HashMap<PointKey, u32>,
    exact_keys: &HashSet<PointKey>,
    embedded_edges: &[EmbeddedEdgeRecord],
    operand: ArrangementOperand,
    rounded: bool,
) -> ArrangementResultValue<()> {
    let failure = |message| ArrangementError::UncertifiableMaterialization { operand, message };
    let mut seen_edge_sources = Vec::new();
    seen_edge_sources
        .try_reserve_exact(embedded_edges.len())
        .map_err(|_| ArrangementError::AllocationFailed)?;
    seen_edge_sources.extend(embedded_edges.iter().map(|record| record.source));
    seen_edge_sources.sort_unstable();
    seen_edge_sources.dedup();

    let mut positioned_keys = Vec::<(PointKey, [u64; 3])>::new();
    positioned_keys
        .try_reserve_exact(inputs.constraint_references.saturating_mul(2))
        .map_err(|_| ArrangementError::AllocationFailed)?;
    for input in &inputs.triangles {
        for point in &input.points {
            positioned_keys.push((point.key, position_bits(point.exact_position)));
        }
        for constraint in &input.constraints {
            let start = vertices
                .get(&constraint.endpoints[0].key)
                .copied()
                .ok_or_else(|| {
                    failure(format!(
                        "constraint endpoint {:?} was not embedded",
                        constraint.endpoints[0].key
                    ))
                })?;
            let end = vertices
                .get(&constraint.endpoints[1].key)
                .copied()
                .ok_or_else(|| {
                    failure(format!(
                        "constraint endpoint {:?} was not embedded",
                        constraint.endpoints[1].key
                    ))
                })?;
            let exact = exact_keys.contains(&constraint.endpoints[0].key)
                && exact_keys.contains(&constraint.endpoints[1].key);
            if start == end && (exact || rounded) {
                // The exact constraint maps to one materialized vertex (possibly
                // through world-space f32 rounding), so it has no output edge.
                continue;
            }
            if start == end {
                return Err(failure(format!(
                    "constraint {:?} collapsed to output vertex {start}",
                    constraint.source
                )));
            }
            if seen_edge_sources.binary_search(&constraint.source).is_err() {
                return Err(failure(format!(
                    "constraint {:?} has no atomic output edge",
                    constraint.source
                )));
            }
            for point in constraint.endpoints {
                positioned_keys.push((point.key, position_bits(point.exact_position)));
            }
        }
    }
    for &(key, _) in &inputs.point_sources {
        if !vertices.contains_key(&key) {
            return Err(failure(format!(
                "intersection point {key:?} was not embedded"
            )));
        }
    }
    if rounded {
        // Every point and every segment that still has a length is there.
        return Ok(());
    }

    positioned_keys.sort_unstable();
    positioned_keys.dedup();
    let mut representatives = Vec::<(u32, PointKey, [u64; 3])>::new();
    representatives
        .try_reserve_exact(positioned_keys.len())
        .map_err(|_| ArrangementError::AllocationFailed)?;
    let mut start = 0;
    while start < positioned_keys.len() {
        let key = positioned_keys[start].0;
        let output = vertices[&key];
        representatives.push((output, key, positioned_keys[start].1));
        start += 1;
        while start < positioned_keys.len() && positioned_keys[start].0 == key {
            start += 1;
        }
    }
    representatives.sort_unstable();
    for pair in representatives.windows(2) {
        // The exact materializer can identify keys by exact coincidence or
        // co-location on a source facet after world-space f32 rounding.
        if pair[0].0 == pair[1].0
            && pair[0].1 != pair[1].1
            && pair[0].2 != pair[1].2
            && !(exact_keys.contains(&pair[0].1) && exact_keys.contains(&pair[1].1))
        {
            return Err(failure(format!(
                "distinct exact intersection points {:?} and {:?} collapsed to output vertex {}",
                pair[0].1, pair[1].1, pair[0].0
            )));
        }
    }
    Ok(())
}

fn materialize_embedded_points(
    mut sources: Vec<(PointKey, EmbeddedIntersectionSource)>,
    vertices: &HashMap<PointKey, u32>,
    operand: ArrangementOperand,
    limits: ArrangementLimits,
) -> ArrangementResultValue<Vec<EmbeddedIntersectionPoint>> {
    sources.sort_unstable_by_key(|entry| *entry);
    sources.dedup();
    let mut records = Vec::<(u32, EmbeddedIntersectionSource)>::new();
    records
        .try_reserve_exact(sources.len())
        .map_err(|_| ArrangementError::AllocationFailed)?;
    for (key, source) in sources {
        let &vertex =
            vertices
                .get(&key)
                .ok_or_else(|| ArrangementError::UncertifiableMaterialization {
                    operand,
                    message: format!("intersection point {key:?} was not embedded"),
                })?;
        records.push((vertex, source));
    }
    records.sort_unstable();
    records.dedup();
    let point_count = records
        .iter()
        .map(|record| record.0)
        .enumerate()
        .filter(|(index, vertex)| *index == 0 || records[*index - 1].0 != *vertex)
        .count();
    check_limit(
        "embedded points per operand",
        point_count,
        limits.max_output_vertices_per_operand,
    )?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(point_count)
        .map_err(|_| ArrangementError::AllocationFailed)?;
    let mut start = 0;
    while start < records.len() {
        let vertex = records[start].0;
        let mut end = start + 1;
        while end < records.len() && records[end].0 == vertex {
            end += 1;
        }
        let mut sources = Vec::new();
        sources
            .try_reserve_exact(end - start)
            .map_err(|_| ArrangementError::AllocationFailed)?;
        sources.extend(records[start..end].iter().map(|record| record.1));
        output.push(EmbeddedIntersectionPoint { vertex, sources });
        start = end;
    }
    Ok(output)
}

#[derive(Clone, Copy)]
struct LocalArrangementBounds {
    points: usize,
    fragments: usize,
    embedded_records: usize,
    scratch_bytes: usize,
}

fn local_arrangement_bounds(
    input: &TriangleInput,
) -> ArrangementResultValue<LocalArrangementBounds> {
    let constraint_count = input.constraints.len();
    let point_count = input.points.len();
    let planar_constraints = constraint_count
        .checked_add(3)
        .ok_or(ArrangementError::AllocationFailed)?;
    let crossings = planar_constraints
        .checked_mul(planar_constraints.saturating_sub(1))
        .and_then(|value| value.checked_div(2))
        .ok_or(ArrangementError::AllocationFailed)?;
    let points = 3_usize
        .checked_add(
            constraint_count
                .checked_mul(2)
                .ok_or(ArrangementError::AllocationFailed)?,
        )
        .and_then(|value| value.checked_add(point_count))
        .and_then(|value| value.checked_add(crossings))
        .ok_or(ArrangementError::AllocationFailed)?;
    let fragments = points
        .checked_mul(2)
        .ok_or(ArrangementError::AllocationFailed)?;
    let embedded_records = fragments
        .checked_mul(3)
        .and_then(|value| value.checked_mul(constraint_count))
        .ok_or(ArrangementError::AllocationFailed)?;
    // Covers the fragment vector plus the splitter's projected points,
    // constraints, crossing scratch, CDT handles, and incidence audit. It is
    // intentionally conservative because those private implementation types
    // may change without weakening this public resource ceiling.
    let scratch_bytes = points
        .checked_mul(256)
        .and_then(|bytes| bytes.checked_add(fragments.checked_mul(size_of::<SurfaceFragment>())?))
        .ok_or(ArrangementError::AllocationFailed)?;
    Ok(LocalArrangementBounds {
        points,
        fragments,
        embedded_records,
        scratch_bytes,
    })
}

/// Additional live records for the exact materializer. The common splitter
/// allowance already covers the projected points, mesh fragments and indices.
/// Count the exact definitions, constraint supports, locally materialized
/// channels and persistent key maps separately.
fn exact_local_workspace(
    input: &TriangleInput,
    local: &LocalArrangementBounds,
    vertex_keys: usize,
    point_keys: usize,
    rounded_aliases: usize,
) -> Option<usize> {
    let constraints = input.constraints.len();
    let refs = constraints.checked_mul(2)?.checked_add(input.points.len())?;
    let crossings = constraints.checked_mul(constraints.saturating_sub(1))? / 2;
    let points = 3usize.checked_add(refs)?.checked_add(crossings)?;
    // Each constraint can split at every other local point. split_at_points
    // retains the old segment list while constructing the replacement list.
    let pieces = constraints.checked_mul(points.saturating_sub(1))?;
    let arrays = [
        (points, size_of::<ExactLocalVertex>() + size_of::<Option<u32>>() + size_of::<([u32; 3], u32)>()),
        // A facet joins at most one additional root per placed point. Keep
        // space for both the retained map and its sorted (id, root) pairs.
        (rounded_aliases.checked_add(points)?, 2 * size_of::<(u32, u32)>() + 2 * size_of::<usize>()),
        (local.fragments.checked_mul(3)?, size_of::<[[u32; 3]; 2]>() + 2 * size_of::<usize>()),
        (refs, size_of::<(ExactVertexKey, Option<u8>, &ExactPoint)>()
            + size_of::<(PointKey, u32)>() + size_of::<&ExactPoint>() + size_of::<Option<u8>>()),
        (constraints, size_of::<LocalConstraint>() + size_of::<SmallVec<[EmbeddedIntersectionSource; 2]>>()
            + size_of::<EmbeddedIntersectionSource>()),
        (crossings, size_of::<Box<ExactPoint>>() + size_of::<ExactPoint>() + size_of::<(Key, ExactPoint)>()),
        (pieces, 2 * size_of::<(u32, u32, Support, u32)>() + size_of::<(u32, u32)>()
            + size_of::<(u32, u32, u32)>()),
        (local.embedded_records, size_of::<(u32, u32, EmbeddedIntersectionSource)>()),
        (vertex_keys.checked_add(points)?, size_of::<(ExactVertexKey, u32)>() + 2 * size_of::<usize>()),
        (point_keys.checked_add(refs)?, size_of::<PointKey>() + 2 * size_of::<usize>()),
    ];
    arrays.into_iter().try_fold(0usize, |sum, (count, width)| {
        sum.checked_add(count.checked_mul(width)?)
    })
}

#[allow(clippy::too_many_arguments)]
fn preflight_local_materialization(
    current_vertices: usize,
    current_triangles: usize,
    current_embedded_records: usize,
    source_vertices: usize,
    attributes: &MeshAttributes,
    input_bytes: usize,
    point_source_count: usize,
    matching_keys_per_vertex: usize,
    local: LocalArrangementBounds,
    contact_vertex_equivalence: &mut Option<ContactVertexEquivalenceBuilder>,
    limits: ArrangementLimits,
) -> ArrangementResultValue<()> {
    let vertices = current_vertices
        .checked_add(local.points)
        .ok_or(ArrangementError::AllocationFailed)?;
    let triangles = current_triangles
        .checked_add(local.fragments)
        .ok_or(ArrangementError::AllocationFailed)?;
    let embedded_records = current_embedded_records
        .checked_add(local.embedded_records)
        .ok_or(ArrangementError::AllocationFailed)?;
    check_limit(
        "output vertices per operand",
        vertices,
        limits.max_output_vertices_per_operand,
    )?;
    check_limit(
        "output triangles per operand",
        triangles,
        limits.max_output_triangles_per_operand,
    )?;
    check_limit(
        "embedded edge records per operand",
        embedded_records,
        limits.max_provenance_records_per_operand,
    )?;
    let equivalence_growth = local
        .points
        .checked_mul(matching_keys_per_vertex)
        .ok_or(ArrangementError::AllocationFailed)?;
    let (equivalence_records, equivalence_bytes) = contact_vertex_equivalence
        .as_ref()
        .map_or(Ok((0, 0)), |builder| {
            builder.preflight_growth(equivalence_growth)
        })?;
    let provenance = source_vertices
        .checked_add(
            triangles
                .checked_mul(4)
                .ok_or(ArrangementError::AllocationFailed)?,
        )
        .and_then(|count| count.checked_add(equivalence_records))
        .ok_or(ArrangementError::AllocationFailed)?;
    check_limit(
        "provenance records per operand",
        provenance,
        limits.max_provenance_records_per_operand,
    )?;
    let hash_bytes = hash_map_logical_bytes(vertices, point_source_count)?;
    let extra = input_bytes
        .checked_add(local.scratch_bytes)
        .and_then(|bytes| bytes.checked_add(hash_bytes))
        .and_then(|bytes| bytes.checked_add(equivalence_bytes))
        .ok_or(ArrangementError::AllocationFailed)?;
    check_workspace(
        vertices,
        triangles,
        provenance,
        embedded_records,
        attributes,
        extra,
        limits,
    )?;
    if let Some(builder) = contact_vertex_equivalence {
        builder.approved_record_count = equivalence_records;
    }
    Ok(())
}

fn hash_map_logical_bytes(
    generated_vertices: usize,
    contact_vertices: usize,
) -> ArrangementResultValue<usize> {
    generated_vertices
        .checked_mul(size_of::<GeneratedVertexKey>() + size_of::<u32>() + 2 * size_of::<usize>())
        .and_then(|bytes| {
            bytes.checked_add(
                contact_vertices.checked_mul(
                    size_of::<PointKey>() + size_of::<u32>() + 2 * size_of::<usize>(),
                )?,
            )
        })
        .ok_or(ArrangementError::AllocationFailed)
}

fn preflight_planar_work(
    a: &OperandInputs,
    b: &OperandInputs,
    limits: ArrangementLimits,
) -> ArrangementResultValue<u64> {
    let left = preflight_planar_work_one(a, limits)?;
    let right = preflight_planar_work_one(
        b,
        ArrangementLimits {
            max_planar_pair_tests: limits.max_planar_pair_tests.saturating_sub(left),
            ..limits
        },
    )?;
    left.checked_add(right)
        .ok_or(ArrangementError::WorkLimitExceeded {
            required: u64::MAX,
            limit: limits.max_planar_pair_tests,
        })
}

fn preflight_planar_work_one(
    inputs: &OperandInputs,
    limits: ArrangementLimits,
) -> ArrangementResultValue<u64> {
    let mut work = 0_u64;
    for input in &inputs.triangles {
        let count = input.constraints.len().saturating_add(3) as u64;
        let local = count.saturating_mul(count.saturating_sub(1)) / 2;
        work = work.saturating_add(local);
        if work > limits.max_planar_pair_tests {
            return Err(ArrangementError::WorkLimitExceeded {
                required: work,
                limit: limits.max_planar_pair_tests,
            });
        }
    }
    Ok(work)
}

fn validate_mesh_counts(mesh: &Mesh, operand: ArrangementOperand) -> ArrangementResultValue<()> {
    if mesh.vertex_count() > u32::MAX as usize {
        return Err(ArrangementError::IndexOverflow {
            entity: match operand {
                ArrangementOperand::A => "operand A vertices",
                ArrangementOperand::B => "operand B vertices",
                ArrangementOperand::SelfMesh => "self-mesh vertices",
            },
            count: mesh.vertex_count(),
        });
    }
    if mesh.triangle_count() > u32::MAX as usize {
        return Err(ArrangementError::IndexOverflow {
            entity: match operand {
                ArrangementOperand::A => "operand A triangles",
                ArrangementOperand::B => "operand B triangles",
                ArrangementOperand::SelfMesh => "self-mesh triangles",
            },
            count: mesh.triangle_count(),
        });
    }
    Ok(())
}

/// Whether the intersection graph's transverse contacts come from the exact
/// narrow phase (zero proximity tolerances).
fn exact_contacts(options: IntersectionOptions) -> bool {
    options.absolute_tolerance == 0.0 && options.relative_tolerance == 0.0
}

fn arrangement_tolerance(
    a: MeshColliderInstance<'_>,
    b: MeshColliderInstance<'_>,
    options: IntersectionOptions,
) -> f64 {
    let bounds_a = a.collider().mesh().bounds().transformed(a.transform());
    let bounds_b = b.collider().mesh().bounds().transformed(b.transform());
    let bounds = bounds_a.union(bounds_b);
    let extent = bounds.extent().abs().max_element() as f64;
    let coordinate_magnitude = bounds.min.abs().max(bounds.max.abs()).max_element() as f64;
    (options.absolute_tolerance + options.relative_tolerance * extent)
        .max(extent * 1.0e-7)
        .max(coordinate_magnitude * f64::from(f32::EPSILON))
        .max(f64::from(f32::MIN_POSITIVE))
}

fn triangle_provenance_for(mesh: &Mesh, triangle: u32) -> ArrangementTriangleProvenance {
    ArrangementTriangleProvenance {
        source_triangle: triangle,
        material_id: mesh
            .triangle_materials()
            .map(|materials| materials[triangle as usize]),
    }
}

fn push_vertex_occurrence(
    provenance: &mut Vec<ArrangementVertexOccurrence>,
    triangle: u32,
    barycentric: [f64; 3],
) -> ArrangementResultValue<()> {
    try_push(
        provenance,
        ArrangementVertexOccurrence::SourceTriangle {
            triangle,
            barycentric,
        },
    )
}

fn canonicalize_vertex_provenance(provenance: &mut [Vec<ArrangementVertexOccurrence>]) {
    for occurrences in provenance {
        occurrences.sort_unstable_by(compare_occurrences);
        occurrences.dedup();
    }
}

fn compare_occurrences(
    left: &ArrangementVertexOccurrence,
    right: &ArrangementVertexOccurrence,
) -> Ordering {
    match (left, right) {
        (
            ArrangementVertexOccurrence::SourceVertex { vertex: left },
            ArrangementVertexOccurrence::SourceVertex { vertex: right },
        ) => left.cmp(right),
        (ArrangementVertexOccurrence::SourceVertex { .. }, _) => Ordering::Less,
        (_, ArrangementVertexOccurrence::SourceVertex { .. }) => Ordering::Greater,
        (
            ArrangementVertexOccurrence::SourceTriangle {
                triangle: left_triangle,
                barycentric: left_barycentric,
            },
            ArrangementVertexOccurrence::SourceTriangle {
                triangle: right_triangle,
                barycentric: right_barycentric,
            },
        ) => left_triangle.cmp(right_triangle).then_with(|| {
            left_barycentric
                .iter()
                .zip(right_barycentric)
                .map(|(left, right)| left.total_cmp(right))
                .find(|order| !order.is_eq())
                .unwrap_or(Ordering::Equal)
        }),
    }
}

#[derive(Clone, Copy)]
struct ChannelTransform {
    normal: Mat3,
    direction: Mat3,
    orientation_sign: f32,
}

impl ChannelTransform {
    fn new(transform: Mat4, operand: ArrangementOperand) -> ArrangementResultValue<Self> {
        let linear = Mat3::from_mat4(transform);
        let scale = linear
            .x_axis
            .abs()
            .max(linear.y_axis.abs())
            .max(linear.z_axis.abs())
            .max_element();
        if scale == 0.0 || !scale.is_finite() {
            return Err(ArrangementError::UncertifiableMaterialization {
                operand,
                message: "instance direction transform has no finite nonzero f32 scale".into(),
            });
        }
        let divide = |axis: Vec3| Vec3::new(axis.x / scale, axis.y / scale, axis.z / scale);
        let direction = Mat3::from_cols(
            divide(linear.x_axis),
            divide(linear.y_axis),
            divide(linear.z_axis),
        );
        let determinant = direction.determinant();
        if determinant == 0.0 || !determinant.is_finite() {
            return Err(ArrangementError::UncertifiableMaterialization {
                operand,
                message: "instance direction transform collapses at f32 precision".into(),
            });
        }
        Ok(Self {
            normal: direction,
            direction,
            orientation_sign: determinant.signum(),
        })
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct VertexChannels {
    normal: Option<[f32; 3]>,
    tangent: Option<[f32; 4]>,
    tex_coord: Option<[f32; 2]>,
    color: Option<[f32; 4]>,
}

/// Sparse union of materialized vertices co-located on a single source facet.
#[derive(Default)]
struct RoundedVertexAliases(HashMap<u32, u32>);

impl RoundedVertexAliases {
    fn root(&self, mut id: u32) -> u32 {
        while let Some(&parent) = self.0.get(&id) {
            id = parent;
        }
        id
    }

    fn join(&mut self, a: u32, b: u32, source_count: usize) -> ArrangementResultValue<()> {
        let a = self.root(a);
        let b = self.root(b);
        let high = a.max(b);
        if a != b && high as usize >= source_count {
            self.0.try_reserve(1).map_err(|_| ArrangementError::AllocationFailed)?;
            self.0.insert(high, a.min(b));
        }
        Ok(())
    }

    fn into_sorted(self) -> ArrangementResultValue<Vec<(u32, u32)>> {
        let mut pairs = Vec::new();
        pairs.try_reserve_exact(self.0.len()).map_err(|_| ArrangementError::AllocationFailed)?;
        pairs.extend(self.0.keys().map(|&id| (id, self.root(id))));
        pairs.sort_unstable();
        Ok(pairs)
    }
}

fn retain_indexed<T>(values: &mut Vec<T>, mut keep: impl FnMut(u32) -> bool) {
    let mut index = 0;
    values.retain(|_| {
        let retain = keep(index);
        index += 1;
        retain
    });
}

struct AttributeChannels {
    normals: Option<Vec<[f32; 3]>>,
    tangents: Option<Vec<[f32; 4]>>,
    tex_coords: Option<Vec<[f32; 2]>>,
    colors: Option<Vec<[f32; 4]>>,
}

impl AttributeChannels {
    fn retain_indices(&mut self, keep: impl Copy + Fn(u32) -> bool) {
        if let Some(values) = &mut self.normals {
            retain_indexed(values, keep);
        }
        if let Some(values) = &mut self.tangents {
            retain_indexed(values, keep);
        }
        if let Some(values) = &mut self.tex_coords {
            retain_indexed(values, keep);
        }
        if let Some(values) = &mut self.colors {
            retain_indexed(values, keep);
        }
    }

    fn push(&mut self, channels: VertexChannels) -> ArrangementResultValue<()> {
        if let (Some(output), Some(value)) = (&mut self.normals, channels.normal) {
            try_push(output, value)?;
        }
        if let (Some(output), Some(value)) = (&mut self.tangents, channels.tangent) {
            try_push(output, value)?;
        }
        if let (Some(output), Some(value)) = (&mut self.tex_coords, channels.tex_coord) {
            try_push(output, value)?;
        }
        if let (Some(output), Some(value)) = (&mut self.colors, channels.color) {
            try_push(output, value)?;
        }
        Ok(())
    }

    fn into_attributes(self) -> MeshAttributes {
        MeshAttributes {
            normals: self.normals,
            tangents: self.tangents,
            tex_coords_0: self.tex_coords,
            colors_0: self.colors,
        }
    }
}

fn transformed_source_channels(
    mesh: &Mesh,
    transform: ChannelTransform,
) -> ArrangementResultValue<AttributeChannels> {
    let source = mesh.attributes();
    let mut output = AttributeChannels {
        normals: source.normals.as_ref().map(|_| Vec::new()),
        tangents: source.tangents.as_ref().map(|_| Vec::new()),
        tex_coords: source.tex_coords_0.as_ref().map(|_| Vec::new()),
        colors: source.colors_0.as_ref().map(|_| Vec::new()),
    };
    for vertex in 0..mesh.vertex_count() {
        output.push(transform_channels(
            VertexChannels {
                normal: source.normals.as_ref().map(|values| values[vertex]),
                tangent: source.tangents.as_ref().map(|values| values[vertex]),
                tex_coord: source.tex_coords_0.as_ref().map(|values| values[vertex]),
                color: source.colors_0.as_ref().map(|values| values[vertex]),
            },
            transform,
        ))?;
    }
    Ok(output)
}

fn interpolated_channels(
    mesh: &Mesh,
    triangle: u32,
    barycentric: [f32; 3],
    transform: ChannelTransform,
) -> VertexChannels {
    let source = mesh.attributes();
    let indices = mesh.triangles()[triangle as usize];
    transform_channels(
        VertexChannels {
            normal: source
                .normals
                .as_ref()
                .map(|values| interpolate(values, indices, barycentric)),
            tangent: source
                .tangents
                .as_ref()
                .map(|values| interpolate(values, indices, barycentric)),
            tex_coord: source
                .tex_coords_0
                .as_ref()
                .map(|values| interpolate(values, indices, barycentric)),
            color: source
                .colors_0
                .as_ref()
                .map(|values| interpolate(values, indices, barycentric)),
        },
        transform,
    )
}

fn transform_channels(mut channels: VertexChannels, transform: ChannelTransform) -> VertexChannels {
    if let Some(normal) = channels.normal {
        channels.normal =
            Some(normalize_scale_safe(transform.normal * Vec3::from(normal)).to_array());
    }
    if let Some(tangent) = channels.tangent {
        let direction = normalize_scale_safe(
            transform.direction * Vec3::new(tangent[0], tangent[1], tangent[2]),
        );
        channels.tangent = Some([
            direction.x,
            direction.y,
            direction.z,
            tangent[3] * transform.orientation_sign,
        ]);
    }
    channels
}

fn normalize_scale_safe(direction: Vec3) -> Vec3 {
    let scale = direction.abs().max_element();
    if scale == 0.0 || !scale.is_finite() {
        Vec3::ZERO
    } else {
        (direction / scale).normalize_or_zero()
    }
}

fn interpolate<const N: usize>(
    values: &[[f32; N]],
    triangle: [u32; 3],
    barycentric: [f32; 3],
) -> [f32; N] {
    std::array::from_fn(|component| {
        (0..3)
            .map(|corner| values[triangle[corner] as usize][component] * barycentric[corner])
            .sum()
    })
}

fn check_workspace(
    vertices: usize,
    triangles: usize,
    provenance: usize,
    embedded_records: usize,
    attributes: &MeshAttributes,
    extra_bytes: usize,
    limits: ArrangementLimits,
) -> ArrangementResultValue<()> {
    let channel_bytes = usize::from(attributes.normals.is_some()) * size_of::<[f32; 3]>()
        + usize::from(attributes.tangents.is_some()) * size_of::<[f32; 4]>()
        + usize::from(attributes.tex_coords_0.is_some()) * size_of::<[f32; 2]>()
        + usize::from(attributes.colors_0.is_some()) * size_of::<[f32; 4]>();
    let required = vertices
        .checked_mul(
            size_of::<[f32; 3]>() + channel_bytes + size_of::<Vec<ArrangementVertexOccurrence>>(),
        )
        .and_then(|bytes| {
            bytes.checked_add(
                triangles.checked_mul(
                    size_of::<[u32; 3]>() + size_of::<ArrangementTriangleProvenance>(),
                )?,
            )
        })
        .and_then(|bytes| {
            bytes.checked_add(provenance.checked_mul(size_of::<ArrangementVertexOccurrence>())?)
        })
        .and_then(|bytes| {
            bytes.checked_add(embedded_records.checked_mul(size_of::<EmbeddedEdgeRecord>())?)
        })
        .and_then(|bytes| bytes.checked_add(extra_bytes))
        .ok_or(ArrangementError::AllocationFailed)?;
    check_limit(
        "workspace bytes per operand",
        required,
        limits.max_workspace_bytes_per_operand,
    )
}

fn compare_tagged_points(left: &TaggedPoint, right: &TaggedPoint) -> Ordering {
    left.key.cmp(&right.key).then_with(|| {
        position_bits_f32(left.position.to_array())
            .cmp(&position_bits_f32(right.position.to_array()))
            .then_with(|| {
                position_bits(left.exact_position).cmp(&position_bits(right.exact_position))
            })
    })
}

fn compare_constraints(left: &TaggedConstraint, right: &TaggedConstraint) -> Ordering {
    canonical_constraint_key(*left)
        .cmp(&canonical_constraint_key(*right))
        .then_with(|| left.source.cmp(&right.source))
}

fn canonical_constraint_key(constraint: TaggedConstraint) -> [(PointKey, [u32; 3]); 2] {
    let mut key = constraint
        .endpoints
        .map(|point| (point.key, position_bits_f32(point.position.to_array())));
    key.sort_unstable();
    key
}

fn canonical_cut_key(cut: CutSegment) -> [[u32; 3]; 2] {
    let mut key = [
        position_bits_f32(cut.start.to_array()),
        position_bits_f32(cut.end.to_array()),
    ];
    key.sort_unstable();
    key
}

fn point_on_segment(point: Vec3, start: Vec3, end: Vec3, tolerance: f64) -> bool {
    let point = DVec3::from_array(point.to_array().map(f64::from));
    let start = DVec3::from_array(start.to_array().map(f64::from));
    let end = DVec3::from_array(end.to_array().map(f64::from));
    let direction = end - start;
    let length_squared = direction.length_squared();
    if length_squared == 0.0 {
        return point.distance(start)
            <= materialization_tolerance(
                Vec3::from_array(point.to_array().map(|value| value as f32)),
                tolerance,
            );
    }
    let parameter = (point - start).dot(direction) / length_squared;
    if !(-f64::EPSILON..=1.0 + f64::EPSILON).contains(&parameter) {
        return false;
    }
    let closest = start + direction * parameter.clamp(0.0, 1.0);
    point.distance(closest)
        <= materialization_tolerance(
            Vec3::from_array(point.to_array().map(|value| value as f32)),
            tolerance,
        )
}

fn materialization_tolerance(position: Vec3, tolerance: f64) -> f64 {
    tolerance.max(
        f64::from(position.abs().max_element()) * f64::from(f32::EPSILON) * 16.0
            + f64::from(f32::from_bits(1)) * 16.0,
    )
}

fn transform_position(transform: Mat4, position: Vec3) -> Vec3 {
    if transform == Mat4::IDENTITY {
        position
    } else {
        Vec3::from(ExactPoint::explicit(position.to_array().map(f64::from)).world_f32(transform))
    }
}

fn validate_transformed_triangles(
    source: &Mesh,
    world_vertices: &[[f32; 3]],
    operand: ArrangementOperand,
) -> ArrangementResultValue<()> {
    for (triangle, &indices) in source.triangles().iter().enumerate() {
        let local = indices.map(|vertex| source.vertices()[vertex as usize]);
        let world = indices.map(|vertex| world_vertices[vertex as usize]);
        if !crate::topology::triangle_is_degenerate_coordinates(local)
            && crate::topology::triangle_is_degenerate_coordinates(world)
        {
            return Err(ArrangementError::UncertifiableMaterialization {
                operand,
                message: format!(
                    "source triangle {triangle} collapses under the world-space f32 transform"
                ),
            });
        }
    }
    Ok(())
}

fn to_f32_position(position: [f64; 3]) -> ArrangementResultValue<Vec3> {
    let value = Vec3::new(position[0] as f32, position[1] as f32, position[2] as f32);
    if value.is_finite() {
        Ok(value)
    } else {
        Err(ArrangementError::UnrepresentablePosition)
    }
}

fn tagged_point(key: PointKey, exact_position: [f64; 3]) -> ArrangementResultValue<TaggedPoint> {
    Ok(TaggedPoint {
        key,
        exact_position,
        position: to_f32_position(exact_position)?,
    })
}

fn position_bits(position: [f64; 3]) -> [u64; 3] {
    position.map(|value| if value == 0.0 { 0 } else { value.to_bits() })
}

fn position_bits_f32(position: [f32; 3]) -> [u32; 3] {
    position.map(|value| if value == 0.0 { 0 } else { value.to_bits() })
}

fn checked_u32(value: usize, entity: &'static str) -> ArrangementResultValue<u32> {
    u32::try_from(value).map_err(|_| ArrangementError::IndexOverflow {
        entity,
        count: value,
    })
}

fn check_limit(
    resource: &'static str,
    required: usize,
    limit: usize,
) -> ArrangementResultValue<()> {
    if required > limit {
        Err(ArrangementError::LimitExceeded {
            resource,
            required,
            limit,
        })
    } else {
        Ok(())
    }
}

fn try_push<T>(values: &mut Vec<T>, value: T) -> ArrangementResultValue<()> {
    values
        .try_reserve(1)
        .map_err(|_| ArrangementError::AllocationFailed)?;
    values.push(value);
    Ok(())
}


/// Exact definitions of the intersection graph's points, for the exact
/// per-triangle materializer.
///
/// With zero proximity tolerances and one shared frame (equal instance
/// transforms), every transverse contact of the graph is decided by
/// `exact::tritri` on the operands' local f32 coordinates, so each graph
/// point's source features name the simplices that exactly contain it. The
/// point is then the exact intersection of those simplices (an explicit
/// source vertex or an edge-plane intersection), and the materializer
/// triangulates every touched source triangle with exact predicates on those
/// implicit points: vertex identity follows the source features, never a
/// distance. During world-space f32 materialization, rounded coincident
/// contact vertices on one source facet share an output index and retain
/// their provenance. Zero-area fragments are omitted.
struct ExactGraph<'a> {
    /// Operand meshes in the shared local frame (A, B; the same mesh twice
    /// for a self arrangement).
    meshes: [&'a Mesh; 2],
    self_mode: bool,
    /// Source features of every graph point (A side, B side).
    graph_points: &'a [crate::IntersectionPoint],
    /// Exact point of every graph point; `None` when the point is not
    /// exactly defined (it touches a coplanar or degenerate pair), which
    /// sends the triangles using it to the tolerance materializer.
    points: Vec<Option<ExactPoint>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ExactVertexKey {
    /// A graph point on a source edge: shared by every triangle of the edge.
    Edge { point: u32, edge: [u32; 2] },
    /// A graph point inside one source triangle.
    Interior { point: u32, triangle: u32 },
    /// The crossing of two constraint supports inside one source triangle
    /// (a transverse triple point of the operand).
    Crossing { triangle: u32, supports: [u32; 2] },
}

#[derive(Clone, Copy, Debug)]
enum ExactLocalVertex {
    Corner(u32),
    Generated {
        key: ExactVertexKey,
        world_position: [f32; 3],
        barycentric: [f64; 3],
        channels: VertexChannels,
    },
}

/// One source triangle triangulated exactly.
struct ExactTriangleSplit {
    /// Local triangles over representative local indices.
    triangles: Vec<[u32; 3]>,
    /// Vertex of every local index.
    vertices: Vec<ExactLocalVertex>,
    /// Representative local index of every point key of the input.
    keys: Vec<(PointKey, u32)>,
    /// Atomic constraint edges (representative local indices) with their
    /// sources.
    edges: Vec<(u32, u32, EmbeddedIntersectionSource)>,
}

fn local_point(mesh: &Mesh, vertex: u32) -> P3 {
    mesh.vertices()[vertex as usize].map(f64::from)
}

fn local_triangle(mesh: &Mesh, triangle: u32) -> [P3; 3] {
    mesh.triangles()[triangle as usize].map(|vertex| local_point(mesh, vertex))
}

/// The exact intersection of line `pq` with the plane of `plane`, when the
/// line strictly crosses that plane.
fn exact_line_plane(line: [P3; 2], plane: [P3; 3]) -> Option<ExactPoint> {
    let side = |point: P3| orient3d(plane[0], plane[1], plane[2], point);
    if side(line[0]) * side(line[1]) >= 0 {
        return None;
    }
    Some(ExactPoint::new(PointDef::Lpi {
        p: line[0],
        q: line[1],
        r: plane[0],
        s: plane[1],
        t: plane[2],
    }))
}

impl<'a> ExactGraph<'a> {
    fn logical_bytes(&self) -> usize {
        std::mem::size_of_val(self.points.as_slice())
    }

    fn new(
        meshes: [&'a Mesh; 2],
        self_mode: bool,
        intersection: &'a crate::MeshIntersection,
        input_bytes: usize,
        limits: ArrangementLimits,
    ) -> ArrangementResultValue<Self> {
        // The query owns graph_points. We own the parallel exact definitions
        // and a temporary availability mask while those definitions are built.
        let required = intersection.points.len()
            .checked_mul(size_of::<Option<ExactPoint>>() + size_of::<bool>())
            .and_then(|bytes| bytes.checked_add(input_bytes))
            .ok_or(ArrangementError::AllocationFailed)?;
        check_limit("workspace bytes per operand", required, limits.max_workspace_bytes_per_operand)?;
        // Pairs whose contact the exact narrow phase did not decide.
        let inexact_pair = |pair: TrianglePair| {
            let a = local_triangle(meshes[0], pair.triangle_a);
            let b = local_triangle(meshes[1], pair.triangle_b);
            dominant_axis(a).is_none()
                || dominant_axis(b).is_none()
                || b.iter().all(|&point| orient3d(a[0], a[1], a[2], point) == 0)
        };
        let mut usable = vec![true; intersection.points.len()];
        for segment in &intersection.segments {
            if segment.kind != IntersectionSegmentKind::Transverse
                || segment.source_pairs.iter().any(|&pair| inexact_pair(pair))
            {
                for point in segment.points {
                    usable[point as usize] = false;
                }
            }
        }
        for contact in &intersection.point_contacts {
            if contact.kind != TriangleContactKind::Point || inexact_pair(contact.pair) {
                usable[contact.point as usize] = false;
            }
        }
        let define = |(point, usable): (&crate::IntersectionPoint, &bool)| -> Option<ExactPoint> {
            if !*usable {
                return None;
            }
            let occurrence = point.occurrences.first()?;
            let (mesh_a, mesh_b) = (meshes[0], meshes[1]);
            let pair = occurrence.pair;
            let edge_points =
                |mesh: &Mesh, edge: [u32; 2]| edge.map(|vertex| local_point(mesh, vertex));
            match (occurrence.feature_a, occurrence.feature_b) {
                (IntersectionFeature::Vertex { vertex }, _) => {
                    Some(ExactPoint::explicit(local_point(mesh_a, vertex)))
                }
                (_, IntersectionFeature::Vertex { vertex }) => {
                    Some(ExactPoint::explicit(local_point(mesh_b, vertex)))
                }
                (
                    IntersectionFeature::Edge { vertices },
                    IntersectionFeature::Triangle { triangle },
                ) => exact_line_plane(
                    edge_points(mesh_a, vertices),
                    local_triangle(mesh_b, triangle),
                ),
                (
                    IntersectionFeature::Triangle { triangle },
                    IntersectionFeature::Edge { vertices },
                ) => exact_line_plane(
                    edge_points(mesh_b, vertices),
                    local_triangle(mesh_a, triangle),
                ),
                (
                    IntersectionFeature::Edge { vertices: edge_a },
                    IntersectionFeature::Edge { vertices: edge_b },
                ) => exact_line_plane(
                    edge_points(mesh_a, edge_a),
                    local_triangle(mesh_b, pair.triangle_b),
                )
                .or_else(|| {
                    exact_line_plane(
                        edge_points(mesh_b, edge_b),
                        local_triangle(mesh_a, pair.triangle_a),
                    )
                }),
                _ => None,
            }
        };
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        let points = {
            use rayon::prelude::*;
            intersection
                .points
                .par_iter()
                .zip(&usable)
                .with_min_len(256)
                .map(define)
                .collect()
        };
        #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
        let points = intersection.points.iter().zip(&usable).map(define).collect();
        Ok(Self {
            meshes,
            self_mode,
            graph_points: &intersection.points,
            points,
        })
    }

    fn feature(&self, point: u32) -> Option<(IntersectionFeature, IntersectionFeature)> {
        self.graph_points.get(point as usize).map(|p| (p.feature_a, p.feature_b))
    }

    /// The source feature of graph point `point` on `triangle` of the
    /// operand at `side` (0 = A, 1 = B).
    fn own_feature(&self, point: u32, side: usize, triangle: u32) -> Option<IntersectionFeature> {
        let (feature_a, feature_b) = self.feature(point)?;
        let indices = self.meshes[side].triangles()[triangle as usize];
        let on = |feature: IntersectionFeature| match feature {
            IntersectionFeature::Vertex { vertex } => indices.contains(&vertex),
            IntersectionFeature::Edge { vertices } => {
                vertices[0] != vertices[1]
                    && indices.contains(&vertices[0])
                    && indices.contains(&vertices[1])
            }
            IntersectionFeature::Triangle { triangle: other } => other == triangle,
        };
        if !self.self_mode {
            let feature = if side == 0 { feature_a } else { feature_b };
            return on(feature).then_some(feature);
        }
        let dimension = |feature: &IntersectionFeature| match feature {
            IntersectionFeature::Vertex { .. } => 0,
            IntersectionFeature::Edge { .. } => 1,
            IntersectionFeature::Triangle { .. } => 2,
        };
        [feature_a, feature_b]
            .into_iter()
            .filter(|&feature| on(feature))
            .min_by_key(dimension)
    }

    /// Exactly triangulates source `triangle` of the operand at `side` with
    /// its contact points and constraints. `None` when an input is not
    /// exactly defined (coplanar contacts, feature keys, degenerate
    /// triangles); the caller then uses the tolerance materializer.
    fn split(
        &self,
        side: usize,
        triangle: u32,
        input: &TriangleInput,
        transform: Mat4,
        rounded: bool,
    ) -> Option<Result<ExactTriangleSplit, String>> {
        let mesh = self.meshes[side];
        let other_mesh = self.meshes[1 - side];
        let indices = mesh.triangles()[triangle as usize];
        let corner_points = local_triangle(mesh, triangle);
        let (axis, axis_sign) = dominant_axis(corner_points)?;
        let corners = corner_points.map(ExactPoint::explicit);

        let mut extras: Vec<(ExactVertexKey, Option<u8>, &ExactPoint)> = Vec::new();
        let mut keys: Vec<(PointKey, u32)> = Vec::new();
        let mut local_of = |key: PointKey, keys: &mut Vec<(PointKey, u32)>| -> Option<u32> {
            if let Some(&(_, local)) = keys.iter().find(|entry| entry.0 == key) {
                return Some(local);
            }
            let PointKey::Graph { point, .. } = key else {
                return None;
            };
            let exact = self.points.get(point as usize)?.as_ref()?;
            let mut extra = |vertex_key: ExactVertexKey, edge: Option<u8>| {
                match extras.iter().position(|entry| entry.0 == vertex_key) {
                    Some(index) => 3 + index as u32,
                    None => {
                        extras.push((vertex_key, edge, exact));
                        2 + extras.len() as u32
                    }
                }
            };
            let local = match self.own_feature(point, side, triangle)? {
                IntersectionFeature::Vertex { vertex } => {
                    indices.iter().position(|&corner| corner == vertex)? as u32
                }
                IntersectionFeature::Edge { vertices } => {
                    let sorted = [vertices[0].min(vertices[1]), vertices[0].max(vertices[1])];
                    let edge = (0..3_u8).find(|&edge| {
                        let (u, v) = (indices[edge as usize], indices[(edge as usize + 1) % 3]);
                        [u.min(v), u.max(v)] == sorted
                    })?;
                    extra(ExactVertexKey::Edge { point, edge: sorted }, Some(edge))
                }
                IntersectionFeature::Triangle { .. } => {
                    extra(ExactVertexKey::Interior { point, triangle }, None)
                }
            };
            keys.push((key, local));
            Some(local)
        };

        for point in &input.points {
            local_of(point.key, &mut keys)?;
        }
        let mut constraints: Vec<LocalConstraint> = Vec::new();
        let mut sources: Vec<SmallVec<[EmbeddedIntersectionSource; 2]>> = Vec::new();
        for constraint in &input.constraints {
            let EmbeddedIntersectionSource::Contact {
                pair,
                kind: TriangleContactKind::Segment,
            } = constraint.source
            else {
                return None;
            };
            let other = if self.self_mode {
                other_triangle(pair, triangle)?
            } else if side == 0 {
                pair.triangle_b
            } else {
                pair.triangle_a
            };
            let start = local_of(constraint.endpoints[0].key, &mut keys)?;
            let end = local_of(constraint.endpoints[1].key, &mut keys)?;
            let (low, high) = (start.min(end), start.max(end));
            if let Some(existing) = constraints.iter().position(|existing| {
                existing.start.min(existing.end) == low && existing.start.max(existing.end) == high
            }) {
                if !sources[existing].contains(&constraint.source) {
                    sources[existing].push(constraint.source);
                }
                continue;
            }
            constraints.push(LocalConstraint {
                start,
                end,
                support: Support::Plane {
                    face: other,
                    points: local_triangle(other_mesh, other),
                },
            });
            let mut list = SmallVec::new();
            list.push(constraint.source);
            sources.push(list);
        }

        let extra_points: Vec<&ExactPoint> = extras.iter().map(|entry| entry.2).collect();
        let edge_of_point: Vec<Option<u8>> = extras.iter().map(|entry| entry.1).collect();
        let local = match triangulate(
            &corners,
            &extra_points,
            &edge_of_point,
            &constraints,
            axis,
            axis_sign,
            side as u32,
            triangle,
        ) {
            Ok(local) => local,
            Err(message) => return Some(Err(message)),
        };

        let generated = |key, point: &ExactPoint| {
            let weights = TriangleWeights::new(point, corner_points, axis);
            let source = mesh.attributes();
            let values = VertexChannels {
                normal: source.normals.as_ref().map(|v| weights.interpolate(indices.map(|i| v[i as usize]))),
                tangent: source.tangents.as_ref().map(|v| weights.interpolate(indices.map(|i| v[i as usize]))),
                tex_coord: source.tex_coords_0.as_ref().map(|v| weights.interpolate(indices.map(|i| v[i as usize]))),
                color: source.colors_0.as_ref().map(|v| weights.interpolate(indices.map(|i| v[i as usize]))),
            };
            ExactLocalVertex::Generated {
                key,
                world_position: point.world_f32(transform),
                barycentric: weights.to_f64(),
                channels: values,
            }
        };
        let mut vertices: Vec<ExactLocalVertex> =
            Vec::with_capacity(3 + extras.len() + local.crossings.len());
        vertices.extend(indices.map(ExactLocalVertex::Corner));
        for &(key, _, point) in &extras {
            vertices.push(generated(key, point));
        }
        for (key, point) in &local.crossings {
            debug_assert_eq!(key.kind, KeyKind::Crossing);
            let support_face = |ordinal: u32| match constraints[ordinal as usize].support {
                Support::Plane { face, .. } => face,
                Support::Line { .. } => u32::MAX,
            };
            let mut supports = [support_face(key.b0), support_face(key.b1)];
            supports.sort_unstable();
            vertices.push(generated(ExactVertexKey::Crossing { triangle, supports }, point));
        }
        let resolve = |mut index: u32| {
            while (index as usize) < local.alias.len() && local.alias[index as usize] != index {
                index = local.alias[index as usize];
            }
            index
        };
        for entry in &mut keys {
            entry.1 = resolve(entry.1);
        }
        let mut triangles: Vec<_> = local
            .triangles
            .iter()
            .map(|corners| corners.map(resolve))
            .collect();
        let mut edges = Vec::with_capacity(local.constraint_pieces.len());
        for &(u, v, ordinal) in &local.constraint_pieces {
            let (u, v) = (resolve(u), resolve(v));
            if u == v {
                continue;
            }
            for &source in &sources[ordinal as usize] {
                edges.push((u.min(v), u.max(v), source));
            }
        }
        let world = |index: u32| match vertices[index as usize] {
            ExactLocalVertex::Corner(vertex) =>
                transform_position(transform, Vec3::from(mesh.vertices()[vertex as usize])).to_array(),
            ExactLocalVertex::Generated { world_position, .. } => world_position,
        };
        let exact_point = |id: u32| {
            let i = id as usize;
            if i < 3 {
                &corners[i]
            } else if i - 3 < extra_points.len() {
                extra_points[i - 3]
            } else {
                &local.crossings[i - 3 - extra_points.len()].1
            }
        };
        let whole = rounded.then(|| triangles.clone());
        if let Err(message) =
            improve_rounded_fragments(&mut triangles, &edges, world, exact_point, axis, axis_sign)
        {
            // Fragments without area then stay, so that no edge gets lost.
            let Some(whole) = whole else {
                return Some(Err(message));
            };
            triangles = whole;
        }
        Some(Ok(ExactTriangleSplit {
            triangles,
            vertices,
            keys,
            edges,
        }))
    }
}

/// Change only free diagonals. The replacement must cover the same convex
/// quadrilateral in the exact source plane and keep the source winding and
/// non-sliver area in world-space output.
fn improve_rounded_fragments<'a>(
    triangles: &mut Vec<[u32; 3]>,
    constraints: &[(u32, u32, EmbeddedIntersectionSource)],
    world: impl Fn(u32) -> [f32; 3] + Copy,
    exact: impl Fn(u32) -> &'a ExactPoint + Copy,
    local_axis: usize,
    local_sign: i32,
) -> Result<(), String> {
    use crate::exact::predicates::{orient2d, project};

    let sliver = |face: [u32; 3]| {
        // f32 rounding can also make a very thin source facet appear wider.
        // This quality screen only proposes a free edge for a certified flip.
        let [a, b, c] = face.map(|id| DVec3::from_array(exact(id).approx()));
        let (ab, ac, bc) = (b - a, c - a, c - b);
        let longest2 = ab.length_squared().max(ac.length_squared()).max(bc.length_squared());
        ab.cross(ac).length_squared() <= longest2 * longest2 * 1.0e-12
            || crate::topology::triangle_is_degenerate_coordinates(face.map(world))
    };
    if !triangles.iter().copied().any(sliver) {
        return Ok(());
    }
    let source_projection = dominant_axis([0, 1, 2].map(|id| world(id).map(f64::from)));
    let valid = |face: [u32; 3]| {
        let Some((axis, sign)) = source_projection else { return false };
        let [a, b, c] = face.map(|id| project(world(id).map(f64::from), axis));
        orient2d(a, b, c) == sign
            && crate::exact::implicit::orient2d_points(local_axis, face.map(exact)) == local_sign
            && !sliver(face)
    };
    for i in 0..triangles.len() {
        let face = triangles[i];
        if !sliver(face) {
            continue;
        }
        for corner in 0..3 {
            let [a, b, c] = [face[corner], face[(corner + 1) % 3], face[(corner + 2) % 3]];
            if constraints.iter().any(|&(u, v, _)| (u, v) == (a.min(b), a.max(b))) {
                continue;
            }
            let adjacent = triangles.iter().enumerate().find_map(|(j, neighbor)| {
                (0..3).find(|&k| neighbor[k] == b && neighbor[(k + 1) % 3] == a)
                    .map(|k| (j, neighbor[(k + 2) % 3]))
            });
            if let Some((j, d)) = adjacent {
                let left = [a, d, c];
                let right = [d, b, c];
                if valid(left) && valid(right) {
                    triangles[i] = left;
                    triangles[j] = right;
                    break;
                }
            }
        }
    }
    // A nonzero thin triangle still represents area. Only discard triangles
    // for which all three projected orientation predicates give exact zero.
    let before = triangles.len();
    triangles.retain(|face| {
        !sliver(*face) || dominant_axis(face.map(|id| world(id).map(f64::from))).is_some()
    });
    if triangles.len() != before {
        // Vertices with identical rounded coordinates on this facet share
        // their materialized index. Every noncollapsed constraint still
        // needs a supporting edge of a surviving triangle on this facet.
        let edge_key = |a, b| {
            let mut ends = [position_bits_f32(world(a)), position_bits_f32(world(b))];
            ends.sort_unstable();
            ends
        };
        let mut supported = HashSet::new();
        for &[a, b, c] in triangles.iter() {
            supported.extend([edge_key(a, b), edge_key(b, c), edge_key(c, a)]);
        }
        for &(a, b, _) in constraints {
            let edge = edge_key(a, b);
            if edge[0] != edge[1] && !supported.contains(&edge) {
                return Err("rounded constraint has no edge on a surviving facet".into());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triangle(vertices: [[f32; 3]; 3]) -> Mesh {
        Mesh::new(vertices.to_vec(), vec![[0, 1, 2]]).unwrap()
    }

    #[test]
    fn transverse_segment_is_embedded_into_both_operands() {
        let a = triangle([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]]);
        let b = triangle([[0.0, -0.5, -1.0], [0.0, -0.5, 1.0], [0.0, 0.8, 0.0]]);
        let result = arrange_mesh_intersection(
            MeshInstance::new(&a),
            MeshInstance::new(&b),
            ArrangementOptions::default(),
        )
        .unwrap();

        assert!(result.a.mesh.triangle_count() > a.triangle_count());
        assert!(result.b.mesh.triangle_count() > b.triangle_count());
        assert_eq!(result.a.intersection_edges.len(), 1);
        assert_eq!(result.b.intersection_edges.len(), 1);
        assert_eq!(result.a.intersection_points.len(), 2);
        assert_eq!(result.b.intersection_points.len(), 2);
        assert_eq!(&result.a.mesh.vertices()[..a.vertex_count()], a.vertices());
        assert_eq!(&result.b.mesh.vertices()[..b.vertex_count()], b.vertices());
    }

    #[test]
    fn non_contacting_identity_instances_reuse_exact_sources() {
        let a = crate::primitives::cube(2.0).unwrap();
        let b = crate::primitives::cube(1.0).unwrap();
        let result = arrange_mesh_intersection(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, Vec3::splat(10.0)),
            ArrangementOptions::default(),
        )
        .unwrap();

        assert_eq!(result.a.mesh, a);
        assert!(result.a.intersection_edges.is_empty());
        assert!(result.b.intersection_edges.is_empty());
        assert_eq!(result.b.mesh.triangles(), b.triangles());
        assert_eq!(result.b.mesh.vertices()[0][0], b.vertices()[0][0] + 10.0);
    }

    #[test]
    fn self_input_budget_covers_both_contact_sheets() {
        let mesh = transverse_triangle_soup(&[[0.0, 0.0, 0.0]]);
        let graph = MeshCollider::new(&mesh)
            .trace_self_intersection(Mat4::IDENTITY, crate::IntersectionOptions::default())
            .unwrap();
        assert!(!graph.segments.is_empty());
        let build = |limit| build_self_inputs(
            &mesh, Mat4::IDENTITY, &graph, 0.0,
            ArrangementLimits { max_workspace_bytes_per_operand: limit, ..Default::default() },
            None,
        );
        let inputs = build(usize::MAX).unwrap();
        assert_eq!(inputs.constraint_references, 2 * graph.segments.len());
        let bytes = inputs.logical_bytes().unwrap();
        assert!(build(bytes).is_ok());
        assert!(matches!(
            build(bytes - 1),
            Err(ArrangementError::LimitExceeded { resource: "workspace bytes per operand", required, limit })
                if required == bytes && limit == bytes - 1
        ));
    }

    #[test]
    fn transverse_triple_vertices_share_structural_equivalence_deterministically() {
        let mesh = transverse_triangle_soup(&[[0.0, 0.0, 0.0]]);
        let options = ArrangementOptions::default();
        let first = MeshCollider::new(&mesh)
            .arrange_self_intersection(Mat4::IDENTITY, options)
            .unwrap();
        let repeated = MeshCollider::new(&mesh)
            .arrange_self_intersection(Mat4::IDENTITY, options)
            .unwrap();
        assert_eq!(repeated, first);
        let origin_group = first
            .contact_vertex_equivalence
            .iter()
            .find(|group| {
                group.iter().all(|&vertex| {
                    first.arranged.mesh.vertices()[vertex as usize]
                        .into_iter()
                        .all(|coordinate| coordinate == 0.0)
                })
            })
            .expect("the three transverse sheets must share their unique origin event");
        assert_eq!(origin_group.len(), 3);
    }

    #[test]
    fn near_coincident_transverse_events_keep_distinct_structural_keys() {
        let nearby = f32::from_bits(1.0_f32.to_bits() + 8);
        let mesh = transverse_triangle_soup(&[[1.0, 0.0, 0.0], [nearby, 0.0, 0.0]]);
        let vertices = mesh.vertices();
        let first = certified_transverse_triple(
            &mesh,
            vertices,
            0,
            TrianglePair {
                triangle_a: 0,
                triangle_b: 1,
            },
            TrianglePair {
                triangle_a: 0,
                triangle_b: 2,
            },
            [1.0, 0.0, 0.0],
            0.0,
        )
        .unwrap();
        let second = certified_transverse_triple(
            &mesh,
            vertices,
            3,
            TrianglePair {
                triangle_a: 3,
                triangle_b: 4,
            },
            TrianglePair {
                triangle_a: 3,
                triangle_b: 5,
            },
            [nearby, 0.0, 0.0],
            0.0,
        )
        .unwrap();
        assert_eq!(first, [0, 1, 2]);
        assert_eq!(second, [3, 4, 5]);
        assert_ne!(first, second);
    }

    fn transverse_triangle_soup(anchors: &[[f32; 3]]) -> Mesh {
        let mut vertices = Vec::new();
        let mut triangles = Vec::new();
        for anchor in anchors {
            let [x, y, z] = *anchor;
            for triangle in [
                [
                    [x - 1.0, y - 1.0, z],
                    [x + 1.0, y - 1.0, z],
                    [x, y + 1.0, z],
                ],
                [
                    [x, y - 1.0, z - 1.0],
                    [x, y + 1.0, z - 1.0],
                    [x, y, z + 1.0],
                ],
                [
                    [x - 1.0, y, z - 1.0],
                    [x + 1.0, y, z - 1.0],
                    [x, y, z + 1.0],
                ],
            ] {
                let start = vertices.len() as u32;
                vertices.extend(triangle);
                triangles.push([start, start + 1, start + 2]);
            }
        }
        Mesh::new(vertices, triangles).unwrap()
    }
}
