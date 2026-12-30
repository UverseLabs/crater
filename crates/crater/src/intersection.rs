//! Connected, provenance-preserving triangle-mesh intersection graphs.
//!
//! The implementation consumes BoolCompute's f64 triangle-contact evidence.
//! Graph vertices are joined by canonical source-feature identity rather than
//! a spatial epsilon, so disconnected coincident triangle soups remain
//! distinct while adjacent triangles share their exact intersection endpoint.
//! Positive-area coplanar overlap is intrinsically two-dimensional and is
//! therefore returned as pairwise polygons instead of being misrepresented as
//! a one-dimensional curve.

use std::collections::HashMap;
use std::mem::size_of;

use thiserror::Error;

use crate::collision::{
    CollisionEvidenceError, ContactFeatureEvidence, ContactGeometryEvidence, ContactPointEvidence,
    MeshCollider, MeshColliderInstance, TriangleContactEvidence, collect_contact_evidence,
};
use crate::{
    CollisionBroadPhase, CollisionOptions, CollisionSearch, CoplanarContactPolicy, MeshInstance,
    SelfCollisionFilter, TriangleContactKind, TrianglePair,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IntersectionCoplanarPolicy {
    /// Omit every coplanar contact.
    Ignore,
    /// Return positive-area pairwise polygons, but omit coplanar contacts whose
    /// intersection is only a point or segment.
    #[default]
    PairPolygons,
    /// As [`Self::PairPolygons`], additionally retain zero-area coplanar point
    /// and segment contacts. Polygon boundaries remain represented by their
    /// ordered polygon vertices and are not duplicated into the curve graph.
    PairPolygonsAndBoundary,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntersectionLimits {
    /// Maximum BVH node-pair and leaf triangle-pair visits.
    pub max_broad_phase_work: u64,
    pub max_candidate_pairs: usize,
    pub max_contacts: usize,
    pub max_graph_points: usize,
    pub max_graph_segments: usize,
    pub max_provenance_records: usize,
    pub max_coplanar_polygon_vertices: usize,
    /// Conservative logical query-workspace budget. This covers collected
    /// contact evidence, graph output, and graph-construction scratch, but not
    /// allocator bookkeeping or collider acceleration structures. This also
    /// excludes the two temporary BVHs constructed by the one-shot API. Prefer
    /// prepared [`MeshCollider`] values when the caller must control
    /// acceleration-structure lifetime separately from each query.
    pub max_workspace_bytes: usize,
}

impl Default for IntersectionLimits {
    fn default() -> Self {
        Self {
            #[cfg(target_arch = "wasm32")]
            max_broad_phase_work: 250_000_000,
            #[cfg(not(target_arch = "wasm32"))]
            max_broad_phase_work: 1_000_000_000,
            max_candidate_pairs: 8_000_000,
            max_contacts: 8_000_000,
            max_graph_points: 8_000_000,
            max_graph_segments: 8_000_000,
            max_provenance_records: 32_000_000,
            max_coplanar_polygon_vertices: 32_000_000,
            #[cfg(target_arch = "wasm32")]
            max_workspace_bytes: 384 * 1024 * 1024,
            #[cfg(not(target_arch = "wasm32"))]
            max_workspace_bytes: 2 * 1024 * 1024 * 1024,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntersectionOptions {
    pub broad_phase: CollisionBroadPhase,
    pub coplanar: IntersectionCoplanarPolicy,
    pub self_collision: SelfCollisionFilter,
    pub absolute_tolerance: f64,
    pub relative_tolerance: f64,
    pub limits: IntersectionLimits,
}

impl Default for IntersectionOptions {
    fn default() -> Self {
        Self {
            broad_phase: CollisionBroadPhase::Bvh,
            coplanar: IntersectionCoplanarPolicy::PairPolygons,
            self_collision: SelfCollisionFilter::Disabled,
            absolute_tolerance: 0.0,
            relative_tolerance: 0.0,
            limits: IntersectionLimits::default(),
        }
    }
}

#[derive(Debug, Error)]
pub enum IntersectionError {
    #[error("intersection tolerances must be finite and non-negative")]
    InvalidTolerance,
    #[error("intersection {resource} requires {required}, exceeding its configured limit {limit}")]
    LimitExceeded {
        resource: &'static str,
        required: usize,
        limit: usize,
    },
    #[error(
        "intersection broad-phase work requires at least {required} steps, exceeding its configured limit {limit}"
    )]
    WorkLimitExceeded { required: u64, limit: u64 },
    #[error("intersection {entity} count {count} cannot be represented by 32-bit IDs")]
    IndexOverflow { entity: &'static str, count: usize },
    #[error("intersection allocation failed")]
    AllocationFailed,
    #[error(transparent)]
    Source(#[from] crate::Error),
}

pub type IntersectionResultValue<T> = Result<T, IntersectionError>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IntersectionFeature {
    Vertex { vertex: u32 },
    Edge { vertices: [u32; 2] },
    Triangle { triangle: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntersectionPointOccurrence {
    pub pair: TrianglePair,
    pub feature_a: IntersectionFeature,
    pub feature_b: IntersectionFeature,
    pub position: [f64; 3],
    pub position_a: [f64; 3],
    pub position_b: [f64; 3],
    pub barycentric_a: [f64; 3],
    pub barycentric_b: [f64; 3],
}

#[derive(Clone, Debug, PartialEq)]
pub struct IntersectionPoint {
    pub position: [f64; 3],
    pub feature_a: IntersectionFeature,
    pub feature_b: IntersectionFeature,
    pub occurrences: Vec<IntersectionPointOccurrence>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IntersectionSegmentKind {
    Transverse,
    CoplanarBoundary,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntersectionSegment {
    pub points: [u32; 2],
    pub kind: IntersectionSegmentKind,
    pub source_pairs: Vec<TrianglePair>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntersectionPath {
    pub points: Vec<u32>,
    pub segments: Vec<u32>,
    pub closed: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntersectionJunction {
    pub point: u32,
    pub incident_segments: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntersectionPointContact {
    pub point: u32,
    pub pair: TrianglePair,
    pub kind: TriangleContactKind,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CoplanarOverlap {
    pub pair: TrianglePair,
    pub points: Vec<IntersectionPointOccurrence>,
    pub normal_a: [f64; 3],
    pub normal_b: [f64; 3],
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct IntersectionDiagnostics {
    pub broad_phase_work: u64,
    pub candidate_pairs: usize,
    pub narrow_phase_tests: usize,
    pub triangle_contacts: usize,
    pub transverse_segments: usize,
    pub coplanar_boundary_segments: usize,
    pub isolated_point_contacts: usize,
    pub coplanar_overlap_polygons: usize,
    pub coplanar_overlap_vertices: usize,
    pub maximum_join_distance: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MeshIntersection {
    pub points: Vec<IntersectionPoint>,
    pub segments: Vec<IntersectionSegment>,
    pub paths: Vec<IntersectionPath>,
    pub junctions: Vec<IntersectionJunction>,
    pub point_contacts: Vec<IntersectionPointContact>,
    pub coplanar_overlaps: Vec<CoplanarOverlap>,
    pub diagnostics: IntersectionDiagnostics,
}

impl MeshIntersection {
    pub fn is_empty(&self) -> bool {
        self.segments.is_empty()
            && self.point_contacts.is_empty()
            && self.coplanar_overlaps.is_empty()
    }
}

/// One-shot binary intersection. Repeated or moving queries should prepare
/// both [`MeshCollider`] values once and use
/// [`MeshColliderInstance::trace_intersection`] to reuse their BVHs.
pub fn trace_mesh_intersection(
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
    options: IntersectionOptions,
) -> IntersectionResultValue<MeshIntersection> {
    validate_options(options)?;
    validate_source_count(a.mesh.triangle_count(), "operand A triangles")?;
    validate_source_count(b.mesh.triangle_count(), "operand B triangles")?;
    let collider_a = MeshCollider::new(a.mesh);
    let collider_b = MeshCollider::new(b.mesh);
    collider_a
        .instance(a.transform)?
        .trace_intersection(collider_b.instance(b.transform)?, options)
}

impl MeshColliderInstance<'_> {
    /// Trace a complete binary intersection graph while reusing both prepared
    /// collider acceleration structures.
    pub fn trace_intersection(
        self,
        other: MeshColliderInstance<'_>,
        options: IntersectionOptions,
    ) -> IntersectionResultValue<MeshIntersection> {
        trace_instances(self, other, options, false)
    }

    /// [`Self::trace_intersection`] for a self arrangement: vertex-sharing
    /// pairs whose contact is proven (exactly) to lie in their shared vertex
    /// or edge are skipped instead of being traced and then discarded.
    pub(crate) fn trace_self_for_arrangement(
        self,
        options: IntersectionOptions,
    ) -> IntersectionResultValue<MeshIntersection> {
        trace_instances(self, self, options, true)
    }
}

impl MeshCollider {
    /// Trace self-intersections for one instance. When the caller leaves the
    /// filter disabled, indexed shared-vertex adjacency is excluded by
    /// default so a mesh is not reported as colliding with every own facet.
    pub fn trace_self_intersection(
        &self,
        transform: crate::Mat4,
        mut options: IntersectionOptions,
    ) -> IntersectionResultValue<MeshIntersection> {
        if options.self_collision == SelfCollisionFilter::Disabled {
            options.self_collision = SelfCollisionFilter::ExcludeSharedVertex;
        }
        let instance = self.instance(transform)?;
        instance.trace_intersection(instance, options)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum PointDisambiguator {
    Unique,
    Position([u64; 3]),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PointKey {
    feature_a: IntersectionFeature,
    feature_b: IntersectionFeature,
    disambiguator: PointDisambiguator,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct SegmentKey {
    points: [u32; 2],
    kind: IntersectionSegmentKind,
}

const POINT_MAP_ENTRY_BYTES: usize =
    size_of::<PointKey>() + size_of::<u32>() + 2 * size_of::<usize>();
const SEGMENT_MAP_ENTRY_BYTES: usize =
    size_of::<SegmentKey>() + size_of::<u32>() + 2 * size_of::<usize>();

struct Assembly {
    point_ids: HashMap<PointKey, u32>,
    points: Vec<IntersectionPoint>,
    segment_ids: HashMap<SegmentKey, u32>,
    segments: Vec<IntersectionSegment>,
    point_contacts: Vec<IntersectionPointContact>,
    coplanar_overlaps: Vec<CoplanarOverlap>,
    provenance_records: usize,
    coplanar_vertices: usize,
    maximum_join_distance: f64,
    /// Self query: a point's identity is its unordered feature pair (the
    /// same point is seen as (edge, face) from one pair and as (face, edge)
    /// from another whose triangle order is swapped).
    symmetric: bool,
}

fn trace_instances(
    a: MeshColliderInstance<'_>,
    b: MeshColliderInstance<'_>,
    options: IntersectionOptions,
    skip_shared_topology: bool,
) -> IntersectionResultValue<MeshIntersection> {
    validate_source_count(a.collider().mesh().triangle_count(), "operand A triangles")?;
    validate_source_count(b.collider().mesh().triangle_count(), "operand B triangles")?;
    validate_options(options)?;
    let collision_options = CollisionOptions {
        search: CollisionSearch::All,
        broad_phase: options.broad_phase,
        coplanar: match options.coplanar {
            IntersectionCoplanarPolicy::Ignore => CoplanarContactPolicy::Ignore,
            IntersectionCoplanarPolicy::PairPolygons => CoplanarContactPolicy::OverlappingArea,
            IntersectionCoplanarPolicy::PairPolygonsAndBoundary => {
                CoplanarContactPolicy::AnyIntersection
            }
        },
        self_collision: options.self_collision,
        absolute_tolerance: options.absolute_tolerance,
        relative_tolerance: options.relative_tolerance,
    };
    let evidence = collect_contact_evidence(
        a,
        b,
        collision_options,
        options.limits.max_broad_phase_work,
        options.limits.max_candidate_pairs,
        options.limits.max_contacts,
        options.limits.max_workspace_bytes,
        skip_shared_topology,
    )
    .map_err(|error| map_collision_error(error, options.limits))?;
    assemble_graph(evidence, options)
}

/// Collision options of an intersection query.
pub(crate) fn collision_options(options: IntersectionOptions) -> CollisionOptions {
    CollisionOptions {
        search: CollisionSearch::All,
        broad_phase: options.broad_phase,
        coplanar: match options.coplanar {
            IntersectionCoplanarPolicy::Ignore => CoplanarContactPolicy::Ignore,
            IntersectionCoplanarPolicy::PairPolygons => CoplanarContactPolicy::OverlappingArea,
            IntersectionCoplanarPolicy::PairPolygonsAndBoundary => {
                CoplanarContactPolicy::AnyIntersection
            }
        },
        self_collision: options.self_collision,
        absolute_tolerance: options.absolute_tolerance,
        relative_tolerance: options.relative_tolerance,
    }
}

/// The binary graph from a conservative candidate pair set (GPU broad
/// phase); equal to [`MeshColliderInstance::trace_intersection`] except for
/// the broad-phase diagnostics.
#[cfg(feature = "gpu-core")]
pub(crate) fn trace_from_candidates(
    a: MeshColliderInstance<'_>,
    b: MeshColliderInstance<'_>,
    options: IntersectionOptions,
    candidates: Vec<TrianglePair>,
) -> IntersectionResultValue<MeshIntersection> {
    validate_source_count(a.collider().mesh().triangle_count(), "operand A triangles")?;
    validate_source_count(b.collider().mesh().triangle_count(), "operand B triangles")?;
    validate_options(options)?;
    let evidence = crate::collision::contact_evidence_from_candidates(
        a,
        b,
        collision_options(options),
        candidates,
        options.limits.max_candidate_pairs,
        options.limits.max_contacts,
        options.limits.max_workspace_bytes,
    )
    .map_err(|error| map_collision_error(error, options.limits))?;
    assemble_graph(evidence, options)
}

fn assemble_graph(
    evidence: crate::collision::CollisionEvidenceResult,
    options: IntersectionOptions,
) -> IntersectionResultValue<MeshIntersection> {
    let mut diagnostics = IntersectionDiagnostics {
        broad_phase_work: evidence.broad_phase_work,
        candidate_pairs: evidence.candidate_pairs.len(),
        narrow_phase_tests: evidence.narrow_phase_tests,
        triangle_contacts: evidence.contacts.len(),
        ..IntersectionDiagnostics::default()
    };
    let evidence_workspace = evidence_workspace(&evidence)?;
    check_workspace(evidence_workspace, options.limits)?;
    let contact_workspace = contact_workspace(&evidence.contacts)?;
    drop(evidence.candidate_pairs);
    let mut assembly = Assembly::new();
    assembly.symmetric = evidence.symmetric;
    for contact in evidence.contacts {
        assembly.preflight_contact(&contact, contact_workspace, options.limits)?;
        assembly.add_contact(contact, options.limits)?;
        assembly.check_workspace(contact_workspace, options.limits)?;
    }
    let (segments, paths, junctions) = assembly.finish_graph(options.limits)?;
    diagnostics.transverse_segments = segments
        .iter()
        .filter(|segment| segment.kind == IntersectionSegmentKind::Transverse)
        .count();
    diagnostics.coplanar_boundary_segments = segments.len() - diagnostics.transverse_segments;
    diagnostics.isolated_point_contacts = assembly.point_contacts.len();
    diagnostics.coplanar_overlap_polygons = assembly.coplanar_overlaps.len();
    diagnostics.coplanar_overlap_vertices = assembly.coplanar_vertices;
    diagnostics.maximum_join_distance = assembly.maximum_join_distance;
    for point in &mut assembly.points {
        point.occurrences.sort_unstable_by(compare_occurrences);
        point.occurrences.dedup();
        point.position = point.occurrences[0].position;
    }
    assembly
        .point_contacts
        .sort_unstable_by_key(|contact| (contact.point, contact.pair, contact.kind));
    assembly.point_contacts.dedup();
    Ok(MeshIntersection {
        points: assembly.points,
        segments,
        paths,
        junctions,
        point_contacts: assembly.point_contacts,
        coplanar_overlaps: assembly.coplanar_overlaps,
        diagnostics,
    })
}

impl Assembly {
    fn new() -> Self {
        Self {
            point_ids: HashMap::new(),
            points: Vec::new(),
            segment_ids: HashMap::new(),
            segments: Vec::new(),
            point_contacts: Vec::new(),
            coplanar_overlaps: Vec::new(),
            provenance_records: 0,
            coplanar_vertices: 0,
            maximum_join_distance: 0.0,
            symmetric: false,
        }
    }

    fn add_contact(
        &mut self,
        contact: TriangleContactEvidence,
        limits: IntersectionLimits,
    ) -> IntersectionResultValue<()> {
        match contact.geometry {
            ContactGeometryEvidence::Point(point) => {
                let point_id =
                    self.point_id(point, PointDisambiguator::Unique, contact.pair, limits)?;
                checked_push(
                    &mut self.point_contacts,
                    IntersectionPointContact {
                        point: point_id,
                        pair: contact.pair,
                        kind: contact.kind,
                    },
                )?;
            }
            ContactGeometryEvidence::Segment(points) => {
                let base = points.map(|point| self.point_key_base(point));
                let disambiguators = if base[0] == base[1]
                    && points[0].position.distance_squared(points[1].position) > 0.0
                {
                    points.map(|point| PointDisambiguator::Position(position_bits(point.position)))
                } else {
                    [PointDisambiguator::Unique; 2]
                };
                let mut point_ids = [
                    self.point_id(points[0], disambiguators[0], contact.pair, limits)?,
                    self.point_id(points[1], disambiguators[1], contact.pair, limits)?,
                ];
                if point_ids[0] == point_ids[1] {
                    checked_push(
                        &mut self.point_contacts,
                        IntersectionPointContact {
                            point: point_ids[0],
                            pair: contact.pair,
                            kind: contact.kind,
                        },
                    )?;
                    return Ok(());
                }
                point_ids.sort_unstable();
                let kind = if contact.kind == TriangleContactKind::CoplanarTouch {
                    IntersectionSegmentKind::CoplanarBoundary
                } else {
                    IntersectionSegmentKind::Transverse
                };
                self.segment(point_ids, kind, contact.pair, limits)?;
            }
            ContactGeometryEvidence::Polygon(points) => {
                let count = self
                    .coplanar_vertices
                    .checked_add(points.len())
                    .ok_or(IntersectionError::AllocationFailed)?;
                check_limit(
                    "coplanar polygon vertices",
                    count,
                    limits.max_coplanar_polygon_vertices,
                )?;
                self.charge_provenance(points.len(), limits)?;
                let mut occurrences = Vec::new();
                occurrences
                    .try_reserve_exact(points.len())
                    .map_err(|_| IntersectionError::AllocationFailed)?;
                occurrences.extend(
                    points
                        .into_iter()
                        .map(|point| occurrence(contact.pair, point)),
                );
                checked_push(
                    &mut self.coplanar_overlaps,
                    CoplanarOverlap {
                        pair: contact.pair,
                        points: occurrences,
                        normal_a: contact.normal_a.to_array(),
                        normal_b: contact.normal_b.to_array(),
                    },
                )?;
                self.coplanar_vertices = count;
            }
        }
        Ok(())
    }

    fn preflight_contact(
        &self,
        contact: &TriangleContactEvidence,
        additional_workspace: usize,
        limits: IntersectionLimits,
    ) -> IntersectionResultValue<()> {
        // Charge a conservative no-dedup upper bound before any output vector
        // or hash table grows. The regular postcondition check below then uses
        // the exact materialized counts.
        let added = match &contact.geometry {
            ContactGeometryEvidence::Point(_) => checked_sum(&[
                size_of::<IntersectionPoint>() + POINT_MAP_ENTRY_BYTES,
                size_of::<IntersectionPointOccurrence>(),
                size_of::<IntersectionPointContact>(),
            ])?,
            ContactGeometryEvidence::Segment(_) => checked_sum(&[
                checked_product(2, size_of::<IntersectionPoint>() + POINT_MAP_ENTRY_BYTES)?,
                checked_product(3, size_of::<IntersectionPointOccurrence>())?,
                size_of::<IntersectionSegment>() + SEGMENT_MAP_ENTRY_BYTES,
            ])?,
            ContactGeometryEvidence::Polygon(points) => checked_sum(&[
                size_of::<CoplanarOverlap>(),
                checked_product(
                    2,
                    checked_bytes::<IntersectionPointOccurrence>(points.len())?,
                )?,
            ])?,
        };
        self.check_workspace(
            additional_workspace
                .checked_add(added)
                .ok_or(IntersectionError::AllocationFailed)?,
            limits,
        )
    }

    fn point_id(
        &mut self,
        point: ContactPointEvidence,
        disambiguator: PointDisambiguator,
        pair: TrianglePair,
        limits: IntersectionLimits,
    ) -> IntersectionResultValue<u32> {
        let base = self.point_key_base(point);
        let key = PointKey {
            feature_a: base.0,
            feature_b: base.1,
            disambiguator,
        };
        self.charge_provenance(1, limits)?;
        let value = occurrence(pair, point);
        if let Some(&id) = self.point_ids.get(&key) {
            let existing = &mut self.points[id as usize];
            self.maximum_join_distance = self
                .maximum_join_distance
                .max(distance(existing.position, value.position));
            checked_push(&mut existing.occurrences, value)?;
            return Ok(id);
        }
        let count = self
            .points
            .len()
            .checked_add(1)
            .ok_or(IntersectionError::AllocationFailed)?;
        check_limit("graph points", count, limits.max_graph_points)?;
        let id = checked_u32(self.points.len(), "graph points")?;
        self.point_ids
            .try_reserve(1)
            .map_err(|_| IntersectionError::AllocationFailed)?;
        self.points
            .try_reserve(1)
            .map_err(|_| IntersectionError::AllocationFailed)?;
        let mut occurrences = Vec::new();
        occurrences
            .try_reserve_exact(1)
            .map_err(|_| IntersectionError::AllocationFailed)?;
        occurrences.push(value);
        self.points.push(IntersectionPoint {
            position: value.position,
            feature_a: key.feature_a,
            feature_b: key.feature_b,
            occurrences,
        });
        self.point_ids.insert(key, id);
        Ok(id)
    }

    fn segment(
        &mut self,
        points: [u32; 2],
        kind: IntersectionSegmentKind,
        pair: TrianglePair,
        limits: IntersectionLimits,
    ) -> IntersectionResultValue<()> {
        let key = SegmentKey { points, kind };
        self.charge_provenance(1, limits)?;
        if let Some(&id) = self.segment_ids.get(&key) {
            checked_push(&mut self.segments[id as usize].source_pairs, pair)?;
            return Ok(());
        }
        let count = self
            .segments
            .len()
            .checked_add(1)
            .ok_or(IntersectionError::AllocationFailed)?;
        check_limit("graph segments", count, limits.max_graph_segments)?;
        let id = checked_u32(self.segments.len(), "graph segments")?;
        self.segment_ids
            .try_reserve(1)
            .map_err(|_| IntersectionError::AllocationFailed)?;
        self.segments
            .try_reserve(1)
            .map_err(|_| IntersectionError::AllocationFailed)?;
        let mut source_pairs = Vec::new();
        source_pairs
            .try_reserve_exact(1)
            .map_err(|_| IntersectionError::AllocationFailed)?;
        source_pairs.push(pair);
        self.segments.push(IntersectionSegment {
            points,
            kind,
            source_pairs,
        });
        self.segment_ids.insert(key, id);
        Ok(())
    }

    fn point_key_base(&self, point: ContactPointEvidence) -> (IntersectionFeature, IntersectionFeature) {
        let (first, second) = base_point_key(point);
        if self.symmetric && second < first {
            (second, first)
        } else {
            (first, second)
        }
    }

    fn charge_provenance(
        &mut self,
        count: usize,
        limits: IntersectionLimits,
    ) -> IntersectionResultValue<()> {
        let total = self
            .provenance_records
            .checked_add(count)
            .ok_or(IntersectionError::AllocationFailed)?;
        check_limit("provenance records", total, limits.max_provenance_records)?;
        self.provenance_records = total;
        Ok(())
    }

    fn check_workspace(
        &self,
        additional_workspace: usize,
        limits: IntersectionLimits,
    ) -> IntersectionResultValue<()> {
        let output = checked_sum(&[
            checked_product(
                self.points.len(),
                size_of::<IntersectionPoint>() + POINT_MAP_ENTRY_BYTES,
            )?,
            checked_bytes::<IntersectionPointOccurrence>(self.provenance_records)?,
            checked_product(
                self.segments.len(),
                size_of::<IntersectionSegment>() + SEGMENT_MAP_ENTRY_BYTES,
            )?,
            checked_bytes::<IntersectionPointContact>(self.point_contacts.len())?,
            checked_bytes::<CoplanarOverlap>(self.coplanar_overlaps.len())?,
            checked_bytes::<IntersectionPointOccurrence>(self.coplanar_vertices)?,
        ])?;
        check_workspace(checked_sum(&[additional_workspace, output])?, limits)
    }

    fn finish_graph(
        &mut self,
        limits: IntersectionLimits,
    ) -> IntersectionResultValue<(
        Vec<IntersectionSegment>,
        Vec<IntersectionPath>,
        Vec<IntersectionJunction>,
    )> {
        // Feature lookup is no longer needed once all contacts are assembled.
        // Releasing the hash tables before materializing graph scratch keeps
        // the prepared query's peak substantially below retaining both sets.
        self.point_ids = HashMap::new();
        self.segment_ids = HashMap::new();
        self.check_workspace(
            graph_workspace_upper_bound(self.points.len(), self.segments.len())?,
            limits,
        )?;
        for segment in &mut self.segments {
            segment.source_pairs.sort_unstable();
            segment.source_pairs.dedup();
        }
        self.segments.sort_unstable_by(|left, right| {
            left.points
                .cmp(&right.points)
                .then_with(|| left.kind.cmp(&right.kind))
                .then_with(|| left.source_pairs.cmp(&right.source_pairs))
        });
        let mut incident = Vec::new();
        incident
            .try_reserve_exact(self.points.len())
            .map_err(|_| IntersectionError::AllocationFailed)?;
        incident.resize_with(self.points.len(), Vec::<u32>::new);
        for (segment_index, segment) in self.segments.iter().enumerate() {
            let segment_index = checked_u32(segment_index, "graph segments")?;
            for point in segment.points {
                incident[point as usize]
                    .try_reserve(1)
                    .map_err(|_| IntersectionError::AllocationFailed)?;
                incident[point as usize].push(segment_index);
            }
        }
        for entries in &mut incident {
            entries.sort_unstable();
        }
        let mut junctions = Vec::new();
        for (point, entries) in incident.iter().enumerate() {
            if entries.len() > 2 {
                let mut incident_segments = Vec::new();
                incident_segments
                    .try_reserve_exact(entries.len())
                    .map_err(|_| IntersectionError::AllocationFailed)?;
                incident_segments.extend_from_slice(entries);
                checked_push(
                    &mut junctions,
                    IntersectionJunction {
                        point: checked_u32(point, "graph points")?,
                        incident_segments,
                    },
                )?;
            }
        }
        let mut visited = filled_vec(self.segments.len(), false)?;
        let mut paths = Vec::new();
        for (point, entries) in incident.iter().enumerate() {
            if entries.len() == 2 {
                continue;
            }
            for &segment in entries {
                if !visited[segment as usize] {
                    checked_push(
                        &mut paths,
                        walk_path(
                            checked_u32(point, "graph points")?,
                            segment,
                            &self.segments,
                            &incident,
                            &mut visited,
                        )?,
                    )?;
                }
            }
        }
        for segment in 0..self.segments.len() {
            if !visited[segment] {
                let segment_id = checked_u32(segment, "graph segments")?;
                let endpoints = self.segments[segment].points;
                checked_push(
                    &mut paths,
                    walk_path(
                        endpoints[0].min(endpoints[1]),
                        segment_id,
                        &self.segments,
                        &incident,
                        &mut visited,
                    )?,
                )?;
            }
        }
        for path in &mut paths {
            canonicalize_path(path)?;
        }
        paths.sort_unstable_by(|left, right| {
            left.points
                .cmp(&right.points)
                .then_with(|| left.segments.cmp(&right.segments))
        });
        check_limit("graph paths", paths.len(), limits.max_graph_segments)?;
        Ok((std::mem::take(&mut self.segments), paths, junctions))
    }
}

fn walk_path(
    start: u32,
    first_segment: u32,
    segments: &[IntersectionSegment],
    incident: &[Vec<u32>],
    visited: &mut [bool],
) -> IntersectionResultValue<IntersectionPath> {
    let mut points = Vec::new();
    let mut trail = Vec::new();
    checked_push(&mut points, start)?;
    let mut current_point = start;
    let mut current_segment = first_segment;
    loop {
        if visited[current_segment as usize] {
            break;
        }
        visited[current_segment as usize] = true;
        checked_push(&mut trail, current_segment)?;
        let endpoints = segments[current_segment as usize].points;
        let next_point = if endpoints[0] == current_point {
            endpoints[1]
        } else {
            endpoints[0]
        };
        checked_push(&mut points, next_point)?;
        if next_point == start || incident[next_point as usize].len() != 2 {
            break;
        }
        let Some(next_segment) = incident[next_point as usize]
            .iter()
            .copied()
            .find(|candidate| !visited[*candidate as usize])
        else {
            break;
        };
        current_point = next_point;
        current_segment = next_segment;
    }
    let closed = points.len() > 2 && points.first() == points.last();
    Ok(IntersectionPath {
        points,
        segments: trail,
        closed,
    })
}

fn canonicalize_path(path: &mut IntersectionPath) -> IntersectionResultValue<()> {
    if path.closed {
        let unique_count = path.points.len() - 1;
        let minimum = path.points[..unique_count]
            .iter()
            .enumerate()
            .min_by_key(|(_, point)| **point)
            .map_or(0, |(index, _)| index);
        path.points.truncate(unique_count);
        path.points.rotate_left(minimum);
        path.segments.rotate_left(minimum);
        let point_order = path
            .points
            .iter()
            .copied()
            .rev()
            .cycle()
            .skip(unique_count - 1)
            .take(unique_count)
            .cmp(path.points.iter().copied());
        let reverse = point_order.is_lt()
            || (point_order.is_eq()
                && path.segments.iter().rev().cmp(path.segments.iter()).is_lt());
        if reverse {
            path.points[1..].reverse();
            path.segments.reverse();
        }
        path.points
            .try_reserve(1)
            .map_err(|_| IntersectionError::AllocationFailed)?;
        path.points.push(path.points[0]);
    } else {
        let point_order = path.points.iter().rev().cmp(path.points.iter());
        if point_order.is_lt()
            || (point_order.is_eq() && path.segments.iter().rev().cmp(path.segments.iter()).is_lt())
        {
            path.points.reverse();
            path.segments.reverse();
        }
    }
    Ok(())
}

fn base_point_key(point: ContactPointEvidence) -> (IntersectionFeature, IntersectionFeature) {
    (feature(point.feature_a), feature(point.feature_b))
}

fn feature(value: ContactFeatureEvidence) -> IntersectionFeature {
    match value {
        ContactFeatureEvidence::Vertex(vertex) => IntersectionFeature::Vertex { vertex },
        ContactFeatureEvidence::Edge(vertices) => IntersectionFeature::Edge { vertices },
        ContactFeatureEvidence::Triangle(triangle) => IntersectionFeature::Triangle { triangle },
    }
}

fn occurrence(pair: TrianglePair, point: ContactPointEvidence) -> IntersectionPointOccurrence {
    IntersectionPointOccurrence {
        pair,
        feature_a: feature(point.feature_a),
        feature_b: feature(point.feature_b),
        position: point.position.to_array(),
        position_a: point.position_a.to_array(),
        position_b: point.position_b.to_array(),
        barycentric_a: point.barycentric_a.to_array(),
        barycentric_b: point.barycentric_b.to_array(),
    }
}

fn compare_occurrences(
    left: &IntersectionPointOccurrence,
    right: &IntersectionPointOccurrence,
) -> std::cmp::Ordering {
    left.pair
        .cmp(&right.pair)
        .then_with(|| left.feature_a.cmp(&right.feature_a))
        .then_with(|| left.feature_b.cmp(&right.feature_b))
        .then_with(|| compare_array(left.position, right.position))
        .then_with(|| compare_array(left.position_a, right.position_a))
        .then_with(|| compare_array(left.position_b, right.position_b))
}

fn compare_array(left: [f64; 3], right: [f64; 3]) -> std::cmp::Ordering {
    left.into_iter()
        .zip(right)
        .map(|(left, right)| left.total_cmp(&right))
        .find(|ordering| !ordering.is_eq())
        .unwrap_or(std::cmp::Ordering::Equal)
}

fn position_bits(position: glam::DVec3) -> [u64; 3] {
    position.to_array().map(|value| {
        if value == 0.0 {
            0.0_f64.to_bits()
        } else {
            value.to_bits()
        }
    })
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.into_iter()
        .zip(b)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt()
}

fn validate_options(options: IntersectionOptions) -> IntersectionResultValue<()> {
    if !options.absolute_tolerance.is_finite()
        || options.absolute_tolerance < 0.0
        || !options.relative_tolerance.is_finite()
        || options.relative_tolerance < 0.0
    {
        return Err(IntersectionError::InvalidTolerance);
    }
    Ok(())
}

fn validate_source_count(count: usize, entity: &'static str) -> IntersectionResultValue<()> {
    if count > u32::MAX as usize {
        return Err(IntersectionError::IndexOverflow { entity, count });
    }
    Ok(())
}

fn map_collision_error(
    error: CollisionEvidenceError,
    limits: IntersectionLimits,
) -> IntersectionError {
    match error {
        CollisionEvidenceError::WorkLimit => IntersectionError::WorkLimitExceeded {
            required: limits.max_broad_phase_work.saturating_add(1),
            limit: limits.max_broad_phase_work,
        },
        CollisionEvidenceError::CandidatePairLimit => IntersectionError::LimitExceeded {
            resource: "candidate pairs",
            required: limits.max_candidate_pairs.saturating_add(1),
            limit: limits.max_candidate_pairs,
        },
        CollisionEvidenceError::ContactLimit => IntersectionError::LimitExceeded {
            resource: "triangle contacts",
            required: limits.max_contacts.saturating_add(1),
            limit: limits.max_contacts,
        },
        CollisionEvidenceError::WorkspaceLimit { required } => IntersectionError::LimitExceeded {
            resource: "workspace bytes",
            required,
            limit: limits.max_workspace_bytes,
        },
        CollisionEvidenceError::AllocationFailed => IntersectionError::AllocationFailed,
    }
}

fn evidence_workspace(
    evidence: &crate::collision::CollisionEvidenceResult,
) -> IntersectionResultValue<usize> {
    let polygon_points = evidence
        .contacts
        .iter()
        .map(|contact| match &contact.geometry {
            ContactGeometryEvidence::Polygon(points) => points.len(),
            ContactGeometryEvidence::Point(_) | ContactGeometryEvidence::Segment(_) => 0,
        })
        .try_fold(0_usize, |total, count| total.checked_add(count))
        .ok_or(IntersectionError::AllocationFailed)?;
    checked_sum(&[
        checked_bytes::<TrianglePair>(evidence.candidate_pairs.len())?,
        checked_bytes::<TriangleContactEvidence>(evidence.contacts.len())?,
        checked_bytes::<ContactPointEvidence>(polygon_points)?,
    ])
}

fn contact_workspace(contacts: &[TriangleContactEvidence]) -> IntersectionResultValue<usize> {
    let polygon_points = contacts
        .iter()
        .map(|contact| match &contact.geometry {
            ContactGeometryEvidence::Polygon(points) => points.len(),
            ContactGeometryEvidence::Point(_) | ContactGeometryEvidence::Segment(_) => 0,
        })
        .try_fold(0_usize, |total, count| total.checked_add(count))
        .ok_or(IntersectionError::AllocationFailed)?;
    checked_sum(&[
        checked_bytes::<TriangleContactEvidence>(contacts.len())?,
        checked_bytes::<ContactPointEvidence>(polygon_points)?,
    ])
}

fn graph_workspace_upper_bound(
    point_count: usize,
    segment_count: usize,
) -> IntersectionResultValue<usize> {
    // Every segment contributes two incidences. In the worst decomposition,
    // there is one path per segment, two point IDs per path, and every
    // incidence is also copied into a junction. Path canonicalization itself
    // is allocation-free, apart from one already-accounted closing point.
    let incidences = checked_product(segment_count, 2)?;
    let path_point_ids = checked_product(segment_count, 2)?;
    checked_sum(&[
        checked_bytes::<Vec<u32>>(point_count)?,
        checked_bytes::<u32>(incidences)?,
        checked_bytes::<bool>(segment_count)?,
        checked_bytes::<IntersectionPath>(segment_count)?,
        checked_bytes::<u32>(segment_count)?,
        checked_bytes::<u32>(path_point_ids)?,
        checked_bytes::<IntersectionJunction>(point_count)?,
        checked_bytes::<u32>(incidences)?,
    ])
}

fn check_limit(
    resource: &'static str,
    required: usize,
    limit: usize,
) -> IntersectionResultValue<()> {
    if required > limit {
        Err(IntersectionError::LimitExceeded {
            resource,
            required,
            limit,
        })
    } else {
        Ok(())
    }
}

fn check_workspace(required: usize, limits: IntersectionLimits) -> IntersectionResultValue<()> {
    check_limit("workspace bytes", required, limits.max_workspace_bytes)
}

fn checked_sum(values: &[usize]) -> IntersectionResultValue<usize> {
    values
        .iter()
        .try_fold(0_usize, |sum, value| sum.checked_add(*value))
        .ok_or(IntersectionError::AllocationFailed)
}

fn checked_bytes<T>(count: usize) -> IntersectionResultValue<usize> {
    checked_product(count, size_of::<T>())
}

fn checked_product(count: usize, size: usize) -> IntersectionResultValue<usize> {
    count
        .checked_mul(size)
        .ok_or(IntersectionError::AllocationFailed)
}

fn checked_u32(value: usize, entity: &'static str) -> IntersectionResultValue<u32> {
    u32::try_from(value).map_err(|_| IntersectionError::IndexOverflow {
        entity,
        count: value,
    })
}

fn checked_push<T>(values: &mut Vec<T>, value: T) -> IntersectionResultValue<()> {
    values
        .try_reserve(1)
        .map_err(|_| IntersectionError::AllocationFailed)?;
    values.push(value);
    Ok(())
}

fn filled_vec<T: Clone>(count: usize, value: T) -> IntersectionResultValue<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| IntersectionError::AllocationFailed)?;
    values.resize(count, value);
    Ok(values)
}
