//! Deterministic volumetric-domain labels for indexed triangle arrangements.
//!
//! A face has two domain incidences. [`FaceDomainLabels::reversed`] names the
//! region for which the source face must be emitted with reversed winding;
//! [`FaceDomainLabels::forward`] names the region for which the stored winding
//! is already outward. This is the same convention used by
//! [`split_into_domain_shells`].
//!
//! The algorithm treats the input as an embedded triangle arrangement. It
//! never welds, repairs, removes, or reorients source facets. Around an indexed
//! non-manifold edge, exact orientation predicates order incident facets and the
//! two face sides bordering each radial wedge are joined. Disconnected bundles
//! are then related by bounded BVH ray queries, which keeps nested closed
//! shells distinct while joining every root bundle to the one unbounded
//! universe domain.

use std::cmp::Ordering;
use std::mem::size_of;

use glam::{DVec3, Vec3};
use thiserror::Error;

use crate::exact::predicates::{P3, orient2d, orient3d, project};
use crate::{
    Mesh, MeshAttributes, MeshFingerprint, MeshQuery, MeshQueryBatchError, MeshQueryBuildStrategy,
    Ray,
};

mod edge_directory;

const U32_INDEX_DOMAIN: u64 = u32::MAX as u64 + 1;
const DEFAULT_MAX_EDGE_EVENTS: usize = 150_000_000;
const DEFAULT_MAX_DOMAINS: usize = u32::MAX as usize;
#[cfg(target_pointer_width = "64")]
const DEFAULT_MAX_WORKSPACE_BYTES: usize = 8 * 1024 * 1024 * 1024;
#[cfg(target_pointer_width = "32")]
const DEFAULT_MAX_WORKSPACE_BYTES: usize = 2 * 1024 * 1024 * 1024;
const DEFAULT_MAX_NESTING_PAIRS: usize = 4_000_000;
const DEFAULT_MAX_NESTING_RAY_WORK: u64 = 2_000_000_000;
const DEFAULT_MAX_NESTING_HITS: usize = 32_000_000;
const DEFAULT_MAX_OUTPUT_TRIANGLES: usize = 150_000_000;
const DEFAULT_MAX_OUTPUT_VERTICES: usize = 150_000_000;

/// How manifold-edge fragments with an open boundary affect the partition.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OpenDomainPolicy {
    /// An open fragment does not enclose a volume. Its two sides are connected
    /// around its boundary and remain visible in the domain shell.
    #[default]
    ConnectSides,
    /// Exclude every face in an open manifold-edge fragment. Both side labels
    /// use [`MeshDomains::sentinel`], and shell extraction drops the faces.
    IgnoreFragments,
    /// Reject any indexed boundary edge before producing partial labels.
    Reject,
}

/// Construction strategy for the indexed edge-incidence table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DomainBuildStrategy {
    /// Sort three compact edge events per triangle and scan equal-key runs.
    #[default]
    SortedEvents,
    /// Quadratic deterministic grouping used as an exact CPU A/B oracle.
    ReferenceLinear,
}

/// Explicit ceilings for untrusted and browser-sized domain workloads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DomainResourceLimits {
    pub max_edge_events: usize,
    pub max_domains: usize,
    pub max_workspace_bytes: usize,
    pub max_nesting_pairs: usize,
    pub max_nesting_raycast_work: u64,
    pub max_nesting_hits: usize,
    pub max_output_triangles: usize,
    pub max_output_vertices: usize,
}

impl Default for DomainResourceLimits {
    fn default() -> Self {
        Self {
            max_edge_events: DEFAULT_MAX_EDGE_EVENTS,
            max_domains: DEFAULT_MAX_DOMAINS,
            max_workspace_bytes: DEFAULT_MAX_WORKSPACE_BYTES,
            max_nesting_pairs: DEFAULT_MAX_NESTING_PAIRS,
            max_nesting_raycast_work: DEFAULT_MAX_NESTING_RAY_WORK,
            max_nesting_hits: DEFAULT_MAX_NESTING_HITS,
            max_output_triangles: DEFAULT_MAX_OUTPUT_TRIANGLES,
            max_output_vertices: DEFAULT_MAX_OUTPUT_VERTICES,
        }
    }
}

/// Settings for [`decompose_mesh_domains`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshDomainOptions {
    pub open_policy: OpenDomainPolicy,
    /// When true, the unbounded universe is folded into the sentinel and only
    /// bounded domains are returned by shell extraction.
    pub exclude_outer_domain: bool,
    /// Resolve exact indexed face stacks (the same three vertex IDs in either
    /// winding) to their lowest-source-index survivor. Non-survivors retain a
    /// sentinel label instead of manufacturing zero-thickness domains.
    pub resolve_exact_face_stacks: bool,
    pub build_strategy: DomainBuildStrategy,
    pub limits: DomainResourceLimits,
}

impl Default for MeshDomainOptions {
    fn default() -> Self {
        Self {
            open_policy: OpenDomainPolicy::default(),
            exclude_outer_domain: false,
            resolve_exact_face_stacks: true,
            build_strategy: DomainBuildStrategy::default(),
            limits: DomainResourceLimits::default(),
        }
    }
}

/// Which orientation of a source triangle bounds a domain outwardly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum DomainFaceSide {
    Reversed = 0,
    Forward = 1,
}

/// Final domain IDs on both sides of one source triangle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaceDomainLabels {
    /// Domain whose shell contains this face with reversed winding. This is
    /// the geometric front side of a consistently oriented source face.
    pub reversed: u32,
    /// Domain whose shell contains this face with stored winding. This is the
    /// geometric back side of a consistently oriented source face.
    pub forward: u32,
}

impl FaceDomainLabels {
    pub const fn domain(self, side: DomainFaceSide) -> u32 {
        match side {
            DomainFaceSide::Reversed => self.reversed,
            DomainFaceSide::Forward => self.forward,
        }
    }
}

/// Auditable observations made without changing the source triangle soup.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshDomainDiagnostics {
    pub unique_indexed_edges: usize,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
    pub orientation_conflicts: usize,
    pub exact_face_stacks: usize,
    pub stacked_triangles_ignored: usize,
    pub degenerate_edge_uses: usize,
    /// Edge fans containing at least one collinear/zero-area radial incidence.
    /// They remain deterministic, but their cyclic geometry is not unique.
    pub ambiguous_radial_edges: usize,
    pub manifold_edge_fragments: usize,
    pub open_fragments: usize,
    pub connected_bundles: usize,
    pub nesting_candidate_pairs: usize,
    pub nesting_merges: usize,
    pub ignored_triangles: usize,
}

/// Failure from bounded domain labeling or materialization.
#[derive(Debug, Error)]
pub enum MeshDomainError {
    #[error("{resource} count {count} exceeds the complete u32 identifier domain")]
    IndexCapacityExceeded {
        resource: &'static str,
        count: usize,
    },
    #[error("{resource} count overflows this platform's address space")]
    CountOverflow { resource: &'static str },
    #[error("{resource} limit exceeded: requested {requested}, limit {limit}")]
    ResourceLimit {
        resource: &'static str,
        requested: u64,
        limit: u64,
    },
    #[error("allocation failed for {resource}: {count} elements of {element_size} bytes")]
    AllocationFailed {
        resource: &'static str,
        count: usize,
        element_size: usize,
    },
    #[error("open input rejected: found {boundary_edges} indexed boundary edges")]
    OpenInputRejected { boundary_edges: usize },
    #[error("domain {domain} is outside the valid range 0..{domain_count}")]
    InvalidDomain { domain: u32, domain_count: u32 },
    #[error("bounded nesting ray traversal exceeded its work limit {limit}")]
    NestingRayWorkLimit { limit: u64 },
    #[error("bounded nesting ray traversal exceeded its hit limit {limit}")]
    NestingHitLimit { limit: usize },
    #[error("a domain shell could not be represented as a BoolCompute mesh: {0}")]
    MeshConstruction(#[from] crate::Error),
}

pub type MeshDomainResult<T> = std::result::Result<T, MeshDomainError>;

/// Provenance for one triangle in a materialized domain shell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DomainTriangleProvenance {
    pub source_triangle: u32,
    pub source_side: DomainFaceSide,
    pub winding_reversed: bool,
}

/// One outward-oriented domain shell and exact source maps.
#[derive(Clone, Debug)]
pub struct DomainShell {
    pub domain: u32,
    pub mesh: Mesh,
    pub triangle_provenance: Vec<DomainTriangleProvenance>,
    pub source_vertices: Vec<u32>,
}

/// Owned per-face domain labels plus the immutable source needed for extraction.
#[derive(Clone, Debug)]
pub struct MeshDomains {
    source: Mesh,
    source_fingerprint: MeshFingerprint,
    labels: Vec<FaceDomainLabels>,
    domain_side_counts: Vec<usize>,
    domain_count: u32,
    outer_domain: Option<u32>,
    outer_domain_excluded: bool,
    diagnostics: MeshDomainDiagnostics,
    limits: DomainResourceLimits,
}

impl MeshDomains {
    pub fn analyze(mesh: &Mesh, options: MeshDomainOptions) -> MeshDomainResult<Self> {
        decompose_mesh_domains(mesh, options)
    }

    pub fn source(&self) -> &Mesh {
        &self.source
    }

    pub const fn source_fingerprint(&self) -> MeshFingerprint {
        self.source_fingerprint
    }

    pub fn labels(&self) -> &[FaceDomainLabels] {
        &self.labels
    }

    pub fn face_domains(&self, source_triangle: u32) -> Option<FaceDomainLabels> {
        self.labels.get(source_triangle as usize).copied()
    }

    pub fn domain_of(&self, source_triangle: u32, side: DomainFaceSide) -> Option<u32> {
        self.face_domains(source_triangle)
            .map(|labels| labels.domain(side))
    }

    pub const fn domain_count(&self) -> u32 {
        self.domain_count
    }

    /// One-past-the-last real domain. Ignored open fragments and an excluded
    /// outer domain carry this value.
    pub const fn sentinel(&self) -> u32 {
        self.domain_count
    }

    pub const fn is_sentinel(&self, domain: u32) -> bool {
        domain == self.domain_count
    }

    pub const fn outer_domain(&self) -> Option<u32> {
        self.outer_domain
    }

    pub const fn outer_domain_excluded(&self) -> bool {
        self.outer_domain_excluded
    }

    pub const fn diagnostics(&self) -> MeshDomainDiagnostics {
        self.diagnostics
    }

    pub fn side_count(&self, domain: u32) -> Option<usize> {
        self.domain_side_counts.get(domain as usize).copied()
    }

    /// Materializes one shell. Every selected face side is emitted; therefore
    /// an open fragment under [`OpenDomainPolicy::ConnectSides`] contributes
    /// two coincident, oppositely wound facets to the same domain.
    pub fn domain_shell(&self, domain: u32) -> MeshDomainResult<DomainShell> {
        if domain >= self.domain_count {
            return Err(MeshDomainError::InvalidDomain {
                domain,
                domain_count: self.domain_count,
            });
        }
        materialize_domain_shell(
            &self.source,
            &self.labels,
            self.domain_side_counts[domain as usize],
            domain,
            self.limits,
        )
    }

    /// Materializes all real domains in stable ID order.
    pub fn split(&self) -> MeshDomainResult<Vec<DomainShell>> {
        let triangle_count = self
            .domain_side_counts
            .iter()
            .try_fold(0usize, |total, &count| total.checked_add(count))
            .ok_or(MeshDomainError::CountOverflow {
                resource: "domain shell triangles",
            })?;
        check_limit(
            "domain shell triangles",
            triangle_count,
            self.limits.max_output_triangles,
        )?;
        let maximum_vertices =
            triangle_count
                .checked_mul(3)
                .ok_or(MeshDomainError::CountOverflow {
                    resource: "domain shell vertices",
                })?;
        check_limit(
            "domain shell vertices",
            maximum_vertices,
            self.limits.max_output_vertices,
        )?;
        let mut shells =
            try_vec_capacity::<DomainShell>(self.domain_count as usize, "domain shells")?;
        for domain in 0..self.domain_count {
            shells.push(self.domain_shell(domain)?);
        }
        Ok(shells)
    }
}

impl Mesh {
    pub fn domain_labels(&self, options: MeshDomainOptions) -> MeshDomainResult<MeshDomains> {
        decompose_mesh_domains(self, options)
    }
}

/// Labels all volumetric domains of an embedded indexed triangle arrangement.
pub fn decompose_mesh_domains(
    mesh: &Mesh,
    options: MeshDomainOptions,
) -> MeshDomainResult<MeshDomains> {
    validate_index_capacity("triangles", mesh.triangle_count())?;
    validate_index_capacity("vertices", mesh.vertex_count())?;
    let event_capacity =
        mesh.triangle_count()
            .checked_mul(3)
            .ok_or(MeshDomainError::CountOverflow {
                resource: "edge events",
            })?;
    check_limit(
        "edge events",
        event_capacity,
        options.limits.max_edge_events,
    )?;
    preflight_workspace(mesh, event_capacity, options.limits)?;

    let EdgeTable {
        events,
        records: edge_records,
        degenerate_uses: degenerate_edge_uses,
        closed_fans,
    } = build_edge_table(mesh, options.build_strategy, event_capacity)?;
    let (saved_parents, edge_records) = edge_records.split_at(closed_fans.map_or(0, |s| s.prefix));
    let triangle_count = mesh.triangle_count();
    let mut diagnostics = MeshDomainDiagnostics {
        unique_indexed_edges: closed_fans.map_or(edge_records.len(), |info| info.unique_edges),
        degenerate_edge_uses,
        ..MeshDomainDiagnostics::default()
    };

    let (mut ignored, exact_face_stacks, stacked_triangles_ignored) =
        if options.resolve_exact_face_stacks {
            exact_face_stack_mask(
                mesh,
                &events,
                edge_records,
                degenerate_edge_uses,
                closed_fans.is_some(),
            )?
        } else {
            (
                try_filled(triangle_count, false, "ignored triangle mask")?,
                0,
                0,
            )
        };
    diagnostics.exact_face_stacks = exact_face_stacks;
    diagnostics.stacked_triangles_ignored = stacked_triangles_ignored;
    diagnostics.ignored_triangles = stacked_triangles_ignored;

    let mut fragments = if closed_fans.is_some() {
        let mut parent = try_vec_capacity(triangle_count, "fragment union-find")?;
        parent.extend_from_slice(&bytemuck::cast_slice(saved_parents)[..triangle_count]);
        DisjointSets { parent }
    } else {
        DisjointSets::try_new(triangle_count, "fragment union-find")?
    };
    let mut triangle_has_boundary = try_filled(triangle_count, false, "boundary markers")?;

    if let Some(info) = closed_fans {
        diagnostics.non_manifold_edges = info.unique_edges - info.manifold_pairs;
    } else {
        for record in edge_records {
            let incident = &events[record.start..record.end];
            let mut active = incident
                .iter()
                .copied()
                .filter(|event| !ignored[event.triangle as usize]);
            let first = active.next();
            let second = active.next();
            let active_count =
                usize::from(first.is_some()) + usize::from(second.is_some()) + active.count();
            match active_count {
                0 => {}
                1 => {
                    diagnostics.boundary_edges += 1;
                    triangle_has_boundary[first.expect("one active incident").triangle as usize] =
                        true;
                }
                2 => {
                    let first = first.expect("two active incidents");
                    let second = second.expect("two active incidents");
                    fragments.union(first.triangle as usize, second.triangle as usize);
                    if first.forward == second.forward {
                        diagnostics.orientation_conflicts += 1;
                    }
                }
                _ => diagnostics.non_manifold_edges += 1,
            }
        }
    }
    if options.open_policy == OpenDomainPolicy::Reject && diagnostics.boundary_edges != 0 {
        return Err(MeshDomainError::OpenInputRejected {
            boundary_edges: diagnostics.boundary_edges,
        });
    }

    let fragment_labels = active_component_labels(&mut fragments, &ignored, "fragment labels")?;
    diagnostics.manifold_edge_fragments = fragment_labels.count;
    let mut open_fragments = try_filled(fragment_labels.count, false, "open fragment markers")?;
    if closed_fans.is_none() {
        for (triangle, &has_boundary) in triangle_has_boundary.iter().enumerate() {
            if has_boundary && !ignored[triangle] {
                open_fragments[fragment_labels.labels[triangle] as usize] = true;
            }
        }
        diagnostics.open_fragments = open_fragments.iter().filter(|&&open| open).count();
        if options.open_policy == OpenDomainPolicy::IgnoreFragments {
            for (triangle, ignored_triangle) in ignored.iter_mut().enumerate() {
                if !*ignored_triangle && open_fragments[fragment_labels.labels[triangle] as usize] {
                    *ignored_triangle = true;
                    diagnostics.ignored_triangles += 1;
                }
            }
        }
    }
    // Every surviving two-incident link already belongs to a manifold fragment.
    // IgnoreFragments discards a whole fragment, so no surviving link passes
    // through a discarded face. Only larger raw fans can still join fragments.
    let compact_sides =
        closed_fans.is_some() && one_small_closed_bundle(&fragment_labels, &events, edge_records);
    let mut bundle_parents = try_vec_capacity(triangle_count, "bundle union-find")?;
    if compact_sides {
        bundle_parents.push(0);
    } else {
        bundle_parents.extend_from_slice(&fragments.parent);
    }
    let mut bundles = DisjointSets {
        parent: bundle_parents,
    };
    if !compact_sides {
        for record in edge_records {
            if record.end - record.start <= 2 {
                continue;
            }
            let mut active = events[record.start..record.end]
                .iter()
                .filter(|event| !ignored[event.triangle as usize]);
            let Some(first) = active.next() else {
                continue;
            };
            for other in active {
                bundles.union(first.triangle as usize, other.triangle as usize);
            }
        }
    }
    let side_count = triangle_count
        .checked_mul(2)
        .ok_or(MeshDomainError::CountOverflow {
            resource: "face sides",
        })?;
    // The fragment label pass compressed every active path to its minimum
    // source triangle. With consistent winding, a reversed side stays reversed
    // throughout the fragment (and likewise for a forward side).
    let aligned_fragments = diagnostics.orientation_conflicts == 0;
    let mut sides = if aligned_fragments {
        let mut parent = try_vec_capacity(side_count, "face-side union-find")?;
        if compact_sides {
            parent.extend(0..2 * fragment_labels.count);
        } else {
            for &root in &fragments.parent {
                parent.push(side_node(root, DomainFaceSide::Reversed));
                parent.push(side_node(root, DomainFaceSide::Forward));
            }
        }
        DisjointSets { parent }
    } else {
        DisjointSets::try_new(side_count, "face-side union-find")?
    };
    if options.open_policy == OpenDomainPolicy::ConnectSides && diagnostics.open_fragments != 0 {
        for triangle in 0..triangle_count {
            if !ignored[triangle] && open_fragments[fragment_labels.labels[triangle] as usize] {
                sides.union(
                    side_node(triangle, DomainFaceSide::Reversed),
                    side_node(triangle, DomainFaceSide::Forward),
                );
            }
        }
    }

    let side_id = |id: u32, side| {
        side_node(
            if compact_sides {
                fragment_labels.labels[id as usize] as usize
            } else {
                id as usize
            },
            side,
        )
    };
    let mut radial = Vec::<EdgeIncident>::new();
    for record in edge_records {
        radial.clear();
        radial.try_reserve(record.end - record.start).map_err(|_| {
            allocation_error::<EdgeIncident>("radial fan", record.end - record.start)
        })?;
        let incidents = &events[record.start..record.end];
        if let [a, b] = incidents
            && !ignored[a.triangle as usize]
            && !ignored[b.triangle as usize]
        {
            diagnostics.ambiguous_radial_edges += usize::from(a.collinear || b.collinear);
            if aligned_fragments {
                continue;
            }
            sides.union(
                side_node(a.triangle as usize, a.after_side()),
                side_node(b.triangle as usize, b.before_side()),
            );
            sides.union(
                side_node(b.triangle as usize, b.after_side()),
                side_node(a.triangle as usize, a.before_side()),
            );
            continue;
        }
        for event in incidents {
            if ignored[event.triangle as usize] {
                continue;
            }
            radial.push(*event);
        }
        if radial.is_empty() {
            continue;
        }
        // A cyclic fan of one or two facets has only one order.
        if radial.len() > 2 {
            let [a, b] = record
                .vertices
                .map(|i| mesh.vertices()[i as usize].map(f64::from));
            let axis = (0..3).find(|&k| a[k] != b[k]);
            if let Some(axis) = axis {
                radial.sort_unstable_by(|left, right| radial_order(mesh, a, b, axis, left, right));
            }
        }
        if radial.iter().any(|incident| incident.collinear) {
            diagnostics.ambiguous_radial_edges += 1;
        }
        for index in 0..radial.len() {
            let current = radial[index];
            let next = radial[(index + 1) % radial.len()];
            sides.union(
                side_id(current.triangle, current.after_side()),
                side_id(next.triangle, next.before_side()),
            );
        }
    }

    let bundle_labels = if compact_sides {
        // Preserve both full-size reservations of the dense bundle label pass.
        // The connected fragment graph has one bundle and its root label is zero.
        let mut root_labels = try_vec_capacity(triangle_count, "bundle labels")?;
        root_labels.push(0u32);
        let mut labels = try_vec_capacity(triangle_count, "bundle labels")?;
        labels.push(root_labels[0]);
        DenseLabels { labels, count: 1 }
    } else {
        active_component_labels(&mut bundles, &ignored, "bundle labels")?
    };
    diagnostics.connected_bundles = bundle_labels.count;
    let closed_sides = compact_sides.then(|| ClosedSideMap::new(&fragment_labels, &mut sides));
    let local_outer = compute_local_outer_domains(
        mesh,
        &mut sides,
        &bundle_labels,
        &ignored,
        closed_sides.as_ref(),
    )?;
    let nested = if bundle_labels.count > 1 {
        let (merge_count, nested) = merge_nested_bundles(
            mesh,
            &mut sides,
            &bundle_labels,
            &ignored,
            &local_outer,
            options.limits,
            &mut diagnostics.nesting_candidate_pairs,
        )?;
        diagnostics.nesting_merges = merge_count;
        nested
    } else {
        try_filled(bundle_labels.count, false, "nested bundle flags")?
    };

    let universe_node = if compact_sides {
        Some(local_outer[0])
    } else {
        let universe_node = local_outer
            .iter()
            .enumerate()
            .find_map(|(bundle, &node)| (!nested[bundle]).then_some(node))
            .map(|node| sides.find(node));
        if let Some(anchor) = universe_node {
            for (bundle, &outer) in local_outer.iter().enumerate() {
                // A bundle with no containing parent is another root universe.
                // Enclosed bundles were already attached to their immediate
                // parent's domain, so only still-distinct outer roots merge here.
                if !nested[bundle] {
                    sides.union(anchor, outer);
                }
            }
        }

        universe_node
    };
    finalize_domains(
        mesh,
        options,
        sides,
        ignored,
        diagnostics,
        universe_node,
        closed_sides.as_ref(),
    )
}

/// Convenience counterpart of [`MeshDomains::split`].
pub fn split_into_domain_shells(domains: &MeshDomains) -> MeshDomainResult<Vec<DomainShell>> {
    domains.split()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct EdgeIncident {
    vertices: [u32; 2],
    triangle: u32,
    local_edge: u8,
    forward: bool,
    collinear: bool,
    stack_anchor: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct EdgeRecord {
    vertices: [u32; 2],
    start: usize,
    end: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct FaceStackEvent {
    vertices: [u32; 3],
    triangle: u32,
}

fn exact_face_stack_mask(
    mesh: &Mesh,
    incidents: &[EdgeIncident],
    records: &[EdgeRecord],
    degenerate_edge_uses: usize,
    known_unique: bool,
) -> MeshDomainResult<(Vec<bool>, usize, usize)> {
    let mut events =
        try_vec_capacity::<FaceStackEvent>(mesh.triangle_count(), "face stack events")?;
    let mut ignored = try_filled(mesh.triangle_count(), false, "ignored triangle mask")?;
    // Both reservations above are part of the operation's typed failure
    // order, even when the edge scan already proved all source triples unique.
    if known_unique {
        return Ok((ignored, 0, 0));
    }
    let mut stacks = 0;
    let mut duplicates = 0;
    if degenerate_edge_uses == 0 {
        // Each face belongs to exactly one bucket, its two lowest indexed
        // vertices. Two faces in the bucket coincide iff their third indices
        // agree. Incidences already appear in ascending source-face order.
        let third = |e: &EdgeIncident| {
            mesh.triangles()[e.triangle as usize][(e.local_edge as usize + 2) % 3]
        };
        for record in records {
            let fan = &incidents[record.start..record.end];
            match fan {
                [] | [_] => {}
                [a, b] => {
                    if a.stack_anchor && b.stack_anchor && third(a) == third(b) {
                        ignored[b.triangle as usize] = true;
                        stacks += 1;
                        duplicates += 1;
                    }
                }
                _ => {
                    events.clear();
                    for e in fan.iter().filter(|e| e.stack_anchor) {
                        events.push(FaceStackEvent {
                            vertices: [record.vertices[0], record.vertices[1], third(e)],
                            triangle: e.triangle,
                        });
                    }
                    mark_face_stacks(&mut events, &mut ignored, &mut stacks, &mut duplicates);
                }
            }
        }
        return Ok((ignored, stacks, duplicates));
    }
    // Repeated indexed corners can remove the anchor edge entirely.
    for (triangle, &indices) in mesh.triangles().iter().enumerate() {
        let mut vertices = indices;
        vertices.sort_unstable();
        events.push(FaceStackEvent {
            vertices,
            triangle: triangle as u32,
        });
    }
    mark_face_stacks(&mut events, &mut ignored, &mut stacks, &mut duplicates);
    Ok((ignored, stacks, duplicates))
}

fn mark_face_stacks(
    events: &mut [FaceStackEvent],
    ignored: &mut [bool],
    stack_count: &mut usize,
    ignored_count: &mut usize,
) {
    events.sort_unstable();
    let mut start = 0;
    while start < events.len() {
        let mut end = start + 1;
        while end < events.len() && events[end].vertices == events[start].vertices {
            end += 1;
        }
        if end - start > 1 {
            *stack_count += 1;
            for event in &events[start + 1..end] {
                ignored[event.triangle as usize] = true;
                *ignored_count += 1;
            }
        }
        start = end;
    }
}

fn triangle_edges([a, b, c]: [u32; 3]) -> [[u32; 3]; 3] {
    [[a, b, c], [b, c, a], [c, a, b]]
}

impl EdgeIncident {
    fn new(
        triangle: usize,
        local_edge: usize,
        [start, end, third]: [u32; 3],
        collinear: bool,
    ) -> Option<Self> {
        if start == end {
            return None;
        }
        let vertices = [start.min(end), start.max(end)];
        Some(Self {
            vertices,
            triangle: triangle as u32,
            local_edge: local_edge as u8,
            forward: start < end,
            collinear,
            stack_anchor: third > vertices[1],
        })
    }

    fn after_side(self) -> DomainFaceSide {
        if self.forward {
            DomainFaceSide::Reversed
        } else {
            DomainFaceSide::Forward
        }
    }

    fn before_side(self) -> DomainFaceSide {
        if self.forward {
            DomainFaceSide::Forward
        } else {
            DomainFaceSide::Reversed
        }
    }
}

#[derive(Clone, Copy)]
struct ClosedFans {
    unique_edges: usize,
    manifold_pairs: usize,
    prefix: usize,
}

struct EdgeTable {
    events: Vec<EdgeIncident>,
    records: Vec<EdgeRecord>,
    degenerate_uses: usize,
    closed_fans: Option<ClosedFans>,
}

// On closed, consistently oriented input with no indexed duplicate faces,
// the two-incident fans form runs between exceptional edges. Each regular
// fan joins its two source fragments and needs no additional side unions.
fn collect_closed_fans(
    mesh: &Mesh,
    events: &[EdgeIncident],
    records: &mut Vec<EdgeRecord>,
) -> Option<ClosedFans> {
    let third =
        |e: &EdgeIncident| mesh.triangles()[e.triangle as usize][(e.local_edge as usize + 2) % 3];
    // The record arena has the alignment of usize and three machine
    // words per record on 64-bit targets (four on 32-bit targets). Its
    // temporary prefix stores fragment parents while adjacent pairs are
    // still in cache. All exceptional records follow in original edge order.
    let prefix = mesh
        .triangle_count()
        .div_ceil(size_of::<EdgeRecord>() / size_of::<usize>());
    records.resize(
        prefix,
        EdgeRecord {
            vertices: [0; 2],
            start: 0,
            end: 0,
        },
    );
    for (id, entry) in bytemuck::cast_slice_mut::<_, usize>(&mut records[..prefix])
        .iter_mut()
        .enumerate()
    {
        *entry = id;
    }
    let mut info = ClosedFans {
        unique_edges: 0,
        manifold_pairs: 0,
        prefix,
    };
    let mut front = 0;
    let mut back = events.len();
    // Scanning alternating ends avoids doing every fragment union before
    // discovering a late open or inconsistently oriented edge. The sparse
    // records are restored to original order before the radial pass.
    let mut first_regular = None::<EdgeRecord>;
    while front < back {
        let (start, end, vertices) = if info.unique_edges & 1024 == 0 {
            let start = front;
            let vertices = events[start].vertices;
            front += 1;
            while front < back && events[front].vertices == vertices {
                front += 1;
            }
            (start, front, vertices)
        } else {
            let end = back;
            back -= 1;
            let vertices = events[back].vertices;
            while front < back && events[back - 1].vertices == vertices {
                back -= 1;
            }
            (back, end, vertices)
        };
        let fan = &events[start..end];
        let keep = match fan {
            [a, b] => {
                if a.forward == b.forward
                    || a.collinear
                    || b.collinear
                    || (a.stack_anchor && b.stack_anchor && third(a) == third(b))
                {
                    return None;
                }
                union_parents(
                    bytemuck::cast_slice_mut(&mut records[..prefix]),
                    a.triangle as usize,
                    b.triangle as usize,
                );
                if first_regular.as_ref().is_none_or(|old| start < old.start) {
                    first_regular = Some(EdgeRecord {
                        vertices,
                        start,
                        end,
                    });
                }
                info.manifold_pairs += 1;
                // Preserve the first reservation of a two-incidence radial fan.
                false
            }
            fan if (3..=8).contains(&fan.len()) => {
                // Source-index triples coincide exactly when they have the
                // same third vertex on their common canonical (lowest) edge.
                // Delegate larger fans to the unbounded stack implementation.
                let mut thirds = [0u32; 8];
                let mut count = 0;
                for e in fan.iter().filter(|e| e.stack_anchor) {
                    let value = third(e);
                    if thirds[..count].contains(&value) {
                        return None;
                    }
                    thirds[count] = value;
                    count += 1;
                }
                true
            }
            _ => return None,
        };
        if keep {
            records.push(EdgeRecord {
                vertices,
                start,
                end,
            });
        }
        info.unique_edges += 1;
    }
    records.extend(first_regular);
    records[prefix..].sort_unstable_by_key(|r| r.start);
    Some(info)
}

fn build_edge_table(
    mesh: &Mesh,
    strategy: DomainBuildStrategy,
    capacity: usize,
) -> MeshDomainResult<EdgeTable> {
    match strategy {
        DomainBuildStrategy::SortedEvents => build_sorted_edge_table(mesh, capacity),
        DomainBuildStrategy::ReferenceLinear => build_reference_edge_table(mesh, capacity),
    }
}

fn build_sorted_edge_table(mesh: &Mesh, capacity: usize) -> MeshDomainResult<EdgeTable> {
    let mut events = try_vec_capacity::<EdgeIncident>(capacity, "edge events")?;
    if edge_directory::is_applicable(mesh, capacity) {
        return edge_directory::build(mesh, events, capacity);
    }
    let mut degenerate = 0;
    append_edge_events(mesh, &mut events, &mut degenerate);
    let mut records = try_vec_capacity::<EdgeRecord>(events.len(), "edge records")?;
    if events.len() >= 4096 && mesh.vertex_count().max(mesh.triangle_count()) <= events.len() {
        sort_edge_buckets(mesh, &mut events, &mut records);
    } else {
        events.sort_unstable_by(edge_incident_order);
    }
    Ok(finish_sorted_edges(mesh, events, records, degenerate))
}

fn finish_sorted_edges(
    mesh: &Mesh,
    events: Vec<EdgeIncident>,
    mut records: Vec<EdgeRecord>,
    degenerate: usize,
) -> EdgeTable {
    if degenerate == 0 && events.len() >= 4096 {
        if let Some(summary) = collect_closed_fans(mesh, &events, &mut records) {
            return EdgeTable {
                events,
                records,
                degenerate_uses: 0,
                closed_fans: Some(summary),
            };
        }
        records.clear();
    }
    scan_edge_records(&events, &mut records);
    EdgeTable {
        events,
        records,
        degenerate_uses: degenerate,
        closed_fans: None,
    }
}

#[derive(Debug)]
struct ReferenceEdgeGroup {
    vertices: [u32; 2],
    incidents: Vec<EdgeIncident>,
}

fn build_reference_edge_table(mesh: &Mesh, capacity: usize) -> MeshDomainResult<EdgeTable> {
    let mut input = try_vec_capacity::<EdgeIncident>(capacity, "reference edge events")?;
    let mut degenerate = 0;
    append_edge_events(mesh, &mut input, &mut degenerate);
    let mut groups = try_vec_capacity::<ReferenceEdgeGroup>(input.len(), "reference edge groups")?;
    for event in input {
        if let Some(group) = groups
            .iter_mut()
            .find(|group| group.vertices == event.vertices)
        {
            group
                .incidents
                .try_reserve(1)
                .map_err(|_| allocation_error::<EdgeIncident>("reference edge incidents", 1))?;
            group.incidents.push(event);
        } else {
            let mut incidents = try_vec_capacity::<EdgeIncident>(1, "reference edge incidents")?;
            incidents.push(event);
            groups.push(ReferenceEdgeGroup {
                vertices: event.vertices,
                incidents,
            });
        }
    }
    groups.sort_unstable_by_key(|group| group.vertices);
    let mut events = try_vec_capacity::<EdgeIncident>(capacity, "reference grouped events")?;
    let mut records = try_vec_capacity::<EdgeRecord>(groups.len(), "reference edge records")?;
    for mut group in groups {
        group.incidents.sort_unstable_by(edge_incident_order);
        let start = events.len();
        events.extend(group.incidents);
        records.push(EdgeRecord {
            vertices: group.vertices,
            start,
            end: events.len(),
        });
    }
    Ok(EdgeTable {
        events,
        records,
        degenerate_uses: degenerate,
        closed_fans: None,
    })
}

fn face_collinear(mesh: &Mesh, [a, b, c]: [u32; 3]) -> bool {
    let points = [a, b, c].map(|i| mesh.vertices()[i as usize].map(f64::from));
    (0..3).all(|axis| {
        let [p, q, r] = points.map(|v| project(v, axis));
        (p[0] == q[0] && p[0] == r[0]) || (p[1] == q[1] && p[1] == r[1]) || orient2d(p, q, r) == 0
    })
}
fn append_edge_events(mesh: &Mesh, events: &mut Vec<EdgeIncident>, degenerate: &mut usize) {
    for (triangle, &[a, b, c]) in mesh.triangles().iter().enumerate() {
        let collinear = face_collinear(mesh, [a, b, c]);
        for (local_edge, corners) in triangle_edges([a, b, c]).into_iter().enumerate() {
            if let Some(event) = EdgeIncident::new(triangle, local_edge, corners, collinear) {
                events.push(event);
            } else {
                *degenerate += 1;
            }
        }
    }
}

fn edge_incident_order(left: &EdgeIncident, right: &EdgeIncident) -> Ordering {
    left.vertices
        .cmp(&right.vertices)
        .then_with(|| left.triangle.cmp(&right.triangle))
        .then_with(|| left.local_edge.cmp(&right.local_edge))
        .then_with(|| left.forward.cmp(&right.forward))
}

/// Group by lower vertex using the already-reserved record buffer. A scratch
/// row holds two independent pieces of data: the bucket range for that vertex
/// and the exact collinearity flag for that source triangle.
fn sort_edge_buckets(mesh: &Mesh, events: &mut [EdgeIncident], scratch: &mut Vec<EdgeRecord>) {
    scratch.resize(
        mesh.vertex_count().max(mesh.triangle_count()),
        EdgeRecord {
            vertices: [0; 2],
            start: 0,
            end: 0,
        },
    );
    for event in events.iter() {
        scratch[event.vertices[0] as usize].end += 1;
        scratch[event.triangle as usize].vertices[0] = u32::from(event.collinear);
    }
    let mut end = 0;
    for bucket in &mut scratch[..mesh.vertex_count()] {
        bucket.start = end;
        end += bucket.end;
        bucket.end = end;
    }
    for (triangle, &indices) in mesh.triangles().iter().enumerate() {
        let collinear = scratch[triangle].vertices[0] != 0;
        for (local_edge, corners) in triangle_edges(indices).into_iter().enumerate() {
            if let Some(event) = EdgeIncident::new(triangle, local_edge, corners, collinear) {
                let next = &mut scratch[event.vertices[0] as usize].start;
                events[*next] = event;
                *next += 1;
            }
        }
    }
    let mut start = 0;
    for bucket in &scratch[..mesh.vertex_count()] {
        let group = &mut events[start..bucket.end];
        // Source iteration supplied the tie order, including repeated local
        // uses of one edge. Stable insertion on the upper vertex is sufficient
        // for the short ranges of ordinary triangle meshes.
        if group.len() <= 16 {
            for i in 1..group.len() {
                let event = group[i];
                let mut j = i;
                while j > 0 && event.vertices[1] < group[j - 1].vertices[1] {
                    group[j] = group[j - 1];
                    j -= 1;
                }
                group[j] = event;
            }
        } else {
            group.sort_unstable_by(edge_incident_order);
        }
        start = bucket.end;
    }
    scratch.clear();
}

fn scan_edge_records(events: &[EdgeIncident], records: &mut Vec<EdgeRecord>) {
    let mut start = 0;
    while start < events.len() {
        let vertices = events[start].vertices;
        let mut end = start + 1;
        while end < events.len() && events[end].vertices == vertices {
            end += 1;
        }
        records.push(EdgeRecord {
            vertices,
            start,
            end,
        });
        start = end;
    }
}

/// Classify the triangle normal in the plane obtained by dropping a nonzero
/// edge component. Projection is injective on the plane normal to the edge.
/// Reflect its second coordinate for a negative edge component, so positive
/// angular order always follows the directed edge's right-hand rule.
fn radial_lower_half(a: P3, b: P3, p: P3, axis: usize) -> bool {
    let y_axis = (axis + 2) % 3;
    let y = orient2d(project(a, y_axis), project(b, y_axis), project(p, y_axis));
    if y != 0 {
        return if b[axis] > a[axis] { y < 0 } else { y > 0 };
    }
    let x_axis = (axis + 1) % 3;
    orient2d(project(a, x_axis), project(b, x_axis), project(p, x_axis)) < 0
}

fn radial_order(
    mesh: &Mesh,
    a: P3,
    b: P3,
    axis: usize,
    left: &EdgeIncident,
    right: &EdgeIncident,
) -> Ordering {
    let third = |event: &EdgeIncident| {
        let row = mesh.triangles()[event.triangle as usize];
        mesh.vertices()[row[(event.local_edge as usize + 2) % 3] as usize].map(f64::from)
    };
    left.collinear
        .cmp(&right.collinear)
        .then_with(|| {
            if left.collinear {
                return Ordering::Equal;
            }
            let p = third(left);
            let q = third(right);
            radial_lower_half(a, b, p, axis)
                .cmp(&radial_lower_half(a, b, q, axis))
                .then_with(|| 0.cmp(&orient3d(a, b, p, q)))
        })
        .then_with(|| edge_incident_order(left, right))
}

#[derive(Debug)]
struct DenseLabels {
    labels: Vec<u32>,
    count: usize,
}

fn active_component_labels(
    sets: &mut DisjointSets,
    ignored: &[bool],
    resource: &'static str,
) -> MeshDomainResult<DenseLabels> {
    let mut root_to_label = try_filled(sets.len(), u32::MAX, resource)?;
    let mut labels = try_filled(sets.len(), u32::MAX, resource)?;
    let mut count = 0usize;
    for triangle in 0..sets.len() {
        let root = sets.compress_next(triangle);
        if ignored[triangle] {
            continue;
        }
        if root_to_label[root] == u32::MAX {
            validate_index_capacity("connected bundles", count + 1)?;
            root_to_label[root] = count as u32;
            count += 1;
        }
        labels[triangle] = root_to_label[root];
    }
    Ok(DenseLabels { labels, count })
}

// If all active manifold fragments belong to one bundle, the radial solve
// only needs two nodes per fragment. Fragment IDs follow increasing minimum
// triangle ID, so this smaller graph preserves every comparison between roots.
fn one_small_closed_bundle(
    fragments: &DenseLabels,
    events: &[EdgeIncident],
    records: &[EdgeRecord],
) -> bool {
    if fragments.count > MAX_SMALL_FRAGMENTS {
        return false;
    }
    let mut remaining = fragments.count;
    if remaining == 1 {
        return true;
    }
    let mut parents: [usize; MAX_SMALL_FRAGMENTS] = std::array::from_fn(|i| i);
    for record in records.iter().filter(|r| r.end - r.start > 2) {
        let incidents = &events[record.start..record.end];
        let first = fragments.labels[incidents[0].triangle as usize] as usize;
        for e in &incidents[1..] {
            let other = fragments.labels[e.triangle as usize] as usize;
            let a = find_parent(&mut parents, first);
            let b = find_parent(&mut parents, other);
            if a != b {
                parents[a.max(b)] = a.min(b);
                remaining -= 1;
                if remaining == 1 {
                    return true;
                }
            }
        }
    }
    false
}
const MAX_SMALL_FRAGMENTS: usize = 16;
struct ClosedSideMap<'a> {
    roots: [[usize; 2]; MAX_SMALL_FRAGMENTS],
    fragments: &'a DenseLabels,
}
impl<'a> ClosedSideMap<'a> {
    fn new(fragments: &'a DenseLabels, sides: &mut DisjointSets) -> Self {
        let mut roots = [[0usize; 2]; MAX_SMALL_FRAGMENTS];
        for (id, row) in roots[..fragments.count].iter_mut().enumerate() {
            *row = [sides.find(2 * id), sides.find(2 * id + 1)];
        }
        Self { roots, fragments }
    }
    fn volume(&self, mesh: &Mesh, reference: DVec3, volumes: &mut [f64]) {
        for (&fragment, &[a, b, c]) in self.fragments.labels.iter().zip(mesh.triangles()) {
            let [reversed, forward] = self.roots[fragment as usize];
            let contribution = signed_six_volume(mesh, [a, b, c], reference);
            volumes[reversed] -= contribution;
            volumes[forward] += contribution;
        }
    }
    fn label(
        &self,
        options: MeshDomainOptions,
        universe: Option<usize>,
        root_labels: &mut [u32],
        raw: &mut Vec<FaceDomainLabels>,
    ) -> MeshDomainResult<(usize, [usize; MAX_SMALL_FRAGMENTS])> {
        let mut ordered = self.roots;
        let roots = ordered[..self.fragments.count].as_flattened_mut();
        roots.sort_unstable();
        let mut count = 0;
        for &root in roots.iter() {
            if root_labels[root] != u32::MAX
                || (options.exclude_outer_domain && Some(root) == universe)
            {
                continue;
            }
            check_limit("domains", count + 1, options.limits.max_domains)?;
            root_labels[root] = count as u32;
            count += 1;
        }
        let mut labels = [FaceDomainLabels {
            reversed: 0,
            forward: 0,
        }; MAX_SMALL_FRAGMENTS];
        let mut counts = [0usize; MAX_SMALL_FRAGMENTS];
        for (index, &[r, f]) in self.roots[..self.fragments.count].iter().enumerate() {
            labels[index] = FaceDomainLabels {
                reversed: root_labels[r].min(count as u32),
                forward: root_labels[f].min(count as u32),
            };
        }
        for &fragment in &self.fragments.labels {
            raw.push(labels[fragment as usize]);
            counts[fragment as usize] += 1;
        }
        Ok((count, counts))
    }
}
#[inline]
fn signed_six_volume(mesh: &Mesh, [a, b, c]: [u32; 3], reference: DVec3) -> f64 {
    let p0 = dvec(mesh.vertices()[a as usize]) - reference;
    let p1 = dvec(mesh.vertices()[b as usize]) - reference;
    let p2 = dvec(mesh.vertices()[c as usize]) - reference;
    p0.dot(p1.cross(p2))
}

fn compute_local_outer_domains(
    mesh: &Mesh,
    sides: &mut DisjointSets,
    bundles: &DenseLabels,
    ignored: &[bool],
    closed_sides: Option<&ClosedSideMap>,
) -> MeshDomainResult<Vec<usize>> {
    let mut volumes = try_vec_capacity(mesh.triangle_count() * 2, "domain volume contributions")?;
    volumes.resize(sides.len(), 0.0f64);
    let reference = dvec(mesh.vertices()[0]);
    if let Some(map) = closed_sides {
        map.volume(mesh, reference, &mut volumes);
    } else {
        for (triangle, &[a, b, c]) in mesh.triangles().iter().enumerate() {
            let reversed = sides.compress_next(side_node(triangle, DomainFaceSide::Reversed));
            let forward = sides.compress_next(side_node(triangle, DomainFaceSide::Forward));
            if ignored[triangle] {
                continue;
            }
            let contribution = signed_six_volume(mesh, [a, b, c], reference);
            volumes[reversed] -= contribution;
            volumes[forward] += contribution;
        }
    }
    let mut outer = try_filled(bundles.count, usize::MAX, "bundle outer domains")?;
    let mut best = try_filled(bundles.count, f64::INFINITY, "bundle outer volumes")?;
    if let Some(map) = closed_sides {
        for &[a, b] in &map.roots[..map.fragments.count] {
            for root in [a, b] {
                let volume = volumes[root];
                if volume < best[0] || (volume == best[0] && root < outer[0]) {
                    best[0] = volume;
                    outer[0] = root;
                }
            }
        }
    } else {
        for (triangle, &ignored_triangle) in ignored.iter().enumerate() {
            if ignored_triangle {
                continue;
            }
            let bundle = bundles.labels[triangle] as usize;
            for side in [DomainFaceSide::Reversed, DomainFaceSide::Forward] {
                let root = side_node(triangle, side);
                if sides.parent[root] != root {
                    continue;
                }
                let volume = volumes[root];
                if volume < best[bundle] || (volume == best[bundle] && root < outer[bundle]) {
                    best[bundle] = volume;
                    outer[bundle] = root;
                }
            }
        }
    }
    Ok(outer)
}

#[derive(Clone, Copy, Debug)]
struct BundleBounds {
    min: DVec3,
    max: DVec3,
    seed_triangle: u32,
}

fn merge_nested_bundles(
    mesh: &Mesh,
    sides: &mut DisjointSets,
    bundles: &DenseLabels,
    ignored: &[bool],
    local_outer: &[usize],
    limits: DomainResourceLimits,
    candidate_pair_count: &mut usize,
) -> MeshDomainResult<(usize, Vec<bool>)> {
    let mut bounds = try_filled(
        bundles.count,
        BundleBounds {
            min: DVec3::splat(f64::INFINITY),
            max: DVec3::splat(f64::NEG_INFINITY),
            seed_triangle: u32::MAX,
        },
        "bundle bounds",
    )?;
    for (triangle, indices) in mesh.triangles().iter().enumerate() {
        if ignored[triangle] {
            continue;
        }
        let bundle = bundles.labels[triangle] as usize;
        bounds[bundle].seed_triangle = bounds[bundle].seed_triangle.min(triangle as u32);
        for &vertex in indices {
            let point = dvec(mesh.vertices()[vertex as usize]);
            bounds[bundle].min = bounds[bundle].min.min(point);
            bounds[bundle].max = bounds[bundle].max.max(point);
        }
    }

    let mut candidates = try_vec_capacity::<Vec<u32>>(bundles.count, "nesting candidates")?;
    candidates.resize_with(bundles.count, Vec::new);
    for inner in 0..bundles.count {
        for outer in 0..bundles.count {
            if inner == outer || !bounds_contained(bounds[inner], bounds[outer]) {
                continue;
            }
            *candidate_pair_count =
                candidate_pair_count
                    .checked_add(1)
                    .ok_or(MeshDomainError::CountOverflow {
                        resource: "nesting candidate pairs",
                    })?;
            check_limit(
                "nesting candidate pairs",
                *candidate_pair_count,
                limits.max_nesting_pairs,
            )?;
            candidates[inner]
                .try_reserve(1)
                .map_err(|_| allocation_error::<u32>("nesting candidates", 1))?;
            candidates[inner].push(outer as u32);
        }
    }
    if *candidate_pair_count == 0 {
        return Ok((0, try_filled(bundles.count, false, "nested bundle flags")?));
    }

    let direction = Vec3::new(0.312_119_1, 0.678_442_8, 0.664_610_9);
    let mut ray_requests = try_vec_capacity::<(Ray, f32)>(bundles.count, "nesting rays")?;
    for bundle_bounds in &bounds {
        let triangle = bundle_bounds.seed_triangle;
        let [a, b, c] = mesh.triangles()[triangle as usize];
        let centroid = (dvec(mesh.vertices()[a as usize])
            + dvec(mesh.vertices()[b as usize])
            + dvec(mesh.vertices()[c as usize]))
            / 3.0;
        let origin = Vec3::new(centroid.x as f32, centroid.y as f32, centroid.z as f32);
        // Fixed finite constants and a convex combination of finite f32 input
        // points guarantee a valid ray.
        let ray = Ray::new(origin, direction).map_err(MeshDomainError::MeshConstruction)?;
        ray_requests.push((ray, f32::INFINITY));
    }

    let query = MeshQuery::new_with_strategy(mesh, MeshQueryBuildStrategy::FastBuild);
    let hit_groups = query
        .raycast_all_batch_bounded(
            &ray_requests,
            limits.max_nesting_raycast_work,
            limits.max_nesting_hits,
        )
        .map_err(|error| match error {
            MeshQueryBatchError::WorkLimitExceeded { limit } => {
                MeshDomainError::NestingRayWorkLimit { limit }
            }
            MeshQueryBatchError::HitLimitExceeded { limit } => {
                MeshDomainError::NestingHitLimit { limit }
            }
            MeshQueryBatchError::AllocationFailed => {
                allocation_error::<u32>("nesting ray hits", limits.max_nesting_hits)
            }
        })?;

    let mut nested = try_filled(bundles.count, false, "nested bundle flags")?;
    let mut merges = 0;
    for inner in 0..bundles.count {
        if candidates[inner].is_empty() {
            continue;
        }
        let mut best: Option<(f32, u32, usize)> = None;
        let mut seen_candidate = try_filled(bundles.count, false, "nesting hit markers")?;
        for hit in &hit_groups[inner] {
            let triangle = hit.triangle as usize;
            if ignored[triangle] {
                continue;
            }
            let candidate = bundles.labels[triangle];
            if candidate == u32::MAX
                || seen_candidate[candidate as usize]
                || candidates[inner].binary_search(&candidate).is_err()
            {
                continue;
            }
            seen_candidate[candidate as usize] = true;
            let before_side = if hit.front_face {
                DomainFaceSide::Reversed
            } else {
                DomainFaceSide::Forward
            };
            let point_domain = sides.find(side_node(triangle, before_side));
            let candidate_outer = sides.find(local_outer[candidate as usize]);
            if point_domain == candidate_outer {
                continue;
            }
            let replace = best.is_none_or(|(distance, bundle, _)| {
                hit.distance < distance || (hit.distance == distance && candidate < bundle)
            });
            if replace {
                best = Some((hit.distance, candidate, point_domain));
            }
        }
        if let Some((_, _, parent_domain)) = best {
            sides.union(local_outer[inner], parent_domain);
            nested[inner] = true;
            merges += 1;
        }
    }

    Ok((merges, nested))
}

fn bounds_contained(inner: BundleBounds, outer: BundleBounds) -> bool {
    let contained = inner.min.x >= outer.min.x
        && inner.min.y >= outer.min.y
        && inner.min.z >= outer.min.z
        && inner.max.x <= outer.max.x
        && inner.max.y <= outer.max.y
        && inner.max.z <= outer.max.z;
    let strict = inner.min != outer.min || inner.max != outer.max;
    contained && strict
}

fn finalize_domains(
    mesh: &Mesh,
    options: MeshDomainOptions,
    mut sides: DisjointSets,
    ignored: Vec<bool>,
    diagnostics: MeshDomainDiagnostics,
    universe_node: Option<usize>,
    closed_sides: Option<&ClosedSideMap>,
) -> MeshDomainResult<MeshDomains> {
    let universe_root = if closed_sides.is_some() {
        universe_node
    } else {
        universe_node.map(|node| sides.find(node))
    };
    let mut root_labels = try_vec_capacity(mesh.triangle_count() * 2, "domain root labels")?;
    root_labels.resize(sides.len(), u32::MAX);
    let mut raw_labels = try_vec_capacity(mesh.triangle_count(), "face domain labels")?;
    if closed_sides.is_none() {
        raw_labels.resize(
            mesh.triangle_count(),
            FaceDomainLabels {
                reversed: u32::MAX,
                forward: u32::MAX,
            },
        );
    }
    let mut domain_count = 0usize;
    let mut fragment_counts = [0usize; MAX_SMALL_FRAGMENTS];
    if let Some(map) = closed_sides {
        (domain_count, fragment_counts) =
            map.label(options, universe_root, &mut root_labels, &mut raw_labels)?;
    } else {
        for triangle in 0..mesh.triangle_count() {
            for side in [DomainFaceSide::Reversed, DomainFaceSide::Forward] {
                let root = sides.compress_next(side_node(triangle, side));
                if ignored[triangle] {
                    continue;
                }
                if options.exclude_outer_domain && Some(root) == universe_root {
                    continue;
                }
                if root_labels[root] == u32::MAX {
                    check_limit("domains", domain_count + 1, options.limits.max_domains)?;
                    if domain_count >= u32::MAX as usize {
                        return Err(MeshDomainError::IndexCapacityExceeded {
                            resource: "domains plus sentinel",
                            count: domain_count + 1,
                        });
                    }
                    root_labels[root] = domain_count as u32;
                    domain_count += 1;
                }
                match side {
                    DomainFaceSide::Reversed => raw_labels[triangle].reversed = root_labels[root],
                    DomainFaceSide::Forward => raw_labels[triangle].forward = root_labels[root],
                }
            }
        }
    }
    let sentinel = domain_count as u32;
    if closed_sides.is_none()
        && (diagnostics.ignored_triangles != 0 || options.exclude_outer_domain)
    {
        for (triangle, labels) in raw_labels.iter_mut().enumerate() {
            if ignored[triangle] || labels.reversed == u32::MAX {
                labels.reversed = sentinel;
            }
            if ignored[triangle] || labels.forward == u32::MAX {
                labels.forward = sentinel;
            }
        }
    }
    let mut side_counts = try_filled(domain_count, 0usize, "domain side counts")?;
    if let Some(map) = closed_sides {
        for (&n, pair) in fragment_counts[..map.fragments.count]
            .iter()
            .zip(&map.roots)
        {
            for &root in pair {
                let label = root_labels[root];
                if label < sentinel {
                    side_counts[label as usize] += n;
                }
            }
        }
    } else {
        for labels in &raw_labels {
            for domain in [labels.reversed, labels.forward] {
                if domain < sentinel {
                    side_counts[domain as usize] += 1;
                }
            }
        }
    }
    let outer_domain = if options.exclude_outer_domain {
        None
    } else {
        universe_root.and_then(|root| {
            let label = root_labels[root];
            (label != u32::MAX).then_some(label)
        })
    };
    Ok(MeshDomains {
        source: mesh.clone(),
        source_fingerprint: mesh.fingerprint(),
        labels: raw_labels,
        domain_side_counts: side_counts,
        domain_count: domain_count as u32,
        outer_domain,
        outer_domain_excluded: options.exclude_outer_domain && universe_root.is_some(),
        diagnostics,
        limits: options.limits,
    })
}

fn materialize_domain_shell(
    source: &Mesh,
    labels: &[FaceDomainLabels],
    triangle_count: usize,
    domain: u32,
    limits: DomainResourceLimits,
) -> MeshDomainResult<DomainShell> {
    check_limit(
        "domain shell triangles",
        triangle_count,
        limits.max_output_triangles,
    )?;
    let maximum_vertices = triangle_count
        .checked_mul(3)
        .ok_or(MeshDomainError::CountOverflow {
            resource: "domain shell vertices",
        })?
        .min(source.vertex_count().saturating_mul(2));
    check_limit(
        "domain shell vertices",
        maximum_vertices,
        limits.max_output_vertices,
    )?;

    let mut triangles = try_vec_capacity::<[u32; 3]>(triangle_count, "domain shell triangles")?;
    let mut provenance =
        try_vec_capacity::<DomainTriangleProvenance>(triangle_count, "domain triangle provenance")?;
    let remap_count =
        source
            .vertex_count()
            .checked_mul(2)
            .ok_or(MeshDomainError::CountOverflow {
                resource: "domain vertex remap",
            })?;
    let mut vertex_remap = try_filled(remap_count, u32::MAX, "domain vertex remap")?;
    let mut vertices = try_vec_capacity::<[f32; 3]>(maximum_vertices, "domain shell vertices")?;
    let mut source_vertices =
        try_vec_capacity::<u32>(maximum_vertices, "domain vertex provenance")?;
    let source_attributes = source.attributes();
    let mut attributes = MeshAttributes {
        normals: optional_vec_capacity(
            source_attributes.normals.as_ref(),
            maximum_vertices,
            "domain normals",
        )?,
        tangents: optional_vec_capacity(
            source_attributes.tangents.as_ref(),
            maximum_vertices,
            "domain tangents",
        )?,
        tex_coords_0: optional_vec_capacity(
            source_attributes.tex_coords_0.as_ref(),
            maximum_vertices,
            "domain texcoords",
        )?,
        colors_0: optional_vec_capacity(
            source_attributes.colors_0.as_ref(),
            maximum_vertices,
            "domain colors",
        )?,
    };
    let mut materials = match source.triangle_materials() {
        Some(_) => Some(try_vec_capacity::<u32>(triangle_count, "domain materials")?),
        None => None,
    };

    for (source_triangle, face_labels) in labels.iter().enumerate() {
        for side in [DomainFaceSide::Reversed, DomainFaceSide::Forward] {
            if face_labels.domain(side) != domain {
                continue;
            }
            let reversed = side == DomainFaceSide::Reversed;
            let source_indices = source.triangles()[source_triangle];
            let ordered = if reversed {
                [source_indices[2], source_indices[1], source_indices[0]]
            } else {
                source_indices
            };
            let mut output = [0u32; 3];
            for (corner, source_vertex) in ordered.into_iter().enumerate() {
                let remap_index = source_vertex as usize * 2 + usize::from(reversed);
                let output_vertex = if vertex_remap[remap_index] != u32::MAX {
                    vertex_remap[remap_index]
                } else {
                    check_limit(
                        "domain shell vertices",
                        vertices.len() + 1,
                        limits.max_output_vertices,
                    )?;
                    validate_index_capacity("domain shell vertices", vertices.len() + 1)?;
                    let output_vertex = vertices.len() as u32;
                    vertex_remap[remap_index] = output_vertex;
                    vertices.push(source.vertices()[source_vertex as usize]);
                    source_vertices.push(source_vertex);
                    append_attributes(
                        source_attributes,
                        &mut attributes,
                        source_vertex as usize,
                        reversed,
                    );
                    output_vertex
                };
                output[corner] = output_vertex;
            }
            triangles.push(output);
            provenance.push(DomainTriangleProvenance {
                source_triangle: source_triangle as u32,
                source_side: side,
                winding_reversed: reversed,
            });
            if let (Some(source_materials), Some(output_materials)) =
                (source.triangle_materials(), &mut materials)
            {
                output_materials.push(source_materials[source_triangle]);
            }
        }
    }
    let mesh = Mesh::new_with_attributes(vertices, triangles, attributes, materials)?;
    Ok(DomainShell {
        domain,
        mesh,
        triangle_provenance: provenance,
        source_vertices,
    })
}

fn append_attributes(
    source: &MeshAttributes,
    output: &mut MeshAttributes,
    vertex: usize,
    reversed: bool,
) {
    if let (Some(values), Some(target)) = (&source.normals, &mut output.normals) {
        let mut value = values[vertex];
        if reversed {
            value = [-value[0], -value[1], -value[2]];
        }
        target.push(value);
    }
    if let (Some(values), Some(target)) = (&source.tangents, &mut output.tangents) {
        let mut value = values[vertex];
        if reversed {
            value[3] = -value[3];
        }
        target.push(value);
    }
    if let (Some(values), Some(target)) = (&source.tex_coords_0, &mut output.tex_coords_0) {
        target.push(values[vertex]);
    }
    if let (Some(values), Some(target)) = (&source.colors_0, &mut output.colors_0) {
        target.push(values[vertex]);
    }
}

fn optional_vec_capacity<T>(
    source: Option<&Vec<T>>,
    capacity: usize,
    resource: &'static str,
) -> MeshDomainResult<Option<Vec<T>>> {
    source
        .map(|_| try_vec_capacity::<T>(capacity, resource))
        .transpose()
}

fn side_node(triangle: usize, side: DomainFaceSide) -> usize {
    triangle * 2 + side as usize
}

fn dvec(point: [f32; 3]) -> DVec3 {
    DVec3::new(point[0] as f64, point[1] as f64, point[2] as f64)
}

fn validate_index_capacity(resource: &'static str, count: usize) -> MeshDomainResult<()> {
    if count as u64 > U32_INDEX_DOMAIN {
        return Err(MeshDomainError::IndexCapacityExceeded { resource, count });
    }
    Ok(())
}

fn check_limit(resource: &'static str, requested: usize, limit: usize) -> MeshDomainResult<()> {
    if requested > limit {
        return Err(MeshDomainError::ResourceLimit {
            resource,
            requested: requested as u64,
            limit: limit as u64,
        });
    }
    Ok(())
}

fn preflight_workspace(
    mesh: &Mesh,
    edge_events: usize,
    limits: DomainResourceLimits,
) -> MeshDomainResult<()> {
    let triangles = mesh.triangle_count();
    let mut bytes = 0usize;
    for (count, width) in [
        (edge_events, size_of::<EdgeIncident>()),
        (edge_events, size_of::<EdgeRecord>()),
        (triangles, size_of::<usize>() * 4),
        (triangles, size_of::<u32>() * 3),
        (triangles, size_of::<bool>() * 3),
        (
            triangles.saturating_mul(2),
            size_of::<usize>() * 2 + size_of::<f64>(),
        ),
        // Conservative allowance for the nesting BVH and triangle order.
        (triangles, 80),
    ] {
        bytes = bytes
            .checked_add(
                count
                    .checked_mul(width)
                    .ok_or(MeshDomainError::CountOverflow {
                        resource: "domain workspace",
                    })?,
            )
            .ok_or(MeshDomainError::CountOverflow {
                resource: "domain workspace",
            })?;
    }
    check_limit("domain workspace bytes", bytes, limits.max_workspace_bytes)
}

fn try_vec_capacity<T>(count: usize, resource: &'static str) -> MeshDomainResult<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| allocation_error::<T>(resource, count))?;
    Ok(values)
}

fn try_filled<T: Clone>(
    count: usize,
    value: T,
    resource: &'static str,
) -> MeshDomainResult<Vec<T>> {
    let mut values = try_vec_capacity::<T>(count, resource)?;
    values.resize(count, value);
    Ok(values)
}

fn allocation_error<T>(resource: &'static str, count: usize) -> MeshDomainError {
    MeshDomainError::AllocationFailed {
        resource,
        count,
        element_size: size_of::<T>(),
    }
}

#[derive(Debug)]
struct DisjointSets {
    parent: Vec<usize>,
}

impl DisjointSets {
    fn try_new(count: usize, resource: &'static str) -> MeshDomainResult<Self> {
        let mut parent = try_vec_capacity::<usize>(count, resource)?;
        parent.extend(0..count);
        Ok(Self { parent })
    }

    fn len(&self) -> usize {
        self.parent.len()
    }

    // All unions choose the lower indexed root. Visiting every node in order
    // therefore makes its parent's parent the final root with one lookup.
    fn compress_next(&mut self, node: usize) -> usize {
        let root = self.parent[self.parent[node]];
        self.parent[node] = root;
        root
    }

    fn find(&mut self, node: usize) -> usize {
        find_parent(&mut self.parent, node)
    }
    fn union(&mut self, left: usize, right: usize) {
        union_parents(&mut self.parent, left, right);
    }
}

fn find_parent(parent: &mut [usize], mut node: usize) -> usize {
    let first = parent[node];
    if parent[first] == first {
        return first;
    }
    let mut root = first;
    while parent[root] != root {
        root = parent[root];
    }
    while parent[node] != node {
        let next = parent[node];
        parent[node] = root;
        node = next;
    }
    root
}

fn union_parents(parent: &mut [usize], left: usize, right: usize) {
    let left = find_parent(parent, left);
    let right = find_parent(parent, right);
    if left == right {
        return;
    }
    let (lower, higher) = if left < right {
        (left, right)
    } else {
        (right, left)
    };
    parent[higher] = lower;
}
