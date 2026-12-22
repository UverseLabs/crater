//! Topology-preserving winding and orientation operations.
//!
//! These operations never weld vertices, add or delete triangles, or reorder
//! source faces. The only permitted topology mutation is exchanging the last
//! two indices of a source triangle. Vertex attributes and per-triangle
//! material IDs are retained byte-for-byte.

use std::fmt;

use glam::DVec3;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
use rayon::prelude::*;

use crate::{Error, Mesh, Result};

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const PARALLEL_EDGE_SORT_THRESHOLD: usize = 4_096;

/// How ambiguous edges are handled while propagating face orientation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NonManifoldEdgePolicy {
    /// Do not propagate across edges with more than two incident uses. Each
    /// such edge is recorded in [`OrientationReport::blocked_non_manifold_edges`].
    #[default]
    Barrier,
    /// Refuse to produce an oriented output if any non-manifold edge exists.
    /// The rejection retains the complete edge and incident-face provenance.
    Reject,
}

/// Controls consistent-orientation and outward-orientation behavior.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OrientationOptions {
    pub non_manifold_edges: NonManifoldEdgePolicy,
    /// Make every independently closed and otherwise valid region have
    /// positive signed volume. Open, non-manifold, non-orientable, degenerate,
    /// and zero-volume regions are left consistently oriented but are never
    /// guessed to be outward.
    pub ensure_positive_volume: bool,
}

impl Default for OrientationOptions {
    fn default() -> Self {
        Self {
            non_manifold_edges: NonManifoldEdgePolicy::Barrier,
            ensure_positive_volume: true,
        }
    }
}

/// Complete source provenance for one output face.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaceOrientationProvenance {
    /// The unchanged position of this face in the input triangle array.
    pub source_triangle: u32,
    /// The propagation region containing this face.
    pub region: u32,
    /// Whether the output exchanges the input's second and third indices.
    pub flipped: bool,
}

/// An indexed edge and every incident source-triangle use.
///
/// `incident_triangles` is sorted. A repeated triangle ID is intentionally
/// retained because two uses of one indexed edge by one degenerate face are
/// topologically different from two distinct incident faces.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OrientationEdge {
    pub vertices: [u32; 2],
    pub incident_triangles: Vec<u32>,
}

/// An unsatisfied parity constraint proving a region cannot be oriented by
/// face flips alone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OrientationConflict {
    pub edge: [u32; 2],
    pub incident_triangles: [u32; 2],
}

/// What happened when positive-volume orientation was requested for a region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PositiveOrientationStatus {
    NotRequested,
    AlreadyPositive,
    Flipped,
    SkippedOpen,
    SkippedNonManifold,
    SkippedNonOrientable,
    SkippedDegenerate,
    SkippedZeroVolume,
}

/// Diagnostics for one deterministic edge-connected propagation region.
#[derive(Clone, Debug, PartialEq)]
pub struct OrientationRegionReport {
    pub region: u32,
    pub first_source_triangle: u32,
    pub triangle_count: usize,
    pub flipped_triangle_count: usize,
    pub boundary_edge_count: usize,
    pub blocked_non_manifold_edge_count: usize,
    pub blocked_degenerate_edge_count: usize,
    pub degenerate_triangle_count: usize,
    pub constraint_conflict_count: usize,
    /// Algebraic volume of the source winding, before any face flips.
    pub signed_volume_before: f64,
    /// Algebraic volume after local consistency propagation but before an
    /// optional whole-region positive-volume flip.
    pub signed_volume_consistent: f64,
    /// Algebraic volume of the returned output winding.
    pub signed_volume_after: f64,
    pub positive_orientation: PositiveOrientationStatus,
}

impl OrientationRegionReport {
    pub fn is_open(&self) -> bool {
        self.boundary_edge_count != 0
    }

    pub fn is_edge_manifold(&self) -> bool {
        self.blocked_non_manifold_edge_count == 0 && self.blocked_degenerate_edge_count == 0
    }

    pub fn is_orientable(&self) -> bool {
        self.constraint_conflict_count == 0
    }

    pub fn is_valid_closed_component(&self) -> bool {
        !self.is_open()
            && self.is_edge_manifold()
            && self.is_orientable()
            && self.degenerate_triangle_count == 0
            && self.signed_volume_consistent != 0.0
    }
}

/// Detailed record of a topology-preserving orientation operation.
#[derive(Clone, Debug, PartialEq)]
pub struct OrientationReport {
    pub triangle_count: usize,
    pub region_count: usize,
    pub flipped_triangles: Vec<u32>,
    pub provenance: Vec<FaceOrientationProvenance>,
    pub regions: Vec<OrientationRegionReport>,
    pub boundary_edges: Vec<OrientationEdge>,
    pub blocked_non_manifold_edges: Vec<OrientationEdge>,
    pub blocked_degenerate_edges: Vec<OrientationEdge>,
    pub orientation_conflicts: Vec<OrientationConflict>,
    pub degenerate_triangles: Vec<u32>,
}

impl OrientationReport {
    pub fn input_is_open(&self) -> bool {
        !self.boundary_edges.is_empty()
    }

    pub fn input_is_non_manifold(&self) -> bool {
        !self.blocked_non_manifold_edges.is_empty()
    }

    pub fn is_consistently_oriented(&self) -> bool {
        self.orientation_conflicts.is_empty()
    }
}

/// Mesh plus exact face-level provenance produced by [`orient_mesh`].
#[derive(Clone, Debug)]
pub struct OrientationResult {
    pub mesh: Mesh,
    pub report: OrientationReport,
}

/// A topology condition that prevents the requested orientation policy.
#[derive(Debug)]
pub enum OrientationError {
    NonManifoldEdges { edges: Vec<OrientationEdge> },
    Mesh(Error),
}

impl OrientationError {
    pub fn non_manifold_edges(&self) -> Option<&[OrientationEdge]> {
        match self {
            Self::NonManifoldEdges { edges } => Some(edges),
            Self::Mesh(_) => None,
        }
    }
}

impl fmt::Display for OrientationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonManifoldEdges { edges } => write!(
                formatter,
                "orientation rejected because the mesh has {} non-manifold indexed edges",
                edges.len()
            ),
            Self::Mesh(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for OrientationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Mesh(error) => Some(error),
            Self::NonManifoldEdges { .. } => None,
        }
    }
}

impl From<Error> for OrientationError {
    fn from(error: Error) -> Self {
        Self::Mesh(error)
    }
}

/// Reverses every triangle while preserving face order, vertex storage,
/// attributes, and material IDs.
pub fn reverse_winding(mesh: &Mesh) -> Result<Mesh> {
    let triangles = mesh
        .triangles()
        .iter()
        .map(|&[a, b, c]| [a, c, b])
        .collect();
    Mesh::new_with_attributes(
        mesh.vertices().to_vec(),
        triangles,
        mesh.attributes().clone(),
        mesh.triangle_materials().map(<[u32]>::to_vec),
    )
}

/// Makes every orientable region internally consistent and optionally makes
/// each valid closed component have positive signed volume.
///
/// Non-manifold edges never cause faces to be discarded. Under
/// [`NonManifoldEdgePolicy::Barrier`] they delimit independent propagation
/// regions; under [`NonManifoldEdgePolicy::Reject`] the input is returned as a
/// detailed error before any output mesh is constructed.
pub fn orient_mesh(
    mesh: &Mesh,
    options: OrientationOptions,
) -> std::result::Result<OrientationResult, OrientationError> {
    let triangle_count = mesh.triangle_count();
    let mut events = Vec::with_capacity(triangle_count.saturating_mul(3));
    let mut degenerate_triangles = Vec::new();
    for (triangle, &[a, b, c]) in mesh.triangles().iter().enumerate() {
        if is_degenerate(mesh, [a, b, c]) {
            degenerate_triangles.push(triangle as u32);
        }
        for (from, to) in [(a, b), (b, c), (c, a)] {
            events.push(EdgeEvent {
                key: edge_key(from, to),
                triangle: triangle as u32,
                forward: from < to,
            });
        }
    }
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if triangle_count >= PARALLEL_EDGE_SORT_THRESHOLD {
        events.par_sort_unstable_by_key(|event| (event.key, event.triangle, event.forward));
    } else {
        events.sort_unstable_by_key(|event| (event.key, event.triangle, event.forward));
    }
    #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
    events.sort_unstable_by_key(|event| (event.key, event.triangle, event.forward));

    let mut boundary_edges = Vec::new();
    let mut non_manifold_edges = Vec::new();
    let mut degenerate_edges = Vec::new();
    let mut adjacency_degrees = vec![0_usize; triangle_count];
    visit_event_runs(&events, |run| {
        let key = run[0].key;
        if edge_start(key) == edge_end(key)
            || (run.len() == 2 && run[0].triangle == run[1].triangle)
        {
            degenerate_edges.push(describe_edge(key, run));
        } else {
            match run.len() {
                1 => boundary_edges.push(describe_edge(key, run)),
                2 => {
                    adjacency_degrees[run[0].triangle as usize] += 1;
                    adjacency_degrees[run[1].triangle as usize] += 1;
                }
                _ => non_manifold_edges.push(describe_edge(key, run)),
            }
        }
    });

    if options.non_manifold_edges == NonManifoldEdgePolicy::Reject && !non_manifold_edges.is_empty()
    {
        return Err(OrientationError::NonManifoldEdges {
            edges: non_manifold_edges,
        });
    }

    let mut adjacency_offsets = Vec::with_capacity(triangle_count + 1);
    adjacency_offsets.push(0);
    for degree in adjacency_degrees {
        let next = adjacency_offsets
            .last()
            .copied()
            .unwrap_or(0_usize)
            .saturating_add(degree);
        adjacency_offsets.push(next);
    }
    let mut adjacency = vec![Neighbor::default(); *adjacency_offsets.last().unwrap_or(&0)];
    let mut adjacency_cursors = adjacency_offsets[..triangle_count].to_vec();
    visit_event_runs(&events, |run| {
        if run.len() != 2
            || edge_start(run[0].key) == edge_end(run[0].key)
            || run[0].triangle == run[1].triangle
        {
            return;
        }
        let flip_relation = run[0].forward == run[1].forward;
        let left = run[0].triangle;
        let right = run[1].triangle;
        let left_slot = &mut adjacency_cursors[left as usize];
        adjacency[*left_slot] = Neighbor {
            triangle: right,
            flip_relation,
        };
        *left_slot += 1;
        let right_slot = &mut adjacency_cursors[right as usize];
        adjacency[*right_slot] = Neighbor {
            triangle: left,
            flip_relation,
        };
        *right_slot += 1;
    });

    let mut visited = vec![false; triangle_count];
    let mut flips = vec![false; triangle_count];
    let mut triangle_regions = vec![u32::MAX; triangle_count];
    let mut region_triangles: Vec<Vec<u32>> = Vec::new();
    let mut pending = Vec::new();
    for start in 0..triangle_count {
        if visited[start] {
            continue;
        }
        let region = region_triangles.len() as u32;
        visited[start] = true;
        triangle_regions[start] = region;
        pending.push(start as u32);
        let mut triangles = Vec::new();
        while let Some(triangle) = pending.pop() {
            triangles.push(triangle);
            for neighbor in &adjacency
                [adjacency_offsets[triangle as usize]..adjacency_offsets[triangle as usize + 1]]
            {
                let neighbor_index = neighbor.triangle as usize;
                let expected_flip = flips[triangle as usize] ^ neighbor.flip_relation;
                if !visited[neighbor_index] {
                    visited[neighbor_index] = true;
                    flips[neighbor_index] = expected_flip;
                    triangle_regions[neighbor_index] = region;
                    pending.push(neighbor.triangle);
                }
            }
        }
        triangles.sort_unstable();
        region_triangles.push(triangles);
    }

    let mut conflicts = Vec::new();
    visit_event_runs(&events, |run| {
        if run.len() != 2
            || edge_start(run[0].key) == edge_end(run[0].key)
            || run[0].triangle == run[1].triangle
        {
            return;
        }
        let required_relation = run[0].forward == run[1].forward;
        if flips[run[0].triangle as usize] ^ flips[run[1].triangle as usize] != required_relation {
            conflicts.push(OrientationConflict {
                edge: edge_vertices(run[0].key),
                incident_triangles: [run[0].triangle, run[1].triangle],
            });
        }
    });
    drop(events);
    drop(adjacency);

    Ok(finish_orientation(
        mesh,
        options,
        OrientationTopology {
            boundary_edges,
            non_manifold_edges,
            degenerate_edges,
            degenerate_triangles,
            conflicts,
            flips,
            triangle_regions,
            region_triangles,
        },
    ))
}

/// Edge classification, consistent (propagated) flips and regions of a mesh:
/// everything [`orient_mesh`] derives before its per-region finishing step,
/// which the CPU and GPU paths share.
pub(crate) struct OrientationTopology {
    pub(crate) boundary_edges: Vec<OrientationEdge>,
    pub(crate) non_manifold_edges: Vec<OrientationEdge>,
    pub(crate) degenerate_edges: Vec<OrientationEdge>,
    pub(crate) degenerate_triangles: Vec<u32>,
    pub(crate) conflicts: Vec<OrientationConflict>,
    pub(crate) flips: Vec<bool>,
    pub(crate) triangle_regions: Vec<u32>,
    pub(crate) region_triangles: Vec<Vec<u32>>,
}

/// Region reports, optional positive-volume flips, provenance and output.
pub(crate) fn finish_orientation(
    mesh: &Mesh,
    options: OrientationOptions,
    topology: OrientationTopology,
) -> OrientationResult {
    let OrientationTopology {
        boundary_edges,
        non_manifold_edges,
        degenerate_edges,
        degenerate_triangles,
        conflicts,
        mut flips,
        triangle_regions,
        region_triangles,
    } = topology;
    let triangle_count = mesh.triangle_count();
    let region_count = region_triangles.len();
    let mut region_boundary_counts = vec![0_usize; region_count];
    let mut region_non_manifold_counts = vec![0_usize; region_count];
    let mut region_degenerate_edge_counts = vec![0_usize; region_count];
    let mut region_degenerate_triangle_counts = vec![0_usize; region_count];
    let mut region_conflict_counts = vec![0_usize; region_count];
    add_edge_region_counts(
        &boundary_edges,
        &triangle_regions,
        &mut region_boundary_counts,
    );
    add_edge_region_counts(
        &non_manifold_edges,
        &triangle_regions,
        &mut region_non_manifold_counts,
    );
    add_edge_region_counts(
        &degenerate_edges,
        &triangle_regions,
        &mut region_degenerate_edge_counts,
    );
    for &triangle in &degenerate_triangles {
        region_degenerate_triangle_counts[triangle_regions[triangle as usize] as usize] += 1;
    }
    for conflict in &conflicts {
        let region = triangle_regions[conflict.incident_triangles[0] as usize] as usize;
        region_conflict_counts[region] += 1;
    }

    let mut regions = Vec::with_capacity(region_count);
    for (region, triangles) in region_triangles.iter().enumerate() {
        let reference = region_reference(mesh, triangles);
        let signed_volume_before = region_signed_volume(mesh, triangles, &flips, false, reference);
        let signed_volume_consistent =
            region_signed_volume(mesh, triangles, &flips, true, reference);
        let mut positive_orientation = PositiveOrientationStatus::NotRequested;
        if options.ensure_positive_volume {
            positive_orientation = if region_conflict_counts[region] != 0 {
                PositiveOrientationStatus::SkippedNonOrientable
            } else if region_non_manifold_counts[region] != 0
                || region_degenerate_edge_counts[region] != 0
            {
                PositiveOrientationStatus::SkippedNonManifold
            } else if region_boundary_counts[region] != 0 {
                PositiveOrientationStatus::SkippedOpen
            } else if region_degenerate_triangle_counts[region] != 0 {
                PositiveOrientationStatus::SkippedDegenerate
            } else if signed_volume_consistent == 0.0 {
                PositiveOrientationStatus::SkippedZeroVolume
            } else if signed_volume_consistent < 0.0 {
                for &triangle in triangles {
                    flips[triangle as usize] = !flips[triangle as usize];
                }
                PositiveOrientationStatus::Flipped
            } else {
                PositiveOrientationStatus::AlreadyPositive
            };
        }
        let signed_volume_after = match positive_orientation {
            PositiveOrientationStatus::Flipped => -signed_volume_consistent,
            _ => signed_volume_consistent,
        };
        regions.push(OrientationRegionReport {
            region: region as u32,
            first_source_triangle: triangles[0],
            triangle_count: triangles.len(),
            flipped_triangle_count: 0,
            boundary_edge_count: region_boundary_counts[region],
            blocked_non_manifold_edge_count: region_non_manifold_counts[region],
            blocked_degenerate_edge_count: region_degenerate_edge_counts[region],
            degenerate_triangle_count: region_degenerate_triangle_counts[region],
            constraint_conflict_count: region_conflict_counts[region],
            signed_volume_before,
            signed_volume_consistent,
            signed_volume_after,
            positive_orientation,
        });
    }

    let mut flipped_triangles = Vec::new();
    let provenance = flips
        .iter()
        .enumerate()
        .map(|(triangle, &flipped)| {
            if flipped {
                flipped_triangles.push(triangle as u32);
                regions[triangle_regions[triangle] as usize].flipped_triangle_count += 1;
            }
            FaceOrientationProvenance {
                source_triangle: triangle as u32,
                region: triangle_regions[triangle],
                flipped,
            }
        })
        .collect::<Vec<_>>();

    let output = if flipped_triangles.is_empty() {
        mesh.clone()
    } else {
        mesh.with_winding_flips(&flips)
    };

    OrientationResult {
        mesh: output,
        report: OrientationReport {
            triangle_count,
            region_count,
            flipped_triangles,
            provenance,
            regions,
            boundary_edges,
            blocked_non_manifold_edges: non_manifold_edges,
            blocked_degenerate_edges: degenerate_edges,
            orientation_conflicts: conflicts,
            degenerate_triangles,
        },
    }
}

/// Convenience alias emphasizing that open inputs are consistently oriented
/// without claiming an outward direction.
pub fn orient_consistently(
    mesh: &Mesh,
    options: OrientationOptions,
) -> std::result::Result<OrientationResult, OrientationError> {
    orient_mesh(mesh, options)
}

impl Mesh {
    pub fn reversed_winding(&self) -> Result<Self> {
        reverse_winding(self)
    }

    pub fn oriented(
        &self,
        options: OrientationOptions,
    ) -> std::result::Result<OrientationResult, OrientationError> {
        orient_mesh(self, options)
    }
}

#[derive(Clone, Copy)]
struct EdgeEvent {
    key: u64,
    triangle: u32,
    forward: bool,
}

#[derive(Clone, Copy, Default)]
struct Neighbor {
    triangle: u32,
    flip_relation: bool,
}

fn edge_key(a: u32, b: u32) -> u64 {
    let (low, high) = if a < b { (a, b) } else { (b, a) };
    (u64::from(low) << 32) | u64::from(high)
}

fn edge_start(key: u64) -> u32 {
    (key >> 32) as u32
}

fn edge_end(key: u64) -> u32 {
    key as u32
}

fn edge_vertices(key: u64) -> [u32; 2] {
    [edge_start(key), edge_end(key)]
}

fn visit_event_runs(events: &[EdgeEvent], mut visit: impl FnMut(&[EdgeEvent])) {
    let mut start = 0;
    while start < events.len() {
        let key = events[start].key;
        let mut end = start + 1;
        while end < events.len() && events[end].key == key {
            end += 1;
        }
        visit(&events[start..end]);
        start = end;
    }
}

fn describe_edge(key: u64, events: &[EdgeEvent]) -> OrientationEdge {
    OrientationEdge {
        vertices: edge_vertices(key),
        incident_triangles: events.iter().map(|event| event.triangle).collect(),
    }
}

fn add_edge_region_counts(
    edges: &[OrientationEdge],
    triangle_regions: &[u32],
    counts: &mut [usize],
) {
    let mut incident_regions = Vec::new();
    for edge in edges {
        incident_regions.clear();
        incident_regions.extend(
            edge.incident_triangles
                .iter()
                .map(|&triangle| triangle_regions[triangle as usize]),
        );
        incident_regions.sort_unstable();
        incident_regions.dedup();
        for &region in &incident_regions {
            counts[region as usize] += 1;
        }
    }
}

pub(crate) fn is_degenerate(mesh: &Mesh, [a, b, c]: [u32; 3]) -> bool {
    if a == b || b == c || c == a {
        return true;
    }
    let a = DVec3::from_array(mesh.vertices()[a as usize].map(f64::from));
    let b = DVec3::from_array(mesh.vertices()[b as usize].map(f64::from));
    let c = DVec3::from_array(mesh.vertices()[c as usize].map(f64::from));
    let ab = b - a;
    let ac = c - a;
    ab.cross(ac).length_squared() <= ab.length_squared() * ac.length_squared() * 1.0e-12
}

fn region_reference(mesh: &Mesh, triangles: &[u32]) -> DVec3 {
    let first = mesh.triangles()[triangles[0] as usize][0];
    DVec3::from_array(mesh.vertices()[first as usize].map(f64::from))
}

fn region_signed_volume(
    mesh: &Mesh,
    triangles: &[u32],
    flips: &[bool],
    apply_flips: bool,
    reference: DVec3,
) -> f64 {
    let mut sum = 0.0;
    let mut compensation = 0.0;
    for &triangle_index in triangles {
        let mut triangle = mesh.triangles()[triangle_index as usize];
        if apply_flips && flips[triangle_index as usize] {
            triangle.swap(1, 2);
        }
        let [a, b, c] = triangle.map(|vertex| {
            DVec3::from_array(mesh.vertices()[vertex as usize].map(f64::from)) - reference
        });
        let term = a.dot(b.cross(c)) / 6.0;
        let corrected = term - compensation;
        let next = sum + corrected;
        compensation = (next - sum) - corrected;
        sum = next;
    }
    sum
}
