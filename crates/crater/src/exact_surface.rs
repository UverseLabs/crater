//! Exact surface Boolean (see `benchmarks/reports/EXACT_BOOLEAN_DESIGN.md`).
//!
//! The world-space f32 positions of both operands are the exact input. Every
//! combinatorial decision is an exact predicate from [`crate::exact`]:
//! contacts and their canonical keys, the per-triangle constrained
//! triangulation, vertex identity (symbolic, never welded) and inside/outside
//! classification (exact ray parity with Simulation of Simplicity, one ray per
//! connected component of the surface minus the intersection curves).
//! Constructed vertices are rounded to f32 exactly once, correctly.
//!
//! The result is a [`SurfacePreviewPlan`], so the CPU materializer and the GPU
//! preview assembly consume it unchanged.

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
use rayon::prelude::*;
use smallvec::SmallVec;

use super::exact_clusters::ExactClusters;
use super::{
    BooleanOperand, BooleanOperation, Bvh, Error, FillRule, MeshInstance, Result,
    SurfacePreviewPlan, TriangleAdjacency, TriangleProvenance, keep_for_operand,
    materialized_source_references, packed_preview_selection, provenance,
};
use crate::Mesh;
use crate::MeshFingerprint;
use std::sync::{Arc, OnceLock};
use crate::exact::big::BigInt;
use crate::exact::implicit::{Point, PointDef, Sample, orient2d_points};
use crate::exact::predicates::{P3, dominant_axis};
use crate::exact::ray::{Displacement, RayQuery};
#[path = "exact_sheet_extent.rs"]
mod sheet_extent;

use crate::exact::stats;
use crate::exact::triangulate::{LocalConstraint, triangulate};
use crate::exact::tritri::{Key, KeyKind, PairContact, Tri, intersect};

#[path = "exact_rounded_patch.rs"]
mod rounded_patch;

#[cfg(not(target_arch = "wasm32"))]
const PARALLEL_PAIR_CHUNK: usize = 256;
#[cfg(not(target_arch = "wasm32"))]
const PARALLEL_MIN_PAIRS: usize = 1_024;
#[cfg(not(target_arch = "wasm32"))]
const PARALLEL_MIN_TRIANGLES: usize = 64;
#[cfg(not(target_arch = "wasm32"))]
const PARALLEL_UNION_MIN_TRIANGLES: usize = 200_000;

/// Plans at least this large prepare the host materializer's referenced
/// source vertices beside the patch assembly.
const PREPARE_REFERENCES_MIN_TRIANGLES: usize = 200_000;

/// Inputs of one exact surface Boolean.
pub(crate) struct ExactSurfaceRequest<'a> {
    pub a: MeshInstance<'a>,
    pub b: MeshInstance<'a>,
    pub bvh_a: &'a Bvh,
    pub bvh_b: &'a Bvh,
    pub operation: BooleanOperation,
    pub fill_rule_a: FillRule,
    pub fill_rule_b: FillRule,
    pub contact_pairs: &'a [(u32, u32)],
    /// The operand is a closed, edge-manifold mesh (every edge has exactly
    /// two incident faces), so ray parity is locally constant off it.
    pub closed_a: bool,
    pub closed_b: bool,
    pub reverse_a: bool,
    /// B's source winding points into its volume (before the Difference
    /// flip).
    pub reverse_b_source: bool,
    pub trim_open_difference: bool,
    pub prepare_gpu_selection: bool,
    /// Prepared edge adjacency of the operands, when available: lets the
    /// certificate visit only the seam's neighbourhood instead of every
    /// source triangle.
    pub adjacency_a: Option<&'a TriangleAdjacency>,
    pub adjacency_b: Option<&'a TriangleAdjacency>,
    /// The shared handles of `adjacency_a` and `adjacency_b`, when the caller
    /// has them. A plan of two closed operands defers its certificate to the
    /// materialization that reads it, which needs the adjacency after this
    /// request is gone.
    pub shared_adjacency: [Option<&'a Arc<TriangleAdjacency>>; 2],
    /// The previous call's selection of clustered operands (moving cutter
    /// over a fixed body), patched instead of rebuilt.
    pub reuse: Option<&'a ExactReuseSlot>,
}

/// Exact reuse of a clustered operand's source selection between calls
/// (`benchmarks/reports/EXACT_BOOLEAN_DESIGN.md`, Section 12).
///
/// Every call still classifies every cluster from scratch; only the
/// expansion of the per-cluster keep states to a triangle mask (and, for the
/// host bake, to the referenced source vertices) starts from the previous
/// call's result. Clusters whose state is unchanged and clean in both calls
/// keep their triangles' flags; the clusters the seam reaches now or reached
/// before, and the clusters whose state flipped, are rewritten. The mask is
/// therefore exactly the expansion of this call's states, whatever the
/// motion (large jumps, the cutter leaving or re-entering the body). An
/// entry belongs to one body, identified by its content fingerprint; any
/// other body takes the full path and replaces the entry.
#[derive(Default)]
pub(crate) struct ExactReuseSlot {
    operands: std::sync::Mutex<Vec<OperandReuse>>,
}

/// Bodies remembered by one slot (operand A and a clustered operand B).
const EXACT_REUSE_BODIES: usize = 2;

struct OperandReuse {
    fingerprint: MeshFingerprint,
    triangle_count: usize,
    vertex_count: usize,
    /// Per-cluster keep state of the call that produced `mask`.
    state: Vec<u8>,
    mask: Vec<bool>,
    /// Kept triangles incident to every vertex, and whether that count is
    /// positive; built at the first call that needs referenced vertices
    /// after the entry exists, then patched.
    incident: Vec<u32>,
    referenced: Vec<bool>,
}

impl ExactReuseSlot {
    fn take(&self, mesh: &Mesh) -> Option<OperandReuse> {
        let fingerprint = mesh.fingerprint();
        let mut operands = self
            .operands
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let index = operands.iter().position(|entry| {
            entry.fingerprint == fingerprint
                && entry.triangle_count == mesh.triangle_count()
                && entry.vertex_count == mesh.vertex_count()
        })?;
        Some(operands.swap_remove(index))
    }

    fn put(&self, entry: OperandReuse) {
        let mut operands = self
            .operands
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        operands.retain(|other| other.fingerprint != entry.fingerprint);
        if operands.len() >= EXACT_REUSE_BODIES {
            operands.remove(0);
        }
        operands.push(entry);
    }
}

/// Kept triangles incident to every vertex.
fn incident_counts(mesh: &Mesh, mask: &[bool]) -> Vec<u32> {
    #[cfg(not(target_arch = "wasm32"))]
    if mask.len() >= PARALLEL_UNION_MIN_TRIANGLES {
        use std::sync::atomic::{AtomicU32, Ordering};
        let counts: Vec<AtomicU32> = (0..mesh.vertex_count()).map(|_| AtomicU32::new(0)).collect();
        mesh.triangles()
            .par_iter()
            .zip(mask.par_iter())
            .with_min_len(4_096)
            .for_each(|(triangle, &keep)| {
                if keep {
                    for &vertex in triangle {
                        counts[vertex as usize].fetch_add(1, Ordering::Relaxed);
                    }
                }
            });
        return counts.into_iter().map(AtomicU32::into_inner).collect();
    }
    let mut counts = vec![0_u32; mesh.vertex_count()];
    for (triangle, &keep) in mesh.triangles().iter().zip(mask) {
        if keep {
            for &vertex in triangle {
                counts[vertex as usize] += 1;
            }
        }
    }
    counts
}

/// The keep mask of a clustered operand (and its referenced vertices when
/// `references`), patched from `previous` when that entry is this body's.
fn reuse_selection(
    keep: &Keep<'_>,
    mesh: &Mesh,
    previous: Option<OperandReuse>,
    references: bool,
) -> Option<OperandReuse> {
    let Keep::Clustered {
        clusters,
        state,
        dirty_kept,
    } = keep
    else {
        return None;
    };
    let previous = previous.filter(|entry| {
        entry.state.len() == state.len() && entry.mask.len() == mesh.triangle_count()
    });
    let Some(mut entry) = previous else {
        return Some(OperandReuse {
            fingerprint: mesh.fingerprint(),
            triangle_count: mesh.triangle_count(),
            vertex_count: mesh.vertex_count(),
            state: state.clone(),
            mask: keep.expand().expect("clustered keep"),
            incident: Vec::new(),
            referenced: Vec::new(),
        });
    };
    // Rewrite the clusters that are dirty in either call or changed state;
    // remember the previous flag of every rewritten triangle.
    let mut touched: Vec<(u32, bool)> = Vec::new();
    for (cluster, (&old, &new)) in entry.state.iter().zip(state.iter()).enumerate() {
        if old == new && old != 2 {
            continue;
        }
        let value = new == 1;
        for &face in clusters.faces_of(cluster as u32) {
            touched.push((face, entry.mask[face as usize]));
            entry.mask[face as usize] = value;
        }
    }
    for &face in dirty_kept {
        entry.mask[face as usize] = true;
    }
    entry.state.copy_from_slice(state);
    if !entry.incident.is_empty() {
        let triangles = mesh.triangles();
        for &(face, old) in &touched {
            let new = entry.mask[face as usize];
            if new == old {
                continue;
            }
            for &vertex in &triangles[face as usize] {
                let vertex = vertex as usize;
                if new {
                    entry.incident[vertex] += 1;
                    if entry.incident[vertex] == 1 {
                        entry.referenced[vertex] = true;
                    }
                } else {
                    entry.incident[vertex] -= 1;
                    if entry.incident[vertex] == 0 {
                        entry.referenced[vertex] = false;
                    }
                }
            }
        }
    } else if references {
        entry.incident = incident_counts(mesh, &entry.mask);
        entry.referenced = entry.incident.iter().map(|&count| count != 0).collect();
    }
    Some(entry)
}

#[inline]
fn world_vertex(instance: MeshInstance<'_>, vertex: u32) -> P3 {
    // Identical to the materializer's `transformed_source_vertex`, so source
    // vertices in the output are exactly the exact computation's input.
    let local = instance.mesh.vertex(vertex);
    instance
        .transform
        .transform_point3(local)
        .to_array()
        .map(f64::from)
}

fn world_tri(instance: MeshInstance<'_>, face: u32) -> Option<Tri> {
    let v = instance.mesh.triangles()[face as usize];
    let p = v.map(|vertex| world_vertex(instance, vertex));
    let (axis, sign) = dominant_axis(p)?;
    Some(Tri {
        p,
        v,
        face,
        axis: axis as u8,
        axis_sign: sign as i8,
    })
}

/// One evaluated pair contact.
struct PairRecord {
    a: u32,
    b: u32,
    contact: PairContact,
}

/// Evaluates the candidate pairs in chunks, in pair order. Records are large
/// (about 864 bytes), so they stay in the chunks their workers built and
/// callers index them through one list of references.
fn evaluate_pairs(
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
    pairs: &[(u32, u32)],
) -> Vec<Vec<PairRecord>> {
    let evaluate_chunk = |chunk: &[(u32, u32)]| {
        let mut out = Vec::new();
        let mut cached_a: Option<(u32, Option<Tri>)> = None;
        for &(face_a, face_b) in chunk {
            let tri_a = match cached_a {
                Some((face, tri)) if face == face_a => tri,
                _ => {
                    let tri = world_tri(a, face_a);
                    cached_a = Some((face_a, tri));
                    tri
                }
            };
            let Some(tri_a) = tri_a else { continue };
            let Some(tri_b) = world_tri(b, face_b) else {
                continue;
            };
            if let Some(contact) = intersect(&tri_a, &tri_b) {
                out.push(PairRecord {
                    a: face_a,
                    b: face_b,
                    contact,
                });
            }
        }
        out
    };
    #[cfg(not(target_arch = "wasm32"))]
    if pairs.len() >= PARALLEL_MIN_PAIRS {
        return pairs
            .par_chunks(PARALLEL_PAIR_CHUNK)
            .map(evaluate_chunk)
            .collect();
    }
    vec![evaluate_chunk(pairs)]
}

/// Sorts entries that are pairwise distinct, in parallel when there are
/// many. Distinct entries have one sorted order, so the result is the
/// serial sort's.
fn sort_distinct<T: Ord + Send>(entries: &mut [T]) {
    #[cfg(not(target_arch = "wasm32"))]
    if entries.len() >= PARALLEL_MIN_PAIRS {
        entries.par_sort_unstable();
        return;
    }
    entries.sort_unstable();
}

/// Contact records sorted by the face of one operand, ties in record order,
/// with that face beside each.
fn sorted_by_face<'r>(
    records: &[&'r PairRecord],
    face_of: impl Fn(&PairRecord) -> u32,
) -> (Vec<u32>, Vec<&'r PairRecord>) {
    let mut sorted: Vec<(u32, u32)> = records
        .iter()
        .enumerate()
        .map(|(index, record)| (face_of(*record), index as u32))
        .collect();
    sort_distinct(&mut sorted);
    (
        sorted.iter().map(|entry| entry.0).collect(),
        sorted
            .iter()
            .map(|&(_, index)| records[index as usize])
            .collect(),
    )
}

/// One slice of a face-sorted contact list per face.
fn group_by_face<'l, 'r>(
    faces: &[u32],
    list: &'l [&'r PairRecord],
) -> Vec<(u32, &'l [&'r PairRecord])> {
    let mut out = Vec::new();
    let mut start = 0;
    while start < faces.len() {
        let face = faces[start];
        let mut end = start + 1;
        while end < faces.len() && faces[end] == face {
            end += 1;
        }
        out.push((face, &list[start..end]));
        start = end;
    }
    out
}

/// The vertex table's entries from a run of contact records.
#[derive(Default)]
struct TableEntries {
    /// (key, record, slot) of every generated point.
    generated: Vec<(Key, u32, u8)>,
    alias_b: Vec<(u32, u32)>,
    touched_a: Vec<u32>,
    touched_b: Vec<u32>,
}

impl TableEntries {
    fn collect(first: usize, records: &[&PairRecord]) -> Self {
        let mut entries = Self::default();
        for (offset, record) in records.iter().enumerate() {
            let record_index = (first + offset) as u32;
            for (slot, point) in record.contact.points.iter().enumerate() {
                match point.key.kind {
                    KeyKind::VertexA => entries.touched_a.push(point.key.a0),
                    KeyKind::VertexB => entries.touched_b.push(point.key.b0),
                    _ => entries
                        .generated
                        .push((point.key, record_index, slot as u8)),
                }
            }
            for &(b_vertex, a_vertex) in &record.contact.aliases {
                entries.alias_b.push((b_vertex, a_vertex));
                entries.touched_b.push(b_vertex);
            }
        }
        entries
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn append(&mut self, mut other: Self) {
        self.generated.append(&mut other.generated);
        self.alias_b.append(&mut other.alias_b);
        self.touched_a.append(&mut other.touched_a);
        self.touched_b.append(&mut other.touched_b);
    }
}

/// Global identity of every contact point.
struct VertexTable<'r> {
    /// Sorted generated (non-source) keys.
    keys: Vec<Key>,
    /// Point of every key, in the contact records.
    points: Vec<&'r Point>,
    /// B vertex → coincident A vertex, sorted by B vertex.
    alias_b: Vec<(u32, u32)>,
    /// A vertices on B, sorted.
    touched_a: Vec<u32>,
    /// B vertices on A (including aliased ones), sorted.
    touched_b: Vec<u32>,
}

impl<'r> VertexTable<'r> {
    fn build(records: &[&'r PairRecord]) -> Self {
        // Points are large; sort (key, record, slot) handles and refer to
        // the first point of each key in place.
        #[cfg(not(target_arch = "wasm32"))]
        let entries = if records.len() >= PARALLEL_MIN_PAIRS {
            let parts: Vec<TableEntries> = records
                .par_chunks(PARALLEL_PAIR_CHUNK)
                .enumerate()
                .map(|(chunk, list)| TableEntries::collect(chunk * PARALLEL_PAIR_CHUNK, list))
                .collect();
            let mut entries = TableEntries::default();
            entries
                .generated
                .reserve(parts.iter().map(|part| part.generated.len()).sum());
            for part in parts {
                entries.append(part);
            }
            entries
        } else {
            TableEntries::collect(0, records)
        };
        #[cfg(target_arch = "wasm32")]
        let entries = TableEntries::collect(0, records);
        let TableEntries {
            mut generated,
            mut alias_b,
            mut touched_a,
            mut touched_b,
        } = entries;
        // (record, slot) is unique, so the handles are distinct.
        sort_distinct(&mut generated);
        generated.dedup_by(|right, left| left.0 == right.0);
        alias_b.sort_unstable();
        alias_b.dedup_by_key(|entry| entry.0);
        touched_a.sort_unstable();
        touched_a.dedup();
        touched_b.sort_unstable();
        touched_b.dedup();
        let keys = generated.iter().map(|entry| entry.0).collect();
        let points = generated
            .iter()
            .map(|&(_, record, slot)| &records[record as usize].contact.points[slot as usize].point)
            .collect();
        Self {
            keys,
            points,
            alias_b,
            touched_a,
            touched_b,
        }
    }

    fn generated_index(&self, key: Key) -> u32 {
        self.keys
            .binary_search(&key)
            .expect("every contact key is in the vertex table") as u32
    }

    fn alias_of_b(&self, vertex: u32) -> Option<u32> {
        self.alias_b
            .binary_search_by_key(&vertex, |entry| entry.0)
            .ok()
            .map(|index| self.alias_b[index].1)
    }

    fn touched(&self, operand: BooleanOperand, vertex: u32) -> bool {
        match operand {
            BooleanOperand::A => self.touched_a.binary_search(&vertex).is_ok(),
            BooleanOperand::B => self.touched_b.binary_search(&vertex).is_ok(),
        }
    }
}

/// Integer key of a vertex reference, ordered like `VertexRef`'s derived
/// `Ord` (variant, then index).
fn vertex_ref_key(vertex: VertexRef) -> u64 {
    match vertex {
        VertexRef::SourceA(index) => u64::from(index),
        VertexRef::SourceB(index) => (1 << 32) | u64::from(index),
        VertexRef::Generated(index) => (2 << 32) | u64::from(index),
        VertexRef::Crossing(index) => (3 << 32) | u64::from(index),
    }
}

/// Integer key of a (sorted) boundary sub-edge, for sorting edge owners.
fn edge_key((first, second): (VertexRef, VertexRef)) -> u128 {
    (u128::from(vertex_ref_key(first)) << 64) | u128::from(vertex_ref_key(second))
}

/// Output vertex reference before compaction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum VertexRef {
    SourceA(u32),
    SourceB(u32),
    Generated(u32),
    /// Index into the per-triangle crossing list of the plan.
    Crossing(u32),
}

struct Fragment {
    vertices: [VertexRef; 3],
    /// Defining points (for an interior sample).
    /// Local point indices (resolved) into [`SplitTriangle::defs`].
    local: [u32; 3],
    source_triangle: u32,
    /// Index of the fragment's group in the operand's group list, or
    /// `u32::MAX` for a fragment inside a coplanar triangle of the other
    /// operand.
    group: u32,
    /// Coplanar fragment: index of a containing coplanar triangle of the
    /// other operand (face), else `u32::MAX`.
    coplanar_with: u32,
}

struct Group {
    /// Source vertices of the group that are not on the other surface.
    off_corners: SmallVec<[u32; 3]>,
    /// Boundary sub-edges (sorted reference pairs) not on the other surface.
    boundary: SmallVec<[(VertexRef, VertexRef); 4]>,
    /// A fragment of the group (for the centroid sample).
    sample_fragment: u32,
}

struct SplitTriangle {
    fragments: Vec<Fragment>,
    /// Defining point of every local index of the split triangle.
    defs: Vec<PointDef>,
    groups: Vec<Group>,
    crossings: Vec<(Key, Point)>,
}

impl SplitTriangle {
    fn fragment_defs(&self, fragment: &Fragment) -> [PointDef; 3] {
        fragment.local.map(|index| self.defs[index as usize])
    }
}

/// Lawson edge flips towards larger minimum angles inside one split source
/// triangle. Constraint edges and the source boundary never flip; a flip is
/// applied only when both new triangles keep the exact orientation of the
/// old ones (`orient2d` on the implicit points), so the arrangement stays
/// exact. The angle metric is evaluated on approximate coordinates: it only
/// chooses among exactly valid triangulations and never affects topology.
///
/// The scan order defines the result: triangles in index order, corners in
/// order, the first admissible flip is applied and the scan starts again.
/// [`improve_triangle_shapes_restarting`] is that definition;
/// [`improve_triangle_shapes_resumed`] applies the same flips in the same
/// order without rescanning what a flip cannot have changed.
fn improve_triangle_shapes<'p>(
    triangles: &[[u32; 3]],
    constraint_edges: &[(u32, u32)],
    axis: usize,
    point_of: &dyn Fn(u32) -> &'p Point,
    on_edges: &dyn Fn(u32) -> u8,
) -> Vec<[u32; 3]> {
    if triangles.len() >= LAWSON_RESUME_MIN_TRIANGLES
        && crate::exact::triangulate::split_shortcuts_enabled()
        && let Some(improved) = improve_triangle_shapes_resumed(
            triangles,
            constraint_edges,
            axis,
            point_of,
            on_edges,
            LAWSON_TABLE_MAX_POINTS,
        )
    {
        return improved;
    }
    improve_triangle_shapes_restarting(triangles, constraint_edges, axis, point_of, on_edges)
}

/// Fewer triangles than this are scanned faster than a table is built.
const LAWSON_RESUME_MIN_TRIANGLES: usize = 6;
/// More local points than this keep their edges in a hash table (the full
/// table is quadratic in the points).
const LAWSON_TABLE_MAX_POINTS: usize = 1_024;

/// Owner of every directed edge of a triangle list over local points
/// `0..count`: the one triangle that has the edge, in that direction.
struct DirectedEdgeOwners {
    count: usize,
    /// A slot per pair of points, or empty when `sparse` is used.
    dense: Vec<u32>,
    sparse: std::collections::HashMap<(u32, u32), u32>,
}

impl DirectedEdgeOwners {
    const NONE: u32 = u32::MAX;

    /// `None` when a directed edge has two owners (not a triangulation).
    fn build(triangles: &[[u32; 3]], count: usize, table_max_points: usize) -> Option<Self> {
        let dense = count <= table_max_points;
        let mut owners = Self {
            count,
            dense: vec![Self::NONE; if dense { count * count } else { 0 }],
            sparse: std::collections::HashMap::with_capacity(if dense {
                0
            } else {
                triangles.len() * 3
            }),
        };
        for (index, triangle) in triangles.iter().enumerate() {
            for corner in 0..3 {
                let (from, to) = (triangle[corner], triangle[(corner + 1) % 3]);
                if owners.get(from, to).is_some() {
                    return None;
                }
                owners.set(from, to, index as u32);
            }
        }
        Some(owners)
    }

    fn slot(&self, from: u32, to: u32) -> usize {
        from as usize * self.count + to as usize
    }

    fn set(&mut self, from: u32, to: u32, owner: u32) {
        if !self.dense.is_empty() {
            let slot = self.slot(from, to);
            self.dense[slot] = owner;
        } else if owner == Self::NONE {
            self.sparse.remove(&(from, to));
        } else {
            self.sparse.insert((from, to), owner);
        }
    }

    /// The triangle with the directed edge `from -> to`.
    fn get(&self, from: u32, to: u32) -> Option<usize> {
        if self.dense.is_empty() {
            return self.sparse.get(&(from, to)).map(|&owner| owner as usize);
        }
        let owner = self.dense[self.slot(from, to)];
        (owner != Self::NONE).then_some(owner as usize)
    }
}

/// The flips of [`improve_triangle_shapes_restarting`], in the same order.
///
/// Whether a scan position (triangle, corner) flips depends only on that
/// triangle and on the triangle across the corner's edge. A flip rewrites two
/// triangles, `low < high`, and no other. So when the restarting scan starts
/// again, every position before `low` decides as it did before the flip (no
/// flip), except the positions of earlier triangles across the four outer
/// edges of the flipped pair. Those are evaluated here, in scan order; if one
/// flips, the same holds for it. Otherwise the scan goes on from `low`.
///
/// The triangle across an edge is read from a directed-edge table, which
/// names the one owner the restarting scan's search would find. `None` (the
/// caller then runs the restarting scan) when a directed edge has two owners
/// or a triangle is its own neighbour, which no triangulation has.
fn improve_triangle_shapes_resumed<'p>(
    triangles: &[[u32; 3]],
    constraint_edges: &[(u32, u32)],
    axis: usize,
    point_of: &dyn Fn(u32) -> &'p Point,
    on_edges: &dyn Fn(u32) -> u8,
    table_max_points: usize,
) -> Option<Vec<[u32; 3]>> {
    let mut triangles = triangles.to_vec();
    let orientation = orient2d_points(axis, triangles[0].map(point_of));
    let count = triangles
        .iter()
        .flatten()
        .max()
        .map_or(0, |&max| max as usize + 1);
    let mut owners = DirectedEdgeOwners::build(&triangles, count, table_max_points)?;
    let approximate: SmallVec<[P3; 16]> = (0..count as u32)
        .map(|index| point_of(index).approx())
        .collect();
    let min_angle_cos = |triangle: [u32; 3]| {
        min_angle_cosine(triangle.map(|index| approximate[index as usize]))
    };
    let is_constraint = |u: u32, v: u32| {
        constraint_edges
            .binary_search(&(u.min(v), u.max(v)))
            .is_ok()
    };
    // 32-bit targets would overflow.
    let limit = triangles.len().saturating_mul(triangles.len()).saturating_mul(8);
    let mut flips = 0;
    let mut quality: SmallVec<[f64; 16]> = triangles.iter().map(|&t| min_angle_cos(t)).collect();
    // The restarting scan's decision at one position; applies the flip and
    // returns the other triangle. `Err` when the table cannot stand in for
    // the search.
    let mut try_flip = |triangles: &mut [[u32; 3]],
                        owners: &mut DirectedEdgeOwners,
                        first: usize,
                        corner: usize|
     -> std::result::Result<Option<usize>, ()> {
        let t1 = triangles[first];
        let (u, v, a) = (t1[corner], t1[(corner + 1) % 3], t1[(corner + 2) % 3]);
        if is_constraint(u, v) {
            return Ok(None);
        }
        let Some(second) = owners.get(v, u) else {
            return Ok(None);
        };
        if second == first {
            return Err(());
        }
        if second < first {
            return Ok(None);
        }
        let t2 = triangles[second];
        let b = (0..3)
            .find(|&k| t2[k] == v && t2[(k + 1) % 3] == u)
            .map(|k| t2[(k + 2) % 3])
            .ok_or(())?;
        let new1 = [u, b, a];
        let new2 = [b, v, a];
        let before = quality[first].max(quality[second]);
        let (quality1, quality2) = (min_angle_cos(new1), min_angle_cos(new2));
        let after = quality1.max(quality2);
        if after >= before - 1.0e-12 {
            return Ok(None);
        }
        let orient = |triangle: [u32; 3]| {
            if triangle
                .iter()
                .fold(0b111, |mask, &index| mask & on_edges(index))
                != 0
            {
                0
            } else {
                orient2d_points(axis, triangle.map(point_of))
            }
        };
        if orient(new1) != orientation || orient(new2) != orientation {
            return Ok(None);
        }
        // `first` had (u, v), (v, a), (a, u) and `second` (v, u), (u, b),
        // (b, v); they now have (u, b), (b, a), (a, u) and (b, v), (v, a),
        // (a, b).
        if owners.get(b, a).is_some() || owners.get(a, b).is_some() {
            return Err(());
        }
        for (from, to, owner) in [
            (u, v, DirectedEdgeOwners::NONE),
            (v, u, DirectedEdgeOwners::NONE),
            (u, b, first as u32),
            (b, a, first as u32),
            (v, a, second as u32),
            (a, b, second as u32),
        ] {
            owners.set(from, to, owner);
        }
        triangles[first] = new1;
        triangles[second] = new2;
        quality[first] = quality1;
        quality[second] = quality2;
        Ok(Some(second))
    };
    let mut first = 0;
    'scan: while first < triangles.len() {
        for corner in 0..3 {
            let Some(second) = try_flip(&mut triangles, &mut owners, first, corner).ok()? else {
                continue;
            };
            flips += 1;
            if flips >= limit {
                break 'scan;
            }
            let (mut low, mut high) = (first, second);
            loop {
                // Positions of earlier triangles that read `low` or `high`.
                let mut earlier: SmallVec<[(usize, usize); 4]> = SmallVec::new();
                for flipped in [low, high] {
                    let triangle = triangles[flipped];
                    for corner in 0..3 {
                        let (from, to) = (triangle[(corner + 1) % 3], triangle[corner]);
                        if let Some(neighbor) = owners.get(from, to)
                            && neighbor < low
                        {
                            let other = triangles[neighbor];
                            let position = (0..3)
                                .find(|&k| other[k] == from && other[(k + 1) % 3] == to)?;
                            earlier.push((neighbor, position));
                        }
                    }
                }
                earlier.sort_unstable();
                let mut flipped = None;
                for &(neighbor, position) in &earlier {
                    if let Some(partner) =
                        try_flip(&mut triangles, &mut owners, neighbor, position).ok()?
                    {
                        flipped = Some((neighbor, partner));
                        break;
                    }
                }
                let Some((neighbor, partner)) = flipped else {
                    break;
                };
                flips += 1;
                if flips >= limit {
                    break 'scan;
                }
                (low, high) = (neighbor, partner);
            }
            first = low;
            continue 'scan;
        }
        first += 1;
    }
    Some(triangles)
}

/// Largest cosine among the three corners of a triangle (the smaller the
/// angle, the larger the cosine); comparing cosines avoids transcendental
/// functions.
fn min_angle_cosine(p: [P3; 3]) -> f64 {
    let mut worst = -1.0_f64;
    for corner in 0..3 {
        let o = p[corner];
        let u = p[(corner + 1) % 3];
        let v = p[(corner + 2) % 3];
        let du = [u[0] - o[0], u[1] - o[1], u[2] - o[2]];
        let dv = [v[0] - o[0], v[1] - o[1], v[2] - o[2]];
        let dot = du[0] * dv[0] + du[1] * dv[1] + du[2] * dv[2];
        let lu = (du[0] * du[0] + du[1] * du[1] + du[2] * du[2]).sqrt();
        let lv = (dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]).sqrt();
        let cos = if lu > 0.0 && lv > 0.0 {
            dot / (lu * lv)
        } else {
            1.0
        };
        worst = worst.max(cos);
    }
    worst
}

/// The defining scan of [`improve_triangle_shapes`]: it starts again from
/// the first triangle after every flip.
fn improve_triangle_shapes_restarting<'p>(
    triangles: &[[u32; 3]],
    constraint_edges: &[(u32, u32)],
    axis: usize,
    point_of: &dyn Fn(u32) -> &'p Point,
    on_edges: &dyn Fn(u32) -> u8,
) -> Vec<[u32; 3]> {
    let mut triangles = triangles.to_vec();
    if triangles.len() < 2 {
        return triangles;
    }
    let orientation = orient2d_points(axis, triangles[0].map(point_of));
    let count = triangles
        .iter()
        .flatten()
        .max()
        .map_or(0, |&max| max as usize + 1);
    let approximate: SmallVec<[P3; 16]> = (0..count as u32)
        .map(|index| point_of(index).approx())
        .collect();
    let min_angle_cos = |triangle: [u32; 3]| {
        min_angle_cosine(triangle.map(|index| approximate[index as usize]))
    };
    let is_constraint = |u: u32, v: u32| {
        constraint_edges
            .binary_search(&(u.min(v), u.max(v)))
            .is_ok()
    };
    // 32-bit targets would overflow.
    let limit = triangles.len().saturating_mul(triangles.len()).saturating_mul(8);
    let mut flips = 0;
    // Quality of every current triangle, updated on each flip.
    let mut quality: SmallVec<[f64; 16]> = triangles.iter().map(|&t| min_angle_cos(t)).collect();
    'scan: loop {
        for first in 0..triangles.len() {
            for corner in 0..3 {
                let t1 = triangles[first];
                let (u, v, a) = (t1[corner], t1[(corner + 1) % 3], t1[(corner + 2) % 3]);
                if is_constraint(u, v) {
                    continue;
                }
                let Some((second, b)) = triangles.iter().enumerate().find_map(|(index, t)| {
                    (0..3)
                        .find(|&k| t[k] == v && t[(k + 1) % 3] == u)
                        .map(|k| (index, t[(k + 2) % 3]))
                }) else {
                    continue;
                };
                // Already evaluated from `second` in this unchanged scan, with
                // the same (symmetric) outcome: no flip.
                if second < first {
                    continue;
                }
                let new1 = [u, b, a];
                let new2 = [b, v, a];
                let before = quality[first].max(quality[second]);
                let (quality1, quality2) = (min_angle_cos(new1), min_angle_cos(new2));
                let after = quality1.max(quality2);
                if after >= before - 1.0e-12 {
                    continue;
                }
                let orient = |triangle: [u32; 3]| {
                    if triangle
                        .iter()
                        .fold(0b111, |mask, &index| mask & on_edges(index))
                        != 0
                    {
                        0
                    } else {
                        orient2d_points(axis, triangle.map(point_of))
                    }
                };
                if orient(new1) != orientation || orient(new2) != orientation {
                    continue;
                }
                triangles[first] = new1;
                triangles[second] = new2;
                quality[first] = quality1;
                quality[second] = quality2;
                flips += 1;
                if flips >= limit {
                    break 'scan;
                }
                continue 'scan;
            }
        }
        break;
    }
    triangles
}

#[allow(clippy::too_many_arguments)]
fn split_triangle(
    operand: BooleanOperand,
    instance: MeshInstance<'_>,
    other_instance: MeshInstance<'_>,
    face: u32,
    contacts: &[&PairRecord],
    table: &VertexTable<'_>,
) -> Result<SplitTriangle> {
    let tri = world_tri(instance, face).expect("only nondegenerate triangles have contacts");
    let corner_ref = |vertex: u32| match operand {
        BooleanOperand::A => VertexRef::SourceA(vertex),
        BooleanOperand::B => table
            .alias_of_b(vertex)
            .map_or(VertexRef::SourceB(vertex), VertexRef::SourceA),
    };
    let corner_key = |vertex: u32| match operand {
        BooleanOperand::A => Key::vertex_a(vertex),
        BooleanOperand::B => table
            .alias_of_b(vertex)
            .map_or(Key::vertex_b(vertex), Key::vertex_a),
    };
    let corner_keys = tri.v.map(corner_key);
    // Unique extra points by key, in key order.
    let mut extras: Vec<(Key, &Point)> = Vec::new();
    let mut coplanar_partners: SmallVec<[u32; 2]> = SmallVec::new();
    for record in contacts {
        if record.contact.coplanar {
            coplanar_partners.push(match operand {
                BooleanOperand::A => record.b,
                BooleanOperand::B => record.a,
            });
        }
        for point in &record.contact.points {
            // A B vertex that coincides with an A vertex is that A vertex
            // in both operands.
            let key = if point.key.kind == KeyKind::VertexB
                && let Some(a_vertex) = table.alias_of_b(point.key.b0)
            {
                Key::vertex_a(a_vertex)
            } else {
                point.key
            };
            if corner_keys.contains(&key) {
                continue;
            }
            extras.push((key, &point.point));
        }
    }
    extras.sort_by_key(|entry| entry.0);
    extras.dedup_by(|right, left| left.0 == right.0);
    let local_of = |key: Key| -> u32 {
        if let Some(corner) = corner_keys.iter().position(|&corner| corner == key) {
            return corner as u32;
        }
        let index = extras
            .binary_search_by(|entry| entry.0.cmp(&key))
            .expect("constraint endpoint is a contact point");
        3 + index as u32
    };
    let normalize_key = |key: Key| {
        if key.kind == KeyKind::VertexB
            && let Some(a_vertex) = table.alias_of_b(key.b0)
        {
            Key::vertex_a(a_vertex)
        } else {
            key
        }
    };
    let mut constraints: Vec<LocalConstraint> = Vec::new();
    for record in contacts {
        let list = match operand {
            BooleanOperand::A => &record.contact.constraints_a,
            BooleanOperand::B => &record.contact.constraints_b,
        };
        for constraint in list {
            let start = local_of(normalize_key(
                record.contact.points[constraint.start as usize].key,
            ));
            let end = local_of(normalize_key(
                record.contact.points[constraint.end as usize].key,
            ));
            if start == end {
                continue;
            }
            let (low, high) = (start.min(end), start.max(end));
            if constraints.iter().any(|existing| {
                existing.start.min(existing.end) == low && existing.start.max(existing.end) == high
            }) {
                continue;
            }
            constraints.push(LocalConstraint {
                start,
                end,
                support: constraint.support,
            });
        }
    }
    // Source edge of each extra point (relative interior), for the fast path.
    let edge_index = |a: u32, b: u32| {
        (0..3_u8).find(|&edge| {
            let (u, v) = (tri.v[edge as usize], tri.v[(edge as usize + 1) % 3]);
            (u.min(v), u.max(v)) == (a.min(b), a.max(b))
        })
    };
    let edge_of_point: Vec<Option<u8>> = extras
        .iter()
        .map(|(key, _)| match (operand, key.kind) {
            (BooleanOperand::A, KeyKind::EdgeFace | KeyKind::EdgeEdge) => {
                edge_index(key.a0, key.a1)
            }
            (BooleanOperand::B, KeyKind::FaceEdge | KeyKind::EdgeEdge) => {
                edge_index(key.b0, key.b1)
            }
            _ => None,
        })
        .collect();
    let corners = tri.p.map(Point::explicit);
    let extra_refs: Vec<&Point> = extras.iter().map(|&(_, point)| point).collect();
    let operand_id = match operand {
        BooleanOperand::A => 0,
        BooleanOperand::B => 1,
    };
    let local = triangulate(
        &corners,
        &extra_refs,
        &edge_of_point,
        &constraints,
        tri.axis as usize,
        i32::from(tri.axis_sign),
        operand_id,
        face,
    )
    .map_err(|error| {
        Error::InvalidOutput(format!(
            "exact Surface triangulation of {operand:?} triangle {face} failed: {error}"
        ))
    })?;

    let point_of = |index: u32| -> &Point {
        let index = index as usize;
        if index < 3 {
            &corners[index]
        } else if index < 3 + extras.len() {
            extras[index - 3].1
        } else {
            &local.crossings[index - 3 - extras.len()].1
        }
    };
    let reference = |index: u32| -> VertexRef {
        let index = local.alias[index as usize];
        if index < 3 {
            corner_ref(tri.v[index as usize])
        } else if (index as usize) < 3 + extras.len() {
            let key = extras[index as usize - 3].0;
            match key.kind {
                KeyKind::VertexA => VertexRef::SourceA(key.a0),
                KeyKind::VertexB => VertexRef::SourceB(key.b0),
                _ => VertexRef::Generated(table.generated_index(key)),
            }
        } else {
            VertexRef::Crossing(index - 3 - extras.len() as u32)
        }
    };

    // Coplanar containment of each fragment.
    let partner_points: SmallVec<[(u32, [Point; 3]); 2]> = coplanar_partners
        .iter()
        .map(|&partner| {
            let other_tri = other_instance.mesh.triangles()[partner as usize];
            (
                partner,
                other_tri.map(|vertex| Point::explicit(world_vertex(other_instance, vertex))),
            )
        })
        .collect();
    let axis = tri.axis as usize;
    let contained = |fragment: [u32; 3], partner: &[Point; 3]| {
        let orientation = orient2d_points(axis, [&partner[0], &partner[1], &partner[2]]);
        fragment.iter().all(|&vertex| {
            let point = point_of(vertex);
            (0..3).all(|edge| {
                orient2d_points(axis, [&partner[edge], &partner[(edge + 1) % 3], point])
                    * orientation
                    >= 0
            })
        })
    };

    // Group fragments across internal non-constraint edges.
    // Source edges each local point lies on by construction (see
    // `triangulate`); three points on one edge are collinear.
    let on_edges = |index: u32| -> u8 {
        let index = index as usize;
        if index < 3 {
            (1 << index) | (1 << ((index + 2) % 3))
        } else {
            edge_of_point
                .get(index - 3)
                .copied()
                .flatten()
                .map_or(0, |edge| 1 << edge)
        }
    };
    let improved = improve_triangle_shapes(
        &local.triangles,
        &local.constraint_edges,
        tri.axis as usize,
        &|index| point_of(index),
        &on_edges,
    );
    let triangles = &improved;
    let mut parent: SmallVec<[u32; 8]> = (0..triangles.len() as u32).collect();
    fn find(parent: &mut [u32], mut x: u32) -> u32 {
        while parent[x as usize] != x {
            parent[x as usize] = parent[parent[x as usize] as usize];
            x = parent[x as usize];
        }
        x
    }
    let is_constraint = |u: u32, v: u32| {
        local
            .constraint_edges
            .binary_search(&(u.min(v), u.max(v)))
            .is_ok()
    };
    let mut coplanar_with: SmallVec<[u32; 8]> = SmallVec::new();
    for triangle in triangles {
        let partner = partner_points
            .iter()
            .find(|(_, points)| contained(*triangle, points))
            .map_or(u32::MAX, |(partner, _)| *partner);
        coplanar_with.push(partner);
    }
    let mut boundary_edges: SmallVec<[(u32, u32, u32); 8]> = SmallVec::new();
    // The first triangle with the reversed edge is its only one when every
    // directed edge has one owner; the table then names it without a search.
    let owners = (triangles.len() >= LAWSON_RESUME_MIN_TRIANGLES
        && crate::exact::triangulate::split_shortcuts_enabled())
    .then(|| {
        DirectedEdgeOwners::build(
            triangles,
            3 + extras.len() + local.crossings.len(),
            LAWSON_TABLE_MAX_POINTS,
        )
    })
    .flatten();
    for (index, triangle) in triangles.iter().enumerate() {
        for corner in 0..3 {
            let (u, v) = (triangle[corner], triangle[(corner + 1) % 3]);
            let twin = match &owners {
                Some(owners) => owners.get(v, u),
                None => triangles
                    .iter()
                    .position(|other| (0..3).any(|k| other[k] == v && other[(k + 1) % 3] == u)),
            };
            match twin {
                Some(twin) => {
                    if !is_constraint(u, v)
                        && coplanar_with[index] == u32::MAX
                        && coplanar_with[twin] == u32::MAX
                    {
                        let (root_a, root_b) = (
                            find(&mut parent, index as u32),
                            find(&mut parent, twin as u32),
                        );
                        if root_a != root_b {
                            parent[root_a.max(root_b) as usize] = root_a.min(root_b);
                        }
                    }
                }
                None => {
                    if !is_constraint(u, v) {
                        boundary_edges.push((index as u32, u, v));
                    }
                }
            }
        }
    }
    let mut fragments = Vec::with_capacity(triangles.len());
    let mut groups: Vec<Group> = Vec::new();
    let mut group_of_root: SmallVec<[(u32, u32); 4]> = SmallVec::new();
    for (index, triangle) in triangles.iter().enumerate() {
        let group = if coplanar_with[index] != u32::MAX {
            u32::MAX
        } else {
            let root = find(&mut parent, index as u32);
            match group_of_root.iter().find(|(r, _)| *r == root) {
                Some(&(_, group)) => group,
                None => {
                    let group = groups.len() as u32;
                    groups.push(Group {
                        off_corners: SmallVec::new(),
                        boundary: SmallVec::new(),
                        sample_fragment: index as u32,
                    });
                    group_of_root.push((root, group));
                    group
                }
            }
        };
        if group != u32::MAX {
            for &vertex in triangle {
                let resolved = local.alias[vertex as usize];
                if resolved < 3 {
                    let source = tri.v[resolved as usize];
                    if !table.touched(operand, source) {
                        let entry = &mut groups[group as usize].off_corners;
                        if !entry.contains(&source) {
                            entry.push(source);
                        }
                    }
                }
            }
        }
        fragments.push(Fragment {
            vertices: triangle.map(reference),
            local: triangle.map(|vertex| local.alias[vertex as usize]),
            source_triangle: face,
            group,
            coplanar_with: coplanar_with[index],
        });
    }
    for (fragment, u, v) in boundary_edges {
        let group = fragments[fragment as usize].group;
        if group == u32::MAX {
            continue;
        }
        let (ru, rv) = (reference(u), reference(v));
        groups[group as usize]
            .boundary
            .push((ru.min(rv), ru.max(rv)));
    }
    let defs = (0..(3 + extras.len() + local.crossings.len()) as u32)
        .map(|index| point_of(index).def)
        .collect();
    Ok(SplitTriangle {
        fragments,
        defs,
        groups,
        crossings: local.crossings,
    })
}

/// World-space bounds of a local BVH box under the f32 world transform
/// `transform`: the eight transformed corners (f64) widened by a bound on the
/// f32 rounding of `transform_point3` for any point of the box, so no world
/// triangle of the node lies outside.
fn world_node_box(transform: glam::Mat4, min: [f32; 3], max: [f32; 3]) -> (P3, P3) {
    let min = min.map(f64::from);
    let max = max.map(f64::from);
    if transform == glam::Mat4::IDENTITY {
        return (min, max);
    }
    let matrix = transform.as_dmat4();
    let mut low = [f64::INFINITY; 3];
    let mut high = [f64::NEG_INFINITY; 3];
    for corner in 0..8 {
        let point = glam::DVec3::new(
            if corner & 1 == 0 { min[0] } else { max[0] },
            if corner & 2 == 0 { min[1] } else { max[1] },
            if corner & 4 == 0 { min[2] } else { max[2] },
        );
        let world = matrix.transform_point3(point);
        for axis in 0..3 {
            low[axis] = low[axis].min(world[axis]);
            high[axis] = high[axis].max(world[axis]);
        }
    }
    // The f32 `transform_point3` of a point p of the box sums four terms
    // (three products and the translation) with at most four roundings
    // each: its error is at most gamma_4 = 4 * 2^-24 (plus a subnormal
    // floor) times the sum of the terms' magnitudes, bounded per axis by
    // sum_j |M_ij| max|p_j| + |t_i|. Twice that, plus the f64 corner
    // transform's own rounding, is the slack. It no longer multiplies the
    // box by the translation (Section 26), which made a model 1e5 from its
    // origin cast every ray through the whole mesh.
    let magnitude = [0, 1, 2].map(|j| min[j].abs().max(max[j].abs()));
    let slack = |axis: usize| {
        let terms = (0..3)
            .map(|j| matrix.col(j)[axis].abs() * magnitude[j])
            .sum::<f64>()
            + matrix.col(3)[axis].abs();
        terms * (2.0_f64.powi(-21) + 2.0_f64.powi(-48)) + 2.0_f64.powi(-140)
    };
    let slack = [slack(0), slack(1), slack(2)];
    (
        std::array::from_fn(|axis| low[axis] - slack[axis]),
        std::array::from_fn(|axis| high[axis] + slack[axis]),
    )
}

/// Exact parity of `other` at a sample, optionally displaced symbolically.
///
/// The ray runs along world `+X`. BVH nodes are culled in world space with a
/// conservative box: the eight transformed node corners (f64) inflated by a
/// bound on the f32 rounding of `transform_point3`, so no crossed triangle is
/// ever culled.
fn exact_parity(
    sample: &Sample,
    displacement: Option<Displacement>,
    other: MeshInstance<'_>,
    other_bvh: &Bvh,
) -> bool {
    let query = RayQuery::new(sample, displacement).expect("finite sample");
    if other_bvh.nodes.is_empty() {
        return false;
    }
    let world_box = |min: [f32; 3], max: [f32; 3]| world_node_box(other.transform, min, max);
    let mut count = 0_u32;
    let mut stack = Vec::with_capacity(other_bvh.max_depth as usize + 2);
    stack.push(0_u32);
    while let Some(index) = stack.pop() {
        let node = other_bvh.nodes[index as usize];
        let (low, high) = world_box(node.min, node.max);
        if high[1] < query.low[1]
            || low[1] > query.high[1]
            || high[2] < query.low[2]
            || low[2] > query.high[2]
            || high[0] < query.low[0]
        {
            continue;
        }
        if node.is_leaf() {
            let first = node.left_or_first as usize;
            for &face in &other_bvh.triangle_order[first..first + node.count() as usize] {
                let vertices = other.mesh.triangles()[face as usize];
                let triangle = vertices.map(|vertex| world_vertex(other, vertex));
                if query.crosses(triangle) {
                    count += 1;
                }
            }
        } else {
            stack.push(node.left_or_first);
            stack.push(node.right_or_count);
        }
    }
    count % 2 == 1
}

/// `OrientedSheet` membership of `sample`, decided exactly: the sample is
/// inside when it lies strictly on the negative side (against the winding
/// normal) of the nearest triangle of `other` (Section 26 of
/// `EXACT_BOOLEAN_DESIGN.md`).
///
/// Distances are compared exactly over the world f32 positions (the exact
/// plan's input); the side is the exact sign of `n . (p - a)`, which is the
/// same for every point of the triangle's plane, so it is the side of the
/// nearest point as the fill rule defines it. Several triangles can be
/// exactly nearest (the nearest point on a shared edge or vertex); then the
/// one whose plane is farthest from the sample decides (at an edge of a
/// consistently oriented sheet that is the side of the edge's
/// pseudo-normal), and among those the lowest triangle index. Triangles that
/// are degenerate in world space have no orientation and take no part. A
/// point on the sheet is outside, as for the tolerance query this replaces.
fn oriented_sheet_inside(sample: &Sample, other: MeshInstance<'_>, other_bvh: &Bvh) -> bool {
    use crate::exact::filter::Fe;
    use crate::exact::implicit::filtered_quotient;
    if other_bvh.nodes.is_empty() {
        return false;
    }
    let (x, w) = sample.homogeneous(&Fe::exact);
    let (x, w) = match w.sign() {
        Some(-1) => (x.map(|value| -value), -w),
        _ => (x, w),
    };
    let w_positive = w.sign() == Some(1);
    // Certified bounds of the sample's coordinates (for culling only).
    let point_box: Option<[(f64, f64); 3]> = if w_positive {
        let mut bounds = [(0.0, 0.0); 3];
        let mut certified = true;
        for (axis, bound) in bounds.iter_mut().enumerate() {
            match filtered_quotient(x[axis], w).and_then(Fe::interval) {
                Some(interval) => *bound = interval,
                None => certified = false,
            }
        }
        certified.then_some(bounds)
    } else {
        None
    };
    // A lower bound of the squared distance from the sample to a box.
    let box_lower = |low: P3, high: P3| -> f64 {
        let Some(point) = point_box else {
            return 0.0;
        };
        let mut sum = 0.0;
        for axis in 0..3 {
            let gap = (low[axis] - point[axis].1)
                .max(point[axis].0 - high[axis])
                .max(0.0);
            sum += gap * gap;
        }
        sum * (1.0 - 2.0_f64.powi(-40))
    };
    struct Candidate {
        face: u32,
        triangle: [P3; 3],
        lower: f64,
        /// Certified sign of `n . (p - a)`, when the filter gives it.
        side: Option<i32>,
    }
    let mut candidates: Vec<Candidate> = Vec::new();
    let mut best_upper = f64::INFINITY;
    let mut stack = Vec::with_capacity(other_bvh.max_depth as usize + 2);
    stack.push(0_u32);
    while let Some(index) = stack.pop() {
        let node = other_bvh.nodes[index as usize];
        let (low, high) = world_node_box(other.transform, node.min, node.max);
        if box_lower(low, high) > best_upper {
            continue;
        }
        if !node.is_leaf() {
            stack.push(node.left_or_first);
            stack.push(node.right_or_count);
            continue;
        }
        let first = node.left_or_first as usize;
        for &face in &other_bvh.triangle_order[first..first + node.count() as usize] {
            let triangle =
                other.mesh.triangles()[face as usize].map(|vertex| world_vertex(other, vertex));
            if dominant_axis(triangle).is_none() {
                continue;
            }
            let mut tri_low = triangle[0];
            let mut tri_high = triangle[0];
            for corner in &triangle[1..] {
                for axis in 0..3 {
                    tri_low[axis] = tri_low[axis].min(corner[axis]);
                    tri_high[axis] = tri_high[axis].max(corner[axis]);
                }
            }
            let mut lower = box_lower(tri_low, tri_high);
            if lower > best_upper {
                continue;
            }
            let mut side = None;
            if w_positive
                && let Some(evaluated) = sheet_distance(
                    &x,
                    &w,
                    triangle.map(|corner| corner.map(Fe::exact)),
                    &|value: &Fe| value.sign(),
                )
                && let Some((distance_low, distance_high)) =
                    filtered_quotient(evaluated.numerator, evaluated.denominator * w * w)
                        .and_then(Fe::interval)
            {
                lower = lower.max(distance_low);
                best_upper = best_upper.min(distance_high.max(0.0));
                side = evaluated.side.sign();
            }
            if lower <= best_upper {
                candidates.push(Candidate {
                    face,
                    triangle,
                    lower,
                    side,
                });
            }
        }
    }
    candidates.retain(|candidate| candidate.lower <= best_upper);
    if candidates.is_empty() {
        return false;
    }
    // Every possibly nearest triangle puts the sample on the same side.
    if let Some(side) = candidates[0].side
        && candidates.iter().all(|candidate| candidate.side == Some(side))
    {
        return side < 0;
    }
    // Exact: the nearest set, then the farthest plane, then the lowest index.
    stats::record_exact();
    let mut inputs: Vec<f64> = Vec::with_capacity(9 * candidates.len());
    for candidate in &candidates {
        inputs.extend(candidate.triangle.iter().flatten().copied());
    }
    let scale = sample.exact_scale(inputs);
    let convert = |value: f64| scale.convert(value);
    let (x, w) = sample.homogeneous(&convert);
    let (x, w) = if w.signum() < 0 {
        (x.map(BigInt::neg), w.neg())
    } else {
        (x, w)
    };
    let mut best: Option<(u32, SheetDistance<BigInt>)> = None;
    for candidate in &candidates {
        let evaluated = sheet_distance(
            &x,
            &w,
            candidate.triangle.map(|corner| corner.map(convert)),
            &|value: &BigInt| Some(value.signum()),
        )
        .expect("exact signs are certain");
        let replace = match &best {
            None => true,
            Some((face, current)) => {
                // d_new < d_best  <=>  num_new * den_best < num_best * den_new.
                let order = (evaluated.numerator.clone() * current.denominator.clone())
                    .sub_ref(&(current.numerator.clone() * evaluated.denominator.clone()))
                    .signum();
                if order != 0 {
                    order < 0
                } else {
                    // The farther plane: side^2 / |n|^2 larger.
                    let plane = (evaluated.side.clone()
                        * evaluated.side.clone()
                        * current.normal_squared.clone())
                    .sub_ref(
                        &(current.side.clone()
                            * current.side.clone()
                            * evaluated.normal_squared.clone()),
                    )
                    .signum();
                    plane > 0 || (plane == 0 && candidate.face < *face)
                }
            }
        };
        if replace {
            best = Some((candidate.face, evaluated));
        }
    }
    best.is_some_and(|(_, nearest)| nearest.side.signum() < 0)
}

/// Exact sign of the dot product of the winding normals of two triangles.
fn normal_product_sign(first: [P3; 3], second: [P3; 3]) -> i32 {
    use crate::exact::filter::{Fe, Ring};
    use crate::exact::predicates::{cross, dot, sub3};
    fn product<T: Ring>(first: [[T; 3]; 3], second: [[T; 3]; 3]) -> T {
        let normal = |[a, b, c]: [[T; 3]; 3]| cross(sub3(b, a.clone()), sub3(c, a));
        dot(normal(first), normal(second))
    }
    let filtered = product(first.map(|p| p.map(Fe::exact)), second.map(|p| p.map(Fe::exact)));
    if let Some(sign) = filtered.sign() {
        return sign;
    }
    stats::record_exact();
    let scale = crate::exact::big::ScaledInputs::new(
        first.iter().chain(&second).flatten().copied(),
    );
    let convert = |point: P3| point.map(|value| scale.convert(value));
    product(first.map(convert), second.map(convert)).signum()
}

/// The squared distance from a homogeneous point `x / w` (`w > 0`) to a
/// triangle as `numerator / (denominator * w^2)`, with `side = n . (x - w a)`
/// (the point's side, scaled by `w`) and `normal_squared = |n|^2`.
struct SheetDistance<T> {
    numerator: T,
    denominator: T,
    side: T,
    normal_squared: T,
}

/// [`SheetDistance`] by the Voronoi regions of the triangle (the closest
/// point test of Ericson, Real-Time Collision Detection 5.1.5), every region
/// decision an exact sign from `sign`; `None` when `sign` cannot certify one
/// of them. Scaling `x` and `w` by `w > 0` keeps every decision.
fn sheet_distance<T: crate::exact::filter::Ring>(
    x: &[T; 3],
    w: &T,
    triangle: [[T; 3]; 3],
    sign: &impl Fn(&T) -> Option<i32>,
) -> Option<SheetDistance<T>> {
    use crate::exact::predicates::{cross, dot, sub3};
    let [a, b, c] = triangle;
    let toward = |corner: &[T; 3]| -> [T; 3] {
        std::array::from_fn(|axis| x[axis].clone() - w.clone() * corner[axis].clone())
    };
    let (ap, bp, cp) = (toward(&a), toward(&b), toward(&c));
    let ab = sub3(b.clone(), a.clone());
    let ac = sub3(c.clone(), a);
    let normal = cross(ab.clone(), ac.clone());
    let side = dot(normal.clone(), ap.clone());
    let normal_squared = dot(normal.clone(), normal);
    let at_most_zero = |value: T| sign(&value).map(|s| s <= 0);
    let at_least_zero = |value: T| sign(&value).map(|s| s >= 0);
    // A certain conjunction: false as soon as one part is certainly false.
    let all = |parts: [Option<bool>; 3]| -> Option<bool> {
        if parts.contains(&Some(false)) {
            return Some(false);
        }
        parts.iter().all(Option::is_some).then_some(true)
    };
    let vertex = |toward: [T; 3]| SheetDistance {
        numerator: dot(toward.clone(), toward),
        denominator: T::one(),
        side: side.clone(),
        normal_squared: normal_squared.clone(),
    };
    let edge = |toward: [T; 3], direction: [T; 3]| {
        let along = dot(direction.clone(), toward.clone());
        let length = dot(direction.clone(), direction);
        SheetDistance {
            numerator: dot(toward.clone(), toward) * length.clone() - along.clone() * along,
            denominator: length,
            side: side.clone(),
            normal_squared: normal_squared.clone(),
        }
    };
    let d1 = dot(ab.clone(), ap.clone());
    let d2 = dot(ac.clone(), ap.clone());
    if all([at_most_zero(d1.clone()), at_most_zero(d2.clone()), Some(true)])? {
        return Some(vertex(ap));
    }
    let d3 = dot(ab.clone(), bp.clone());
    let d4 = dot(ac.clone(), bp.clone());
    if all([
        at_least_zero(d3.clone()),
        at_most_zero(d4.clone() - d3.clone()),
        Some(true),
    ])? {
        return Some(vertex(bp));
    }
    let vc = d1.clone() * d4.clone() - d3.clone() * d2.clone();
    if all([
        at_most_zero(vc),
        at_least_zero(d1.clone()),
        at_most_zero(d3.clone()),
    ])? {
        return Some(edge(ap, ab));
    }
    let d5 = dot(ab.clone(), cp.clone());
    let d6 = dot(ac.clone(), cp.clone());
    if all([
        at_least_zero(d6.clone()),
        at_most_zero(d5.clone() - d6.clone()),
        Some(true),
    ])? {
        return Some(vertex(cp));
    }
    let vb = d5.clone() * d2.clone() - d1 * d6.clone();
    if all([at_most_zero(vb), at_least_zero(d2), at_most_zero(d6.clone())])? {
        return Some(edge(ap, ac));
    }
    let va = d3.clone() * d6.clone() - d5.clone() * d4.clone();
    if all([at_most_zero(va), at_least_zero(d4 - d3), at_least_zero(d5 - d6)])? {
        return Some(edge(bp, sub3(c, b)));
    }
    Some(SheetDistance {
        numerator: side.clone() * side.clone(),
        denominator: normal_squared.clone(),
        side,
        normal_squared,
    })
}

/// Result membership on the two sides of a face of `operand`.
fn regularized_keep(
    operation: BooleanOperation,
    operand: BooleanOperand,
    inside_other_front: bool,
    inside_other_back: bool,
) -> Option<bool> {
    let member = |in_a: bool, in_b: bool| match operation {
        BooleanOperation::Union => in_a || in_b,
        BooleanOperation::Intersection => in_a && in_b,
        BooleanOperation::Difference => in_a && !in_b,
    };
    // The back of an (outward-oriented) face is inside its own operand.
    let (back, front) = match operand {
        BooleanOperand::A => (
            member(true, inside_other_back),
            member(false, inside_other_front),
        ),
        BooleanOperand::B => (
            member(inside_other_back, true),
            member(inside_other_front, false),
        ),
    };
    // Some(reverse): keep the face, flipped when the result is in front.
    (back != front).then_some(front)
}

struct Classified<'c> {
    keep: Keep<'c>,
    kept: usize,
    /// Kept fragments with their output winding flip.
    fragments: Vec<(u32, bool)>,
}

struct UnionFind {
    parent: Vec<u32>,
}

impl UnionFind {
    fn new(size: usize) -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        if size >= PARALLEL_UNION_MIN_TRIANGLES {
            return Self {
                parent: (0..size as u32).into_par_iter().collect(),
            };
        }
        Self {
            parent: (0..size as u32).collect(),
        }
    }
    fn find(&mut self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            let grand = self.parent[self.parent[x as usize] as usize];
            self.parent[x as usize] = grand;
            x = grand;
        }
        x
    }
    fn union(&mut self, a: u32, b: u32) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            let (low, high) = (ra.min(rb), ra.max(rb));
            self.parent[high as usize] = low;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn classify_operand<'c>(
    operand: BooleanOperand,
    instance: MeshInstance<'_>,
    other_instance: MeshInstance<'_>,
    other_bvh: &Bvh,
    other_fill: FillRule,
    other_closed: bool,
    operation: BooleanOperation,
    affected: &[u32],
    splits: &[SplitTriangle],
    fragment_base: &[u32],
    reverse: bool,
    skip_coplanar: bool,
    prepared: Option<ClusterUnion<'c>>,
) -> Classified<'c> {
    let mesh = instance.mesh;
    let triangle_count = mesh.triangle_count();
    let reverse_kept =
        reverse ^ (operand == BooleanOperand::B && operation == BooleanOperation::Difference);
    let mut fragments_out = Vec::new();
    let vertex_sample =
        |vertex: u32| Sample::single(PointDef::Explicit(world_vertex(instance, vertex)));
    let inside_at = |sample: &Sample| -> bool {
        if other_fill == FillRule::EvenOdd {
            exact_parity(sample, None, other_instance, other_bvh)
        } else {
            oriented_sheet_inside(sample, other_instance, other_bvh)
        }
    };
    let coplanar_decision = |split: &SplitTriangle, fragment: &Fragment| -> Option<bool> {
        // Regularized rule from the exact parity on both sides of the face.
        let world = instance.mesh.triangles()[fragment.source_triangle as usize]
            .map(|vertex| world_vertex(instance, vertex));
        let sample = Sample::centroid(split.fragment_defs(fragment));
        // The face's inside (back) is against its normal unless reversed.
        let front_sign = if reverse { -1 } else { 1 };
        if other_fill == FillRule::OrientedSheet {
            // The fragment lies on the coplanar triangle of the other
            // operand: displaced to either side, that triangle is the nearest
            // one, and the side is the sign of the two normals' product.
            let partner = other_instance.mesh.triangles()[fragment.coplanar_with as usize]
                .map(|vertex| world_vertex(other_instance, vertex));
            let product = normal_product_sign(world, partner) * front_sign;
            return regularized_keep(operation, operand, product < 0, product > 0)
                .map(|flip| flip ^ reverse);
        }
        let front = exact_parity(
            &sample,
            Some(Displacement {
                triangle: world,
                sign: front_sign,
            }),
            other_instance,
            other_bvh,
        );
        let back = exact_parity(
            &sample,
            Some(Displacement {
                triangle: world,
                sign: -front_sign,
            }),
            other_instance,
            other_bvh,
        );
        regularized_keep(operation, operand, front, back).map(|flip| flip ^ reverse)
    };

    let component_mode = other_closed && other_fill == FillRule::EvenOdd;
    if let Some(prepared) = prepared {
        debug_assert!(component_mode);
        return classify_components_clustered(
            operand,
            mesh,
            operation,
            splits,
            fragment_base,
            reverse_kept,
            skip_coplanar,
            prepared,
            &vertex_sample,
            &inside_at,
            &coplanar_decision,
        );
    }
    let mut is_affected = vec![false; triangle_count];
    for &face in affected {
        is_affected[face as usize] = true;
    }
    let mut keep = vec![false; triangle_count];
    if component_mode {
        let vertex_count = mesh.vertex_count();
        let group_count: usize = splits.iter().map(|split| split.groups.len()).sum();
        let mut union = UnionFind::new(vertex_count + group_count);
        // Untouched triangles join their (off-surface) vertices.
        union_untouched(&mut union, mesh, &is_affected);
        let mut group_base = Vec::with_capacity(splits.len());
        let mut next = vertex_count as u32;
        let mut edge_owner: Vec<(u128, u32)> = Vec::new();
        for split in splits {
            group_base.push(next);
            for (index, group) in split.groups.iter().enumerate() {
                let node = next + index as u32;
                for &corner in &group.off_corners {
                    union.union(node, corner);
                }
                for &edge in &group.boundary {
                    edge_owner.push((edge_key(edge), node));
                }
            }
            next += split.groups.len() as u32;
        }
        edge_owner.sort_unstable();
        for pair in edge_owner.windows(2) {
            if pair[0].0 == pair[1].0 {
                union.union(pair[0].1, pair[1].1);
            }
        }
        // One exact ray per component.
        let mut label: Vec<u8> = vec![0; vertex_count + group_count];
        let resolve_root = |label: &mut [u8], root: u32, sample: &dyn Fn() -> Sample| -> bool {
            if label[root as usize] == 0 {
                label[root as usize] = 1 + u8::from(inside_at(&sample()));
            }
            label[root as usize] == 2
        };
        let resolve = |label: &mut [u8],
                       union: &mut UnionFind,
                       node: u32,
                       sample: &dyn Fn() -> Sample|
         -> bool { resolve_root(label, union.find(node), sample) };
        for (split_index, split) in splits.iter().enumerate() {
            for (group_index, group) in split.groups.iter().enumerate() {
                let node = group_base[split_index] + group_index as u32;
                let fragment = &split.fragments[group.sample_fragment as usize];
                let inside = resolve(&mut label, &mut union, node, &|| match group
                    .off_corners
                    .first()
                {
                    Some(&vertex) => vertex_sample(vertex),
                    None => Sample::centroid(split.fragment_defs(fragment)),
                });
                let _ = inside;
            }
        }
        // Untouched faces: roots by read-only finds, then one exact ray per
        // distinct root from the root vertex itself, then the keep flags.
        // A face's root is the least node of its component, a vertex: of an
        // untouched face or a group's off-surface corner, so off the other
        // surface (a vertex on it would make every incident face touched).
        let face_root = |face: usize| {
            if is_affected[face] {
                return u32::MAX;
            }
            let mut node = mesh.triangles()[face][0];
            while union.parent[node as usize] != node {
                node = union.parent[node as usize];
            }
            node
        };
        let distinct_roots = |roots: &[u32]| -> Vec<u32> {
            let mut out = Vec::new();
            let mut last = u32::MAX;
            for &root in roots {
                if root != last && root != u32::MAX {
                    out.push(root);
                    last = root;
                }
            }
            out.sort_unstable();
            out.dedup();
            out
        };
        #[cfg(not(target_arch = "wasm32"))]
        let parallel = triangle_count >= PARALLEL_UNION_MIN_TRIANGLES;
        #[cfg(target_arch = "wasm32")]
        let parallel = false;
        let (face_roots, mut roots): (Vec<u32>, Vec<u32>) = if parallel {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let face_roots: Vec<u32> =
                    (0..triangle_count).into_par_iter().map(face_root).collect();
                let roots = face_roots.par_chunks(16_384).map(distinct_roots).reduce(
                    Vec::new,
                    |mut left, right| {
                        left.extend(right);
                        left
                    },
                );
                (face_roots, roots)
            }
            #[cfg(target_arch = "wasm32")]
            unreachable!()
        } else {
            let face_roots: Vec<u32> = (0..triangle_count).map(face_root).collect();
            let roots = distinct_roots(&face_roots);
            (face_roots, roots)
        };
        roots.sort_unstable();
        roots.dedup();
        for &root in &roots {
            debug_assert!((root as usize) < vertex_count);
            resolve_root(&mut label, root, &|| vertex_sample(root));
        }
        let keep_root: Vec<bool> = label
            .iter()
            .map(|&label| keep_for_operand(operand, operation, label == 2))
            .collect();
        let keep_face = |root: &u32| *root != u32::MAX && keep_root[*root as usize];
        if parallel {
            #[cfg(not(target_arch = "wasm32"))]
            {
                keep = face_roots.par_iter().map(keep_face).collect();
            }
        } else {
            keep = face_roots.iter().map(keep_face).collect();
        }
        for (split_index, split) in splits.iter().enumerate() {
            for (fragment_index, fragment) in split.fragments.iter().enumerate() {
                let global = fragment_base[split_index] + fragment_index as u32;
                if fragment.coplanar_with != u32::MAX {
                    if skip_coplanar {
                        continue;
                    }
                    if let Some(flip) = coplanar_decision(split, fragment) {
                        fragments_out.push((global, flip));
                    }
                    continue;
                }
                let node = group_base[split_index] + fragment.group;
                let inside = resolve(&mut label, &mut union, node, &|| {
                    Sample::centroid(split.fragment_defs(fragment))
                });
                if keep_for_operand(operand, operation, inside) {
                    fragments_out.push((global, reverse_kept));
                }
            }
        }
    } else {
        let classify_face = |face: usize| {
            if is_affected[face] {
                return false;
            }
            let vertices = mesh.triangles()[face]
                .map(|vertex| PointDef::Explicit(world_vertex(instance, vertex)));
            keep_for_operand(operand, operation, inside_at(&Sample::centroid(vertices)))
        };
        #[cfg(not(target_arch = "wasm32"))]
        if triangle_count >= PARALLEL_MIN_TRIANGLES {
            keep = (0..triangle_count)
                .into_par_iter()
                .map(classify_face)
                .collect();
        } else {
            keep = (0..triangle_count).map(classify_face).collect();
        }
        #[cfg(target_arch = "wasm32")]
        {
            keep = (0..triangle_count).map(classify_face).collect();
        }
        for (split_index, split) in splits.iter().enumerate() {
            for (fragment_index, fragment) in split.fragments.iter().enumerate() {
                let global = fragment_base[split_index] + fragment_index as u32;
                if fragment.coplanar_with != u32::MAX {
                    if skip_coplanar {
                        continue;
                    }
                    if let Some(flip) = coplanar_decision(split, fragment) {
                        fragments_out.push((global, flip));
                    }
                    continue;
                }
                let inside = inside_at(&Sample::centroid(split.fragment_defs(fragment)));
                if keep_for_operand(operand, operation, inside) {
                    fragments_out.push((global, reverse_kept));
                }
            }
        }
    }
    let kept = keep.iter().filter(|&&kept| kept).count();
    Classified {
        keep: Keep::Mask(keep),
        kept,
        fragments: fragments_out,
    }
}

/// Whether the cluster-graph classification is used (native A/B switch:
/// `CRATER_EXACT_CLUSTERS=0` selects the plain vertex union; both give
/// the same decisions).
#[cfg(not(target_arch = "wasm32"))]
fn clustered_classification() -> bool {
    use std::sync::OnceLock;
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !crate::screen_env::var("CRATER_EXACT_CLUSTERS")
            .is_some_and(|value| matches!(value.as_str(), "0" | "false" | "off"))
    })
}

#[cfg(target_arch = "wasm32")]
const fn clustered_classification() -> bool {
    true
}

/// The cluster part of the component union, which needs only the affected
/// triangles (not their split), so the plan builds it beside the split.
///
/// Component classification on the precomputed cluster graph: the same
/// components as the vertex union of `classify_operand` (untouched triangles
/// join their vertices, groups join their off-surface corners and each other
/// across shared sub-edges), but a cluster without an affected triangle is a
/// single node. Its triangles are untouched and connected through shared
/// vertices, so every vertex of it is in the cluster's component; a vertex
/// homed in such a cluster is represented by the cluster node. Only the
/// clusters that contain an affected triangle are expanded to their homed
/// vertices and untouched triangles. One exact ray per component, as before.
struct ClusterUnion<'c> {
    clusters: &'c ExactClusters,
    /// Clusters with an affected triangle, ascending.
    dirty: Vec<u32>,
    /// First node of every cluster's homed vertices, `u32::MAX` if clean.
    dirty_base: Vec<u32>,
    /// `dirty_base` of `dirty`, in the same order.
    dirty_starts: Vec<u32>,
    /// Node ids: clusters, then the homed vertices of dirty clusters, then
    /// (added by the classification) the groups of the split triangles.
    vertex_nodes_end: u32,
    union: UnionFind,
    /// (face, node of its first vertex) of every untouched dirty triangle.
    dirty_faces: Vec<(u32, u32)>,
    prepare_ms: f64,
}

const CLEAN_CLUSTER: u32 = u32::MAX;

impl<'c> ClusterUnion<'c> {
    fn prepare(clusters: &'c ExactClusters, mesh: &Mesh, affected: &[u32]) -> Self {
        let started = super::surface_trace_enabled().then(super::Instant::now);
        let triangles = mesh.triangles();
        let cluster_count = clusters.cluster_count();
        let mut affected_bits = vec![0_u64; mesh.triangle_count().div_ceil(64)];
        for &face in affected {
            affected_bits[face as usize >> 6] |= 1 << (face & 63);
        }
        let is_affected = |face: u32| (affected_bits[face as usize >> 6] >> (face & 63)) & 1 == 1;
        let mut dirty: Vec<u32> = affected
            .iter()
            .map(|&face| clusters.face_cluster[face as usize])
            .collect();
        dirty.sort_unstable();
        dirty.dedup();
        let mut dirty_base = vec![CLEAN_CLUSTER; cluster_count];
        let mut dirty_starts = Vec::with_capacity(dirty.len());
        let mut next = cluster_count as u32;
        for &cluster in &dirty {
            dirty_base[cluster as usize] = next;
            dirty_starts.push(next);
            next += clusters.home_count(cluster);
        }
        let mut this = Self {
            clusters,
            dirty,
            dirty_base,
            dirty_starts,
            vertex_nodes_end: next,
            union: UnionFind {
                parent: (0..next).collect(),
            },
            dirty_faces: Vec::new(),
            prepare_ms: 0.0,
        };
        for &(first, second) in &clusters.links {
            if this.is_clean(first) && this.is_clean(second) {
                this.union.union(first, second);
            }
        }
        let mut dirty_faces = Vec::new();
        for &cluster in &this.dirty {
            for &face in clusters.faces_of(cluster) {
                if is_affected(face) {
                    continue;
                }
                let [a, b, c] = triangles[face as usize];
                let (a, b, c) = (this.node_of(a), this.node_of(b), this.node_of(c));
                this.union.union(a, b);
                this.union.union(b, c);
                dirty_faces.push((face, a));
            }
            for &(vertex, other) in clusters.foreign_of(cluster) {
                if this.is_clean(other) {
                    let node = this.node_of(vertex);
                    this.union.union(node, other);
                }
            }
        }
        this.dirty_faces = dirty_faces;
        if let Some(started) = started {
            this.prepare_ms = started.elapsed().as_secs_f64() * 1_000.0;
        }
        this
    }

    fn is_clean(&self, cluster: u32) -> bool {
        self.dirty_base[cluster as usize] == CLEAN_CLUSTER
    }

    fn node_of(&self, vertex: u32) -> u32 {
        let [home, local] = self.clusters.vertex_home[vertex as usize];
        let base = self.dirty_base[home as usize];
        if base == CLEAN_CLUSTER { home } else { base + local }
    }

    /// The vertex a cluster or homed-vertex node samples at.
    fn root_vertex(&self, mesh: &Mesh, root: u32) -> u32 {
        let clusters = self.clusters;
        if (root as usize) < clusters.cluster_count() {
            mesh.triangles()[clusters.faces_of(root)[0] as usize][0]
        } else {
            let index = self.dirty_starts.partition_point(|&start| start <= root) - 1;
            let cluster = self.dirty[index];
            clusters.home_vertices
                [(clusters.home_offsets[cluster as usize] + (root - self.dirty_starts[index])) as usize]
        }
    }
}

/// Keep flags of an operand's untouched source triangles.
enum Keep<'c> {
    Mask(Vec<bool>),
    /// Per cluster 0 (dropped), 1 (kept) or 2 (has an affected triangle:
    /// look up `dirty_kept`, the sorted kept untouched triangles of such
    /// clusters). Expanded to a mask beside the patch assembly.
    Clustered {
        clusters: &'c ExactClusters,
        state: Vec<u8>,
        dirty_kept: Vec<u32>,
    },
}

impl Keep<'_> {
    fn get(&self, face: u32) -> bool {
        match self {
            Keep::Mask(mask) => mask[face as usize],
            Keep::Clustered {
                clusters,
                state,
                dirty_kept,
            } => match state[clusters.face_cluster[face as usize] as usize] {
                1 => true,
                2 => dirty_kept.binary_search(&face).is_ok(),
                _ => false,
            },
        }
    }

    /// The mask of a clustered result (`None` for `Mask`).
    fn expand(&self) -> Option<Vec<bool>> {
        let Keep::Clustered {
            clusters,
            state,
            dirty_kept,
        } = self
        else {
            return None;
        };
        let keep_face = |cluster: &u32| state[*cluster as usize] == 1;
        #[cfg(not(target_arch = "wasm32"))]
        let mut keep: Vec<bool> = if clusters.face_cluster.len() >= PARALLEL_UNION_MIN_TRIANGLES {
            clusters.face_cluster.par_iter().map(keep_face).collect()
        } else {
            clusters.face_cluster.iter().map(keep_face).collect()
        };
        #[cfg(target_arch = "wasm32")]
        let mut keep: Vec<bool> = clusters.face_cluster.iter().map(keep_face).collect();
        for &face in dirty_kept {
            keep[face as usize] = true;
        }
        Some(keep)
    }

    fn into_mask(self) -> Vec<bool> {
        match self {
            Keep::Mask(mask) => mask,
            clustered => clustered.expand().expect("clustered keep"),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn classify_components_clustered<'c>(
    operand: BooleanOperand,
    mesh: &Mesh,
    operation: BooleanOperation,
    splits: &[SplitTriangle],
    fragment_base: &[u32],
    reverse_kept: bool,
    skip_coplanar: bool,
    prepared: ClusterUnion<'c>,
    vertex_sample: &dyn Fn(u32) -> Sample,
    inside_at: &dyn Fn(&Sample) -> bool,
    coplanar_decision: &dyn Fn(&SplitTriangle, &Fragment) -> Option<bool>,
) -> Classified<'c> {
    let trace = super::surface_trace_enabled();
    let started = trace.then(super::Instant::now);
    let mut marks: Vec<(&str, f64)> = Vec::new();
    let mut mark = |name: &'static str| {
        if let Some(started) = started {
            marks.push((name, started.elapsed().as_secs_f64() * 1_000.0));
        }
    };
    let mut prepared = prepared;
    let clusters = prepared.clusters;
    let cluster_count = clusters.cluster_count();
    let vertex_nodes_end = prepared.vertex_nodes_end;
    let group_count: usize = splits.iter().map(|split| split.groups.len()).sum();
    let node_count = vertex_nodes_end as usize + group_count;
    prepared
        .union
        .parent
        .extend(vertex_nodes_end..node_count as u32);
    let mut union = std::mem::replace(&mut prepared.union, UnionFind { parent: Vec::new() });
    let mut group_base = Vec::with_capacity(splits.len());
    let mut next_group = vertex_nodes_end;
    let mut edge_owner: Vec<(u128, u32)> = Vec::new();
    for split in splits {
        group_base.push(next_group);
        for (index, group) in split.groups.iter().enumerate() {
            let node = next_group + index as u32;
            for &corner in &group.off_corners {
                union.union(node, prepared.node_of(corner));
            }
            for &edge in &group.boundary {
                edge_owner.push((edge_key(edge), node));
            }
        }
        next_group += split.groups.len() as u32;
    }
    mark("group-corners");
    let edge_owner_count = edge_owner.len();
    // Equal entries are identical, so every sorted order is the same, and
    // the components do not depend on the order of the unions (a root is
    // always its component's least node).
    sort_distinct(&mut edge_owner);
    for pair in edge_owner.windows(2) {
        if pair[0].0 == pair[1].0 {
            union.union(pair[0].1, pair[1].1);
        }
    }
    mark("group-union");
    // A component's root is its least node: a cluster, else a homed vertex
    // of a dirty cluster (of an untouched triangle or a group's off-surface
    // corner), else a group. Clusters and vertices sample at a vertex.
    let mut label: Vec<u8> = vec![0; node_count];
    let resolve_root = |label: &mut [u8], root: u32, sample: &dyn Fn() -> Sample| -> bool {
        if label[root as usize] == 0 {
            label[root as usize] = 1 + u8::from(inside_at(&sample()));
        }
        label[root as usize] == 2
    };
    for (split_index, split) in splits.iter().enumerate() {
        for (group_index, group) in split.groups.iter().enumerate() {
            let node = group_base[split_index] + group_index as u32;
            let fragment = &split.fragments[group.sample_fragment as usize];
            let root = union.find(node);
            resolve_root(&mut label, root, &|| match group.off_corners.first() {
                Some(&vertex) => vertex_sample(vertex),
                None => Sample::centroid(split.fragment_defs(fragment)),
            });
        }
    }
    mark("groups");
    let mut state = vec![2_u8; cluster_count];
    let mut kept = 0_usize;
    for cluster in 0..cluster_count as u32 {
        if !prepared.is_clean(cluster) {
            continue;
        }
        let root = union.find(cluster);
        debug_assert!(root < vertex_nodes_end);
        let inside = resolve_root(&mut label, root, &|| {
            vertex_sample(prepared.root_vertex(mesh, root))
        });
        let keep = keep_for_operand(operand, operation, inside);
        state[cluster as usize] = u8::from(keep);
        if keep {
            kept += clusters.faces_of(cluster).len();
        }
    }
    mark("cluster-labels");
    let mut dirty_kept = Vec::new();
    for &(face, node) in &prepared.dirty_faces {
        let root = union.find(node);
        debug_assert!(root < vertex_nodes_end);
        let inside = resolve_root(&mut label, root, &|| {
            vertex_sample(prepared.root_vertex(mesh, root))
        });
        if keep_for_operand(operand, operation, inside) {
            dirty_kept.push(face);
        }
    }
    dirty_kept.sort_unstable();
    kept += dirty_kept.len();
    mark("keep");
    let mut fragments_out = Vec::new();
    for (split_index, split) in splits.iter().enumerate() {
        for (fragment_index, fragment) in split.fragments.iter().enumerate() {
            let global = fragment_base[split_index] + fragment_index as u32;
            if fragment.coplanar_with != u32::MAX {
                if skip_coplanar {
                    continue;
                }
                if let Some(flip) = coplanar_decision(split, fragment) {
                    fragments_out.push((global, flip));
                }
                continue;
            }
            let node = group_base[split_index] + fragment.group;
            let root = union.find(node);
            let inside = resolve_root(&mut label, root, &|| {
                Sample::centroid(split.fragment_defs(fragment))
            });
            if keep_for_operand(operand, operation, inside) {
                fragments_out.push((global, reverse_kept));
            }
        }
    }
    mark("fragments");
    if trace {
        let rays = label.iter().filter(|&&label| label != 0).count();
        let marks: Vec<String> = marks
            .iter()
            .map(|(name, ms)| format!("{name}@{ms:.3}"))
            .collect();
        eprintln!(
            "Surface trace: exact clustered {operand:?} clusters={cluster_count} links={} dirty={} dirty faces={} nodes={node_count} groups={group_count} edges={edge_owner_count} rays={rays} prepare={:.3} {}",
            clusters.links.len(),
            prepared.dirty.len(),
            prepared.dirty_faces.len(),
            prepared.prepare_ms,
            marks.join(" ")
        );
    }
    Classified {
        keep: Keep::Clustered {
            clusters,
            state,
            dirty_kept,
        },
        kept,
        fragments: fragments_out,
    }
}

fn union_untouched(union: &mut UnionFind, mesh: &Mesh, is_affected: &[bool]) {
    #[cfg(not(target_arch = "wasm32"))]
    if mesh.triangle_count() >= PARALLEL_UNION_MIN_TRIANGLES {
        use std::sync::atomic::AtomicU32;
        let parents: Vec<AtomicU32> = union
            .parent
            .par_iter()
            .map(|&p| AtomicU32::new(p))
            .collect();
        mesh.triangles()
            .par_iter()
            .enumerate()
            .for_each(|(face, &[a, b, c])| {
                if !is_affected[face] {
                    super::union_triangle_components(&parents, a, b);
                    super::union_triangle_components(&parents, b, c);
                }
            });
        union.parent = parents.into_par_iter().map(AtomicU32::into_inner).collect();
        return;
    }
    for (face, &[a, b, c]) in mesh.triangles().iter().enumerate() {
        if !is_affected[face] {
            union.union(a, b);
            union.union(b, c);
        }
    }
}

/// Builds the exact plan.
pub(crate) fn exact_surface_plan<'a>(
    request: &ExactSurfaceRequest<'a>,
) -> Result<SurfacePreviewPlan> {
    let trace = super::surface_trace_enabled();
    let started = trace.then(super::Instant::now);
    let mut phases: Vec<(&str, f64)> = Vec::new();
    let mut last = started;
    let mut lap = |name: &'static str| {
        if let Some(previous) = last {
            let now = super::Instant::now();
            phases.push((name, (now - previous).as_secs_f64() * 1_000.0));
            last = Some(now);
        }
    };
    let (a, b) = (request.a, request.b);
    if request.fill_rule_a == FillRule::OrientedSheet {
        sheet_extent::check(a, b)?;
    }
    if request.fill_rule_b == FillRule::OrientedSheet {
        sheet_extent::check(b, a)?;
    }
    let chunks = evaluate_pairs(a, b, request.contact_pairs);
    let records: Vec<&PairRecord> = chunks.iter().flatten().collect();
    lap("pairs");
    let table = VertexTable::build(&records);
    lap("table");

    // Contacts grouped per affected triangle.
    let (faces_a, list_a) = sorted_by_face(&records, |record| record.a);
    let (faces_b, list_b) = sorted_by_face(&records, |record| record.b);
    let groups_a = group_by_face(&faces_a, &list_a);
    let groups_b = group_by_face(&faces_b, &list_b);
    let split_cpu_ns = std::sync::atomic::AtomicU64::new(0);
    let split_all = |operand: BooleanOperand,
                     instance: MeshInstance<'_>,
                     other_instance: MeshInstance<'_>,
                     groups: &[(u32, &[&PairRecord])]|
     -> Result<Vec<SplitTriangle>> {
        let split = |(face, contacts): &(u32, &[&PairRecord])| {
            let started = trace.then(super::Instant::now);
            let result = split_triangle(operand, instance, other_instance, *face, contacts, &table);
            if let Some(started) = started {
                split_cpu_ns.fetch_add(
                    started.elapsed().as_nanos() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
            }
            result
        };
        #[cfg(not(target_arch = "wasm32"))]
        if groups.len() >= PARALLEL_MIN_TRIANGLES {
            return groups.par_iter().map(split).collect();
        }
        groups.iter().map(split).collect()
    };
    let affected_a: Vec<u32> = groups_a.iter().map(|(face, _)| *face).collect();
    let affected_b: Vec<u32> = groups_b.iter().map(|(face, _)| *face).collect();
    // The cluster part of each component union needs only the affected
    // triangles, so it runs beside the split.
    let cluster_union = |instance: MeshInstance<'_>,
                         adjacency: Option<&'a TriangleAdjacency>,
                         other_closed: bool,
                         other_fill: FillRule,
                         affected: &[u32]| {
        adjacency
            .and_then(|adjacency| adjacency.exact_clusters.as_ref())
            .filter(|clusters| {
                other_closed
                    && other_fill == FillRule::EvenOdd
                    && clusters.matches(instance.mesh)
                    && clustered_classification()
            })
            .map(|clusters| ClusterUnion::prepare(clusters, instance.mesh, affected))
    };
    let prepare_unions = || {
        // Generated vertices are rounded once, here, beside the split.
        let round = || -> Vec<[f32; 3]> {
            #[cfg(not(target_arch = "wasm32"))]
            if table.points.len() >= PARALLEL_MIN_PAIRS {
                return table.points.par_iter().map(|point| point.to_f32()).collect();
            }
            table.points.iter().map(|point| point.to_f32()).collect()
        };
        let union_a = || {
            cluster_union(
                a,
                request.adjacency_a,
                request.closed_b,
                request.fill_rule_b,
                &affected_a,
            )
        };
        let union_b = || {
            if request.trim_open_difference {
                None
            } else {
                cluster_union(
                    b,
                    request.adjacency_b,
                    request.closed_a,
                    request.fill_rule_a,
                    &affected_b,
                )
            }
        };
        // The three are independent and each is serial, so they run side by
        // side: the larger operand's union is as long as the split itself.
        #[cfg(not(target_arch = "wasm32"))]
        let (rounded, (union_a, union_b)) = rayon::join(round, || rayon::join(union_a, union_b));
        #[cfg(target_arch = "wasm32")]
        let (rounded, union_a, union_b) = (round(), union_a(), union_b());
        (rounded, union_a, union_b)
    };
    let split_both = || -> Result<(Vec<SplitTriangle>, Vec<SplitTriangle>)> {
        // A and B side by side; A's error, if any, is the one reported.
        #[cfg(not(target_arch = "wasm32"))]
        let (splits_a, splits_b) = rayon::join(
            || split_all(BooleanOperand::A, a, b, &groups_a),
            || split_all(BooleanOperand::B, b, a, &groups_b),
        );
        #[cfg(not(target_arch = "wasm32"))]
        return Ok((splits_a?, splits_b?));
        #[cfg(target_arch = "wasm32")]
        Ok((
            split_all(BooleanOperand::A, a, b, &groups_a)?,
            split_all(BooleanOperand::B, b, a, &groups_b)?,
        ))
    };
    #[cfg(not(target_arch = "wasm32"))]
    let (splits, (rounded_points, union_a, union_b)) = rayon::join(split_both, prepare_unions);
    #[cfg(target_arch = "wasm32")]
    let (splits, (rounded_points, union_a, union_b)) = (split_both(), prepare_unions());
    let (splits_a, splits_b) = splits?;
    lap("split");
    let base = |splits: &[SplitTriangle]| {
        let mut next = 0_u32;
        splits
            .iter()
            .map(|split| {
                let first = next;
                next += split.fragments.len() as u32;
                first
            })
            .collect::<Vec<u32>>()
    };
    let fragment_base_a = base(&splits_a);
    let fragment_base_b = base(&splits_b);

    let reverse_a = request.reverse_a;
    let reverse_b_source = request.reverse_b_source;
    let classify_a = || {
        classify_operand(
            BooleanOperand::A,
            a,
            b,
            request.bvh_b,
            request.fill_rule_b,
            request.closed_b,
            request.operation,
            &affected_a,
            &splits_a,
            &fragment_base_a,
            reverse_a,
            false,
            union_a,
        )
    };
    let classify_b = || {
        if request.trim_open_difference {
            return Classified {
                keep: Keep::Mask(vec![false; b.mesh.triangle_count()]),
                kept: 0,
                fragments: Vec::new(),
            };
        }
        classify_operand(
            BooleanOperand::B,
            b,
            a,
            request.bvh_a,
            request.fill_rule_a,
            request.closed_a,
            request.operation,
            &affected_b,
            &splits_b,
            &fragment_base_b,
            reverse_b_source,
            true,
            union_b,
        )
    };
    #[cfg(not(target_arch = "wasm32"))]
    let (classified_a, classified_b) = rayon::join(classify_a, classify_b);
    #[cfg(target_arch = "wasm32")]
    let (classified_a, classified_b) = (classify_a(), classify_b());
    lap("classify");

    // Assemble the patch: compact generated vertices actually referenced.
    let vertex_offset_b = a.mesh.vertex_count() as u32;
    let source_vertex_count = vertex_offset_b as usize + b.mesh.vertex_count();
    let generated_count = table.points.len();
    let reverse_b = reverse_b_source ^ (request.operation == BooleanOperation::Difference);
    let keep_a = &classified_a.keep;
    let keep_b = &classified_b.keep;
    let kept_a = classified_a.kept;
    let kept_b = classified_b.kept;
    // Only a materialization of the plan reads the certificate: the GPU
    // preview never does, and the host lanes compute it beside their bake.
    // Plans of two closed operands therefore carry the certificate's inputs
    // instead of its value. The adjacency must outlive the request, so a
    // caller without the shared handles gets the value.
    let shared = |adjacency: Option<&TriangleAdjacency>, handle: Option<&Arc<TriangleAdjacency>>| {
        match (adjacency, handle) {
            (None, _) => Some(None),
            (Some(adjacency), Some(handle)) if std::ptr::eq(adjacency, &**handle) => {
                Some(Some(Arc::clone(handle)))
            }
            (Some(_), _) => None,
        }
    };
    let deferred_adjacency = match (
        shared(request.adjacency_a, request.shared_adjacency[0]),
        shared(request.adjacency_b, request.shared_adjacency[1]),
    ) {
        (Some(adjacency_a), Some(adjacency_b)) => Some([adjacency_a, adjacency_b]),
        _ => None,
    };
    let defer_certificate = request.closed_a
        && request.closed_b
        && deferred_adjacency.is_some()
        && certificate_deferral_enabled();
    let channels = super::has_vertex_channels(a.mesh) || super::has_vertex_channels(b.mesh);
    #[allow(clippy::type_complexity)]
    let assemble = || -> Result<(
        Vec<[f32; 3]>,
        Vec<[u32; 3]>,
        Vec<TriangleProvenance>,
        Vec<super::VertexChannels>,
        bool,
    )> {
        let assemble_started = trace.then(super::Instant::now);
        let mut crossing_base_a = Vec::with_capacity(splits_a.len());
        let mut crossing_base_b = Vec::with_capacity(splits_b.len());
        let mut crossing_points: Vec<Point> = Vec::new();
        for (bases, splits) in [
            (&mut crossing_base_a, &splits_a),
            (&mut crossing_base_b, &splits_b),
        ] {
            for split in splits.iter() {
                bases.push(crossing_points.len() as u32);
                crossing_points.extend(split.crossings.iter().map(|(_, point)| *point));
            }
        }
        let mut remap: Vec<u32> = vec![u32::MAX; generated_count + crossing_points.len()];
        let mut patch_vertices: Vec<[f32; 3]> = Vec::new();
        // With vertex channels: the operand, source triangle and point of
        // every patch vertex, in patch order (the first fragment that emits
        // it owns its channels; A's fragments are emitted first).
        let mut patch_origins: Vec<(BooleanOperand, u32, usize)> = Vec::new();
        let mut patch_triangles =
            Vec::with_capacity(classified_a.fragments.len() + classified_b.fragments.len());
        let mut patch_provenance = Vec::with_capacity(patch_triangles.capacity());
        let fragment_lookup = |base: &[u32], global: u32| -> (usize, usize) {
            let split = base.partition_point(|&first| first <= global) - 1;
            (split, (global - base[split]) as usize)
        };
        let mut emit = |operand: BooleanOperand,
                        splits: &[SplitTriangle],
                        base: &[u32],
                        crossing_base: &[u32],
                        kept: &[(u32, bool)],
                        mesh: &Mesh|
         -> Result<()> {
            for &(global, flip) in kept {
                let (split_index, fragment_index) = fragment_lookup(base, global);
                let fragment = &splits[split_index].fragments[fragment_index];
                let mut indices = [0_u32; 3];
                for (slot, &vertex) in indices.iter_mut().zip(&fragment.vertices) {
                    *slot = match vertex {
                        VertexRef::SourceA(v) => v,
                        VertexRef::SourceB(w) => vertex_offset_b + w,
                        VertexRef::Generated(_) | VertexRef::Crossing(_) => {
                            let index = match vertex {
                                VertexRef::Generated(g) => g as usize,
                                VertexRef::Crossing(c) => {
                                    generated_count
                                        + crossing_base[split_index] as usize
                                        + c as usize
                                }
                                _ => unreachable!(),
                            };
                            if remap[index] == u32::MAX {
                                remap[index] = patch_vertices.len() as u32;
                                patch_vertices.push(if index < generated_count {
                                    rounded_points[index]
                                } else {
                                    crossing_points[index - generated_count].to_f32()
                                });
                                if channels {
                                    patch_origins.push((
                                        operand,
                                        fragment.source_triangle,
                                        index,
                                    ));
                                }
                            }
                            u32::try_from(source_vertex_count)
                                .ok()
                                .and_then(|count| count.checked_add(remap[index]))
                                .ok_or_else(|| {
                                    Error::InvalidOutput(
                                        "exact Surface exceeds u32 vertices".into(),
                                    )
                                })?
                        }
                    };
                }
                if flip {
                    indices.swap(1, 2);
                }
                patch_triangles.push(indices);
                patch_provenance.push(provenance(operand, mesh, fragment.source_triangle));
            }
            Ok(())
        };
        emit(
            BooleanOperand::A,
            &splits_a,
            &fragment_base_a,
            &crossing_base_a,
            &classified_a.fragments,
            a.mesh,
        )?;
        emit(
            BooleanOperand::B,
            &splits_b,
            &fragment_base_b,
            &crossing_base_b,
            &classified_b.fragments,
            b.mesh,
        )?;
        let patch_channels = if channels {
            let point = |index: usize| {
                if index < generated_count {
                    &table.points[index]
                } else {
                    &crossing_points[index - generated_count]
                }
            };
            let transforms = [a, b].map(super::ChannelTransform::of);
            let interpolate = |&(operand, face, index): &(BooleanOperand, u32, usize)| {
                let (instance, transform) = match operand {
                    BooleanOperand::A => (a, transforms[0]),
                    BooleanOperand::B => (b, transforms[1]),
                };
                exact_interpolated_channels(instance, face, point(index), transform)
            };
            let interpolated: Vec<super::VertexChannels>;
            #[cfg(not(target_arch = "wasm32"))]
            {
                interpolated = if patch_origins.len() >= PARALLEL_MIN_TRIANGLES {
                    patch_origins.par_iter().map(interpolate).collect()
                } else {
                    patch_origins.iter().map(interpolate).collect()
                };
            }
            #[cfg(target_arch = "wasm32")]
            {
                interpolated = patch_origins.iter().map(interpolate).collect();
            }
            interpolated
        } else {
            Vec::new()
        };
        rounded_patch::retriangulate(
            a, b, &patch_vertices, &mut patch_triangles, &mut patch_provenance,
            &patch_channels, [kept_a > 0, kept_b > 0],
        )?;
        // A deferred certificate is computed from the finished plan when a
        // materialization first reads it; the GPU preview never does.
        let certified_local_topology = !defer_certificate
            && request.closed_a
            && request.closed_b
            && !patch_has_slivers(a, b, &patch_vertices, &patch_triangles)
            && local_topology_is_closed(
                a.mesh,
                b.mesh,
                &|face| keep_a.get(face),
                &|face| keep_b.get(face),
                reverse_a,
                reverse_b,
                &affected_a,
                &affected_b,
                [request.adjacency_a, request.adjacency_b],
                &patch_triangles,
            );
        if let Some(started) = assemble_started {
            eprintln!(
                "Surface trace: exact plan patch and certificate {:.3} ms (deferred={defer_certificate})",
                started.elapsed().as_secs_f64() * 1_000.0
            );
        }
        Ok((
            patch_vertices,
            patch_triangles,
            patch_provenance,
            patch_channels,
            certified_local_topology,
        ))
    };
    // Beside the patch: the GPU preview's packed source selection, or the
    // host materializer's referenced source vertices (both read only the
    // keep masks).
    let prepare_references = !request.prepare_gpu_selection
        && a.mesh.triangle_count() + b.mesh.triangle_count() >= PREPARE_REFERENCES_MIN_TRIANGLES;
    let beside = || {
        let beside_started = trace.then(super::Instant::now);
        let take = |mesh: &Mesh| request.reuse.and_then(|slot| slot.take(mesh));
        let (reuse_a, reuse_b) = match request.reuse {
            Some(_) => (
                reuse_selection(keep_a, a.mesh, take(a.mesh), prepare_references),
                reuse_selection(keep_b, b.mesh, take(b.mesh), prepare_references),
            ),
            None => (None, None),
        };
        let expanded_a = match &reuse_a {
            Some(entry) => Some(entry.mask.clone()),
            None => keep_a.expand(),
        };
        let expanded_b = match &reuse_b {
            Some(entry) => Some(entry.mask.clone()),
            None => keep_b.expand(),
        };
        let mask_a: &[bool] = match (&expanded_a, keep_a) {
            (Some(mask), _) | (None, Keep::Mask(mask)) => mask,
            (None, Keep::Clustered { .. }) => unreachable!("expanded"),
        };
        let mask_b: &[bool] = match (&expanded_b, keep_b) {
            (Some(mask), _) | (None, Keep::Mask(mask)) => mask,
            (None, Keep::Clustered { .. }) => unreachable!("expanded"),
        };
        let (words, prefix, references) = if request.prepare_gpu_selection {
            let (words, prefix, _) = packed_preview_selection(mask_a, mask_b);
            (words, prefix, Vec::new())
        } else if prepare_references {
            fn reused(entry: &Option<OperandReuse>) -> Option<&[bool]> {
                entry
                    .as_ref()
                    .filter(|entry| !entry.referenced.is_empty())
                    .map(|entry| entry.referenced.as_slice())
            }
            let references = match (reused(&reuse_a), reused(&reuse_b)) {
                (None, None) => materialized_source_references(a.mesh, mask_a, b.mesh, mask_b),
                (referenced_a, referenced_b) => {
                    let mut references =
                        Vec::with_capacity(a.mesh.vertex_count() + b.mesh.vertex_count());
                    for (mesh, mask, referenced) in
                        [(a.mesh, mask_a, referenced_a), (b.mesh, mask_b, referenced_b)]
                    {
                        let start = references.len();
                        match referenced {
                            Some(referenced) => references.extend_from_slice(referenced),
                            None => {
                                references.resize(start + mesh.vertex_count(), false);
                                super::mark_selected_vertices(
                                    mesh,
                                    mask,
                                    0,
                                    &mut references[start..],
                                );
                            }
                        }
                    }
                    references
                }
            };
            (Vec::new(), Vec::new(), references)
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        if let Some(slot) = request.reuse {
            for entry in [reuse_a, reuse_b].into_iter().flatten() {
                slot.put(entry);
            }
        }
        if let Some(started) = beside_started {
            eprintln!(
                "Surface trace: exact plan beside {:.3} ms",
                started.elapsed().as_secs_f64() * 1_000.0
            );
        }
        (expanded_a, expanded_b, words, prefix, references)
    };
    #[cfg(not(target_arch = "wasm32"))]
    let (assembled, beside) = rayon::join(assemble, beside);
    #[cfg(target_arch = "wasm32")]
    let (assembled, beside) = (assemble(), beside());
    let (patch_vertices, patch_triangles, patch_provenance, patch_channels, certified_local_topology) =
        assembled?;
    let (expanded_a, expanded_b, packed_selection_words, packed_selection_prefix, mut materialized_source_references) =
        beside;
    let keep_a = expanded_a.unwrap_or_else(|| classified_a.keep.into_mask());
    let keep_b = expanded_b.unwrap_or_else(|| classified_b.keep.into_mask());
    if !materialized_source_references.is_empty() {
        for triangle in &patch_triangles {
            for &vertex in triangle {
                if (vertex as usize) < source_vertex_count {
                    materialized_source_references[vertex as usize] = true;
                }
            }
        }
    }
    let triangle_count = kept_a + kept_b + patch_triangles.len();
    lap("assemble");
    if let Some(started) = started {
        let phases: Vec<String> = phases
            .iter()
            .map(|(name, ms)| format!("{name}={ms:.3}"))
            .collect();
        eprintln!(
            "Surface trace: exact plan phases ms {} (split cpu={:.3})",
            phases.join(" "),
            split_cpu_ns.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1.0e-6
        );
        let (explicit, indirect, exact) = stats::take();
        eprintln!(
            "Surface trace: exact plan pairs={} contacts={} affected A={} B={} generated={} patch={} certified={} {:.3} ms (filter misses explicit={explicit} indirect={indirect}, exact={exact})",
            request.contact_pairs.len(),
            records.len(),
            affected_a.len(),
            affected_b.len(),
            generated_count,
            patch_triangles.len(),
            certified_local_topology,
            started.elapsed().as_secs_f64() * 1_000.0,
        );
    }
    let deferred_certificate = deferred_adjacency
        .filter(|_| defer_certificate)
        .map(|adjacency| {
            Arc::new(DeferredCertificate {
                transforms: [a.transform, b.transform],
                adjacency,
                value: OnceLock::new(),
            })
        });
    Ok(SurfacePreviewPlan {
        keep_a,
        keep_b,
        packed_selection_words,
        packed_selection_prefix,
        materialized_source_references,
        materialized_source_draft: None,
        kept_a,
        kept_b,
        affected_a,
        affected_b,
        reverse_a,
        reverse_b,
        patch_vertices,
        patch_triangles,
        patch_provenance,
        patch_channels,
        triangle_count,
        certified_local_topology,
        deferred_certificate,
    })
}

/// The channels of a generated vertex of `instance`'s source triangle
/// `face`: each channel's exact barycentric interpolation at the exact
/// point, rounded once to f32 per component
/// ([`crate::exact::implicit::interpolate_on_triangle`]), then the source
/// channel transform of the operand, as for its source vertices. Exact and
/// free of absolute tolerances, so every lane (they share the plan) and every
/// model scale computes it the same way.
fn exact_interpolated_channels(
    instance: MeshInstance<'_>,
    face: u32,
    point: &Point,
    transform: super::ChannelTransform,
) -> super::VertexChannels {
    use crate::exact::implicit::interpolate_on_triangle;
    let mesh = instance.mesh;
    let triangle = mesh.triangles()[face as usize];
    let world = triangle.map(|vertex| world_vertex(instance, vertex));
    // The face was split, so it is not degenerate in world space.
    let axis = dominant_axis(world).map_or(2, |(axis, _)| axis);
    let attributes = mesh.attributes();
    fn corners<const N: usize>(values: &[[f32; N]], triangle: [u32; 3]) -> [[f32; N]; 3] {
        triangle.map(|vertex| values[vertex as usize])
    }
    super::transform_channels(
        super::VertexChannels {
            normal: attributes.normals.as_ref().map(|values| {
                interpolate_on_triangle(point, world, axis, corners(values, triangle))
            }),
            tangent: attributes.tangents.as_ref().map(|values| {
                interpolate_on_triangle(point, world, axis, corners(values, triangle))
            }),
            tex_coord_0: attributes.tex_coords_0.as_ref().map(|values| {
                interpolate_on_triangle(point, world, axis, corners(values, triangle))
            }),
            color_0: attributes.colors_0.as_ref().map(|values| {
                interpolate_on_triangle(point, world, axis, corners(values, triangle))
            }),
        },
        transform,
    )
}

/// Whether exact plans defer their certificate (native A/B switch:
/// `CRATER_EXACT_DEFER_CERTIFICATE=0` computes it in the plan, as
/// before; both give the same value).
#[cfg(not(target_arch = "wasm32"))]
fn certificate_deferral_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !crate::screen_env::var("CRATER_EXACT_DEFER_CERTIFICATE")
            .is_some_and(|value| matches!(value.as_str(), "0" | "false" | "off"))
    })
}

#[cfg(target_arch = "wasm32")]
const fn certificate_deferral_enabled() -> bool {
    true
}

/// The certificate of an exact plan, computed when a materialization first
/// reads it from the same inputs as the eager certificate (the plan's patch,
/// keep masks, affected lists and windings, the operands' world positions
/// and adjacency).
///
/// Its value is `Some(k)` when every directed edge of the output is matched
/// by exactly one reverse edge, with `k` the number of patch triangles that
/// fail the audit's relative-area test (on the output's own coordinates),
/// and `None` otherwise. `Some(0)` is the eager certificate's `true`. A
/// patch with slivers (`k > 0`) still has the certified edges, so its report
/// is the certified one with `k` degenerate triangles instead of a full
/// audit of the whole output.
pub(crate) struct DeferredCertificate {
    transforms: [glam::Mat4; 2],
    adjacency: [Option<Arc<TriangleAdjacency>>; 2],
    value: OnceLock<Option<usize>>,
}

impl DeferredCertificate {
    /// The certificate; `mesh_a` and `mesh_b` are the plan's operands.
    pub(crate) fn certified(
        &self,
        mesh_a: &Mesh,
        mesh_b: &Mesh,
        plan: &SurfacePreviewPlan,
    ) -> Option<usize> {
        *self.value.get_or_init(|| {
            let a = MeshInstance {
                mesh: mesh_a,
                transform: self.transforms[0],
            };
            let b = MeshInstance {
                mesh: mesh_b,
                transform: self.transforms[1],
            };
            local_topology_is_closed(
                mesh_a,
                mesh_b,
                &|face| plan.keep_a[face as usize],
                &|face| plan.keep_b[face as usize],
                plan.reverse_a,
                plan.reverse_b,
                &plan.affected_a,
                &plan.affected_b,
                [self.adjacency[0].as_deref(), self.adjacency[1].as_deref()],
                &plan.patch_triangles,
            )
            .then(|| patch_slivers(a, b, &plan.patch_vertices, &plan.patch_triangles))
        })
    }
}

/// The number of patch triangles that fail the output audit's
/// relative-area test, on the output's coordinates (source vertices are
/// `world_vertex` rounded to f32, as the materializer emits them).
fn patch_slivers(
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
    patch_vertices: &[[f32; 3]],
    patch_triangles: &[[u32; 3]],
) -> usize {
    let vertex_offset_b = a.mesh.vertex_count();
    let source_vertex_count = vertex_offset_b + b.mesh.vertex_count();
    let patch_position = |vertex: u32| -> [f32; 3] {
        let vertex = vertex as usize;
        if vertex < vertex_offset_b {
            world_vertex(a, vertex as u32).map(|value| value as f32)
        } else if vertex < source_vertex_count {
            world_vertex(b, (vertex - vertex_offset_b) as u32).map(|value| value as f32)
        } else {
            patch_vertices[vertex - source_vertex_count]
        }
    };
    let is_sliver = |triangle: &[u32; 3]| {
        crate::topology::triangle_is_degenerate_coordinates(triangle.map(patch_position))
    };
    #[cfg(not(target_arch = "wasm32"))]
    if patch_triangles.len() >= PARALLEL_MIN_PAIRS {
        return patch_triangles.par_iter().filter(|triangle| is_sliver(triangle)).count();
    }
    patch_triangles.iter().filter(|triangle| is_sliver(triangle)).count()
}

/// Whether rounding the exact patch created a small-relative-area facet.
/// The certificate stands in for the full output audit, which counts such
/// facets, so a plan with one is left to the audit.
fn patch_has_slivers(
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
    patch_vertices: &[[f32; 3]],
    patch_triangles: &[[u32; 3]],
) -> bool {
    let vertex_offset_b = a.mesh.vertex_count();
    let source_vertex_count = vertex_offset_b + b.mesh.vertex_count();
    let patch_position = |vertex: u32| -> [f32; 3] {
        let vertex = vertex as usize;
        if vertex < vertex_offset_b {
            world_vertex(a, vertex as u32).map(|value| value as f32)
        } else if vertex < source_vertex_count {
            world_vertex(b, (vertex - vertex_offset_b) as u32).map(|value| value as f32)
        } else {
            patch_vertices[vertex - source_vertex_count]
        }
    };
    let is_sliver = |triangle: &[u32; 3]| {
        crate::topology::triangle_is_degenerate_coordinates(triangle.map(patch_position))
    };
    #[cfg(not(target_arch = "wasm32"))]
    if patch_triangles.len() >= PARALLEL_MIN_PAIRS {
        return patch_triangles.par_iter().any(is_sliver);
    }
    patch_triangles.iter().any(is_sliver)
}

/// Certifies that the plan's output is closed and consistently oriented,
/// given closed, consistently oriented inputs: every directed edge of the
/// patch and of the kept source triangles adjacent to an affected triangle
/// must be matched by exactly one reverse edge. Edges between two kept
/// untouched triangles of one operand are input edges and already matched.
#[allow(clippy::too_many_arguments)]
fn local_topology_is_closed(
    mesh_a: &Mesh,
    mesh_b: &Mesh,
    keep_a: &(dyn Fn(u32) -> bool + Sync),
    keep_b: &(dyn Fn(u32) -> bool + Sync),
    reverse_a: bool,
    reverse_b: bool,
    affected_a: &[u32],
    affected_b: &[u32],
    adjacency: [Option<&TriangleAdjacency>; 2],
    patch: &[[u32; 3]],
) -> bool {
    let offset_b = mesh_a.vertex_count() as u32;
    let mut edges: Vec<(u32, u32)> = Vec::with_capacity(patch.len() * 3 + 64);
    for triangle in patch {
        for corner in 0..3 {
            edges.push((triangle[corner], triangle[(corner + 1) % 3]));
        }
    }
    // Kept untouched source triangles that share a vertex with an affected
    // triangle contribute the edges they own towards the seam.
    for (mesh, keep, reverse, affected, offset, adjacency) in [
        (mesh_a, keep_a, reverse_a, affected_a, 0_u32, adjacency[0]),
        (
            mesh_b,
            keep_b,
            reverse_b,
            affected_b,
            offset_b,
            adjacency[1],
        ),
    ] {
        if affected.is_empty() {
            continue;
        }
        if let Some(adjacency) = adjacency.filter(|adjacency| {
            adjacency.complete && adjacency.neighbors.len() == mesh.triangle_count()
        }) {
            // Edges between two untouched triangles of one closed operand
            // are matched input edges (both sides share one region, hence
            // one keep decision); only the kept untouched triangles across
            // an affected triangle's edges face the patch.
            // `affected` is sorted (faces in ascending order).
            debug_assert!(affected.windows(2).all(|pair| pair[0] < pair[1]));
            let is_affected = |face: u32| affected.binary_search(&face).is_ok();
            for &face in affected {
                let triangle = mesh.triangles()[face as usize];
                for (edge, &neighbor) in adjacency.neighbors[face as usize].iter().enumerate() {
                    if !keep(neighbor) || is_affected(neighbor) {
                        continue;
                    }
                    let (u, v) = (triangle[edge], triangle[(edge + 1) % 3]);
                    let mut other = mesh.triangles()[neighbor as usize];
                    if reverse {
                        other.swap(1, 2);
                    }
                    let Some(corner) = (0..3).find(|&corner| {
                        let (p, q) = (other[corner], other[(corner + 1) % 3]);
                        (p == u && q == v) || (p == v && q == u)
                    }) else {
                        return false;
                    };
                    edges.push((other[corner] + offset, other[(corner + 1) % 3] + offset));
                }
            }
            continue;
        }
        let mut seam = vec![false; mesh.vertex_count()];
        for &face in affected {
            for vertex in mesh.triangles()[face as usize] {
                seam[vertex as usize] = true;
            }
        }
        let is_seam = |vertex: u32| seam[vertex as usize];
        let collect = |first: usize, triangles: &[[u32; 3]], out: &mut Vec<(u32, u32)>| {
            for (index, triangle) in triangles.iter().enumerate() {
                if !keep((first + index) as u32) {
                    continue;
                }
                let mut triangle = *triangle;
                if reverse {
                    triangle.swap(1, 2);
                }
                for corner in 0..3 {
                    let (u, v) = (triangle[corner], triangle[(corner + 1) % 3]);
                    if is_seam(u) && is_seam(v) {
                        out.push((u + offset, v + offset));
                    }
                }
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        if mesh.triangle_count() >= PARALLEL_UNION_MIN_TRIANGLES {
            const CHUNK: usize = 4_096;
            let chunks: Vec<Vec<(u32, u32)>> = mesh
                .triangles()
                .par_chunks(CHUNK)
                .enumerate()
                .map(|(chunk, triangles)| {
                    let mut out = Vec::new();
                    collect(chunk * CHUNK, triangles, &mut out);
                    out
                })
                .collect();
            edges.extend(chunks.into_iter().flatten());
            continue;
        }
        collect(0, mesh.triangles(), &mut edges);
    }
    // Each directed edge exactly once, and its reverse exactly once: the
    // sorted directed edges have no repeat and equal the sorted reversed
    // edges (a bijection between edges and reversed edges).
    let mut forward: Vec<u64> = edges
        .iter()
        .map(|&(u, v)| (u64::from(u) << 32) | u64::from(v))
        .collect();
    let mut reverse: Vec<u64> = edges
        .iter()
        .map(|&(u, v)| (u64::from(v) << 32) | u64::from(u))
        .collect();
    drop(edges);
    #[cfg(not(target_arch = "wasm32"))]
    if forward.len() >= PARALLEL_MIN_PAIRS {
        rayon::join(|| forward.sort_unstable(), || reverse.sort_unstable());
    } else {
        forward.sort_unstable();
        reverse.sort_unstable();
    }
    #[cfg(target_arch = "wasm32")]
    {
        forward.sort_unstable();
        reverse.sort_unstable();
    }
    forward.windows(2).all(|pair| pair[0] != pair[1]) && forward == reverse
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::{cube, uv_sphere};
    use crate::{Backend, BooleanRequest, Engine};
    use glam::{Mat4, Quat, Vec3};

    /// Exact check that an output mesh does not self-intersect: two facets
    /// may only meet in the vertices they share (and the edge between two
    /// shared vertices). Duplicate vertex positions count as intersections.
    fn exact_self_intersections(mesh: &Mesh) -> usize {
        let vertices = mesh.vertices();
        let tris: Vec<Option<Tri>> = mesh
            .triangles()
            .iter()
            .enumerate()
            .map(|(face, &v)| {
                let p = v.map(|index| vertices[index as usize].map(f64::from));
                let (axis, sign) = dominant_axis(p)?;
                Some(Tri {
                    p,
                    v,
                    face: face as u32,
                    axis: axis as u8,
                    axis_sign: sign as i8,
                })
            })
            .collect();
        let mut bad = 0;
        for i in 0..tris.len() {
            let Some(left) = &tris[i] else {
                bad += 1;
                continue;
            };
            for right in tris[i + 1..].iter().flatten() {
                let Some(contact) = intersect(left, right) else {
                    continue;
                };
                let shared = |vertex: u32| left.v.contains(&vertex) && right.v.contains(&vertex);
                let allowed = contact.points.iter().all(|point| match point.key.kind {
                    KeyKind::VertexA => shared(point.key.a0),
                    KeyKind::VertexB => shared(point.key.b0),
                    _ => false,
                }) && contact.aliases.iter().all(|&(b, a)| a == b);
                if !allowed {
                    if bad < 6 {
                        let position = |t: &Tri| t.v.map(|v| vertices[v as usize]);
                        eprintln!(
                            "intersecting {:?} {:?} / {:?} {:?}: {:?}",
                            left.v,
                            position(left),
                            right.v,
                            position(right),
                            contact
                                .points
                                .iter()
                                .map(|p| (p.key, p.point.approx()))
                                .collect::<Vec<_>>()
                        );
                    }
                    bad += 1;
                }
            }
        }
        bad
    }

    fn boolean(a: MeshInstance<'_>, b: MeshInstance<'_>, operation: BooleanOperation) -> Mesh {
        Engine::default()
            .boolean_instances(
                a,
                b,
                BooleanRequest {
                    operation,
                    backend: Backend::Cpu,
                    ..BooleanRequest::default()
                },
            )
            .unwrap()
            .mesh
    }

    fn boundary_edges(mesh: &Mesh) -> Vec<([f32; 3], [f32; 3], i32)> {
        let mut edges: std::collections::BTreeMap<(u32, u32), i32> = Default::default();
        for t in mesh.triangles() {
            for k in 0..3 {
                let (u, v) = (t[k], t[(k + 1) % 3]);
                *edges.entry((u.min(v), u.max(v))).or_default() += if u < v { 1 } else { -1 };
            }
        }
        let vertices = mesh.vertices();
        edges
            .into_iter()
            .filter(|&(_, balance)| balance != 0)
            .map(|((u, v), balance)| (vertices[u as usize], vertices[v as usize], balance))
            .collect()
    }

    #[test]
    fn outputs_have_no_exact_self_intersections() {
        let unit = cube(1.0).unwrap();
        let sphere = uv_sphere(0.6, 16, 8).unwrap();
        let cases: Vec<(&Mesh, &Mesh, Mat4)> = vec![
            (
                &unit,
                &unit,
                Mat4::from_translation(Vec3::new(0.5, 0.0, 0.0)),
            ),
            (
                &unit,
                &unit,
                Mat4::from_translation(Vec3::new(0.5, 0.25, 0.125)),
            ),
            (
                &unit,
                &unit,
                Mat4::from_translation(Vec3::new(1.0, 0.5, 0.0)),
            ),
            (&unit, &unit, Mat4::IDENTITY),
            (
                &unit,
                &unit,
                Mat4::from_rotation_translation(
                    Quat::from_rotation_z(0.3),
                    Vec3::new(0.25, 0.125, 0.0),
                ),
            ),
        ];
        // Exactly representable constructions: the rounded output is the
        // exact arrangement, so it must not self-intersect at all.
        for (index, (a, b, transform)) in cases.into_iter().enumerate() {
            for operation in [
                BooleanOperation::Union,
                BooleanOperation::Intersection,
                BooleanOperation::Difference,
            ] {
                let mesh = boolean(
                    MeshInstance::new(a),
                    MeshInstance::with_transform(b, transform),
                    operation,
                );
                let bad = exact_self_intersections(&mesh);
                assert_eq!(
                    bad, 0,
                    "case {index} {operation:?}: {bad} intersecting pairs"
                );
                assert!(
                    boundary_edges(&mesh).is_empty(),
                    "case {index} {operation:?}"
                );
            }
        }
        // General positions: constructed vertices are rounded once, so two
        // distinct exact vertices may share an f32 position (the documented
        // guarantee); the output must still be combinatorially closed and
        // consistently oriented.
        let curved: Vec<(&Mesh, &Mesh, Mat4)> = vec![
            (
                &unit,
                &sphere,
                Mat4::from_translation(Vec3::new(0.5, 0.0, 0.0)),
            ),
            (&sphere, &sphere, Mat4::from_rotation_y(0.2)),
            (
                &sphere,
                &unit,
                Mat4::from_rotation_translation(Quat::from_rotation_x(0.7), Vec3::splat(0.3)),
            ),
        ];
        for (index, (a, b, transform)) in curved.into_iter().enumerate() {
            for operation in [
                BooleanOperation::Union,
                BooleanOperation::Intersection,
                BooleanOperation::Difference,
            ] {
                let mesh = boolean(
                    MeshInstance::new(a),
                    MeshInstance::with_transform(b, transform),
                    operation,
                );
                let open = boundary_edges(&mesh);
                assert!(
                    open.is_empty(),
                    "curved case {index} {operation:?}: {open:?}"
                );
            }
        }
    }

    /// Exact plan of `a op b` with the given prepared adjacencies.
    fn plan_with(
        a: MeshInstance<'_>,
        b: MeshInstance<'_>,
        operation: BooleanOperation,
        adjacency: [&TriangleAdjacency; 2],
    ) -> SurfacePreviewPlan {
        plan_with_shared(a, b, operation, adjacency, [None, None])
    }

    /// `plan_with`, with the adjacencies' shared handles (a GPU-preview plan
    /// with both handles defers its certificate).
    fn plan_with_shared(
        a: MeshInstance<'_>,
        b: MeshInstance<'_>,
        operation: BooleanOperation,
        adjacency: [&TriangleAdjacency; 2],
        shared_adjacency: [Option<&Arc<TriangleAdjacency>>; 2],
    ) -> SurfacePreviewPlan {
        let bvh_a = Bvh::build(a.mesh);
        let bvh_b = Bvh::build(b.mesh);
        let mut pairs = super::super::overlapping_triangle_pairs(a, b, &bvh_a, &bvh_b);
        pairs.sort_unstable();
        exact_surface_plan(&ExactSurfaceRequest {
            a,
            b,
            bvh_a: &bvh_a,
            bvh_b: &bvh_b,
            operation,
            fill_rule_a: FillRule::EvenOdd,
            fill_rule_b: FillRule::EvenOdd,
            contact_pairs: &pairs,
            closed_a: true,
            closed_b: true,
            reverse_a: false,
            reverse_b_source: false,
            trim_open_difference: false,
            prepare_gpu_selection: true,
            adjacency_a: Some(adjacency[0]),
            adjacency_b: Some(adjacency[1]),
            shared_adjacency,
            reuse: None,
        })
        .unwrap()
    }

    fn merged(meshes: &[(&Mesh, Mat4)]) -> Mesh {
        let mut vertices = Vec::new();
        let mut triangles = Vec::new();
        for (mesh, transform) in meshes {
            let offset = vertices.len() as u32;
            vertices.extend(
                mesh.vertices()
                    .iter()
                    .map(|&v| transform.transform_point3(Vec3::from(v)).to_array()),
            );
            triangles.extend(mesh.triangles().iter().map(|t| t.map(|v| v + offset)));
        }
        Mesh::new(vertices, triangles).unwrap()
    }

    /// The cluster-graph classification must return the plain vertex
    /// union's plan bit for bit: same keep masks, kept counts, patch and
    /// certificate. Clusters are forced on small meshes with several chunk
    /// sizes (8 makes most clusters dirty, 4096 makes one cluster per part).
    #[test]
    fn cluster_graph_classification_equals_the_vertex_union() {
        let sphere = uv_sphere(1.0, 48, 32).unwrap();
        let small_sphere = uv_sphere(0.35, 24, 16).unwrap();
        let tool = uv_sphere(0.6, 32, 20).unwrap();
        let unit = cube(1.0).unwrap();
        // Two disjoint parts plus a part enclosed by the first.
        let body = merged(&[
            (&sphere, Mat4::IDENTITY),
            (&small_sphere, Mat4::IDENTITY),
            (&sphere, Mat4::from_translation(Vec3::new(3.0, 0.0, 0.0))),
        ]);
        let plain = |mesh: &Mesh| TriangleAdjacency::build(mesh).unwrap();
        let clustered = |mesh: &Mesh, chunk: usize| {
            let mut adjacency = TriangleAdjacency::build(mesh).unwrap();
            adjacency.exact_clusters = Some(ExactClusters::build_with(mesh, 0, chunk).unwrap());
            adjacency
        };
        let cases: Vec<(&Mesh, &Mesh, Vec<Mat4>)> = vec![
            (
                &body,
                &tool,
                vec![
                    Mat4::from_translation(Vec3::new(0.8, 0.1, 0.05)),
                    Mat4::from_rotation_translation(
                        Quat::from_rotation_y(0.4),
                        Vec3::new(2.3, -0.2, 0.3),
                    ),
                    // Cuts the enclosed part only.
                    Mat4::from_translation(Vec3::new(0.3, 0.0, 0.0)),
                    // Clear of everything (no contact).
                    Mat4::from_translation(Vec3::new(1.5, 2.0, 0.0)),
                    // Inside the first sphere, around the enclosed part.
                    Mat4::from_scale(Vec3::splat(1.2)),
                ],
            ),
            (
                &unit,
                &unit,
                vec![
                    // Coplanar faces, shared edges and vertices.
                    Mat4::from_translation(Vec3::new(0.5, 0.0, 0.0)),
                    Mat4::from_translation(Vec3::new(0.5, 0.5, 0.0)),
                    Mat4::from_rotation_translation(
                        Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
                        Vec3::new(0.25, 0.5, 0.5),
                    ),
                ],
            ),
            (
                &tool,
                &unit,
                vec![
                    Mat4::from_translation(Vec3::new(0.3, 0.0, 0.0)),
                    Mat4::from_scale_rotation_translation(
                        Vec3::splat(0.7),
                        Quat::from_rotation_x(0.3),
                        Vec3::new(0.0, 0.5, 0.0),
                    ),
                ],
            ),
        ];
        let mut compared = 0;
        for (mesh_a, mesh_b, poses) in &cases {
            let plain_a = plain(mesh_a);
            let plain_b = plain(mesh_b);
            for chunk in [8, 64, 4_096] {
                let clustered_a = clustered(mesh_a, chunk);
                let clustered_b = clustered(mesh_b, chunk);
                for pose in poses {
                    for operation in [
                        BooleanOperation::Union,
                        BooleanOperation::Intersection,
                        BooleanOperation::Difference,
                    ] {
                        let a = MeshInstance::new(mesh_a);
                        let b = MeshInstance::with_transform(mesh_b, *pose);
                        let expected = plan_with(a, b, operation, [&plain_a, &plain_b]);
                        let actual = plan_with(a, b, operation, [&clustered_a, &clustered_b]);
                        let what = format!("chunk {chunk} pose {pose:?} {operation:?}");
                        assert_eq!(actual.keep_a, expected.keep_a, "{what}");
                        assert_eq!(actual.keep_b, expected.keep_b, "{what}");
                        assert_eq!(actual.kept_a, expected.kept_a, "{what}");
                        assert_eq!(actual.kept_b, expected.kept_b, "{what}");
                        assert_eq!(actual.patch_vertices, expected.patch_vertices, "{what}");
                        assert_eq!(actual.patch_triangles, expected.patch_triangles, "{what}");
                        assert_eq!(actual.patch_provenance, expected.patch_provenance, "{what}");
                        assert_eq!(actual.triangle_count, expected.triangle_count, "{what}");
                        assert_eq!(
                            actual.certified_local_topology, expected.certified_local_topology,
                            "{what}"
                        );
                        assert_eq!(
                            actual.packed_selection_words, expected.packed_selection_words,
                            "{what}"
                        );
                        compared += 1;
                    }
                }
            }
        }
        assert_eq!(compared, 3 * 3 * (5 + 3 + 2));
    }

    /// A plan whose operands' adjacencies are shared defers its certificate. The deferred value, computed from the finished plan, must
    /// equal the eager certificate of the same plan in every case, certified
    /// or not, with the plain and the clustered adjacency; everything else in
    /// the plan is unchanged.
    #[test]
    fn deferred_certificate_equals_the_eager_certificate() {
        let sphere = uv_sphere(1.0, 48, 32).unwrap();
        let tool = uv_sphere(0.6, 32, 20).unwrap();
        let unit = cube(1.0).unwrap();
        // Two overlapping spheres in one closed mesh: the operand intersects
        // itself, so cuts through the overlap leave the patch uncertified.
        let overlapping = merged(&[
            (&sphere, Mat4::IDENTITY),
            (&sphere, Mat4::from_translation(Vec3::new(0.9, 0.0, 0.0))),
        ]);
        let cases: Vec<(&Mesh, &Mesh, Vec<Mat4>)> = vec![
            (
                &sphere,
                &tool,
                vec![
                    Mat4::from_translation(Vec3::new(0.8, 0.1, 0.05)),
                    Mat4::from_translation(Vec3::new(3.0, 0.0, 0.0)),
                ],
            ),
            (
                &unit,
                &unit,
                vec![
                    Mat4::from_translation(Vec3::new(0.5, 0.0, 0.0)),
                    Mat4::from_translation(Vec3::new(0.5, 0.5, 0.0)),
                ],
            ),
            (
                &overlapping,
                &tool,
                vec![
                    Mat4::from_translation(Vec3::new(0.45, 0.0, 0.0)),
                    Mat4::from_translation(Vec3::new(0.45, 0.7, 0.2)),
                ],
            ),
        ];
        let (mut certified, mut uncertified) = (0, 0);
        for (mesh_a, mesh_b, poses) in &cases {
            for chunk in [None, Some(8)] {
                let adjacency = |mesh: &Mesh| {
                    let mut adjacency = TriangleAdjacency::build(mesh).unwrap();
                    if let Some(chunk) = chunk {
                        adjacency.exact_clusters =
                            Some(ExactClusters::build_with(mesh, 0, chunk).unwrap());
                    }
                    Arc::new(adjacency)
                };
                let adjacency_a = adjacency(mesh_a);
                let adjacency_b = adjacency(mesh_b);
                for pose in poses {
                    for operation in [
                        BooleanOperation::Union,
                        BooleanOperation::Intersection,
                        BooleanOperation::Difference,
                    ] {
                        let a = MeshInstance::new(mesh_a);
                        let b = MeshInstance::with_transform(mesh_b, *pose);
                        let adjacency = [&*adjacency_a, &*adjacency_b];
                        let eager = plan_with(a, b, operation, adjacency);
                        let deferred = plan_with_shared(
                            a,
                            b,
                            operation,
                            adjacency,
                            [Some(&adjacency_a), Some(&adjacency_b)],
                        );
                        let what = format!("chunk {chunk:?} pose {pose:?} {operation:?}");
                        assert!(eager.deferred_certificate.is_none(), "{what}");
                        assert!(deferred.deferred_certificate.is_some(), "{what}");
                        assert!(!deferred.certified_local_topology, "{what}");
                        assert_eq!(deferred.keep_a, eager.keep_a, "{what}");
                        assert_eq!(deferred.keep_b, eager.keep_b, "{what}");
                        assert_eq!(deferred.patch_vertices, eager.patch_vertices, "{what}");
                        assert_eq!(deferred.patch_triangles, eager.patch_triangles, "{what}");
                        assert_eq!(deferred.affected_a, eager.affected_a, "{what}");
                        assert_eq!(deferred.affected_b, eager.affected_b, "{what}");
                        assert_eq!(
                            deferred.packed_selection_words, eager.packed_selection_words,
                            "{what}"
                        );
                        let value = deferred.certified_topology(mesh_a, mesh_b) == Some(0);
                        assert_eq!(value, eager.certified_local_topology, "{what}");
                        assert_eq!(
                            eager.certified_topology(mesh_a, mesh_b) == Some(0),
                            eager.certified_local_topology,
                            "{what}"
                        );
                        // The value is computed once and then kept.
                        assert_eq!((deferred.certified_topology(mesh_a, mesh_b) == Some(0)), value);
                        let slivers = deferred.certified_topology(mesh_a, mesh_b);
                        assert_eq!(slivers == Some(0), value, "{what}");
                        assert_eq!(
                            eager.certified_topology(mesh_a, mesh_b),
                            eager.certified_local_topology.then_some(0),
                            "{what}"
                        );
                        if value {
                            certified += 1;
                        } else {
                            uncertified += 1;
                        }
                    }
                }
            }
        }
        assert!(certified > 0 && uncertified > 0, "{certified} certified, {uncertified} not");
    }

    /// Every certified output report equals the full audit bit for bit
    /// (`Engine::surface_output_report` against `Engine::surface_audit_report`),
    /// `k == 0` included: far world translations make kept source triangles
    /// slivers on the output's own coordinates, which the output certificate
    /// must not report as `Some(0)` (it adds one when the source margin
    /// proof fails), and the materializer sums the volume in another order
    /// and other threads than the audit (Section 25 of
    /// `benchmarks/reports/EXACT_BOOLEAN_DESIGN.md`; the round-two audit failure).
    /// The sequential and the parallel recounts must equal the audit too.
    #[test]
    fn certified_report_equals_the_full_audit_bit_for_bit() {
        use crate::engine::certified_topology_matches_full_audit;
        use crate::topology::TopologyReport;
        let fine = uv_sphere(1.0, 96, 64).unwrap();
        let sphere = uv_sphere(1.0, 48, 32).unwrap();
        let tool = uv_sphere(0.6, 32, 20).unwrap();
        let cube = crate::primitives::cube(1.0).unwrap();
        let engine = Engine::default();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) as f32
        };
        let (mut clear, mut slivers, mut unproven, mut source_slivers, mut naive_differs) =
            (0, 0, 0, 0, 0);
        for (mesh_a, mesh_b) in [
            (&fine, &tool),
            (&sphere, &tool),
            (&cube, &cube),
            (&cube, &sphere),
        ] {
            let adjacency_a = Arc::new(TriangleAdjacency::build(mesh_a).unwrap());
            let adjacency_b = Arc::new(TriangleAdjacency::build(mesh_b).unwrap());
            for case in 0..12 {
                let world = match case % 3 {
                    0 => 1.0e5_f32,
                    1 => 3.0e4,
                    _ => 1.0,
                };
                let world_shift = Vec3::new(world, -0.7 * world, 0.31 * world);
                let angle = match case % 3 {
                    0 => (next() - 0.5) * 1.0e-3,
                    1 => (next() - 0.5) * 6.0,
                    _ => 0.0,
                };
                let offset = match case % 4 {
                    0 => Vec3::new(1.0e-5 * next(), 0.5, 0.25),
                    1 => Vec3::new(next() - 0.5, next() - 0.5, next() - 0.5),
                    2 => Vec3::new(0.5, 0.5, 0.5),
                    _ => Vec3::new(0.8 * next(), 0.1, 0.05),
                };
                let axis = Vec3::new(next() - 0.5, next() - 0.5, next() - 0.5).normalize_or_zero();
                let rotation =
                    Quat::from_axis_angle(if axis == Vec3::ZERO { Vec3::Z } else { axis }, angle);
                let pose_a = Mat4::from_translation(world_shift);
                let pose_b = Mat4::from_translation(world_shift)
                    * Mat4::from_scale_rotation_translation(
                        Vec3::new(1.0 + 1.0e-6, 1.0, 1.0),
                        rotation,
                        offset,
                    );
                for operation in [
                    BooleanOperation::Union,
                    BooleanOperation::Intersection,
                    BooleanOperation::Difference,
                ] {
                    let a = MeshInstance::with_transform(mesh_a, pose_a);
                    let b = MeshInstance::with_transform(mesh_b, pose_b);
                    let what = format!("case {case} world {world} angle {angle} {operation:?}");
                    let plan = plan_with_shared(
                        a,
                        b,
                        operation,
                        [&*adjacency_a, &*adjacency_b],
                        [Some(&adjacency_a), Some(&adjacency_b)],
                    );
                    let Some(patch_slivers) = plan.certified_topology(mesh_a, mesh_b) else {
                        continue;
                    };
                    let k = plan.output_certificate(a, b).unwrap();
                    assert!(
                        k == patch_slivers || (patch_slivers == 0 && k == 1),
                        "{what}"
                    );
                    let output = super::super::materialize_preview_plan(a, b, &plan).unwrap();
                    if output.mesh.triangle_count() == 0 {
                        continue;
                    }
                    let audit = engine.surface_audit_report(&output.mesh);
                    let report = engine.surface_output_report(&output, Some(k)).unwrap();
                    let mut candidates = vec![("engine", report)];
                    if k == 0 {
                        clear += 1;
                        // Proven: no triangle of the output fails the test.
                        assert_eq!(audit.degenerate_triangles, 0, "{what}");
                        candidates.push((
                            "certified",
                            TopologyReport::analyze_certified_closed(&output.mesh),
                        ));
                        candidates.push((
                            "certified parallel",
                            TopologyReport::analyze_certified_closed_parallel(&output.mesh, &pool),
                        ));
                    } else {
                        slivers += 1;
                        candidates.push((
                            "sequential",
                            TopologyReport::analyze_certified_closed_with_degenerates(&output.mesh),
                        ));
                        candidates.push((
                            "parallel",
                            TopologyReport::analyze_certified_closed_with_degenerates_parallel(
                                &output.mesh,
                                &pool,
                            ),
                        ));
                    }
                    if k > patch_slivers {
                        unproven += 1;
                    }
                    for (label, candidate) in candidates {
                        assert!(
                            certified_topology_matches_full_audit(&candidate, &audit),
                            "{what} {label}: {candidate:#?} {audit:#?}"
                        );
                    }
                    assert_eq!(
                        output.certified_signed_volume.map(f64::to_bits),
                        Some(audit.signed_volume.to_bits()),
                        "{what}"
                    );
                    if audit.degenerate_triangles > patch_slivers {
                        source_slivers += 1;
                    }
                    if TopologyReport::analyze(&output.mesh).signed_volume.to_bits()
                        != audit.signed_volume.to_bits()
                    {
                        naive_differs += 1;
                    }
                }
            }
        }
        eprintln!(
            "certified reports: clear {clear}, with slivers {slivers} (source unproven {unproven}, source slivers {source_slivers}), naive volume differs {naive_differs}"
        );
        assert!(
            clear > 0 && slivers > 0 && unproven > 0 && source_slivers > 0 && naive_differs > 0
        );
    }

    /// The resumed Lawson scan applies the flips of the restarting scan in
    /// the same order: equal triangle lists on random constrained
    /// triangulations of implicit points, long chains included.
    #[test]
    fn resumed_lawson_scan_equals_the_restarting_scan() {
        use crate::exact::implicit::tests::Rng;
        use crate::exact::tritri::Support;
        let mut rng = Rng(0x5eed_1a55_0000_f11b);
        let support = Support::Plane {
            face: 0,
            points: [[0.0; 3]; 3],
        };
        let corner_positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let corners = corner_positions.map(Point::explicit);
        let (mut resumed_runs, mut changed) = (0, 0);
        for round in 0..500 {
            let wanted = 2 + (rng.next_u64() % 48) as usize;
            let mut extras: Vec<Point> = Vec::new();
            let mut attempts = 0;
            while extras.len() < wanted && attempts < 4_000 {
                attempts += 1;
                let f = |value: f64| f64::from(value as f32);
                let (px, py) = (f(rng.unit()), f(rng.unit()));
                let (qx, qy) = (f(rng.unit()), f(rng.unit()));
                let (x, y) = (0.5 * (px + qx), 0.5 * (py + qy));
                // Thin strips near an edge give the bad shapes that flip.
                if x <= 1.0e-3 || y <= 1.0e-3 || x + y >= 1.0 - 1.0e-3 {
                    continue;
                }
                if round % 3 == 0 && y > 0.05 {
                    continue;
                }
                extras.push(Point::new(PointDef::Lpi {
                    p: [px, py, -1.0],
                    q: [qx, qy, 1.0],
                    r: corner_positions[0],
                    s: corner_positions[1],
                    t: corner_positions[2],
                }));
            }
            if extras.len() < 2 {
                continue;
            }
            let mut chain: Vec<u32> = (3..3 + extras.len() as u32)
                .filter(|_| rng.unit() < 0.5)
                .collect();
            chain.sort_by(|&l, &r| {
                extras[l as usize - 3].approx()[0].total_cmp(&extras[r as usize - 3].approx()[0])
            });
            let constraints: Vec<LocalConstraint> = chain
                .windows(2)
                .map(|pair| LocalConstraint {
                    start: pair[0],
                    end: pair[1],
                    support,
                })
                .collect();
            let refs: Vec<&Point> = extras.iter().collect();
            let edges = vec![None; extras.len()];
            let local = triangulate(&corners, &refs, &edges, &constraints, 2, 1, 0, 0).unwrap();
            assert!(local.crossings.is_empty());
            let point_of = |index: u32| -> &Point {
                if index < 3 {
                    &corners[index as usize]
                } else {
                    &extras[index as usize - 3]
                }
            };
            let on_edges = |index: u32| -> u8 {
                if index < 3 {
                    (1 << index) | (1 << ((index + 2) % 3))
                } else {
                    0
                }
            };
            let restarting = improve_triangle_shapes_restarting(
                &local.triangles,
                &local.constraint_edges,
                2,
                &point_of,
                &on_edges,
            );
            // With the full table and with the hash table of large triangles.
            for table_max_points in [LAWSON_TABLE_MAX_POINTS, 0] {
                let resumed = improve_triangle_shapes_resumed(
                    &local.triangles,
                    &local.constraint_edges,
                    2,
                    &point_of,
                    &on_edges,
                    table_max_points,
                )
                .expect("a triangulation has one owner per directed edge");
                assert_eq!(resumed, restarting);
            }
            resumed_runs += 1;
            changed += usize::from(restarting != local.triangles);
        }
        assert!(resumed_runs > 400 && changed > 200, "{resumed_runs} {changed}");
    }

    /// A translating cutter adopts envelopes that a pool task gathered ahead
    /// of it. Every call still gives the result of a fresh engine, bit for
    /// bit, and envelopes are in fact adopted.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn candidate_envelope_gathered_ahead_gives_the_fresh_result_bit_for_bit() {
        let body = uv_sphere(1.0, 96, 64).unwrap();
        let cutter = uv_sphere(0.82, 96, 64).unwrap();
        assert!(body.triangle_count() + cutter.triangle_count() >= 16_384);
        let request = BooleanRequest {
            algorithm: crate::BooleanAlgorithm::Surface,
            operation: BooleanOperation::Difference,
            backend: Backend::Cpu,
            ..BooleanRequest::default()
        };
        let engine = Engine::default();
        let mut compared = 0;
        for step in 0..360 {
            // About 24 steps per envelope radius, then a jump back (a pose
            // no prepared envelope covers).
            let x = if step == 300 { 0.5 } else { 0.55 + 2.0e-4 * step as f32 };
            let translation = Vec3::new(x, 0.08, 1.0e-4 * step as f32);
            let a = MeshInstance::new(&body);
            let b = MeshInstance::translated(&cutter, translation);
            let moving = engine.boolean_instances(a, b, request).unwrap();
            if step % 6 == 0 || step >= 298 && step <= 304 {
                let fresh = Engine::default().boolean_instances(a, b, request).unwrap();
                assert_eq!(moving.mesh.vertices(), fresh.mesh.vertices(), "step {step}");
                assert_eq!(moving.mesh.triangles(), fresh.mesh.triangles(), "step {step}");
                compared += 1;
            }
            // Let the pool task finish between calls, as an idle host would.
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
        assert!(compared >= 60);
        assert!(
            engine.candidate_envelopes_adopted() >= 5,
            "adopted {}",
            engine.candidate_envelopes_adopted()
        );
    }
}
