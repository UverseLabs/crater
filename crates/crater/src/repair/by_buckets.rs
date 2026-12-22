// The whole-mesh repair diagnosis from per-vertex buckets. Included by
// `repair.rs` (`mod by_buckets`).
//
// The sorted-events diagnosis sorts every edge use twice (the boundary uses
// and the topology report) and every triangle's position key once, each in
// a pass of its own. Here one counting pass and one placing pass put every
// corner in the bucket of its vertex; a bucket holds a handful of entries,
// so the edge uses at their lower vertex, the edge classes, the boundary
// uses (already in canonical order), the unreferenced vertices and the
// vertex fans come from small local work per vertex. Duplicate facets are
// grouped the same way, in the bucket of their least position class (the
// classes come from an open-addressing table). The per-triangle terms are
// evaluated in one pass and summed in the triangle order of the reference.
// The bucket work, the duplicates and the per-triangle terms are
// independent and run side by side on larger meshes. The result equals
// `diagnose_mesh_with_uses_sorted` value for value (tests).

use std::hash::BuildHasher;

use super::fill_index::PositionHashBuilder;
use super::{
    BoundaryAnalysis, DuplicateFacet, EdgeEvent, MeshRepairDiagnostics,
    RepairError, RepairGeometryDiagnostics, RepairResourceLimits, SelfIntersectionDiagnostics,
    SelfIntersectionPolicy,
    collinear3, count_parallel, cyclic_equal, diagnose_self_intersections, fan_is_disconnected,
    join_parallel, limit, map_indices_parallel, position_key, trace_boundary_uses, triangle_area,
    try_reserve,
};
use crate::{Mesh, TopologyReport};

/// Vertices per piece of the parallel bucket scans.
#[cfg(not(target_arch = "wasm32"))]
const VERTEX_PIECE: usize = 1 << 12;

/// [`super::diagnose_mesh_with_uses`] for the sorted-events strategy, from
/// per-vertex buckets. `None` when the mesh has `2^31` or more vertices or
/// triangles (a bucket entry packs a triangle index with one more bit); the
/// caller then runs the sorted-events diagnosis.
pub(super) fn diagnose_by_buckets(
    mesh: &Mesh,
    self_policy: SelfIntersectionPolicy,
    limits: RepairResourceLimits,
) -> Option<Result<(MeshRepairDiagnostics, BoundaryAnalysis, Vec<EdgeEvent>), RepairError>> {
    diagnose_by_buckets_with_terms(mesh, self_policy, limits).map(|result| {
        result.map(|(diagnostics, boundary, uses, _)| (diagnostics, boundary, uses))
    })
}

/// [`diagnose_by_buckets`], and the per-triangle terms its sums were
/// folded from (in triangle order), which a later derived diagnosis reuses.
#[allow(clippy::type_complexity)]
pub(super) fn diagnose_by_buckets_with_terms(
    mesh: &Mesh,
    self_policy: SelfIntersectionPolicy,
    limits: RepairResourceLimits,
) -> Option<
    Result<
        (MeshRepairDiagnostics, BoundaryAnalysis, Vec<EdgeEvent>, Vec<TriangleTerms>),
        RepairError,
    >,
> {
    const RANGE: usize = 1 << 31;
    if mesh.vertex_count() >= RANGE || mesh.triangle_count() >= RANGE {
        return None;
    }
    Some(diagnose(mesh, self_policy, limits))
}

/// Per-vertex buckets of the corners.
struct Buckets {
    /// `corners[corner_start[v]..corner_start[v + 1]]`: the triangles with a
    /// corner at `v`, ascending, once per corner.
    corner_start: Vec<usize>,
    corners: Vec<u32>,
}

fn buckets(mesh: &Mesh) -> Result<Buckets, RepairError> {
    let vertex_count = mesh.vertex_count();
    let triangles = mesh.triangles();
    let mut corner_start = Vec::new();
    try_reserve(&mut corner_start, vertex_count + 1, "vertex fan offsets")?;
    corner_start.resize(vertex_count + 1, 0_usize);
    for &[a, b, c] in triangles {
        corner_start[a as usize + 1] += 1;
        corner_start[b as usize + 1] += 1;
        corner_start[c as usize + 1] += 1;
    }
    for vertex in 0..vertex_count {
        corner_start[vertex + 1] += corner_start[vertex];
    }
    let mut corners = Vec::new();
    try_reserve(&mut corners, triangles.len() * 3, "vertex fan incidence")?;
    corners.resize(triangles.len() * 3, 0_u32);
    let mut cursor = corner_start[..vertex_count].to_vec();
    for (triangle, &[a, b, c]) in triangles.iter().enumerate() {
        for vertex in [a, b, c] {
            let slot = &mut cursor[vertex as usize];
            corners[*slot] = triangle as u32;
            *slot += 1;
        }
    }
    Ok(Buckets {
        corner_start,
        corners,
    })
}

/// Edge classes and boundary uses of a range of lower vertices.
#[derive(Default)]
struct EdgeScan {
    boundary_edges: usize,
    non_manifold_edges: usize,
    orientation_conflicts: usize,
    uses: Vec<EdgeEvent>,
}

/// The uses of the edges whose lower vertex is in `lowers`, collected per
/// vertex from its corners as `upper << 32 | triangle << 1 | (from > to)`.
/// Every directed use `from -> to` leaves a corner at `from` and enters one
/// at `to`; it is taken at its lower end, as the leaving use when
/// `to >= from` and as the entering one when `from > to`, so exactly once.
fn scan_edges(
    buckets: &Buckets,
    triangles: &[[u32; 3]],
    lowers: std::ops::Range<usize>,
) -> EdgeScan {
    let mut scan = EdgeScan::default();
    let mut bucket = Vec::new();
    for lower in lowers {
        let corners = &buckets.corners[buckets.corner_start[lower]..buckets.corner_start[lower + 1]];
        bucket.clear();
        let vertex = lower as u32;
        let mut previous_triangle = u32::MAX;
        for &triangle in corners {
            // A triangle with several corners here is listed once per
            // corner; all of its corners are taken at its first entry.
            if triangle == previous_triangle {
                continue;
            }
            previous_triangle = triangle;
            let indices = triangles[triangle as usize];
            for corner in 0..3 {
                if indices[corner] != vertex {
                    continue;
                }
                let next = indices[(corner + 1) % 3];
                let previous = indices[(corner + 2) % 3];
                if next >= vertex {
                    bucket.push((u64::from(next) << 32) | (u64::from(triangle) << 1));
                }
                if previous > vertex {
                    bucket.push((u64::from(previous) << 32) | (u64::from(triangle) << 1) | 1);
                }
            }
        }
        if bucket.len() > 1 {
            bucket.sort_unstable();
        }
        let mut first = 0;
        while first < bucket.len() {
            let upper = bucket[first] >> 32;
            let step = |entry: u64| if entry & 1 == 0 { 1_i32 } else { -1_i32 };
            let mut balance = step(bucket[first]);
            let mut end = first + 1;
            while end < bucket.len() && bucket[end] >> 32 == upper {
                balance += step(bucket[end]);
                end += 1;
            }
            match end - first {
                1 => {
                    scan.boundary_edges += 1;
                    let entry = bucket[first];
                    let (lower, upper) = (lower as u32, upper as u32);
                    let reversed = entry & 1 == 1;
                    scan.uses.push(EdgeEvent {
                        vertices: [lower, upper],
                        triangle: (entry as u32) >> 1,
                        from: if reversed { upper } else { lower },
                        to: if reversed { lower } else { upper },
                    });
                }
                2 if balance != 0 => scan.orientation_conflicts += 1,
                2 => {}
                _ => scan.non_manifold_edges += 1,
            }
            first = end;
        }
    }
    scan
}

/// [`scan_edges`] over every vertex: in parallel pieces on native targets
/// from `SERIAL_BELOW` vertices, concatenated in vertex order.
fn edge_classes(buckets: &Buckets, triangles: &[[u32; 3]], vertex_count: usize) -> EdgeScan {
    #[cfg(not(target_arch = "wasm32"))]
    if vertex_count >= super::SERIAL_BELOW {
        use rayon::prelude::*;
        let pieces = (0..vertex_count.div_ceil(VERTEX_PIECE))
            .into_par_iter()
            .map(|piece| {
                scan_edges(
                    buckets,
                    triangles,
                    piece * VERTEX_PIECE..((piece + 1) * VERTEX_PIECE).min(vertex_count),
                )
            })
            .collect::<Vec<_>>();
        let mut total = EdgeScan::default();
        total.uses.reserve(pieces.iter().map(|piece| piece.uses.len()).sum());
        for piece in pieces {
            total.boundary_edges += piece.boundary_edges;
            total.non_manifold_edges += piece.non_manifold_edges;
            total.orientation_conflicts += piece.orientation_conflicts;
            total.uses.extend(piece.uses);
        }
        return total;
    }
    scan_edges(buckets, triangles, 0..vertex_count)
}

/// [`super::fan_is_disconnected`] for fans of at most 32 triangles, with
/// bit sets instead of a sorted link list: two triangles of the fan are
/// adjacent through `vertex` exactly when they share another vertex.
fn small_fan_is_disconnected(vertex: u32, fan: &[u32], triangles: &[[u32; 3]]) -> bool {
    const NONE: u32 = u32::MAX;
    let count = fan.len();
    debug_assert!(count <= 32);
    if count <= 1 {
        return false;
    }
    let mut others = [[NONE; 2]; 32];
    for (local, &triangle) in fan.iter().enumerate() {
        let mut slot = 0;
        for other in triangles[triangle as usize] {
            if other != vertex {
                others[local][slot] = other;
                slot += 1;
            }
        }
    }
    let mut adjacent = [0_u32; 32];
    for left in 0..count {
        let [a, b] = others[left];
        for right in left + 1..count {
            let [c, d] = others[right];
            let shared = (a != NONE && (a == c || a == d)) || (b != NONE && (b == c || b == d));
            if shared {
                adjacent[left] |= 1 << right;
                adjacent[right] |= 1 << left;
            }
        }
    }
    let all = if count == 32 { u32::MAX } else { (1_u32 << count) - 1 };
    let mut reached = 1_u32;
    let mut frontier = 1_u32;
    while frontier != 0 {
        let mut next = 0;
        let mut pending = frontier;
        while pending != 0 {
            next |= adjacent[pending.trailing_zeros() as usize];
            pending &= pending - 1;
        }
        frontier = next & !reached;
        reached |= frontier;
    }
    reached != all
}

fn disconnected_fans(buckets: &Buckets, triangles: &[[u32; 3]], vertex_count: usize) -> usize {
    count_parallel(
        vertex_count,
        || (Vec::<u32>::new(), Vec::<(u32, u32)>::new(), Vec::<u32>::new()),
        |(fan, links, parent), vertex| {
            let corners =
                &buckets.corners[buckets.corner_start[vertex]..buckets.corner_start[vertex + 1]];
            if corners.len() <= 1 {
                return false;
            }
            fan.clear();
            fan.extend_from_slice(corners);
            fan.dedup();
            if fan.len() <= 32 {
                small_fan_is_disconnected(vertex as u32, fan, triangles)
            } else {
                fan_is_disconnected(vertex, fan, triangles, links, parent)
            }
        },
    )
}

/// The position class of every vertex (equal position keys, numbered in
/// order of first appearance) and the number of classes, from an
/// open-addressing table of class representatives.
fn position_classes(vertices: &[[f32; 3]]) -> Result<(Vec<u32>, usize), RepairError> {
    const EMPTY: u32 = u32::MAX;
    let capacity = (vertices.len() * 2).next_power_of_two().max(16);
    let mask = capacity - 1;
    let mut slots = Vec::new();
    try_reserve(&mut slots, capacity, "position classes")?;
    slots.resize(capacity, EMPTY);
    let mut class_of = Vec::new();
    try_reserve(&mut class_of, vertices.len(), "position classes")?;
    let mut classes = 0_u32;
    let seed = PositionHashBuilder::new();
    for (vertex, &position) in vertices.iter().enumerate() {
        let key = position_key(position);
        let mut slot = (seed.hash_one(key) as usize) & mask;
        loop {
            let representative = slots[slot];
            if representative == EMPTY {
                slots[slot] = vertex as u32;
                class_of.push(classes);
                classes += 1;
                break;
            }
            if position_key(vertices[representative as usize]) == key {
                class_of.push(class_of[representative as usize]);
                break;
            }
            slot = (slot + 1) & mask;
        }
    }
    Ok((class_of, classes as usize))
}

/// The duplicate facets of `diagnose_duplicates`: triangles grouped by their
/// position classes in the bucket of their least class; each group's first
/// triangle is kept and every later member duplicates it.
fn duplicates(mesh: &Mesh) -> Result<Vec<DuplicateFacet>, RepairError> {
    let vertices = mesh.vertices();
    let triangles = mesh.triangles();
    let (class_of, class_count) = position_classes(vertices)?;
    let canonical = |[a, b, c]: [u32; 3]| {
        let mut key = [class_of[a as usize], class_of[b as usize], class_of[c as usize]];
        key.sort_unstable();
        key
    };
    let mut start = vec![0_usize; class_count + 1];
    for &triangle in triangles {
        start[canonical(triangle)[0] as usize + 1] += 1;
    }
    for class in 0..class_count {
        start[class + 1] += start[class];
    }
    let mut entries = Vec::new();
    try_reserve(&mut entries, triangles.len(), "duplicate keys")?;
    entries.resize(triangles.len(), (0_u64, 0_u32));
    let mut cursor = start[..class_count].to_vec();
    for (index, &triangle) in triangles.iter().enumerate() {
        let [least, middle, most] = canonical(triangle);
        let slot = &mut cursor[least as usize];
        entries[*slot] = ((u64::from(middle) << 32) | u64::from(most), index as u32);
        *slot += 1;
    }
    let oriented = |indices: [u32; 3]| indices.map(|vertex| position_key(vertices[vertex as usize]));
    let mut duplicates = Vec::new();
    for class in 0..class_count {
        let bucket = &mut entries[start[class]..start[class + 1]];
        if bucket.len() < 2 {
            continue;
        }
        bucket.sort_unstable();
        let mut group = 0;
        for index in 1..bucket.len() {
            if bucket[index].0 != bucket[group].0 {
                group = index;
                continue;
            }
            let kept = bucket[group].1;
            let triangle = bucket[index].1;
            duplicates.push(DuplicateFacet {
                kept_triangle: kept,
                duplicate_triangle: triangle,
                same_winding: cyclic_equal(
                    oriented(triangles[triangle as usize]),
                    oriented(triangles[kept as usize]),
                ),
            });
        }
    }
    duplicates.sort_unstable_by_key(|duplicate| duplicate.duplicate_triangle);
    Ok(duplicates)
}

/// The per-triangle sums of the diagnosis.
pub(super) struct TriangleSums {
    degenerate_triangles: usize,
    signed_volume: f64,
    surface_area: f64,
    minimum_triangle_area: f64,
    maximum_triangle_area: f64,
    pub(super) exact_degenerate_triangles: usize,
}

impl TriangleSums {
    /// The sums of no triangle.
    pub(super) fn new() -> Self {
        Self {
            degenerate_triangles: 0,
            signed_volume: 0.0,
            surface_area: 0.0,
            minimum_triangle_area: f64::INFINITY,
            maximum_triangle_area: 0.0,
            exact_degenerate_triangles: 0,
        }
    }

    /// Adds the terms of the next triangle. Every diagnosis folds its
    /// terms with this, from [`Self::new`], in triangle order, so equal
    /// term sequences give equal sums bit for bit.
    #[inline]
    pub(super) fn add(&mut self, terms: TriangleTerms) {
        self.degenerate_triangles += usize::from(terms.degenerate);
        self.signed_volume += terms.volume;
        self.surface_area += terms.area;
        self.minimum_triangle_area = self.minimum_triangle_area.min(terms.area);
        self.maximum_triangle_area = self.maximum_triangle_area.max(terms.area);
        self.exact_degenerate_triangles += usize::from(terms.exact_degenerate);
    }
}

/// The terms of one triangle in the diagnosis sums: its area, its term of
/// the report's signed volume, the report's degeneracy test and the exact
/// zero-area test. They depend on the triangle's three positions (bit for
/// bit), on which of its indices are equal and on their order (the volume
/// term starts at the least index), and on nothing else.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct TriangleTerms {
    area: f64,
    volume: f64,
    degenerate: bool,
    exact_degenerate: bool,
}

impl TriangleTerms {
    pub(super) fn area(self) -> f64 {
        self.area
    }

    pub(super) fn volume(self) -> f64 {
        self.volume
    }

    pub(super) fn exact_degenerate(self) -> bool {
        self.exact_degenerate
    }
}

/// The terms of `triangle` of `mesh` (see [`triangle_sums`] for the exact
/// test after the relative one).
#[inline]
pub(super) fn triangle_terms(mesh: &Mesh, [a, b, c]: [u32; 3]) -> TriangleTerms {
    let vertices = mesh.vertices();
    let (pa, pb, pc) = (vertices[a as usize], vertices[b as usize], vertices[c as usize]);
    let (degenerate, volume) = mesh.topology_triangle_terms([a, b, c]);
    let exact_degenerate = a == b
        || b == c
        || c == a
        || (degenerate && collinear3(pa.map(f64::from), pb.map(f64::from), pc.map(f64::from)));
    TriangleTerms {
        area: triangle_area(pa, pb, pc),
        volume,
        degenerate,
        exact_degenerate,
    }
}

/// Per triangle: the report's degeneracy test and volume term, the area and
/// the exact zero-area test; every sum runs in triangle order, as in the
/// topology report and `geometry_diagnostics`.
///
/// The exact test (`collinear3`) runs only on triangles that the report's
/// relative-area test calls degenerate, because a triangle with three
/// distinct indices that passes that test is never exactly collinear. The
/// test forms the cross product of two edge vectors, each edge difference
/// rounded once to f64 (relative error at most `2^-53` per component) and
/// divided by a power of two (exact: every quotient is at least `2^-277`, a
/// normal f64). For exactly collinear corners the exact cross product is
/// zero, so each computed component is at most about `7 * 2^-53 * |u| |v|`
/// and its squared length at most `147 * 2^-106 * l^4` (about `1.8e-30
/// l^4`, with `l^2` the longest squared edge length), far below the
/// threshold `1e-12 * l^4` that a non-degenerate triangle must exceed.
/// `relative_area_test_never_passes_collinear_corners` checks this on
/// collinear and nearly collinear corners at every scale.
fn triangle_sums(mesh: &Mesh) -> (TriangleSums, Vec<TriangleTerms>) {
    let triangles = mesh.triangles();
    let terms = map_indices_parallel(triangles.len(), |triangle| {
        triangle_terms(mesh, triangles[triangle])
    });
    let mut sums = TriangleSums::new();
    for &term in &terms {
        sums.add(term);
    }
    (sums, terms)
}

/// The bucket work of the diagnosis: edge classes, boundary uses and
/// loops, disconnected fans and unreferenced vertices.
struct BucketParts {
    edges: EdgeScan,
    boundary: BoundaryAnalysis,
    disconnected_vertex_fans: usize,
    unreferenced_vertices: usize,
}

fn bucket_parts(mesh: &Mesh, limits: RepairResourceLimits) -> Result<BucketParts, RepairError> {
    let vertex_count = mesh.vertex_count();
    let triangles = mesh.triangles();
    let buckets = buckets(mesh)?;
    let edges = edge_classes(&buckets, triangles, vertex_count);
    limit("boundary edges", edges.uses.len(), limits.max_boundary_edges)?;
    let boundary = trace_boundary_uses(edges.uses.clone())?;
    let disconnected_vertex_fans = disconnected_fans(&buckets, triangles, vertex_count);
    let unreferenced_vertices = (0..vertex_count)
        .filter(|&vertex| buckets.corner_start[vertex] == buckets.corner_start[vertex + 1])
        .count();
    Ok(BucketParts {
        edges,
        boundary,
        disconnected_vertex_fans,
        unreferenced_vertices,
    })
}

#[allow(clippy::type_complexity)]
fn diagnose(
    mesh: &Mesh,
    self_policy: SelfIntersectionPolicy,
    limits: RepairResourceLimits,
) -> Result<
    (MeshRepairDiagnostics, BoundaryAnalysis, Vec<EdgeEvent>, Vec<TriangleTerms>),
    RepairError,
> {
    let triangles = mesh.triangles();
    // The bucket work, the duplicate facets and the triangle sums are
    // independent; from `SERIAL_BELOW` triangles they run side by side. The
    // errors keep the order of the sequential diagnosis: the bucket work's
    // (allocation, boundary limit, trace), then the duplicates'.
    let (parts, (duplicate_facets, (sums, terms))) = join_parallel(
        triangles.len(),
        || bucket_parts(mesh, limits),
        || join_parallel(triangles.len(), || duplicates(mesh), || triangle_sums(mesh)),
    );
    let BucketParts {
        edges,
        boundary,
        disconnected_vertex_fans,
        unreferenced_vertices,
    } = parts?;
    let duplicate_facets = duplicate_facets?;
    let self_intersections = diagnose_self_intersections(mesh, self_policy, limits)?;
    let diagnostics = assemble(
        mesh,
        &sums,
        [edges.boundary_edges, edges.non_manifold_edges, edges.orientation_conflicts],
        unreferenced_vertices,
        &boundary,
        disconnected_vertex_fans,
        duplicate_facets,
        self_intersections,
    );
    Ok((diagnostics, boundary, edges.uses, terms))
}

/// The diagnosis of `mesh` from its parts; `edges` is `[boundary,
/// non-manifold, orientation conflicts]`. Shared by the whole-mesh
/// diagnosis and the diagnosis derived after a hole fill, so equal parts
/// give equal diagnoses.
#[allow(clippy::too_many_arguments)]
pub(super) fn assemble(
    mesh: &Mesh,
    sums: &TriangleSums,
    [boundary_edges, non_manifold_edges, orientation_conflicts]: [usize; 3],
    unreferenced_vertices: usize,
    boundary: &BoundaryAnalysis,
    disconnected_vertex_fans: usize,
    duplicate_facets: Vec<DuplicateFacet>,
    self_intersections: SelfIntersectionDiagnostics,
) -> MeshRepairDiagnostics {
    let topology = TopologyReport {
        vertex_count: mesh.vertex_count(),
        triangle_count: mesh.triangle_count(),
        degenerate_triangles: sums.degenerate_triangles,
        boundary_edges,
        non_manifold_edges,
        orientation_conflicts,
        unreferenced_vertices,
        signed_volume: sums.signed_volume,
    };
    let bounds = mesh.bounds();
    let geometry = RepairGeometryDiagnostics {
        surface_area: sums.surface_area,
        minimum_triangle_area: if sums.minimum_triangle_area.is_finite() {
            sums.minimum_triangle_area
        } else {
            0.0
        },
        maximum_triangle_area: sums.maximum_triangle_area,
        bounds_min: bounds.min.to_array(),
        bounds_max: bounds.max.to_array(),
    };
    MeshRepairDiagnostics {
        topology,
        geometry,
        exact_degenerate_triangles: sums.exact_degenerate_triangles,
        boundary_loops: boundary.loops.len(),
        open_boundary_trails: boundary.open_trails,
        disconnected_vertex_fans,
        duplicate_facets,
        self_intersections,
    }
}
