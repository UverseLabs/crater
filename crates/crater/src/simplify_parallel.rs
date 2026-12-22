//! `SimplifyStrategy::ParallelIndependentSet`: QEM edge collapse in rounds of
//! independent collapses.
//!
//! Each round scores every live, unlocked edge with the greedy mode's QEM
//! placement (`best_position`; costs of edges whose endpoints did not change
//! carry over), keeps the edges no costlier than a per-round quantile, and
//! selects collapses whose affected triangles are disjoint. Two collapses
//! conflict when an endpoint of one equals or neighbours an endpoint of the
//! other (they would share a triangle). An edge is selected when its key
//! `(cost, low, high)` is the minimum over every conflicting candidate;
//! selected edges are validated (manifold link condition, exact
//! area/degeneracy and normal predicates, duplicate faces), the valid ones
//! are accepted and their neighbourhoods claimed, and selection repeats on
//! the remaining candidates. Accepted collapses touch disjoint vertices and
//! triangles, so they are applied concurrently; the order-dependent records
//! (removals, provenance, attributes) follow key order.
//!
//! Every step is a pure function of the current state (atomic minima and
//! flags are order independent): the result is identical for any thread
//! count. Constraint loci (boundaries, non-manifold and orientation-conflict
//! vertices, seams, degenerate facets) are locked; the mode accepts only the
//! `Preserve` policies.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering as Atomic};

use super::*;

/// Selection passes per round before the remaining candidates wait for the
/// next round's re-scoring.
const SELECTION_PASSES: usize = 8;
/// Each round considers only edges no costlier than the cheapest
/// `QUALITY_FRACTION` x (collapses still needed) edges, so rounds follow the
/// global cost order the way the greedy heap does.
const QUALITY_FRACTION: f64 = 0.5;
/// The quantile is taken over at most this many evenly strided edges (a
/// deterministic sample: edge order is canonical).
const THRESHOLD_SAMPLE: usize = 1 << 14;
const NONE: u32 = u32::MAX;

/// An edge without a placement: never a candidate.
const EXCLUDED: f64 = f64::NAN;
/// An edge above the quadric-error limit (a distinct NaN payload, so carried
/// costs still report the limit as the stop reason).
const LIMITED_BITS: u64 = 0x7FF8_0000_0000_0001;

#[derive(Clone, Copy, Debug)]
struct Collapse {
    low: u32,
    high: u32,
    cost: f64,
    point: DVec3,
    edge_parameter: f64,
}

/// Raw access to disjoint elements from parallel tasks.
#[derive(Clone, Copy)]
struct Disjoint<T>(*mut T, usize);

// SAFETY: callers only touch disjoint indices concurrently (see `get`).
unsafe impl<T: Send> Send for Disjoint<T> {}
// SAFETY: as above.
unsafe impl<T: Send> Sync for Disjoint<T> {}

impl<T> Disjoint<T> {
    fn new(values: &mut [T]) -> Self {
        Self(values.as_mut_ptr(), values.len())
    }

    /// # Safety
    /// No other live reference may alias `values[index]` while the result is
    /// used.
    #[allow(clippy::mut_from_ref)]
    unsafe fn get<'a>(&self, index: usize) -> &'a mut T {
        assert!(index < self.1);
        // SAFETY: in bounds; exclusivity is the caller's contract.
        unsafe { &mut *self.0.add(index) }
    }
}

/// Items per parallel task for cheap per-item work.
const CHEAP: usize = 2048;
/// Items per parallel task for per-collapse work (validation, application).
const COSTLY: usize = 64;
/// Items per parallel task for the selection sweep (a neighbourhood gather
/// per candidate, validation for the selected ones).
const SWEEP: usize = 256;
/// Vertices per task when rebuilding the scored rows.
const ROW_CHUNK: usize = 2048;

fn for_each_index(count: usize, f: impl Fn(usize) + Sync + Send) {
    for_each_grain(count, CHEAP, f);
}

fn for_each_grain(count: usize, grain: usize, f: impl Fn(usize) + Sync + Send) {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    {
        use rayon::prelude::*;
        if count <= grain {
            (0..count).for_each(f);
        } else {
            (0..count).into_par_iter().with_min_len(grain).for_each(f);
        }
    }
    #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
    {
        let _ = grain;
        (0..count).for_each(f);
    }
}

fn map_grain_cheap<T: Send>(count: usize, f: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
    map_grain(count, CHEAP, f)
}

/// `(0..count).map(f)` with `grain` items per parallel task.
fn map_grain<T: Send>(count: usize, grain: usize, f: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    {
        use rayon::prelude::*;
        if count > grain {
            return (0..count).into_par_iter().with_min_len(grain).map(f).collect();
        }
    }
    let _ = grain;
    (0..count).map(f).collect()
}

/// The values of `0..count` satisfying `keep`, ascending.
fn filter_indices(count: usize, keep: impl Fn(usize) -> bool + Sync + Send) -> Vec<u32> {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    {
        use rayon::prelude::*;
        if count <= CHEAP {
            return (0..count).filter(|&index| keep(index)).map(|index| index as u32).collect();
        }
        (0..count)
            .into_par_iter()
            .with_min_len(CHEAP)
            .filter(|&index| keep(index))
            .map(|index| index as u32)
            .collect()
    }
    #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
    (0..count).filter(|&index| keep(index)).map(|index| index as u32).collect()
}

fn filter_values(values: &[u32], keep: impl Fn(u32) -> bool + Sync + Send) -> Vec<u32> {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    {
        use rayon::prelude::*;
        if values.len() <= CHEAP {
            return values.iter().copied().filter(|&value| keep(value)).collect();
        }
        values.par_iter().with_min_len(CHEAP).copied().filter(|&value| keep(value)).collect()
    }
    #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
    values.iter().copied().filter(|&value| keep(value)).collect()
}

/// `values` mapped through `f`, keeping the `Some` results in order.
fn filter_map_values<T: Send>(
    values: &[u32],
    grain: usize,
    f: impl Fn(u32) -> Option<T> + Sync + Send,
) -> Vec<T> {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    {
        use rayon::prelude::*;
        if values.len() > grain {
            return values.par_iter().with_min_len(grain).filter_map(|&value| f(value)).collect();
        }
    }
    let _ = grain;
    values.iter().filter_map(|&value| f(value)).collect()
}

fn sort_by(values: &mut [u32], compare: impl Fn(&u32, &u32) -> Ordering + Sync) {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    {
        use rayon::prelude::*;
        if values.len() <= 4 * CHEAP {
            values.sort_unstable_by(compare);
        } else {
            values.par_sort_unstable_by(compare);
        }
    }
    #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
    values.sort_unstable_by(compare);
}

fn point32(point: DVec3) -> [f32; 3] {
    point.to_array().map(|value| value as f32)
}

fn sorted_intersection(left: &[usize], right: &[usize]) -> SmallVec<[usize; 4]> {
    let mut out = SmallVec::new();
    let (mut i, mut j) = (0, 0);
    while i < left.len() && j < right.len() {
        match left[i].cmp(&right[j]) {
            Ordering::Less => i += 1,
            Ordering::Greater => j += 1,
            Ordering::Equal => {
                out.push(left[i]);
                i += 1;
                j += 1;
            }
        }
    }
    out
}

fn sorted_union_without(left: &[usize], right: &[usize], removed: &[usize]) -> Vec<usize> {
    let mut out = Vec::with_capacity(left.len() + right.len());
    let (mut i, mut j) = (0, 0);
    while i < left.len() || j < right.len() {
        let next = if j >= right.len() || (i < left.len() && left[i] < right[j]) {
            i += 1;
            left[i - 1]
        } else if i >= left.len() || right[j] < left[i] {
            j += 1;
            right[j - 1]
        } else {
            i += 1;
            j += 1;
            left[i - 1]
        };
        if !removed.contains(&next) {
            out.push(next);
        }
    }
    out
}

/// Scored edges in (low, high) order: `row(low)` lists the edges to higher
/// vertex ids, with `EXCLUDED` costs for edges that cannot collapse.
#[derive(Default)]
struct Scores {
    starts: Vec<u32>,
    low: Vec<u32>,
    high: Vec<u32>,
    cost: Vec<f64>,
}

impl Scores {
    fn row(&self, low: usize) -> std::ops::Range<usize> {
        self.starts[low] as usize..self.starts[low + 1] as usize
    }
}

struct State<'a> {
    options: MeshSimplifyOptions,
    cosine: f64,
    vertices: Vec<VertexState>,
    triangles: Vec<TriangleState>,
    incident: Vec<Vec<usize>>,
    locked: &'a [bool],
}

impl State<'_> {
    /// The sorted vertices sharing a live triangle with `vertex`.
    fn ring(&self, vertex: usize) -> SmallVec<[u32; 16]> {
        let mut ring = SmallVec::<[u32; 16]>::new();
        for &triangle in &self.incident[vertex] {
            for other in self.triangles[triangle].indices {
                if other as usize != vertex {
                    ring.push(other);
                }
            }
        }
        ring.sort_unstable();
        ring.dedup();
        ring
    }

    /// Whether `test` holds for a vertex of the closed neighbourhoods of
    /// `low` and `high`.
    fn any_in_neighbourhood(&self, low: u32, high: u32, test: impl Fn(u32) -> bool) -> bool {
        [low, high].into_iter().any(|vertex| {
            self.incident[vertex as usize]
                .iter()
                .any(|&triangle| self.triangles[triangle].indices.into_iter().any(&test))
        })
    }

    fn scorable(&self, vertex: usize) -> bool {
        self.vertices[vertex].active && !self.locked[vertex]
    }

    fn placement(&self, low: u32, high: u32) -> Option<(DVec3, f64, f64)> {
        let (a, b) = (&self.vertices[low as usize], &self.vertices[high as usize]);
        best_position(a.quadric + b.quadric, a.position, b.position, self.options.placement)
    }

    fn score_edge(&self, low: u32, high: u32) -> f64 {
        match self.placement(low, high) {
            Some((_, _, cost)) if cost.is_nan() => EXCLUDED,
            Some((_, _, cost)) => {
                if self.options.maximum_quadric_error.is_some_and(|limit| cost > limit) {
                    f64::from_bits(LIMITED_BITS)
                } else {
                    cost
                }
            }
            None => EXCLUDED,
        }
    }

    /// Every unlocked edge in (low, high) order, written into `next` (its
    /// buffers are reused). A vertex not `touched` in `last_round` (outside
    /// the closed rings of that round's survivors) has the same ring and
    /// endpoint states as before, so its row is copied from `previous` (runs
    /// of such rows are contiguous in both layouts); touched rows re-score
    /// the edges at a moved endpoint and carry the other costs over.
    fn rescore(
        &self,
        previous: Option<&Scores>,
        next: &mut Scores,
        dirty: &[u32],
        touched: &[AtomicU32],
        last_round: u32,
    ) {
        let vertex_count = self.vertices.len();
        let fresh = |low: usize| {
            previous.is_none() || touched[low].load(Atomic::Relaxed) == last_round
        };
        let moved = |vertex: usize| dirty[vertex] == last_round;
        // Collect the sorted high endpoints of each dirty row once. Each
        // chunk stores only its rebuilt edges; untouched rows keep their old slice.
        let chunk_count = vertex_count.div_ceil(ROW_CHUNK);
        let rows = map_grain(chunk_count, 1, |chunk| {
            let vertices = chunk * ROW_CHUNK..((chunk + 1) * ROW_CHUNK).min(vertex_count);
            let mut counts = Vec::with_capacity(vertices.len());
            let mut rebuilt = Vec::new();
            let mut neighbours = SmallVec::<[u32; 16]>::new();
            for low in vertices {
                let count = if !self.scorable(low) {
                    0
                } else if !fresh(low) {
                    let scores = previous.expect("reused rows have a previous layout");
                    scores.starts[low + 1] - scores.starts[low]
                } else {
                    neighbours.clear();
                    for &face in &self.incident[low] {
                        for high in self.triangles[face].indices {
                            if high as usize > low && !self.locked[high as usize] {
                                neighbours.push(high);
                            }
                        }
                    }
                    neighbours.sort_unstable();
                    neighbours.dedup();
                    rebuilt.extend_from_slice(&neighbours);
                    neighbours.len() as u32
                };
                counts.push(count);
            }
            (counts, rebuilt)
        });
        next.starts.clear();
        next.starts.reserve(vertex_count + 1);
        next.starts.push(0);
        let mut total = 0_u32;
        for (counts, _) in &rows {
            for &count in counts {
                total += count;
                next.starts.push(total);
            }
        }
        let total = total as usize;
        for buffer in [&mut next.high, &mut next.low] {
            buffer.clear();
            buffer.resize(total, NONE);
        }
        next.cost.clear();
        next.cost.resize(total, EXCLUDED);
        let starts = &next.starts;
        let (high_out, cost_out) = (Disjoint::new(&mut next.high), Disjoint::new(&mut next.cost));
        let low_out = Disjoint::new(&mut next.low);
        for_each_grain(chunk_count, 1, |chunk| {
            let vertices = chunk * ROW_CHUNK..((chunk + 1) * ROW_CHUNK).min(vertex_count);
            let mut low = vertices.start;
            let mut rebuilt = rows[chunk].1.as_slice();
            while low < vertices.end {
                let (start, end) = (starts[low] as usize, starts[low + 1] as usize);
                if start == end {
                    low += 1;
                    continue;
                }
                if !fresh(low) {
                    // The maximal run of copied rows from `low`.
                    let scores = previous.expect("reused rows have a previous layout");
                    let mut last = low + 1;
                    while last < vertices.end && !fresh(last) {
                        last += 1;
                    }
                    let (from, to) = (scores.starts[low] as usize, starts[last] as usize);
                    let length = to - start;
                    // SAFETY: rows of distinct chunks are disjoint ranges.
                    unsafe {
                        std::slice::from_raw_parts_mut(high_out.get(start), length)
                            .copy_from_slice(&scores.high[from..from + length]);
                        std::slice::from_raw_parts_mut(cost_out.get(start), length)
                            .copy_from_slice(&scores.cost[from..from + length]);
                        std::slice::from_raw_parts_mut(low_out.get(start), length)
                            .copy_from_slice(&scores.low[from..from + length]);
                    }
                    low = last;
                    continue;
                }
                let (highs, rest) = rebuilt.split_at(end - start);
                rebuilt = rest;
                let old = previous.filter(|_| !moved(low));
                let old_range = old.map_or(0..0, |scores| scores.row(low));
                let mut previous_slot = old_range.start;
                let previous_end = old_range.end;
                for (slot, &other) in (start..end).zip(highs) {
                    // Both rows are ascending and unique. Walk the previous
                    // row once to carry exactly the same unmoved costs.
                    let carried = old.and_then(|scores| {
                        while previous_slot < previous_end && scores.high[previous_slot] < other {
                            previous_slot += 1;
                        }
                        (previous_slot < previous_end && scores.high[previous_slot] == other
                            && !moved(other as usize)).then(|| scores.cost[previous_slot])
                    });
                    let cost = carried.unwrap_or_else(|| self.score_edge(low as u32, other));
                    // SAFETY: rows of distinct chunks are disjoint ranges.
                    unsafe {
                        *high_out.get(slot) = other;
                        *cost_out.get(slot) = cost;
                        *low_out.get(slot) = low as u32;
                    }
                }
                low += 1;
            }
        });
    }

    /// Validity of collapsing `low`-`high` (survivor `low`) in the current
    /// mesh, with its placement.
    fn validate(&self, low: u32, high: u32) -> std::result::Result<Collapse, CollapseRejection> {
        let Some((point, edge_parameter, cost)) = self.placement(low, high) else {
            return Err(CollapseRejection::Policy);
        };
        let (low_index, high_index) = (low as usize, high as usize);
        let shared = sorted_intersection(&self.incident[low_index], &self.incident[high_index]);
        if shared.len() != 2 {
            return Err(CollapseRejection::Policy);
        }
        // Manifold link condition: the common neighbours are exactly the two
        // opposite vertices.
        let mut opposite = SmallVec::<[u32; 2]>::new();
        for &triangle in &shared {
            let mut rest = self.triangles[triangle]
                .indices
                .into_iter()
                .filter(|&vertex| vertex != low && vertex != high);
            let (Some(vertex), None) = (rest.next(), rest.next()) else {
                return Err(CollapseRejection::Policy);
            };
            opposite.push(vertex);
        }
        opposite.sort_unstable();
        if opposite[0] == opposite[1] {
            return Err(CollapseRejection::Policy);
        }
        let (left, right) = (self.ring(low_index), self.ring(high_index));
        let mut common = SmallVec::<[u32; 4]>::new();
        let (mut i, mut j) = (0, 0);
        while i < left.len() && j < right.len() {
            match left[i].cmp(&right[j]) {
                Ordering::Less => i += 1,
                Ordering::Greater => j += 1,
                Ordering::Equal => {
                    common.push(left[i]);
                    i += 1;
                    j += 1;
                }
            }
        }
        if common.as_slice() != opposite.as_slice() {
            return Err(CollapseRejection::Policy);
        }
        let rounded = point32(point);
        let mut faces = SmallVec::<[[u32; 3]; 16]>::new();
        for &triangle in self.incident[low_index].iter().chain(&self.incident[high_index]) {
            if shared.contains(&triangle) {
                continue;
            }
            let old = self.triangles[triangle].indices;
            let before = old.map(|vertex| point32(self.vertices[vertex as usize].position));
            let mut after = before;
            let mut new = old;
            for corner in 0..3 {
                if old[corner] == low || old[corner] == high {
                    new[corner] = low;
                    after[corner] = rounded;
                }
            }
            match exact::check_collapsed_triangle(
                before,
                after,
                self.cosine,
                self.options.minimum_triangle_area,
            ) {
                exact::TriangleCheck::Valid => {}
                exact::TriangleCheck::Area => return Err(CollapseRejection::Area),
                exact::TriangleCheck::Normal => return Err(CollapseRejection::Normal),
            }
            let key = face_key(new);
            if faces.contains(&key) {
                return Err(CollapseRejection::Duplicate);
            }
            faces.push(key);
        }
        Ok(Collapse { low, high, cost, point, edge_parameter })
    }
}

/// Incidence, constraint locks and reports for the all-`Preserve` policies.
struct Setup {
    incident: Vec<Vec<usize>>,
    locked: Vec<bool>,
    topology_before: TopologyReport,
    constraints: SimplifyConstraintSummary,
}

fn setup(mesh: &Mesh, options: MeshSimplifyOptions) -> Setup {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if mesh.triangle_count() >= PARALLEL_SETUP_TRIANGLES {
        if let Some(setup) = parallel_setup(mesh) {
            return setup;
        }
    }
    sequential_setup(mesh, options)
}

/// The greedy strategy's setup.
fn sequential_setup(mesh: &Mesh, options: MeshSimplifyOptions) -> Setup {
    let incident = build_vertex_triangles(mesh);
    let fan = disconnected_fan_vertices(mesh, &incident);
    let coincident_seam = coincident_vertex_seams(mesh);
    let scan = TopologyScan::new(mesh, &coincident_seam);
    let initial = InitialTopology::finish(mesh, &incident, scan, coincident_seam, fan);
    Setup {
        topology_before: initial.report.clone(),
        constraints: initial.summary(),
        locked: initial.locked(options),
        incident,
    }
}

/// Per-vertex locus flags of the parallel setup.
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const BOUNDARY: u8 = 1;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const NON_MANIFOLD: u8 = 2;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const ORIENTATION_CONFLICT: u8 = 4;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const MATERIAL_SEAM: u8 = 8;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const DEGENERATE: u8 = 16;

/// The same loci as [`sequential_setup`], classified per vertex from its own
/// fan (every use of an edge lies in both endpoints' fans) in parallel.
/// `None` (use the sequential setup) for self-edge triangles and coincident
/// vertex positions, whose sequential handling is kept as is.
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn parallel_setup(mesh: &Mesh) -> Option<Setup> {
    use rayon::prelude::*;
    let triangles = mesh.triangles();
    if triangles.par_iter().any(|&[a, b, c]| a == b || b == c || c == a) {
        return None;
    }
    let ((coincident, incident), (topology_before, degenerate)) = rayon::join(
        || {
            rayon::join(
                || {
                    let mut keys: Vec<[u32; 3]> = mesh
                        .vertices()
                        .par_iter()
                        .map(|position| {
                            position.map(|value| if value == 0.0 { 0 } else { value.to_bits() })
                        })
                        .collect();
                    keys.par_sort_unstable();
                    keys.par_windows(2).any(|pair| pair[0] == pair[1])
                },
                || parallel_incidence(mesh),
            )
        },
        || {
            rayon::join(
                || mesh.topology_report(),
                || {
                    triangles
                        .par_iter()
                        .with_min_len(1024)
                        .map(|&[a, b, c]| {
                            triangle_is_degenerate([
                                dposition(mesh, a),
                                dposition(mesh, b),
                                dposition(mesh, c),
                            ])
                        })
                        .collect::<Vec<bool>>()
                },
            )
        },
    );
    if coincident {
        return None;
    }
    let flags: Vec<u8> = (0..mesh.vertex_count())
        .into_par_iter()
        .with_min_len(1024)
        .map(|vertex| vertex_loci(mesh, &incident[vertex], &degenerate, vertex))
        .collect();
    let count = |flag: u8| flags.par_iter().filter(|&&value| value & flag != 0).count();
    let constraints = SimplifyConstraintSummary {
        boundary_vertices: count(BOUNDARY),
        non_manifold_vertices: count(NON_MANIFOLD),
        orientation_conflict_vertices: count(ORIENTATION_CONFLICT),
        material_seam_vertices: count(MATERIAL_SEAM),
        coincident_index_seam_vertices: 0,
        degenerate_facet_vertices: count(DEGENERATE),
    };
    Some(Setup {
        locked: flags.par_iter().map(|&value| value != 0).collect(),
        incident,
        topology_before,
        constraints,
    })
}

/// [`build_vertex_triangles`] for triangles with distinct corners, by a
/// parallel counting sort (rows re-sorted ascending).
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn parallel_incidence(mesh: &Mesh) -> Vec<Vec<usize>> {
    use rayon::prelude::*;
    let triangles = mesh.triangles();
    let counts: Vec<AtomicU32> = (0..mesh.vertex_count()).map(|_| AtomicU32::new(0)).collect();
    triangles.par_iter().with_min_len(4096).for_each(|triangle| {
        for &vertex in triangle {
            counts[vertex as usize].fetch_add(1, Atomic::Relaxed);
        }
    });
    let mut offsets = Vec::with_capacity(mesh.vertex_count() + 1);
    offsets.push(0_u32);
    let mut total = 0_u32;
    for count in &counts {
        total += count.load(Atomic::Relaxed);
        offsets.push(total);
    }
    let cursor: Vec<AtomicU32> = offsets[..mesh.vertex_count()]
        .iter()
        .map(|&offset| AtomicU32::new(offset))
        .collect();
    let slots: Vec<AtomicU32> = (0..total).into_par_iter().map(|_| AtomicU32::new(0)).collect();
    triangles.par_iter().enumerate().with_min_len(4096).for_each(|(index, triangle)| {
        for &vertex in triangle {
            let slot = cursor[vertex as usize].fetch_add(1, Atomic::Relaxed);
            slots[slot as usize].store(index as u32, Atomic::Relaxed);
        }
    });
    (0..mesh.vertex_count())
        .into_par_iter()
        .with_min_len(1024)
        .map(|vertex| {
            let mut row: Vec<usize> = slots[offsets[vertex] as usize..offsets[vertex + 1] as usize]
                .iter()
                .map(|slot| slot.load(Atomic::Relaxed) as usize)
                .collect();
            row.sort_unstable();
            row
        })
        .collect()
}

/// `vertex`'s constraint loci from its fan (corners distinct): the
/// classification of `TopologyScan` applied to every edge at `vertex`, the
/// duplicate-facet and disconnected-fan non-manifold loci, and degenerate
/// facets.
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn vertex_loci(mesh: &Mesh, fan: &[usize], degenerate: &[bool], vertex: usize) -> u8 {
    let triangles = mesh.triangles();
    let materials = mesh.triangle_materials();
    let mut flags = 0;
    if fan.iter().any(|&triangle| degenerate[triangle]) {
        flags |= DEGENERATE;
    }
    if fan_is_disconnected(mesh, fan, vertex) {
        flags |= NON_MANIFOLD;
    }
    let mut faces: SmallVec<[[u32; 3]; 16]> =
        fan.iter().map(|&triangle| face_key(triangles[triangle])).collect();
    faces.sort_unstable();
    // Other corners of duplicated facets: their edges at `vertex` are
    // non-manifold.
    let mut duplicated = SmallVec::<[u32; 8]>::new();
    for run in faces.chunk_by(|left, right| left == right) {
        if run.len() > 1 {
            flags |= NON_MANIFOLD;
            duplicated.extend(run[0].into_iter().filter(|&other| other as usize != vertex));
        }
    }
    // Directed uses of each edge at `vertex`: (other end, +1 for a use from
    // the smaller id to the larger, material).
    let mut uses = SmallVec::<[(u32, i32, u32); 32]>::new();
    let this = vertex as u32;
    for &triangle in fan {
        let indices = triangles[triangle];
        let corner = indices.iter().position(|&value| value == this).expect("incident corner");
        let (next, previous) = (indices[(corner + 1) % 3], indices[(corner + 2) % 3]);
        let material = materials.map_or(0, |materials| materials[triangle]);
        uses.push((next, if this < next { 1 } else { -1 }, material));
        uses.push((previous, if previous < this { 1 } else { -1 }, material));
    }
    uses.sort_unstable_by_key(|&(other, _, _)| other);
    for run in uses.chunk_by(|left, right| left.0 == right.0) {
        let balance: i32 = run.iter().map(|&(_, direction, _)| direction).sum();
        if run.len() == 1 {
            flags |= BOUNDARY;
        } else if run.len() > 2 || duplicated.contains(&run[0].0) {
            flags |= NON_MANIFOLD;
        } else if balance != 0 {
            flags |= ORIENTATION_CONFLICT;
        }
        if run.iter().any(|&(_, _, material)| material != run[0].2) {
            flags |= MATERIAL_SEAM;
        }
    }
    flags
}

/// Fixed-size chunks of the order-dependent floating-point sums below: each
/// chunk sums sequentially and the chunk sums add in chunk order, so the
/// result does not depend on the thread count (one chunk is the plain
/// sequential sum).
const SUM_CHUNK: usize = 4096;

/// `(sum, max)` per term over `0..count`, chunked as described above.
fn chunked<const N: usize>(count: usize, term: impl Fn(usize) -> [f64; N] + Sync + Send) -> [f64; N] {
    let chunks = map_grain(count.div_ceil(SUM_CHUNK), 1, |chunk| {
        let mut sum = [0.0; N];
        for index in chunk * SUM_CHUNK..((chunk + 1) * SUM_CHUNK).min(count) {
            let value = term(index);
            for (total, value) in sum.iter_mut().zip(value) {
                *total += value;
            }
        }
        sum
    });
    let mut sum = [0.0; N];
    for chunk in chunks {
        for (total, value) in sum.iter_mut().zip(chunk) {
            *total += value;
        }
    }
    sum
}

/// Surface area and signed volume (`geometric_integrals` with chunked sums).
fn integrals(mesh: &Mesh) -> (f64, f64) {
    let [area, volume] = chunked(mesh.triangle_count(), |triangle| {
        let [a, b, c] = mesh.triangles()[triangle];
        let (pa, pb, pc) = (dposition(mesh, a), dposition(mesh, b), dposition(mesh, c));
        [(pb - pa).cross(pc - pa).length() * 0.5, pa.dot(pb.cross(pc)) / 6.0]
    });
    (area, volume)
}

/// Maximum and RMS source-vertex displacement (`source_displacement` with
/// chunked sums).
fn displacement(source: &Mesh, output: &OutputBuild) -> (f64, f64) {
    let distance = |vertex: usize| {
        output.source_vertex_to_output[vertex].map(|mapped| {
            DVec3::from_array(source.vertices()[vertex].map(f64::from)).distance(
                DVec3::from_array(output.mesh.vertices()[mapped as usize].map(f64::from)),
            )
        })
    };
    let [squared_sum, count] = chunked(source.vertex_count(), |vertex| {
        distance(vertex).map_or([0.0, 0.0], |distance| [distance * distance, 1.0])
    });
    let maximum = map_grain(source.vertex_count().div_ceil(SUM_CHUNK), 1, |chunk| {
        (chunk * SUM_CHUNK..((chunk + 1) * SUM_CHUNK).min(source.vertex_count()))
            .filter_map(distance)
            .fold(0.0_f64, f64::max)
    })
    .into_iter()
    .fold(0.0_f64, f64::max);
    let rms = if count == 0.0 { 0.0 } else { (squared_sum / count).sqrt() };
    (maximum, rms)
}

/// `build_output` computed in parallel (identical result).
#[allow(clippy::too_many_arguments)]
fn build_output_concurrently(
    source: &Mesh,
    vertices: Vec<VertexState>,
    triangles: Vec<TriangleState>,
    channels: ChannelState,
    mut cluster_parents: Vec<usize>,
    provenance_blends: Vec<ProvenanceBlend>,
    options: MeshSimplifyOptions,
    mut removals: Vec<SimplifyTriangleRemoval>,
) -> Result<OutputBuild> {
    let referenced: Vec<AtomicBool> = (0..vertices.len()).map(|_| AtomicBool::new(false)).collect();
    for_each_index(triangles.len(), |triangle| {
        if triangles[triangle].active {
            for vertex in triangles[triangle].indices {
                referenced[vertex as usize].store(true, Atomic::Relaxed);
            }
        }
    });
    let kept = filter_indices(vertices.len(), |vertex| {
        vertices[vertex].active
            && (!options.compact_unreferenced_vertices || referenced[vertex].load(Atomic::Relaxed))
    });
    drop(referenced);
    let mut live_to_output = vec![NONE; vertices.len()];
    {
        let slots = Disjoint::new(&mut live_to_output);
        for_each_index(kept.len(), |output| {
            // SAFETY: `kept` holds distinct vertices.
            unsafe { *slots.get(kept[output] as usize) = output as u32 };
        });
    }
    let output_positions = map_indices(kept.len(), |output| {
        vertices[kept[output] as usize].position.to_array().map(|value| value as f32)
    });
    let output_channels = map_indices(kept.len(), |output| channels.vertex(kept[output] as usize));
    // Every link points to a lower slot: one ascending pass gives the roots.
    resolve_cluster_roots(&mut cluster_parents);
    let source_vertex_to_output = map_indices(source.vertex_count(), |vertex| {
        Some(live_to_output[cluster_parents[vertex]]).filter(|&output| output != NONE)
    });
    // (output, source) pairs, sorted: each output's source vertices ascending.
    let mut members: Vec<u64> = filter_indices(source.vertex_count(), |vertex| {
        source_vertex_to_output[vertex].is_some()
    })
    .into_iter()
    .map(|vertex| {
        (u64::from(source_vertex_to_output[vertex as usize].unwrap()) << 32) | u64::from(vertex)
    })
    .collect();
    sort_u64(&mut members);
    let vertex_provenance = map_indices(kept.len(), |output| {
        let start = members.partition_point(|&pair| (pair >> 32) < output as u64);
        let end = members.partition_point(|&pair| (pair >> 32) <= output as u64);
        let vertex = kept[output] as usize;
        Ok(SimplifyVertexProvenance {
            output_vertex: output as u32,
            representative_source_vertex: vertex as u32,
            source_vertices: members[start..end].iter().map(|&pair| pair as u32).collect(),
            contributions: expand_contributions(
                vertices[vertex].provenance_node,
                source.vertex_count(),
                &provenance_blends,
            )?,
        })
    })
    .into_iter()
    .collect::<Result<Vec<_>>>()?;
    drop(members);
    let active = filter_indices(triangles.len(), |triangle| triangles[triangle].active);
    let output_triangles = map_indices(active.len(), |output| {
        triangles[active[output] as usize]
            .indices
            .map(|vertex| live_to_output[vertex as usize])
    });
    if output_triangles.iter().flatten().any(|&vertex| vertex == NONE) {
        return Err(Error::InvalidOutput(
            "every active triangle vertex must be emitted".into(),
        ));
    }
    let output_triangle_sources =
        map_indices(active.len(), |output| triangles[active[output] as usize].source);
    let mut source_triangle_to_output = vec![None; source.triangle_count()];
    {
        let slots = Disjoint::new(&mut source_triangle_to_output);
        for_each_index(active.len(), |output| {
            // SAFETY: every source triangle has one state.
            unsafe {
                *slots.get(output_triangle_sources[output] as usize) = Some(output as u32);
            }
        });
    }
    let attributes = channels_to_attributes(source.attributes(), &output_channels);
    let materials = source.triangle_materials().map(|values| {
        map_indices(output_triangle_sources.len(), |output| {
            values[output_triangle_sources[output] as usize]
        })
    });
    // Source triangles are removed at most once: the keys are distinct.
    sort_removals(&mut removals);
    let mesh =
        Mesh::new_with_attributes(output_positions, output_triangles, attributes, materials)?;
    Ok(OutputBuild {
        mesh,
        source_vertex_to_output,
        vertex_provenance,
        source_triangle_to_output,
        output_triangle_sources,
        removals,
    })
}

fn sort_u64(values: &mut [u64]) {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    {
        use rayon::prelude::*;
        values.par_sort_unstable();
    }
    #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
    values.sort_unstable();
}

fn sort_removals(values: &mut [SimplifyTriangleRemoval]) {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    {
        use rayon::prelude::*;
        values.par_sort_unstable_by_key(|entry| entry.source_triangle);
    }
    #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
    values.sort_unstable_by_key(|entry| entry.source_triangle);
}

/// Per-round scratch, sized to the vertex count once.
struct Scratch {
    /// Per selection pass: `(u32::MAX - pass) << 32 | rank`, min-reduced
    /// over the competing candidates at each endpoint.
    minimum: Vec<AtomicU64>,
    /// The `select` call whose accepted collapse has this endpoint.
    claimed: Vec<AtomicU32>,
    /// The round whose survivors' closed rings hold this vertex.
    touched: Vec<AtomicU32>,
    pass: u32,
    selection: u32,
}

/// Simplifies with `SimplifyStrategy::ParallelIndependentSet`.
pub(super) fn simplify_parallel(
    mesh: &Mesh,
    options: MeshSimplifyOptions,
    profile: Option<&mut SimplifyPhaseTimes>,
) -> Result<MeshSimplifyResult> {
    let mut clock = PhaseClock::new(profile);
    validate_public_id_capacity(mesh.vertex_count(), mesh.triangle_count())?;
    if mesh.vertex_count() == 0 {
        return Err(Error::EmptyVertices);
    }
    if mesh.triangle_count() == 0 {
        return Err(Error::EmptyTriangles);
    }
    let target = validate_and_resolve_target(mesh, options)?;
    if options.boundary != SimplifyBoundaryPolicy::Preserve
        || options.non_manifold != SimplifyNonManifoldPolicy::Preserve
        || options.orientation_conflicts != SimplifyOrientationConflictPolicy::Preserve
        || options.material_seams != SimplifySeamPolicy::Preserve
        || options.coincident_index_seams != SimplifySeamPolicy::Preserve
    {
        return Err(invalid(
            "the parallel independent-set strategy supports only the Preserve constraint policies",
        ));
    }
    let Setup {
        incident,
        locked,
        topology_before,
        constraints,
    } = setup(mesh, options);

    // Per-vertex quadrics in ascending incident-triangle order: the same
    // sums as `accumulate_source_quadrics`, computed per vertex.
    let positions: Vec<DVec3> = mesh
        .vertices()
        .iter()
        .map(|point| DVec3::from_array(point.map(f64::from)))
        .collect();
    let planes = map_grain_cheap(mesh.triangle_count(), |triangle| {
        let [a, b, c] = mesh.triangles()[triangle];
        let (pa, pb, pc) = (positions[a as usize], positions[b as usize], positions[c as usize]);
        if triangle_is_degenerate([pa, pb, pc]) {
            return None;
        }
        let cross = (pb - pa).cross(pc - pa);
        let twice_area = cross.length();
        let normal = cross / twice_area;
        Some(Quadric::plane(normal, -normal.dot(pa), twice_area * 0.5))
    });
    let vertices = map_grain_cheap(mesh.vertex_count(), |vertex| {
        let mut quadric = Quadric::default();
        for &triangle in &incident[vertex] {
            if let Some(plane) = planes[triangle] {
                // A repeated index adds the plane once per occurrence in the
                // sequential sum; such triangles are degenerate (no plane).
                quadric = quadric + plane;
            }
        }
        VertexState {
            active: true,
            position: positions[vertex],
            quadric,
            version: 0,
            provenance_node: vertex,
        }
    });
    drop(planes);
    drop(positions);
    let triangles = mesh
        .triangles()
        .iter()
        .enumerate()
        .map(|(source, &indices)| {
            Ok(TriangleState {
                indices,
                active: true,
                source: checked_public_id(source, "source triangle")?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let mut channels = ChannelState::source(mesh);
    let mut cluster_parents = (0..mesh.vertex_count()).collect::<Vec<_>>();
    let mut provenance_blends = Vec::new();
    let mut removals = Vec::new();
    let mut rejections = SimplifyRejectionSummary::default();
    let mut state = State {
        options,
        cosine: options.maximum_normal_deviation_radians.cos(),
        vertices,
        triangles,
        incident,
        locked: &locked,
    };
    let mut scratch = Scratch {
        minimum: (0..mesh.vertex_count()).map(|_| AtomicU64::new(u64::MAX)).collect(),
        claimed: (0..mesh.vertex_count()).map(|_| AtomicU32::new(0)).collect(),
        touched: (0..mesh.vertex_count()).map(|_| AtomicU32::new(0)).collect(),
        pass: 0,
        selection: 0,
    };
    // The round in which each vertex last survived a collapse.
    let mut dirty = vec![0_u32; mesh.vertex_count()];
    // The current scored rows and the buffers the next round fills.
    let (mut scores, mut spare) = (Scores::default(), Scores::default());
    let mut active_triangles = mesh.triangle_count();
    let (mut attempts, mut accepted_total, mut rounds) = (0_usize, 0_usize, 0_usize);
    let (mut maximum_error, mut accumulated_error) = (0.0_f64, 0.0_f64);

    clock.lap(|times| &mut times.setup_ms);

    while active_triangles > target {
        rounds += 1;
        let round = checked_public_id(rounds, "round")?;
        state.rescore((round > 1).then_some(&scores), &mut spare, &dirty, &scratch.touched, round - 1);
        std::mem::swap(&mut scores, &mut spare);
        clock.lap(|times| &mut times.initial_queue_ms);

        let needed = (active_triangles - target).div_ceil(2);
        let rank = ((needed as f64 * QUALITY_FRACTION).ceil() as usize).max(1);
        let threshold = threshold(&scores, rank);
        let mut accepted = select(&state, &scores, &mut scratch, threshold, &mut attempts, &mut rejections, &mut clock);
        if accepted.is_empty() && threshold.is_finite() {
            // Every cheap edge was illegal: widen to all edges.
            accepted = select(
                &state, &scores, &mut scratch, f64::INFINITY, &mut attempts, &mut rejections,
                &mut clock,
            );
        }
        if accepted.is_empty() {
            break;
        }
        // Every accepted collapse removes its two shared triangles.
        let allowed = (active_triangles - target) / 2;
        if accepted.len() > allowed {
            accepted.truncate(allowed);
            rejections.target_overshoot += 1;
        }
        if accepted.is_empty() {
            break;
        }
        let first_collapse = accepted_total;
        checked_public_id(first_collapse + accepted.len() - 1, "accepted collapse")?;
        let records = apply_round(
            &mut state,
            RoundTargets {
                channels: &mut channels,
                cluster_parents: &mut cluster_parents,
                dirty: &mut dirty,
                touched: &scratch.touched,
            },
            &accepted,
            round,
            first_collapse,
            provenance_blends.len(),
            mesh.vertex_count(),
        );
        // Ordered records: removals and blends in key order.
        let mut opposite = Vec::with_capacity(2 * records.len());
        for record in records {
            removals.extend(record.removals);
            provenance_blends.extend(record.blend);
            opposite.extend(record.opposite);
        }
        // The opposite vertices (possibly shared by several collapses) drop
        // the removed triangles, each vertex once.
        sort_by(&mut opposite, Ord::cmp);
        opposite.dedup();
        {
            let incident = Disjoint::new(&mut state.incident);
            let triangles = &state.triangles;
            for_each_grain(opposite.len(), COSTLY, |position| {
                // SAFETY: `opposite` is deduplicated: one task per list.
                let list = unsafe { incident.get(opposite[position] as usize) };
                list.retain(|&triangle| triangles[triangle].active);
            });
        }
        for collapse in &accepted {
            maximum_error = maximum_error.max(collapse.cost);
            accumulated_error += collapse.cost;
        }
        active_triangles -= 2 * accepted.len();
        accepted_total += accepted.len();
        clock.lap(|times| &mut times.loop_apply_ms);
    }
    // Whether the last scoring left an edge above the quadric-error limit
    // (the rows are unchanged unless the target was reached).
    let hit_error_limit = scores.cost.iter().any(|cost| cost.to_bits() == LIMITED_BITS);
    drop((scores, spare, scratch));

    let stop_reason = if active_triangles <= target {
        SimplifyStopReason::TargetReached
    } else if hit_error_limit {
        SimplifyStopReason::MaximumQuadricError
    } else {
        SimplifyStopReason::NoLegalCollapse
    };
    if let Some(times) = clock.times.as_deref_mut() {
        times.parallel_rounds = rounds;
        times.collapse_loop_ms = times.initial_queue_ms
            + times.loop_pop_ms
            + times.loop_validate_ms
            + times.loop_apply_ms;
    }
    let parts = (
        state.vertices,
        state.triangles,
        channels,
        cluster_parents,
        provenance_blends,
        options,
        removals,
    );
    #[cfg(test)]
    let output = if tests::SEQUENTIAL_OUTPUT.get() {
        let (a, b, c, d, e, f, g) = parts;
        build_output(mesh, a, b, c, d, e, f, g)?
    } else {
        let (a, b, c, d, e, f, g) = parts;
        build_output_concurrently(mesh, a, b, c, d, e, f, g)?
    };
    #[cfg(not(test))]
    let output = {
        let (a, b, c, d, e, f, g) = parts;
        build_output_concurrently(mesh, a, b, c, d, e, f, g)?
    };
    let emitted = output.mesh.triangle_count();
    if emitted != active_triangles {
        return Err(Error::InvalidOutput(format!(
            "parallel simplification tracked {active_triangles} active triangles but emitted {emitted}"
        )));
    }
    let topology_after = output.mesh.topology_report();
    let (max_displacement, rms_displacement) = displacement(mesh, &output);
    let (area_before, volume_before) = integrals(mesh);
    let (area_after, volume_after) = integrals(&output.mesh);
    clock.lap(|times| &mut times.output_ms);
    Ok(MeshSimplifyResult {
        mesh: output.mesh,
        report: MeshSimplifyReport {
            topology_before,
            topology_after,
            requested_triangle_count: target,
            achieved_triangle_count: emitted,
            stop_reason,
            candidate_attempts: attempts,
            accepted_collapses: accepted_total,
            accepted_boundary_collapses: 0,
            accepted_non_manifold_collapses: 0,
            accepted_orientation_conflict_collapses: 0,
            constraints,
            rejections,
            maximum_accepted_quadric_error: maximum_error,
            accumulated_quadric_error: accumulated_error,
            maximum_source_vertex_displacement: max_displacement,
            rms_source_vertex_displacement: rms_displacement,
            surface_area_before: area_before,
            surface_area_after: area_after,
            signed_volume_before: volume_before,
            signed_volume_after: volume_after,
            source_vertex_to_output: output.source_vertex_to_output,
            vertex_provenance: output.vertex_provenance,
            source_triangle_to_output: output.source_triangle_to_output,
            output_triangle_sources: output.output_triangle_sources,
            triangle_removals: output.removals,
        },
    })
}

/// The cost of the `rank`-th cheapest scorable edge (total order), taken
/// over a deterministic stride sample on large meshes; infinite when fewer
/// edges remain.
fn threshold(scores: &Scores, rank: usize) -> f64 {
    let edge_count = scores.cost.len();
    let stride = edge_count.div_ceil(THRESHOLD_SAMPLE).max(1);
    let mut sample: Vec<f64> = scores
        .cost
        .iter()
        .step_by(stride)
        .copied()
        .filter(|cost| !cost.is_nan())
        .collect();
    let candidates = if stride == 1 {
        sample.len()
    } else {
        // Scorable edges overall, estimated from the sample's share.
        (sample.len() * stride).min(edge_count)
    };
    if sample.is_empty() || rank >= candidates {
        return f64::INFINITY;
    }
    let sample_rank = if stride == 1 {
        rank
    } else {
        (rank as u128 * sample.len() as u128).div_ceil(candidates as u128) as usize
    }
    .clamp(1, sample.len());
    *sample.select_nth_unstable_by(sample_rank - 1, f64::total_cmp).1
}

/// One round's independent set among edges no costlier than `threshold`,
/// validated, in key order.
///
/// Per pass, every competing candidate's rank is min-reduced onto its two
/// endpoints (keys tagged with the pass, so older passes read as empty); a
/// candidate is selected when no rank in its closed neighbourhood
/// N[low] u N[high] is lower (every conflicting collapse has an endpoint
/// there) and validated in the same parallel sweep. Accepted endpoints are
/// claimed; the next sweep drops rejected and blocked candidates (a claimed
/// vertex in their neighbourhood) and scatters the survivors' ranks.
#[allow(clippy::too_many_arguments)]
fn select(
    state: &State<'_>,
    scores: &Scores,
    scratch: &mut Scratch,
    threshold: f64,
    attempts: &mut usize,
    rejections: &mut SimplifyRejectionSummary,
    clock: &mut PhaseClock<'_>,
) -> Vec<Collapse> {
    // Candidates sorted by key: (cost, edge index), index order = (low, high).
    let mut order = filter_indices(scores.cost.len(), |edge| {
        let cost = scores.cost[edge];
        !cost.is_nan() && cost.total_cmp(&threshold) != Ordering::Greater
    });
    sort_by(&mut order, |&left, &right| {
        scores.cost[left as usize]
            .total_cmp(&scores.cost[right as usize])
            .then(left.cmp(&right))
    });
    let lows = map_grain_cheap(order.len(), |rank| scores.low[order[rank] as usize]);
    let endpoints = |rank: u32| (lows[rank as usize], scores.high[order[rank as usize] as usize]);
    scratch.selection += 1;
    let selection = scratch.selection;
    let mut pass = scratch.pass + 1;
    let (minimum, claimed) = (&scratch.minimum, &scratch.claimed);
    let key = |pass: u32, rank: u32| (u64::from(u32::MAX - pass) << 32) | u64::from(rank);
    let scatter = |pass: u32, rank: u32| {
        let (low, high) = endpoints(rank);
        minimum[low as usize].fetch_min(key(pass, rank), Atomic::Relaxed);
        minimum[high as usize].fetch_min(key(pass, rank), Atomic::Relaxed);
    };
    let lowest = |pass: u32, vertex: u32| {
        let value = minimum[vertex as usize].load(Atomic::Relaxed);
        if (value >> 32) as u32 == u32::MAX - pass { value as u32 } else { NONE }
    };
    // Ranks (positions in `order`) still competing.
    let mut alive: Vec<u32> = (0..order.len() as u32).collect();
    for_each_index(alive.len(), |position| scatter(pass, alive[position]));
    let mut accepted: Vec<(u32, Collapse)> = Vec::new();
    clock.lap(|times| &mut times.loop_pop_ms);
    for _ in 0..SELECTION_PASSES {
        if alive.is_empty() {
            break;
        }
        let verdicts = filter_map_values(&alive, SWEEP, |rank| {
            let (low, high) = endpoints(rank);
            if state.any_in_neighbourhood(low, high, |vertex| lowest(pass, vertex) < rank) {
                return None;
            }
            Some((rank, state.validate(low, high)))
        });
        clock.lap(|times| &mut times.loop_validate_ms);
        *attempts += verdicts.len();
        let mut rejected = Vec::new();
        for (rank, verdict) in verdicts {
            match verdict {
                Ok(collapse) => {
                    claimed[collapse.low as usize].store(selection, Atomic::Relaxed);
                    claimed[collapse.high as usize].store(selection, Atomic::Relaxed);
                    accepted.push((rank, collapse));
                }
                Err(rejection) => {
                    rejected.push(rank);
                    rejection.record(rejections);
                }
            }
        }
        // `rejected` is ascending (a filtered subsequence of `alive`).
        pass += 1;
        alive = filter_values(&alive, |rank| {
            let (low, high) = endpoints(rank);
            let keep = rejected.binary_search(&rank).is_err()
                && !state.any_in_neighbourhood(low, high, |vertex| {
                    claimed[vertex as usize].load(Atomic::Relaxed) == selection
                });
            if keep {
                scatter(pass, rank);
            }
            keep
        });
        clock.lap(|times| &mut times.loop_pop_ms);
    }
    scratch.pass = pass;
    accepted.sort_unstable_by_key(|(rank, _)| *rank);
    clock.lap(|times| &mut times.loop_pop_ms);
    accepted.into_iter().map(|(_, collapse)| collapse).collect()
}

/// What one applied collapse contributes to the ordered records.
struct AppliedCollapse {
    removals: [SimplifyTriangleRemoval; 2],
    opposite: [u32; 2],
    blend: Option<ProvenanceBlend>,
}

/// Mutable per-vertex records the collapses of a round update.
struct RoundTargets<'a> {
    channels: &'a mut ChannelState,
    cluster_parents: &'a mut [usize],
    dirty: &'a mut [u32],
    touched: &'a [AtomicU32],
}

/// Applies independent collapses (disjoint closed neighbourhoods) at once:
/// each one owns its endpoints, their incidence lists, every triangle
/// incident to them and its endpoints' records. Marks the survivors as
/// `dirty` and their closed rings as `touched` for `round`. The opposite
/// vertices' incidence lists (possibly shared between collapses) are left
/// to the caller.
fn apply_round(
    state: &mut State<'_>,
    targets: RoundTargets<'_>,
    accepted: &[Collapse],
    round: u32,
    first_collapse: usize,
    first_blend: usize,
    source_vertex_count: usize,
) -> Vec<AppliedCollapse> {
    let interpolate = state.options.attributes == SimplifyAttributePolicy::Interpolate;
    let vertices = Disjoint::new(&mut state.vertices);
    let triangles = Disjoint::new(&mut state.triangles);
    let incident = Disjoint::new(&mut state.incident);
    let parents = Disjoint::new(targets.cluster_parents);
    let dirty = Disjoint::new(targets.dirty);
    let touched = targets.touched;
    let ChannelState {
        normals,
        tangents,
        tex_coords,
        colors,
    } = targets.channels;
    let normals = normals.as_mut().map(|values| Disjoint::new(values));
    let tangents = tangents.as_mut().map(|values| Disjoint::new(values));
    let tex_coords = tex_coords.as_mut().map(|values| Disjoint::new(values));
    let colors = colors.as_mut().map(|values| Disjoint::new(values));
    map_grain(accepted.len(), COSTLY, |position| {
        let collapse = accepted[position];
        let (low, high) = (collapse.low as usize, collapse.high as usize);
        let t = collapse.edge_parameter;
        // SAFETY: accepted collapses claim disjoint closed neighbourhoods
        // N[low] u N[high]: the endpoints, their records and incidence lists
        // and every triangle incident to them belong to this collapse alone
        // (a triangle touching two collapses would make their endpoints
        // adjacent). `touched` is atomic.
        unsafe {
            let low_incident = incident.get(low);
            let high_incident = std::mem::take(incident.get(high));
            let shared = sorted_intersection(low_incident, &high_incident);
            debug_assert_eq!(shared.len(), 2);
            let shared = [shared[0], shared[1]];
            let mut opposite = [0_u32; 2];
            for (slot, &triangle) in shared.iter().enumerate() {
                let state = triangles.get(triangle);
                state.active = false;
                opposite[slot] = state
                    .indices
                    .into_iter()
                    .find(|&vertex| vertex != collapse.low && vertex != collapse.high)
                    .expect("a collapsed triangle has an opposite vertex");
            }
            let sources = [triangles.get(shared[0]).source, triangles.get(shared[1]).source];
            let removals = sources.map(|source_triangle| SimplifyTriangleRemoval {
                source_triangle,
                accepted_collapse: (first_collapse + position) as u32,
                reason: SimplifyTriangleRemovalReason::CollapsedEdge {
                    representative_edge: [collapse.low, collapse.high],
                },
            });
            for &triangle in &high_incident {
                if !shared.contains(&triangle) {
                    for vertex in &mut triangles.get(triangle).indices {
                        if *vertex == collapse.high {
                            *vertex = collapse.low;
                        }
                    }
                }
            }
            *low_incident = sorted_union_without(low_incident, &high_incident, &shared);
            let removed = vertices.get(high);
            removed.active = false;
            let (high_quadric, high_provenance) = (removed.quadric, removed.provenance_node);
            let survivor = vertices.get(low);
            survivor.position = collapse.point;
            survivor.quadric = survivor.quadric + high_quadric;
            let blend = if interpolate {
                let blend = ProvenanceBlend {
                    left: survivor.provenance_node,
                    right: high_provenance,
                    right_weight: t,
                };
                survivor.provenance_node = source_vertex_count + first_blend + position;
                if let Some(values) = &normals {
                    let right = *values.get(high);
                    let left = values.get(low);
                    *left = (1.0 - t) * *left + t * right;
                }
                if let Some(values) = &tangents {
                    let right = *values.get(high);
                    let left = values.get(low);
                    let previous = *left;
                    for axis in 0..4 {
                        left[axis] = (1.0 - t) * previous[axis] + t * right[axis];
                    }
                }
                if let Some(values) = &tex_coords {
                    let right = *values.get(high);
                    let left = values.get(low);
                    for axis in 0..2 {
                        left[axis] = (1.0 - t) * left[axis] + t * right[axis];
                    }
                }
                if let Some(values) = &colors {
                    let right = *values.get(high);
                    let left = values.get(low);
                    for axis in 0..4 {
                        left[axis] = (1.0 - t) * left[axis] + t * right[axis];
                    }
                }
                Some(blend)
            } else {
                None
            };
            *parents.get(high) = low;
            *dirty.get(low) = round;
            touched[high].store(round, Atomic::Relaxed);
            for &triangle in low_incident.iter() {
                for vertex in triangles.get(triangle).indices {
                    touched[vertex as usize].store(round, Atomic::Relaxed);
                }
            }
            AppliedCollapse {
                removals,
                opposite,
                blend,
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives;

    fn parallel(ratio: f32) -> MeshSimplifyOptions {
        MeshSimplifyOptions {
            strategy: SimplifyStrategy::ParallelIndependentSet,
            ..MeshSimplifyOptions::triangle_ratio(ratio)
        }
    }

    fn wavy_grid(w: u32, h: u32) -> Mesh {
        Mesh::new(
            (0..h)
                .flat_map(|y| {
                    (0..w).map(move |x| {
                        let (u, v) = (x as f32 / w as f32, y as f32 / h as f32);
                        [u, v, 0.08 * (u * 9.0).sin() * (v * 7.0).cos()]
                    })
                })
                .collect(),
            (0..h - 1)
                .flat_map(|y| {
                    (0..w - 1).flat_map(move |x| {
                        let a = y * w + x;
                        [[a, a + 1, a + w], [a + 1, a + w + 1, a + w]]
                    })
                })
                .collect(),
        )
        .unwrap()
    }

    /// A grid with a boundary, a flipped facet, a duplicated facet, a fin
    /// on an interior edge, a degenerate facet and material stripes.
    fn irregular_grid() -> Mesh {
        let base = wavy_grid(150, 120);
        let mut vertices = base.vertices().to_vec();
        let mut triangles = base.triangles().to_vec();
        let flipped = 3_000;
        triangles[flipped].swap(1, 2);
        triangles.push(triangles[9_000]);
        let [a, b, _] = triangles[15_000];
        vertices.push([0.5, 0.5, 0.75]);
        triangles.push([a, b, vertices.len() as u32 - 1]);
        let [p, q, _] = triangles[20_000];
        let pq = [0, 1, 2].map(|axis| {
            (vertices[p as usize][axis] + vertices[q as usize][axis]) * 0.5
        });
        vertices.push(pq);
        triangles.push([p, q, vertices.len() as u32 - 1]);
        let materials = (0..triangles.len() as u32).map(|index| index / 700 % 3).collect();
        Mesh::new_with_attributes(vertices, triangles, MeshAttributes::default(), Some(materials))
            .unwrap()
    }

    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    #[test]
    fn parallel_setup_matches_the_sequential_setup() {
        let options = parallel(0.5);
        let meshes = [
            primitives::deformed_sphere(1.0, 160, 96).unwrap(),
            wavy_grid(150, 120),
            irregular_grid(),
        ];
        for mesh in &meshes {
            let fast = parallel_setup(mesh).expect("fast setup applies");
            let reference = sequential_setup(mesh, options);
            assert_eq!(fast.incident, reference.incident);
            assert_eq!(fast.locked, reference.locked);
            assert_eq!(fast.topology_before, reference.topology_before);
            assert_eq!(fast.constraints, reference.constraints);
        }
        let irregular = sequential_setup(&meshes[2], options).constraints;
        assert!(irregular.boundary_vertices > 0);
        assert!(irregular.non_manifold_vertices > 0);
        assert!(irregular.orientation_conflict_vertices > 0);
        assert!(irregular.material_seam_vertices > 0);
        assert!(irregular.degenerate_facet_vertices > 0);
    }

    thread_local! {
        pub(super) static SEQUENTIAL_OUTPUT: std::cell::Cell<bool> =
            const { std::cell::Cell::new(false) };
    }

    #[test]
    fn concurrent_output_matches_the_sequential_output() {
        let sources = [
            primitives::deformed_sphere(1.0, 160, 96).unwrap(),
            irregular_grid(),
        ];
        for source in &sources {
            for ratio in [0.5, 0.1] {
                let options = parallel(ratio);
                let concurrent = simplify_mesh(source, options).unwrap();
                SEQUENTIAL_OUTPUT.set(true);
                let sequential = simplify_mesh(source, options).unwrap();
                SEQUENTIAL_OUTPUT.set(false);
                assert_eq!(concurrent.mesh, sequential.mesh);
                assert_eq!(concurrent.report, sequential.report);
            }
        }
    }

    #[test]
    fn parallel_strategy_is_independent_of_the_thread_count() {
        let sources = [
            primitives::deformed_sphere(1.0, 64, 40).unwrap(),
            wavy_grid(60, 41),
        ];
        for source in &sources {
            for ratio in [0.5, 0.1] {
                let options = parallel(ratio);
                let reference = simplify_mesh(source, options).unwrap();
                for threads in [1, 3, 8] {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap();
                    let result = pool.install(|| simplify_mesh(source, options)).unwrap();
                    assert_eq!(result.mesh, reference.mesh);
                    assert_eq!(result.report, reference.report);
                }
            }
        }
    }

    #[test]
    fn parallel_strategy_reaches_targets_and_keeps_a_valid_surface() {
        let sphere = primitives::deformed_sphere(1.0, 64, 40).unwrap();
        let grid = wavy_grid(60, 41);
        for (source, closed) in [(&sphere, true), (&grid, false)] {
            for ratio in [0.5, 0.2, 0.05] {
                let result = simplify_mesh(source, parallel(ratio)).unwrap();
                let report = &result.report;
                // Interior collapses remove two triangles: an odd target is
                // missed by one (as in the greedy strategy).
                assert!(
                    report.achieved_triangle_count - report.requested_triangle_count
                        <= usize::from(report.requested_triangle_count % 2 == 1),
                    "{ratio}: {report:?}"
                );
                let topology = result.mesh.topology_report();
                if closed {
                    assert!(topology.is_closed_manifold());
                }
                // Boundaries are preserved exactly.
                assert_eq!(
                    topology.boundary_edges,
                    report.topology_before.boundary_edges
                );
                for &[a, b, c] in result.mesh.triangles() {
                    let p = [a, b, c].map(|v| result.mesh.vertices()[v as usize]);
                    assert!(!exact::is_degenerate(p));
                }
                // Provenance covers every source vertex.
                assert!(report.source_vertex_to_output.iter().all(Option::is_some));
            }
        }
    }

    #[test]
    fn parallel_strategy_rejects_relaxed_policies_and_keeps_greedy_default() {
        let sphere = primitives::deformed_sphere(1.0, 16, 8).unwrap();
        let relaxed = MeshSimplifyOptions {
            boundary: SimplifyBoundaryPolicy::Allow,
            ..parallel(0.5)
        };
        assert!(simplify_mesh(&sphere, relaxed).is_err());
        assert_eq!(
            MeshSimplifyOptions::default().strategy,
            SimplifyStrategy::SequentialGreedy
        );
    }

    #[test]
    fn parallel_strategy_quality_tracks_greedy() {
        let sphere = primitives::deformed_sphere(1.0, 96, 64).unwrap();
        for ratio in [0.5, 0.1] {
            let greedy = simplify_mesh(&sphere, MeshSimplifyOptions::triangle_ratio(ratio)).unwrap();
            let fast = simplify_mesh(&sphere, parallel(ratio)).unwrap();
            let (g, f) = (&greedy.report, &fast.report);
            assert_eq!(g.achieved_triangle_count, f.achieved_triangle_count);
            // The independent-set schedule may pick slightly costlier
            // collapses; it must stay within a small factor of greedy.
            assert!(
                f.maximum_source_vertex_displacement <= 2.0 * g.maximum_source_vertex_displacement,
                "{ratio}: {} vs {}",
                f.maximum_source_vertex_displacement,
                g.maximum_source_vertex_displacement
            );
            let volume = |r: &MeshSimplifyReport| (r.signed_volume_after / r.signed_volume_before - 1.0).abs();
            assert!(volume(f) <= 2.0 * volume(g) + 1.0e-4, "{ratio}: {} vs {}", volume(f), volume(g));
        }
    }
}
