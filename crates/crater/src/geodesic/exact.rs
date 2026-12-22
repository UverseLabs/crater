//! Exact polyhedral geodesic distances for [`super::GeodesicMode::Exact`].
//!
//! # Algorithm
//!
//! Continuous-Dijkstra window propagation of the Chen-Han / ICH family
//! (Chen & Han 1990; Xin & Wang 2009, "Improving Chen and Han's algorithm on
//! the discrete geodesic problem") with the vertex-distance window trimming
//! that VTP (Qin et al. 2016, "Fast and exact discrete geodesic computation
//! based on triangle-oriented wavefront propagation") uses to discard most
//! windows early:
//!
//! - A *window* is an interval `[b0, b1]` of a triangle edge together with the
//!   unfolded position `s` of the vertex its straight geodesics come from (the
//!   *pseudo-source*, a source vertex or a vertex geodesics can pass through)
//!   and that vertex's distance `sigma`. Every point `x` of the interval is
//!   reached by the straight unfolded segment `s -> x` of length
//!   `sigma + |s - x|`.
//! - Windows are processed in increasing order of their minimum distance (a
//!   priority queue), so a pseudo-source vertex is final when its event is
//!   popped. Propagating a window across the next triangle updates the
//!   opposite vertex when it is visible through the interval and creates at
//!   most two child windows on the two exit edges.
//! - Saddle vertices (angle sum at least `2*pi`, flat ones included), boundary
//!   and non-manifold vertices, vertices of degenerate facets and sources are
//!   pseudo-sources: geodesics may pass through them. When such a vertex is
//!   final it walks its incident edges and emits windows across the edges
//!   opposite it. An interior one emits only into its *shadow cone* (Mitchell,
//!   Mount & Papadimitriou 1987): a shortest path through a vertex turns by at
//!   least `pi` on both sides, so it leaves within
//!   `[phi + pi, phi + turn - pi]` of its arrival direction `phi`. Arrival
//!   directions within `TIE_RELATIVE` of the best path each get their cone
//!   (also when found after the vertex was final), widened by `CONE_MARGIN`;
//!   sources, boundary, non-manifold and degenerate-adjacent vertices emit into
//!   their whole fan. Treating a vertex as a pseudo-source is always sound
//!   (every emitted window is a real surface path), so the flat-vertex test is
//!   deliberately conservative.
//! - Trimming: on an edge `(a, b)`, `sigma + |s - x| - d(a) - x` is
//!   non-increasing in `x` (the distance from `a`), so the part of a window
//!   that the straight path from `a` along the edge strictly beats is one
//!   interval next to `a`, found in closed form; likewise for `b`. A strictly
//!   dominated part can never carry a shortest path (it would continue with a
//!   kink and be shortenable), so trimming is exact. The current vertex
//!   distances are always lengths of real paths, so any of their values is a
//!   valid bound. Windows are re-trimmed when popped, against the distances
//!   known by then. A child window whose two endpoints the facet's opposite
//!   corner `c` strictly beats is dropped (with `k = d(c) - sigma >= 0` the
//!   set `|s - x| - |c - x| > k` is convex; ICH's third condition).
//!
//! # Numerics
//!
//! All window geometry is `f64`. Facet geometry is computed once per facet
//! edge from the `f32` input (exactly representable in `f64`). Unfolding is a
//! rigid change of frame per facet crossed, so the pseudo-source position
//! after `k` crossings carries an absolute error of about `c * k * eps * R`
//! (`eps = 2^-53`, `R` the distance to the pseudo-source, `c` a small
//! constant); a vertex distance therefore has a relative error of order
//! `k * eps`, plus the trimming slack `TRIM_RELATIVE` per pruned near-tie. The
//! integration tests check `1e-12` relative agreement with analytic answers
//! (plane, unrolled cylinder, cube unfolding).

use glam::DVec3;

use super::{GeodesicError, GeodesicResult, GraphEdge, edge_key};
use crate::Mesh;

pub(super) const NONE: u32 = u32::MAX;
const NON_MANIFOLD: u32 = u32::MAX - 1;
const VERTEX_EVENT: u32 = 1 << 31;
const NEXT: [usize; 3] = [1, 2, 0];
const PREV: [usize; 3] = [2, 0, 1];
/// Vertices whose angle sum exceeds `2*pi - ANGLE_TOLERANCE` are
/// pseudo-sources (conservative: flat vertices pass geodesics straight
/// through).
const ANGLE_TOLERANCE: f64 = 1.0e-9;
/// Relative slack before a window part counts as dominated (keeps near-ties).
const TRIM_RELATIVE: f64 = 1.0e-12;
/// Relative slack for the opposite vertex being visible through a window.
const VISIBLE_RELATIVE: f64 = 1.0e-12;
/// Paths to a pseudo-source within this relative distance of its best one
/// are ties: every one of them gets its own shadow cone.
const TIE_RELATIVE: f64 = 1.0e-10;
/// Angular margin (radians) added on both sides of a shadow cone.
const CONE_MARGIN: f64 = 1.0e-7;

/// Edge `k` of a facet runs from corner `k` to corner `k + 1`. In its frame
/// that edge is `[0, len]` on the x axis and the opposite corner sits at
/// `(cx, cy)` with `cy > 0`.
#[derive(Clone, Copy, Debug, Default)]
struct SlotGeometry {
    len: f64,
    cx: f64,
    cy: f64,
}

/// Preprocessed facet frames, edge twins and pseudo-source flags.
#[derive(Debug)]
pub(super) struct ExactSurface {
    triangles: Vec<[u32; 3]>,
    geometry: Vec<[SlotGeometry; 3]>,
    /// Per facet edge: `twin << 1 | same_direction`, [`NONE`] for a boundary
    /// (or an edge shared only with degenerate facets) and [`NON_MANIFOLD`].
    twins: Vec<u32>,
    /// Sorted `(slot, group)` for non-manifold slots.
    non_manifold: Vec<(u32, u32)>,
    group_offsets: Vec<u32>,
    group_slots: Vec<u32>,
    pseudo: Vec<bool>,
    /// Pseudo-sources with one closed, consistently oriented fan: they emit
    /// windows only into their shadow cone.
    cone: Vec<bool>,
    /// Total angle around every vertex.
    turn: Vec<f64>,
    /// Per vertex: its active corners `3 * facet + corner` (CSR).
    corner_offsets: Vec<u32>,
    corner_ids: Vec<u32>,
    /// Per corner `3 * facet + corner`: its angle, and for cone vertices the
    /// fan coordinate of its edge towards the previous facet corner.
    corner_angle: Vec<f64>,
    corner_start: Vec<f64>,
    positions: Vec<DVec3>,
    pseudo_count: usize,
}

#[derive(Clone, Copy, Debug)]
struct Window {
    b0: f64,
    b1: f64,
    sx: f64,
    sy: f64,
    sigma: f64,
    slot: u32,
    pseudo: u32,
    root: u32,
}

impl Window {
    #[inline]
    fn clamp_to(&self, x: f64) -> f64 {
        x.clamp(self.b0, self.b1)
    }
}

/// Monotone priority queue of `(key, id)` events (keys are the bit patterns
/// of non-negative `f64` distances, so their order is the distance order).
/// A radix heap: an event lives in the bucket of the highest bit in which its
/// key differs from the last popped key, so a push is O(1) and every event
/// moves down at most 64 buckets over its life. Pops return the smallest
/// `(key, id)`; a key below the last popped one (a rounding artefact) is
/// raised to it, which keeps the same order as processing it immediately.
struct EventQueue {
    buckets: Vec<Vec<(u64, u32)>>,
    last: u64,
    len: usize,
}

impl EventQueue {
    fn new() -> Self {
        Self {
            buckets: (0..65).map(|_| Vec::new()).collect(),
            last: 0,
            len: 0,
        }
    }

    #[inline]
    fn bucket(&self, key: u64) -> usize {
        (64 - (key ^ self.last).leading_zeros()) as usize
    }

    #[inline]
    fn push(&mut self, key: u64, id: u32) {
        let key = key.max(self.last);
        let b = self.bucket(key);
        self.buckets[b].push((key, id));
        self.len += 1;
    }

    #[inline]
    fn pop(&mut self) -> Option<(u64, u32)> {
        if self.len == 0 {
            return None;
        }
        if self.buckets[0].is_empty() {
            let i = (1..65).find(|&i| !self.buckets[i].is_empty()).expect("non-empty queue");
            let items = std::mem::take(&mut self.buckets[i]);
            self.last = items.iter().map(|e| e.0).min().expect("non-empty bucket");
            for &(key, id) in &items {
                let b = self.bucket(key);
                self.buckets[b].push((key, id));
            }
            let mut items = items;
            items.clear();
            self.buckets[i] = items;
        }
        // Bucket 0 holds events whose key equals `last`; pop the smallest id
        // so equal keys are processed in a deterministic order.
        let bucket = &mut self.buckets[0];
        let (at, _) = bucket
            .iter()
            .enumerate()
            .min_by_key(|(_, e)| e.1)
            .expect("non-empty bucket");
        self.len -= 1;
        Some(bucket.swap_remove(at))
    }
}

/// Counters of one exact solve.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExactGeodesicStats {
    /// Vertices treated as pseudo-sources (saddle, flat, boundary,
    /// non-manifold or next to a degenerate facet), sources excluded.
    pub pseudo_source_vertices: usize,
    /// Windows that survived trimming and entered the queue.
    pub windows_queued: u64,
    /// Windows propagated across a facet after re-trimming.
    pub windows_propagated: u64,
    /// Pseudo-source vertices that emitted windows.
    pub vertices_emitted: u64,
    /// Peak number of live windows.
    pub peak_live_windows: usize,
}

/// Per-vertex result of one solve, kept for path extraction.
#[derive(Debug)]
pub(super) struct ExactSolution {
    pub distances: Vec<f64>,
    pub roots: Vec<u32>,
    /// The vertex the final straight segment starts at ([`NONE`] at sources).
    pub parents: Vec<u32>,
    /// The facet edge whose window reached the vertex as the opposite corner,
    /// or [`NONE`] when the final segment runs along a mesh edge.
    pub origin_slots: Vec<u32>,
    /// The unfolded parent in the frame of `origin_slots`.
    pub origin_sources: Vec<[f64; 2]>,
    pub stats: ExactGeodesicStats,
}

impl ExactSurface {
    pub(super) fn new(mesh: &Mesh, degenerate: &[bool]) -> GeodesicResult<Self> {
        let vertex_count = mesh.vertex_count();
        if vertex_count >= VERTEX_EVENT as usize {
            return Err(GeodesicError::IndexCapacityExceeded {
                resource: "exact-mode vertices",
                count: vertex_count,
                maximum_count: u64::from(VERTEX_EVENT),
            });
        }
        let slot_count = mesh.triangle_count() * 3;
        if slot_count >= (NON_MANIFOLD >> 1) as usize {
            return Err(GeodesicError::IndexCapacityExceeded {
                resource: "exact-mode facet edges",
                count: slot_count,
                maximum_count: u64::from(NON_MANIFOLD >> 1),
            });
        }
        let positions: Vec<DVec3> = mesh
            .vertices()
            .iter()
            .map(|&[x, y, z]| DVec3::new(f64::from(x), f64::from(y), f64::from(z)))
            .collect();
        let triangles = mesh.triangles().to_vec();
        let mut pseudo = vec![false; vertex_count];
        let mut angle_sums = vec![0.0_f64; vertex_count];
        let mut corner_angle = vec![0.0_f64; slot_count];
        let mut geometry = vec![[SlotGeometry::default(); 3]; triangles.len()];
        let mut events = Vec::with_capacity(slot_count);
        for (t, tri) in triangles.iter().enumerate() {
            if degenerate[t] {
                for &v in tri {
                    pseudo[v as usize] = true;
                }
                continue;
            }
            for k in 0..3 {
                let a = positions[tri[k] as usize];
                let b = positions[tri[NEXT[k]] as usize];
                let c = positions[tri[PREV[k]] as usize];
                let ab = b - a;
                let ac = c - a;
                let len = ab.length();
                geometry[t][k] = SlotGeometry {
                    len,
                    cx: ab.dot(ac) / len,
                    cy: ab.cross(ac).length() / len,
                };
                let angle = ab.cross(ac).length().atan2(ab.dot(ac));
                corner_angle[3 * t + k] = angle;
                angle_sums[tri[k] as usize] += angle;
                events.push((edge_key(tri[k], tri[NEXT[k]]), (3 * t + k) as u32));
            }
        }
        events.sort_unstable();
        let mut twins = vec![NONE; slot_count];
        let mut non_manifold = Vec::new();
        let mut group_offsets = vec![0_u32];
        let mut group_slots = Vec::new();
        let mut start = 0;
        while start < events.len() {
            let mut end = start + 1;
            while end < events.len() && events[end].0 == events[start].0 {
                end += 1;
            }
            let group = &events[start..end];
            let key = group[0].0;
            match group.len() {
                1 => {
                    pseudo[(key >> 32) as usize] = true;
                    pseudo[key as u32 as usize] = true;
                }
                2 => {
                    let (left, right) = (group[0].1, group[1].1);
                    let same = slot_start(&triangles, left) == slot_start(&triangles, right);
                    twins[left as usize] = right << 1 | u32::from(same);
                    twins[right as usize] = left << 1 | u32::from(same);
                }
                _ => {
                    pseudo[(key >> 32) as usize] = true;
                    pseudo[key as u32 as usize] = true;
                    let id = (group_offsets.len() - 1) as u32;
                    for &(_, slot) in group {
                        twins[slot as usize] = NON_MANIFOLD;
                        non_manifold.push((slot, id));
                        group_slots.push(slot);
                    }
                    group_offsets.push(group_slots.len() as u32);
                }
            }
            start = end;
        }
        non_manifold.sort_unstable();

        // Corner CSR: every active corner of every vertex.
        let mut corner_offsets = vec![0_u32; vertex_count + 1];
        for (t, tri) in triangles.iter().enumerate() {
            if !degenerate[t] {
                for &v in tri {
                    corner_offsets[v as usize + 1] += 1;
                }
            }
        }
        for v in 0..vertex_count {
            corner_offsets[v + 1] += corner_offsets[v];
        }
        let mut fill = corner_offsets.clone();
        let mut corner_ids = vec![0_u32; corner_offsets[vertex_count] as usize];
        for (t, tri) in triangles.iter().enumerate() {
            if degenerate[t] {
                continue;
            }
            for k in 0..3 {
                let v = tri[k] as usize;
                let at = fill[v] as usize;
                corner_ids[at] = (3 * t + k) as u32;
                fill[v] += 1;
            }
        }

        let full_turn = std::f64::consts::TAU - ANGLE_TOLERANCE;
        let mut cone = vec![false; vertex_count];
        let mut corner_start = vec![0.0_f64; slot_count];
        for v in 0..vertex_count {
            let corners = &corner_ids[corner_offsets[v] as usize..corner_offsets[v + 1] as usize];
            if corners.is_empty() {
                continue;
            }
            let forced = pseudo[v];
            let fan = if forced {
                Fan::Open
            } else {
                walk_fan(&triangles, &twins, v as u32, corners)
            };
            if matches!(fan, Fan::Open) || angle_sums[v] >= full_turn {
                pseudo[v] = true;
            }
            if let (false, true, Fan::Oriented(order)) = (forced, pseudo[v], fan) {
                cone[v] = true;
                let mut start = 0.0;
                for corner in order {
                    corner_start[corner as usize] = start;
                    start += corner_angle[corner as usize];
                }
            }
        }
        let pseudo_count = pseudo.iter().filter(|&&flag| flag).count();
        Ok(Self {
            triangles,
            geometry,
            twins,
            non_manifold,
            group_offsets,
            group_slots,
            pseudo,
            cone,
            turn: angle_sums,
            corner_offsets,
            corner_ids,
            corner_angle,
            corner_start,
            positions,
            pseudo_count,
        })
    }

    /// Exact multi-source distances; `sources` are validated, sorted and
    /// deduplicated.
    pub(super) fn solve(&self, adjacency: &[Vec<GraphEdge>], sources: &[u32]) -> ExactSolution {
        let n = self.positions.len();
        let mut solver = Solver {
            surface: self,
            adjacency,
            dist: vec![f64::INFINITY; n],
            roots: vec![NONE; n],
            parents: vec![NONE; n],
            origin_slots: vec![NONE; n],
            origin_sources: vec![[0.0; 2]; n],
            emitted: vec![false; n],
            arcs: vec![[0.0, -1.0]; n],
            apex: vec![[f64::INFINITY, 0.0]; self.triangles.len() * 3],
            heap: EventQueue::new(),
            windows: Vec::new(),
            free: Vec::new(),
            stats: ExactGeodesicStats {
                pseudo_source_vertices: self.pseudo_count,
                ..ExactGeodesicStats::default()
            },
        };
        for &source in sources {
            let v = source as usize;
            solver.dist[v] = 0.0;
            solver.roots[v] = source;
            solver.heap.push(0, VERTEX_EVENT | source);
        }
        solver.run();
        let mut stats = solver.stats;
        stats.pseudo_source_vertices -= sources.iter().filter(|&&s| self.pseudo[s as usize]).count();
        ExactSolution {
            distances: solver.dist,
            roots: solver.roots,
            parents: solver.parents,
            origin_slots: solver.origin_slots,
            origin_sources: solver.origin_sources,
            stats,
        }
    }

    fn twin_candidates(&self, slot: usize, out: &mut Vec<(usize, bool)>) {
        out.clear();
        let twin = self.twins[slot];
        if twin == NONE {
            return;
        }
        if twin != NON_MANIFOLD {
            out.push(((twin >> 1) as usize, twin & 1 == 1));
            return;
        }
        let at = self
            .non_manifold
            .binary_search_by_key(&(slot as u32), |&(s, _)| s)
            .expect("non-manifold slot is indexed");
        let group = self.non_manifold[at].1 as usize;
        let start = slot_start(&self.triangles, slot as u32);
        for &other in &self.group_slots
            [self.group_offsets[group] as usize..self.group_offsets[group + 1] as usize]
        {
            if other as usize != slot {
                out.push((other as usize, slot_start(&self.triangles, other) == start));
            }
        }
    }

    fn slot_vertices(&self, slot: usize) -> [u32; 2] {
        let tri = self.triangles[slot / 3];
        [tri[slot % 3], tri[NEXT[slot % 3]]]
    }

    /// Straight-segment trace back from `target` to its source as
    /// `(point, kind, distance)`, target first.
    pub(super) fn trace(
        &self,
        distances: &[f64],
        solution: &ExactSolution,
        target: u32,
    ) -> Option<Vec<TracePoint>> {
        let mut points = vec![TracePoint {
            position: self.positions[target as usize],
            kind: TraceKind::Vertex(target),
            distance: distances[target as usize],
        }];
        let mut v = target as usize;
        let mut budget = 8 * self.triangles.len() + 64;
        loop {
            let parent = solution.parents[v];
            if parent == NONE {
                return (distances[v] == 0.0).then_some(points);
            }
            let slot = solution.origin_slots[v];
            if slot != NONE {
                let [sx, sy] = solution.origin_sources[v];
                let g = self.geometry[slot as usize / 3][slot as usize % 3];
                let xq = (sx + (g.cx - sx) * (-sy) / (g.cy - sy)).clamp(0.0, g.len);
                let sigma = distances[parent as usize];
                if !self.trace_segment(slot as usize, xq, [sx, sy], parent, sigma, &mut points, &mut budget)
                {
                    return None;
                }
            }
            points.push(TracePoint {
                position: self.positions[parent as usize],
                kind: TraceKind::Vertex(parent),
                distance: distances[parent as usize],
            });
            v = parent as usize;
            if budget == 0 {
                return None;
            }
            budget -= 1;
        }
    }

    /// Follows the unfolded straight line from edge point `xq` of `slot`
    /// (source `src` beyond that edge, `y < 0`) until it reaches `parent`.
    #[allow(clippy::too_many_arguments)]
    fn trace_segment(
        &self,
        mut slot: usize,
        mut xq: f64,
        mut src: [f64; 2],
        parent: u32,
        sigma: f64,
        points: &mut Vec<TracePoint>,
        budget: &mut usize,
    ) -> bool {
        let mut candidates = Vec::new();
        loop {
            if *budget == 0 {
                return false;
            }
            *budget -= 1;
            let len = self.geometry[slot / 3][slot % 3].len;
            let [va, vb] = self.slot_vertices(slot);
            let lambda = (xq / len).clamp(0.0, 1.0);
            points.push(TracePoint {
                position: self.positions[va as usize].lerp(self.positions[vb as usize], lambda),
                kind: TraceKind::Edge {
                    vertices: [va, vb],
                    parameter: lambda,
                },
                distance: sigma + ((xq - src[0]).powi(2) + src[1] * src[1]).sqrt(),
            });
            self.twin_candidates(slot, &mut candidates);
            if candidates.is_empty() {
                return false;
            }
            if candidates.len() > 1 {
                let mark = points.len();
                for &(twin, same) in &candidates.clone() {
                    let (x2, s2) = cross_into(len, xq, src, same);
                    if let Some(found) = self.trace_step(twin, x2, s2, parent) {
                        match found {
                            Step::Arrived => return true,
                            Step::Exit(next, x3, s3) => {
                                let mut trial_budget = *budget;
                                if self.trace_segment(next, x3, s3, parent, sigma, points, &mut trial_budget) {
                                    *budget = trial_budget;
                                    return true;
                                }
                                points.truncate(mark);
                            }
                        }
                    }
                }
                return false;
            }
            let (twin, same) = candidates[0];
            let (x2, s2) = cross_into(len, xq, src, same);
            match self.trace_step(twin, x2, s2, parent) {
                None => return false,
                Some(Step::Arrived) => return true,
                Some(Step::Exit(next, x3, s3)) => {
                    slot = next;
                    xq = x3;
                    src = s3;
                }
            }
        }
    }

    /// One facet of a backward trace: entered through `slot` at `xq` with the
    /// source at `src` (`y > 0`, the facet side).
    fn trace_step(&self, slot: usize, xq: f64, src: [f64; 2], parent: u32) -> Option<Step> {
        let t = slot / 3;
        let k = slot % 3;
        let tri = self.triangles[t];
        let g = self.geometry[t][k];
        if g.len == 0.0 {
            return None;
        }
        let c = tri[PREV[k]];
        let (dx, dy) = (src[0] - g.cx, src[1] - g.cy);
        let scale = g.len + src[0].abs() + src[1].abs();
        if c == parent && (dx * dx + dy * dy).sqrt() <= 1.0e-9 * scale {
            return Some(Step::Arrived);
        }
        // Direction q -> src; the opposite corner on its left (side > 0)
        // means the line passes right of it, through edge b -> c.
        let (ux, uy) = (src[0] - xq, src[1]);
        let side = ux * (g.cy) - uy * (g.cx - xq);
        if side <= 0.0 {
            // Exit through edge c -> a (slot PREV[k]); a = origin.
            let lca = self.geometry[t][PREV[k]].len;
            let den = g.cx * uy - g.cy * ux;
            let mu = if den != 0.0 { (xq * uy) / den } else { 1.0 };
            let x3 = ((1.0 - mu.clamp(0.0, 1.0)) * lca).clamp(0.0, lca);
            let s3 = to_left_frame(g, lca, src);
            Some(Step::Exit(3 * t + PREV[k], x3, s3))
        } else {
            // Exit through edge b -> c (slot NEXT[k]).
            let lbc = self.geometry[t][NEXT[k]].len;
            let (ex, ey) = (g.cx - g.len, g.cy);
            let den = ex * uy - ey * ux;
            let nu = if den != 0.0 {
                ((xq - g.len) * uy) / den
            } else {
                1.0
            };
            let x3 = (nu.clamp(0.0, 1.0) * lbc).clamp(0.0, lbc);
            let s3 = to_right_frame(g, lbc, src);
            Some(Step::Exit(3 * t + NEXT[k], x3, s3))
        }
    }
}

enum Step {
    Arrived,
    Exit(usize, f64, [f64; 2]),
}

/// One point of an extracted exact path.
#[derive(Clone, Copy, Debug)]
pub(super) struct TracePoint {
    pub position: DVec3,
    pub kind: TraceKind,
    pub distance: f64,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum TraceKind {
    Vertex(u32),
    Edge { vertices: [u32; 2], parameter: f64 },
}

fn cross_into(len: f64, x: f64, src: [f64; 2], same: bool) -> (f64, [f64; 2]) {
    if same {
        (x, [src[0], -src[1]])
    } else {
        (len - x, [len - src[0], -src[1]])
    }
}

/// `p` from the frame of edge `k` to the frame of edge `PREV[k]` (c -> a).
#[inline]
fn to_left_frame(g: SlotGeometry, lca: f64, p: [f64; 2]) -> [f64; 2] {
    let (ux, uy) = (p[0] - g.cx, p[1] - g.cy);
    let (ex, ey) = (-g.cx / lca, -g.cy / lca);
    [ux * ex + uy * ey, uy * ex - ux * ey]
}

/// `p` from the frame of edge `k` to the frame of edge `NEXT[k]` (b -> c).
#[inline]
fn to_right_frame(g: SlotGeometry, lbc: f64, p: [f64; 2]) -> [f64; 2] {
    let (ux, uy) = (p[0] - g.len, p[1]);
    let (ex, ey) = ((g.cx - g.len) / lbc, g.cy / lbc);
    [ux * ex + uy * ey, uy * ex - ux * ey]
}

fn slot_start(triangles: &[[u32; 3]], slot: u32) -> u32 {
    triangles[slot as usize / 3][slot as usize % 3]
}

enum Fan {
    /// Not one closed fan of manifold edges.
    Open,
    /// One closed fan with an orientation conflict.
    Closed,
    /// One closed, consistently oriented fan, corners in walking order (each
    /// corner's edge to the next facet corner is the following corner's edge
    /// to its previous facet corner).
    Oriented(Vec<u32>),
}

/// Walks the corners around `v` across manifold edges.
fn walk_fan(triangles: &[[u32; 3]], twins: &[u32], v: u32, corners: &[u32]) -> Fan {
    let first = corners[0] as usize;
    let mut order = vec![first as u32];
    let mut oriented = true;
    // Leave corner `first` through its outgoing edge (v -> next).
    let mut exit = first;
    for count in 1..=corners.len() {
        let twin = twins[exit];
        if twin == NONE || twin == NON_MANIFOLD {
            return Fan::Open;
        }
        oriented &= twin & 1 == 0;
        let other = (twin >> 1) as usize;
        let (t2, k2) = (other / 3, other % 3);
        let corner = if triangles[t2][k2] == v { k2 } else { NEXT[k2] };
        if triangles[t2][corner] != v {
            return Fan::Open;
        }
        if 3 * t2 + corner == first {
            return match (count == corners.len(), oriented) {
                (false, _) => Fan::Open,
                (true, false) => Fan::Closed,
                (true, true) => Fan::Oriented(order),
            };
        }
        order.push((3 * t2 + corner) as u32);
        // The corner's two edges are `corner` (outgoing) and `PREV[corner]`
        // (incoming); leave through the one not entered.
        exit = if k2 == corner {
            3 * t2 + PREV[corner]
        } else {
            3 * t2 + corner
        };
    }
    Fan::Open
}

struct Solver<'a> {
    surface: &'a ExactSurface,
    adjacency: &'a [Vec<GraphEdge>],
    dist: Vec<f64>,
    roots: Vec<u32>,
    parents: Vec<u32>,
    origin_slots: Vec<u32>,
    origin_sources: Vec<[f64; 2]>,
    emitted: Vec<bool>,
    /// Per pseudo-source: `[start, width]` fan coordinates of the directions
    /// its tied shortest paths arrive from (width < 0: none recorded).
    arcs: Vec<[f64; 2]>,
    /// Per facet edge (slot): the shortest path to the opposite corner found
    /// through that edge so far, `[length, edge coordinate it crosses at]`
    /// (one-angle-two-sides pruning).
    apex: Vec<[f64; 2]>,
    heap: EventQueue,
    windows: Vec<Window>,
    free: Vec<u32>,
    stats: ExactGeodesicStats,
}

impl Solver<'_> {
    fn run(&mut self) {
        while let Some((_, id)) = self.heap.pop() {
            if id & VERTEX_EVENT != 0 {
                let v = (id & !VERTEX_EVENT) as usize;
                if self.emitted[v] {
                    continue;
                }
                self.emitted[v] = true;
                self.emit_vertex(v);
            } else {
                let window = self.windows[id as usize];
                self.free.push(id);
                self.propagate(window);
            }
        }
    }

    fn emit_vertex(&mut self, v: usize) {
        self.stats.vertices_emitted += 1;
        let d = self.dist[v];
        let root = self.roots[v];
        let adjacency = self.adjacency;
        for edge in &adjacency[v] {
            self.relax(edge.target as usize, d + edge.length, root, v as u32, NONE, [0.0; 2]);
        }
        let [start, width] = self.arcs[v];
        if self.surface.cone[v] && width >= 0.0 {
            self.emit_cone(v, start, width, d, root);
        } else {
            self.emit_all(v, d, root);
        }
    }

    /// Windows across the edge opposite `v` in every incident facet.
    fn emit_all(&mut self, v: usize, d: f64, root: u32) {
        let surface = self.surface;
        for &corner in
            &surface.corner_ids[surface.corner_offsets[v] as usize..surface.corner_offsets[v + 1] as usize]
        {
            let slot = 3 * (corner as usize / 3) + NEXT[corner as usize % 3];
            let g = surface.geometry[slot / 3][slot % 3];
            self.emit(slot, 0.0, g.len, g.cx, g.cy, d, v as u32, root);
        }
    }

    /// Windows into the shadow of arrival directions `[start, start + width]`
    /// (fan coordinates): a shortest path through `v` turns by at least `pi`
    /// on both sides, so it leaves within `[phi + pi, phi + turn - pi]`.
    fn emit_cone(&mut self, v: usize, start: f64, width: f64, d: f64, root: u32) {
        let surface = self.surface;
        let turn = surface.turn[v];
        let cone_start = start + std::f64::consts::PI - CONE_MARGIN;
        let cone_width = width + turn - std::f64::consts::TAU + 2.0 * CONE_MARGIN;
        if cone_width >= turn {
            self.emit_all(v, d, root);
            return;
        }
        if cone_width <= 0.0 {
            return;
        }
        for &corner in
            &surface.corner_ids[surface.corner_offsets[v] as usize..surface.corner_offsets[v + 1] as usize]
        {
            let corner = corner as usize;
            let alpha = surface.corner_angle[corner];
            // The corner spans [o, o + alpha] relative to the cone start.
            let o = (surface.corner_start[corner] - cone_start).rem_euclid(turn);
            for shift in [0.0, turn] {
                let lo = (o - shift).max(0.0);
                let hi = (o - shift + alpha).min(cone_width);
                if hi > lo {
                    // Local angles from the corner's edge to its previous
                    // facet corner; the opposite edge starts at the next one.
                    let (l0, l1) = (lo - (o - shift), hi - (o - shift));
                    let slot = 3 * (corner / 3) + NEXT[corner % 3];
                    let g = surface.geometry[slot / 3][slot % 3];
                    let x0 = ray_hit(g, alpha - l1, alpha);
                    let x1 = ray_hit(g, alpha - l0, alpha);
                    self.emit(slot, x0, x1, g.cx, g.cy, d, v as u32, root);
                }
            }
        }
    }

    /// Fan coordinate of the direction from `v` (the corner opposite `slot`)
    /// towards `src` (in the frame of `slot`).
    fn window_direction(&self, slot: usize, src: [f64; 2]) -> f64 {
        let surface = self.surface;
        let (t, k) = (slot / 3, slot % 3);
        let g = surface.geometry[t][k];
        let corner = 3 * t + PREV[k];
        let (bx, by) = (g.len - g.cx, -g.cy);
        let (ux, uy) = (src[0] - g.cx, src[1] - g.cy);
        // The corner turns clockwise (in this frame) from `b - c` to `a - c`.
        let angle = (ux * by - uy * bx).atan2(bx * ux + by * uy);
        surface.corner_start[corner] + angle.clamp(0.0, surface.corner_angle[corner])
    }

    /// Fan coordinate of the edge from `v` to its neighbour `u`.
    fn edge_direction(&self, v: usize, u: u32) -> Option<f64> {
        let surface = self.surface;
        surface.corner_ids[surface.corner_offsets[v] as usize..surface.corner_offsets[v + 1] as usize]
            .iter()
            .find(|&&corner| {
                surface.triangles[corner as usize / 3][PREV[corner as usize % 3]] == u
            })
            .map(|&corner| surface.corner_start[corner as usize])
    }

    #[inline]
    fn relax(&mut self, v: usize, candidate: f64, root: u32, parent: u32, slot: u32, src: [f64; 2]) {
        let current = self.dist[v];
        let cone = self.surface.cone[v];
        if !cone {
            if self.emitted[v] {
                return;
            }
            if candidate < current || (candidate == current && root < self.roots[v]) {
                self.set(v, candidate, root, parent, slot, src);
                if self.surface.pseudo[v] {
                    self.heap.push(candidate.to_bits(), VERTEX_EVENT | v as u32);
                }
            }
            return;
        }
        let tie = TIE_RELATIVE * current;
        if candidate > current + tie {
            return;
        }
        let direction = if slot != NONE {
            Some(self.window_direction(slot as usize, src))
        } else {
            self.edge_direction(v, parent)
        };
        if self.emitted[v] {
            // A tied shortest path found after `v` was final: its shadow,
            // unless that direction was already emitted.
            let [start, width] = self.arcs[v];
            let turn = self.surface.turn[v];
            match direction {
                Some(phi) if width < 0.0 || (phi - start).rem_euclid(turn) > width => {
                    self.arcs[v] = if width < 0.0 {
                        [phi, 0.0]
                    } else {
                        extend_arc(start, width, phi, turn)
                    };
                    self.emit_cone(v, phi, 0.0, candidate, self.roots[v]);
                }
                Some(_) => {}
                None if width < turn => {
                    self.arcs[v] = [0.0, turn];
                    self.emit_all(v, candidate, self.roots[v]);
                }
                None => {}
            }
            return;
        }
        let [start, width] = self.arcs[v];
        self.arcs[v] = match direction {
            None => [0.0, self.surface.turn[v]],
            Some(phi) if candidate < current - tie || width < 0.0 => [phi, 0.0],
            Some(phi) => extend_arc(start, width, phi, self.surface.turn[v]),
        };
        if candidate < current || (candidate == current && root < self.roots[v]) {
            self.set(v, candidate, root, parent, slot, src);
            self.heap.push(candidate.to_bits(), VERTEX_EVENT | v as u32);
        }
    }

    #[inline]
    fn set(&mut self, v: usize, candidate: f64, root: u32, parent: u32, slot: u32, src: [f64; 2]) {
        self.dist[v] = candidate;
        self.roots[v] = root;
        self.parents[v] = parent;
        self.origin_slots[v] = slot;
        self.origin_sources[v] = src;
    }

    fn propagate(&mut self, mut w: Window) {
        let surface = self.surface;
        let slot = w.slot as usize;
        let (t, k) = (slot / 3, slot % 3);
        let tri = surface.triangles[t];
        let geometry = surface.geometry[t];
        let g = geometry[k];
        if !trim(
            &mut w,
            g.len,
            self.dist[tri[k] as usize],
            self.dist[tri[NEXT[k]] as usize],
        ) {
            return;
        }
        self.stats.windows_propagated += 1;
        let (sx, sy) = (w.sx, w.sy);
        let dy = g.cy - sy;
        let xc = sx + (g.cx - sx) * (-sy) / dy;
        let slack = VISIBLE_RELATIVE * g.len;
        if xc >= w.b0 - slack && xc <= w.b1 + slack {
            let dx = g.cx - sx;
            let candidate = w.sigma + (dx * dx + dy * dy).sqrt();
            self.relax(tri[PREV[k]] as usize, candidate, w.root, w.pseudo, w.slot, [sx, sy]);
        }
        // One angle, two sides: if an earlier window on this edge reaches
        // the corner `c` strictly shorter through the edge point `sp`, every
        // path of this window from the left of `sp` to edge b -> c (and from
        // the right of `sp` to edge c -> a) crosses that path's last segment
        // `sp -> c` at some `y`, where the other path is strictly shorter
        // (`d'(y) + |y c| = d'(c) < d(c) <= d(y) + |y c|`). So the left
        // child keeps `x <= min(xc, sp)` and the right child `x >= max(xc, sp)`.
        let (mut left_end, mut right_start) = (xc, xc);
        {
            let at = w.clamp_to(xc);
            let (ax, ay) = (at - sx, sy);
            let (cx, cy) = (g.cx - at, g.cy);
            let through = w.sigma + (ax * ax + ay * ay).sqrt() + (cx * cx + cy * cy).sqrt();
            let tol = TRIM_RELATIVE * (w.sigma + sx.abs() + sy.abs() + g.len);
            let [best, sp] = self.apex[slot];
            if best < through - tol {
                left_end = xc.min(sp);
                right_start = xc.max(sp);
            } else if through < best {
                self.apex[slot] = [through, at];
            }
        }
        if left_end > w.b0 {
            // Left part leaves through edge c -> a (slot PREV[k]).
            let lca = geometry[PREV[k]].len;
            let map = |x: f64| {
                let mu = sy * x / (g.cx * sy + g.cy * (x - sx));
                ((1.0 - mu) * lca).clamp(0.0, lca)
            };
            let end = w.b1.min(left_end);
            let lo = if end >= xc { 0.0 } else { map(end) };
            let hi = map(w.b0);
            let s = to_left_frame(g, lca, [sx, sy]);
            if !self.opposite_dominates(t, PREV[k], lo, hi, s, w.sigma) {
                self.emit(3 * t + PREV[k], lo, hi, s[0], s[1], w.sigma, w.pseudo, w.root);
            }
        }
        if right_start < w.b1 {
            // Right part leaves through edge b -> c (slot NEXT[k]).
            let lbc = geometry[NEXT[k]].len;
            let map = |x: f64| {
                let nu = sy * (x - g.len) / ((g.cx - g.len) * sy + g.cy * (x - sx));
                (nu * lbc).clamp(0.0, lbc)
            };
            let start = w.b0.max(right_start);
            let lo = map(w.b1);
            let hi = if start <= xc { lbc } else { map(start) };
            let s = to_right_frame(g, lbc, [sx, sy]);
            if !self.opposite_dominates(t, NEXT[k], lo, hi, s, w.sigma) {
                self.emit(3 * t + NEXT[k], lo, hi, s[0], s[1], w.sigma, w.pseudo, w.root);
            }
        }
    }

    /// Whether the straight paths from the facet corner opposite exit edge
    /// `j` of facet `t` strictly beat the whole child `[lo, hi]` (source `s`
    /// in that edge's frame). With `k = d(corner) - sigma >= 0` the dominated
    /// set `|s - x| - |corner - x| > k` is convex, so two dominated endpoints
    /// mean a dominated interval (the third ICH filter condition).
    #[inline]
    fn opposite_dominates(&self, t: usize, j: usize, lo: f64, hi: f64, s: [f64; 2], sigma: f64) -> bool {
        let surface = self.surface;
        let d = self.dist[surface.triangles[t][PREV[j]] as usize];
        if d == f64::INFINITY || !(hi > lo) {
            return false;
        }
        let g = surface.geometry[t][j];
        let tol = TRIM_RELATIVE * (sigma + s[0].abs() + s[1].abs() + g.len);
        let k = d - sigma + tol;
        if k < 0.0 {
            return false;
        }
        let excess = |x: f64| {
            let (ax, bx) = (s[0] - x, g.cx - x);
            (ax * ax + s[1] * s[1]).sqrt() - (bx * bx + g.cy * g.cy).sqrt() - k
        };
        excess(lo) > 0.0 && excess(hi) > 0.0
    }

    /// Sends the part `[lo, hi]` of edge `exit` (source `(sx, sy)` in that
    /// edge's frame, on the facet side `y > 0`) into every facet across it.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn emit(&mut self, exit: usize, lo: f64, hi: f64, sx: f64, sy: f64, sigma: f64, pseudo: u32, root: u32) {
        if !(hi > lo) || !(sy > 0.0) {
            return;
        }
        let surface = self.surface;
        let twin = surface.twins[exit];
        if twin == NONE {
            return;
        }
        if twin != NON_MANIFOLD {
            self.enter((twin >> 1) as usize, twin & 1 == 1, lo, hi, sx, sy, sigma, pseudo, root);
            return;
        }
        let mut candidates = Vec::new();
        surface.twin_candidates(exit, &mut candidates);
        for (slot, same) in candidates {
            self.enter(slot, same, lo, hi, sx, sy, sigma, pseudo, root);
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn enter(
        &mut self,
        slot: usize,
        same: bool,
        lo: f64,
        hi: f64,
        sx: f64,
        sy: f64,
        sigma: f64,
        pseudo: u32,
        root: u32,
    ) {
        let surface = self.surface;
        let (t, k) = (slot / 3, slot % 3);
        let len = surface.geometry[t][k].len;
        let (b0, b1, x) = if same {
            (lo, hi, sx)
        } else {
            (len - hi, len - lo, len - sx)
        };
        let mut w = Window {
            b0: b0.max(0.0),
            b1: b1.min(len),
            sx: x,
            sy: -sy,
            sigma,
            slot: slot as u32,
            pseudo,
            root,
        };
        if !(w.b1 > w.b0) {
            return;
        }
        let tri = surface.triangles[t];
        if !trim(
            &mut w,
            len,
            self.dist[tri[k] as usize],
            self.dist[tri[NEXT[k]] as usize],
        ) {
            return;
        }
        let nearest = w.sx.clamp(w.b0, w.b1) - w.sx;
        let key = w.sigma + (nearest * nearest + w.sy * w.sy).sqrt();
        let id = if let Some(id) = self.free.pop() {
            self.windows[id as usize] = w;
            id
        } else {
            self.windows.push(w);
            let live = self.windows.len();
            self.stats.peak_live_windows = self.stats.peak_live_windows.max(live);
            assert!(live < VERTEX_EVENT as usize, "exact geodesic window arena overflow");
            (live - 1) as u32
        };
        self.stats.windows_queued += 1;
        self.heap.push(key.to_bits(), id);
    }
}

/// The smallest arc of a circle of length `turn` covering the arc
/// `[start, start + width]` and the point `phi`.
fn extend_arc(start: f64, width: f64, phi: f64, turn: f64) -> [f64; 2] {
    let offset = (phi - start).rem_euclid(turn);
    if offset <= width {
        return [start, width];
    }
    let forward = offset;
    let backward = width + (turn - offset);
    if forward <= backward {
        [start, forward]
    } else {
        [phi, backward]
    }
}

/// Where the ray from the corner opposite edge `g` (at `(cx, cy)`), turned
/// by `delta` from the direction to the edge start towards its end, meets
/// that edge (`alpha` is the full corner angle).
#[inline]
fn ray_hit(g: SlotGeometry, delta: f64, alpha: f64) -> f64 {
    if delta <= 0.0 {
        return 0.0;
    }
    if delta >= alpha {
        return g.len;
    }
    let (ux, uy) = (-g.cx, -g.cy);
    let (sin, cos) = delta.sin_cos();
    let (dx, dy) = (cos * ux - sin * uy, sin * ux + cos * uy);
    if dy >= 0.0 {
        return g.len;
    }
    (g.cx + g.cy * dx / -dy).clamp(0.0, g.len)
}

/// Removes the parts of `w` that the straight edge paths from the edge's
/// endpoints (distance `da` at `x = 0`, `db` at `x = len`) strictly beat.
/// Returns whether anything is left.
#[inline]
fn trim(w: &mut Window, len: f64, da: f64, db: f64) -> bool {
    let (sx, sy, sigma) = (w.sx, w.sy, w.sigma);
    let sy2 = sy * sy;
    let tol = TRIM_RELATIVE * (sigma + (sx * sx + sy2).sqrt() + len);
    if da < f64::INFINITY {
        // f(x) = |s - x| - x - c is non-increasing; dominated where f > 0.
        let c = da - sigma + tol;
        let f1 = ((w.b1 - sx) * (w.b1 - sx) + sy2).sqrt() - w.b1 - c;
        if f1 > 0.0 {
            return false;
        }
        let f0 = ((w.b0 - sx) * (w.b0 - sx) + sy2).sqrt() - w.b0 - c;
        if f0 > 0.0 {
            let den = 2.0 * (sx + c);
            if den > 0.0 {
                let x = (sx * sx + sy2 - c * c) / den;
                if x > w.b0 {
                    w.b0 = x.min(w.b1);
                }
            }
        }
    }
    if db < f64::INFINITY {
        // g(x) = |s - x| - (len - x) - c is non-decreasing.
        let c = db - sigma + tol;
        let g0 = ((w.b0 - sx) * (w.b0 - sx) + sy2).sqrt() - (len - w.b0) - c;
        if g0 > 0.0 {
            return false;
        }
        let g1 = ((w.b1 - sx) * (w.b1 - sx) + sy2).sqrt() - (len - w.b1) - c;
        if g1 > 0.0 {
            let su = len - sx;
            let den = 2.0 * (su + c);
            if den > 0.0 {
                let x = len - (su * su + sy2 - c * c) / den;
                if x < w.b1 {
                    w.b1 = x.max(w.b0);
                }
            }
        }
    }
    w.b1 > w.b0
}
