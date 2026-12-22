use glam::{DVec3, Vec3};
#[cfg(not(target_arch = "wasm32"))]
use rayon::ThreadPool;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use crate::Mesh;
use crate::exact::sum::ExactSum;
use crate::fast_hash::{U64Map, u64_map_with_capacity, unordered_edge_key};

#[cfg(not(target_arch = "wasm32"))]
const EDGE_SHARD_COUNT: usize = 64;

/// Triangles per task of a parallel exact volume.
#[cfg(not(target_arch = "wasm32"))]
const EXACT_VOLUME_CHUNK: usize = 1 << 14;

/// Meshes with at least this many triangles get the parallel sorted report
/// from [`Mesh::topology_report`] (identical to the sequential one).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const PARALLEL_REPORT_TRIANGLES: usize = 1 << 14;

/// The rayon pool a parallel report runs in: the global one, or a custom one.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
pub(crate) enum TopologyPool<'a> {
    Global,
    Custom(&'a ThreadPool),
}

#[cfg(not(target_arch = "wasm32"))]
impl<'a> From<&'a ThreadPool> for TopologyPool<'a> {
    fn from(pool: &'a ThreadPool) -> Self {
        Self::Custom(pool)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl TopologyPool<'_> {
    fn current_num_threads(self) -> usize {
        match self {
            Self::Global => rayon::current_num_threads(),
            Self::Custom(pool) => pool.current_num_threads(),
        }
    }

    fn install<R: Send>(self, operation: impl FnOnce() -> R + Send) -> R {
        match self {
            Self::Global => operation(),
            Self::Custom(pool) => pool.install(operation),
        }
    }
}

/// Structural diagnostics for an indexed triangle mesh.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TopologyReport {
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub degenerate_triangles: usize,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
    pub orientation_conflicts: usize,
    pub unreferenced_vertices: usize,
    pub signed_volume: f64,
}

#[derive(Clone, Copy, Default)]
struct EdgeUse {
    count: u32,
    direction_balance: i32,
}

impl TopologyReport {
    pub(crate) fn analyze(mesh: &Mesh) -> Self {
        Self::analyze_incidence(mesh, false)
    }

    // Keep the original scratch reservation and initialization on both
    // paths. A certified result only needs the geometry and reference scan.
    #[inline(never)]
    fn analyze_incidence(mesh: &Mesh, opposed: bool) -> Self {
        let mut report = Self {
            vertex_count: mesh.vertex_count(),
            triangle_count: mesh.triangle_count(),
            ..Self::default()
        };
        let edge_hint = mesh.triangle_count().saturating_mul(3) / 2;
        let mut edges: U64Map<EdgeUse> = u64_map_with_capacity(edge_hint);
        let mut referenced = vec![false; mesh.vertex_count()];

        for &[a, b, c] in mesh.triangles() {
            referenced[a as usize] = true;
            referenced[b as usize] = true;
            referenced[c as usize] = true;

            if triangle_is_degenerate(mesh, [a, b, c]) {
                report.degenerate_triangles += 1;
            }
            report.signed_volume += triangle_volume_term(mesh, a, b, c);

            if opposed {
                continue;
            }
            for (from, to) in [(a, b), (b, c), (c, a)] {
                let key = unordered_edge_key(from, to);
                let direction = if from < to { 1 } else { -1 };
                let entry = edges.entry(key).or_default();
                entry.count += 1;
                entry.direction_balance += direction;
            }
        }

        for edge in edges.values() {
            match edge.count {
                1 => report.boundary_edges += 1,
                2 if edge.direction_balance != 0 => report.orientation_conflicts += 1,
                2 => {}
                _ => report.non_manifold_edges += 1,
            }
        }
        report.unreferenced_vertices = referenced.iter().filter(|&&used| !used).count();
        report
    }

    /// The caller must prove every indexed edge has two opposed uses. Unlike
    /// `analyze_certified_closed`, this does not assume nondegenerate geometry
    /// or complete vertex referencing. Preserve the ordinary scalar diagnostic
    /// predicates and signed-volume accumulation order.
    pub(crate) fn analyze_closed_edge_incidence(mesh: &Mesh) -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        if mesh.triangle_count() >= PARALLEL_REPORT_TRIANGLES {
            return Self::analyze_parallel_sorted_incidence(mesh, TopologyPool::Global, true);
        }
        Self::analyze_incidence(mesh, true)
    }

    pub(crate) fn analyze_sorted(mesh: &Mesh) -> Self {
        // One direction bit is packed below the unordered edge key. A mesh
        // large enough to use bit 31 of a vertex index cannot fit in a wasm32
        // address space and is uncommon even on native hosts; preserve the
        // general API by falling back to the hash validator in that case.
        if mesh.vertex_count() >= 1_usize << 31 {
            return Self::analyze(mesh);
        }
        let mut report = Self {
            vertex_count: mesh.vertex_count(),
            triangle_count: mesh.triangle_count(),
            ..Self::default()
        };
        let mut events = Vec::with_capacity(mesh.triangle_count().saturating_mul(3));
        let mut referenced = vec![false; mesh.vertex_count()];

        for &[a, b, c] in mesh.triangles() {
            referenced[a as usize] = true;
            referenced[b as usize] = true;
            referenced[c as usize] = true;
            if triangle_is_degenerate(mesh, [a, b, c]) {
                report.degenerate_triangles += 1;
            }
            report.signed_volume += triangle_volume_term(mesh, a, b, c);

            for (from, to) in [(a, b), (b, c), (c, a)] {
                let key = unordered_edge_key(from, to);
                events.push((key << 1) | u64::from(from > to));
            }
        }
        events.sort_unstable();

        let mut offset = 0;
        while offset < events.len() {
            let key = events[offset] >> 1;
            let mut end = offset + 1;
            let mut direction_balance = if events[offset] & 1 == 0 {
                1_i32
            } else {
                -1_i32
            };
            while end < events.len() && events[end] >> 1 == key {
                direction_balance += if events[end] & 1 == 0 { 1 } else { -1 };
                end += 1;
            }
            match end - offset {
                1 => report.boundary_edges += 1,
                2 if direction_balance != 0 => report.orientation_conflicts += 1,
                2 => {}
                _ => report.non_manifold_edges += 1,
            }
            offset = end;
        }
        report.unreferenced_vertices = referenced.iter().filter(|&&used| !used).count();
        report
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn analyze_parallel<'a>(mesh: &Mesh, pool: impl Into<TopologyPool<'a>>) -> Self {
        let pool = pool.into();
        if pool.current_num_threads() <= 1 || mesh.triangle_count() < 4_096 {
            return Self::analyze(mesh);
        }

        let chunk_count = pool.current_num_threads().saturating_mul(4).max(1);
        let chunk_size = mesh.triangle_count().div_ceil(chunk_count).max(1);
        let chunks = pool.install(|| {
            mesh.triangles()
                .par_chunks(chunk_size)
                .map(|triangles| analyze_triangle_chunk(mesh, triangles))
                .collect::<Vec<_>>()
        });
        let shards = pool.install(|| {
            (0..EDGE_SHARD_COUNT)
                .into_par_iter()
                .map(|shard| analyze_edge_shard(&chunks, shard, mesh.vertex_count()))
                .collect::<Vec<_>>()
        });

        let mut report = Self {
            vertex_count: mesh.vertex_count(),
            triangle_count: mesh.triangle_count(),
            degenerate_triangles: chunks.iter().map(|chunk| chunk.degenerate_triangles).sum(),
            ..Self::default()
        };
        for chunk in &chunks {
            for &term in &chunk.volume_terms {
                report.signed_volume += term;
            }
        }

        let mut referenced_words = vec![0_u64; mesh.vertex_count().div_ceil(u64::BITS as usize)];
        for shard in shards {
            report.boundary_edges += shard.boundary_edges;
            report.non_manifold_edges += shard.non_manifold_edges;
            report.orientation_conflicts += shard.orientation_conflicts;
            for (combined, shard_word) in referenced_words.iter_mut().zip(shard.referenced_words) {
                *combined |= shard_word;
            }
        }
        let referenced_vertices = referenced_words
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum::<usize>();
        report.unreferenced_vertices = mesh.vertex_count().saturating_sub(referenced_vertices);
        report
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn analyze_parallel_sorted<'a>(
        mesh: &Mesh,
        pool: impl Into<TopologyPool<'a>>,
    ) -> Self {
        Self::analyze_parallel_sorted_incidence(mesh, pool.into(), false)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn analyze_parallel_sorted_incidence(
        mesh: &Mesh,
        pool: TopologyPool<'_>,
        opposed: bool,
    ) -> Self {
        if pool.current_num_threads() <= 1 || mesh.triangle_count() < 4_096 {
            return Self::analyze_sorted(mesh);
        }
        if mesh.vertex_count() >= 1_usize << 31 {
            return Self::analyze_parallel(mesh, pool);
        }

        let triangle_count = mesh.triangle_count();
        let mut events = vec![0_u64; triangle_count.saturating_mul(3)];
        let mut volume_terms = vec![0.0_f64; triangle_count];
        let mut degenerate = vec![0_u8; triangle_count];
        pool.install(|| {
            events
                .par_chunks_mut(3)
                .zip(volume_terms.par_iter_mut())
                .zip(degenerate.par_iter_mut())
                .zip(mesh.triangles().par_iter())
                .for_each(|(((edges, volume), degenerate), &[a, b, c])| {
                    *degenerate = u8::from(triangle_is_degenerate(mesh, [a, b, c]));
                    *volume = triangle_volume_term(mesh, a, b, c);
                    if opposed {
                        // Retain the same per-corner scratch. References can
                        // be counted directly without sorting the edge keys.
                        edges.copy_from_slice(&[u64::from(a), u64::from(b), u64::from(c)]);
                        return;
                    }
                    for ((from, to), slot) in [(a, b), (b, c), (c, a)].into_iter().zip(edges) {
                        let key = unordered_edge_key(from, to);
                        *slot = (key << 1) | u64::from(from > to);
                    }
                });
            if !opposed {
                events.par_sort_unstable();
            }
        });

        let mut report = Self {
            vertex_count: mesh.vertex_count(),
            triangle_count,
            degenerate_triangles: degenerate.into_iter().map(usize::from).sum::<usize>(),
            ..Self::default()
        };
        for term in volume_terms {
            report.signed_volume += term;
        }

        let mut referenced_words = vec![0_u64; mesh.vertex_count().div_ceil(u64::BITS as usize)];
        if opposed {
            for vertex in events {
                mark_referenced(&mut referenced_words, vertex as u32);
            }
        } else {
            let mut offset = 0;
            while offset < events.len() {
                let key = events[offset] >> 1;
                let mut end = offset + 1;
                let mut direction_balance = if events[offset] & 1 == 0 {
                    1_i32
                } else {
                    -1_i32
                };
                while end < events.len() && events[end] >> 1 == key {
                    direction_balance += if events[end] & 1 == 0 { 1 } else { -1 };
                    end += 1;
                }
                match end - offset {
                    1 => report.boundary_edges += 1,
                    2 if direction_balance != 0 => report.orientation_conflicts += 1,
                    2 => {}
                    _ => report.non_manifold_edges += 1,
                }
                mark_referenced(&mut referenced_words, (key >> u32::BITS) as u32);
                mark_referenced(&mut referenced_words, key as u32);
                offset = end;
            }
        }
        let referenced_vertices = referenced_words
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum::<usize>();
        report.unreferenced_vertices = mesh.vertex_count().saturating_sub(referenced_vertices);
        report
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn prepared_face_terms(mesh: &Mesh) -> (usize, f64) {
        let terms: Vec<_> = mesh
            .triangles()
            .par_iter()
            .map(|&triangle| mesh.topology_triangle_terms(triangle))
            .collect();
        let mut degenerate = 0;
        let mut volume = 0.0;
        for (is_degenerate, term) in terms {
            degenerate += usize::from(is_degenerate);
            volume += term;
        }
        (degenerate, volume)
    }

    /// The exact signed volume of a Surface Boolean report: the same
    /// per-triangle terms as [`Self::analyze`] ([`triangle_volume_term`]),
    /// summed exactly ([`ExactSum`]) and rounded once. It does not depend on
    /// the triangle order or on how the sum was split, so a certified report
    /// (the materializer's sum over its own chunks) and a full audit give the
    /// same bits (`benchmarks/reports/EXACT_BOOLEAN_DESIGN.md`, Section 25).
    pub(crate) fn exact_signed_volume(mesh: &Mesh) -> f64 {
        let mut volume = ExactSum::new();
        for &[a, b, c] in mesh.triangles() {
            volume.add(triangle_volume_term(mesh, a, b, c));
        }
        volume.value()
    }

    /// [`Self::exact_signed_volume`] on `pool` (the same bits).
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn exact_signed_volume_parallel<'a>(
        mesh: &Mesh,
        pool: impl Into<TopologyPool<'a>>,
    ) -> f64 {
        let pool = pool.into();
        if pool.current_num_threads() <= 1 || mesh.triangle_count() < 4_096 {
            return Self::exact_signed_volume(mesh);
        }
        pool.install(|| {
            mesh.triangles()
                .par_chunks(EXACT_VOLUME_CHUNK)
                .map(|triangles| {
                    let mut volume = ExactSum::new();
                    for &[a, b, c] in triangles {
                        volume.add(triangle_volume_term(mesh, a, b, c));
                    }
                    volume
                })
                .reduce(ExactSum::new, |mut left, right| {
                    left.merge(&right);
                    left
                })
                .value()
        })
    }

    /// Recomputes the final geometry-dependent diagnostics when the Boolean
    /// assembly has already proved that every edge has exactly two opposed
    /// uses. Certification also requires nondegenerate inputs, while every
    /// generated facet has passed this module's scale-relative collinearity
    /// predicate. The compact bake references every emitted vertex, so only
    /// signed volume remains geometry-dependent; it is the exact one
    /// ([`Self::exact_signed_volume`]).
    pub(crate) fn analyze_certified_closed(mesh: &Mesh) -> Self {
        Self {
            vertex_count: mesh.vertex_count(),
            triangle_count: mesh.triangle_count(),
            signed_volume: Self::exact_signed_volume(mesh),
            ..Self::default()
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn analyze_certified_closed_parallel<'a>(
        mesh: &Mesh,
        pool: impl Into<TopologyPool<'a>>,
    ) -> Self {
        Self {
            vertex_count: mesh.vertex_count(),
            triangle_count: mesh.triangle_count(),
            signed_volume: Self::exact_signed_volume_parallel(mesh, pool),
            ..Self::default()
        }
    }

    /// [`Self::analyze_certified_closed`] for a certified closed output
    /// whose triangles may fail the relative-area test (a sliver patch, or
    /// kept source triangles that became slivers on the output's own
    /// coordinates). The degenerate count is the full audit's: the same
    /// predicate on every triangle as [`Self::analyze`]. The signed volume is
    /// the exact one ([`Self::exact_signed_volume`]). Only the edge
    /// matching, which the certificate proved, is skipped.
    pub(crate) fn analyze_certified_closed_with_degenerates(mesh: &Mesh) -> Self {
        let mut report = Self {
            vertex_count: mesh.vertex_count(),
            triangle_count: mesh.triangle_count(),
            ..Self::default()
        };
        let mut volume = ExactSum::new();
        for &[a, b, c] in mesh.triangles() {
            if triangle_is_degenerate(mesh, [a, b, c]) {
                report.degenerate_triangles += 1;
            }
            volume.add(triangle_volume_term(mesh, a, b, c));
        }
        report.signed_volume = volume.value();
        report
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn analyze_certified_closed_with_degenerates_parallel<'a>(
        mesh: &Mesh,
        pool: impl Into<TopologyPool<'a>>,
    ) -> Self {
        let pool = pool.into();
        if pool.current_num_threads() <= 1 || mesh.triangle_count() < 4_096 {
            return Self::analyze_certified_closed_with_degenerates(mesh);
        }
        let (degenerate_triangles, volume) = pool.install(|| {
            mesh.triangles()
                .par_chunks(EXACT_VOLUME_CHUNK)
                .map(|triangles| {
                    let mut volume = ExactSum::new();
                    let mut degenerate = 0_usize;
                    for &[a, b, c] in triangles {
                        degenerate += usize::from(triangle_is_degenerate(mesh, [a, b, c]));
                        volume.add(triangle_volume_term(mesh, a, b, c));
                    }
                    (degenerate, volume)
                })
                .reduce(
                    || (0, ExactSum::new()),
                    |(left_count, mut left), (right_count, right)| {
                        left.merge(&right);
                        (left_count + right_count, left)
                    },
                )
        });
        Self {
            vertex_count: mesh.vertex_count(),
            triangle_count: mesh.triangle_count(),
            degenerate_triangles,
            signed_volume: volume.value(),
            ..Self::default()
        }
    }

    /// Every edge has exactly two triangles that run it in opposite
    /// directions: no open edges, no non-manifold edges, no orientation
    /// conflicts. This is the guarantee of the surface Boolean for closed
    /// inputs. Unlike [`Self::is_closed_manifold`] it allows zero-area
    /// triangles, which rounding constructed points to `f32` can produce
    /// and which do not change ray parity or solid classification.
    pub fn is_closed_oriented(&self) -> bool {
        self.boundary_edges == 0 && self.non_manifold_edges == 0 && self.orientation_conflicts == 0
    }

    /// [`Self::is_closed_oriented`], and no triangle has zero area.
    pub fn is_closed_manifold(&self) -> bool {
        self.degenerate_triangles == 0
            && self.boundary_edges == 0
            && self.non_manifold_edges == 0
            && self.orientation_conflicts == 0
    }

    pub fn absolute_volume(&self) -> f64 {
        self.signed_volume.abs()
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct TopologyChunk {
    directed_edges: [Vec<u64>; EDGE_SHARD_COUNT],
    volume_terms: Vec<f64>,
    degenerate_triangles: usize,
}

#[cfg(not(target_arch = "wasm32"))]
struct TopologyShard {
    boundary_edges: usize,
    non_manifold_edges: usize,
    orientation_conflicts: usize,
    referenced_words: Vec<u64>,
}

#[cfg(not(target_arch = "wasm32"))]
fn analyze_triangle_chunk(mesh: &Mesh, triangles: &[[u32; 3]]) -> TopologyChunk {
    let edge_capacity = triangles.len().saturating_mul(3).div_ceil(EDGE_SHARD_COUNT);
    let mut chunk = TopologyChunk {
        directed_edges: std::array::from_fn(|_| Vec::with_capacity(edge_capacity)),
        volume_terms: Vec::with_capacity(triangles.len()),
        degenerate_triangles: 0,
    };
    for &[a, b, c] in triangles {
        if triangle_is_degenerate(mesh, [a, b, c]) {
            chunk.degenerate_triangles += 1;
        }
        chunk.volume_terms.push(triangle_volume_term(mesh, a, b, c));

        for (from, to) in [(a, b), (b, c), (c, a)] {
            let key = unordered_edge_key(from, to);
            chunk.directed_edges[edge_shard(key)]
                .push((u64::from(from) << u32::BITS) | u64::from(to));
        }
    }
    chunk
}

#[cfg(not(target_arch = "wasm32"))]
fn analyze_edge_shard(
    chunks: &[TopologyChunk],
    shard: usize,
    vertex_count: usize,
) -> TopologyShard {
    let event_count = chunks
        .iter()
        .map(|chunk| chunk.directed_edges[shard].len())
        .sum::<usize>();
    let mut edges: U64Map<EdgeUse> = u64_map_with_capacity(event_count / 2);
    for chunk in chunks {
        for &directed in &chunk.directed_edges[shard] {
            let from = (directed >> u32::BITS) as u32;
            let to = directed as u32;
            let entry = edges.entry(unordered_edge_key(from, to)).or_default();
            entry.count += 1;
            entry.direction_balance += if from < to { 1 } else { -1 };
        }
    }

    let mut result = TopologyShard {
        boundary_edges: 0,
        non_manifold_edges: 0,
        orientation_conflicts: 0,
        referenced_words: vec![0_u64; vertex_count.div_ceil(u64::BITS as usize)],
    };
    for (key, edge) in edges {
        match edge.count {
            1 => result.boundary_edges += 1,
            2 if edge.direction_balance != 0 => result.orientation_conflicts += 1,
            2 => {}
            _ => result.non_manifold_edges += 1,
        }
        mark_referenced(&mut result.referenced_words, (key >> u32::BITS) as u32);
        mark_referenced(&mut result.referenced_words, key as u32);
    }
    result
}

#[cfg(not(target_arch = "wasm32"))]
fn edge_shard(key: u64) -> usize {
    let folded = key ^ (key >> u32::BITS);
    (folded.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) as usize
}

#[cfg(not(target_arch = "wasm32"))]
fn mark_referenced(words: &mut [u64], vertex: u32) {
    let vertex = vertex as usize;
    words[vertex / u64::BITS as usize] |= 1_u64 << (vertex % u64::BITS as usize);
}

/// Tests geometric degeneracy without overflowing or underflowing at any
/// finite f32 mesh scale.
///
/// Sorting the indices makes the arithmetic exactly invariant to a triangle's
/// cyclic or winding permutation. Edge coordinates are promoted before
/// subtraction, then divided by a power of two derived from their largest
/// component. Consequently the normalized cross product and relative-area
/// comparison stay in a small finite f64 range even for minimum-subnormal and
/// maximum-finite f32 coordinates. The longest-edge denominator makes the
/// criterion independent of which corner happens to be written first.
pub(crate) fn triangle_is_degenerate(mesh: &Mesh, triangle: [u32; 3]) -> bool {
    triangle_is_degenerate_in(mesh.vertices(), triangle)
}

/// [`triangle_is_degenerate`] of a triangle over the positions `vertices`.
pub(crate) fn triangle_is_degenerate_in(vertices: &[[f32; 3]], mut triangle: [u32; 3]) -> bool {
    triangle.sort_unstable();
    let [a, b, c] = triangle;
    if a == b || b == c || c == a {
        return true;
    }

    triangle_is_degenerate_coordinates([
        vertices[a as usize],
        vertices[b as usize],
        vertices[c as usize],
    ])
}

/// Tests the same relative-area contract as [`triangle_is_degenerate`] for
/// three finite coordinates that need not belong to a [`Mesh`].
///
/// Coordinates are sorted before evaluation so cyclic, winding, and arbitrary
/// permutations take the identical floating-point path. Edge differences are
/// promoted to f64 and divided by an exact power of two before products are
/// formed, keeping both maximum-finite and minimum-subnormal f32 triangles in
/// a small finite range.
pub(crate) fn triangle_is_degenerate_coordinates(positions: [[f32; 3]; 3]) -> bool {
    scaled_triangle_normal(sorted_by_total_order(positions)).is_none()
}

/// The three positions in ascending lexicographic `f32::total_cmp` order.
/// Each coordinate is compared through the integer that `total_cmp` itself
/// compares, so the order is that of `total_cmp`; positions with equal keys
/// are equal bit for bit, so their relative order does not matter.
fn sorted_by_total_order(positions: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let key = |position: [f32; 3]| {
        position.map(|value| {
            let bits = value.to_bits() as i32;
            bits ^ ((((bits >> 31) as u32) >> 1) as i32)
        })
    };
    let mut keyed = positions.map(|position| (key(position), position));
    if keyed[1].0 < keyed[0].0 {
        keyed.swap(0, 1);
    }
    if keyed[2].0 < keyed[1].0 {
        keyed.swap(1, 2);
    }
    if keyed[1].0 < keyed[0].0 {
        keyed.swap(0, 1);
    }
    keyed.map(|(_, position)| position)
}

#[cfg(test)]
mod total_order_tests {
    use super::sorted_by_total_order;

    /// The sort by integer keys equals the stable sort by `f32::total_cmp`
    /// on special values (zeros of both signs, subnormals, extremes,
    /// infinities, NaNs of both signs) and on ties.
    #[test]
    fn sorted_by_total_order_equals_the_total_cmp_sort() {
        let values = [
            0.0_f32,
            -0.0,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::MIN_POSITIVE,
            1.0,
            -1.0,
            1.5,
            f32::MAX,
            f32::MIN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            -f32::NAN,
        ];
        let reference = |mut positions: [[f32; 3]; 3]| {
            positions.sort_by(|left, right| {
                left.iter()
                    .zip(right)
                    .find_map(|(left, right)| {
                        let ordering = left.total_cmp(right);
                        ordering.is_ne().then_some(ordering)
                    })
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            positions
        };
        let bits = |positions: [[f32; 3]; 3]| positions.map(|position| position.map(f32::to_bits));
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            values[(state % values.len() as u64) as usize]
        };
        for _ in 0..200_000 {
            let positions: [[f32; 3]; 3] = std::array::from_fn(|_| std::array::from_fn(|_| next()));
            assert_eq!(
                bits(sorted_by_total_order(positions)),
                bits(reference(positions)),
                "{positions:?}"
            );
        }
    }
}

/// Per-mesh bounds that let [`SliverMargin::transform_keeps_triangles`]
/// prove, without visiting a triangle, that an affine transform keeps every
/// triangle of the mesh clear of the relative-area test of
/// [`triangle_is_degenerate_coordinates`] (Section 25 of
/// `benchmarks/reports/EXACT_BOOLEAN_DESIGN.md`). Cached per mesh
/// ([`Mesh::sliver_margin`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SliverMargin {
    /// A lower bound of `|n| / L^2` over all triangles, with `n` the cross
    /// product of two edges and `L` the longest edge (0 when a triangle has
    /// no extent or the mesh is empty).
    pub quality: f64,
    /// A lower bound of the longest edge length over all triangles.
    pub longest_edge: f64,
    /// The largest absolute vertex coordinate per axis.
    pub extent: [f64; 3],
}

impl SliverMargin {
    /// Absolute slack of the computed per-triangle quality: the computed
    /// `|n| / L^2` (differences, cross product, norm and quotient in f64 from
    /// f32 inputs) is within about `20 * 2^-53 < 3e-15` of the exact one.
    const QUALITY_SLACK: f64 = 1.0e-13;
    /// Relative slack of every other bound computed here in f64 (each is a
    /// few roundings, `< 1e-15` relative).
    const RELATIVE_SLACK: f64 = 1.0e-12;

    pub(crate) fn of(mesh: &Mesh) -> Self {
        let vertices = mesh.vertices();
        let triangle = |indices: &[u32; 3]| -> (f64, f64) {
            let [p0, p1, p2] =
                indices.map(|index| DVec3::from_array(vertices[index as usize].map(f64::from)));
            let (d1, d2, d3) = (p1 - p0, p2 - p0, p2 - p1);
            let longest_squared = d1
                .length_squared()
                .max(d2.length_squared())
                .max(d3.length_squared());
            if longest_squared == 0.0 {
                return (0.0, 0.0);
            }
            let quality = d1.cross(d2).length() / longest_squared;
            (quality, longest_squared.sqrt())
        };
        let minimum = |left: (f64, f64), right: (f64, f64)| (left.0.min(right.0), left.1.min(right.1));
        let extent = |left: [f64; 3], right: [f64; 3]| {
            [0, 1, 2].map(|axis| left[axis].max(right[axis]))
        };
        let vertex_extent = |vertex: &[f32; 3]| vertex.map(|value| f64::from(value.abs()));
        let triangles = mesh.triangles();
        #[cfg(not(target_arch = "wasm32"))]
        let ((quality, longest_edge), extent) = if triangles.len() >= PARALLEL_REPORT_TRIANGLES {
            rayon::join(
                || {
                    triangles
                        .par_iter()
                        .map(triangle)
                        .reduce(|| (f64::INFINITY, f64::INFINITY), minimum)
                },
                || vertices.par_iter().map(vertex_extent).reduce(|| [0.0; 3], extent),
            )
        } else {
            (
                triangles.iter().map(triangle).fold((f64::INFINITY, f64::INFINITY), minimum),
                vertices.iter().map(vertex_extent).fold([0.0; 3], extent),
            )
        };
        #[cfg(target_arch = "wasm32")]
        let ((quality, longest_edge), extent) = (
            triangles.iter().map(triangle).fold((f64::INFINITY, f64::INFINITY), minimum),
            vertices.iter().map(vertex_extent).fold([0.0; 3], extent),
        );
        if !quality.is_finite() || !longest_edge.is_finite() {
            // An empty mesh: nothing to prove, but keep the bounds harmless.
            return Self {
                quality: 0.0,
                longest_edge: 0.0,
                extent,
            };
        }
        Self {
            quality: (quality - Self::QUALITY_SLACK).max(0.0),
            longest_edge: longest_edge * (1.0 - Self::RELATIVE_SLACK),
            extent,
        }
    }

    /// Whether every triangle of the mesh, with its vertices transformed by
    /// `transform` as the Surface materializer transforms them (glam
    /// `transform_point3` in f32, so `M p + t` with every component rounded),
    /// provably passes the relative-area test
    /// ([`triangle_is_degenerate_coordinates`] is `false`). `false` means
    /// only "not proven": the caller recounts.
    ///
    /// With `M` the linear part, `s >= sigma_max(M)` (Gershgorin on `M^T M`),
    /// `d <= |det M|` and the per-axis rounding bound
    /// `delta_i <= gamma_4 (sum_j |M_ij| P_j + |t_i|) + 4 * 2^-149`
    /// (`P_j` the extent; four roundings per component, `gamma_4 =
    /// 4u / (1 - 4u)`, `u = 2^-24`, plus the subnormal floor), every world
    /// edge is `M e + E` with `|E| <= 2 delta`. Since `(M e1) x (M e2) =
    /// cof(M) (e1 x e2)` and `sigma_min(cof M) = |det M| / sigma_max(M)`, a
    /// triangle with local quality `q` and longest edge `L` has world quality
    /// at least `((d / s) q - 4 s r - 4 r^2) / (s + 2 r)^2` with
    /// `r = delta / L`; that bound grows with `q` and falls with `r`, so the
    /// mesh's `quality` and `longest_edge` bound every triangle. The test
    /// itself compares `|n|^2 > L^4 1e-12` in f64 with a relative error far
    /// below `1e-6`, so a world quality of `1e-6 (1 + 1e-6)` passes it.
    pub(crate) fn transform_keeps_triangles(&self, transform: &glam::Mat4) -> bool {
        const U32: f64 = 1.0 / (1u64 << 24) as f64;
        const GAMMA_4: f64 = 4.0 * U32 / (1.0 - 4.0 * U32);
        // 4 * 2^-149: the rounding floor of four subnormal f32 results.
        const SUBNORMAL_FLOOR: f64 = 4.0 * 1.401_298_464_324_817e-45;
        const THRESHOLD: f64 = 1.0e-6 * (1.0 + 1.0e-6);
        if !(self.quality > 0.0 && self.longest_edge > 0.0) {
            return false;
        }
        let columns = [transform.x_axis, transform.y_axis, transform.z_axis];
        // m[i][j]: row i, column j.
        let m: [[f64; 3]; 3] =
            [0, 1, 2].map(|row| [0, 1, 2].map(|column| f64::from(columns[column][row])));
        let translation = [0, 1, 2].map(|row| f64::from(transform.w_axis[row]));
        if m.iter().flatten().chain(&translation).any(|value| !value.is_finite()) {
            return false;
        }
        // Gershgorin bound of the largest eigenvalue of M^T M.
        let gram = |i: usize, k: usize| (0..3).map(|row| m[row][i] * m[row][k]).sum::<f64>();
        let largest = (0..3)
            .map(|i| (0..3).map(|k| gram(i, k).abs()).sum::<f64>())
            .fold(0.0_f64, f64::max);
        let s = largest.sqrt() * (1.0 + Self::RELATIVE_SLACK);
        let terms = [
            m[0][0] * m[1][1] * m[2][2],
            m[0][1] * m[1][2] * m[2][0],
            m[0][2] * m[1][0] * m[2][1],
            -(m[0][2] * m[1][1] * m[2][0]),
            -(m[0][0] * m[1][2] * m[2][1]),
            -(m[0][1] * m[1][0] * m[2][2]),
        ];
        let determinant = terms.iter().sum::<f64>().abs();
        let magnitude = terms.iter().map(|term| term.abs()).sum::<f64>();
        // Six products of three f32 values and five sums: far below 1e-14.
        let d = determinant - 1.0e-14 * magnitude;
        if !(d > 0.0 && s > 0.0) {
            return false;
        }
        let bounds = [0, 1, 2].map(|row| {
            (0..3)
                .map(|column| m[row][column].abs() * self.extent[column])
                .sum::<f64>()
                + translation[row].abs()
        });
        // Every product and partial sum of the f32 transform stays finite.
        if bounds.iter().any(|&bound| !(bound <= 0.5 * f64::from(f32::MAX))) {
            return false;
        }
        let delta_squared = bounds
            .iter()
            .map(|&bound| {
                let delta = GAMMA_4 * bound * (1.0 + Self::RELATIVE_SLACK) + SUBNORMAL_FLOOR;
                delta * delta
            })
            .sum::<f64>();
        let delta = delta_squared.sqrt() * (1.0 + Self::RELATIVE_SLACK);
        let r = delta / self.longest_edge * (1.0 + Self::RELATIVE_SLACK);
        let numerator = (d / s) * self.quality * (1.0 - Self::RELATIVE_SLACK)
            - 4.0 * s * r * (1.0 + Self::RELATIVE_SLACK)
            - 4.0 * r * r * (1.0 + Self::RELATIVE_SLACK);
        let denominator = (s + 2.0 * r) * (s + 2.0 * r) * (1.0 + Self::RELATIVE_SLACK);
        numerator / denominator > THRESHOLD
    }
}

/// Returns a finite f64 unit normal when the triangle satisfies the shared
/// relative-area contract. The result follows the caller's winding even though
/// degeneracy itself is evaluated in canonical coordinate order.
pub(crate) fn triangle_unit_normal_coordinates(positions: [[f32; 3]; 3]) -> Option<DVec3> {
    if triangle_is_degenerate_coordinates(positions) {
        return None;
    }
    let (normal, _) = scaled_triangle_normal_unchecked(positions)?;
    Some(normal / normal.length())
}

fn scaled_triangle_normal(positions: [[f32; 3]; 3]) -> Option<DVec3> {
    let (normal, longest_squared) = scaled_triangle_normal_unchecked(positions)?;
    let normal_squared = normal.length_squared();
    (normal_squared > longest_squared * longest_squared * 1.0e-12).then_some(normal)
}

fn scaled_triangle_normal_unchecked(positions: [[f32; 3]; 3]) -> Option<(DVec3, f64)> {
    let [pa, pb, pc] = positions.map(|position| DVec3::from_array(position.map(f64::from)));

    let ab = pb - pa;
    let ac = pc - pa;
    let bc = pc - pb;
    let maximum_component = ab.abs().max(ac.abs()).max(bc.abs()).max_element();
    if maximum_component == 0.0 {
        return None;
    }

    // Every nonzero difference of two finite f32 values is a normal f64, so
    // retaining only its exponent produces an exact, finite power-of-two
    // divisor. Avoiding log2/powi also preserves native/Wasm determinism.
    const F64_EXPONENT_MASK: u64 = 0x7ff0_0000_0000_0000;
    let scale = f64::from_bits(maximum_component.to_bits() & F64_EXPONENT_MASK);
    debug_assert!(scale.is_finite() && scale > 0.0);
    let ab = ab / scale;
    let ac = ac / scale;
    let bc = bc / scale;
    let longest_squared = ab
        .length_squared()
        .max(ac.length_squared())
        .max(bc.length_squared());
    Some((ab.cross(ac), longest_squared))
}

pub(crate) fn triangle_volume_term(mesh: &Mesh, a: u32, b: u32, c: u32) -> f64 {
    triangle_volume_term_in(mesh.vertices(), a, b, c)
}

/// [`triangle_volume_term`] of a triangle over the positions `vertices`.
pub(crate) fn triangle_volume_term_in(vertices: &[[f32; 3]], a: u32, b: u32, c: u32) -> f64 {
    // Cyclic permutations describe the same oriented triangle. Rotate to one
    // canonical representation before evaluating the scalar triple product so
    // a harmless index rotation cannot perturb a mesh's reported volume. Do
    // the cross product itself in f64 rather than rounding it through Vec3.
    let [a, b, c] = if a <= b && a <= c {
        [a, b, c]
    } else if b <= c {
        [b, c, a]
    } else {
        [c, a, b]
    };
    let pa = Vec3::from(vertices[a as usize]).as_dvec3();
    let pb = Vec3::from(vertices[b as usize]).as_dvec3();
    let pc = Vec3::from(vertices[c as usize]).as_dvec3();
    pa.dot(pb.cross(pc)) / 6.0
}

#[allow(dead_code)]
fn _assert_vec3_send_sync(_: Vec3) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiny_well_shaped_triangle_is_not_degenerate() {
        let mesh = Mesh::new(
            vec![[0.0, 0.0, 0.0], [4.0e-6, 0.0, 0.0], [0.0, 4.0e-6, 0.0]],
            vec![[0, 1, 2]],
        )
        .unwrap();
        assert_eq!(mesh.topology_report().degenerate_triangles, 0);
    }

    #[test]
    fn collinear_triangle_is_degenerate_at_any_scale() {
        let mesh = Mesh::new(
            vec![[0.0, 0.0, 0.0], [2.0e-6, 0.0, 0.0], [4.0e-6, 0.0, 0.0]],
            vec![[0, 1, 2]],
        )
        .unwrap();
        assert_eq!(mesh.topology_report().degenerate_triangles, 1);
    }

    #[test]
    fn finite_f32_scale_extremes_do_not_overflow_or_underflow_degeneracy() {
        for scale in [f32::from_bits(1), 1.0, f32::MAX] {
            let right_triangle = Mesh::new(
                vec![[0.0, 0.0, 0.0], [scale, 0.0, 0.0], [0.0, scale, 0.0]],
                vec![[0, 1, 2]],
            )
            .unwrap();
            assert_eq!(
                right_triangle.topology_report().degenerate_triangles,
                0,
                "scale={scale:e}"
            );

            let collinear = Mesh::new(
                vec![[0.0, 0.0, 0.0], [scale, scale, 0.0], [0.0, 0.0, 0.0]],
                vec![[0, 1, 2]],
            )
            .unwrap();
            assert_eq!(
                collinear.topology_report().degenerate_triangles,
                1,
                "scale={scale:e}"
            );
        }
    }

    #[test]
    fn relative_degeneracy_is_scale_and_triangle_permutation_invariant() {
        const PERMUTATIONS: [[u32; 3]; 6] = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        for scale in [2.0_f32.powi(-120), 1.0, 2.0_f32.powi(120)] {
            let vertices = vec![
                [0.0, 0.0, 0.0],
                [scale, 0.0, 0.0],
                [0.5 * scale, 1.0e-7 * scale, 0.0],
            ];
            for triangle in PERMUTATIONS {
                let mesh = Mesh::new(vertices.clone(), vec![triangle]).unwrap();
                assert_eq!(
                    mesh.topology_report().degenerate_triangles,
                    1,
                    "scale={scale:e}, triangle={triangle:?}"
                );
            }
        }
    }

    #[test]
    fn all_analysis_strategies_reject_extreme_collinear_closed_shell() {
        let maximum = f32::MAX;
        let mesh = Mesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [0.25 * maximum, 0.25 * maximum, 0.0],
                [0.5 * maximum, 0.5 * maximum, 0.0],
                [maximum, maximum, 0.0],
            ],
            std::iter::repeat_n([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], 1_024)
                .flatten()
                .collect(),
        )
        .unwrap();
        let sequential = TopologyReport::analyze(&mesh);
        assert_eq!(sequential.degenerate_triangles, 4_096);
        assert!(!sequential.is_closed_manifold());
        assert_eq!(TopologyReport::analyze_sorted(&mesh), sequential);

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        assert_eq!(TopologyReport::analyze_parallel(&mesh, &pool), sequential);
        assert_eq!(
            TopologyReport::analyze_parallel_sorted(&mesh, &pool),
            sequential
        );
    }

    #[test]
    fn sharded_parallel_report_is_exactly_sequential() {
        let mesh = crate::primitives::deformed_sphere(1.0, 96, 64).unwrap();
        let sequential = TopologyReport::analyze(&mesh);
        for threads in [2, 3, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            assert_eq!(TopologyReport::analyze_parallel(&mesh, &pool), sequential);
        }
    }

    #[test]
    fn sorted_report_is_exactly_sequential() {
        let mesh = crate::primitives::deformed_sphere(1.0, 96, 64).unwrap();
        assert_eq!(
            TopologyReport::analyze_sorted(&mesh),
            TopologyReport::analyze(&mesh)
        );
    }

    #[test]
    fn parallel_sorted_report_is_exactly_sequential() {
        let mesh = crate::primitives::deformed_sphere(1.0, 96, 64).unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        assert_eq!(
            TopologyReport::analyze_parallel_sorted(&mesh, &pool),
            TopologyReport::analyze(&mesh)
        );
    }

    #[test]
    fn certified_closed_report_preserves_geometry_diagnostics() {
        let mesh = crate::primitives::deformed_sphere(1.0, 96, 64).unwrap();
        let mut expected = TopologyReport::analyze(&mesh);
        assert!(expected.is_closed_manifold());
        // The certified reports carry the exact volume: the audit's terms,
        // summed exactly. At unit scale it is within a few ulps of the
        // audit's triangle-order sum.
        let exact = TopologyReport::exact_signed_volume(&mesh);
        assert!((exact - expected.signed_volume).abs() <= 1.0e-13 * exact.abs());
        expected.signed_volume = exact;
        assert_eq!(TopologyReport::analyze_certified_closed(&mesh), expected);

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        assert_eq!(
            TopologyReport::analyze_certified_closed_parallel(&mesh, &pool),
            expected
        );
        assert_eq!(
            TopologyReport::analyze_certified_closed_with_degenerates_parallel(&mesh, &pool),
            expected
        );
        assert_eq!(
            TopologyReport::analyze_certified_closed_with_degenerates(&mesh),
            expected
        );
    }

    /// The exact volume does not depend on the triangle order, while the
    /// audit's triangle-order sum does when the terms cancel (a model far
    /// from the origin: each term is about the distance times the area).
    #[test]
    fn exact_volume_is_independent_of_the_triangle_order() {
        let sphere = crate::primitives::uv_sphere(1.0, 192, 128).unwrap();
        assert!(sphere.triangle_count() > 2 * EXACT_VOLUME_CHUNK);
        let far: Vec<[f32; 3]> = sphere
            .vertices()
            .iter()
            .map(|v| [v[0] + 1.0e6, v[1] - 7.0e5, v[2] + 3.0e5])
            .collect();
        let forward = Mesh::new(far.clone(), sphere.triangles().to_vec()).unwrap();
        let mut reversed_order = sphere.triangles().to_vec();
        reversed_order.reverse();
        let reversed = Mesh::new(far, reversed_order).unwrap();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let exact = TopologyReport::exact_signed_volume(&forward);
        for candidate in [
            TopologyReport::exact_signed_volume(&reversed),
            TopologyReport::exact_signed_volume_parallel(&forward, &pool),
            TopologyReport::exact_signed_volume_parallel(&reversed, &pool),
        ] {
            assert_eq!(candidate.to_bits(), exact.to_bits());
        }
        assert_ne!(
            TopologyReport::analyze(&forward).signed_volume.to_bits(),
            TopologyReport::analyze(&reversed).signed_volume.to_bits(),
            "the triangle-order sums should differ at this offset"
        );
    }

    /// Whenever the sliver margin proves a transform clear, no transformed
    /// triangle (glam `transform_point3`, as the materializer emits it) fails
    /// the relative-area test; the proof holds for everyday poses and fails
    /// where slivers really appear (far translations of fine meshes,
    /// near-singular scales).
    #[test]
    fn sliver_margin_proof_contains_every_transformed_triangle() {
        use glam::{Mat4, Quat};
        let fine = crate::primitives::uv_sphere(1.0, 96, 64).unwrap();
        let cube = crate::primitives::cube(1.0).unwrap();
        let thin = crate::primitives::uv_sphere(1.0, 512, 6).unwrap();
        // One triangle of local quality 3e-6, just above the 1e-6 test.
        let sliver = Mesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 3.0e-6, 0.0]],
            vec![[0, 1, 2]],
        )
        .unwrap();
        let mut state: u64 = 0x51_1e7e_5eed;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) as f32
        };
        let mut transforms = vec![Mat4::IDENTITY];
        for _ in 0..80 {
            let magnitude = [0.0, 1.0e-3, 1.0, 1.0e2, 1.0e4, 1.0e5, 1.0e6][(next() * 7.0) as usize % 7];
            let translation = Vec3::new(next() - 0.5, next() - 0.5, next() - 0.5) * magnitude;
            let axis = Vec3::new(next() - 0.5, next() - 0.5, next() - 0.5).normalize_or_zero();
            let rotation = Quat::from_axis_angle(
                if axis == Vec3::ZERO { Vec3::Z } else { axis },
                (next() - 0.5) * 7.0,
            );
            let scale = match (next() * 6.0) as usize % 6 {
                0 => Vec3::ONE,
                1 => Vec3::splat([1.0e-20, 1.0e-3, 1.0e3, 1.0e20][(next() * 4.0) as usize % 4]),
                2 => Vec3::new(1.0, 1.0e-3, 1.0e3),
                3 => Vec3::new(1.0, 1.0, 1.0e-7),
                4 => Vec3::new(-1.0, 1.0, 1.0),
                _ => Vec3::new(1.0 + 1.0e-6, 1.0, 1.0),
            };
            transforms.push(Mat4::from_scale_rotation_translation(scale, rotation, translation));
        }
        let (mut proven, mut unproven, mut unproven_with_slivers) = (0, 0, 0);
        for mesh in [&fine, &cube, &thin, &sliver] {
            let margin = SliverMargin::of(mesh);
            assert_eq!(mesh.sliver_margin(), margin);
            for transform in &transforms {
                let degenerate = mesh
                    .triangles()
                    .iter()
                    .filter(|triangle| {
                        triangle_is_degenerate_coordinates(triangle.map(|vertex| {
                            transform
                                .transform_point3(Vec3::from_array(mesh.vertices()[vertex as usize]))
                                .to_array()
                        }))
                    })
                    .count();
                if margin.transform_keeps_triangles(transform) {
                    proven += 1;
                    assert_eq!(degenerate, 0, "{margin:?} {transform:?}");
                } else {
                    unproven += 1;
                    unproven_with_slivers += usize::from(degenerate > 0);
                }
            }
        }
        for mesh in [&fine, &cube, &thin] {
            assert!(mesh.sliver_margin().transform_keeps_triangles(&Mat4::IDENTITY));
        }
        eprintln!("sliver margin: proven {proven}, unproven {unproven} ({unproven_with_slivers} with slivers)");
        assert!(proven > 100 && unproven > 0 && unproven_with_slivers > 0);
    }

    #[test]
    fn sharded_parallel_report_preserves_pathological_diagnostics() {
        let mesh = Mesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 0.0],
                [5.0, 5.0, 5.0],
            ],
            std::iter::repeat_n([0, 1, 2], 1_365)
                .chain(std::iter::repeat_n([1, 0, 3], 1_365))
                .chain(std::iter::repeat_n([0, 1, 4], 1_365))
                .chain(std::iter::once([4, 4, 4]))
                .collect(),
        )
        .unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();

        assert_eq!(
            TopologyReport::analyze_parallel(&mesh, &pool),
            TopologyReport::analyze(&mesh)
        );
        assert_eq!(
            TopologyReport::analyze_sorted(&mesh),
            TopologyReport::analyze(&mesh)
        );
        assert_eq!(
            TopologyReport::analyze_parallel_sorted(&mesh, &pool),
            TopologyReport::analyze(&mesh)
        );
    }

    #[test]
    fn signed_volume_is_exactly_invariant_to_cyclic_triangle_indices() {
        let vertices = vec![[1.1, 0.2, 0.3], [0.4, 1.3, 0.5], [0.6, 0.7, 1.5]];
        let volumes = [[0, 1, 2], [1, 2, 0], [2, 0, 1]].map(|triangle| {
            let mesh = Mesh::new(vertices.clone(), vec![triangle]).unwrap();
            TopologyReport::analyze(&mesh).signed_volume
        });

        assert_eq!(volumes[0], volumes[1]);
        assert_eq!(volumes[1], volumes[2]);
        let reversed = Mesh::new(vertices, vec![[0, 2, 1]]).unwrap();
        assert_eq!(
            TopologyReport::analyze(&reversed).signed_volume,
            -volumes[0]
        );
    }
}
