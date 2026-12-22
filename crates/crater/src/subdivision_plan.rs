//! Parallel construction of the immutable GPU subdivision plan.
//!
//! The plan is the one [`super::subdivide_mesh`] derives: unique edges in
//! first-occurrence order (triangle order, then the `ab`, `bc`, `ca` slots),
//! every triangle's three edge indices and, in Loop mode, every output
//! vertex's stencil. It is built from sorted buckets instead of a hash map:
//! every directed edge slot is bucketed by its lower endpoint, each bucket is
//! sorted by (higher endpoint, slot), and the first slot of each group fixes
//! the edge's index through a prefix sum over slots.
//!
//! Loop stencils are stored compactly for the GPU in one `u32` array:
//! - `[0, n]`: absolute offsets of each source vertex's sorted stencil
//!   sources (the vertex itself included);
//! - `[n + 1, 3n + 1)`: the vertex's `(own weight, neighbor weight)` bits;
//! - the stencil sources;
//! - from `edge_opposites_base`: per edge, the two opposite vertices of an
//!   interior edge, or [`MIDPOINT_RULE`] twice for the midpoint rule.
//!
//! The GPU kernels expand the four edge-point entries and consolidate equal
//! sources exactly as `consolidate_contributions` does.

use std::sync::atomic::{AtomicU8, AtomicU32, Ordering::Relaxed};

use rayon::prelude::*;

use super::{LoopBoundaryRule, LoopIrregularRule, MeshSubdivisionOptions, SubdivisionScheme};
use crate::topology::triangle_is_degenerate_coordinates;
use crate::Error;

/// Why a plan could not be built: the CPU's subdivision error, or a failed
/// allocation of the named array.
#[derive(Debug)]
pub(crate) enum PlanError {
    Mesh(Error),
    Allocation(&'static str),
}

impl From<Error> for PlanError {
    fn from(error: Error) -> Self {
        Self::Mesh(error)
    }
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Mesh(error) => error.fmt(formatter),
            Self::Allocation(resource) => {
                write!(formatter, "could not allocate the {resource}")
            }
        }
    }
}

type Result<T> = std::result::Result<T, PlanError>;

/// `count` copies of `value`, or an allocation error naming `resource`.
fn filled<T: Clone>(count: usize, value: T, resource: &'static str) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| PlanError::Allocation(resource))?;
    values.resize(count, value);
    Ok(values)
}

/// Edge-opposite marker of an edge point that uses the endpoint midpoint.
pub(crate) const MIDPOINT_RULE: u32 = u32::MAX;

/// Vertices per parallel work item.
const VERTEX_CHUNK: usize = 2048;
/// Triangles per parallel work item.
const TRIANGLE_CHUNK: usize = 4096;
/// Slots per prefix-sum chunk.
const SLOT_CHUNK: usize = 1 << 16;
/// Plans of fewer triangles run on the calling thread: handing work to the
/// rayon pool costs more than they take, and stalls on a busy host.
const PARALLEL_MIN_TRIANGLES: usize = 1 << 15;

pub(crate) struct SubdivisionPlan {
    /// Sorted `[low, high]` endpoints in first-occurrence order.
    pub(crate) edges: Vec<[u32; 2]>,
    pub(crate) triangle_edges: Vec<[u32; 3]>,
    /// Loop stencils, `None` in midpoint mode.
    pub(crate) loop_stencils: Option<Vec<u32>>,
    /// Index of the first edge-opposite pair in `loop_stencils`.
    pub(crate) edge_opposites_base: usize,
}

/// Raw pointer for parallel writes of disjoint indices.
#[derive(Clone, Copy)]
struct Shared<T>(*mut T, usize);

// SAFETY: every user writes each index from exactly one worker and reads
// nothing through the pointer; the owning vector outlives the joined loop.
unsafe impl<T: Send> Send for Shared<T> {}
// SAFETY: as above.
unsafe impl<T: Send> Sync for Shared<T> {}

impl<T> Shared<T> {
    fn new(slice: &mut [T]) -> Self {
        Self(slice.as_mut_ptr(), slice.len())
    }

    /// # Safety
    /// No other worker may access `index` during the parallel loop.
    unsafe fn write(self, index: usize, value: T) {
        assert!(index < self.1, "plan write out of bounds");
        // SAFETY: in bounds, and the caller guarantees exclusive access.
        unsafe { self.0.add(index).write(value) }
    }
}

fn atomic_zeros<T: Default + Send>(
    parallel: bool,
    count: usize,
    resource: &'static str,
) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| PlanError::Allocation(resource))?;
    if parallel {
        values.par_extend((0..count).into_par_iter().map(|_| T::default()));
    } else {
        values.extend((0..count).map(|_| T::default()));
    }
    Ok(values)
}

/// Increments `counter`, returning its previous value. On the calling
/// thread a plain load and store replace the locked read-modify-write.
fn bump(parallel: bool, counter: &AtomicU32) -> u32 {
    if parallel {
        counter.fetch_add(1, Relaxed)
    } else {
        let value = counter.load(Relaxed);
        counter.store(value + 1, Relaxed);
        value
    }
}

/// `body` of every item, on the rayon pool when `parallel`.
fn run<T: Send>(parallel: bool, items: Vec<T>, body: impl Fn(T) + Sync + Send) {
    if parallel {
        items.into_par_iter().for_each(body);
    } else {
        items.into_iter().for_each(body);
    }
}

/// `0..count` in ranges of `chunk`.
fn ranges(count: usize, chunk: usize) -> Vec<std::ops::Range<usize>> {
    (0..count.div_ceil(chunk))
        .map(|index| index * chunk..((index + 1) * chunk).min(count))
        .collect()
}

/// Exclusive prefix sum of `counts`, with the total appended.
fn offsets_of(counts: &[AtomicU32], resource: &'static str) -> Result<Vec<u32>> {
    let mut offsets = Vec::new();
    offsets
        .try_reserve_exact(counts.len() + 1)
        .map_err(|_| PlanError::Allocation(resource))?;
    let mut total = 0_u32;
    for count in counts {
        offsets.push(total);
        total = total
            .checked_add(count.load(Relaxed))
            .ok_or_else(|| Error::InvalidOutput("subdivision plan exceeds u32 indexing".into()))?;
    }
    offsets.push(total);
    Ok(offsets)
}

/// Splits `values` at `offsets[range]` into one slice per chunk of
/// `VERTEX_CHUNK` vertices, paired with the chunk's first vertex.
fn vertex_chunks<'a, T>(values: &'a mut [T], offsets: &[u32]) -> Vec<(usize, &'a mut [T])> {
    let vertices = offsets.len() - 1;
    let mut chunks = Vec::with_capacity(vertices.div_ceil(VERTEX_CHUNK));
    let mut rest = values;
    let mut first = 0;
    while first < vertices {
        let last = (first + VERTEX_CHUNK).min(vertices);
        let length = (offsets[last] - offsets[first]) as usize;
        let (chunk, tail) = rest.split_at_mut(length);
        chunks.push((first, chunk));
        rest = tail;
        first = last;
    }
    chunks
}

const BOUNDARY: u8 = 0;
const INTERIOR: u8 = 1;
const IRREGULAR: u8 = 2;

/// Per-vertex stencil kinds of the first Loop pass.
const SINGLE: u8 = 0;
const BOUNDARY_SMOOTH: u8 = 1;
const VALENCE: u8 = 2;
const IRREGULAR_SINGLE: u8 = 3;

pub(crate) fn subdivision_plan(
    positions: &[[f32; 3]],
    triangles: &[[u32; 3]],
    options: MeshSubdivisionOptions,
) -> Result<SubdivisionPlan> {
    let parallel = triangles.len() >= PARALLEL_MIN_TRIANGLES;
    subdivision_plan_on(positions, triangles, options, parallel)
}

/// [`subdivision_plan`] on the rayon pool or, without `parallel`, on the
/// calling thread.
fn subdivision_plan_on(
    positions: &[[f32; 3]],
    triangles: &[[u32; 3]],
    options: MeshSubdivisionOptions,
    parallel: bool,
) -> Result<SubdivisionPlan> {
    let vertex_count = positions.len();
    let slot_count = triangles
        .len()
        .checked_mul(3)
        .filter(|&count| u32::try_from(count).is_ok())
        .ok_or_else(|| Error::InvalidOutput("subdivision edge slots exceed u32".into()))?;
    let loop_mode = options.scheme == SubdivisionScheme::Loop;
    let triangle_ranges = ranges(triangles.len(), TRIANGLE_CHUNK);
    let vertex_ranges = ranges(vertex_count, VERTEX_CHUNK);

    // Bucket every slot by its lower endpoint as (higher endpoint, slot).
    let cursors: Vec<AtomicU32> =
        atomic_zeros(parallel, vertex_count, "subdivision bucket cursors")?;
    run(parallel, triangle_ranges.clone(), |range| {
        for triangle in &triangles[range] {
            for slot in 0..3 {
                let (from, to) = (triangle[slot], triangle[(slot + 1) % 3]);
                bump(parallel, &cursors[from.min(to) as usize]);
            }
        }
    });
    let bucket_offsets = offsets_of(&cursors, "subdivision bucket offsets")?;
    run(parallel, vertex_ranges.clone(), |range| {
        for vertex in range {
            cursors[vertex].store(bucket_offsets[vertex], Relaxed);
        }
    });
    let mut buckets = filled(slot_count, 0_u64, "subdivision edge buckets")?;
    let shared_buckets = Shared::new(&mut buckets);
    run(parallel, triangle_ranges.clone(), |range| {
        for triangle_index in range {
            let triangle = triangles[triangle_index];
            for slot in 0..3 {
                let (from, to) = (triangle[slot], triangle[(slot + 1) % 3]);
                let position = bump(parallel, &cursors[from.min(to) as usize]);
                let key = (u64::from(from.max(to)) << 32) | (triangle_index * 3 + slot) as u64;
                // SAFETY: each cursor increment yields a distinct position.
                unsafe { shared_buckets.write(position as usize, key) };
            }
        }
    });
    drop(cursors);

    // Sort each bucket and mark the first slot of every (low, high) group.
    let mut ranks = filled(slot_count, 0_u32, "subdivision edge ranks")?;
    let shared_ranks = Shared::new(&mut ranks);
    run(
        parallel,
        vertex_chunks(&mut buckets, &bucket_offsets),
        |(first_vertex, chunk)| {
            let base = bucket_offsets[first_vertex];
            let last_vertex = (first_vertex + VERTEX_CHUNK).min(vertex_count);
            for vertex in first_vertex..last_vertex {
                let begin = (bucket_offsets[vertex] - base) as usize;
                let end = (bucket_offsets[vertex + 1] - base) as usize;
                let bucket = &mut chunk[begin..end];
                bucket.sort_unstable();
                let mut previous = None;
                for &key in bucket.iter() {
                    let high = key >> 32;
                    if previous != Some(high) {
                        // SAFETY: every slot is in exactly one bucket.
                        unsafe { shared_ranks.write(key as u32 as usize, 1) };
                        previous = Some(high);
                    }
                }
            }
        },
    );

    // First-occurrence marks to edge indices: exclusive prefix over slots.
    let sum = |chunk: &[u32]| chunk.iter().sum::<u32>();
    let chunk_totals: Vec<u32> = if parallel {
        ranks.par_chunks(SLOT_CHUNK).map(sum).collect()
    } else {
        ranks.chunks(SLOT_CHUNK).map(sum).collect()
    };
    let mut chunk_bases = Vec::with_capacity(chunk_totals.len());
    let mut edge_count = 0_u32;
    for total in chunk_totals {
        chunk_bases.push(edge_count);
        edge_count += total;
    }
    run(
        parallel,
        ranks.chunks_mut(SLOT_CHUNK).zip(chunk_bases).collect(),
        |(chunk, mut next)| {
            for value in chunk {
                let first = *value;
                *value = next;
                next += first;
            }
        },
    );
    let edge_count = edge_count as usize;

    let degenerate_of = |&triangle: &[u32; 3]| triangle_degenerate(positions, triangle);
    let mut degenerate: Vec<bool> = Vec::new();
    if loop_mode {
        degenerate
            .try_reserve_exact(triangles.len())
            .map_err(|_| PlanError::Allocation("subdivision degenerate-triangle flags"))?;
        if parallel {
            degenerate.par_extend(
                triangles
                    .par_iter()
                    .with_min_len(TRIANGLE_CHUNK)
                    .map(degenerate_of),
            );
        } else {
            degenerate.extend(triangles.iter().map(degenerate_of));
        }
    }

    // Every group: its edge, the triangles' edge slots and (Loop) the
    // edge's class, first two incident triangles and opposite vertices.
    let mut edges = filled(edge_count, [0_u32; 2], "subdivision edge plan")?;
    let mut triangle_edges =
        filled(triangles.len(), [0_u32; 3], "subdivision triangle-edge plan")?;
    let (mut classes, mut incident, mut opposites) = if loop_mode {
        (
            filled(edge_count, BOUNDARY, "Loop edge classes")?,
            filled(edge_count, [0_u32; 2], "Loop edge incidence")?,
            filled(edge_count, [MIDPOINT_RULE; 2], "Loop edge opposites")?,
        )
    } else {
        (Vec::new(), Vec::new(), Vec::new())
    };
    let irregular: Vec<AtomicU8> = if loop_mode {
        atomic_zeros(parallel, vertex_count, "Loop irregular-vertex flags")?
    } else {
        Vec::new()
    };
    let shared_edges = Shared::new(&mut edges);
    let shared_slots = Shared::new(triangle_edges.as_flattened_mut());
    let shared_classes = Shared::new(&mut classes);
    let shared_incident = Shared::new(&mut incident);
    let shared_opposites = Shared::new(&mut opposites);
    run(
        parallel,
        vertex_chunks(&mut buckets, &bucket_offsets),
        |(first_vertex, chunk)| {
            let base = bucket_offsets[first_vertex];
            let last_vertex = (first_vertex + VERTEX_CHUNK).min(vertex_count);
            for vertex in first_vertex..last_vertex {
                let begin = (bucket_offsets[vertex] - base) as usize;
                let end = (bucket_offsets[vertex + 1] - base) as usize;
                let bucket = &chunk[begin..end];
                let mut group = 0;
                while group < bucket.len() {
                    let high = (bucket[group] >> 32) as u32;
                    let mut group_end = group + 1;
                    while group_end < bucket.len() && (bucket[group_end] >> 32) as u32 == high {
                        group_end += 1;
                    }
                    let slots = &bucket[group..group_end];
                    let edge = ranks[slots[0] as u32 as usize];
                    // SAFETY: one group per edge and one edge per slot.
                    unsafe {
                        shared_edges.write(edge as usize, [vertex as u32, high]);
                        for &key in slots {
                            shared_slots.write(key as u32 as usize, edge);
                        }
                    }
                    if loop_mode {
                        let low = vertex as u32;
                        let touches_degenerate = slots
                            .iter()
                            .any(|&key| degenerate[key as u32 as usize / 3]);
                        let class = if low == high || touches_degenerate || slots.len() > 2 {
                            IRREGULAR
                        } else if slots.len() == 2 {
                            INTERIOR
                        } else {
                            BOUNDARY
                        };
                        if class == IRREGULAR {
                            irregular[low as usize].store(1, Relaxed);
                            irregular[high as usize].store(1, Relaxed);
                        }
                        let use_of = |key: u64| {
                            let slot = key as u32 as usize;
                            (slot / 3, triangles[slot / 3][(slot % 3 + 2) % 3])
                        };
                        let (first_triangle, first_opposite) = use_of(slots[0]);
                        let (second_triangle, second_opposite) =
                            slots.get(1).map_or((first_triangle, 0), |&key| use_of(key));
                        // SAFETY: one group per edge.
                        unsafe {
                            shared_classes.write(edge as usize, class);
                            shared_incident.write(
                                edge as usize,
                                [first_triangle as u32, second_triangle as u32],
                            );
                            if class == INTERIOR {
                                shared_opposites
                                    .write(edge as usize, [first_opposite, second_opposite]);
                            }
                        }
                    }
                    group = group_end;
                }
            }
        },
    );
    drop(buckets);
    drop(ranks);
    if !loop_mode {
        return Ok(SubdivisionPlan {
            edges,
            triangle_edges,
            loop_stencils: None,
            edge_opposites_base: 0,
        });
    }

    run(parallel, triangle_ranges, |range| {
        for (triangle, &is_degenerate) in triangles[range.clone()].iter().zip(&degenerate[range]) {
            if is_degenerate {
                for &vertex in triangle {
                    irregular[vertex as usize].store(1, Relaxed);
                }
            }
        }
    });

    // Vertex-to-edge incidence over non-self edges, as (neighbor, edge).
    let edge_ranges = ranges(edge_count, TRIANGLE_CHUNK);
    let cursors: Vec<AtomicU32> =
        atomic_zeros(parallel, vertex_count, "Loop adjacency cursors")?;
    run(parallel, edge_ranges.clone(), |range| {
        for &[low, high] in &edges[range] {
            if low != high {
                bump(parallel, &cursors[low as usize]);
                bump(parallel, &cursors[high as usize]);
            }
        }
    });
    let adjacency_offsets = offsets_of(&cursors, "Loop adjacency offsets")?;
    run(parallel, vertex_ranges, |range| {
        for vertex in range {
            cursors[vertex].store(adjacency_offsets[vertex], Relaxed);
        }
    });
    let mut adjacency = filled(
        adjacency_offsets[vertex_count] as usize,
        0_u64,
        "Loop vertex adjacency",
    )?;
    let shared_adjacency = Shared::new(&mut adjacency);
    run(parallel, edge_ranges, |range| {
        for edge in range {
            let [low, high] = edges[edge];
            if low != high {
                for (vertex, neighbor) in [(low, high), (high, low)] {
                    let position = bump(parallel, &cursors[vertex as usize]);
                    // SAFETY: each cursor increment yields a distinct position.
                    unsafe {
                        shared_adjacency.write(
                            position as usize,
                            (u64::from(neighbor) << 32) | edge as u64,
                        );
                    }
                }
            }
        }
    });
    drop(cursors);

    // First pass: every source vertex's stencil kind, length and weights.
    let mut kinds = filled(vertex_count, SINGLE, "Loop stencil kinds")?;
    let mut lengths = filled(vertex_count, 1_u32, "Loop stencil lengths")?;
    let mut weights = filled(vertex_count, [1.0_f32.to_bits(), 0], "Loop stencil weights")?;
    let work: Vec<_> = vertex_chunks(&mut adjacency, &adjacency_offsets)
        .into_iter()
        .zip(kinds.chunks_mut(VERTEX_CHUNK))
        .zip(lengths.chunks_mut(VERTEX_CHUNK))
        .zip(weights.chunks_mut(VERTEX_CHUNK))
        .map(|((((first_vertex, chunk), kinds), lengths), weights)| {
            (first_vertex, chunk, kinds, lengths, weights)
        })
        .collect();
    run(
        parallel,
        work,
        |(first_vertex, chunk, kinds, lengths, weights)| {
            let base = adjacency_offsets[first_vertex];
            for local in 0..kinds.len() {
                let vertex = first_vertex + local;
                let begin = (adjacency_offsets[vertex] - base) as usize;
                let end = (adjacency_offsets[vertex + 1] - base) as usize;
                let around = &mut chunk[begin..end];
                around.sort_unstable();
                let (kind, length, weight) = vertex_stencil(
                    vertex as u32,
                    around,
                    irregular[vertex].load(Relaxed) != 0,
                    Fans {
                        triangles,
                        triangle_edges: &triangle_edges,
                        classes: &classes,
                        incident: &incident,
                    },
                    options.loop_boundary,
                );
                kinds[local] = kind;
                lengths[local] = length;
                weights[local] = weight;
            }
        },
    );
    if options.loop_irregular == LoopIrregularRule::Reject
        && let Some(vertex) = kinds.iter().position(|&kind| kind == IRREGULAR_SINGLE)
    {
        return Err(Error::InvalidOutput(format!(
            "Loop subdivision encountered an irregular locus at source vertex {vertex}"
        ))
        .into());
    }

    // Second pass: the offsets, weights, sorted sources and edge opposites.
    let header = vertex_count
        .checked_mul(3)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| Error::InvalidOutput("subdivision plan exceeds u32 indexing".into()))?;
    let mut source_offsets = Vec::new();
    source_offsets
        .try_reserve_exact(vertex_count + 1)
        .map_err(|_| PlanError::Allocation("Loop stencil offsets"))?;
    let mut total = header;
    for &length in &lengths {
        source_offsets.push(total);
        total += length as usize;
    }
    source_offsets.push(total);
    let edge_opposites_base = total;
    let plan_length = edge_count
        .checked_mul(2)
        .and_then(|opposites| total.checked_add(opposites))
        .filter(|&length| u32::try_from(length).is_ok())
        .ok_or_else(|| Error::InvalidOutput("subdivision plan exceeds u32 indexing".into()))?;
    let mut plan = filled(plan_length, 0_u32, "Loop stencil plan")?;
    let (head, tail) = plan.split_at_mut(header);
    let (offset_section, weight_section) = head.split_at_mut(vertex_count + 1);
    for (slot, &offset) in offset_section.iter_mut().zip(&source_offsets) {
        *slot = offset as u32;
    }
    weight_section.copy_from_slice(weights.as_flattened());
    let (source_section, opposite_section) = tail.split_at_mut(edge_opposites_base - header);
    opposite_section.copy_from_slice(opposites.as_flattened());
    let mut source_chunks = Vec::with_capacity(vertex_count.div_ceil(VERTEX_CHUNK));
    let mut rest = source_section;
    let mut first_vertex = 0;
    while first_vertex < vertex_count {
        let last_vertex = (first_vertex + VERTEX_CHUNK).min(vertex_count);
        let length = source_offsets[last_vertex] - source_offsets[first_vertex];
        let (chunk, remainder) = rest.split_at_mut(length);
        source_chunks.push((first_vertex, chunk));
        rest = remainder;
        first_vertex = last_vertex;
    }
    run(parallel, source_chunks, |(first_vertex, chunk)| {
        let base = source_offsets[first_vertex];
        let last_vertex = (first_vertex + VERTEX_CHUNK).min(vertex_count);
        for vertex in first_vertex..last_vertex {
            let output =
                &mut chunk[source_offsets[vertex] - base..source_offsets[vertex + 1] - base];
            let begin = adjacency_offsets[vertex] as usize;
            let end = adjacency_offsets[vertex + 1] as usize;
            let around = &adjacency[begin..end];
            let own = vertex as u32;
            match kinds[vertex] {
                BOUNDARY_SMOOTH => merge_sorted(
                    own,
                    around
                        .iter()
                        .filter(|&&key| classes[key as u32 as usize] == BOUNDARY)
                        .map(|&key| (key >> 32) as u32),
                    output,
                ),
                VALENCE => merge_sorted(own, around.iter().map(|&key| (key >> 32) as u32), output),
                _ => output[0] = own,
            }
        }
    });
    Ok(SubdivisionPlan {
        edges,
        triangle_edges,
        loop_stencils: Some(plan),
        edge_opposites_base,
    })
}

/// `own` inserted into the ascending `others`, written to `output`.
fn merge_sorted(own: u32, others: impl Iterator<Item = u32>, output: &mut [u32]) {
    let mut written = 0;
    let mut placed = false;
    for other in others {
        if !placed && own < other {
            output[written] = own;
            written += 1;
            placed = true;
        }
        output[written] = other;
        written += 1;
    }
    if !placed {
        output[written] = own;
        written += 1;
    }
    debug_assert_eq!(written, output.len());
}

/// As `triangle_is_degenerate` on a mesh with these positions.
fn triangle_degenerate(positions: &[[f32; 3]], mut triangle: [u32; 3]) -> bool {
    triangle.sort_unstable();
    let [a, b, c] = triangle;
    if a == b || b == c || c == a {
        return true;
    }
    let corners = [
        positions[a as usize],
        positions[b as usize],
        positions[c as usize],
    ];
    clearly_degenerate(corners).unwrap_or_else(|| triangle_is_degenerate_coordinates(corners))
}

/// `triangle_is_degenerate_coordinates` without its canonical sort, when
/// the area test is clear by a relative margin of 1e-6.
///
/// That test asks whether |ab × ac|² > 1e-12 · (longest edge²)². In any
/// corner order (and at any power-of-two scale) the f64 edge vectors of f32
/// corners are rounded at most once, so each normal component is off by a
/// few ulps of longest², and the squared lengths by a few ulps: both sides
/// move by under 1e-8 of the threshold, relatively, far inside the margin.
/// f32 coordinates keep every term in the normal f64 range. Undecided
/// triangles (and coincident corners) take the exact test.
fn clearly_degenerate(corners: [[f32; 3]; 3]) -> Option<bool> {
    let [a, b, c] = corners.map(|corner| corner.map(f64::from));
    let difference =
        |from: [f64; 3], to: [f64; 3]| [to[0] - from[0], to[1] - from[1], to[2] - from[2]];
    let (ab, ac, bc) = (difference(a, b), difference(a, c), difference(b, c));
    let length_squared = |v: [f64; 3]| v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    let longest = length_squared(ab).max(length_squared(ac)).max(length_squared(bc));
    let normal = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    let threshold = longest * longest * 1.0e-12;
    let area = length_squared(normal);
    if area > threshold * (1.0 + 1.0e-6) {
        Some(false)
    } else if area < threshold * (1.0 - 1.0e-6) {
        Some(true)
    } else {
        None
    }
}

/// The edge structure that triangle fans around a vertex are walked on.
#[derive(Clone, Copy)]
struct Fans<'a> {
    triangles: &'a [[u32; 3]],
    triangle_edges: &'a [[u32; 3]],
    classes: &'a [u8],
    incident: &'a [[u32; 2]],
}

/// One source vertex's stencil as `subdivide_mesh` decides it, from its
/// `(neighbor, edge)` incidence sorted by neighbor.
fn vertex_stencil(
    vertex: u32,
    around: &[u64],
    marked_irregular: bool,
    fans: Fans<'_>,
    boundary_rule: LoopBoundaryRule,
) -> (u8, u32, [u32; 2]) {
    let classes = fans.classes;
    const SINGLE_STENCIL: (u8, u32, [u32; 2]) = (SINGLE, 1, [0x3f80_0000, 0]);
    const IRREGULAR_STENCIL: (u8, u32, [u32; 2]) = (IRREGULAR_SINGLE, 1, [0x3f80_0000, 0]);
    if marked_irregular {
        return IRREGULAR_STENCIL;
    }
    // Every edge here is a boundary or interior edge: any other class
    // marked this vertex irregular, so no incident triangle is degenerate.
    let boundary = around
        .iter()
        .filter(|&&key| classes[key as u32 as usize] == BOUNDARY)
        .count();
    if boundary != 0 && boundary != 2 {
        return IRREGULAR_STENCIL;
    }
    if !fan_is_connected(vertex, around, boundary, fans) {
        return IRREGULAR_STENCIL;
    }
    if boundary == 2 {
        return match boundary_rule {
            LoopBoundaryRule::Preserve => SINGLE_STENCIL,
            LoopBoundaryRule::Smooth => {
                (BOUNDARY_SMOOTH, 3, [0.75_f32.to_bits(), 0.125_f32.to_bits()])
            }
        };
    }
    if around.is_empty() {
        return SINGLE_STENCIL;
    }
    let valence = around.len() as f32;
    let beta = if around.len() == 3 {
        3.0 / 16.0
    } else {
        3.0 / (8.0 * valence)
    };
    let own = 1.0 - valence * beta;
    (
        VALENCE,
        around.len() as u32 + 1,
        [own.to_bits(), beta.to_bits()],
    )
}

/// Whether the triangles around a vertex form one fan through its interior
/// edges, as `fan_is_connected` over the vertex's incident triangles.
///
/// Every edge in `around` is a boundary or interior edge and no incident
/// triangle is degenerate (both checked by the caller), so each incident
/// triangle has exactly two distinct edges at the vertex, and the triangles
/// linked by interior edges form disjoint cycles, or paths ending at the
/// `boundary` edges. One walk from a path end (or any edge without
/// boundary edges) covers its component; the fan is connected exactly when
/// the walk visits all `interior + boundary / 2` incident triangles.
fn fan_is_connected(vertex: u32, around: &[u64], boundary: usize, fans: Fans<'_>) -> bool {
    let triangle_count = around.len() - boundary / 2;
    if triangle_count <= 1 {
        return true;
    }
    let start = if boundary == 0 {
        around[0] as u32
    } else {
        around
            .iter()
            .map(|&key| key as u32)
            .find(|&edge| fans.classes[edge as usize] == BOUNDARY)
            .expect("a boundary edge")
    };
    let (mut edge, mut triangle) = (start, fans.incident[start as usize][0]);
    for visited in 1..=triangle_count {
        // The triangle's other edge at the vertex.
        let corners = fans.triangles[triangle as usize];
        let corner = corners
            .iter()
            .position(|&corner| corner == vertex)
            .expect("an incident triangle holds the vertex");
        let slots = fans.triangle_edges[triangle as usize];
        let (before, after) = (slots[(corner + 2) % 3], slots[corner]);
        edge = if before == edge { after } else { before };
        if edge == start || fans.classes[edge as usize] != INTERIOR {
            // Back at the start of a cycle, or at a path's other end.
            return visited == triangle_count;
        }
        let [first, second] = fans.incident[edge as usize];
        triangle = if first == triangle { second } else { first };
    }
    // More steps than incident triangles: impossible on valid incidence.
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Mesh, primitives};

    /// The plan's stencils as the CSR of `stencil_plan`.
    fn expanded(plan: &SubdivisionPlan, vertex_count: usize) -> (Vec<u32>, Vec<[u32; 2]>) {
        let stencils = plan.loop_stencils.as_ref().unwrap();
        let mut offsets = vec![0];
        let mut entries = Vec::new();
        for vertex in 0..vertex_count {
            let (begin, end) = (stencils[vertex] as usize, stencils[vertex + 1] as usize);
            let own = stencils[vertex_count + 1 + 2 * vertex];
            let other = stencils[vertex_count + 2 + 2 * vertex];
            for &source in &stencils[begin..end] {
                entries.push([source, if source as usize == vertex { own } else { other }]);
            }
            offsets.push(entries.len() as u32);
        }
        for (edge, &[low, high]) in plan.edges.iter().enumerate() {
            let at = plan.edge_opposites_base + 2 * edge;
            let [first, second] = [stencils[at], stencils[at + 1]];
            let contributions = if first == MIDPOINT_RULE {
                super::super::consolidate_contributions([(low, 0.5), (high, 0.5)])
            } else {
                super::super::consolidate_contributions([
                    (low, 3.0 / 8.0),
                    (high, 3.0 / 8.0),
                    (first, 1.0 / 8.0),
                    (second, 1.0 / 8.0),
                ])
            };
            entries.extend(
                contributions
                    .iter()
                    .map(|entry| [entry.source_vertex, entry.weight.to_bits()]),
            );
            offsets.push(entries.len() as u32);
        }
        (offsets, entries)
    }

    fn grid(width: u32, height: u32) -> Mesh {
        let mut vertices = Vec::new();
        for y in 0..=height {
            for x in 0..=width {
                let (fx, fy) = (x as f32 * 0.1, y as f32 * 0.1);
                vertices.push([fx, fy, (fx * 3.0).sin() * (fy * 2.0).cos() * 0.2]);
            }
        }
        let stride = width + 1;
        let mut triangles = Vec::new();
        for y in 0..height {
            for x in 0..width {
                let a = y * stride + x;
                triangles.push([a, a + 1, a + stride + 1]);
                triangles.push([a, a + stride + 1, a + stride]);
            }
        }
        Mesh::new(vertices, triangles).unwrap()
    }

    /// Deterministic soups over few vertices: repeated, flipped and
    /// degenerate triangles, non-manifold edges and isolated vertices.
    fn soup(seed: u64, vertices: u32, triangles: usize) -> Mesh {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut next = |bound: u32| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % u64::from(bound)) as u32
        };
        let positions = (0..vertices)
            .map(|_| {
                [
                    next(7) as f32 * 0.5,
                    next(5) as f32 * 0.25,
                    next(3) as f32 * 0.75,
                ]
            })
            .collect();
        let triangles = (0..triangles)
            .map(|_| [next(vertices), next(vertices), next(vertices)])
            .collect();
        Mesh::new(positions, triangles).unwrap()
    }

    fn meshes() -> Vec<(String, Mesh)> {
        let mut meshes = vec![
            (
                "sphere".to_string(),
                primitives::deformed_sphere(1.0, 32, 16).unwrap(),
            ),
            ("grid".to_string(), grid(9, 7)),
            // Above PARALLEL_MIN_TRIANGLES: the parallel path.
            ("large-grid".to_string(), grid(190, 90)),
        ];
        let base = grid(4, 4);
        let mut vertices = base.vertices().to_vec();
        let mut triangles = base.triangles().to_vec();
        let start = vertices.len() as u32;
        vertices.extend([[0.05, 0.0, 0.5], [0.05, -0.1, -0.5], [9.0, 9.0, 9.0]]);
        triangles.extend([[0, 1, start], [1, 0, start + 1], [3, 3, 4], [5, 6, 7]]);
        meshes.push(("finned".to_string(), Mesh::new(vertices, triangles).unwrap()));
        // A doubled pillow: two flipped triangles over the same corners.
        meshes.push((
            "pillow".to_string(),
            Mesh::new(
                vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                vec![[0, 1, 2], [1, 0, 2]],
            )
            .unwrap(),
        ));
        // Closed tetrahedra pinched onto an open grid's corner (a boundary
        // path plus a cycle) and onto an interior vertex (two cycles).
        let base = grid(4, 4);
        let mut vertices = base.vertices().to_vec();
        let mut triangles = base.triangles().to_vec();
        for (apex, offset) in [(0_u32, [0.0, 0.0, -1.0]), (12, [0.2, 0.2, 1.0])] {
            let at = base.vertices()[apex as usize];
            let first = vertices.len() as u32;
            for corner in [[0.0, 0.3, 0.0], [0.3, 0.0, 0.0], [0.1, 0.1, 0.3]] {
                vertices.push(std::array::from_fn(|axis| {
                    at[axis] + offset[axis] * 0.3 + corner[axis]
                }));
            }
            let [p, q, r] = [first, first + 1, first + 2];
            triangles.extend([[apex, q, p], [apex, r, q], [apex, p, r], [p, q, r]]);
        }
        meshes.push(("pinched".to_string(), Mesh::new(vertices, triangles).unwrap()));
        for seed in 0..24 {
            let vertices = 4 + seed as u32 * 3;
            meshes.push((format!("soup-{seed}"), soup(seed, vertices, 3 + seed as usize * 5)));
        }
        // Above PARALLEL_MIN_TRIANGLES: a non-manifold soup with index- and
        // area-degenerate triangles, and a quarter of its faces repeated
        // (alternately flipped), on the parallel path.
        let large = soup(99, 400, 32_000);
        let mut triangles = large.triangles().to_vec();
        triangles.extend(large.triangles().iter().step_by(4).enumerate().map(
            |(index, &[a, b, c])| if index % 2 == 0 { [a, b, c] } else { [b, a, c] },
        ));
        assert!(triangles.len() >= PARALLEL_MIN_TRIANGLES);
        meshes.push((
            "large-soup".to_string(),
            Mesh::new(large.vertices().to_vec(), triangles).unwrap(),
        ));
        meshes
    }

    #[test]
    fn plan_matches_the_reference_stencils() {
        let mut variants = Vec::new();
        for scheme in [SubdivisionScheme::Midpoint, SubdivisionScheme::Loop] {
            for loop_boundary in [LoopBoundaryRule::Smooth, LoopBoundaryRule::Preserve] {
                for loop_irregular in [LoopIrregularRule::Preserve, LoopIrregularRule::Reject] {
                    for parallel in [false, true] {
                        let options = MeshSubdivisionOptions {
                            scheme,
                            loop_boundary,
                            loop_irregular,
                        };
                        variants.push((options, parallel));
                    }
                }
            }
        }
        for (name, mesh) in meshes() {
            for &(options, parallel) in &variants {
                let label = format!("{name} {options:?} parallel {parallel}");
                let plan =
                    subdivision_plan_on(mesh.vertices(), mesh.triangles(), options, parallel);
                let reference = super::super::stencil_plan(&mesh, options);
                let (plan, (offsets, entries, edge_count)) = match (plan, reference) {
                    (Ok(_), Ok(_))
                        if name == "pinched"
                            && options.scheme == SubdivisionScheme::Loop
                            && options.loop_irregular == LoopIrregularRule::Reject =>
                    {
                        panic!("{label}: the pinched fans must be irregular")
                    }
                    (Ok(plan), Ok(reference)) => (plan, reference),
                    (Err(error), Err(expected)) => {
                        assert_eq!(error.to_string(), expected.to_string(), "{label}");
                        continue;
                    }
                    (plan, reference) => {
                        panic!("{label}: {:?} vs {:?}", plan.err(), reference.err())
                    }
                };
                let degenerate = vec![false; mesh.triangle_count()];
                let build = super::super::build_edges(&mesh, &degenerate, false).unwrap();
                let expected_edges: Vec<_> =
                    build.edges.iter().map(|edge| [edge.low, edge.high]).collect();
                assert_eq!(plan.edges, expected_edges, "{label}");
                assert_eq!(plan.triangle_edges, build.triangle_edges, "{label}");
                assert_eq!(edge_count, plan.edges.len(), "{label}");
                if options.scheme == SubdivisionScheme::Midpoint {
                    assert!(plan.loop_stencils.is_none(), "{label}");
                    continue;
                }
                let (actual_offsets, actual_entries) = expanded(&plan, mesh.vertex_count());
                assert_eq!(actual_offsets, offsets, "{label}");
                assert_eq!(actual_entries, entries, "{label}");
            }
        }
    }

    /// The margin test never disagrees with the exact canonical test, in
    /// any corner order, including triangles at the area threshold.
    #[test]
    fn clear_degeneracy_agrees_with_the_canonical_test() {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let (mut decided, mut undecided) = (0, 0);
        for case in 0..20_000 {
            let scale = [1.0e-30, 1.0e-3, 1.0, 1.0e3, 1.0e30][case % 5];
            let a = [next(), next(), next()].map(|v| (v - 0.5) * scale);
            let b = [next(), next(), next()].map(|v| (v - 0.5) * scale);
            let t = next();
            // Offsets around the threshold height (1e-6 of the longest
            // edge squared over the base) and well away from it.
            let height = 1.0e-6 * (0.5 + next()) * [1.0, 1.0, 1.0e-3, 1.0e3][case % 4];
            let base = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let length = (base[0] * base[0] + base[1] * base[1] + base[2] * base[2]).sqrt();
            let normal = [-base[1], base[0], 0.0];
            let normal_length = (normal[0] * normal[0] + normal[1] * normal[1]).sqrt();
            let c: [f64; 3] = std::array::from_fn(|axis| {
                let offset = height * length * normal[axis] / normal_length.max(1e-300);
                a[axis] + t * base[axis] + offset
            });
            let corners = [a, b, c].map(|corner| corner.map(|v| v as f32));
            let expected = triangle_is_degenerate_coordinates(corners);
            for order in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
                match clearly_degenerate(order.map(|index| corners[index])) {
                    Some(value) => {
                        assert_eq!(value, expected, "{corners:?} {order:?}");
                        decided += 1;
                    }
                    None => undecided += 1,
                }
            }
        }
        assert!(decided > 100 * undecided.max(1), "{decided} decided, {undecided} not");
    }
}
