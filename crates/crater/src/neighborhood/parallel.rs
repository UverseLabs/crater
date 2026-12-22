//! Budgeted count/prefix/fill path; no duplicate full output or cached results.

use rayon::prelude::*;

use super::*;

struct Scratch {
    visited: Vec<u32>,
    queue: Vec<(u32, u32)>,
    local: Vec<(u32, u32)>,
    epoch: u32,
    traversed_edges: usize,
}

impl Scratch {
    fn new(vertices: usize) -> NeighborhoodResult<Self> {
        Self::with_capacities(vertices, vertices, vertices)
    }

    fn with_capacities(
        vertices: usize,
        queue_capacity: usize,
        local_capacity: usize,
    ) -> NeighborhoodResult<Self> {
        let resource = NeighborhoodResource::WorkspaceBytes;
        Ok(Self {
            visited: try_filled(vertices, 0, resource)?,
            queue: try_vec(queue_capacity, resource)?,
            local: try_vec(local_capacity, resource)?,
            epoch: 0,
            traversed_edges: 0,
        })
    }

    // Both phases share discovery/selection logic. Only fill needs sorting.
    fn visit<const COUNT_EDGES: bool>(
        &mut self,
        index: &VertexNeighborhoodIndex,
        center: usize,
        rings: u32,
        selection: KRingSelection,
        options: NeighborhoodOptions,
    ) {
        // Epochs belong to this scratch, not source IDs, and span both passes.
        // Only wraparound needs a full clear; zero remains the unused marker.
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.visited.fill(0);
            self.epoch = 1;
        }
        let epoch = self.epoch;
        self.queue.clear();
        self.local.clear();
        self.visited[center] = epoch;
        if rings == 2 {
            self.visit_two::<COUNT_EDGES, true>(index, center, selection, options);
            return;
        }
        self.queue.push((center as u32, 0));
        if options.include_center && (selection == KRingSelection::Within || rings == 0) {
            self.local.push((center as u32, 0));
        }
        let mut cursor = 0;
        while cursor < self.queue.len() {
            let (current, distance) = self.queue[cursor];
            let current = current as usize;
            cursor += 1;
            if distance == rings {
                continue;
            }
            let neighbors = &index.adjacency_vertices
                [index.adjacency_offsets[current]..index.adjacency_offsets[current + 1]];
            if COUNT_EDGES {
                self.traversed_edges += neighbors.len();
            }
            for &neighbor in neighbors {
                if self.visited[neighbor as usize] != epoch {
                    self.visited[neighbor as usize] = epoch;
                    let next = distance + 1;
                    if selection == KRingSelection::Within || next == rings {
                        self.local.push((neighbor, next));
                    }
                    if next < rings {
                        self.queue.push((neighbor, next));
                    }
                }
            }
        }
    }

    // A two-hop query expands only the seed and its immediate neighbors. Mark
    // the entire first ring before expansion so an edge between first-ring
    // vertices cannot mislabel a shortest distance as two. The index already
    // guarantees unique, symmetric, self-edge-free adjacency rows.
    fn count_two(
        &mut self,
        index: &VertexNeighborhoodIndex,
        center: usize,
        selection: KRingSelection,
        options: NeighborhoodOptions,
    ) -> usize {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.visited.fill(0);
            self.epoch = 1;
        }
        self.queue.clear();
        self.local.clear();
        self.visited[center] = self.epoch;
        self.visit_two::<false, false>(index, center, selection, options)
    }

    fn visit_two<const COUNT_EDGES: bool, const COLLECT: bool>(
        &mut self,
        index: &VertexNeighborhoodIndex,
        center: usize,
        selection: KRingSelection,
        options: NeighborhoodOptions,
    ) -> usize {
        let epoch = self.epoch;
        let within = selection == KRingSelection::Within;
        let mut count = 0;
        if within && options.include_center {
            count += 1;
            if COLLECT {
                self.local.push((center as u32, 0));
            }
        }
        let first = &index.adjacency_vertices
            [index.adjacency_offsets[center]..index.adjacency_offsets[center + 1]];
        if COUNT_EDGES {
            self.traversed_edges += first.len();
        }
        for &neighbor in first {
            self.visited[neighbor as usize] = epoch;
            if within {
                count += 1;
                if COLLECT {
                    self.local.push((neighbor, 1));
                }
            }
        }
        for &neighbor in first {
            let neighbor = neighbor as usize;
            let second = &index.adjacency_vertices
                [index.adjacency_offsets[neighbor]..index.adjacency_offsets[neighbor + 1]];
            if COUNT_EDGES {
                self.traversed_edges += second.len();
            }
            for &vertex in second {
                if self.visited[vertex as usize] != epoch {
                    self.visited[vertex as usize] = epoch;
                    count += 1;
                    if COLLECT {
                        self.local.push((vertex, 2));
                    }
                }
            }
        }
        count
    }
}

type OutputChunk<'a> = (
    &'a mut [std::mem::MaybeUninit<u32>],
    &'a mut [std::mem::MaybeUninit<u32>],
);

pub(super) fn all_k_rings(
    index: &VertexNeighborhoodIndex,
    rings: u32,
    selection: KRingSelection,
    options: NeighborhoodOptions,
    limits: NeighborhoodLimits,
    serial_workspace: usize,
) -> Option<NeighborhoodResult<KRingNeighborhoods>> {
    let n = index.vertex_count();
    if n < 2048 || rings == 0 {
        return None;
    }
    // Include the heap-resident scratch descriptors and temporary output slice
    // descriptors as well as each worker's three preallocated backing arrays.
    // visited (4*n) + queued ID/hop pairs (8*n) + selected ID/hop pairs (8*n)
    // retain the serial 20*n backing-storage bound without a dense hop array.
    let per_worker = serial_workspace
        .checked_add(size_of::<Scratch>())?
        .checked_add(size_of::<OutputChunk<'_>>())?;
    let workers = rayon::current_num_threads()
        .min(n / 1024)
        .min(limits.max_workspace_bytes / per_worker);
    // Two-hop traversal is short enough that many small chunks amplify
    // scheduling and per-worker allocation. This caps tasks, not the caller's
    // global Rayon pool, and never increases admitted scratch or concurrency.
    let workers = if rings == 2 {
        workers.min(n.div_ceil(4096).max(2))
    } else {
        workers
    };
    if workers < 2 {
        return None;
    }
    match run(index, rings, selection, options, limits, workers) {
        // Extra parallel scratch is opportunistic. If the allocator cannot
        // provide it, all partial allocations have dropped before serial retry.
        Err(NeighborhoodError::AllocationFailed {
            resource: NeighborhoodResource::WorkspaceBytes,
            ..
        }) => None,
        result => Some(result),
    }
}

fn run(
    index: &VertexNeighborhoodIndex,
    rings: u32,
    selection: KRingSelection,
    options: NeighborhoodOptions,
    limits: NeighborhoodLimits,
    workers: usize,
) -> NeighborhoodResult<KRingNeighborhoods> {
    #[cfg(test)]
    let phase_start = std::time::Instant::now();
    let n = index.vertex_count();
    let chunk_size = n.div_ceil(workers);
    let chunks = n.div_ceil(chunk_size);
    let mut scratch = try_vec(chunks, NeighborhoodResource::WorkspaceBytes)?;
    for _ in 0..chunks {
        // Both two-hop phases walk adjacency rows directly; no queue is used.
        // Retain the conservative public workspace admission and worker count.
        scratch.push(if rings == 2 {
            Scratch::with_capacities(n, 0, 0)?
        } else {
            Scratch::new(n)?
        });
    }
    #[cfg(test)]
    let scratch_ready = std::time::Instant::now();
    // Counts occupy the final offsets storage; there is no second O(n) array.
    let mut offsets = try_filled(n + 1, 0_usize, NeighborhoodResource::OutputEntries)?;
    offsets[1..]
        .par_chunks_mut(chunk_size)
        .zip(scratch.par_iter_mut())
        .enumerate()
        .for_each(|(chunk, (counts, scratch))| {
            for (local_center, count) in counts.iter_mut().enumerate() {
                if rings == 2 {
                    *count = scratch.count_two(
                        index,
                        chunk * chunk_size + local_center,
                        selection,
                        options,
                    );
                    continue;
                }
                scratch.visit::<false>(
                    index,
                    chunk * chunk_size + local_center,
                    rings,
                    selection,
                    options,
                );
                *count = scratch.local.len();
            }
        });
    #[cfg(test)]
    let count_ready = std::time::Instant::now();
    for center in 0..n {
        let requested = offsets[center].saturating_add(offsets[center + 1]);
        check_limit(
            NeighborhoodResource::OutputEntries,
            requested,
            limits.max_output_entries,
        )?;
        offsets[center + 1] = requested;
    }
    let count = offsets[n];
    #[cfg(test)]
    let prefix_ready = std::time::Instant::now();
    if rings == 2 {
        // Counting never emits pairs. Allocate only the largest actual row per
        // worker, after output quota validation, instead of n pairs per worker.
        // Each capacity is <= n, preserving the admitted workspace upper bound.
        for (chunk, scratch) in scratch.iter_mut().enumerate() {
            let first = chunk * chunk_size;
            let end = (first + chunk_size).min(n);
            let capacity = offsets[first..=end]
                .windows(2)
                .map(|pair| pair[1] - pair[0])
                .max()
                .unwrap_or(0);
            scratch.local = try_vec(capacity, NeighborhoodResource::WorkspaceBytes)?;
        }
    }
    let mut vertices = try_vec::<u32>(count, NeighborhoodResource::OutputEntries)?;
    let mut hops = try_vec::<u32>(count, NeighborhoodResource::OutputEntries)?;
    let mut output_chunks = try_vec(chunks, NeighborhoodResource::WorkspaceBytes)?;
    let mut remaining_vertices = &mut vertices.spare_capacity_mut()[..count];
    let mut remaining_hops = &mut hops.spare_capacity_mut()[..count];
    for chunk in 0..chunks {
        let first = chunk * chunk_size;
        let end = (first + chunk_size).min(n);
        let count = offsets[end] - offsets[first];
        let (chunk_vertices, tail_vertices) = remaining_vertices.split_at_mut(count);
        let (chunk_hops, tail_hops) = remaining_hops.split_at_mut(count);
        output_chunks.push((chunk_vertices, chunk_hops));
        remaining_vertices = tail_vertices;
        remaining_hops = tail_hops;
    }
    assert!(remaining_vertices.is_empty() && remaining_hops.is_empty());
    #[cfg(test)]
    let output_ready = std::time::Instant::now();
    output_chunks
        .into_par_iter()
        .zip(scratch.par_iter_mut())
        .enumerate()
        .for_each(|(chunk, ((vertices, hops), scratch))| {
            // Per-scratch epochs continue across count and fill.
            scratch.traversed_edges = 0;
            let first = chunk * chunk_size;
            let end = (first + chunk_size).min(n);
            for center in first..end {
                scratch.visit::<true>(index, center, rings, selection, options);
                scratch.local.sort_unstable_by_key(|&(vertex, _)| vertex);
                let start = offsets[center] - offsets[first];
                let end = offsets[center + 1] - offsets[first];
                assert_eq!(end - start, scratch.local.len());
                for ((vertex, hop), &(id, distance)) in vertices[start..end]
                    .iter_mut()
                    .zip(hops[start..end].iter_mut())
                    .zip(&scratch.local)
                {
                    vertex.write(id);
                    hop.write(distance);
                }
            }
        });
    // SAFETY: checked prefix offsets partition exactly `count` slots into
    // disjoint worker slices (the empty-tail assertion above checks coverage).
    // Every center's row length is asserted equal to scratch.local.len() before
    // the paired write loop initializes every slot. Rayon joins all workers
    // before returning. If any worker panics, these calls are never reached and
    // both vectors retain length zero; u32 requires no partial-init cleanup.
    unsafe {
        vertices.set_len(count);
        hops.set_len(count);
    }
    // Count only the fill traversal, after the deterministic output-limit gate.
    // Speculative counting must not overflow diagnostics before an early quota error.
    let traversed_edges = scratch.iter().map(|s| s.traversed_edges).sum();
    #[cfg(test)]
    if std::env::var_os("PHOTONMESH_NEIGHBORHOOD_PHASES").is_some() {
        let ms = |duration: std::time::Duration| duration.as_secs_f64() * 1000.0;
        eprintln!(
            "neighborhood phases n={n} scratch={:.4} count={:.4} prefix={:.4} output_alloc={:.4} fill={:.4}",
            ms(scratch_ready - phase_start),
            ms(count_ready - scratch_ready),
            ms(prefix_ready - count_ready),
            ms(output_ready - prefix_ready),
            ms(output_ready.elapsed())
        );
    }
    Ok(KRingNeighborhoods {
        rings,
        selection,
        offsets,
        vertices,
        hop_distances: hops,
        diagnostics: KRingDiagnostics { traversed_edges },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "manual phase diagnostic; not a performance acceptance benchmark"]
    fn profile_medium_two_hop_phases() {
        let mesh = crate::primitives::deformed_sphere(1.0, 160, 96).unwrap();
        let index = VertexNeighborhoodIndex::new(&mesh, NeighborhoodLimits::default()).unwrap();
        for _ in 0..12 {
            let result = index
                .all_k_ring_neighborhoods(
                    2,
                    KRingSelection::Within,
                    NeighborhoodOptions::default(),
                    NeighborhoodLimits::default(),
                )
                .unwrap();
            assert!(result.entry_count() > mesh.vertex_count());
            std::hint::black_box(result);
        }
    }

    #[test]
    fn two_hop_count_wraps_epochs_without_writing_pairs_or_diagnostics() {
        let mesh = Mesh::new(vec![[0.0; 3]; 5], vec![[0, 1, 2], [2, 3, 4]]).unwrap();
        let index = VertexNeighborhoodIndex::new(&mesh, NeighborhoodLimits::default()).unwrap();
        let mut scratch = Scratch::new(5).unwrap();
        for (selection, include_center, expected) in [
            (KRingSelection::Within, false, 4),
            (KRingSelection::Within, true, 5),
            (KRingSelection::Exact, false, 2),
            (KRingSelection::Exact, true, 2),
        ] {
            scratch.epoch = u32::MAX;
            scratch.visited.fill(1);
            scratch.traversed_edges = usize::MAX;
            assert_eq!(
                scratch.count_two(&index, 0, selection, NeighborhoodOptions { include_center }),
                expected
            );
            assert_eq!(scratch.epoch, 1);
            assert!(scratch.local.is_empty());
            assert!(scratch.queue.is_empty());
            assert_eq!(scratch.traversed_edges, usize::MAX);
            scratch.visit::<false>(
                &index,
                0,
                2,
                selection,
                NeighborhoodOptions { include_center },
            );
            assert_eq!(scratch.local.len(), expected);
        }
    }

    #[test]
    fn scratch_epochs_clear_stale_marks_on_wrap_and_continue_between_passes() {
        let mesh = Mesh::new(vec![[0.0; 3]; 7], vec![[0, 1, 2], [3, 4, 5]]).unwrap();
        let index = VertexNeighborhoodIndex::new(&mesh, NeighborhoodLimits::default()).unwrap();
        let mut scratch = Scratch::new(7).unwrap();
        scratch.visited.fill(1);
        scratch.epoch = u32::MAX - 1;
        scratch.visit::<false>(
            &index,
            0,
            2,
            KRingSelection::Within,
            NeighborhoodOptions::default(),
        );
        assert_eq!(scratch.epoch, u32::MAX);
        assert_eq!(scratch.local, [(1, 1), (2, 1)]);
        scratch.visit::<true>(
            &index,
            3,
            2,
            KRingSelection::Within,
            NeighborhoodOptions::default(),
        );
        assert_eq!(scratch.epoch, 1);
        assert_eq!(scratch.local, [(4, 1), (5, 1)]);
        assert_eq!(scratch.visited[6], 0);
        scratch.visit::<true>(
            &index,
            3,
            2,
            KRingSelection::Within,
            NeighborhoodOptions::default(),
        );
        assert_eq!(scratch.epoch, 2);
        assert_eq!(scratch.local, [(4, 1), (5, 1)]);
    }

    #[test]
    fn speculative_counts_do_not_touch_edge_diagnostics() {
        let mesh = Mesh::new(vec![[0.0; 3]; 3], vec![[0, 1, 2]]).unwrap();
        let index = VertexNeighborhoodIndex::new(&mesh, NeighborhoodLimits::default()).unwrap();
        let mut scratch = Scratch::new(3).unwrap();
        scratch.traversed_edges = usize::MAX;
        scratch.visit::<false>(
            &index,
            0,
            2,
            KRingSelection::Within,
            NeighborhoodOptions::default(),
        );
        assert_eq!(scratch.traversed_edges, usize::MAX);
        assert_eq!(scratch.local.len(), 2);
    }

    #[test]
    fn parallel_dispatch_respects_metadata_in_workspace_budget() {
        let n = 2048;
        let mesh = Mesh::new(vec![[0.0; 3]; n], vec![[0, 1, 2]]).unwrap();
        let index = VertexNeighborhoodIndex::new(&mesh, NeighborhoodLimits::default()).unwrap();
        let serial_workspace = 20 * n;
        let two_workers =
            2 * (serial_workspace + size_of::<Scratch>() + size_of::<OutputChunk<'_>>());
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        pool.install(|| {
            for budget in [serial_workspace, two_workers - 1, two_workers] {
                let result = all_k_rings(
                    &index,
                    2,
                    KRingSelection::Within,
                    NeighborhoodOptions::default(),
                    NeighborhoodLimits {
                        max_workspace_bytes: budget,
                        ..NeighborhoodLimits::default()
                    },
                    serial_workspace,
                );
                assert_eq!(result.is_some(), budget == two_workers);
                if let Some(result) = result {
                    assert_eq!(result.unwrap().entry_count(), 6);
                }
            }
        });
    }
}
