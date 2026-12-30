//! Deterministic all-vertex topological and Euclidean neighborhoods.
//!
//! A [`VertexNeighborhoodIndex`] builds packed edge adjacency and a sorted
//! spatial axis once. Repeated k-ring or radius queries then reuse both without
//! reconstructing mesh topology. Triangle soups, boundaries, degenerate faces,
//! and non-manifold edge fans are retained; repeated/self edges simply do not
//! create duplicate neighbor IDs.

use std::mem::size_of;
use std::ops::Range;

use thiserror::Error;

use crate::Mesh;

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
mod parallel;

/// Independently bounded neighborhood resources.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NeighborhoodResource {
    Vertices,
    AdjacencyEntries,
    OutputEntries,
    WorkspaceBytes,
}

/// Resource and representation failures for neighborhood construction/query.
#[derive(Debug, Error, PartialEq)]
pub enum NeighborhoodError {
    #[error("Euclidean neighborhood radius must be finite and non-negative")]
    InvalidRadius,
    #[error("{resource:?} limit exceeded: requested {requested}, limit {limit}")]
    ResourceLimit {
        resource: NeighborhoodResource,
        requested: usize,
        limit: usize,
    },
    #[error("neighborhood allocation failed while reserving {requested} {resource:?}")]
    AllocationFailed {
        resource: NeighborhoodResource,
        requested: usize,
    },
    #[error("the mesh cannot be represented with compact 32-bit neighborhood IDs")]
    IndexOverflow,
}

pub type NeighborhoodResult<T> = Result<T, NeighborhoodError>;

/// Hard limits shared by construction and all-vertex query output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NeighborhoodLimits {
    pub max_vertices: usize,
    pub max_adjacency_entries: usize,
    pub max_output_entries: usize,
    pub max_workspace_bytes: usize,
}

impl Default for NeighborhoodLimits {
    fn default() -> Self {
        Self {
            max_vertices: u32::MAX as usize,
            max_adjacency_entries: 128_000_000,
            max_output_entries: 128_000_000,
            max_workspace_bytes: 2 * 1024 * 1024 * 1024,
        }
    }
}

/// Whether a k-ring result contains only ring `k` or every ring through `k`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KRingSelection {
    Exact,
    #[default]
    Within,
}

/// Options common to packed all-vertex neighborhood queries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NeighborhoodOptions {
    pub include_center: bool,
}

/// Reusable immutable topology/spatial index.
#[derive(Clone, Debug)]
pub struct VertexNeighborhoodIndex {
    positions: Vec<[f64; 3]>,
    adjacency_offsets: Vec<usize>,
    adjacency_vertices: Vec<u32>,
    vertices_by_x: Vec<u32>,
}

impl VertexNeighborhoodIndex {
    /// Builds both sidecars once without changing or welding the source mesh.
    pub fn new(mesh: &Mesh, limits: NeighborhoodLimits) -> NeighborhoodResult<Self> {
        let vertex_count = mesh.vertex_count();
        check_limit(
            NeighborhoodResource::Vertices,
            vertex_count,
            limits.max_vertices.min(u32::MAX as usize),
        )?;
        let directed_capacity =
            mesh.triangle_count()
                .checked_mul(6)
                .ok_or(NeighborhoodError::ResourceLimit {
                    resource: NeighborhoodResource::AdjacencyEntries,
                    requested: usize::MAX,
                    limit: limits.max_adjacency_entries,
                })?;
        check_limit(
            NeighborhoodResource::AdjacencyEntries,
            directed_capacity,
            limits.max_adjacency_entries,
        )?;
        let initial_workspace = checked_sum(&[
            checked_bytes::<[f64; 3]>(vertex_count)?,
            checked_bytes::<usize>(vertex_count.saturating_add(1))?,
            checked_bytes::<(u32, u32)>(directed_capacity)?,
            checked_bytes::<u32>(vertex_count)?,
        ])?;
        check_limit(
            NeighborhoodResource::WorkspaceBytes,
            initial_workspace,
            limits.max_workspace_bytes,
        )?;

        let mut edges = try_vec(directed_capacity, NeighborhoodResource::AdjacencyEntries)?;
        for &triangle in mesh.triangles() {
            for [a, b] in [
                [triangle[0], triangle[1]],
                [triangle[1], triangle[2]],
                [triangle[2], triangle[0]],
            ] {
                if a != b {
                    edges.push((a, b));
                    edges.push((b, a));
                }
            }
        }
        edges.sort_unstable();
        edges.dedup();
        check_limit(
            NeighborhoodResource::AdjacencyEntries,
            edges.len(),
            limits.max_adjacency_entries,
        )?;

        let mut offsets = try_filled(
            vertex_count.saturating_add(1),
            0_usize,
            NeighborhoodResource::AdjacencyEntries,
        )?;
        for &(source, _) in &edges {
            offsets[source as usize + 1] += 1;
        }
        for vertex in 0..vertex_count {
            offsets[vertex + 1] += offsets[vertex];
        }
        let mut adjacency = try_vec(edges.len(), NeighborhoodResource::AdjacencyEntries)?;
        adjacency.extend(edges.into_iter().map(|(_, target)| target));

        let mut positions = try_vec(vertex_count, NeighborhoodResource::Vertices)?;
        positions.extend(
            mesh.vertices()
                .iter()
                .map(|position| position.map(f64::from)),
        );
        let mut vertices_by_x = try_vec(vertex_count, NeighborhoodResource::Vertices)?;
        for vertex in 0..vertex_count {
            vertices_by_x
                .push(u32::try_from(vertex).map_err(|_| NeighborhoodError::IndexOverflow)?);
        }
        vertices_by_x.sort_unstable_by(|&left, &right| {
            positions[left as usize][0]
                .total_cmp(&positions[right as usize][0])
                .then(left.cmp(&right))
        });

        Ok(Self {
            positions,
            adjacency_offsets: offsets,
            adjacency_vertices: adjacency,
            vertices_by_x,
        })
    }

    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    pub fn adjacent_vertices(&self, vertex: u32) -> Option<&[u32]> {
        let range = packed_range(&self.adjacency_offsets, vertex as usize)?;
        Some(&self.adjacency_vertices[range])
    }

    /// Computes deterministic all-vertex k-rings with reusable visited epochs.
    /// Large threaded queries use budgeted parallel count/fill workspaces;
    /// small, unthreaded and memory-constrained queries reuse one serial workspace.
    pub fn all_k_ring_neighborhoods(
        &self,
        rings: u32,
        selection: KRingSelection,
        options: NeighborhoodOptions,
        limits: NeighborhoodLimits,
    ) -> NeighborhoodResult<KRingNeighborhoods> {
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if self.vertex_count() >= 2048 && rings != 0 {
            let workspace = checked_bytes::<[u32; 5]>(self.vertex_count())?;
            check_limit(
                NeighborhoodResource::WorkspaceBytes,
                workspace,
                limits.max_workspace_bytes,
            )?;
            if let Some(result) =
                parallel::all_k_rings(self, rings, selection, options, limits, workspace)
            {
                return result;
            }
        }
        self.all_k_ring_neighborhoods_serial(rings, selection, options, limits)
    }

    // Keep the serial hot loop independent of parallel dispatch and its call frame.
    #[inline(never)]
    fn all_k_ring_neighborhoods_serial(
        &self,
        rings: u32,
        selection: KRingSelection,
        options: NeighborhoodOptions,
        limits: NeighborhoodLimits,
    ) -> NeighborhoodResult<KRingNeighborhoods> {
        let vertex_count = self.vertex_count();
        let workspace = checked_sum(&[
            checked_bytes::<u32>(vertex_count)?,
            checked_bytes::<u32>(vertex_count)?,
            checked_bytes::<u32>(vertex_count)?,
            checked_bytes::<(u32, u32)>(vertex_count)?,
        ])?;
        check_limit(
            NeighborhoodResource::WorkspaceBytes,
            workspace,
            limits.max_workspace_bytes,
        )?;
        let mut visited_epoch =
            try_filled(vertex_count, 0_u32, NeighborhoodResource::WorkspaceBytes)?;
        let mut hop = try_filled(vertex_count, 0_u32, NeighborhoodResource::WorkspaceBytes)?;
        let mut queue = try_vec(vertex_count, NeighborhoodResource::WorkspaceBytes)?;
        let mut local = try_vec(vertex_count, NeighborhoodResource::WorkspaceBytes)?;
        let mut offsets = try_vec(
            vertex_count.saturating_add(1),
            NeighborhoodResource::OutputEntries,
        )?;
        offsets.push(0);
        let mut vertices = Vec::new();
        let mut hops = Vec::new();
        let mut traversed_edges = 0_usize;

        for center in 0..vertex_count {
            let epoch = u32::try_from(center + 1).map_err(|_| NeighborhoodError::IndexOverflow)?;
            queue.clear();
            local.clear();
            let center_id = center as u32;
            visited_epoch[center] = epoch;
            hop[center] = 0;
            queue.push(center_id);
            if options.include_center && (selection == KRingSelection::Within || rings == 0) {
                local.push((center_id, 0));
            }
            let mut cursor = 0;
            while cursor < queue.len() {
                let current = queue[cursor];
                cursor += 1;
                let distance = hop[current as usize];
                if distance == rings {
                    continue;
                }
                for &neighbor in self
                    .adjacent_vertices(current)
                    .expect("a queued vertex belongs to the index")
                {
                    traversed_edges += 1;
                    if visited_epoch[neighbor as usize] != epoch {
                        visited_epoch[neighbor as usize] = epoch;
                        let next_distance = distance + 1;
                        // BFS discovers each vertex at its shortest distance. Emit
                        // it now; the last frontier never needs expansion or a
                        // hop-array write, queue insertion, and subsequent pop.
                        if selection == KRingSelection::Within || next_distance == rings {
                            local.push((neighbor, next_distance));
                        }
                        if next_distance < rings {
                            hop[neighbor as usize] = next_distance;
                            queue.push(neighbor);
                        }
                    }
                }
            }
            local.sort_unstable_by_key(|&(vertex, _)| vertex);
            let requested = vertices.len().saturating_add(local.len());
            check_limit(
                NeighborhoodResource::OutputEntries,
                requested,
                limits.max_output_entries,
            )?;
            vertices
                .try_reserve(local.len())
                .map_err(|_| NeighborhoodError::AllocationFailed {
                    resource: NeighborhoodResource::OutputEntries,
                    requested,
                })?;
            hops.try_reserve(local.len())
                .map_err(|_| NeighborhoodError::AllocationFailed {
                    resource: NeighborhoodResource::OutputEntries,
                    requested,
                })?;
            for &(vertex, distance) in &local {
                vertices.push(vertex);
                hops.push(distance);
            }
            offsets.push(vertices.len());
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

    /// Computes all Euclidean radius neighborhoods using the prepared x-axis
    /// ordering. Candidate pairs outside the radius slab are never tested.
    pub fn all_euclidean_neighborhoods(
        &self,
        radius: f64,
        options: NeighborhoodOptions,
        limits: NeighborhoodLimits,
    ) -> NeighborhoodResult<EuclideanNeighborhoods> {
        if !radius.is_finite() || radius < 0.0 {
            return Err(NeighborhoodError::InvalidRadius);
        }
        let vertex_count = self.vertex_count();
        let workspace = checked_sum(&[
            checked_bytes::<(u32, f64)>(vertex_count)?,
            checked_bytes::<usize>(vertex_count.saturating_add(1))?,
        ])?;
        check_limit(
            NeighborhoodResource::WorkspaceBytes,
            workspace,
            limits.max_workspace_bytes,
        )?;
        let squared_radius = radius * radius;
        let mut offsets = try_vec(
            vertex_count.saturating_add(1),
            NeighborhoodResource::OutputEntries,
        )?;
        offsets.push(0);
        let mut vertices = Vec::new();
        let mut distances = Vec::new();
        let mut local = try_vec(vertex_count, NeighborhoodResource::WorkspaceBytes)?;
        let mut candidate_tests = 0_usize;

        for center in 0..vertex_count {
            let position = self.positions[center];
            let low = position[0] - radius;
            let high = position[0] + radius;
            let first = self
                .vertices_by_x
                .partition_point(|&vertex| self.positions[vertex as usize][0] < low);
            let end = self
                .vertices_by_x
                .partition_point(|&vertex| self.positions[vertex as usize][0] <= high);
            local.clear();
            for &candidate in &self.vertices_by_x[first..end] {
                if !options.include_center && candidate as usize == center {
                    continue;
                }
                candidate_tests += 1;
                let other = self.positions[candidate as usize];
                let delta = [
                    other[0] - position[0],
                    other[1] - position[1],
                    other[2] - position[2],
                ];
                let squared_distance =
                    delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
                if squared_distance <= squared_radius {
                    local.push((candidate, squared_distance.sqrt()));
                }
            }
            local.sort_unstable_by_key(|&(vertex, _)| vertex);
            let requested = vertices.len().saturating_add(local.len());
            check_limit(
                NeighborhoodResource::OutputEntries,
                requested,
                limits.max_output_entries,
            )?;
            vertices
                .try_reserve(local.len())
                .map_err(|_| NeighborhoodError::AllocationFailed {
                    resource: NeighborhoodResource::OutputEntries,
                    requested,
                })?;
            distances.try_reserve(local.len()).map_err(|_| {
                NeighborhoodError::AllocationFailed {
                    resource: NeighborhoodResource::OutputEntries,
                    requested,
                }
            })?;
            for &(vertex, distance) in &local {
                vertices.push(vertex);
                distances.push(distance);
            }
            offsets.push(vertices.len());
        }

        Ok(EuclideanNeighborhoods {
            radius,
            offsets,
            vertices,
            distances,
            diagnostics: EuclideanNeighborhoodDiagnostics {
                candidate_tests,
                brute_force_candidate_tests: vertex_count.saturating_mul(vertex_count),
            },
        })
    }
}

/// Direct convenience API that builds one index and returns all k-rings.
pub fn all_vertex_k_ring_neighborhoods(
    mesh: &Mesh,
    rings: u32,
    selection: KRingSelection,
    options: NeighborhoodOptions,
    limits: NeighborhoodLimits,
) -> NeighborhoodResult<KRingNeighborhoods> {
    VertexNeighborhoodIndex::new(mesh, limits)?
        .all_k_ring_neighborhoods(rings, selection, options, limits)
}

/// Direct convenience API that builds one index and returns all radius sets.
pub fn all_vertex_euclidean_neighborhoods(
    mesh: &Mesh,
    radius: f64,
    options: NeighborhoodOptions,
    limits: NeighborhoodLimits,
) -> NeighborhoodResult<EuclideanNeighborhoods> {
    VertexNeighborhoodIndex::new(mesh, limits)?.all_euclidean_neighborhoods(radius, options, limits)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KRingDiagnostics {
    pub traversed_edges: usize,
}

/// Packed all-vertex topological neighborhoods.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KRingNeighborhoods {
    pub rings: u32,
    pub selection: KRingSelection,
    offsets: Vec<usize>,
    vertices: Vec<u32>,
    hop_distances: Vec<u32>,
    pub diagnostics: KRingDiagnostics,
}

impl KRingNeighborhoods {
    /// Packed CSR offsets into [`Self::packed_neighbor_vertices`], in source
    /// vertex order. Borrowing these channels does not copy the result.
    pub fn packed_offsets(&self) -> &[usize] {
        &self.offsets
    }

    /// Sorted source-neighbor IDs for every row, without copying hop distances.
    pub fn packed_neighbor_vertices(&self) -> &[u32] {
        &self.vertices
    }

    pub fn vertex_count(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    pub fn neighbor_vertices(&self, center: u32) -> Option<&[u32]> {
        packed_range(&self.offsets, center as usize).map(|range| &self.vertices[range])
    }

    pub fn hop_distances(&self, center: u32) -> Option<&[u32]> {
        packed_range(&self.offsets, center as usize).map(|range| &self.hop_distances[range])
    }

    pub fn entry_count(&self) -> usize {
        self.vertices.len()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EuclideanNeighborhoodDiagnostics {
    pub candidate_tests: usize,
    pub brute_force_candidate_tests: usize,
}

/// Packed all-vertex radius neighborhoods and exact f64 distances.
#[derive(Clone, Debug, PartialEq)]
pub struct EuclideanNeighborhoods {
    pub radius: f64,
    offsets: Vec<usize>,
    vertices: Vec<u32>,
    distances: Vec<f64>,
    pub diagnostics: EuclideanNeighborhoodDiagnostics,
}

impl EuclideanNeighborhoods {
    /// Packed CSR offsets into [`Self::packed_neighbor_vertices`].
    pub fn packed_offsets(&self) -> &[usize] {
        &self.offsets
    }

    /// Sorted neighbor ids of every row, without the distances.
    pub fn packed_neighbor_vertices(&self) -> &[u32] {
        &self.vertices
    }

    pub fn vertex_count(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    pub fn neighbor_vertices(&self, center: u32) -> Option<&[u32]> {
        packed_range(&self.offsets, center as usize).map(|range| &self.vertices[range])
    }

    pub fn distances(&self, center: u32) -> Option<&[f64]> {
        packed_range(&self.offsets, center as usize).map(|range| &self.distances[range])
    }

    pub fn entry_count(&self) -> usize {
        self.vertices.len()
    }
}

fn packed_range(offsets: &[usize], vertex: usize) -> Option<Range<usize>> {
    Some(*offsets.get(vertex)?..*offsets.get(vertex + 1)?)
}

/// The CPU's Euclidean output limit over final row offsets: the first row
/// whose cumulative count exceeds it.
pub(crate) fn check_euclidean_output_limit(
    offsets: &[usize],
    limits: NeighborhoodLimits,
) -> NeighborhoodResult<()> {
    if let Some(&total) = offsets.last()
        && total > limits.max_output_entries
    {
        let requested = *offsets
            .iter()
            .find(|&&offset| offset > limits.max_output_entries)
            .expect("the total exceeds the limit");
        check_limit(
            NeighborhoodResource::OutputEntries,
            requested,
            limits.max_output_entries,
        )?;
    }
    Ok(())
}

fn check_limit(
    resource: NeighborhoodResource,
    requested: usize,
    limit: usize,
) -> NeighborhoodResult<()> {
    if requested > limit {
        Err(NeighborhoodError::ResourceLimit {
            resource,
            requested,
            limit,
        })
    } else {
        Ok(())
    }
}

fn checked_bytes<T>(count: usize) -> NeighborhoodResult<usize> {
    count
        .checked_mul(size_of::<T>())
        .ok_or(NeighborhoodError::ResourceLimit {
            resource: NeighborhoodResource::WorkspaceBytes,
            requested: usize::MAX,
            limit: usize::MAX,
        })
}

fn checked_sum(values: &[usize]) -> NeighborhoodResult<usize> {
    values.iter().try_fold(0_usize, |sum, &value| {
        sum.checked_add(value)
            .ok_or(NeighborhoodError::ResourceLimit {
                resource: NeighborhoodResource::WorkspaceBytes,
                requested: usize::MAX,
                limit: usize::MAX,
            })
    })
}

fn try_vec<T>(capacity: usize, resource: NeighborhoodResource) -> NeighborhoodResult<Vec<T>> {
    let mut output = Vec::new();
    output
        .try_reserve_exact(capacity)
        .map_err(|_| NeighborhoodError::AllocationFailed {
            resource,
            requested: capacity,
        })?;
    Ok(output)
}

fn try_filled<T: Clone>(
    count: usize,
    value: T,
    resource: NeighborhoodResource,
) -> NeighborhoodResult<Vec<T>> {
    let mut output = try_vec(count, resource)?;
    output.resize(count, value);
    Ok(output)
}

#[cfg(feature = "gpu-core")]
impl VertexNeighborhoodIndex {
    /// Vertex positions as the f32 values they were built from.
    pub(crate) fn f32_positions(&self) -> Vec<glam::Vec3> {
        self.positions
            .iter()
            .map(|p| glam::Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32))
            .collect()
    }

    /// [`Self::all_euclidean_neighborhoods`] from candidate rows that contain
    /// every vertex within `radius` of each center (the GPU path), sorted by
    /// vertex up to `sorted_row_capacity` entries (longer rows are sorted
    /// here): the same exact f64 test and distance per candidate, the same
    /// limit errors, and the same slab `candidate_tests`.
    pub(crate) fn euclidean_from_candidates(
        &self,
        radius: f64,
        options: NeighborhoodOptions,
        limits: NeighborhoodLimits,
        candidate_offsets: &[usize],
        candidates: &[u32],
        sorted_row_capacity: usize,
    ) -> NeighborhoodResult<EuclideanNeighborhoods> {
        use rayon::prelude::*;

        if !radius.is_finite() || radius < 0.0 {
            return Err(NeighborhoodError::InvalidRadius);
        }
        let vertex_count = self.vertex_count();
        let workspace = checked_sum(&[
            checked_bytes::<(u32, f64)>(vertex_count)?,
            checked_bytes::<usize>(vertex_count.saturating_add(1))?,
        ])?;
        check_limit(
            NeighborhoodResource::WorkspaceBytes,
            workspace,
            limits.max_workspace_bytes,
        )?;
        debug_assert_eq!(candidate_offsets.len(), vertex_count + 1);
        let squared_radius = radius * radius;
        const CHUNK: usize = 512;
        let squared = |center: usize, candidate: u32| {
            let position = self.positions[center];
            let other = self.positions[candidate as usize];
            let delta = [
                other[0] - position[0],
                other[1] - position[1],
                other[2] - position[2],
            ];
            delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]
        };
        let kept = |center: usize, candidate: u32| {
            (options.include_center || candidate as usize != center)
                && squared(center, candidate) <= squared_radius
        };
        let row = |center: usize| &candidates[candidate_offsets[center]..candidate_offsets[center + 1]];
        // Pass 1, per chunk of centers: kept row lengths and slab tests.
        let chunks: Vec<(Vec<usize>, usize)> = (0..vertex_count)
            .into_par_iter()
            .step_by(CHUNK)
            .map(|start| {
                let end = (start + CHUNK).min(vertex_count);
                let mut tests = 0usize;
                let lengths = (start..end)
                    .map(|center| {
                        // The CPU tests every vertex in the x slab except,
                        // when excluded, the center (always in its slab).
                        let x = self.positions[center][0];
                        let (low, high) = (x - radius, x + radius);
                        let first = self
                            .vertices_by_x
                            .partition_point(|&vertex| self.positions[vertex as usize][0] < low);
                        let slab_end = self
                            .vertices_by_x
                            .partition_point(|&vertex| self.positions[vertex as usize][0] <= high);
                        tests += slab_end - first - usize::from(!options.include_center);
                        row(center)
                            .iter()
                            .filter(|&&candidate| kept(center, candidate))
                            .count()
                    })
                    .collect();
                (lengths, tests)
            })
            .collect();

        let mut offsets = try_vec(
            vertex_count.saturating_add(1),
            NeighborhoodResource::OutputEntries,
        )?;
        offsets.push(0);
        let mut total = 0usize;
        let mut candidate_tests = 0usize;
        for (lengths, tests) in &chunks {
            candidate_tests += tests;
            for &length in lengths {
                total += length;
                check_limit(
                    NeighborhoodResource::OutputEntries,
                    total,
                    limits.max_output_entries,
                )?;
                offsets.push(total);
            }
        }
        drop(chunks);
        // Pass 2: every chunk fills its own slices, rows sorted by vertex.
        let mut vertices = vec![0u32; total];
        let mut distances = vec![0.0f64; total];
        let mut slices = Vec::with_capacity(vertex_count.div_ceil(CHUNK));
        let (mut rest_vertices, mut rest_distances) = (&mut vertices[..], &mut distances[..]);
        for start in (0..vertex_count).step_by(CHUNK) {
            let end = (start + CHUNK).min(vertex_count);
            let length = offsets[end] - offsets[start];
            let (chunk_vertices, tail_vertices) = rest_vertices.split_at_mut(length);
            let (chunk_distances, tail_distances) = rest_distances.split_at_mut(length);
            slices.push((start, end, chunk_vertices, chunk_distances));
            (rest_vertices, rest_distances) = (tail_vertices, tail_distances);
        }
        slices
            .into_par_iter()
            .for_each(|(start, end, chunk_vertices, chunk_distances)| {
                let mut sorted = Vec::new();
                let mut cursor = 0;
                for center in start..end {
                    let mut candidate_row = row(center);
                    if candidate_row.len() > sorted_row_capacity {
                        sorted.clear();
                        sorted.extend_from_slice(candidate_row);
                        sorted.sort_unstable();
                        candidate_row = &sorted;
                    }
                    for &candidate in candidate_row {
                        if !options.include_center && candidate as usize == center {
                            continue;
                        }
                        let squared_distance = squared(center, candidate);
                        if squared_distance <= squared_radius {
                            chunk_vertices[cursor] = candidate;
                            chunk_distances[cursor] = squared_distance.sqrt();
                            cursor += 1;
                        }
                    }
                }
            });
        Ok(EuclideanNeighborhoods {
            radius,
            offsets,
            vertices,
            distances,
            diagnostics: EuclideanNeighborhoodDiagnostics {
                candidate_tests,
                brute_force_candidate_tests: vertex_count.saturating_mul(vertex_count),
            },
        })
    }

    /// The CPU's exact radius test of one (center, candidate) pair.
    pub(crate) fn within_radius_f64(&self, center: u32, candidate: u32, radius: f64) -> bool {
        let position = self.positions[center as usize];
        let other = self.positions[candidate as usize];
        let delta = [
            other[0] - position[0],
            other[1] - position[1],
            other[2] - position[2],
        ];
        delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2] <= radius * radius
    }

    /// Packed offsets and sorted ids of [`Self::all_euclidean_neighborhoods`]
    /// from GPU candidate rows that exclude the center unless included and
    /// whose only possibly-outside candidates lie in `uncertain_rows`: those
    /// rows get the exact f64 test, rows longer than `sorted_row_capacity`
    /// are sorted, and the output limit is checked as on the CPU.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn euclidean_ids_from_candidates(
        &self,
        radius: f64,
        options: NeighborhoodOptions,
        limits: NeighborhoodLimits,
        mut offsets: Vec<usize>,
        mut vertices: Vec<u32>,
        sorted_row_capacity: usize,
        uncertain_rows: &[u32],
    ) -> NeighborhoodResult<(Vec<usize>, Vec<u32>)> {
        let _ = options;
        let vertex_count = self.vertex_count();
        let squared_radius = radius * radius;
        // Long rows stay in traversal order on the GPU; sort them in parallel.
        if sorted_row_capacity < usize::MAX {
            use rayon::prelude::*;
            let mut long_rows = Vec::new();
            let mut rest = &mut vertices[..];
            let mut consumed = 0usize;
            for center in 0..vertex_count {
                let (start, end) = (offsets[center], offsets[center + 1]);
                if end - start > sorted_row_capacity {
                    let (_, tail) = rest.split_at_mut(start - consumed);
                    let (row, tail) = tail.split_at_mut(end - start);
                    long_rows.push(row);
                    rest = tail;
                    consumed = end;
                }
            }
            long_rows
                .into_par_iter()
                .for_each(|row| row.sort_unstable());
        }
        if !uncertain_rows.is_empty() {
            // Exact f64 test of every candidate of the uncertain rows, then
            // one compaction pass over the rows after the first change.
            let mut write = 0usize;
            let mut next_uncertain = uncertain_rows.iter().peekable();
            let mut new_offsets = Vec::with_capacity(offsets.len());
            new_offsets.push(0);
            for center in 0..vertex_count {
                let (start, end) = (offsets[center], offsets[center + 1]);
                let exact = next_uncertain.peek() == Some(&&(center as u32));
                if exact {
                    next_uncertain.next();
                }
                let position = self.positions[center];
                for read in start..end {
                    let candidate = vertices[read];
                    let keep = !exact || {
                        let other = self.positions[candidate as usize];
                        let delta = [
                            other[0] - position[0],
                            other[1] - position[1],
                            other[2] - position[2],
                        ];
                        delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]
                            <= squared_radius
                    };
                    if keep {
                        vertices[write] = candidate;
                        write += 1;
                    }
                }
                new_offsets.push(write);
            }
            vertices.truncate(write);
            offsets = new_offsets;
        }
        check_euclidean_output_limit(&offsets, limits)?;
        Ok((offsets, vertices))
    }
}
