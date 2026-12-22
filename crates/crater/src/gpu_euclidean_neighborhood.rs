//! GPU all-vertex Euclidean radius neighborhoods, identical to
//! [`VertexNeighborhoodIndex::all_euclidean_neighborhoods`].
//!
//! The CPU tests every vertex of an x slab around each center, which grows
//! with the vertex count times the slab width. Here the GPU point tree of
//! the vertices returns every vertex whose f32 squared distance is within the
//! squared radius times (1 + 1e-5), sorted by index on the GPU
//! ([`crate::GpuPreparedRadiusNeighbors`]). The CPU then applies its exact
//! f64 test and distance to those candidates only, with the same limit errors
//! and the same `candidate_tests` diagnostic (slab sizes by binary search).
//! Meshes under 4096 vertices use the CPU scan.
use thiserror::Error;

use crate::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crate::gpu_mesh_query::{GpuPreparedRadiusNeighbors, GpuResidentRadiusRows};
use crate::neighborhood::{
    EuclideanNeighborhoods, NeighborhoodError, NeighborhoodLimits, NeighborhoodOptions,
    VertexNeighborhoodIndex, check_euclidean_output_limit,
};
use crate::pointcloud::PointCloud;

/// Below this many vertices the CPU scan is faster than a GPU round trip.
const GPU_MINIMUM_VERTICES: usize = 4096;

/// Errors of GPU Euclidean neighborhoods.
#[derive(Debug, Error)]
pub enum GpuEuclideanNeighborhoodError {
    #[error(transparent)]
    Gpu(#[from] GpuMeshAssetError),
    #[error(transparent)]
    Neighborhood(#[from] NeighborhoodError),
    #[error("could not prepare the vertex point tree: {0}")]
    PointCloud(String),
}

/// All-vertex Euclidean neighbor ids, the rows of
/// [`VertexNeighborhoodIndex::all_euclidean_neighborhoods`] without the
/// distances and diagnostics.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EuclideanNeighborIds {
    pub radius_bits: u64,
    offsets: Vec<usize>,
    vertices: Vec<u32>,
}

impl EuclideanNeighborIds {
    pub fn vertex_count(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// Sorted neighbor ids of `center`.
    pub fn neighbor_vertices(&self, center: u32) -> Option<&[u32]> {
        let center = center as usize;
        Some(&self.vertices[*self.offsets.get(center)?..*self.offsets.get(center + 1)?])
    }

    pub fn entry_count(&self) -> usize {
        self.vertices.len()
    }

    pub fn packed_offsets(&self) -> &[usize] {
        &self.offsets
    }

    pub fn packed_neighbor_vertices(&self) -> &[u32] {
        &self.vertices
    }
}

/// The vertices of one [`VertexNeighborhoodIndex`] as a GPU point tree.
pub struct GpuEuclideanNeighborhoodIndex {
    radius: GpuPreparedRadiusNeighbors,
    vertex_count: usize,
}

impl VertexNeighborhoodIndex {
    /// Uploads the vertex positions as a GPU point tree for
    /// [`Self::all_euclidean_neighborhoods_gpu`].
    pub fn prepare_gpu_euclidean(
        &self,
        device: &GpuMeshDevice,
    ) -> Result<GpuEuclideanNeighborhoodIndex, GpuEuclideanNeighborhoodError> {
        let cloud = PointCloud::new(self.f32_positions())
            .map_err(|error| GpuEuclideanNeighborhoodError::PointCloud(error.to_string()))?;
        let query = device.prepare_point_cloud_query(&cloud)?;
        Ok(GpuEuclideanNeighborhoodIndex {
            radius: query.prepare_radius_neighbors()?,
            vertex_count: self.vertex_count(),
        })
    }

    /// The neighbor ids of [`Self::all_euclidean_neighborhoods`] (same rows,
    /// same radius and output-limit errors), without distances or
    /// diagnostics. The GPU decides every candidate except those within f32
    /// error of the radius, whose rows the CPU rechecks in f64; other rows
    /// come straight from the download.
    pub async fn all_euclidean_neighbor_ids_gpu(
        &self,
        gpu: &mut GpuEuclideanNeighborhoodIndex,
        radius: f64,
        options: NeighborhoodOptions,
        limits: NeighborhoodLimits,
    ) -> Result<EuclideanNeighborIds, GpuEuclideanNeighborhoodError> {
        let mut output = EuclideanNeighborIds {
            radius_bits: radius.to_bits(),
            offsets: Vec::new(),
            vertices: Vec::new(),
        };
        self.all_euclidean_neighbor_ids_gpu_into(gpu, radius, options, limits, &mut output)
            .await?;
        Ok(output)
    }

    /// [`Self::all_euclidean_neighbor_ids_gpu`] written into `output`,
    /// reusing its host storage: a stream of calls (one per frame) then
    /// writes into memory that is already resident instead of faulting in
    /// fresh pages for every result. On success `output` holds exactly the
    /// rows `all_euclidean_neighbor_ids_gpu` returns; on error it is empty.
    pub async fn all_euclidean_neighbor_ids_gpu_into(
        &self,
        gpu: &mut GpuEuclideanNeighborhoodIndex,
        radius: f64,
        options: NeighborhoodOptions,
        limits: NeighborhoodLimits,
        output: &mut EuclideanNeighborIds,
    ) -> Result<(), GpuEuclideanNeighborhoodError> {
        let reuse = (
            std::mem::take(&mut output.offsets),
            std::mem::take(&mut output.vertices),
        );
        output.radius_bits = radius.to_bits();
        if !radius.is_finite() || radius < 0.0 {
            return Err(NeighborhoodError::InvalidRadius.into());
        }
        if gpu.vertex_count != self.vertex_count() {
            return Err(GpuMeshAssetError::Execution(
                "GPU neighborhood index belongs to another vertex set".into(),
            )
            .into());
        }
        if self.vertex_count() < GPU_MINIMUM_VERTICES {
            let rows = self.all_euclidean_neighborhoods(radius, options, limits)?;
            let (mut offsets, mut vertices) = reuse;
            offsets.clear();
            offsets.extend_from_slice(rows.packed_offsets());
            vertices.clear();
            vertices.extend_from_slice(rows.packed_neighbor_vertices());
            output.offsets = offsets;
            output.vertices = vertices;
            return Ok(());
        }
        // Exact rows: the uncertain pairs get the CPU's f64 test.
        let keep = |source: u32, candidate: u32| self.within_radius_f64(source, candidate, radius);
        let candidates = gpu
            .radius
            .candidates_exact(radius, options.include_center, &keep, reuse)
            .await?;
        let (offsets, vertices) = self.euclidean_ids_from_candidates(
            radius,
            options,
            limits,
            candidates.offsets,
            candidates.neighbors,
            candidates.sorted_row_capacity,
            &candidates.uncertain_rows,
        )?;
        output.offsets = offsets;
        output.vertices = vertices;
        Ok(())
    }

    /// The rows of [`Self::all_euclidean_neighbor_ids_gpu`] left resident on
    /// the GPU (on the GPU at every vertex count): the count pass, the f64
    /// decisions of the boundary pairs on the CPU and the GPU row layout run
    /// as there, then [`GpuResidentEuclideanNeighborIds::download`] emits the
    /// same rows into host memory. Fails (without a result) when the rows do
    /// not fit one GPU fill or the boundary pairs exceed the pair capacity;
    /// `all_euclidean_neighbor_ids_gpu` covers those cases.
    pub async fn all_euclidean_neighbor_ids_gpu_resident<'a>(
        &'a self,
        gpu: &'a mut GpuEuclideanNeighborhoodIndex,
        radius: f64,
        options: NeighborhoodOptions,
        limits: NeighborhoodLimits,
    ) -> Result<GpuResidentEuclideanNeighborIds<'a>, GpuEuclideanNeighborhoodError> {
        if !radius.is_finite() || radius < 0.0 {
            return Err(NeighborhoodError::InvalidRadius.into());
        }
        if gpu.vertex_count != self.vertex_count() {
            return Err(GpuMeshAssetError::Execution(
                "GPU neighborhood index belongs to another vertex set".into(),
            )
            .into());
        }
        let rows = gpu
            .radius
            .candidates_exact_resident(radius, options.include_center, &|source, candidate| {
                self.within_radius_f64(source, candidate, radius)
            })
            .await?;
        check_euclidean_output_limit(rows.offsets(), limits)?;
        Ok(GpuResidentEuclideanNeighborIds {
            index: self,
            rows,
            radius,
            options,
            limits,
        })
    }

    /// [`Self::all_euclidean_neighborhoods`] with the radius search on the
    /// GPU; the same result (or error).
    pub async fn all_euclidean_neighborhoods_gpu(
        &self,
        gpu: &mut GpuEuclideanNeighborhoodIndex,
        radius: f64,
        options: NeighborhoodOptions,
        limits: NeighborhoodLimits,
    ) -> Result<EuclideanNeighborhoods, GpuEuclideanNeighborhoodError> {
        if !radius.is_finite() || radius < 0.0 {
            return Err(NeighborhoodError::InvalidRadius.into());
        }
        if gpu.vertex_count != self.vertex_count() {
            return Err(GpuMeshAssetError::Execution(
                "GPU neighborhood index belongs to another vertex set".into(),
            )
            .into());
        }
        if self.vertex_count() < GPU_MINIMUM_VERTICES {
            return Ok(self.all_euclidean_neighborhoods(radius, options, limits)?);
        }
        let candidates = gpu.radius.candidates(radius).await?;
        Ok(self.euclidean_from_candidates(
            radius,
            options,
            limits,
            &candidates.offsets,
            &candidates.neighbors,
            candidates.sorted_row_capacity,
        )?)
    }
}

/// Exact Euclidean neighbor-id rows resident on the GPU, from
/// [`VertexNeighborhoodIndex::all_euclidean_neighbor_ids_gpu_resident`].
/// The rows use the packed download format; [`Self::download`] emits them
/// into host memory as [`EuclideanNeighborIds`].
pub struct GpuResidentEuclideanNeighborIds<'a> {
    index: &'a VertexNeighborhoodIndex,
    rows: GpuResidentRadiusRows<'a>,
    radius: f64,
    options: NeighborhoodOptions,
    limits: NeighborhoodLimits,
}

impl GpuResidentEuclideanNeighborIds<'_> {
    /// Total neighbor ids of all rows.
    pub fn entry_count(&self) -> usize {
        self.rows.offsets().last().copied().unwrap_or(0)
    }

    /// Row offsets (`vertex_count + 1` u32), the u32 word offset of each
    /// packed row, and the packed rows (per row one of: u32 ids, two 16-bit
    /// differences to the center per word, or runs of consecutive ids; rows
    /// over the GPU long-row capacity are unsorted). Read-only; `None` when
    /// no vertex has a neighbor.
    pub fn buffers(&self) -> Option<(&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer)> {
        self.rows.buffers()
    }

    /// GPU->CPU emit: the rows of `all_euclidean_neighbor_ids_gpu`.
    pub async fn download(self) -> Result<EuclideanNeighborIds, GpuEuclideanNeighborhoodError> {
        let candidates = self.rows.download().await?;
        let (offsets, vertices) = self.index.euclidean_ids_from_candidates(
            self.radius,
            self.options,
            self.limits,
            candidates.offsets,
            candidates.neighbors,
            candidates.sorted_row_capacity,
            &candidates.uncertain_rows,
        )?;
        Ok(EuclideanNeighborIds {
            radius_bits: self.radius.to_bits(),
            offsets,
            vertices,
        })
    }
}
