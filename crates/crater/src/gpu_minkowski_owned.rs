//! Fenced device storage for a complete indexed hull and all original source pairs.
use super::*;
use crate::gpu_asset::GpuMeshDevice;
use crate::gpu_convex::download_resident_words;

/// Reusable kernels for rich Minkowski reports that remain on their creating device.
pub struct GpuOwnedMinkowskiBuilder<'builder, 'solver> {
    original: &'builder GpuResidentMinkowskiBuilder<'solver>,
    hull: GpuCompleteResidentHullBuilder<'builder>,
    kernels: Option<[ComputePipeline; 2]>,
}

/// The completed report returned by a fallback-enabled operation.
pub enum GpuMinkowskiReportOutput {
    Resident(GpuOwnedMinkowskiReport),
    Host(ConvexMinkowskiResult),
}

/// An independent device result. The hull includes the whole candidate disposition,
/// facet boundaries and source ranks. The other two buffers hold ordered provenance.
pub struct GpuOwnedMinkowskiReport {
    device: GpuMeshDevice,
    hull: GpuResidentConvexHull,
    vertices: usize,
    records: Buffer,
    pairs: Buffer,
    pair_length: usize,
    source_count: usize,
    candidate_count: usize,
    operation: ConvexMinkowskiOperation,
}

impl<'solver> GpuResidentMinkowskiBuilder<'solver> {
    /// Prepare the opt-in whole-cloud and source-pair programs. No operand geometry
    /// is considered until a call to [`GpuOwnedMinkowskiBuilder::try_prepared`].
    pub async fn owned_reports(
        &self,
    ) -> Result<GpuOwnedMinkowskiBuilder<'_, 'solver>, GpuMeshAssetError> {
        let kernels = crate::gpu_convex::checked_gpu_batch(
            &self.solver.device,
            "Minkowski provenance pipelines",
            || {
                self.kernels.as_ref().map(|_| {
                    let device = self.solver.device.raw_device();
                    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("Minkowski original source groups"),
                        source: wgpu::ShaderSource::Wgsl(
                            include_str!("shaders/gpu_minkowski_owned.wgsl").into(),
                        ),
                    });
                    ["offsets", "expand"].map(|entry| {
                        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some(entry),
                            layout: None,
                            module: &shader,
                            entry_point: Some(entry),
                            compilation_options: Default::default(),
                            cache: None,
                        })
                    })
                })
            },
        )
        .await?;
        Ok(GpuOwnedMinkowskiBuilder {
            original: self,
            hull: self.hull.complete_resident(),
            kernels,
        })
    }
}

impl GpuOwnedMinkowskiBuilder<'_, '_> {
    /// Return the full report. A certificate decline uses the reference CPU prepared
    /// solver, which applies the original resource limits and source ordering.
    pub async fn prepared(
        &self,
        left: &GpuMinkowskiOperand,
        right: &GpuMinkowskiOperand,
        operation: ConvexMinkowskiOperation,
        options: ConvexMinkowskiOptions,
    ) -> GpuResult<GpuMinkowskiReportOutput> {
        if let Some(report) = self.try_prepared(left, right, operation, options).await? {
            return Ok(GpuMinkowskiReportOutput::Resident(report));
        }
        let report = crate::minkowski::convex_minkowski_prepared(
            &left.prepared,
            &right.prepared,
            operation,
            options,
        )?;
        Ok(GpuMinkowskiReportOutput::Host(report))
    }

    /// Construct the full owned report and fence the finished pair expansion on the device.
    /// Existing resource-option errors propagate. Unsupported devices, tight output
    /// budgets, and inconclusive hull certificates return `Ok(None)`.
    pub async fn try_prepared(
        &self,
        left: &GpuMinkowskiOperand,
        right: &GpuMinkowskiOperand,
        operation: ConvexMinkowskiOperation,
        options: ConvexMinkowskiOptions,
    ) -> GpuResult<Option<GpuOwnedMinkowskiReport>> {
        let builder = self.original;
        let solver = builder.solver;
        solver.check_operands(left, right)?;
        solver.last_used_gpu.store(false, Ordering::Relaxed);
        let (source_count, count) = prepared_pair_counts(&left.prepared, &right.prepared, options)?;
        let Some(kernels) = &self.kernels else {
            return Ok(None);
        };
        let limits = solver.device.raw_limits();
        let max_bytes = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        // Every source list is a partition of its original operand. All output lists
        // together have at most source_count pairs on a distinct-candidate certificate.
        if count > options.limits.maximum_unique_candidates
            || source_count > options.limits.maximum_output_provenance_pairs
            || source_count > u32::MAX as usize
            || source_count > usize::MAX / 8
            || source_count.div_ceil(64) > limits.max_compute_workgroups_per_dimension as usize
            || 8 * source_count as u64 > max_bytes
        {
            return Ok(None);
        }
        for input in [left, right] {
            let words = 1
                + input.prepared.point_count() as u64
                + input.prepared.unique_point_count() as u64;
            if words > u32::MAX as u64 || 4 * words > max_bytes {
                return Ok(None);
            }
        }
        let Some(result) = builder
            .certified_with_hull(left, right, operation, count, Some(&self.hull))
            .await?
        else {
            return Ok(None);
        };
        // Bound the single-invocation prefix pass; expansion itself is parallel per pair.
        let vertices = result.vertices;
        if vertices > 8192 || 4 * (2 * vertices + 1) as u64 > max_bytes {
            return Ok(None);
        }
        let groups = |operand: &GpuMinkowskiOperand| -> Result<Vec<u32>, GpuMeshAssetError> {
            let input = operand.prepared.point_sources();
            let words = input.len() + 1 + operand.prepared.point_count();
            let mut table = Vec::new();
            table
                .try_reserve_exact(words)
                .map_err(|_| GpuMeshAssetError::Allocation {
                    resource: "Minkowski source groups",
                })?;
            let mut offset = input.len() + 1;
            table.push(offset as u32);
            for ids in input {
                offset += ids.len();
                table.push(offset as u32);
            }
            for ids in input {
                table.extend(ids.iter().map(|&id| id as u32));
            }
            Ok(table)
        };
        let left_ids = groups(left)?;
        let right_ids = groups(right)?;
        let (records, pairs, submission) = crate::gpu_convex::checked_gpu_batch(
            &solver.device,
            "Minkowski original source pairs",
            || {
                let left_ids = crate::gpu_convex::upload_words(
                    &solver.device,
                    bytemuck::cast_slice(&left_ids),
                    Usage::STORAGE,
                );
                let right_ids = crate::gpu_convex::upload_words(
                    &solver.device,
                    bytemuck::cast_slice(&right_ids),
                    Usage::STORAGE,
                );
                let records = builder.buffer(
                    "Minkowski vertex provenance offsets",
                    4 * (2 * vertices + 1),
                    Usage::STORAGE | Usage::COPY_SRC,
                );
                let pairs = builder.buffer(
                    "Minkowski complete original pairs",
                    8 * source_count,
                    Usage::STORAGE | Usage::COPY_SRC,
                );
                let params = [
                    count as u32,
                    right.prepared.unique_point_count() as u32,
                    vertices as u32,
                    source_count as u32,
                    0,
                    0,
                    0,
                    0,
                ];
                let mut encoder = solver
                    .device
                    .raw_device()
                    .create_command_encoder(&Default::default());
                let support = &builder
                    .kernels
                    .as_ref()
                    .expect("certified device pipelines")[4];
                builder.dispatch_with_upload(
                    true,
                    &mut encoder,
                    support,
                    &[count as u32, 0, 0, 0, 0, 0, vertices as u32, 0],
                    &[
                        (3, &result.ordered),
                        (6, result.hull.buffer()),
                        (8, &records),
                    ],
                    vertices,
                );
                builder.dispatch_with_upload(
                    true,
                    &mut encoder,
                    &kernels[0],
                    &params,
                    &[(1, &left_ids), (2, &right_ids), (3, &records)],
                    1,
                );
                builder.dispatch_with_upload(
                    true,
                    &mut encoder,
                    &kernels[1],
                    &params,
                    &[(1, &left_ids), (2, &right_ids), (3, &records), (4, &pairs)],
                    source_count,
                );
                // The final extent is the only readback. Mapping it fences the preceding writes
                // to both independently owned buffers, including all original pair IDs.
                encoder.copy_buffer_to_buffer(
                    &records,
                    8 * vertices as u64,
                    &result.readback,
                    0,
                    4,
                );
                let submission = solver.device.raw_queue().submit([encoder.finish()]);
                (records, pairs, submission)
            },
        )
        .await?;
        let slice = result.readback.slice(..);
        solver.finish(submission, [map_read(&slice)]).await?;
        let pair_length = first_mapped_word(&slice)? as usize;
        result.readback.unmap();
        solver.device.check_device()?;
        if !(vertices..=source_count).contains(&pair_length) {
            return Err(
                GpuMeshAssetError::Execution("invalid Minkowski source offsets".into()).into(),
            );
        }
        solver.last_used_gpu.store(true, Ordering::Relaxed);
        Ok(Some(GpuOwnedMinkowskiReport {
            device: solver.device.clone(),
            hull: result.hull,
            vertices,
            records,
            pairs,
            pair_length,
            source_count,
            candidate_count: count,
            operation,
        }))
    }
}

impl GpuOwnedMinkowskiReport {
    /// The device that owns the hull and provenance buffers.
    pub fn device(&self) -> &wgpu::Device {
        self.device.raw_device()
    }

    /// Submit work consuming this result on the queue that fenced its construction.
    pub fn queue(&self) -> &wgpu::Queue {
        self.device.raw_queue()
    }

    /// Complete packed hull, including the disposition of every candidate.
    pub fn hull(&self) -> &GpuResidentConvexHull {
        &self.hull
    }
    /// First V words contain the unique-group Cartesian ordinals of the hull vertices.
    /// The following V+1 words index the original source-pair buffer by output vertex.
    pub fn provenance_records(&self) -> &Buffer {
        &self.records
    }
    /// The first [`Self::pair_count`] entries are original (left, right) u32 source IDs.
    pub fn source_pairs(&self) -> &Buffer {
        &self.pairs
    }
    pub fn pair_count(&self) -> usize {
        self.pair_length
    }
    pub fn vertex_count(&self) -> usize {
        self.vertices
    }
    /// Original Cartesian count before removing duplicate operand points.
    pub fn source_pair_count(&self) -> usize {
        self.source_count
    }
    /// Number of distinct certified candidate points, equal to the unique-group pair count.
    pub fn candidate_pair_count(&self) -> usize {
        self.candidate_count
    }
    pub fn operation(&self) -> ConvexMinkowskiOperation {
        self.operation
    }
    /// Download the fenced result and construct the corresponding complete host report.
    pub async fn materialize(&self) -> GpuResult<ConvexMinkowskiResult> {
        let hull = self
            .hull
            .materialize_with_readback::<true>()
            .await
            .map_err(|err| match err {
                GpuConvexHullError::Gpu(gpu) => super::super::GpuConvexMinkowskiError::from(gpu),
                GpuConvexHullError::Hull(hull) => super::super::GpuConvexMinkowskiError::from(hull),
            })?;
        let words =
            download_resident_words(&self.device, &self.records, 2 * self.vertices + 1).await?;
        let pairs =
            download_resident_words(&self.device, &self.pairs, 2 * self.pair_length).await?;
        let ends = &words[self.vertices..];
        if ends.first() != Some(&0) || ends.last().copied() != Some(self.pair_length as u32) {
            return Err(
                GpuMeshAssetError::Execution("invalid Minkowski source offsets".into()).into(),
            );
        }
        let mut provenance = Vec::new();
        provenance.try_reserve_exact(self.vertices).map_err(|_| {
            ConvexMinkowskiError::CapacityUnavailable {
                collection: "output vertex provenance",
                count: self.vertices,
            }
        })?;
        for (index, range) in ends.windows(2).enumerate() {
            let (start, end) = (range[0] as usize, range[1] as usize);
            if start >= end || end > self.pair_length {
                return Err(
                    GpuMeshAssetError::Execution("invalid Minkowski source range".into()).into(),
                );
            }
            let count = end - start;
            let mut source_pairs = Vec::new();
            source_pairs.try_reserve_exact(count).map_err(|_| {
                ConvexMinkowskiError::CapacityUnavailable {
                    collection: "support source pairs",
                    count,
                }
            })?;
            source_pairs.extend(pairs[2 * start..2 * end].chunks_exact(2).map(|v| {
                MinkowskiSourcePair {
                    left_point: v[0] as usize,
                    right_point: v[1] as usize,
                }
            }));
            provenance.push(MinkowskiVertexProvenance {
                output_vertex: index as u32,
                source_pairs,
            });
        }
        Ok(ConvexMinkowskiResult {
            operation: self.operation,
            candidate_hull: hull,
            vertex_provenance: provenance,
            source_pair_count: self.source_count,
            candidate_pair_count: self.candidate_count,
            unique_candidate_count: self.candidate_count,
        })
    }
}
