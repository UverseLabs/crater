//! Complete statistical-outlier results with independent GPU storage.
use super::{
    GpuMeshAssetError, GpuMeshAssetResult, GpuMeshDevice, GpuPreparedStatisticalOutliers,
    GpuStatisticalOutliers, STATISTICAL_FETCH_CAPACITY, bytes, create_init_buffer,
    dispatch_dimensions_for_workgroup, finish_submission, mapping_progress, oneshot,
    wait_submission,
};

const HEADER_BYTES: u64 = 64;
const STORAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE;
const READBACK: wgpu::BufferUsages =
    wgpu::BufferUsages::MAP_READ.union(wgpu::BufferUsages::COPY_DST);
const OUTPUT: wgpu::BufferUsages = STORAGE
    .union(wgpu::BufferUsages::COPY_SRC)
    .union(wgpu::BufferUsages::COPY_DST);

fn buffer(
    device: &GpuMeshDevice,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.raw_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

fn split(value: f64) -> [u32; 2] {
    let bits = value.to_bits();
    [(bits >> 32) as u32, bits as u32]
}

fn join(words: &[u32]) -> f64 {
    f64::from_bits((u64::from(words[0]) << 32) | u64::from(words[1]))
}

async fn mapped_words(
    device: &GpuMeshDevice,
    staging: &wgpu::Buffer,
    submission: wgpu::SubmissionIndex,
) -> GpuMeshAssetResult<Vec<u32>> {
    let _unmap = mapping_progress::MappingUnmapGuard::new(staging);
    let slice = staging.slice(..);
    let (sender, receiver) = oneshot::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    finish_submission(device, Some(submission), receiver).await?;
    let view = slice
        .get_mapped_range()
        .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
    Ok(bytemuck::cast_slice(&view).to_vec())
}

/// Prepared scoring, threshold and ordered-compaction pipelines for one immutable cloud.
pub struct GpuPreparedStatisticalClassifier {
    scoring: GpuPreparedStatisticalOutliers,
    pipelines: [wgpu::ComputePipeline; 5],
    ranks: wgpu::Buffer,
    group_starts: wgpu::Buffer,
    block_starts: wgpu::Buffer,
    rows: (u32, u32),
    groups: (u32, u32),
}

impl GpuPreparedStatisticalOutliers {
    /// Adds complete resident classification to this prepared scoring batch.
    pub fn into_classifier(self) -> GpuMeshAssetResult<GpuPreparedStatisticalClassifier> {
        let device = &self.device;
        device.check_device()?;
        let rows = dispatch_dimensions_for_workgroup(device.raw_limits(), self.count, 256)?;
        let groups = dispatch_dimensions_for_workgroup(device.raw_limits(), self.groups, 256)?;
        let ranks = buffer(
            device,
            "Statistical outlier local ranks",
            bytes::<u32>(self.count)?,
            STORAGE,
        );
        let group_starts = buffer(
            device,
            "Statistical outlier group prefixes",
            bytes::<u32>(self.groups)?,
            STORAGE,
        );
        let block_starts = buffer(
            device,
            "Statistical outlier block prefixes",
            bytes::<u32>(self.groups.div_ceil(256))?,
            STORAGE,
        );
        let raw = device.raw_device();
        let module = raw.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Statistical outlier classification"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("shaders/gpu_softf64.wgsl"),
                    include_str!("shaders/gpu_statistical_classification.wgsl")
                )
                .into(),
            ),
        });
        let pipelines = [
            "threshold_bounds",
            "classify_rows",
            "scan_groups",
            "scan_blocks",
            "scatter_ids",
        ]
        .map(|entry| {
            raw.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        Ok(GpuPreparedStatisticalClassifier {
            scoring: self,
            pipelines,
            ranks,
            group_starts,
            block_starts,
            rows,
            groups,
        })
    }
}

impl GpuPreparedStatisticalClassifier {
    /// Returns completed scores, binary64 means, threshold and both source-ordered ID streams.
    /// The ordinary path transfers a 64-byte completion header. When certification needs the
    /// sequential host threshold, the released classifier resolves the boundary and its result
    /// is uploaded before this future returns. Each result owns its buffers.
    pub async fn classify_resident(
        &mut self,
        multiplier: f64,
    ) -> GpuMeshAssetResult<GpuClassifiedStatisticalOutliers> {
        if !multiplier.is_finite() || multiplier < 0.0 {
            return Err(GpuMeshAssetError::Execution(
                "the deviation multiplier must be finite and non-negative".into(),
            ));
        }
        let count = self.scoring.count;
        let groups = self.scoring.groups;
        let effective = self.scoring.effective;
        let device = self.scoring.device.clone();
        device.check_device()?;
        let scoring = &mut self.scoring;
        let raw = device.raw_device();
        let size = bytes::<u32>(count)?;
        let scores = buffer(
            &device,
            "Classified statistical outlier scores",
            size,
            OUTPUT,
        );
        let means = buffer(
            &device,
            "Classified statistical outlier binary64 means",
            size * 2,
            OUTPUT,
        );
        let inliers = buffer(&device, "Statistical inlier source IDs", size, OUTPUT);
        let outliers = buffer(&device, "Statistical outlier source IDs", size, OUTPUT);
        let summary = buffer(
            &device,
            "Statistical classification summary",
            HEADER_BYTES,
            OUTPUT,
        );
        let staging = buffer(
            &device,
            "Statistical classification status",
            HEADER_BYTES,
            READBACK,
        );
        // Constants depend solely on the public call's parameters and buffer shape.
        let rounds = 16.0 + groups.div_ceil(256) as f64 + 8.0;
        let relative = 4.0 * rounds * 2.0_f64.powi(-52) + 2.0_f64.powi(-46);
        let mut params = [0u32; 16];
        params[0] = count as u32;
        params[1] = groups as u32;
        for (slot, value) in [
            multiplier,
            1.0 - relative,
            1.0 + relative,
            1.0e-140,
            1.0e140,
        ]
        .into_iter()
        .enumerate()
        {
            params[2 + slot * 2..4 + slot * 2].copy_from_slice(&split(value));
        }
        // Soft arithmetic here has finite operands. Even the largest distance
        // between two binary32 positions stays below 2^131.
        params[12] = u32::from(multiplier <= 1.0e90);
        let uniform = create_init_buffer(
            raw,
            "Statistical classification parameters",
            bytemuck::cast_slice(&params),
            wgpu::BufferUsages::UNIFORM,
        );
        let mut encoder = raw.create_command_encoder(&Default::default());
        // The classifier feeds the resident kNN rows directly to the score
        // passes. The legacy staging copies are needed only by its host fallback.
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Statistical outlier neighbors"),
                timestamp_writes: None,
            });
            for phase in 0..scoring.knn.passes.len() {
                scoring.knn.encode_group(&mut pass, phase as u32);
            }
        }
        scoring.encode_scores(&mut encoder);
        encoder.copy_buffer_to_buffer(&scoring.means, 0, &means, 0, size * 2);
        encoder.copy_buffer_to_buffer(&scoring.scores, 0, &scores, 0, size);
        let bindings = [
            &uniform,
            &scoring.totals,
            &means,
            &scores,
            &summary,
            &self.ranks,
            &self.group_starts,
            &self.block_starts,
            &inliers,
            &outliers,
            &scoring.stats,
        ];
        for ((pipeline, indices), (x, y)) in self
            .pipelines
            .iter()
            .zip([
                &[0, 1, 4, 10][..],
                &[0, 2, 3, 4, 5, 6],
                &[0, 6, 7],
                &[0, 4, 7],
                &[0, 5, 6, 7, 8, 9],
            ])
            .zip([(1, 1), self.rows, self.groups, (1, 1), self.rows])
        {
            let entries: Vec<_> = indices
                .iter()
                .map(|&i| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: bindings[i].as_entire_binding(),
                })
                .collect();
            let bind = raw.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Statistical classification pass"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Statistical outlier classification"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(x, y, 1);
        }
        encoder.copy_buffer_to_buffer(&summary, 0, &staging, 0, HEADER_BYTES);
        let sub = device.raw_queue().submit([encoder.finish()]);
        let mut words = mapped_words(&device, &staging, sub).await?;
        let host_fallback = words[11] != 0 || words[10] as usize > STATISTICAL_FETCH_CAPACITY;
        let mut exact_threshold = false;
        if host_fallback {
            let mut transfer = raw.create_command_encoder(&Default::default());
            scoring.encode_score_readback(&mut transfer)?;
            let submission = device.raw_queue().submit([transfer.finish()]);
            let legacy = super::GpuResidentStatisticalOutliers {
                batch: scoring,
                submission: Some(submission),
            };
            let host = legacy.download(multiplier).await?;
            exact_threshold = host.exact_threshold;
            words[0..2].copy_from_slice(&split(host.global_mean));
            words[2..4].copy_from_slice(&split(host.population_standard_deviation));
            words[4..6].copy_from_slice(&split(host.threshold));
            words[10] = host.threshold_rechecks as u32;
            words[11] = 1;
            words[12] = host.inlier_indices.len() as u32;
            words[13] = host.outlier_indices.len() as u32;
            words[14] = host.rechecked_samples;
            let queue = device.raw_queue();
            for (target, ids) in [
                (&inliers, &host.inlier_indices),
                (&outliers, &host.outlier_indices),
            ] {
                if !ids.is_empty() {
                    queue.write_buffer(target, 0, bytemuck::cast_slice(ids));
                }
            }
            queue.write_buffer(&summary, 0, bytemuck::cast_slice(&words));
            wait_submission(&device, queue.submit([])).await?;
        }
        let inlier_count = words[12] as usize;
        let outlier_count = words[13] as usize;
        if inlier_count.checked_add(outlier_count) != Some(count) {
            return Err(GpuMeshAssetError::Execution(
                "invalid resident statistical classification counts".into(),
            ));
        }
        Ok(GpuClassifiedStatisticalOutliers {
            device,
            means,
            scores,
            inliers,
            outliers,
            global_mean: join(&words[0..2]),
            population_standard_deviation: join(&words[2..4]),
            threshold: join(&words[4..6]),
            effective_neighbors: effective,
            rechecked_samples: words[14],
            threshold_rechecks: words[10] as usize,
            host_fallback,
            exact_threshold,
            inlier_count,
            outlier_count,
            summary,
        })
    }
}

/// An independently retained, completed statistical classification. The first
/// inlier_count() and outlier_count() words of the corresponding buffers are
/// the ascending source IDs.
pub struct GpuClassifiedStatisticalOutliers {
    device: GpuMeshDevice,
    means: wgpu::Buffer,
    scores: wgpu::Buffer,
    inliers: wgpu::Buffer,
    outliers: wgpu::Buffer,
    summary: wgpu::Buffer,
    global_mean: f64,
    population_standard_deviation: f64,
    threshold: f64,
    effective_neighbors: usize,
    rechecked_samples: u32,
    threshold_rechecks: usize,
    host_fallback: bool,
    exact_threshold: bool,
    inlier_count: usize,
    outlier_count: usize,
}

impl GpuClassifiedStatisticalOutliers {
    /// The WebGPU device owning the retained buffers.
    pub fn device(&self) -> &wgpu::Device {
        self.device.raw_device()
    }
    /// One binary64 mean (high word first) per source sample.
    pub fn means_buffer(&self) -> &wgpu::Buffer {
        &self.means
    }
    pub fn scores_buffer(&self) -> &wgpu::Buffer {
        &self.scores
    }
    pub fn inliers_buffer(&self) -> &wgpu::Buffer {
        &self.inliers
    }
    pub fn outliers_buffer(&self) -> &wgpu::Buffer {
        &self.outliers
    }
    pub fn inlier_count(&self) -> usize {
        self.inlier_count
    }
    pub fn outlier_count(&self) -> usize {
        self.outlier_count
    }
    pub fn used_host_fallback(&self) -> bool {
        self.host_fallback
    }
    pub fn threshold(&self) -> f64 {
        self.threshold
    }
    /// Words 0..6 contain the binary64 global mean, deviation and threshold
    /// (high word first). Words 12 and 13 are the inlier and outlier counts.
    pub fn summary_buffer(&self) -> &wgpu::Buffer {
        &self.summary
    }

    /// Copies and maps the f32 scores and both ordered source ID lists.
    pub async fn download(&self) -> GpuMeshAssetResult<GpuStatisticalOutliers> {
        let n = self.inlier_count + self.outlier_count;
        let size = bytes::<u32>(n)?;
        let in_bytes = bytes::<u32>(self.inlier_count)?;
        let staging = buffer(
            &self.device,
            "Complete statistical classification readback",
            size * 2,
            READBACK,
        );
        let mut encoder = self
            .device
            .raw_device()
            .create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.scores, 0, &staging, 0, size);
        if in_bytes > 0 {
            encoder.copy_buffer_to_buffer(&self.inliers, 0, &staging, size, in_bytes);
        }
        if in_bytes < size {
            encoder.copy_buffer_to_buffer(
                &self.outliers,
                0,
                &staging,
                size + in_bytes,
                size - in_bytes,
            );
        }
        let sub = self.device.raw_queue().submit([encoder.finish()]);
        let words = mapped_words(&self.device, &staging, sub).await?;
        let (scores, ids) = words.split_at(n);
        Ok(GpuStatisticalOutliers {
            mean_neighbor_distances: scores.iter().copied().map(f32::from_bits).collect(),
            global_mean: self.global_mean,
            population_standard_deviation: self.population_standard_deviation,
            threshold: self.threshold,
            effective_neighbors: self.effective_neighbors,
            inlier_indices: ids[..self.inlier_count].to_vec(),
            outlier_indices: ids[self.inlier_count..].to_vec(),
            rechecked_samples: self.rechecked_samples,
            threshold_rechecks: self.threshold_rechecks,
            exact_threshold: self.exact_threshold,
        })
    }
}
