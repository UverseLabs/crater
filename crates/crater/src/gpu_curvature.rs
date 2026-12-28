//! GPU-resident interior Gaussian angle defects of a [`GpuMeshAsset`]: per
//! vertex `2π − Σ` incident corner angles, the quantity of
//! [`crate::curvature::PreparedInteriorAngleDefects::sample`]
//! (`gpu_angle_defects.wgsl`). Corner angles are f32 `atan2(|e1×e2|, e1·e2)`
//! with a compensated sum; the f64 CPU values agree within about 1e-6. Like
//! the CPU preparation, callers should validate that the mesh is a closed
//! interior manifold: other vertices get a value without a meaning. Asset
//! position updates are followed without re-preparation.
use futures_channel::oneshot;

use crate::gpu_asset::{GpuMeshAsset, GpuMeshAssetError, GpuMeshAssetResult, GpuMeshDevice};

/// Reusable output and pass for one asset.
pub struct GpuPreparedAngleDefects {
    device: GpuMeshDevice,
    vertex_count: usize,
    defects: wgpu::Buffer,
    readback: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    dispatch: (u32, u32),
}

impl GpuMeshDevice {
    pub fn prepare_angle_defects(
        &self,
        asset: &GpuMeshAsset,
    ) -> GpuMeshAssetResult<GpuPreparedAngleDefects> {
        self.check_device()?;
        let vertex_count = asset.vertex_count();
        if vertex_count == 0 {
            return Err(GpuMeshAssetError::EmptyTopology);
        }
        let limits = self.raw_limits();
        let groups = vertex_count.div_ceil(256);
        let max = limits.max_compute_workgroups_per_dimension as usize;
        let x = groups.min(max);
        let y = groups.div_ceil(x);
        if y > max {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "angle-defect dispatch dimensions",
                required: y as u64,
                limit: max as u64,
            });
        }
        let device = self.raw_device();
        let size = vertex_count as u64 * 4;
        let defects = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute resident angle defects"),
            size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute angle-defect readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU angle-defect shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gpu_angle_defects.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("BoolCompute GPU angle-defect pipeline"),
            layout: None,
            module: &shader,
            entry_point: Some("angle_defects"),
            compilation_options: Default::default(),
            cache: None,
        });
        let buffers = [
            asset.position_buffer(),
            asset.triangle_buffer(),
            asset.vertex_incident_offset_buffer(),
            asset.vertex_incident_triangle_buffer(),
            &defects,
        ];
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BoolCompute angle-defect bind group"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        Ok(GpuPreparedAngleDefects {
            device: self.clone(),
            vertex_count,
            defects,
            readback,
            pipeline,
            bind_group,
            dispatch: (x as u32, y as u32),
        })
    }
}

impl GpuPreparedAngleDefects {
    fn submit(&self, encoder: wgpu::CommandEncoder) -> wgpu::SubmissionIndex {
        self.device.raw_queue().submit([encoder.finish()])
    }

    /// Every vertex's defect into the resident buffer, in one submission.
    pub fn compute_resident(&mut self) -> GpuMeshAssetResult<GpuResidentAngleDefects<'_>> {
        self.device.check_device()?;
        let mut encoder =
            self.device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU angle defects"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU angle defects"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(self.dispatch.0, self.dispatch.1, 1);
        }
        let submission = self.submit(encoder);
        Ok(GpuResidentAngleDefects {
            batch: self,
            submission: Some(submission),
        })
    }

    /// Uploads CPU defects into the same resident buffer, for an A/B.
    pub fn upload_cpu_defects_resident(
        &mut self,
        defects: &[f64],
    ) -> GpuMeshAssetResult<GpuResidentAngleDefects<'_>> {
        self.device.check_device()?;
        if defects.len() != self.vertex_count {
            return Err(GpuMeshAssetError::Execution(
                "angle-defect upload does not match the vertex count".into(),
            ));
        }
        let packed: Vec<f32> = defects.iter().map(|&d| d as f32).collect();
        self.device
            .raw_queue()
            .write_buffer(&self.defects, 0, bytemuck::cast_slice(&packed));
        let encoder = self
            .device
            .raw_device()
            .create_command_encoder(&Default::default());
        let submission = self.submit(encoder);
        Ok(GpuResidentAngleDefects {
            batch: self,
            submission: Some(submission),
        })
    }
}

/// Resident defects ([`Self::buffer`], f32 per vertex) once complete.
pub struct GpuResidentAngleDefects<'a> {
    batch: &'a mut GpuPreparedAngleDefects,
    submission: Option<wgpu::SubmissionIndex>,
}

impl GpuResidentAngleDefects<'_> {
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.batch.defects
    }

    /// Waits for the submission without reading data back.
    pub async fn wait_retain(&mut self) -> GpuMeshAssetResult<()> {
        let Some(submission) = self.submission.clone() else {
            return self.batch.device.check_device();
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.batch.device.finish_polled(submission).await?;
            self.submission = None;
            self.batch.device.check_device()
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = submission;
            let (sender, receiver) = oneshot::channel();
            self.batch
                .device
                .raw_queue()
                .on_submitted_work_done(move || {
                    let _ = sender.send(());
                });
            receiver
                .await
                .map_err(|_| GpuMeshAssetError::Execution("work-done callback dropped".into()))?;
            self.submission = None;
            self.batch.device.check_device()
        }
    }

    /// The defects, copied behind the pass in queue order (no separate wait
    /// for the pass).
    pub async fn download(self) -> GpuMeshAssetResult<Vec<f32>> {
        let _ = self.submission;
        let batch = &mut *self.batch;
        let device = &batch.device;
        device.check_device()?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(batch.vertex_count)
            .map_err(|_| GpuMeshAssetError::Allocation {
                resource: "angle defects",
            })?;
        let mut encoder = device
            .raw_device()
            .create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&batch.defects, 0, &batch.readback, 0, batch.defects.size());
        let submission = device.raw_queue().submit([encoder.finish()]);
        let slice = batch.readback.slice(..);
        let (sender, receiver) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let pending = crate::gpu_pending_map::PendingMap::new(&batch.readback);
        // The output's pages are faulted in while the pass runs and the copy
        // crosses the bus (the wait below), so the mapped values land in
        // resident memory: at 1.3 M vertices the host copy drops from 0.6 to
        // 0.3 ms.
        values.resize(batch.vertex_count, 0.0f32);
        #[cfg(not(target_arch = "wasm32"))]
        device.finish_polled(submission).await?;
        #[cfg(target_arch = "wasm32")]
        let _ = submission;
        let mapped = receiver.await.map_err(|_| {
            GpuMeshAssetError::Execution("angle-defect map callback dropped".into())
        })?;
        pending.settled();
        if let Err(error) = mapped {
            batch.readback.unmap();
            return Err(GpuMeshAssetError::Execution(error.to_string()));
        }
        values.copy_from_slice(bytemuck::cast_slice::<u8, f32>(
            &slice
                .get_mapped_range()
                .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?,
        ));
        batch.readback.unmap();
        device.check_device()?;
        Ok(values)
    }
}
