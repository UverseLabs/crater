//! Experimental all-free uniform smoothing, lambda 0.5 and 0..50 passes.
//! Source-index connectivity is prepared on CPU once. Every call starts from
//! the immutable source; intermediate positions remain on GPU. This is not the
//! full policy-rich smoothing API or a performance recommendation.
use crate::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crate::gpu_mesh_smoothing::encoded::{ENCODE_MIN_VERTICES, EncodedPositions};
use crate::{Mesh, NeighborhoodLimits, VertexNeighborhoodIndex};
use futures_channel::oneshot;
use wgpu::util::DeviceExt;

type Result<T> = std::result::Result<T, GpuMeshAssetError>;
/// `@workgroup_size` of `gpu_smoothing.wgsl`; the WebGPU default limit.
const WORKGROUP_SIZE: u32 = 256;
fn invalid(message: &str) -> GpuMeshAssetError {
    GpuMeshAssetError::Execution(message.into())
}

pub struct GpuPreparedUniformSmoothing {
    device: GpuMeshDevice,
    source: wgpu::Buffer,
    output: [wgpu::Buffer; 2],
    bindings: [wgpu::BindGroup; 2],
    pipeline: wgpu::ComputePipeline,
    completion: wgpu::Buffer,
    download_staging: Option<wgpu::Buffer>,
    /// The compressed download, from ENCODE_MIN_VERTICES vertices.
    encoded: Option<Box<EncodedPositions>>,
    upload_packing: Vec<[f32; 4]>,
    count: u32,
}

impl GpuMeshDevice {
    /// Prepare sorted unique non-self neighbors; open and non-manifold meshes
    /// are retained. Numeric input is bounded to abs(coordinate) <= 1e20 and
    /// four million vertices; unsupported inputs return an error, never weld.
    pub async fn prepare_uniform_smoothing(
        &self,
        mesh: &Mesh,
    ) -> Result<GpuPreparedUniformSmoothing> {
        self.check_device()?;
        let count =
            u32::try_from(mesh.vertex_count()).map_err(|_| GpuMeshAssetError::IndexCapacity)?;
        if count == 0 || count > 4_000_000 {
            return Err(invalid("GPU smoothing vertex count must be 1..4000000"));
        }
        for point in mesh.vertices() {
            if point.iter().any(|v| !v.is_finite() || v.abs() > 1e20) {
                return Err(invalid(
                    "GPU smoothing coordinate outside finite +/-1e20 domain",
                ));
            }
        }
        let index = VertexNeighborhoodIndex::new(mesh, NeighborhoodLimits::default())
            .map_err(|e| invalid(&e.to_string()))?;
        let mut offsets = Vec::with_capacity(count as usize + 1);
        let mut ids = Vec::new();
        offsets.push(0u32);
        for vertex in 0..count {
            ids.extend_from_slice(index.adjacent_vertices(vertex).expect("source vertex"));
            offsets.push(u32::try_from(ids.len()).map_err(|_| GpuMeshAssetError::IndexCapacity)?);
        }
        // Empty adjacency still needs a nonempty storage binding.
        if ids.is_empty() {
            ids.push(0);
        }
        let points: Vec<[f32; 4]> = mesh
            .vertices()
            .iter()
            .map(|p| [p[0], p[1], p[2], 0.0])
            .collect();
        let limits = self.raw_limits();
        for bytes in [
            u64::from(count) * 16,
            offsets.len() as u64 * 4,
            ids.len() as u64 * 4,
        ] {
            if bytes > limits.max_buffer_size || bytes > limits.max_storage_buffer_binding_size {
                return Err(invalid("GPU smoothing storage limit exceeded"));
            }
        }
        if count.div_ceil(WORKGROUP_SIZE) > limits.max_compute_workgroups_per_dimension
            || limits.max_compute_invocations_per_workgroup < WORKGROUP_SIZE
            || limits.max_compute_workgroup_size_x < WORKGROUP_SIZE
            || limits.max_storage_buffers_per_shader_stage < 4
        {
            return Err(invalid("GPU smoothing dispatch limits exceeded"));
        }
        let device = self.raw_device();
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("PhotonMesh uniform smoothing"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gpu_smoothing.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &shader,
            entry_point: Some("smooth_positions"),
            compilation_options: Default::default(),
            cache: None,
        });
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let source = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&points),
            usage,
        });
        let output = std::array::from_fn(|_| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: u64::from(count) * 16,
                usage,
                mapped_at_creation: false,
            })
        });
        let offsets = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&offsets),
            usage,
        });
        let ids = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&ids),
            usage,
        });
        let bindings = std::array::from_fn(|i| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: output[i].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: offsets.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: ids.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: output[1 - i].as_entire_binding(),
                    },
                ],
            })
        });
        let completion = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let encoded = if count >= ENCODE_MIN_VERTICES {
            Some(Box::new(EncodedPositions::new(
                self,
                mesh.vertices(),
                &source,
                &output,
                0,
            )?))
        } else {
            None
        };
        let mem_error = memory.pop().await;
        let validation_error = validation.pop().await;
        if let Some(error) = mem_error.or(validation_error) {
            return Err(invalid(&error.to_string()));
        }
        Ok(GpuPreparedUniformSmoothing {
            device: self.clone(),
            source,
            output,
            bindings,
            pipeline,
            completion,
            download_staging: None,
            encoded,
            upload_packing: Vec::new(),
            count,
        })
    }
}

impl GpuPreparedUniformSmoothing {
    /// Upload a freshly CPU-computed result into the same resident position
    /// format. This does not alter the immutable source used by smooth_resident.
    /// Packing/upload/fencing belong inside CPU-to-resident benchmark timing.
    pub fn upload_positions_resident(
        &mut self,
        positions: &[[f32; 3]],
    ) -> Result<GpuResidentSmoothedPositions<'_>> {
        self.device.check_device()?;
        if positions.len() != self.count as usize
            || positions.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(invalid(
                "GPU smoothing upload requires matching finite positions",
            ));
        }
        self.upload_packing.clear();
        self.upload_packing
            .try_reserve(positions.len())
            .map_err(|_| invalid("GPU smoothing upload packing allocation failed"))?;
        self.upload_packing
            .extend(positions.iter().map(|p| [p[0], p[1], p[2], 0.0]));
        self.device.raw_queue().write_buffer(
            &self.output[0],
            0,
            bytemuck::cast_slice(&self.upload_packing),
        );
        let mut encoder = self
            .device
            .raw_device()
            .create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.output[0], 0, &self.completion, 0, 4);
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentSmoothedPositions {
            batch: self,
            output: 0,
            submission: Some(submission),
            ready: false,
        })
    }

    /// Enqueue every pass in one submission. Allocations are reused, not results.
    pub fn smooth_resident(&mut self, passes: u32) -> Result<GpuResidentSmoothedPositions<'_>> {
        self.device.check_device()?;
        if passes > 50 {
            return Err(invalid("GPU smoothing supports at most 50 passes"));
        }
        let mut encoder = self
            .device
            .raw_device()
            .create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(
            &self.source,
            0,
            &self.output[0],
            0,
            u64::from(self.count) * 16,
        );
        if passes > 0 {
            // One compute pass; wgpu orders each read-after-write dispatch.
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            for i in 0..passes {
                pass.set_bind_group(0, &self.bindings[i as usize % 2], &[]);
                pass.dispatch_workgroups(self.count.div_ceil(WORKGROUP_SIZE), 1, 1);
            }
        }
        let output = passes as usize % 2;
        encoder.copy_buffer_to_buffer(&self.output[output], 0, &self.completion, 0, 4);
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentSmoothedPositions {
            batch: self,
            output,
            submission: Some(submission),
            ready: false,
        })
    }
}

impl GpuPreparedUniformSmoothing {
    /// Smooths several prepared meshes on one device in ONE submission:
    /// pass `i` of every member is recorded before pass `i + 1` of any, so
    /// members share each read-after-write barrier instead of each paying
    /// its own. Every member starts from its immutable source, as in
    /// [`Self::smooth_resident`], and its result stays resident.
    pub fn smooth_resident_group<'a>(
        batches: impl IntoIterator<Item = &'a mut GpuPreparedUniformSmoothing>,
        passes: u32,
    ) -> Result<GpuResidentSmoothedGroup<'a>> {
        let batches: Vec<_> = batches.into_iter().collect();
        let first = batches
            .first()
            .ok_or_else(|| invalid("GPU smoothing group needs at least one member"))?;
        let device = first.device.clone();
        device.check_device()?;
        if passes > 50 {
            return Err(invalid("GPU smoothing supports at most 50 passes"));
        }
        if batches
            .iter()
            .any(|batch| !batch.device.same_device(&device))
        {
            return Err(invalid("GPU smoothing group members must share one device"));
        }
        let mut encoder = device
            .raw_device()
            .create_command_encoder(&Default::default());
        for batch in &batches {
            encoder.copy_buffer_to_buffer(
                &batch.source,
                0,
                &batch.output[0],
                0,
                u64::from(batch.count) * 16,
            );
        }
        if passes > 0 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            for batch in &batches {
                pass.set_pipeline(&batch.pipeline);
                for i in 0..passes {
                    pass.set_bind_group(0, &batch.bindings[i as usize % 2], &[]);
                    pass.dispatch_workgroups(batch.count.div_ceil(WORKGROUP_SIZE), 1, 1);
                }
            }
        }
        let output = passes as usize % 2;
        // Queue order makes this fence follow every member's last pass.
        let last = batches.last().expect("nonempty group");
        encoder.copy_buffer_to_buffer(&last.output[output], 0, &first.completion, 0, 4);
        let submission = device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentSmoothedGroup {
            batches,
            output,
            submission: Some(submission),
            ready: false,
        })
    }
}

/// Completed group outputs, retained on the GPU (see
/// [`GpuPreparedUniformSmoothing::smooth_resident_group`]).
pub struct GpuResidentSmoothedGroup<'a> {
    batches: Vec<&'a mut GpuPreparedUniformSmoothing>,
    output: usize,
    submission: Option<wgpu::SubmissionIndex>,
    ready: bool,
}

impl<'a> GpuResidentSmoothedGroup<'a> {
    pub fn len(&self) -> usize {
        self.batches.len()
    }

    pub fn is_empty(&self) -> bool {
        self.batches.is_empty()
    }

    /// Read only one four-byte fence for the whole group.
    pub async fn wait_retain(&mut self) -> Result<()> {
        if !self.ready {
            let first = &self.batches[0];
            read_buffer(
                &first.device,
                &first.completion,
                self.submission.take(),
                |_| Ok(()),
            )
            .await?;
            self.ready = true;
        }
        self.batches[0].device.check_device()
    }

    /// vec4<f32> source-order positions of one member, after a successful wait.
    pub fn buffer(&self, member: usize) -> Result<&wgpu::Buffer> {
        let batch = self
            .batches
            .get(member)
            .ok_or_else(|| invalid("GPU smoothing group member out of range"))?;
        batch.device.check_device()?;
        if !self.ready {
            return Err(invalid("GPU smoothing output is not ready"));
        }
        Ok(&batch.output[self.output])
    }

    /// Every member's positions, in member order.
    pub async fn download_all(mut self) -> Result<Vec<Vec<[f32; 3]>>> {
        self.wait_retain().await?;
        let mut outputs = Vec::with_capacity(self.batches.len());
        for batch in self.batches {
            let resident = GpuResidentSmoothedPositions {
                batch,
                output: self.output,
                submission: None,
                ready: true,
            };
            outputs.push(resident.download().await?);
        }
        Ok(outputs)
    }
}

/// Exclusive borrow prevents overwriting an output while it is in use.
pub struct GpuResidentSmoothedPositions<'a> {
    batch: &'a mut GpuPreparedUniformSmoothing,
    output: usize,
    submission: Option<wgpu::SubmissionIndex>,
    ready: bool,
}
impl GpuResidentSmoothedPositions<'_> {
    /// Read only a four-byte fence; positions remain resident.
    pub async fn wait_retain(&mut self) -> Result<()> {
        if !self.ready {
            read_buffer(
                &self.batch.device,
                &self.batch.completion,
                self.submission.take(),
                |_| Ok(()),
            )
            .await?;
            self.ready = true;
        }
        self.batch.device.check_device()
    }
    /// vec4<f32> source-order positions, after a successful wait.
    pub fn buffer(&self) -> Result<&wgpu::Buffer> {
        self.batch.device.check_device()?;
        if !self.ready {
            return Err(invalid("GPU smoothing output is not ready"));
        }
        Ok(&self.batch.output[self.output])
    }
    pub async fn download(self) -> Result<Vec<[f32; 3]>> {
        self.batch.device.check_device()?;
        if let Some(encoded) = self.batch.encoded.as_mut() {
            // Queue order puts the encode after every smoothing pass.
            let (points, _) = encoded
                .download(&self.batch.device, self.output, None)
                .await?;
            #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
            let finite = {
                use rayon::prelude::*;
                points
                    .par_chunks(1 << 14)
                    .all(|points| points.iter().flatten().all(|v| v.is_finite()))
            };
            #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
            let finite = points.iter().flatten().all(|v| v.is_finite());
            if !finite {
                return Err(invalid("nonfinite GPU smoothing output"));
            }
            self.batch.device.check_device()?;
            return Ok(points);
        }
        let device = &self.batch.device;
        if self.batch.download_staging.is_none() {
            let memory = device
                .raw_device()
                .push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let staging = device.raw_device().create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: u64::from(self.batch.count) * 16,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            if let Some(error) = memory.pop().await {
                return Err(invalid(&error.to_string()));
            }
            self.batch.download_staging = Some(staging);
        }
        let staging = self
            .batch
            .download_staging
            .as_ref()
            .expect("allocated above");
        let mut encoder = device
            .raw_device()
            .create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(
            &self.batch.output[self.output],
            0,
            staging,
            0,
            staging.size(),
        );
        let submission = device.raw_queue().submit([encoder.finish()]);
        // Queue ordering puts this copy after every smoothing pass. Mapping
        // its submission fences both, without mapping the four-byte fence first.
        read_buffer(device, staging, Some(submission), |bytes| {
            let mut points = Vec::with_capacity(self.batch.count as usize);
            for record in bytes.chunks_exact(16) {
                let p: [f32; 3] = std::array::from_fn(|axis| {
                    f32::from_le_bytes(
                        record[axis * 4..axis * 4 + 4]
                            .try_into()
                            .expect("four-byte coordinate"),
                    )
                });
                if p.iter().any(|v| !v.is_finite()) {
                    return Err(invalid("nonfinite GPU smoothing output"));
                }
                points.push(p);
            }
            Ok(points)
        })
        .await
    }
}
struct Unmap<'a>(&'a wgpu::Buffer);
impl Drop for Unmap<'_> {
    fn drop(&mut self) {
        self.0.unmap();
    }
}
async fn read_buffer<T>(
    device: &GpuMeshDevice,
    buffer: &wgpu::Buffer,
    submission: Option<wgpu::SubmissionIndex>,
    read: impl FnOnce(&[u8]) -> Result<T>,
) -> Result<T> {
    let slice = buffer.slice(..);
    let (sender, receiver) = oneshot::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = sender.send(r);
    });
    let _unmap = Unmap(buffer);
    #[cfg(not(target_arch = "wasm32"))]
    device
        .raw_device()
        .poll(wgpu::PollType::Wait {
            submission_index: submission,
            timeout: None,
        })
        .map_err(|e| invalid(&e.to_string()))?;
    #[cfg(target_arch = "wasm32")]
    let _ = submission;
    receiver
        .await
        .map_err(|_| invalid("smoothing map callback dropped"))?
        .map_err(|e| invalid(&e.to_string()))?;
    device.check_device()?;
    let mapped = slice
        .get_mapped_range()
        .map_err(|e| invalid(&e.to_string()))?;
    read(&mapped)
}
