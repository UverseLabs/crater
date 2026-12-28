//! Binary little-endian PLY serialization of a position-only indexed mesh.
use crate::mesh_io::{position_binary_ply_layout, MeshExport, MeshExportOptions, MeshExportReport, MeshFileFormat, MeshIoError};
use crate::Mesh;
use crate::gpu_asset::{GpuMeshAssetError, GpuMeshAssetResult, GpuMeshDevice};
use crate::gpu_mesh_smoothing::encoded::map_after;
use wgpu::util::DeviceExt;

#[derive(Debug, thiserror::Error)]
pub enum GpuPlyError {
    #[error(transparent)]
    Export(#[from] MeshIoError),
    #[error(transparent)]
    Device(#[from] GpuMeshAssetError),
}

pub struct GpuPlyExporter {
    device: GpuMeshDevice,
    pipeline: wgpu::ComputePipeline,
}

pub struct GpuResidentPly {
    device: GpuMeshDevice,
    buffer: wgpu::Buffer,
    byte_len: usize,
}

impl GpuMeshDevice {
    /// Compile a reusable position-only PLY serializer.
    pub async fn ply_exporter(&self) -> GpuMeshAssetResult<GpuPlyExporter> {
        self.check_device()?;
        let device = self.raw_device();
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("binary PLY export"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gpu_ply_export.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("binary PLY export"), layout: None, module: &shader,
            entry_point: Some("encode_ply"), compilation_options: Default::default(), cache: None,
        });
        let memory_error = memory.pop().await;
        let validation_error = validation.pop().await;
        if let Some(error) = memory_error.or(validation_error) {
            return Err(GpuMeshAssetError::Execution(error.to_string()));
        }
        self.check_device()?;
        Ok(GpuPlyExporter { device: self.clone(), pipeline })
    }
}

impl GpuPlyExporter {
    /// Upload the indexed input, serialize it, and wait for the complete file.
    /// Returns `None` for meshes with attribute channels or when the device
    /// export and complete readback would exceed the working-memory limit.
    pub async fn try_export_position_only(
        &self, mesh: &Mesh, options: MeshExportOptions,
    ) -> Result<Option<GpuResidentPly>, GpuPlyError> {
        let Some((header, byte_len)) = position_binary_ply_layout(mesh, options)? else {
            return Ok(None);
        };
        // Count all live buffers we own. On upload the header's host allocation
        // and its padded storage copy coexist with the positions, indices,
        // dimensions and output. Readback holds the complete file, a staging
        // copy, and the newly allocated host bytes. Empty inputs bind one word.
        let file = (byte_len as u128).div_ceil(4) * 4 + 12;
        let encode = header.capacity() as u128 + (header.len() as u128).div_ceil(4) * 4
            + (12 * mesh.vertex_count() as u128).max(4)
            + (12 * mesh.triangle_count() as u128).max(4) + 16 + file;
        let download = 2 * file + byte_len as u128;
        if encode.max(download) > options.limits.max_working_bytes as u128 {
            return Ok(None);
        }
        self.device.check_device()?;
        let device = self.device.raw_device();
        let limits = device.limits();
        let limit = limits.max_buffer_size.min(u64::from(limits.max_storage_buffer_binding_size));
        let words = (byte_len as u64).div_ceil(4);
        let required = file as u64;
        if required > limit {
            return Err(GpuMeshAssetError::DeviceLimit { resource: "binary PLY output", required, limit }.into());
        }
        let groups = (words as u32).div_ceil(128);
        let gx = groups.min(limits.max_compute_workgroups_per_dimension);
        let gy = groups.div_ceil(gx);
        if gy > limits.max_compute_workgroups_per_dimension {
            return Err(GpuMeshAssetError::IndexCapacity.into());
        }
        let memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let input = |label, contents: &[u8], usage| device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label), contents: if contents.is_empty() { &[0; 4] } else { contents }, usage,
        });
        let layout = [header.len() as u32, gx * 128, byte_len as u32, words as u32];
        let params = input("PLY dimensions", bytemuck::bytes_of(&layout), wgpu::BufferUsages::UNIFORM);
        let header = input("PLY header", &header, wgpu::BufferUsages::STORAGE);
        let positions = input("PLY positions", bytemuck::cast_slice(mesh.vertices()), wgpu::BufferUsages::STORAGE);
        let triangles = input("PLY indices", bytemuck::cast_slice(mesh.triangles()), wgpu::BufferUsages::STORAGE);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("encoded PLY and report"), size: required,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
        });
        let buffers = [&params, &header, &positions, &triangles, &buffer];
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("binary PLY inputs"), layout: &self.pipeline.get_bind_group_layout(0),
            entries: &std::array::from_fn::<_, 5, _>(|binding| wgpu::BindGroupEntry {
                binding: binding as u32, resource: buffers[binding].as_entire_binding(),
            }),
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bindings, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        if memory.pop().await.is_some() {
            return Err(GpuMeshAssetError::Allocation { resource: "binary PLY export" }.into());
        }
        #[cfg(not(target_arch = "wasm32"))]
        self.device.finish_polled(submission).await?;
        #[cfg(target_arch = "wasm32")]
        {
            let _ = submission;
            let (sender, receiver) = futures_channel::oneshot::channel();
            self.device.raw_queue().on_submitted_work_done(move || { let _ = sender.send(()); });
            receiver.await.map_err(|e| GpuMeshAssetError::Execution(e.to_string()))?;
        }
        self.device.check_device()?;
        Ok(Some(GpuResidentPly { device: self.device.clone(), buffer, byte_len }))
    }
}

impl GpuResidentPly {
    /// The file occupies the first `byte_len()` bytes, followed by aligned device report words.
    pub fn buffer(&self) -> &wgpu::Buffer { &self.buffer }
    pub fn byte_len(&self) -> usize { self.byte_len }
    pub fn device(&self) -> &wgpu::Device { self.device.raw_device() }
    pub fn queue(&self) -> &wgpu::Queue { self.device.raw_queue() }

    pub async fn download(&self) -> Result<MeshExport, GpuPlyError> {
        self.device.check_device()?;
        let device = self.device.raw_device();
        let size = self.buffer.size();
        let memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("PLY download"), size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.buffer, 0, &staging, 0, size);
        let submission = self.queue().submit([encoder.finish()]);
        if memory.pop().await.is_some() {
            return Err(GpuMeshAssetError::Allocation { resource: "binary PLY download" }.into());
        }
        let slice = staging.slice(..);
        map_after(&self.device, slice, submission).await?;
        let data = slice.get_mapped_range().map_err(|e| GpuMeshAssetError::Execution(e.to_string()))?;
        let mut meta = [0u8; 12];
        #[cfg(not(target_arch = "wasm32"))]
        meta.copy_from_slice(&data[(size - 12) as usize..]);
        #[cfg(target_arch = "wasm32")]
        let mapped = data.as_uint8array();
        #[cfg(target_arch = "wasm32")]
        mapped.subarray((size - 12) as u32, size as u32).copy_to(&mut meta);
        let word = |offset| u32::from_le_bytes(meta[offset..offset + 4].try_into().unwrap()) as usize;
        if word(0) != self.byte_len {
            return Err(GpuMeshAssetError::Execution("invalid binary PLY length".into()).into());
        }
        let report = MeshExportReport {
            format: MeshFileFormat::PlyBinaryLittleEndian, output_bytes: word(0),
            vertex_count: word(4), triangle_count: word(8),
            preserved_channels: Default::default(), dropped_channels: Default::default(),
        };
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(self.byte_len).map_err(|_| MeshIoError::AllocationFailed {
            resource: "binary PLY output", requested_bytes: self.byte_len,
        })?;
        #[cfg(not(target_arch = "wasm32"))]
        bytes.extend_from_slice(&data[..self.byte_len]);
        #[cfg(target_arch = "wasm32")]
        {
            // Dereferencing a WebGPU BufferView clones the entire mapping into
            // Wasm memory. Copy the JS view directly to the final host result.
            bytes.resize(self.byte_len, 0);
            mapped.subarray(0, self.byte_len as u32).copy_to(&mut bytes);
        }
        drop(data);
        staging.unmap();
        self.device.check_device()?;
        Ok(MeshExport { bytes, report })
    }
}
