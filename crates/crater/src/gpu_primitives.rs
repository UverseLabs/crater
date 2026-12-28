//! Indexed UV spheres with packed resident vertex and index buffers.
use crate::primitives::{cos, sin};
use std::f32::consts::{PI, TAU};

use crate::gpu_asset::{GpuMeshAssetError, GpuMeshAssetResult, GpuMeshDevice};
use crate::gpu_mesh_smoothing::encoded::map_after;
use crate::Mesh;
use wgpu::util::DeviceExt;

#[derive(Debug, thiserror::Error)]
pub enum GpuSphereError {
    #[error(transparent)]
    Mesh(#[from] crate::Error),
    #[error(transparent)]
    Device(#[from] GpuMeshAssetError),
}

pub struct GpuSphereGenerator {
    device: GpuMeshDevice,
    pipeline: wgpu::ComputePipeline,
}

pub struct GpuResidentSphere {
    device: GpuMeshDevice,
    positions: wgpu::Buffer,
    indices: wgpu::Buffer,
}

impl GpuMeshDevice {
    /// Compile the construction pipeline once for any radius or tessellation.
    pub async fn sphere_generator(&self) -> GpuMeshAssetResult<GpuSphereGenerator> {
        self.check_device()?;
        let device = self.raw_device();
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("UV sphere construction"),
            source: wgpu::ShaderSource::Wgsl(concat!(include_str!("shaders/gpu_softf64.wgsl"), "\n", include_str!("shaders/gpu_uv_sphere.wgsl")).into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("UV sphere construction"), layout: None, module: &shader,
            entry_point: Some("build_uv_sphere"), compilation_options: Default::default(), cache: None,
        });
        let memory_error = memory.pop().await;
        let validation_error = validation.pop().await;
        if let Some(error) = memory_error.or(validation_error) {
            return Err(GpuMeshAssetError::Execution(error.to_string()));
        }
        self.check_device()?;
        Ok(GpuSphereGenerator { device: self.clone(), pipeline })
    }
}

impl GpuSphereGenerator {
    /// Return after the complete indexed mesh is ready on the device.
    pub async fn uv_sphere(&self, radius: f32, segments: u32, rings: u32) -> Result<GpuResidentSphere, GpuSphereError> {
        self.device.check_device()?;
        if !radius.is_finite() {
            return Err(crate::Error::NonFiniteVertex { index: 0 }.into());
        }
        let segments = segments.max(3);
        let rings = rings.max(2);
        let surface = u64::from(segments) * u64::from(rings - 1);
        // Each of the 2 * surface triangles occupies three individually indexed u32 words.
        if surface > (u64::from(u32::MAX) + 1) / 6 {
            return Err(GpuMeshAssetError::IndexCapacity.into());
        }
        let device = self.device.raw_device();
        let limits = device.limits();
        let binding_limit = limits.max_buffer_size.min(u64::from(limits.max_storage_buffer_binding_size));
        let factor_bytes = (u64::from(segments) + u64::from(rings - 1)) * 8;
        let vertex_bytes = (surface + 2) * 12;
        let index_bytes = surface * 24;
        for (resource, required) in [("sphere angle factors", factor_bytes), ("sphere vertices", vertex_bytes), ("sphere indices", index_bytes)] {
            if required > binding_limit {
                return Err(GpuMeshAssetError::DeviceLimit { resource, required, limit: binding_limit }.into());
            }
        }
        let groups = (surface as u32 * 2).div_ceil(128);
        let groups_x = groups.min(limits.max_compute_workgroups_per_dimension);
        let groups_y = groups.div_ceil(groups_x);
        if groups_y > limits.max_compute_workgroups_per_dimension {
            return Err(GpuMeshAssetError::IndexCapacity.into());
        }
        let mut factors = Vec::new();
        factors.try_reserve_exact((factor_bytes / 8) as usize)
            .map_err(|_| GpuMeshAssetError::Allocation { resource: "sphere angle factors" })?;
        for i in 0..segments {
            let theta = TAU * i as f32 / segments as f32;
            factors.push([cos(theta).to_bits(), sin(theta).to_bits()]);
        }
        for i in 1..rings {
            let phi = PI * i as f32 / rings as f32;
            factors.push([(radius * cos(phi)).to_bits(), (radius * sin(phi)).to_bits()]);
        }
        let allocation = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sphere dimensions"), contents: bytemuck::cast_slice(&[segments, surface as u32, radius.to_bits(), groups_x]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let factors = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sphere angle factors"), contents: bytemuck::cast_slice(&factors),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let output = |label, size, usage| device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label), size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | usage,
            mapped_at_creation: false,
        });
        let positions = output("sphere positions", vertex_bytes, wgpu::BufferUsages::VERTEX);
        let indices = output("sphere indices", index_bytes, wgpu::BufferUsages::INDEX);
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sphere buffers"), layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: factors.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: positions.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: indices.as_entire_binding() },
            ],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bindings, &[]);
            pass.dispatch_workgroups(groups_x, groups_y, 1);
        }
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        if allocation.pop().await.is_some() {
            return Err(GpuMeshAssetError::Allocation { resource: "GPU sphere construction" }.into());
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
        Ok(GpuResidentSphere { device: self.device.clone(), positions, indices })
    }
}

impl GpuResidentSphere {
    /// The device that owns the vertex and index buffers.
    pub fn device(&self) -> &wgpu::Device { self.device.raw_device() }

    /// Packed float32x3 positions in the CPU constructor's ordering.
    pub fn position_buffer(&self) -> &wgpu::Buffer { &self.positions }

    /// Packed uint32 triangle triples, ready for use as an index buffer.
    pub fn index_buffer(&self) -> &wgpu::Buffer { &self.indices }

    pub async fn download(&self) -> Result<Mesh, GpuSphereError> {
        let vertices = self.read_triples::<f32>(&self.positions).await?;
        let triangles = self.read_triples::<u32>(&self.indices).await?;
        Ok(Mesh::new(vertices, triangles)?)
    }

    async fn read_triples<T: bytemuck::Pod>(&self, source: &wgpu::Buffer) -> GpuMeshAssetResult<Vec<[T; 3]>> {
        self.device.check_device()?;
        let device = self.device.raw_device();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sphere download"), size: source.size(), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(source, 0, &staging, 0, source.size());
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        let slice = staging.slice(..);
        map_after(&self.device, slice, submission).await?;
        let data = slice.get_mapped_range().map_err(|e| GpuMeshAssetError::Execution(e.to_string()))?;
        let triples = bytemuck::cast_slice::<u8, [T; 3]>(&data).to_vec();
        drop(data);
        staging.unmap();
        self.device.check_device()?;
        Ok(triples)
    }
}
