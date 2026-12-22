//! Browser output for the fitted solver. Keep the solver and its safety retries
//! unchanged. The device gathers retained vertices and remaps original faces
//! through their final clusters, including when the solver takes its greedy path.
use super::*;

impl GpuPreparedSurfaceSimplifier {
    /// Run the ordinary hybrid solve, then assemble packed xyz and triangle
    /// buffers on its device. Both buffers are complete when this returns.
    #[doc(hidden)]
    pub async fn simplify_packed_async(
        &mut self,
        asset: &GpuMeshAsset,
        target: SimplifyTarget,
    ) -> GpuSimplifyResult<(wgpu::Device, Buffer, Buffer)> {
        let mut result = self.simplify_async(asset, target).await?;
        let nv = result.mesh.vertex_count();
        let nt = result.mesh.triangle_count();
        let limits = self.device.raw_limits();
        let (x, y, _) = dispatch(limits, nv.max(nt) as u64)?;
        if limits.max_storage_buffers_per_shader_stage < 7 {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "surface output storage bindings",
                required: 7,
                limit: u64::from(limits.max_storage_buffers_per_shader_stage),
            }.into());
        }
        // Each input vertex and face already fits a 16-byte storage binding.
        // The largest output array is at most four words per kept vertex.
        // Word offsets fit in 31 bits under the WebGPU storage binding limit.
        let mut vertices = Vec::<u32>::new();
        vertices.try_reserve_exact(nv * 4)
            .map_err(|_| GpuMeshAssetError::Allocation { resource: "surface vertex updates" })?;
        vertices.resize(nv, 0);
        for entry in &result.report.vertex_provenance {
            let id = entry.output_vertex as usize;
            let source = entry.representative_source_vertex;
            let xyz = result.mesh.vertices()[id].map(f32::to_bits);
            let key = if asset.positions()[source as usize].map(f32::to_bits) == xyz {
                source
            } else {
                let offset = vertices.len() as u32;
                vertices.extend(xyz);
                offset | 0x8000_0000
            };
            vertices[id] = key;
        }
        let mut remap = Vec::new();
        remap.try_reserve_exact(asset.positions().len())
            .map_err(|_| GpuMeshAssetError::Allocation { resource: "surface vertex map" })?;
        remap.extend(result.report.source_vertex_to_output.iter().map(|id| id.unwrap_or(u32::MAX)));
        // No source corner on a retained face can have an unreferenced root.
        let retained = std::mem::take(&mut result.report.output_triangle_sources);
        debug_assert_eq!(retained.len(), nt);
        debug_assert!(retained.iter().zip(result.mesh.triangles()).all(|(&face, &tri)| {
            asset.triangles()[face as usize].map(|v| remap[v as usize]) == tri
        }));
        drop(result);

        let device = self.device.raw_device();
        let queue = self.device.raw_queue();
        if self.assembler.is_none() {
            let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Surface mesh assembly"),
                source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gpu_simplify_surface_output.wgsl").into()),
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Surface mesh assembly"),
                layout: None,
                module: &module,
                entry_point: Some("assemble_surface"),
                compilation_options: Default::default(),
                cache: None,
            });
            let allocation = memory.pop();
            let invalid = validation.pop();
            if let Some(error) = allocation.await.or(invalid.await) {
                return Err(GpuMeshAssetError::Execution(error.to_string()).into());
            }
            self.device.check_device()?;
            self.assembler = Some(pipeline);
        }
        let pipeline = self.assembler.as_ref().unwrap();
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let buffer = |label, size, usage| device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label), size, usage: Usage::STORAGE | usage, mapped_at_creation: false,
        });
        let upload = |label, words: &[u32]| {
            let data = buffer(label, std::mem::size_of_val(words) as u64, Usage::COPY_DST);
            queue.write_buffer(&data, 0, bytemuck::cast_slice(words));
            data
        };
        let vertices = upload("Surface vertex updates", &vertices);
        let remap = upload("Surface vertex map", &remap);
        let retained = upload("Surface retained faces", &retained);
        let positions = buffer("Surface positions", nv as u64 * 12, Usage::VERTEX | Usage::COPY_SRC);
        let indices = buffer("Surface indices", nt as u64 * 12, Usage::INDEX | Usage::COPY_SRC);
        let buffers = [
            asset.position_buffer(), asset.triangle_buffer(), &vertices, &remap,
            &retained, &positions, &indices,
        ];
        let entries = buffers.iter().enumerate().map(|(binding, data)| wgpu::BindGroupEntry {
            binding: binding as u32,
            resource: data.as_entire_binding(),
        }).collect::<Vec<_>>();
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Surface output buffers"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(x, y, 1);
        }
        queue.submit([encoder.finish()]);
        let (sender, receiver) = oneshot::channel();
        queue.on_submitted_work_done(move || { let _ = sender.send(()); });
        let allocation = memory.pop();
        let invalid = validation.pop();
        if let Some(error) = allocation.await.or(invalid.await) {
            return Err(GpuMeshAssetError::Execution(error.to_string()).into());
        }
        receiver.await.map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        self.device.check_device()?;
        Ok((device.clone(), positions, indices))
    }
}
