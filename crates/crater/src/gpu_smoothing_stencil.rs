//! Prepares smoothing for a mesh that is only in GPU buffers, such as the
//! result of a Boolean (`gpu_smoothing_stencil.wgsl`). Nothing is read back.
use super::{
    Classes, GpuPreparedMeshSmoothing, Result, Rows, encoded::dispatch_dimensions, invalid,
};
use crate::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};

/// Vertices per block, and blocks per block of blocks.
const BLOCK: u32 = 256;
const GROUP: u32 = 64;

/// Turns classes into constraints on the GPU.
pub(super) struct ResidentClasses {
    params: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    dispatch: (u32, u32),
}

impl ResidentClasses {
    pub fn constrain(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        mapping: [u32; 6],
    ) {
        queue.write_buffer(&self.params, 16, bytemuck::cast_slice(&mapping));
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.dispatch_workgroups(self.dispatch.0, self.dispatch.1, 1);
    }
}

impl GpuMeshDevice {
    /// Like [`Self::prepare_mesh_smoothing`], for a mesh in GPU buffers of
    /// this device: `positions` has a `vec4<f32>` for each vertex and
    /// `indices` three `u32` for each triangle, all below `vertices`. Both
    /// need the usage `STORAGE`, and `positions` also `COPY_SRC`. They are
    /// copied or read before this returns, so they may change afterwards.
    ///
    /// Vertices that no triangle uses stay where they are.
    #[doc(hidden)]
    pub fn prepare_mesh_smoothing_from_buffers(
        &self,
        positions: &wgpu::Buffer,
        vertices: u32,
        indices: &wgpu::Buffer,
        triangles: u32,
    ) -> Result<GpuPreparedMeshSmoothing> {
        self.check_device()?;
        if vertices == 0 {
            return Err(invalid("GPU smoothing needs at least one vertex"));
        }
        if vertices > BLOCK * BLOCK * BLOCK {
            return Err(GpuMeshAssetError::IndexCapacity);
        }
        let sizes = (u64::from(vertices) * 16, u64::from(triangles) * 12);
        if positions.size() < sizes.0 || indices.size() < sizes.1 {
            return Err(invalid("a buffer is smaller than the mesh in it"));
        }
        let limits = self.raw_limits();
        let largest = u64::from(triangles) * 24;
        let limit = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if largest > limit {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "smoothing neighbors",
                required: largest,
                limit,
            });
        }
        let device = self.raw_device();
        let empty = |label, words: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: words.max(1) * 4,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let storage = wgpu::BufferUsages::STORAGE;
        let (count, blocks) = (u64::from(vertices), vertices.div_ceil(BLOCK));
        let tops = blocks.div_ceil(BLOCK);
        let source = empty(
            "BoolCompute smoothing source positions",
            count * 4,
            storage | wgpu::BufferUsages::COPY_SRC,
        );
        let offsets = empty("BoolCompute smoothing offsets", count * 2, storage);
        let marks = empty("BoolCompute smoothing classes", count, storage);
        let neighbors = empty(
            "BoolCompute smoothing neighbors",
            u64::from(triangles) * 6,
            storage,
        );
        let sums = empty(
            "BoolCompute smoothing sums",
            u64::from(blocks + tops),
            storage,
        );
        let feature_offsets = empty("BoolCompute smoothing feature offsets", count * 2, storage);
        let feature_neighbors = empty(
            "BoolCompute smoothing feature neighbors",
            count * 2,
            storage,
        );
        let constraints = empty("BoolCompute smoothing constraints", count, storage);
        let params = empty(
            "BoolCompute smoothing stencil parameters",
            12,
            wgpu::BufferUsages::UNIFORM,
        );
        let queue = self.raw_queue();
        queue.write_buffer(
            &params,
            0,
            bytemuck::cast_slice(&[vertices, triangles, blocks, tops]),
        );
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU smoothing stencil shader"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("shaders/gpu_smoothing_stencil.wgsl"),
                    include_str!("shaders/gpu_rows.wgsl"),
                )
                .into(),
            ),
        });
        let all = [
            &params,
            positions,
            indices,
            &offsets,
            &marks,
            &neighbors,
            &sums,
            &feature_offsets,
            &feature_neighbors,
            &constraints,
        ];
        let kernel = |entry: &str, bindings: &[usize]| {
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("BoolCompute GPU smoothing stencil pipeline"),
                layout: None,
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            });
            let entries: Vec<_> = bindings
                .iter()
                .map(|&binding| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: all[binding].as_entire_binding(),
                })
                .collect();
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("BoolCompute GPU smoothing stencil bind group"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            (pipeline, group)
        };
        let groups = |items: u32| dispatch_dimensions(limits, items.div_ceil(GROUP) as usize);
        let steps = [
            ("count_uses", &[0, 1, 2, 3, 4][..], groups(triangles)?),
            ("sum_vertices", &[0, 3, 6], groups(blocks)?),
            ("sum_blocks", &[0, 6], groups(tops)?),
            ("place_tops", &[0, 6], (1, 1)),
            ("place_blocks", &[0, 6], groups(tops)?),
            ("place_rows", &[0, 3, 6], groups(blocks)?),
            ("fill_rows", &[0, 2, 3, 5], groups(triangles)?),
            ("finish_rows", &[0, 3, 4, 5, 7, 8], groups(vertices)?),
        ];
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(positions, 0, &source, 0, sizes.0);
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for (entry, bindings, dispatch) in steps {
                // Nothing to count or to fill.
                if triangles == 0 && bindings.contains(&2) {
                    continue;
                }
                let (pipeline, group) = kernel(entry, bindings);
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(dispatch.0, dispatch.1, 1);
            }
        }
        queue.submit([encoder.finish()]);
        let (pipeline, group) = kernel("constrain", &[0, 4, 9]);
        let classes = Classes::Resident(ResidentClasses {
            params,
            pipeline,
            group,
            dispatch: groups(vertices)?,
        });
        let rows = Rows {
            offsets,
            neighbors,
            feature_offsets,
            feature_neighbors,
            ends: vertices,
        };
        self.smoothing_over(vertices, source, None, rows, constraints, classes)
    }
}
