//! For each cubemap cell, nominate pairs of possibly supporting points.
//! This is an accelerator only. The compact hull must close and its facets
//! must contain every original point before the result is accepted.
use super::{GpuMeshDevice, allocate, orientation_shader};
use wgpu::{Buffer, BufferUsages as Usage, ComputePipeline, util::DeviceExt};

pub(super) const CAPACITY: usize = 1_536;
pub(super) const MAX_POINTS: usize = 16_384;
const RESOLUTION: usize = 32;
const CELLS: usize = 6 * RESOLUTION * RESOLUTION;
const CORNERS: usize = 6 * (RESOLUTION + 1) * (RESOLUTION + 1);
const IDS_PER_CELL: usize = 64;

pub(super) fn supported(device: &GpuMeshDevice) -> bool {
    let limits = device.raw_limits();
    limits.max_bindings_per_bind_group >= 8
        && limits.max_storage_buffers_per_shader_stage >= 6
        && limits.max_compute_workgroup_storage_size >= 516
        && limits.max_uniform_buffer_binding_size >= ((CAPACITY + 4) * 4) as u64
}

pub(super) struct Pipelines {
    witnesses: ComputePipeline,
    screen: ComputePipeline,
    ranks: ComputePipeline,
    mark: ComputePipeline,
    nominate: ComputePipeline,
    expand: ComputePipeline,
    guard: ComputePipeline,
    finish: ComputePipeline,
}

impl Pipelines {
    pub(super) fn new(device: &GpuMeshDevice) -> Self {
        let raw = device.raw_device();
        let module = |name: &str, src: String| {
            raw.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            })
        };
        let pipeline = |shader: &wgpu::ShaderModule, entry: &str| {
            raw.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                module: shader,
                entry_point: Some(entry),
                layout: None,
                cache: None,
                compilation_options: Default::default(),
            })
        };
        let screen = module(
            "hull direction cells",
            include_str!("../shaders/gpu_hull_direction_screen.wgsl").into(),
        );
        let nominate = module(
            "hull edge nomination",
            [
                include_str!("../shaders/gpu_hull_surface_bindings.wgsl"),
                orientation_shader(device),
                include_str!("../shaders/gpu_hull_surface_turn.wgsl"),
                include_str!("../shaders/gpu_hull_direction_propose.wgsl"),
            ]
            .concat(),
        );
        let guard = module(
            "hull containment",
            [
                orientation_shader(device),
                include_str!("../shaders/gpu_hull_direction_guard.wgsl"),
            ]
            .concat(),
        );
        let expand = module(
            "expand hull provenance",
            include_str!("../shaders/gpu_hull_direction_expand.wgsl").into(),
        );
        let finish = module(
            "hull completion",
            include_str!("../shaders/gpu_hull_direction_finish.wgsl").into(),
        );
        Self {
            witnesses: pipeline(&screen, "witnesses"),
            screen: pipeline(&screen, "screen"),
            ranks: pipeline(&screen, "ranks"),
            mark: pipeline(&screen, "mark"),
            nominate: pipeline(&nominate, "nominate"),
            expand: pipeline(&expand, "expand"),
            guard: pipeline(&guard, "guard"),
            finish: pipeline(&finish, "finish"),
        }
    }

    pub(super) fn build(
        &self,
        device: &GpuMeshDevice,
        sorted: &[[u32; 4]],
        core: &[ComputePipeline; 4],
    ) -> Buffer {
        self.build_with(device, sorted.len(), core, |raw| {
            raw.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("directional hull input"),
                contents: bytemuck::cast_slice(sorted),
                usage: Usage::STORAGE,
            })
        })
    }

    pub(super) fn build_with(
        &self,
        device: &GpuMeshDevice,
        n: usize,
        core: &[ComputePipeline; 4],
        source_buffer: impl FnOnce(&wgpu::Device) -> Buffer,
    ) -> Buffer {
        self.build_with_upload::<false>(device, n, core, source_buffer)
    }

    pub(super) fn build_with_upload<const CHECKED: bool>(
        &self,
        device: &GpuMeshDevice,
        n: usize,
        core: &[ComputePipeline; 4],
        source_buffer: impl FnOnce(&wgpu::Device) -> Buffer,
    ) -> Buffer {
        let raw = device.raw_device();
        let dims = [n as u32, RESOLUTION as u32, CAPACITY as u32, 0];
        let params = if CHECKED {
            super::upload_words(device, bytemuck::cast_slice(&dims), Usage::UNIFORM)
        } else {
            raw.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("directional hull input"),
                contents: bytemuck::cast_slice(&dims),
                usage: Usage::UNIFORM,
            })
        };
        let source = source_buffer(raw);
        let words = |n| allocate(device, 4 * n, Usage::STORAGE);
        let corners = words(CORNERS);
        let cells = words(CELLS * (1 + IDS_PER_CELL));
        let flags = words(n);
        let compact = words(4 * CAPACITY);
        // First four words are also the small kernel uniform. Following words
        // map sorted compact point indices back to original input indices.
        let counts = allocate(device, (4 + CAPACITY) * 4, Usage::STORAGE | Usage::UNIFORM);
        let pairs = words(CAPACITY * CAPACITY);
        let edges = words(4 * CAPACITY * CAPACITY);
        let compact_hull = words(8 + 27 * CAPACITY);
        let failure = words(1);
        let result = allocate(device, 4 * (8 + 27 * n), Usage::STORAGE | Usage::COPY_SRC);
        let mut encoder = raw.create_command_encoder(&Default::default());
        let mut dispatch =
            |pipeline: &ComputePipeline, buffers: &[(u32, &Buffer)], groups: usize| {
                let entries: Vec<_> = buffers
                    .iter()
                    .map(|&(binding, buf)| wgpu::BindGroupEntry {
                        binding,
                        resource: buf.as_entire_binding(),
                    })
                    .collect();
                let group = raw.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("directional hull stage"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &entries,
                });
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(groups as u32, 1, 1);
            };
        dispatch(
            &self.witnesses,
            &[(0, &params), (1, &source), (2, &corners)],
            CORNERS,
        );
        dispatch(
            &self.screen,
            &[
                (0, &params),
                (1, &source),
                (2, &corners),
                (3, &cells),
                (4, &flags),
            ],
            CELLS,
        );
        dispatch(
            &self.ranks,
            &[
                (0, &params),
                (1, &source),
                (4, &flags),
                (5, &compact),
                (6, &counts),
            ],
            1,
        );
        dispatch(
            &self.mark,
            &[(3, &cells), (4, &flags), (6, &counts), (7, &pairs)],
            CELLS,
        );
        let pair_groups = (CAPACITY * CAPACITY).div_ceil(64);
        dispatch(
            &self.nominate,
            &[(0, &counts), (1, &compact), (2, &pairs)],
            pair_groups,
        );
        dispatch(
            &core[1],
            &[(0, &counts), (1, &compact), (2, &pairs), (3, &edges)],
            pair_groups,
        );
        dispatch(
            &core[2],
            &[(0, &counts), (2, &pairs), (3, &edges)],
            CAPACITY.div_ceil(64),
        );
        dispatch(
            &core[3],
            &[
                (0, &counts),
                (1, &compact),
                (2, &pairs),
                (3, &edges),
                (4, &compact_hull),
            ],
            1,
        );
        dispatch(
            &self.expand,
            &[
                (0, &params),
                (1, &source),
                (2, &flags),
                (3, &counts),
                (4, &compact_hull),
                (5, &result),
            ],
            n.max(6 * CAPACITY).div_ceil(64),
        );
        dispatch(
            &self.guard,
            &[(0, &params), (1, &source), (2, &result), (3, &failure)],
            2 * CAPACITY,
        );
        dispatch(&self.finish, &[(0, &failure), (1, &result)], 1);
        device.raw_queue().submit([encoder.finish()]);
        result
    }
}
