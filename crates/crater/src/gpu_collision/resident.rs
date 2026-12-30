//! An owned, fenced final pair buffer. Source IDs are written by the GPU;
//! a CPU-only answer is returned explicitly when any pair is undecided.

use super::*;

pub enum CollisionPairOutput {
    /// Sorted `(triangle_a, triangle_b)` pairs in device storage.
    Resident(ResidentCollisionPairs),
    /// The existing CPU query decided the complete list.
    Cpu(Vec<TrianglePair>),
}

pub struct ResidentCollisionPairs {
    device: GpuMeshDevice,
    buffer: wgpu::Buffer,
    len: u32,
}

impl ResidentCollisionPairs {
    /// The device for binding the sorted pairs in subsequent GPU commands.
    pub fn device(&self) -> &wgpu::Device {
        self.device.raw_device()
    }
    /// The first `len()` elements are pairs of consecutive little-endian u32s.
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }
    pub fn len(&self) -> u32 {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Reads the actual device-written ordered pairs.
    pub async fn download(&self) -> GpuMeshAssetResult<Vec<TrianglePair>> {
        if self.len == 0 {
            return Ok(Vec::new());
        }
        let size = u64::from(self.len) * 8;
        let read = staging(&self.device, size);
        let mut encoder = self
            .device
            .raw_device()
            .create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.buffer, 0, &read, 0, size);
        let submit = self.device.raw_queue().submit([encoder.finish()]);
        PendingRead::start(&read, submit, 0)
            .finish(&self.device, &read, |bytes| {
                bytes
                    .chunks_exact(8)
                    .map(|p| TrianglePair {
                        triangle_a: u32::from_le_bytes(p[..4].try_into().unwrap()),
                        triangle_b: u32::from_le_bytes(p[4..].try_into().unwrap()),
                    })
                    .collect()
            })
            .await
    }
}

fn staging(device: &GpuMeshDevice, bytes: u64) -> wgpu::Buffer {
    device.raw_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("collision result metadata/readback"),
        size: bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    })
}

fn make_pipeline(
    device: &crate::gpu_kept::KeptDevice,
    shader: &wgpu::ShaderModule,
    name: &str,
) -> wgpu::ComputePipeline {
    device.kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(name),
        layout: None,
        module: shader,
        entry_point: Some(name),
        compilation_options: Default::default(),
        cache: None,
    })
}

pub(super) struct Pipelines {
    pack: wgpu::ComputePipeline,
    sort: wgpu::ComputePipeline,
    tile: wgpu::ComputePipeline,
    narrow: Option<wgpu::ComputePipeline>,
}

impl Pipelines {
    fn new(device: &crate::gpu_kept::KeptDevice) -> Self {
        let shader = device.kept_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ordered collision pairs"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("../shaders/gpu_collision_order.wgsl"),
                    "\nfn resolve(a:u32, b:u32) -> u32 { return 2u; }"
                )
                .into(),
            ),
        });
        let limits = device.limits();
        let supports_narrow = device.features().contains(wgpu::Features::SHADER_F64)
            && limits.max_bindings_per_bind_group >= 9
            && limits.max_uniform_buffers_per_shader_stage >= 2
            && limits.max_uniform_buffer_binding_size >= 128;
        let narrow = supports_narrow.then(|| {
            let module = device.kept_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("interval collision narrow phase"),
                source: wgpu::ShaderSource::Wgsl(
                    concat!(
                        include_str!("../shaders/gpu_collision_order.wgsl"),
                        include_str!("../shaders/gpu_collision_narrow64.wgsl")
                    )
                    .into(),
                ),
            });
            make_pipeline(device, &module, "pack")
        });
        Self {
            narrow,
            pack: make_pipeline(device, &shader, "pack"),
            sort: make_pipeline(device, &shader, "sort_step"),
            tile: make_pipeline(device, &shader, "sort_tile"),
        }
    }
}

fn bind(
    device: &wgpu::Device,
    pipeline: &wgpu::ComputePipeline,
    buffers: &[(u32, &wgpu::Buffer)],
) -> wgpu::BindGroup {
    let entries: Vec<_> = buffers
        .iter()
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("collision pair ordering"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    })
}

impl GpuPreparedCollision {
    /// Produces the complete ordered collision pairs. The resident variant is
    /// returned after its fence, with no pair payload transferred to the host.
    /// When the GPU cannot certify every decision the CPU returns its exact list.
    pub async fn colliding_pairs_resident(
        &mut self,
        a: MeshColliderInstance<'_>,
        b: MeshColliderInstance<'_>,
        options: CollisionOptions,
    ) -> GpuMeshAssetResult<CollisionPairOutput> {
        let frame = self.checked_frame(a, b, options)?;
        let cpu = || CollisionPairOutput::Cpu(a.colliding_pairs(b, options));
        let Some(frame) = frame.filter(|_| self.certify) else {
            return Ok(cpu());
        };
        let device = self.device.clone();
        let raw = device.raw_device();
        let queue = device.raw_queue();
        let metadata = staging(&device, 8);
        let max_pairs = (u64::from(device.raw_limits().max_storage_buffer_binding_size)
            .min(device.raw_limits().max_buffer_size)
            / 8)
        .min(u64::from(u32::MAX));
        let count = loop {
            let (mut encoder, _) = self.encode_search(frame, true);
            encoder.copy_buffer_to_buffer(&self.count, 0, &metadata, 0, 8);
            let submit = queue.submit([encoder.finish()]);
            let (n, overflow) = PendingRead::start(&metadata, submit, 0)
                .finish(&device, &metadata, |m| {
                    (
                        u32::from_le_bytes(m[..4].try_into().unwrap()),
                        u32::from_le_bytes(m[4..8].try_into().unwrap()),
                    )
                })
                .await?;
            if overflow != 0 || u64::from(n.max(1)).next_power_of_two() > max_pairs {
                return Ok(cpu());
            }
            if n <= self.capacity {
                break n;
            }
            self.allocate(n.next_power_of_two());
        };
        let width = count.max(1).next_power_of_two();
        let groups = width.div_ceil(64);
        let max_dimension = device.raw_limits().max_compute_workgroups_per_dimension;
        if u64::from(groups) > u64::from(max_dimension).pow(2)
            || (width > 1 && device.raw_limits().max_compute_workgroup_storage_size < 2048)
        {
            return Ok(cpu());
        }
        let keys = raw.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ordered collision result"),
            size: u64::from(width) * 8,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        if count == 0 {
            return Ok(CollisionPairOutput::Resident(ResidentCollisionPairs {
                device,
                buffer: keys,
                len: 0,
            }));
        }
        let pipelines = self.resident.get_or_insert_with(|| Pipelines::new(raw));
        let flags = raw.create_buffer(&wgpu::BufferDescriptor {
            label: Some("collision pair disposition counts"),
            size: 8,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let uniform = |k, j| {
            crate::gpu_kept::KeptDevice::create_buffer_init(
                raw,
                &wgpu::util::BufferInitDescriptor {
                    label: Some("collision pair sort parameters"),
                    contents: bytemuck::cast_slice(&[count, width, k, j]),
                    usage: wgpu::BufferUsages::UNIFORM,
                },
            )
        };
        let param = uniform(0, 0);
        let [b_positions, b_triangles, _] = self._b_query.buffers();
        let mut entries = vec![
            (0, &keys),
            (1, &param),
            (2, &self.pairs),
            (3, b_triangles),
            (4, &flags),
        ];
        let matrix;
        let narrow = pipelines
            .narrow
            .as_ref()
            .filter(|_| self.shifts == (DVec3::ZERO, DVec3::ZERO));
        let pack = if let Some(narrow) = narrow {
            matrix = crate::gpu_kept::KeptDevice::create_buffer_init(
                raw,
                &wgpu::util::BufferInitDescriptor {
                    label: Some("collision A-local binary64 transform"),
                    contents: bytemuck::cast_slice(&a.gpu_pair_narrow_params(b, options)),
                    usage: wgpu::BufferUsages::UNIFORM,
                },
            );
            entries.extend([
                (5, &self._a_buffers[0]),
                (6, &self._a_buffers[1]),
                (7, b_positions),
                (8, &matrix),
            ]);
            narrow
        } else {
            &pipelines.pack
        };
        let start = bind(raw, pack, &entries);
        let groups_x = groups.min(max_dimension);
        let groups_y = groups.div_ceil(groups_x);
        let mut encoder = raw.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pack);
            pass.set_bind_group(0, &start, &[]);
            pass.dispatch_workgroups(groups_x, groups_y, 1);
            if width > 1 {
                let tiles = width.div_ceil(256);
                let tiles_x = tiles.min(device.raw_limits().max_compute_workgroups_per_dimension);
                let tiles_y = tiles.div_ceil(tiles_x);
                let tile_group = bind(raw, &pipelines.tile, &[(0, &keys), (1, &param)]);
                pass.set_pipeline(&pipelines.tile);
                pass.set_bind_group(0, &tile_group, &[]);
                pass.dispatch_workgroups(tiles_x, tiles_y, 1);
                let mut k = 512;
                while k <= width {
                    pass.set_pipeline(&pipelines.sort);
                    let mut j = k / 2;
                    while j >= 256 {
                        let step = uniform(k, j);
                        let group = bind(raw, &pipelines.sort, &[(0, &keys), (1, &step)]);
                        pass.set_bind_group(0, &group, &[]);
                        pass.dispatch_workgroups(groups_x, groups_y, 1);
                        j /= 2;
                    }
                    let merge = uniform(k, 0);
                    let group = bind(raw, &pipelines.tile, &[(0, &keys), (1, &merge)]);
                    pass.set_pipeline(&pipelines.tile);
                    pass.set_bind_group(0, &group, &[]);
                    pass.dispatch_workgroups(tiles_x, tiles_y, 1);
                    k *= 2;
                }
            }
        }
        encoder.copy_buffer_to_buffer(&flags, 0, &metadata, 0, 8);
        let submit = queue.submit([encoder.finish()]);
        let (accepted, undecided) = PendingRead::start(&metadata, submit, 0)
            .finish(&device, &metadata, |m| {
                (
                    u32::from_le_bytes(m[..4].try_into().unwrap()),
                    u32::from_le_bytes(m[4..8].try_into().unwrap()),
                )
            })
            .await?;
        if undecided != 0 {
            return Ok(cpu());
        }
        Ok(CollisionPairOutput::Resident(ResidentCollisionPairs {
            device,
            buffer: keys,
            len: accepted,
        }))
    }
}
