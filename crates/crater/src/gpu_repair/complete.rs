use super::*;

// Scope optional work before caching a pipeline or mapping a staging buffer.
// Pop all thread-local scopes before suspension.
async fn scoped<T>(
    device: &GpuMeshDevice,
    resource: &'static str,
    build: impl FnOnce(&crate::gpu_kept::KeptDevice) -> T,
) -> GpuMeshRepairResult<T> {
    device.check_device()?;
    let raw = device.raw_device();
    let validation = raw.push_error_scope(wgpu::ErrorFilter::Validation);
    let memory = raw.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let internal = raw.push_error_scope(wgpu::ErrorFilter::Internal);
    let value = build(raw);
    let (internal, memory, validation) = (internal.pop(), memory.pop(), validation.pop());
    let (internal, memory, validation) = (internal.await, memory.await, validation.await);
    if memory.is_some() || internal.is_some() || validation.is_some() {
        // The next call shall not get what could not be built now.
        raw.forget();
    }
    if memory.is_some() {
        return Err(GpuMeshAssetError::Allocation { resource }.into());
    }
    if let Some(error) = internal.or(validation) {
        return Err(GpuMeshAssetError::Execution(error.to_string()).into());
    }
    device.check_device()?;
    Ok(value)
}

async fn download_words(
    device: &GpuMeshDevice,
    buffer: &wgpu::Buffer,
    words: usize,
) -> GpuMeshRepairResult<Vec<u32>> {
    if words == 0 {
        return Ok(Vec::new());
    }
    let bytes = words as u64 * 4;
    let (staging, submission) = scoped(device, "lean repair download", |raw| {
        let staging = raw.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Crater lean repair download"),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = raw.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, bytes);
        (staging, device.raw_queue().submit([encoder.finish()]))
    })
    .await?;
    Ok(map_read(device, &staging, bytes, Some(submission), |b| {
        bytemuck::pod_collect_to_vec(b)
    })
    .await?)
}

const CAPACITY: usize = 128;
const OFFSETS: usize = 4;
const VERTICES: usize = OFFSETS + CAPACITY + 1;

/// A complete lean repair. A supported plain mesh retains its geometry and
/// ordered loops on the device. Other inputs return their usual host result.
pub enum GpuCompleteLeanRepair<'a> {
    Resident(GpuLeanRepairBuffers<'a>),
    Host(LeanRepairResult),
}

/// Packed xyz f32 positions, indexed u32 triangles and ordered boundary paths.
/// The prepared cleanup owns the geometry until this handle is dropped.
pub struct GpuLeanRepairBuffers<'a> {
    cleanup: GpuResidentMeshCleanup<'a>,
    device: GpuMeshDevice,
    paths: wgpu::Buffer,
    counts: GpuMeshCleanupCounts,
    edges: usize,
    loops: usize,
}

impl GpuLeanRepairBuffers<'_> {
    pub fn positions(&self) -> &wgpu::Buffer {
        self.cleanup.vertex_buffer()
    }

    pub fn triangles(&self) -> &wgpu::Buffer {
        self.cleanup.triangle_buffer()
    }

    pub fn vertex_count(&self) -> usize {
        self.counts.vertex_count
    }

    pub fn triangle_count(&self) -> usize {
        self.counts.triangle_count
    }

    /// Four u32 header words (valid flag, boundary edges, loops, open trails),
    /// followed at word 4 by `loop_count + 1` offsets into the vertex IDs.
    /// Vertex IDs begin at [`Self::LOOP_VERTICES_WORD`].
    pub fn boundary_paths(&self) -> &wgpu::Buffer {
        &self.paths
    }

    pub const LOOP_VERTICES_WORD: usize = VERTICES;

    pub fn boundary_edges(&self) -> usize {
        self.edges
    }

    pub fn loop_count(&self) -> usize {
        self.loops
    }
}

impl<'a> GpuLeanRepair<'a> {
    /// Finishes ordered boundary paths and fences the result. The device path
    /// supports unattributed meshes with up to 128 regular directed boundary
    /// edges and fully device-decided cleanup. Other inputs use the original
    /// complete host materialization, including its limits and errors.
    pub async fn complete(mut self) -> GpuMeshRepairResult<GpuCompleteLeanRepair<'a>> {
        let (repair, counts) = match &mut self.state {
            LeanState::Gpu {
                repair,
                counts,
                source,
                ..
            } if counts.cpu_area_decisions == 0
                && source.attributes() == &crate::MeshAttributes::default()
                && source.triangle_materials().is_none() =>
            {
                (repair, *counts)
            }
            _ => return Ok(GpuCompleteLeanRepair::Host(self.download().await?)),
        };
        let device = repair.device.clone();
        if repair.lean_paths.is_none() {
            let created = scoped(&device, "lean repair boundary pipeline", |raw| {
                let shader = raw.kept_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("Crater directed boundary cycles"),
                    source: wgpu::ShaderSource::Wgsl(
                        include_str!("../shaders/gpu_lean_boundary_paths.wgsl").into(),
                    ),
                });
                raw.kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("Crater directed boundary cycles"),
                    layout: None,
                    module: &shader,
                    entry_point: Some("trace"),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .await?;
            repair.lean_paths = Some(created);
        }
        let pipeline = repair.lean_paths.as_ref().expect("pipeline created");
        let paths = scoped(&device, "lean repair boundary paths", |raw| {
            let paths = raw.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Crater ordered boundary paths"),
                size: ((VERTICES + CAPACITY) * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let buffers = &repair
                .resources
                .as_ref()
                .expect("boundary pass submitted")
                .buffers;
            let group = raw.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Crater lean boundary tracing"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffers.counters.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: buffers.boundary_out.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: paths.as_entire_binding(),
                    },
                ],
            });
            let mut encoder = raw.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            device.raw_queue().submit([encoder.finish()]);
            paths
        })
        .await?;
        let header = download_words(&device, &paths, OFFSETS).await?;
        if header[0] == 0 {
            return Ok(GpuCompleteLeanRepair::Host(self.download().await?));
        }
        let edges = header[1] as usize;
        limit("boundary edges", edges, self.limits.max_boundary_edges)?;
        let LeanState::Gpu { cleanup, .. } = self.state else {
            unreachable!()
        };
        Ok(GpuCompleteLeanRepair::Resident(GpuLeanRepairBuffers {
            cleanup,
            device,
            paths,
            counts,
            edges,
            loops: header[2] as usize,
        }))
    }
}

impl GpuCompleteLeanRepair<'_> {
    /// Materializes the ordered paths and the actual geometry from the device
    /// buffers, or returns an already materialized host result.
    pub async fn download(self) -> GpuMeshRepairResult<LeanRepairResult> {
        let resident = match self {
            Self::Host(result) => return Ok(result),
            Self::Resident(value) => value,
        };
        let device = &resident.device;
        let xyz = download_words(device, resident.positions(), 3 * resident.vertex_count()).await?;
        let indices =
            download_words(device, resident.triangles(), 3 * resident.triangle_count()).await?;
        let vertices = xyz
            .chunks_exact(3)
            .map(|v| {
                [
                    f32::from_bits(v[0]),
                    f32::from_bits(v[1]),
                    f32::from_bits(v[2]),
                ]
            })
            .collect();
        let triangles = indices
            .chunks_exact(3)
            .map(|t| [t[0], t[1], t[2]])
            .collect();
        let mesh = Mesh::new(vertices, triangles).map_err(cleanup_error)?;
        let words = download_words(device, &resident.paths, VERTICES + resident.edges).await?;
        let ids = &words[VERTICES..];
        let mut boundary_loops = Vec::with_capacity(resident.loops);
        let mut cursor = 0;
        for &end in &words[OFFSETS + 1..OFFSETS + 1 + resident.loops] {
            let end = end as usize;
            let cycle = ids.get(cursor..end).ok_or_else(|| {
                GpuMeshAssetError::Execution("invalid lean boundary offsets".into())
            })?;
            boundary_loops.push(cycle.to_vec());
            cursor = end;
        }
        if cursor != ids.len() {
            return Err(
                GpuMeshAssetError::Execution("incomplete lean boundary offsets".into()).into(),
            );
        }
        Ok(LeanRepairResult {
            mesh,
            boundary_edges: resident.edges,
            boundary_loops,
            open_boundary_trails: 0,
        })
    }
}
