//! Certified source-order hull wrapping for large inputs. The host builds the
//! input search index, dispatches layers and reads compact completion counters.
//! The device chooses every surface vertex, facet and provenance record.
use super::cloud_index::CloudIndex;
use super::{
    GpuMeshAssetError, GpuMeshDevice, GpuResidentConvexHull, allocate, map_read, orientation_shader,
};
use wgpu::{Buffer, BufferUsages as Usage, CommandEncoder, ComputePipeline, Device};

const FACE_LIMIT: u32 = 131_072;
const QUEUE_LIMIT: u32 = 16_384;
const ROUND_LIMIT: u32 = 4096;
const RING_WORDS: u32 = 32;
const ASSEMBLY_ENTRIES: [&str; 9] = [
    "mark",
    "vertices_local",
    "prefix",
    "emit_vertices",
    "make_keys",
    "sort_step",
    "faces_local",
    "emit_faces",
    "finish",
];

pub(super) struct Pipelines {
    sorted_index: std::sync::OnceLock<[ComputePipeline; 2]>,
    seed: ComputePipeline,
    begin: ComputePipeline,
    walk: ComputePipeline,
    advance: ComputePipeline,
    assemble: [ComputePipeline; 9],
}

fn shader(device: &crate::gpu_kept::KeptDevice, source: &str) -> wgpu::ShaderModule {
    device.kept_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("whole-cloud hull"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    })
}

fn pipeline(device: &crate::gpu_kept::KeptDevice, shader: &wgpu::ShaderModule, entry: &str) -> ComputePipeline {
    device.kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: None,
        module: shader,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

// On browser WebGPU, mapped-at-creation allocation can throw synchronously.
// All input payloads consist of complete u32 words at offset zero.
pub(crate) fn upload(device: &GpuMeshDevice, words: &[u8], usage: Usage) -> Buffer {
    let buffer = allocate(device, words.len(), usage | Usage::COPY_DST);
    device.raw_queue().write_buffer(&buffer, 0, words);
    buffer
}

// Capture each synchronous GPU resource/encoding batch on its owning thread.
// Pop before awaiting so another call can issue work on this shared device.
pub(crate) async fn scoped<T>(
    device: &GpuMeshDevice,
    resource: &'static str,
    build: impl FnOnce() -> T,
) -> Result<T, GpuMeshAssetError> {
    device.check_device()?;
    let raw = device.raw_device();
    let validation = raw.push_error_scope(wgpu::ErrorFilter::Validation);
    let memory = raw.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let internal = raw.push_error_scope(wgpu::ErrorFilter::Internal);
    let value = build();
    let (i, m, v) = (internal.pop(), memory.pop(), validation.pop());
    let (i, m, v) = (i.await, m.await, v.await);
    if m.is_some() {
        return Err(GpuMeshAssetError::Allocation { resource });
    }
    if let Some(error) = i.or(v) {
        return Err(GpuMeshAssetError::Execution(error.to_string()));
    }
    device.check_device()?;
    Ok(value)
}

pub(crate) async fn download(
    device: &GpuMeshDevice,
    source: &Buffer,
    words: usize,
) -> Result<Vec<u32>, GpuMeshAssetError> {
    let bytes = words * 4;
    let (staging, submission) = scoped(device, "whole-cloud hull readback", || {
        let staging = allocate(device, bytes, Usage::MAP_READ | Usage::COPY_DST);
        let mut encoder = device
            .raw_device()
            .create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(source, 0, &staging, 0, bytes as u64);
        (staging, device.raw_queue().submit([encoder.finish()]))
    })
    .await?;
    let slice = staging.slice(..);
    let receiver = map_read(&slice);
    #[cfg(not(target_arch = "wasm32"))]
    device.finish_polled(submission).await?;
    #[cfg(target_arch = "wasm32")]
    let _ = submission;
    receiver
        .await
        .map_err(|_| GpuMeshAssetError::Execution("hull map callback dropped".into()))?
        .map_err(|e| GpuMeshAssetError::Execution(e.to_string()))?;
    let mut result = Vec::new();
    result
        .try_reserve_exact(words)
        .map_err(|_| GpuMeshAssetError::Allocation {
            resource: "whole-cloud hull decoded words",
        })?;
    {
        let view = slice
            .get_mapped_range()
            .map_err(|e| GpuMeshAssetError::Execution(e.to_string()))?;
        result.extend_from_slice(bytemuck::cast_slice(&view));
    }
    staging.unmap();
    device.check_device()?;
    Ok(result)
}

fn dispatch(
    device: &Device,
    encoder: &mut CommandEncoder,
    pipeline: &ComputePipeline,
    bindings: &[(u32, &Buffer)],
    groups: u32,
) {
    let entries: smallvec::SmallVec<[_; 16]> = bindings
        .iter()
        .map(|&(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("whole-cloud hull stage"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let mut pass = encoder.begin_compute_pass(&Default::default());
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, &group, &[]);
    pass.dispatch_workgroups(groups, 1, 1);
}

struct Sizes {
    points: u32,
    leaves: u32,
    faces: u32,
    queue: u32,
    edges: u32,
}

impl Sizes {
    fn for_device(device: &GpuMeshDevice, n: usize) -> Option<Self> {
        let n = u32::try_from(n).ok()?;
        // The seed uses bit 31 as a dynamic zero; every shader index fits u32.
        // The public byte size must also fit wasm32's address space.
        let public_bytes = (8 + 27 * u64::from(n)) * 4;
        let limits = device.raw_limits();
        if n < 4
            || n > (u32::MAX - 8) / 27
            || public_bytes > limits.max_buffer_size
            || public_bytes > isize::MAX as u64
            || n.div_ceil(64) > limits.max_compute_workgroups_per_dimension
            || limits.max_bind_groups == 0
            || limits.max_bindings_per_bind_group < 9
            || limits.max_storage_buffers_per_shader_stage < 6
            || limits.max_uniform_buffers_per_shader_stage < 1
            || limits.max_uniform_buffer_binding_size < 32
            || limits.max_compute_invocations_per_workgroup < 64
            || limits.max_compute_workgroup_size_x < 64
            || limits.max_compute_workgroup_storage_size < 256
        {
            return None;
        }
        let leaves = n.div_ceil(16).next_power_of_two();
        let faces = (2 * n.min(FACE_LIMIT / 2)).next_power_of_two();
        let queue = faces.min(QUEUE_LIMIT);
        let edges = 8 * faces;
        // All scratch buffers, including the compact assembly, must be bindable.
        // The public storage is copied by sections and never bound as a whole.
        let maximum = [
            16 * u64::from(n),
            64 * u64::from(leaves),
            16 * u64::from(edges),
            128 * u64::from(faces),
            4 * (8 + 4 * u64::from(n.min(2 * faces)) + u64::from(n) + 26 * u64::from(faces)),
        ]
        .into_iter()
        .max()?;
        if maximum
            > limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size)
            || faces.div_ceil(64) > limits.max_compute_workgroups_per_dimension
        {
            return None;
        }
        Some(Self {
            points: n,
            leaves,
            faces,
            queue,
            edges,
        })
    }
}

impl Pipelines {
    pub(super) fn supported(device: &GpuMeshDevice, count: usize) -> bool {
        Sizes::for_device(device, count).is_some()
    }

    pub(super) async fn cached<'a>(
        cache: &'a std::sync::OnceLock<Self>,
        device: &GpuMeshDevice,
    ) -> Result<&'a Self, GpuMeshAssetError> {
        if let Some(kernels) = cache.get() {
            return Ok(kernels);
        }
        let kernels = scoped(device, "whole-cloud hull pipelines", || Self::new(device)).await?;
        Ok(cache.get_or_init(|| kernels))
    }

    fn new(device: &GpuMeshDevice) -> Self {
        let raw = device.raw_device();
        let predicates = [
            orientation_shader(device),
            include_str!("../shaders/gpu_hull_surface_turn.wgsl"),
        ]
        .join("\n");
        let exact = |body| shader(raw, &[predicates.as_str(), body].join("\n"));
        let assembly = shader(raw, include_str!("../shaders/gpu_hull_cloud_assemble.wgsl"));
        Self {
            sorted_index: Default::default(),
            seed: pipeline(
                raw,
                &exact(include_str!("../shaders/gpu_hull_cloud_seed.wgsl")),
                "pick_seed",
            ),
            begin: pipeline(
                raw,
                &shader(raw, include_str!("../shaders/gpu_hull_cloud_begin.wgsl")),
                "begin",
            ),
            walk: pipeline(
                raw,
                &exact(include_str!("../shaders/gpu_hull_cloud_frontier.wgsl")),
                "walk",
            ),
            advance: pipeline(
                raw,
                &shader(raw, include_str!("../shaders/gpu_hull_cloud_topology.wgsl")),
                "advance",
            ),
            assemble: ASSEMBLY_ENTRIES.map(|name| pipeline(raw, &assembly, name)),
        }
    }

    pub(super) async fn build(
        &self,
        device: &GpuMeshDevice,
        input: CloudIndex,
    ) -> Result<Option<GpuResidentConvexHull>, GpuMeshAssetError> {
        let Some(size) = Sizes::for_device(device, input.positions.len()) else {
            return Ok(None);
        };
        self.build_indexed(device, size, move || {
            (
                upload(
                    device,
                    bytemuck::cast_slice(&input.positions),
                    Usage::STORAGE,
                ),
                upload(device, bytemuck::cast_slice(&input.boxes), Usage::STORAGE),
                upload(device, bytemuck::cast_slice(&input.ids), Usage::STORAGE),
                upload(device, bytemuck::cast_slice(&input.lex), Usage::STORAGE),
            )
        })
        .await
    }

    pub(super) async fn from_sorted_device(
        &self,
        device: &GpuMeshDevice,
        positions: &Buffer,
        n: usize,
    ) -> Result<Option<(GpuResidentConvexHull, usize, usize)>, GpuMeshAssetError> {
        let Some(size) = Sizes::for_device(device, n) else {
            return Ok(None);
        };
        if !positions.usage().contains(Usage::STORAGE)
            || positions.size() < 16 * n as u64
            || positions.size() > device.raw_limits().max_storage_buffer_binding_size
        {
            return Ok(None);
        }
        let raw = device.raw_device();
        let programs = if let Some(programs) = self.sorted_index.get() {
            programs
        } else {
            let programs = scoped(device, "Minkowski sorted hull index pipelines", || {
                let module = shader(raw, include_str!("../shaders/gpu_hull_cloud_index.wgsl"));
                ["index_leaves", "index_level"].map(|entry| pipeline(raw, &module, entry))
            })
            .await?;
            self.sorted_index.get_or_init(|| programs)
        };
        let (ids, boxes, invalid) = scoped(device, "Minkowski sorted hull input", || {
            let ids = allocate(device, 4 * n, Usage::STORAGE);
            let boxes = allocate(device, 64 * size.leaves as usize, Usage::STORAGE);
            let invalid = allocate(device, 4, Usage::STORAGE | Usage::COPY_SRC);
            let mut encoder = raw.create_command_encoder(&Default::default());
            let dims = |level: u32| {
                upload(
                    device,
                    bytemuck::cast_slice(&[size.points, size.leaves, level, 0]),
                    Usage::UNIFORM,
                )
            };
            let uniform = dims(0);
            dispatch(
                raw,
                &mut encoder,
                &programs[0],
                &[
                    (0, &uniform),
                    (1, positions),
                    (2, &ids),
                    (3, &boxes),
                    (4, &invalid),
                ],
                size.leaves.div_ceil(64),
            );
            let mut level = size.leaves / 2;
            while level != 0 {
                let uniform = dims(level);
                dispatch(
                    raw,
                    &mut encoder,
                    &programs[1],
                    &[(0, &uniform), (3, &boxes)],
                    level.div_ceil(64),
                );
                level /= 2;
            }
            device.raw_queue().submit([encoder.finish()]);
            (ids, boxes, invalid)
        })
        .await?;
        if download(device, &invalid, 1).await?[0] != 0 {
            return Ok(None);
        }
        let Some(hull) = self
            .build_indexed(device, size, || {
                (positions.clone(), boxes, ids.clone(), ids)
            })
            .await?
        else {
            return Ok(None);
        };
        let header = download(device, hull.buffer(), 3).await?;
        Ok(Some((hull, header[1] as usize, header[2] as usize)))
    }

    async fn build_indexed(
        &self,
        device: &GpuMeshDevice,
        size: Sizes,
        inputs: impl FnOnce() -> (Buffer, Buffer, Buffer, Buffer),
    ) -> Result<Option<GpuResidentConvexHull>, GpuMeshAssetError> {
        let raw = device.raw_device();
        let queue = device.raw_queue();
        let n = size.points;
        let uniform = |values: &[u32]| upload(device, bytemuck::cast_slice(values), Usage::UNIFORM);
        let (positions, boxes, ids, lex, edges, faces, queries, completed, state, topology) =
            scoped(device, "whole-cloud hull input and seed", || {
                let (positions, boxes, ids, lex) = inputs();
                let storage = |words: u32| allocate(device, 4 * words as usize, Usage::STORAGE);
                let edges = storage(4 * size.edges);
                let faces = storage(RING_WORDS * size.faces);
                let queries = storage(4 * size.queue);
                let completed = storage(RING_WORDS * size.queue);
                let state = allocate(device, 32, Usage::STORAGE | Usage::COPY_SRC);
                let seed_state = storage(6);
                let groups = n.div_ceil(64).min(256);
                let partials = storage(groups);
                let topology = uniform(&[size.edges, size.faces, size.queue, n]);
                let mut encoder = raw.create_command_encoder(&Default::default());
                for stage in 0..5 {
                    for fold in 0..2 {
                        let options = uniform(&[stage, fold, n, groups]);
                        dispatch(
                            raw,
                            &mut encoder,
                            &self.seed,
                            &[
                                (0, &positions),
                                (1, &partials),
                                (2, &seed_state),
                                (3, &options),
                            ],
                            if fold == 0 { groups } else { 1 },
                        );
                    }
                }
                dispatch(
                    raw,
                    &mut encoder,
                    &self.begin,
                    &[(0, &seed_state), (1, &queries), (2, &state)],
                    1,
                );
                queue.submit([encoder.finish()]);
                (
                    positions, boxes, ids, lex, edges, faces, queries, completed, state, topology,
                )
            })
            .await?;
        let mut counts = download(device, &state, 8).await?;
        while counts[3] == 0 && counts[4] != 0 {
            let active = counts[4];
            if counts[5] >= ROUND_LIMIT || active > size.queue {
                return Ok(None);
            }
            scoped(device, "whole-cloud hull frontier", || {
                let mut encoder = raw.create_command_encoder(&Default::default());
                for start in (0..active).step_by(256) {
                    let end = (start + 256).min(active);
                    let options = uniform(&[start, end, size.leaves, n]);
                    dispatch(
                        raw,
                        &mut encoder,
                        &self.walk,
                        &[
                            (0, &positions),
                            (1, &queries),
                            (2, &boxes),
                            (3, &ids),
                            (4, &completed),
                            (5, &options),
                        ],
                        (end - start).div_ceil(32),
                    );
                }
                dispatch(
                    raw,
                    &mut encoder,
                    &self.advance,
                    &[
                        (0, &topology),
                        (1, &state),
                        (2, &completed),
                        (3, &edges),
                        (4, &faces),
                        (5, &queries),
                    ],
                    1,
                );
                queue.submit([encoder.finish()]);
            })
            .await?;
            counts = download(device, &state, 8).await?;
        }
        if counts[3] != 0 || counts[1] != counts[6] || !(4..=size.faces).contains(&counts[0]) {
            return Ok(None);
        }
        self.assemble(device, n, &positions, &lex, &faces, counts[0], counts[1])
            .await
    }

    async fn assemble(
        &self,
        device: &GpuMeshDevice,
        n: u32,
        points: &Buffer,
        lex: &Buffer,
        rings: &Buffer,
        faces: u32,
        perimeter: u32,
    ) -> Result<Option<GpuResidentConvexHull>, GpuMeshAssetError> {
        let cap = faces.next_power_of_two();
        let vertex_cap = n.min(2 * cap);
        let Some(triangles) = perimeter.checked_sub(2 * faces) else {
            return Ok(None);
        };
        let vertices = triangles / 2 + 2;
        if perimeter % 2 != 0
            || !(4..=vertex_cap).contains(&vertices)
            || perimeter > 6 * cap
            || triangles > 4 * cap
            || faces > 2 * n
            || perimeter > 6 * n
        {
            return Ok(None);
        }
        let raw = device.raw_device();
        let result = scoped(device, "whole-cloud hull assembly", || {
            let scratch = |words: u32| allocate(device, 4 * words as usize, Usage::STORAGE);
            let vertex_blocks = n.div_ceil(256);
            let face_blocks = faces.div_ceil(256);
            let ranks = scratch(n);
            let blocks = scratch(vertex_blocks.max(face_blocks));
            let keys = scratch(4 * cap);
            let offsets = scratch(faces);
            let words = 8 + 4 * vertex_cap + n + 26 * cap;
            let compact = allocate(device, 4 * words as usize, Usage::STORAGE | Usage::COPY_SRC);
            let buffers = [
                points, lex, rings, &ranks, &blocks, &compact, &keys, &offsets,
            ];
            let mut encoder = raw.create_command_encoder(&Default::default());
            let mut stage = |index: usize, ids: &[u32], groups: u32, controls: [u32; 4]| {
                let [scan, k, j, face_scan] = controls;
                let options = upload(
                    device,
                    bytemuck::cast_slice(&[n, faces, cap, cap, scan, k, j, face_scan]),
                    Usage::UNIFORM,
                );
                let mut bindings = smallvec::SmallVec::<[_; 8]>::new();
                bindings.push((0, &options));
                bindings.extend(ids.iter().map(|&slot| (slot, buffers[slot as usize - 1])));
                dispatch(raw, &mut encoder, &self.assemble[index], &bindings, groups);
            };
            stage(0, &[3, 4], faces.div_ceil(64), [0; 4]);
            stage(1, &[2, 4, 5], vertex_blocks.div_ceil(64), [0; 4]);
            stage(2, &[5, 6], 1, [vertex_blocks, 0, 0, 0]);
            stage(3, &[1, 2, 4, 5, 6], n.div_ceil(64), [0; 4]);
            stage(4, &[3, 4, 7], cap.div_ceil(64), [0; 4]);
            let mut k = 2;
            while k <= cap {
                let mut j = k / 2;
                while j != 0 {
                    stage(5, &[7], cap.div_ceil(64), [0, k, j, 0]);
                    j /= 2;
                }
                k *= 2;
            }
            stage(6, &[3, 5, 7, 8], face_blocks.div_ceil(64), [0; 4]);
            stage(2, &[5, 6], 1, [face_blocks, 0, 0, 1]);
            stage(7, &[3, 4, 5, 6, 7, 8], faces.div_ceil(64), [0; 4]);
            stage(8, &[6], 1, [0; 4]);
            // The public ABI reserves capacity based on the original input count.
            // Its whole buffer can exceed max_storage_buffer_binding_size, even
            // when each active range and the complete compact output are bindable.
            let result = allocate(
                device,
                (8 + 27 * n as usize) * 4,
                Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
            );
            let disposition = 8 + 4 * u64::from(vertex_cap);
            let dest_disposition = 8 + 4 * u64::from(n);
            let tri = disposition + u64::from(n);
            let dest_tri = dest_disposition + u64::from(n);
            let facet = tri + 16 * u64::from(cap);
            let dest_facet = dest_tri + 8 * u64::from(n);
            let ring = facet + 4 * u64::from(cap);
            let dest_ring = dest_facet + 8 * u64::from(n);
            for (src, dst, count) in [
                (0, 0, 8 + 4 * vertices),
                (disposition, dest_disposition, n),
                (tri, dest_tri, 4 * triangles),
                (facet, dest_facet, 4 * faces),
                (ring, dest_ring, perimeter),
            ] {
                encoder.copy_buffer_to_buffer(
                    &compact,
                    4 * src,
                    &result,
                    4 * dst,
                    4 * u64::from(count),
                );
            }
            device.raw_queue().submit([encoder.finish()]);
            result
        })
        .await?;
        // Fences the final section copies and verifies device-produced counts.
        let header = download(device, &result, 8).await?;
        if header[..6] != [1, vertices, triangles, faces, perimeter, perimeter] {
            return Ok(None);
        }
        Ok(Some(GpuResidentConvexHull {
            device: device.clone(),
            storage: result,
            inputs: n as usize,
        }))
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn checked_hull_submission_keeps_shared_device_usable_after_validation_error() {
        let device = match pollster::block_on(GpuMeshDevice::request_with_backends(
            wgpu::Backends::VULKAN,
        )) {
            Ok(device) => device,
            Err(GpuMeshAssetError::AdapterUnavailable) => return,
            Err(e) => panic!("{e}"),
        };
        // Invalid usage is rejected at validation even on a device with ample memory.
        // Empty usage requires no physical memory pressure to exercise recovery.
        let failed = pollster::block_on(scoped(&device, "hull validation control", || {
            allocate(&device, 4, Usage::empty())
        }));
        assert!(matches!(failed, Err(GpuMeshAssetError::Execution(_))));
        let input = [0x8000_0000_u32, 7, u32::MAX];
        let buffer = pollster::block_on(scoped(&device, "hull recovery control", || {
            upload(&device, bytemuck::cast_slice(&input), Usage::COPY_SRC)
        }))
        .unwrap();
        assert_eq!(
            pollster::block_on(download(&device, &buffer, input.len())).unwrap(),
            input
        );
    }
}
