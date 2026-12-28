use super::{GpuOrientedBoundsError, bind_group, submit_and_read};
use crate::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crate::oriented_bounds::{
    BoundsDimension, BoundsMethod, FrameProvenance, OrientedBox, PreparedOrientedBounds,
    SupportWitness,
};
use wgpu::util::DeviceExt;

const WORDS: u64 = 80;
const OUT_BYTES: u64 = WORDS * 4;
const ENTRIES: [&str; 8] = [
    "reset",
    "seed_upper",
    "screen",
    "collect_frames",
    "indirect_args",
    "scan_supports",
    "finish_frame",
    "emit",
];
const BINDINGS: [&[usize]; 8] = [
    &[3],
    &[0, 1, 3],
    &[0, 1, 2, 3],
    &[0, 2, 3],
    &[0, 3, 4],
    &[0, 1, 2, 3],
    &[0, 1, 2, 3],
    &[0, 1, 2, 3, 5],
];

/// Immutable input for a device-resident solid oriented box. Each submission
/// owns its returned box. All passes in a submission use the same queue.
pub struct GpuPreparedSolidBounds {
    device: GpuMeshDevice,
    pipelines: Vec<wgpu::ComputePipeline>,
    groups: Vec<wgpu::BindGroup>,
    inputs: [wgpu::Buffer; 5],
    dispatch: [u32; 2],
    screen: bool,
}

/// A complete solid box on the device. The caller can retain it, copy it to
/// another buffer, or download its semantic fields with [Self::read].
pub struct GpuResidentSolidBounds {
    device: GpuMeshDevice,
    buffer: wgpu::Buffer,
    submission: wgpu::SubmissionIndex,
}

fn buffer(
    device: &wgpu::Device,
    label: &'static str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

fn storage_size(
    device: &GpuMeshDevice,
    resource: &'static str,
    bytes: u64,
) -> Result<(), GpuMeshAssetError> {
    let limits = device.raw_limits();
    let limit = limits
        .max_buffer_size
        .min(u64::from(limits.max_storage_buffer_binding_size));
    if bytes > limit {
        return Err(GpuMeshAssetError::DeviceLimit {
            resource,
            required: bytes,
            limit,
        });
    }
    Ok(())
}

impl PreparedOrientedBounds {
    /// Upload points and candidate directions for repeated complete solid box
    /// queries. Dimension classification and canonical frame construction are
    /// part of preparation. Each query computes supports, evaluates the frame
    /// ordering and emits the complete winning box on the GPU.
    ///
    /// Returns None for inputs below solid dimension. Facet candidate limits
    /// use the same count and validation order as [Self::bounds].
    pub async fn prepare_solid_bounds_gpu(
        &self,
        method: BoundsMethod,
        device: &GpuMeshDevice,
    ) -> Result<Option<GpuPreparedSolidBounds>, GpuOrientedBoundsError> {
        self.prepare_resident_with_pipelines(method, device, None)
            .await
    }

    async fn prepare_resident_with_pipelines(
        &self,
        method: BoundsMethod,
        device: &GpuMeshDevice,
        compiled: Option<&[wgpu::ComputePipeline]>,
    ) -> Result<Option<GpuPreparedSolidBounds>, GpuOrientedBoundsError> {
        let Some(geometry) = self.resident_solid_geometry(method)? else {
            return Ok(None);
        };
        device.check_device()?;
        let raw = device.raw_device();
        let count = u64::from(geometry.frames);
        storage_size(
            device,
            "solid box source geometry",
            geometry.words.len() as u64 * 4,
        )?;
        let tiles = geometry
            .points
            .div_ceil(64)
            .min(512)
            .min((48 * 1024 * 1024 / (count * 24)).max(1) as u32);
        let scratch_bytes = count * (13 + u64::from(tiles) * 6) * 4;
        storage_size(device, "solid box reduction", scratch_bytes)?;
        let limit = device.raw_limits().max_compute_workgroups_per_dimension;
        // Dispatch indexing is split at the WebGPU guaranteed dimension.
        if limit < 65535 {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "solid box dispatch width",
                required: 65535,
                limit: u64::from(limit),
            }
            .into());
        }
        let grid = geometry.frames.div_ceil(128);
        let x = grid.min(65535);
        let sizes = [
            geometry.points,
            geometry.words[1],
            geometry.frames,
            u32::from(geometry.single_frame),
            tiles,
            geometry.screen_slack.unwrap_or(0.).to_bits(),
            u32::from(geometry.screen_slack.is_none()),
            0,
        ];
        let init = |label, contents: &[u8], usage| {
            raw.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
        };
        let error_scope = raw.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipelines: Vec<_> = match compiled {
            Some(pipelines) => pipelines.to_vec(),
            None => {
                let shader = raw.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("solid oriented box"),
                    source: wgpu::ShaderSource::Wgsl(
                        concat!(
                            include_str!("shaders/gpu_softf64.wgsl"),
                            "\n",
                            include_str!("shaders/gpu_oriented_box_solid.wgsl")
                        )
                        .into(),
                    ),
                });
                ENTRIES
                    .iter()
                    .map(|entry| {
                        raw.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some(entry),
                            layout: None,
                            module: &shader,
                            entry_point: Some(entry),
                            compilation_options: Default::default(),
                            cache: None,
                        })
                    })
                    .collect()
            }
        };
        let storage = wgpu::BufferUsages::STORAGE;
        let inputs = [
            init(
                "solid box parameters",
                bytemuck::cast_slice(&sizes),
                wgpu::BufferUsages::UNIFORM,
            ),
            init(
                "solid box source",
                bytemuck::cast_slice(&geometry.words),
                storage,
            ),
            buffer(raw, "solid box scratch", scratch_bytes, storage),
            buffer(raw, "solid box counters", 8, storage),
            buffer(
                raw,
                "solid box indirect",
                24,
                storage | wgpu::BufferUsages::INDIRECT,
            ),
        ];
        let groups = (0..7)
            .map(|stage| {
                let entries: Vec<_> = BINDINGS[stage]
                    .iter()
                    .map(|&i| (i as u32, &inputs[i]))
                    .collect();
                bind_group(raw, &pipelines[stage], &entries)
            })
            .collect();
        if let Some(error) = error_scope.pop().await {
            return Err(GpuMeshAssetError::Execution(error.to_string()).into());
        }
        Ok(Some(GpuPreparedSolidBounds {
            device: device.clone(),
            pipelines,
            groups,
            inputs,
            dispatch: [x, grid.div_ceil(x)],
            screen: !geometry.single_frame && geometry.screen_slack.is_some(),
        }))
    }
}

impl GpuPreparedSolidBounds {
    /// Upload another point set using the same device and compiled pipelines.
    /// Its source and temporary buffers are independent of this plan.
    pub async fn prepare_another(
        &self,
        points: &PreparedOrientedBounds,
        method: BoundsMethod,
    ) -> Result<Option<Self>, GpuOrientedBoundsError> {
        points
            .prepare_resident_with_pipelines(method, &self.device, Some(&self.pipelines))
            .await
    }

    /// Submit a complete independent result. Input buffers are immutable.
    /// The ordered passes reset and consume their shared scratch in a single submission.
    pub fn submit(&self) -> Result<GpuResidentSolidBounds, GpuMeshAssetError> {
        self.device.check_device()?;
        let raw = self.device.raw_device();
        let output = buffer(
            raw,
            "solid oriented box",
            OUT_BYTES,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let final_group = bind_group(
            raw,
            &self.pipelines[7],
            &[
                (0, &self.inputs[0]),
                (1, &self.inputs[1]),
                (2, &self.inputs[2]),
                (3, &self.inputs[3]),
                (5, &output),
            ],
        );
        let mut enc = raw.create_command_encoder(&Default::default());
        for stage in 0..8 {
            if matches!(stage, 1 | 2) && !self.screen {
                continue;
            }
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(ENTRIES[stage]),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipelines[stage]);
            let group = if stage == 7 {
                &final_group
            } else {
                &self.groups[stage]
            };
            pass.set_bind_group(0, group, &[]);
            match stage {
                5 => pass.dispatch_workgroups_indirect(&self.inputs[4], 0),
                6 => pass.dispatch_workgroups_indirect(&self.inputs[4], 12),
                2 | 3 => pass.dispatch_workgroups(self.dispatch[0], self.dispatch[1], 1),
                _ => pass.dispatch_workgroups(1, 1, 1),
            }
        }
        let submission = self.device.raw_queue().submit([enc.finish()]);
        Ok(GpuResidentSolidBounds {
            device: self.device.clone(),
            buffer: output,
            submission,
        })
    }
}

impl GpuResidentSolidBounds {
    /// Eighty little-endian u32 words with binary64 fields stored low word first.
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }
    /// Wait for completion while retaining the device output. On the WebGPU
    /// backend the queue completion event also covers any later submissions
    /// that preceded this wait.
    pub async fn wait(&self) -> Result<(), GpuMeshAssetError> {
        #[cfg(not(target_arch = "wasm32"))]
        self.device.finish_polled(self.submission.clone()).await?;
        #[cfg(target_arch = "wasm32")]
        {
            let (sender, receiver) = futures_channel::oneshot::channel();
            self.device.raw_queue().on_submitted_work_done(move || {
                let _ = sender.send(());
            });
            receiver.await.map_err(|_| {
                GpuMeshAssetError::Execution("solid box completion callback dropped".into())
            })?;
        }
        self.device.check_device()
    }

    /// Download and reconstruct the complete CPU-readable report.
    pub async fn read(&self) -> Result<OrientedBox, GpuMeshAssetError> {
        self.device.check_device()?;
        let raw = self.device.raw_device();
        let dst = buffer(
            raw,
            "read solid box",
            OUT_BYTES,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let mut enc = raw.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.buffer, 0, &dst, 0, OUT_BYTES);
        let bytes = submit_and_read(&self.device, enc, &dst, OUT_BYTES).await?;
        let word = |i: usize| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
        let wide = |i: usize| f64::from_bits(u64::from(word(i)) | (u64::from(word(i + 1)) << 32));
        if word(30) != 4 || word(79) != 0 {
            return Err(GpuMeshAssetError::Execution(
                "invalid solid box result".into(),
            ));
        }
        let provenance = match word(31) {
            0 => FrameProvenance::WorldAxes,
            1 => FrameProvenance::PrincipalAxes,
            2 => FrameProvenance::HullFacetEdge {
                facet: word(32),
                edge_source_points: [word(33) as usize, word(34) as usize],
            },
            _ => {
                return Err(GpuMeshAssetError::Execution(
                    "invalid solid box frame".into(),
                ));
            }
        };
        Ok(OrientedBox {
            center: std::array::from_fn(|k| wide(k * 2)),
            axes: std::array::from_fn(|a| std::array::from_fn(|k| wide(6 + 6 * a + 2 * k))),
            half_extents: std::array::from_fn(|k| wide(24 + 2 * k)),
            dimension: BoundsDimension::Solid,
            provenance,
            support_witnesses: std::array::from_fn(|j| {
                let at = 35 + 6 * j;
                Some(SupportWitness {
                    source_point: word(at) as usize,
                    position: std::array::from_fn(|k| f32::from_bits(word(at + k + 1))),
                    projection: wide(at + 4),
                })
            }),
            planar_bounds: None,
            volume: wide(71),
            surface_area: wide(73),
            footprint_area: wide(75),
            length: wide(77),
        })
    }
}
