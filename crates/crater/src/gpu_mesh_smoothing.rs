//! GPU smoothing with the full [`PreparedMeshSmoothing::smooth_positions`]
//! policy set (`gpu_mesh_smoothing.wgsl`): Laplacian and Taubin passes,
//! uniform and inverse-distance weights, Free / Fixed / FeatureTangent
//! constraints per vertex class, and convergence. The stencil and the
//! source are uploaded once; each run starts from the source, keeps every
//! pass on the GPU (one dispatch per pass, ping-pong buffers), and leaves
//! the final positions resident.
//!
//! The arithmetic is f32 in the CPU's operation order. Results agree with
//! the CPU within f32 rounding (fused multiply-adds may differ in the last
//! bit), so a convergence step within rounding of the threshold may stop
//! one iteration apart.
use futures_channel::oneshot;
use wgpu::util::DeviceExt;

use crate::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use encoded::{ENCODE_MIN_VERTICES, EncodedPositions, Unmap, dispatch_dimensions, map_after};
use crate::smoothing::{
    MeshSmoothingOptions, PreparedMeshSmoothing, SmoothingMethod, SmoothingWeighting,
};

type Result<T> = std::result::Result<T, GpuMeshAssetError>;

#[path = "gpu_smoothing_encoded.rs"]
pub(crate) mod encoded;
#[path = "gpu_smoothing_stencil.rs"]
mod stencil;

/// Passes encoded per submission.
const PASSES_PER_SUBMISSION: u32 = 512;
const STATE_BYTES: u64 = 32;

fn invalid(message: impl Into<String>) -> GpuMeshAssetError {
    GpuMeshAssetError::Execution(message.into())
}

/// Resident smoothing of one prepared source with any options.
pub struct GpuPreparedMeshSmoothing {
    device: GpuMeshDevice,
    /// Constraint per class (see `class_constraints`) last uploaded.
    uploaded_constraints: Option<[u32; 6]>,
    count: u32,
    source: wgpu::Buffer,
    positions: [wgpu::Buffer; 2],
    constraints: wgpu::Buffer,
    params: wgpu::Buffer,
    state: wgpu::Buffer,
    /// Run state only, for `wait` (the full readback is copied on download).
    state_readback: wgpu::Buffer,
    // [forward, reverse] pipelines; bind groups [pipeline][direction].
    pipelines: [wgpu::ComputePipeline; 2],
    groups: [[wgpu::BindGroup; 2]; 2],
    check: wgpu::ComputePipeline,
    check_group: wgpu::BindGroup,
    download: Download,
    dispatch: (u32, u32),
    classes: Classes,
    /// How far behind its start the end of a row is in the offsets.
    row_ends: u32,
}

/// The class of every vertex.
enum Classes {
    Host(Vec<u8>),
    Resident(stencil::ResidentClasses),
}

/// The neighbours of every vertex: all, and those along feature edges.
struct Rows {
    offsets: wgpu::Buffer,
    neighbors: wgpu::Buffer,
    feature_offsets: wgpu::Buffer,
    feature_neighbors: wgpu::Buffer,
    ends: u32,
}

/// How positions come back to the host.
enum Download {
    /// Tight xyz of positions[k] behind the run state.
    Tight {
        pack: wgpu::ComputePipeline,
        groups: [wgpu::BindGroup; 2],
        packed: wgpu::Buffer,
        readback: wgpu::Buffer,
    },
    /// The compressed format of [`EncodedPositions`] (run state first).
    Encoded(Box<EncodedPositions>),
}

impl GpuMeshDevice {
    /// Uploads `prepared`'s source and stencil for [`GpuPreparedMeshSmoothing::smooth_resident`].
    pub fn prepare_mesh_smoothing(
        &self,
        prepared: &PreparedMeshSmoothing,
    ) -> Result<GpuPreparedMeshSmoothing> {
        self.check_device()?;
        let source_mesh = prepared.source();
        let count = u32::try_from(source_mesh.vertex_count())
            .map_err(|_| GpuMeshAssetError::IndexCapacity)?;
        if count == 0 {
            return Err(invalid("GPU smoothing needs at least one vertex"));
        }
        let stencil = prepared
            .flat_stencil()
            .ok_or_else(|| invalid("the smoothing stencil exceeds u32 offsets"))?;
        let device = self.raw_device();
        let storage = wgpu::BufferUsages::STORAGE;
        let init = |label, contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
        };
        // Storage bindings may not be empty.
        let nonempty = |values: Vec<u32>| if values.is_empty() { vec![0] } else { values };
        let packed: Vec<[f32; 4]> = source_mesh
            .vertices()
            .iter()
            .map(|p| [p[0], p[1], p[2], 0.0])
            .collect();
        let source = init(
            "BoolCompute smoothing source positions",
            bytemuck::cast_slice(&packed),
            storage | wgpu::BufferUsages::COPY_SRC,
        );
        let offsets = init(
            "BoolCompute smoothing offsets",
            bytemuck::cast_slice(&stencil.offsets),
            storage,
        );
        let neighbors = init(
            "BoolCompute smoothing neighbors",
            bytemuck::cast_slice(&nonempty(stencil.neighbors)),
            storage,
        );
        let feature_offsets = init(
            "BoolCompute smoothing feature offsets",
            bytemuck::cast_slice(&stencil.feature_offsets),
            storage,
        );
        let feature_neighbors = init(
            "BoolCompute smoothing feature neighbors",
            bytemuck::cast_slice(&nonempty(stencil.feature_neighbors)),
            storage,
        );
        let constraints = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute smoothing constraints"),
            size: u64::from(count) * 4,
            usage: storage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rows = Rows {
            offsets,
            neighbors,
            feature_offsets,
            feature_neighbors,
            ends: 1,
        };
        let classes = Classes::Host(prepared.class_codes());
        self.smoothing_over(
            count,
            source,
            Some(source_mesh.vertices()),
            rows,
            constraints,
            classes,
        )
    }

    /// `source` with its `rows`. Without `host_positions` the result comes
    /// back uncompressed.
    fn smoothing_over(
        &self,
        count: u32,
        source: wgpu::Buffer,
        host_positions: Option<&[[f32; 3]]>,
        rows: Rows,
        constraints: wgpu::Buffer,
        classes: Classes,
    ) -> Result<GpuPreparedMeshSmoothing> {
        let device = self.raw_device();
        let storage = wgpu::BufferUsages::STORAGE;
        let copy = wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let positions = [0, 1].map(|_| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute smoothing positions"),
                size: u64::from(count) * 16,
                usage: storage | copy,
                mapped_at_creation: false,
            })
        });
        // The vertex count is set from the start: the download kernels read
        // it, also for positions uploaded before any smoothing run.
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("BoolCompute smoothing parameters"),
            contents: bytemuck::cast_slice(&[count, 0, 0, 0, 0, 0, 0, 0, rows.ends, 0, 0, 0]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let state = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute smoothing state"),
            size: STATE_BYTES,
            usage: storage | copy,
            mapped_at_creation: false,
        });
        let state_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute smoothing state readback"),
            size: STATE_BYTES,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU mesh smoothing shader"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("shaders/gpu_mesh_smoothing.wgsl").into(),
            ),
        });
        let pipeline = |entry: &str, constants: &[(&str, f64)]| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("BoolCompute GPU mesh smoothing pipeline"),
                layout: None,
                module: &shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants,
                    ..Default::default()
                },
                cache: None,
            })
        };
        let pipelines = [0.0, 1.0].map(|reverse| pipeline("smooth_pass", &[("REVERSE", reverse)]));
        let check = pipeline("check_iteration", &[]);
        let compressed = host_positions.filter(|_| count >= ENCODE_MIN_VERTICES);
        let download = if let Some(host_positions) = compressed {
            Download::Encoded(Box::new(EncodedPositions::new(
                self,
                host_positions,
                &source,
                &positions,
                STATE_BYTES,
            )?))
        } else {
            let pack = pipeline("pack_positions", &[]);
            let packed = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute smoothing packed positions"),
                size: u64::from(count) * 12,
                usage: storage | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let readback = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute smoothing readback"),
                size: STATE_BYTES + u64::from(count) * 12,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let groups = [0, 1].map(|k| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("BoolCompute GPU smoothing pack bind group"),
                    layout: &pack.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: params.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: positions[k].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 9,
                            resource: packed.as_entire_binding(),
                        },
                    ],
                })
            });
            Download::Tight {
                pack,
                groups,
                packed,
                readback,
            }
        };
        let bind =
            |pipeline: &wgpu::ComputePipeline, input: &wgpu::Buffer, output: &wgpu::Buffer| {
                let buffers = [
                    &params,
                    input,
                    output,
                    &rows.offsets,
                    &rows.neighbors,
                    &rows.feature_offsets,
                    &rows.feature_neighbors,
                    &constraints,
                    &state,
                ];
                let entries: Vec<_> = buffers
                    .iter()
                    .enumerate()
                    .map(|(binding, buffer)| wgpu::BindGroupEntry {
                        binding: binding as u32,
                        resource: buffer.as_entire_binding(),
                    })
                    .collect();
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("BoolCompute GPU mesh smoothing bind group"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &entries,
                })
            };
        let groups = [0, 1].map(|kind| {
            [
                bind(&pipelines[kind], &positions[0], &positions[1]),
                bind(&pipelines[kind], &positions[1], &positions[0]),
            ]
        });
        let check_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BoolCompute GPU smoothing check bind group"),
            layout: &check.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: state.as_entire_binding(),
                },
            ],
        });
        let dispatch = dispatch_dimensions(self.raw_limits(), (count as usize).div_ceil(256))?;
        Ok(GpuPreparedMeshSmoothing {
            device: self.clone(),
            uploaded_constraints: None,
            count,
            source,
            positions,
            constraints,
            params,
            state,
            state_readback,
            pipelines,
            groups,
            check,
            check_group,
            download,
            dispatch,
            classes,
            row_ends: rows.ends,
        })
    }
}

fn constraint_code(constraint: crate::smoothing::SmoothingConstraint) -> u32 {
    match constraint {
        crate::smoothing::SmoothingConstraint::Free => 0,
        crate::smoothing::SmoothingConstraint::Fixed => 1,
        crate::smoothing::SmoothingConstraint::FeatureTangent => 2,
    }
}

/// Constraint code per class code (interior, boundary, orientation conflict,
/// non-manifold, degenerate, unreferenced), as `VertexClass::constraint`.
fn class_constraints(options: MeshSmoothingOptions) -> [u32; 6] {
    [
        0,
        constraint_code(options.boundary),
        constraint_code(options.orientation_conflict),
        constraint_code(options.non_manifold),
        constraint_code(options.degenerate),
        1,
    ]
}

/// Downloaded smoothing run.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuSmoothedPositions {
    pub positions: Vec<[f32; 3]>,
    pub completed_iterations: u32,
    pub completed_passes: u32,
    pub converged: bool,
    /// Largest single-pass vertex displacement, measured only with a
    /// convergence threshold (`None` otherwise).
    pub maximum_step_displacement: Option<f64>,
}

impl GpuPreparedMeshSmoothing {
    /// Runs `options` from the source; the result stays resident until
    /// downloaded. Options are validated as on the CPU.
    pub fn smooth_resident(
        &mut self,
        options: MeshSmoothingOptions,
    ) -> Result<GpuResidentMeshSmoothing<'_>> {
        self.device.check_device()?;
        PreparedMeshSmoothing::validate_gpu_options(options)
            .map_err(|error| invalid(error.to_string()))?;
        let queue = self.device.raw_queue();
        let mapping = class_constraints(options);
        if self.uploaded_constraints != Some(mapping) {
            match &self.classes {
                Classes::Host(classes) => {
                    let codes: Vec<u32> =
                        classes.iter().map(|&class| mapping[class as usize]).collect();
                    queue.write_buffer(&self.constraints, 0, bytemuck::cast_slice(&codes));
                }
                Classes::Resident(classes) => {
                    let mut encoder = self.encoder();
                    classes.constrain(queue, &mut encoder, mapping);
                    queue.submit([encoder.finish()]);
                }
            }
            self.uploaded_constraints = Some(mapping);
        }
        let (forward, reverse, per_iteration) = match options.method {
            SmoothingMethod::Laplacian { relaxation } => (relaxation, 0.0, 1u32),
            SmoothingMethod::Taubin {
                forward_relaxation,
                reverse_relaxation,
            } => (forward_relaxation, reverse_relaxation, 2),
        };
        let measure = options.convergence_threshold > 0.0;
        let params: [u32; 12] = [
            self.count,
            u32::from(measure),
            per_iteration,
            u32::from(options.weighting == SmoothingWeighting::InverseDistance),
            forward.to_bits(),
            reverse.to_bits(),
            options.feature_tangent_minimum_opposition.to_bits(),
            options.convergence_threshold.to_bits(),
            self.row_ends,
            0,
            0,
            0,
        ];
        queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&params));
        queue.write_buffer(&self.state, 0, &[0u8; STATE_BYTES as usize]);
        let total = u64::from(options.iterations) * u64::from(per_iteration);
        let size = u64::from(self.count) * 16;
        let mut encoder = self.encoder();
        encoder.copy_buffer_to_buffer(&self.source, 0, &self.positions[0], 0, size);
        let mut pass_index = 0u64;
        while pass_index < total {
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("BoolCompute GPU mesh smoothing"),
                    timestamp_writes: None,
                });
                let end = (pass_index + u64::from(PASSES_PER_SUBMISSION)).min(total);
                while pass_index < end {
                    // Taubin alternates forward and reverse; buffers alternate always.
                    let kind = if per_iteration == 2 {
                        (pass_index % 2) as usize
                    } else {
                        0
                    };
                    let direction = (pass_index % 2) as usize;
                    pass.set_pipeline(&self.pipelines[kind]);
                    pass.set_bind_group(0, &self.groups[kind][direction], &[]);
                    pass.dispatch_workgroups(self.dispatch.0, self.dispatch.1, 1);
                    pass_index += 1;
                    if measure && pass_index.is_multiple_of(u64::from(per_iteration)) {
                        pass.set_pipeline(&self.check);
                        pass.set_bind_group(0, &self.check_group, &[]);
                        pass.dispatch_workgroups(1, 1, 1);
                    }
                }
            }
            if pass_index < total {
                queue.submit([encoder.finish()]);
                encoder = self.encoder();
            }
        }
        let final_buffer = (total % 2) as usize;
        encoder.copy_buffer_to_buffer(&self.state, 0, &self.state_readback, 0, STATE_BYTES);
        let submission = queue.submit([encoder.finish()]);
        Ok(GpuResidentMeshSmoothing {
            batch: self,
            submission,
            final_buffer,
            options,
            measure,
            per_iteration,
        })
    }

    /// Uploads CPU-smoothed positions into the resident destination, for a
    /// same-contract A/B against [`Self::smooth_resident`].
    pub fn upload_cpu_positions_resident(
        &mut self,
        positions: &[[f32; 3]],
        options: MeshSmoothingOptions,
    ) -> Result<GpuResidentMeshSmoothing<'_>> {
        self.device.check_device()?;
        if positions.len() != self.count as usize {
            return Err(invalid("one position per source vertex is required"));
        }
        let packed: Vec<[f32; 4]> = positions.iter().map(|p| [p[0], p[1], p[2], 0.0]).collect();
        let queue = self.device.raw_queue();
        queue.write_buffer(&self.positions[0], 0, bytemuck::cast_slice(&packed));
        let mut encoder = self.encoder();
        encoder.copy_buffer_to_buffer(&self.state, 0, &self.state_readback, 0, STATE_BYTES);
        let submission = queue.submit([encoder.finish()]);
        Ok(GpuResidentMeshSmoothing {
            batch: self,
            submission,
            final_buffer: 0,
            options,
            measure: false,
            per_iteration: 1,
        })
    }

    fn encoder(&self) -> wgpu::CommandEncoder {
        self.device
            .raw_device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute GPU mesh smoothing"),
            })
    }
}

/// A submitted smoothing run; the state readback copy is part of the
/// submission, the position download is copied on `download`.
pub struct GpuResidentMeshSmoothing<'a> {
    batch: &'a mut GpuPreparedMeshSmoothing,
    submission: wgpu::SubmissionIndex,
    final_buffer: usize,
    options: MeshSmoothingOptions,
    measure: bool,
    per_iteration: u32,
}

impl GpuResidentMeshSmoothing<'_> {
    /// Final positions (vec4 per vertex, xyz used).
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.batch.positions[self.final_buffer]
    }

    /// Waits for the resident result (mapping only the 32-byte run state):
    /// completed iterations and passes, and whether it converged.
    pub async fn wait(self) -> Result<(u32, u32, bool)> {
        let batch = self.batch;
        let slice = batch.state_readback.slice(..);
        let (sender, receiver) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let pending = crate::gpu_pending_map::PendingMap::new(&batch.state_readback);
        #[cfg(not(target_arch = "wasm32"))]
        batch.device.finish_polled(self.submission).await?;
        #[cfg(target_arch = "wasm32")]
        let _ = self.submission;
        let mapped = receiver
            .await
            .map_err(|_| invalid("smoothing map callback dropped"))?;
        pending.settled();
        if let Err(error) = mapped {
            batch.state_readback.unmap();
            return Err(invalid(error.to_string()));
        }
        let status = {
            let bytes = slice
                .get_mapped_range()
                .map_err(|error| invalid(error.to_string()))?;
            let state: &[u32] = bytemuck::cast_slice(&bytes);
            if self.measure {
                (state[1], state[2], state[3] != 0)
            } else {
                (
                    self.options.iterations,
                    self.options.iterations * self.per_iteration,
                    false,
                )
            }
        };
        batch.state_readback.unmap();
        batch.device.check_device()?;
        Ok(status)
    }

    /// Downloads the final positions (tight xyz below ENCODE_MIN_VERTICES
    /// vertices, otherwise the lossless `encode_positions` format, decoded
    /// against the source) and the run state.
    pub async fn download(self) -> Result<GpuSmoothedPositions> {
        let GpuPreparedMeshSmoothing {
            device,
            state,
            download,
            count,
            dispatch,
            ..
        } = self.batch;
        let _ = self.submission;
        let (positions, state) = match download {
            Download::Tight {
                pack,
                groups,
                packed,
                readback,
            } => {
                download_tight(
                    device,
                    (&*pack, &groups[self.final_buffer], *dispatch),
                    state,
                    packed,
                    readback,
                    *count,
                )
                .await?
            }
            Download::Encoded(encoded) => {
                let (positions, prefix) = encoded
                    .download(device, self.final_buffer, Some(&*state))
                    .await?;
                let state: RunState = prefix.try_into().expect("the run state was copied");
                (positions, state)
            }
        };
        device.check_device()?;
        let (completed_iterations, completed_passes, converged, maximum_step_displacement) =
            if self.measure {
                (
                    state[1],
                    state[2],
                    state[3] != 0,
                    Some(f64::from(f32::from_bits(state[5]))),
                )
            } else {
                (
                    self.options.iterations,
                    self.options.iterations * self.per_iteration,
                    false,
                    None,
                )
            };
        Ok(GpuSmoothedPositions {
            positions,
            completed_iterations,
            completed_passes,
            converged,
            maximum_step_displacement,
        })
    }
}

type RunState = [u32; (STATE_BYTES / 4) as usize];

async fn download_tight(
    device: &GpuMeshDevice,
    (pack, group, dispatch): (&wgpu::ComputePipeline, &wgpu::BindGroup, (u32, u32)),
    state: &wgpu::Buffer,
    packed: &wgpu::Buffer,
    readback: &wgpu::Buffer,
    count: u32,
) -> Result<(Vec<[f32; 3]>, RunState)> {
    // Tight xyz of the final buffer and the run state, queued after the run.
    let mut encoder = device
        .raw_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("BoolCompute GPU smoothing pack"),
        });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("BoolCompute GPU smoothing pack"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pack);
        pass.set_bind_group(0, group, &[]);
        pass.dispatch_workgroups(dispatch.0, dispatch.1, 1);
    }
    encoder.copy_buffer_to_buffer(state, 0, readback, 0, STATE_BYTES);
    encoder.copy_buffer_to_buffer(packed, 0, readback, STATE_BYTES, u64::from(count) * 12);
    let submission = device.raw_queue().submit([encoder.finish()]);
    let slice = readback.slice(..);
    let _unmap = Unmap(readback);
    map_after(device, slice, submission).await?;
    let bytes = slice
        .get_mapped_range()
        .map_err(|error| invalid(error.to_string()))?;
    let state: RunState = bytemuck::cast_slice(&bytes[..STATE_BYTES as usize])
        .try_into()
        .expect("the run state has STATE_BYTES");
    let positions: Vec<[f32; 3]> = bytemuck::cast_slice(&bytes[STATE_BYTES as usize..]).to_vec();
    Ok((positions, state))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SmoothingConstraint, primitives};

    /// The resident final positions, read back as stored.
    fn resident_positions(run: &GpuResidentMeshSmoothing<'_>) -> Vec<[f32; 3]> {
        let device = &run.batch.device;
        let buffer = run.buffer();
        let readback = device.raw_device().create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: buffer.size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.raw_device().create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &readback, 0, buffer.size());
        let submission = device.raw_queue().submit([encoder.finish()]);
        pollster::block_on(map_after(device, readback.slice(..), submission)).unwrap();
        let bytes = readback.slice(..).get_mapped_range().unwrap();
        let values: &[[f32; 4]] = bytemuck::cast_slice(&bytes);
        values.iter().map(|v| [v[0], v[1], v[2]]).collect()
    }

    /// The encoded download is bit-exact against the resident positions,
    /// including partial chunks and blocks, zero widths (no passes) and
    /// sign changes (full-width differences).
    #[test]
    fn encoded_download_is_lossless() {
        let device = match pollster::block_on(GpuMeshDevice::request()) {
            Ok(device) => device,
            Err(GpuMeshAssetError::AdapterUnavailable) => return,
            Err(error) => panic!("unexpected GPU initialization failure: {error}"),
        };
        // 263 x 257 segments: chunks and blocks end mid-way.
        let mut mesh = primitives::deformed_sphere(1.0, 263, 257).unwrap();
        // Noise moves coordinates across zero and through exponents.
        let noisy: Vec<[f32; 3]> = mesh
            .vertices()
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let noise = ((i as u32).wrapping_mul(2_654_435_761) >> 8) as f32 / 16_777_216.0;
                [p[0] + 0.02 * (noise - 0.5), p[1], p[2] * (1.0 + noise)]
            })
            .collect();
        mesh = crate::Mesh::new(noisy, mesh.triangles().to_vec()).unwrap();
        let prepared = PreparedMeshSmoothing::new(&mesh);
        let mut gpu = device.prepare_mesh_smoothing(&prepared).unwrap();
        assert!(matches!(gpu.download, Download::Encoded(_)));
        for (iterations, method, boundary) in [
            (0, SmoothingMethod::Laplacian { relaxation: 0.5 }, SmoothingConstraint::Fixed),
            (1, SmoothingMethod::Laplacian { relaxation: 0.5 }, SmoothingConstraint::Free),
            (50, SmoothingMethod::Laplacian { relaxation: 0.9 }, SmoothingConstraint::Free),
            (
                7,
                SmoothingMethod::Taubin {
                    forward_relaxation: 0.6,
                    reverse_relaxation: -0.63,
                },
                SmoothingConstraint::FeatureTangent,
            ),
        ] {
            let options = MeshSmoothingOptions {
                iterations,
                method,
                boundary,
                ..Default::default()
            };
            let run = gpu.smooth_resident(options).unwrap();
            let expected = resident_positions(&run);
            let downloaded = pollster::block_on(run.download()).unwrap().positions;
            assert_eq!(downloaded.len(), expected.len());
            let widest = downloaded
                .iter()
                .zip(mesh.vertices())
                .flat_map(|(a, b)| (0..3).map(move |c| a[c].to_bits().wrapping_sub(b[c].to_bits())))
                .map(|difference| difference.rotate_left(1))
                .max()
                .unwrap();
            if iterations == 50 {
                assert!(widest >= 1 << 31, "full-width differences are covered");
            }
            for (vertex, (a, b)) in downloaded.iter().zip(&expected).enumerate() {
                assert_eq!(
                    a.map(f32::to_bits),
                    b.map(f32::to_bits),
                    "{iterations} iterations, vertex {vertex}"
                );
            }
            let cpu = prepared.smooth_positions(options).unwrap();
            let worst = cpu
                .iter()
                .zip(&downloaded)
                .map(|(a, b)| (glam::Vec3::from(*a) - glam::Vec3::from(*b)).length())
                .fold(0.0f32, f32::max);
            assert!(worst < 1.0e-4, "{iterations} iterations: worst {worst}");
        }
    }
}
