//! GPU scalar curvature (`gpu_curvature_field.wgsl`): the per-vertex
//! quantities of [`analyze_curvature`] (normal, dual area, angle sum,
//! cotangent mean-curvature normal, mean and signed mean curvature,
//! Gaussian or boundary defect density, principal estimates, curvedness,
//! shape index and feature) in f32 on the GPU. Indexed topology (incident
//! rows, edge classes, fans, provenance) comes from one CPU analysis at
//! preparation; positions may change afterwards
//! ([`GpuPreparedCurvature::update_positions`]) without redoing it.
//!
//! Angle defects use a double-f32 corner-product phase, so Gaussian
//! curvature keeps relative precision on fine meshes. Values agree with the
//! CPU's f64 within f32 rounding; principal estimates near umbilic vertices
//! carry the usual square-root sensitivity of the discriminant.
//!
//! Scale: the kernel squares areas (validity is (2A)^2 against longest^4),
//! which leaves f32 once edge lengths pass about 1e±9. The uploaded
//! positions are therefore divided by a power of two (1 while the largest
//! |coordinate| lies in [2^-8, 2^8), otherwise 2^⌊log2 max|coordinate|⌋),
//! and every output is scaled back by the same power before it is written,
//! both exactly. The kernel thus computes the same f32 numbers at every
//! scale, and the outputs agree with the CPU wherever they are normal f32
//! values: dual areas up to f32::MAX and curvature densities down to the
//! smallest normal f32, so edge lengths of roughly 1e-18 to 1e18. A value
//! outside that range is written as 0 or infinity, as any f32 output would be.
//!
//! Two host emits: [`GpuResidentCurvature::download`] rebuilds the CPU's
//! full `MeshCurvature` (64 bytes per vertex over the bus), and
//! [`GpuResidentCurvature::download_mean_gaussian`] returns only the signed
//! mean and Gaussian curvature (8 bytes per vertex, packed on the GPU by
//! `gpu_curvature_scalars.wgsl`), the same f32 values bit for bit.
use futures_channel::oneshot;
use wgpu::util::DeviceExt;

use crate::Mesh;
use crate::curvature::{
    CURVATURE_RELATIVE_AREA_SQUARED_LIMIT, CurvatureAreaWeighting, CurvatureOptions,
    CurvatureSummary, MeshCurvature, VertexCurvature, analyze_curvature,
    classify_curvature_feature, copy_curvature_provenance, gpu_curvature_topology,
    merge_curvature_summaries, summarize_curvature,
};
use crate::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};

type Result<T> = std::result::Result<T, GpuMeshAssetError>;

const FLOATS_PER_VERTEX: u64 = 16;
/// Words per vertex of the compact scalar emit (signed mean, Gaussian).
const SCALAR_WORDS_PER_VERTEX: u64 = 2;
/// Downloads move in pieces of up to this many vertices through a ring of
/// up to PIECE_RING readback buffers; each piece materializes while the
/// next ones transfer.
const PIECE_VERTICES: usize = 1 << 16;
const PIECE_RING: usize = 4;
/// From this many vertices the provenance copies in parallel.
const PARALLEL_COPY_VERTICES: usize = 1 << 13;
const FLAG_POSITIVE_AREA: u32 = 1;
const FLAG_USABLE_NORMAL: u32 = 2;
const FLAG_CLAMPED: u32 = 4;
const FLAG_MEAN: u32 = 8;
const FLAG_SIGNED: u32 = 16;
const FLAG_GAUSSIAN: u32 = 32;
const FLAG_BOUNDARY_DEFECT: u32 = 64;
const FLAG_PRINCIPAL: u32 = 128;

/// The power of two the positions are divided by on upload (see the module
/// documentation), with its exponent clamped to ±120 so it and its inverse
/// are normal f32 values.
pub(crate) fn length_unit(positions: &[[f32; 3]]) -> f32 {
    let largest = positions
        .iter()
        .flatten()
        .fold(0.0_f32, |largest, value| largest.max(value.abs()));
    if !(largest.is_finite() && largest >= f32::MIN_POSITIVE) {
        return 1.0;
    }
    let exponent = ((largest.to_bits() >> 23) & 0xff) as i32 - 127;
    if (-8..8).contains(&exponent) {
        1.0
    } else {
        2.0_f32.powi(exponent.clamp(-120, 120))
    }
}

/// The positions as uploaded (divided by `unit`, exact for a power of two
/// unless a coordinate falls below the normal f32 range relative to the
/// largest) and the kernel's parameters.
fn scaled_positions(positions: &[[f32; 3]], unit: f32) -> Vec<[f32; 4]> {
    let inverse = unit.recip();
    positions
        .iter()
        .map(|p| [p[0] * inverse, p[1] * inverse, p[2] * inverse, 0.0])
        .collect()
}

fn kernel_parameters(count: u32, options: CurvatureOptions, unit: f32) -> [u32; 8] {
    [
        count,
        u32::from(options.area_weighting == CurvatureAreaWeighting::Barycentric),
        (CURVATURE_RELATIVE_AREA_SQUARED_LIMIT as f32).to_bits(),
        0,
        unit.to_bits(),
        unit.recip().to_bits(),
        0,
        0,
    ]
}

fn invalid(message: impl Into<String>) -> GpuMeshAssetError {
    GpuMeshAssetError::Execution(message.into())
}

/// WebGPU's f32 normalization loses significant digits on folded fans. Refines
/// only ill-conditioned projections, leaving the classification and every
/// native pipeline unchanged.
#[cfg(target_arch = "wasm32")]
fn preview_shader() -> Option<&'static str> {
    static TEXT: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let build = || {
        let source = include_str!("shaders/gpu_curvature_field.wgsl");
        let projection = "signed_mean = dot(mean_normal, normal);";
        let (before, after) = source.split_once(projection)?;
        let refine = r#"
        if abs(signed_mean) * length(normal_sum) < 0.2 * mean_magnitude * angle_sum {
            let accurate = fan_normal(vertex, p);
            let sum = vec3<f32>(accurate.x.x, accurate.y.x, accurate.z.x);
            let norm = length(sum);
            if norm > 0.0 {
                normal = sum / norm;
                signed_mean = -(fan_dot(laplace, accurate).x / norm) / (4.0 * area);
            }
        }"#;
        let helpers = include_str!("shaders/gpu_curvature_fan.wgsl");
        Some(format!("{before}{projection}{refine}{after}\n{helpers}"))
    };
    TEXT.get_or_init(build).as_deref()
}

/// Prepared GPU curvature of one mesh topology.
pub struct GpuPreparedCurvature {
    device: GpuMeshDevice,
    options: CurvatureOptions,
    /// The CPU analysis whose topology, validity counts and provenance the
    /// GPU results reuse. `None` for a mesh that is only on the GPU.
    topology: Option<MeshCurvature>,
    count: u32,
    positions: wgpu::Buffer,
    params: wgpu::Buffer,
    output: wgpu::Buffer,
    /// Readback buffers of one piece each.
    readbacks: Vec<wgpu::Buffer>,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    dispatch: (u32, u32),
    /// Built by the first [`GpuResidentCurvature::download_mean_gaussian`].
    scalar_emit: Option<ScalarEmit>,
}

/// The compact emit's pack pass and buffers (two words per vertex).
struct ScalarEmit {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    packed: wgpu::Buffer,
    readback: wgpu::Buffer,
}

impl GpuMeshDevice {
    /// Prepares GPU curvature of `mesh` with `options` (one CPU topology
    /// analysis, then the mesh and incidence uploaded).
    pub fn prepare_curvature(
        &self,
        mesh: &Mesh,
        options: CurvatureOptions,
    ) -> Result<GpuPreparedCurvature> {
        self.prepare_curvature_impl::<false>(mesh, options)
    }

    /// Browser preview variant for deformed meshes whose signed projections
    /// need extra precision. The standard GPU API retains its original shader.
    #[cfg(target_arch = "wasm32")]
    #[doc(hidden)]
    pub fn prepare_preview_curvature(
        &self,
        mesh: &Mesh,
        options: CurvatureOptions,
    ) -> Result<GpuPreparedCurvature> {
        self.prepare_curvature_impl::<true>(mesh, options)
    }

    fn prepare_curvature_impl<const PREVIEW: bool>(
        &self,
        mesh: &Mesh,
        options: CurvatureOptions,
    ) -> Result<GpuPreparedCurvature> {
        self.check_device()?;
        let count =
            u32::try_from(mesh.vertex_count()).map_err(|_| GpuMeshAssetError::IndexCapacity)?;
        if count == 0 {
            return Err(invalid("GPU curvature needs at least one vertex"));
        }
        // Every buffer is bound whole, so each must fit one storage binding.
        // Checked before anything is created: an oversized binding would
        // poison the device and surface only at the first analysis.
        let limits = self.raw_limits();
        let fits = |resource: &'static str, bytes: u64| -> Result<()> {
            let limit = limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size);
            if bytes > limit {
                return Err(GpuMeshAssetError::DeviceLimit {
                    resource,
                    required: bytes,
                    limit,
                });
            }
            Ok(())
        };
        fits(
            "curvature output storage binding",
            u64::from(count) * FLOATS_PER_VERTEX * 4,
        )?;
        fits("curvature position storage binding", u64::from(count) * 16)?;
        fits(
            "curvature triangle storage binding",
            mesh.triangle_count().max(1) as u64 * 16,
        )?;
        let topology =
            analyze_curvature(mesh, options).map_err(|error| invalid(error.to_string()))?;
        let (offsets, incident, classes) = gpu_curvature_topology(&topology);
        fits(
            "curvature offset storage binding",
            std::mem::size_of_val(offsets.as_slice()) as u64,
        )?;
        fits(
            "curvature incident-triangle storage binding",
            std::mem::size_of_val(incident.as_slice()).max(4) as u64,
        )?;
        fits(
            "curvature class storage binding",
            std::mem::size_of_val(classes.as_slice()) as u64,
        )?;
        let device = self.raw_device();
        let storage = wgpu::BufferUsages::STORAGE;
        let init = |label, contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
        };
        let nonempty = |values: Vec<u32>| if values.is_empty() { vec![0] } else { values };
        let unit = length_unit(mesh.vertices());
        let packed = scaled_positions(mesh.vertices(), unit);
        let triangles: Vec<[u32; 4]> = mesh
            .triangles()
            .iter()
            .map(|t| [t[0], t[1], t[2], 0])
            .collect();
        let positions = init(
            "BoolCompute curvature positions",
            bytemuck::cast_slice(&packed),
            storage | wgpu::BufferUsages::COPY_DST,
        );
        let triangles = init(
            "BoolCompute curvature triangles",
            bytemuck::cast_slice(&if triangles.is_empty() {
                vec![[0; 4]]
            } else {
                triangles
            }),
            storage,
        );
        let offsets = init(
            "BoolCompute curvature offsets",
            bytemuck::cast_slice(&offsets),
            storage,
        );
        let incident = init(
            "BoolCompute curvature incident triangles",
            bytemuck::cast_slice(&nonempty(incident)),
            storage,
        );
        let classes = init(
            "BoolCompute curvature classes",
            bytemuck::cast_slice(&classes),
            storage,
        );
        let params = init(
            "BoolCompute curvature parameters",
            bytemuck::cast_slice(&kernel_parameters(count, options, unit)),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let mut prepared = self.curvature_of::<PREVIEW>(
            options,
            count,
            [positions, params],
            [&triangles, &offsets, &incident, &classes],
        )?;
        let pieces = (count as usize).div_ceil(PIECE_VERTICES);
        prepared.readbacks = (0..pieces.min(PIECE_RING))
            .map(|_| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("BoolCompute curvature readback"),
                    size: (count as usize).min(PIECE_VERTICES) as u64 * FLOATS_PER_VERTEX * 4,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                })
            })
            .collect();
        prepared.topology = Some(topology);
        Ok(prepared)
    }

    /// Curvature of a mesh that is only on the GPU. `positions` are divided by
    /// the [`length_unit`] of `largest`, their largest coordinate. `lists` are
    /// the triangles, where the row of each vertex starts, the rows, and the
    /// classes as [`gpu_curvature_topology`] gives them. The values can only be
    /// used in their buffer, because the CPU knows no topology.
    pub(crate) fn prepare_curvature_of(
        &self,
        options: CurvatureOptions,
        count: u32,
        positions: wgpu::Buffer,
        largest: f32,
        lists: [&wgpu::Buffer; 4],
    ) -> Result<GpuPreparedCurvature> {
        self.check_device()?;
        let size = u64::from(count) * FLOATS_PER_VERTEX * 4;
        let limits = self.raw_limits();
        let limit = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if size > limit {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "curvature output storage binding",
                required: size,
                limit,
            });
        }
        let unit = length_unit(&[[largest; 3]]);
        let params = self
            .raw_device()
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("BoolCompute curvature parameters"),
                contents: bytemuck::cast_slice(&kernel_parameters(count, options, unit)),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        self.curvature_of::<false>(options, count, [positions, params], lists)
    }

    fn curvature_of<const PREVIEW: bool>(
        &self,
        options: CurvatureOptions,
        count: u32,
        [positions, params]: [wgpu::Buffer; 2],
        [triangles, offsets, incident, classes]: [&wgpu::Buffer; 4],
    ) -> Result<GpuPreparedCurvature> {
        let device = self.raw_device();
        let size = u64::from(count) * FLOATS_PER_VERTEX * 4;
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute resident curvature"),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let shader = include_str!("shaders/gpu_curvature_field.wgsl");
        #[cfg(target_arch = "wasm32")]
        let shader = if PREVIEW {
            preview_shader().ok_or_else(|| invalid("missing curvature projection"))?
        } else {
            shader
        };
        let pipeline = self.kernel(shader, "curvature_field", &[]);
        let buffers = [
            &params, &positions, triangles, offsets, incident, classes, &output,
        ];
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BoolCompute GPU curvature bind group"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let groups = (count as usize).div_ceil(256);
        let max = self.raw_limits().max_compute_workgroups_per_dimension as usize;
        let x = groups.min(max);
        let y = groups.div_ceil(x);
        if y > max {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "curvature dispatch dimensions",
                required: y as u64,
                limit: max as u64,
            });
        }
        Ok(GpuPreparedCurvature {
            device: self.clone(),
            options,
            topology: None,
            count,
            positions,
            params,
            output,
            readbacks: Vec::new(),
            pipeline,
            bind_group,
            dispatch: (x as u32, y as u32),
            scalar_emit: None,
        })
    }
}

impl GpuPreparedCurvature {
    /// Replaces the vertex positions (same topology).
    pub fn update_positions(&mut self, positions: &[[f32; 3]]) -> Result<()> {
        self.device.check_device()?;
        if positions.len() != self.count as usize {
            return Err(invalid("one position per prepared vertex is required"));
        }
        let unit = length_unit(positions);
        let packed = scaled_positions(positions, unit);
        let queue = self.device.raw_queue();
        queue.write_buffer(&self.positions, 0, bytemuck::cast_slice(&packed));
        queue.write_buffer(
            &self.params,
            0,
            bytemuck::cast_slice(&kernel_parameters(self.count, self.options, unit)),
        );
        Ok(())
    }

    /// Analyzes the current positions; results stay resident (`buffer()`)
    /// until downloaded.
    pub fn analyze_resident(&mut self) -> Result<GpuResidentCurvature<'_>> {
        self.device.check_device()?;
        let mut encoder =
            self.device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU curvature"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU curvature"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(self.dispatch.0, self.dispatch.1, 1);
        }
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentCurvature {
            batch: self,
            submission,
        })
    }

    /// The pack pass of the compact emit, built on first use so that
    /// preparation and the other lanes pay nothing for it.
    fn ensure_scalar_emit(&mut self) {
        if self.scalar_emit.is_some() {
            return;
        }
        let device = self.device.raw_device();
        let size = u64::from(self.count) * SCALAR_WORDS_PER_VERTEX * 4;
        let packed = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute packed curvature scalars"),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute curvature scalar readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU curvature scalar pack shader"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("shaders/gpu_curvature_scalars.wgsl").into(),
            ),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("BoolCompute GPU curvature scalar pack pipeline"),
            layout: None,
            module: &shader,
            entry_point: Some("pack_scalars"),
            compilation_options: Default::default(),
            cache: None,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BoolCompute GPU curvature scalar pack bind group"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.output.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: packed.as_entire_binding(),
                },
            ],
        });
        self.scalar_emit = Some(ScalarEmit {
            pipeline,
            bind_group,
            packed,
            readback,
        });
    }
}

/// Submitted curvature results.
pub struct GpuResidentCurvature<'a> {
    batch: &'a mut GpuPreparedCurvature,
    submission: wgpu::SubmissionIndex,
}

impl GpuResidentCurvature<'_> {
    /// Four vec4 per vertex: (normal, dual area), (angle sum, mean-curvature
    /// normal), (signed mean, defect density, k_min, k_max), (mean
    /// magnitude, flag bits, contributing and degenerate counts), the
    /// floats as f32 bits and the last three as u32 words.
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.batch.output
    }

    /// Waits until the resident values in [`Self::buffer`] are complete,
    /// without reading them back.
    pub async fn wait(self) -> Result<()> {
        let device = &self.batch.device;
        #[cfg(not(target_arch = "wasm32"))]
        device.finish_polled(self.submission).await?;
        #[cfg(target_arch = "wasm32")]
        {
            let _ = self.submission;
            let (sender, receiver) = oneshot::channel();
            device.raw_queue().on_submitted_work_done(move || {
                let _ = sender.send(());
            });
            receiver
                .await
                .map_err(|_| invalid("curvature work-done callback dropped"))?;
        }
        device.check_device()
    }

    /// The analysis as the CPU's [`MeshCurvature`] (provenance and topology
    /// counts from the preparation, every value from the GPU). The values
    /// download in pieces; each piece materializes while the next ones
    /// transfer, and the provenance is copied while the first ones do.
    pub async fn download(self) -> Result<MeshCurvature> {
        let batch = self.batch;
        let _ = self.submission;
        let device = &batch.device;
        device.check_device()?;
        let Some(topology) = &batch.topology else {
            return Err(invalid("this curvature stays on the GPU"));
        };
        let count = batch.count as usize;
        let pieces: Vec<_> = (0..count)
            .step_by(PIECE_VERTICES)
            .map(|first| first..(first + PIECE_VERTICES).min(count))
            .collect();
        let ring = batch.readbacks.len();
        let vertex_bytes = FLOATS_PER_VERTEX * 4;
        let submit_piece = |piece: &std::ops::Range<usize>, readback: &wgpu::Buffer| {
            let mut encoder = device
                .raw_device()
                .create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(
                &batch.output,
                piece.start as u64 * vertex_bytes,
                readback,
                0,
                piece.len() as u64 * vertex_bytes,
            );
            device.raw_queue().submit([encoder.finish()])
        };
        let mut submissions = std::collections::VecDeque::new();
        for (piece, readback) in pieces.iter().zip(&batch.readbacks) {
            submissions.push_back(submit_piece(piece, readback));
        }
        // Large provenance arrays copy in parallel while the pieces transfer.
        let provenance = if count >= PARALLEL_COPY_VERTICES {
            copy_curvature_provenance(&topology.provenance)
        } else {
            topology.provenance.clone()
        };
        let mut vertices = Vec::new();
        vertices
            .try_reserve_exact(count)
            .map_err(|_| GpuMeshAssetError::Allocation {
                resource: "curvature vertices",
            })?;
        let threshold = if batch.options.flat_curvature_threshold.is_finite() {
            batch.options.flat_curvature_threshold.max(0.0)
        } else {
            0.0
        };
        let mut summary = CurvatureSummary::default();
        for (index, piece) in pieces.iter().enumerate() {
            let readback = &batch.readbacks[index % ring];
            {
                let slice = readback.slice(..piece.len() as u64 * vertex_bytes);
                let _unmap = Unmap(readback);
                let submission = submissions.pop_front().expect("the piece was submitted");
                map_after(device, slice, submission).await?;
                let bytes = slice
                    .get_mapped_range()
                    .map_err(|error| invalid(error.to_string()))?;
                let values: &[[f32; 16]] = bytemuck::cast_slice(&bytes);
                let cpu = &topology.vertices[piece.clone()];
                let first = vertices.len();
                #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
                {
                    use rayon::prelude::*;
                    vertices.par_extend(
                        cpu.par_iter()
                            .zip(values.par_iter())
                            .map(|(cpu, v)| vertex_from_gpu(cpu, v, threshold)),
                    );
                    let piece_summary = vertices[first..]
                        .par_chunks(1 << 12)
                        .map(summarize_curvature)
                        .reduce(CurvatureSummary::default, merge_curvature_summaries);
                    summary = merge_curvature_summaries(summary, piece_summary);
                }
                #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
                {
                    vertices.extend(
                        cpu.iter()
                            .zip(values)
                            .map(|(cpu, v)| vertex_from_gpu(cpu, v, threshold)),
                    );
                    summary =
                        merge_curvature_summaries(summary, summarize_curvature(&vertices[first..]));
                }
            }
            if let Some(next) = pieces.get(index + ring) {
                submissions.push_back(submit_piece(next, readback));
            }
        }
        device.check_device()?;
        debug_assert_eq!(summary, summarize_curvature(&vertices));
        Ok(MeshCurvature {
            vertices,
            provenance,
            summary,
        })
    }

    /// `[signed mean curvature, Gaussian curvature]` of every vertex: the
    /// f32 values behind [`Self::download`]'s `signed_mean_curvature` and
    /// `gaussian_curvature`, bit for bit. A value that is `None` there
    /// (boundary, non-manifold or degenerate vertices; the boundary defect
    /// density is not Gaussian curvature) is NaN here.
    ///
    /// A pack pass on the GPU reduces the transfer from 64 to 8 bytes per
    /// vertex, and the host builds no `MeshCurvature`: the emit for callers
    /// that need the two scalar fields rather than the full analysis.
    pub async fn download_mean_gaussian(self) -> Result<Vec<[f32; 2]>> {
        let batch = self.batch;
        let _ = self.submission;
        batch.device.check_device()?;
        batch.ensure_scalar_emit();
        let device = &batch.device;
        let emit = batch
            .scalar_emit
            .as_ref()
            .expect("the scalar emit was just built");
        let mut encoder =
            device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU curvature scalar emit"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU curvature scalar pack"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&emit.pipeline);
            pass.set_bind_group(0, &emit.bind_group, &[]);
            pass.dispatch_workgroups(batch.dispatch.0, batch.dispatch.1, 1);
        }
        encoder.copy_buffer_to_buffer(&emit.packed, 0, &emit.readback, 0, emit.packed.size());
        let submission = device.raw_queue().submit([encoder.finish()]);
        // The output is allocated and its pages faulted in while the pass
        // runs and the copy crosses the bus; the mapped words then land in
        // resident memory.
        let mut values = Vec::new();
        values
            .try_reserve_exact(batch.count as usize)
            .map_err(|_| GpuMeshAssetError::Allocation {
                resource: "curvature scalars",
            })?;
        values.resize(batch.count as usize, [0.0f32; 2]);
        let slice = emit.readback.slice(..);
        let _unmap = Unmap(&emit.readback);
        map_after(device, slice, submission).await?;
        let bytes = slice
            .get_mapped_range()
            .map_err(|error| invalid(error.to_string()))?;
        values.copy_from_slice(bytemuck::cast_slice(&bytes));
        drop(bytes);
        device.check_device()?;
        Ok(values)
    }
}

/// Unmaps a buffer when the mapping's scope ends, however it ends.
struct Unmap<'a>(&'a wgpu::Buffer);

impl Drop for Unmap<'_> {
    fn drop(&mut self) {
        self.0.unmap();
    }
}

/// Maps `slice` for reading once `submission` completes.
async fn map_after(
    device: &GpuMeshDevice,
    slice: wgpu::BufferSlice<'_>,
    submission: wgpu::SubmissionIndex,
) -> Result<()> {
    let (sender, receiver) = oneshot::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    #[cfg(not(target_arch = "wasm32"))]
    let mapped = {
        // The spin ends as soon as this mapping is ready, though later
        // submissions may keep the queue busy.
        let mut receiver = receiver;
        let mut early = None;
        device.finish_polled_until(submission, || {
            if let Ok(Some(result)) = receiver.try_recv() {
                early = Some(result);
            }
            early.is_some()
        }).await?;
        match early {
            Some(result) => result,
            None => receiver
                .await
                .map_err(|_| invalid("curvature map callback dropped"))?,
        }
    };
    #[cfg(target_arch = "wasm32")]
    let mapped = {
        let _ = (device, submission);
        receiver
            .await
            .map_err(|_| invalid("curvature map callback dropped"))?
    };
    mapped.map_err(|error| invalid(error.to_string()))
}

fn vertex_from_gpu(cpu: &VertexCurvature, v: &[f32; 16], threshold: f64) -> VertexCurvature {
    let f = |index: usize| f64::from(v[index]);
    let flags = v[13].to_bits();
    let has = |flag: u32| flags & flag != 0;
    let mut validity = cpu.validity;
    validity.positive_dual_area = has(FLAG_POSITIVE_AREA);
    validity.usable_normal = has(FLAG_USABLE_NORMAL);
    validity.principal_discriminant_clamped = has(FLAG_CLAMPED);
    validity.contributing_triangles = v[14].to_bits() as usize;
    validity.degenerate_triangles = v[15].to_bits() as usize;
    let principal = has(FLAG_PRINCIPAL).then(|| [f(10), f(11)]);
    let curvedness =
        principal.map(|[minimum, maximum]| ((minimum * minimum + maximum * maximum) * 0.5).sqrt());
    let shape_index = principal
        .zip(curvedness)
        .and_then(|([minimum, maximum], curvedness)| {
            (curvedness > 0.0)
                .then(|| std::f64::consts::FRAC_2_PI * (maximum + minimum).atan2(maximum - minimum))
        });
    VertexCurvature {
        source_vertex: cpu.source_vertex,
        normal: [f(0), f(1), f(2)],
        dual_area: f(3),
        incident_angle_sum: f(4),
        cotangent_laplace_vector: [f(5), f(6), f(7)],
        mean_curvature_magnitude: has(FLAG_MEAN).then(|| f(12)),
        signed_mean_curvature: has(FLAG_SIGNED).then(|| f(8)),
        gaussian_curvature: has(FLAG_GAUSSIAN).then(|| f(9)),
        boundary_geodesic_defect_density: has(FLAG_BOUNDARY_DEFECT).then(|| f(9)),
        principal_curvatures: principal,
        curvedness,
        shape_index,
        feature: principal.map_or(Default::default(), |principal| {
            classify_curvature_feature(principal, threshold)
        }),
        validity,
    }
}
