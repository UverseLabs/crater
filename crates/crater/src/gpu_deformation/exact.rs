use super::{GpuDeformationError, read};
use crate::deformation::{
    DeformationConstraints, DeformationError, GpuDeformationSystem, MeshDeformationResult,
    PreparedMeshDeformation,
};
use crate::gpu_asset::{GpuMeshAssetError, GpuMeshAssetResult, GpuMeshDevice};
use std::sync::Arc;
use wgpu::util::DeviceExt;

const MAX_ROWS: usize = 2047;
const STATE_BYTES: u64 = 48;
const ENTRIES: [&str; 8] = [
    "exact_matrix",
    "exact_denominator_rows",
    "exact_alpha",
    "exact_update",
    "exact_norm_rows",
    "exact_beta",
    "exact_direction",
    "exact_validate_output",
];

/// Reusable pipelines for the serial-binary64 definition of small harmonic solves.
pub struct GpuSmallHarmonicSolver {
    device: GpuMeshDevice,
    layout: wgpu::BindGroupLayout,
    pipelines: Vec<wgpu::ComputePipeline>,
    #[cfg(target_arch = "wasm32")]
    iterations_per_submit: u32,
}

/// Fenced binary64 displacements, in the public report's solved-free order.
pub struct GpuSmallHarmonicResult {
    device: GpuMeshDevice,
    prepared: Arc<PreparedMeshDeformation>,
    system: GpuDeformationSystem,
    buffer: wgpu::Buffer,
    rows: usize,
    completed: u32,
    converged: bool,
    residual: f64,
}

fn bits(v: f64) -> [u32; 2] {
    let b = v.to_bits();
    [(b >> 32) as u32, b as u32]
}

fn number(v: [u32; 2]) -> f64 {
    f64::from_bits((u64::from(v[0]) << 32) | u64::from(v[1]))
}

macro_rules! small_harmonic_shader {
    ($extra:expr) => {
        concat!(
            include_str!("../shaders/gpu_softf64.wgsl"),
            "\n",
            include_str!("../shaders/gpu_harmonic_fma.wgsl"),
            "\n",
            include_str!("../shaders/gpu_harmonic_small.wgsl"),
            $extra
        )
    };
}

impl GpuMeshDevice {
    /// Compile exact binary64 CG kernels for at most 2047 active free vertices.
    pub async fn small_harmonic_solver(&self) -> GpuMeshAssetResult<GpuSmallHarmonicSolver> {
        self.compile_small_harmonic(ENTRIES, small_harmonic_shader!(""), 8)
            .await
    }

    /// Site-only schedule. All products, ordered sums and stop tests use binary64.
    #[cfg(target_arch = "wasm32")]
    #[doc(hidden)]
    pub async fn preview_small_harmonic_solver(&self) -> GpuMeshAssetResult<GpuSmallHarmonicSolver> {
        let mut kernels = ENTRIES;
        kernels[2] = "preview_alpha";
        kernels[5] = "preview_beta";
        kernels[7] = "preview_validate";
        self.compile_small_harmonic(
            kernels,
            small_harmonic_shader!(concat!("\n", include_str!("../shaders/gpu_harmonic_preview.wgsl"))),
            32,
        )
        .await
    }

    async fn compile_small_harmonic(
        &self,
        kernels: [&'static str; 8],
        source: &'static str,
        _iterations_per_submit: u32,
    ) -> GpuMeshAssetResult<GpuSmallHarmonicSolver> {
        self.check_device()?;
        let device = self.raw_device();
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("exact small harmonic solve"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let entries = std::array::from_fn::<_, 7, _>(|i| wgpu::BindGroupLayoutEntry {
            binding: i as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: if i == 0 {
                    wgpu::BufferBindingType::Uniform
                } else {
                    wgpu::BufferBindingType::Storage { read_only: i > 2 }
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("small harmonic buffers"),
            entries: &entries,
        });
        let pipelines_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("small harmonic pipelines"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipelines = kernels
            .into_iter()
            .map(|entry| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pipelines_layout),
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .collect();
        let oom = memory.pop().await;
        let bad = validation.pop().await;
        if let Some(e) = oom.or(bad) {
            return Err(GpuMeshAssetError::Execution(e.to_string()));
        }
        self.check_device()?;
        Ok(GpuSmallHarmonicSolver {
            device: self.clone(),
            layout,
            pipelines,
            #[cfg(target_arch = "wasm32")]
            iterations_per_submit: _iterations_per_submit,
        })
    }
}

impl GpuSmallHarmonicSolver {
    /// Solve on the device and retain three exact binary64 displacement components
    /// per active free vertex. Larger active systems return `None`.
    pub async fn try_deform(
        &self,
        prepared: Arc<PreparedMeshDeformation>,
        constraints: DeformationConstraints<'_>,
    ) -> Result<Option<GpuSmallHarmonicResult>, GpuDeformationError> {
        let Some(system) = prepared.small_gpu_system(constraints, MAX_ROWS)? else {
            return Ok(None);
        };
        let rows = system.diagonal.len();
        self.device.check_device()?;
        let device = self.device.raw_device();
        let queue = self.device.raw_queue();
        let limits = device.limits();
        let bound = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size.into());
        let rows64 = rows as u64;
        let storage = (18 * 8 * rows64).max(8);
        let required = storage.max((system.weights.len() as u64 * 8).max(8));
        if required > bound {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "small harmonic solve",
                required,
                limit: bound,
            }
            .into());
        }
        let zero = rows == 0 || system.initial_residual <= system.tolerance;
        let mut direction = Vec::with_capacity(3 * rows);
        let mut rz = 0.0;
        if !zero {
            for (&r, &diag) in system.right_hand_side.iter().zip(&system.diagonal) {
                let inv = 1.0 / diag;
                let z = r.map(|v| v * inv);
                rz += r[0].mul_add(z[0], r[1].mul_add(z[1], r[2] * z[2]));
                direction.extend(z.map(bits));
            }
            if !rz.is_finite() || rz <= 0.0 {
                return Err(DeformationError::SolverBreakdown.into());
            }
        }
        let workgroups = (rows as u32 * 3).div_ceil(64);
        if workgroups > limits.max_compute_workgroups_per_dimension {
            return Err(GpuMeshAssetError::IndexCapacity.into());
        }
        let stage = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let vectors = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("small harmonic vectors, x first"),
            size: storage,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let create = |label, contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: if contents.is_empty() {
                    &[0; 8]
                } else {
                    contents
                },
                usage,
            })
        };
        let sf = wgpu::BufferUsages::STORAGE;
        let mut h = [0u32; 12];
        h[..2].copy_from_slice(&bits(rz));
        h[6..8].copy_from_slice(&bits(system.initial_residual));
        h[8..10].copy_from_slice(&bits(system.tolerance));
        h[11] = u32::from(zero);
        let state = create(
            "small harmonic state",
            bytemuck::cast_slice(&h),
            sf | wgpu::BufferUsages::COPY_SRC,
        );
        let uniform_weights = system.weights.iter().all(|w| *w == 1.0);
        let dims = create(
            "small harmonic dimensions",
            bytemuck::cast_slice(&[
                rows as u32,
                u32::from(uniform_weights),
                prepared.maximum_iterations(),
                0,
            ]),
            wgpu::BufferUsages::UNIFORM,
        );
        let offsets = create(
            "small harmonic row starts",
            bytemuck::cast_slice(&system.row_offsets),
            sf,
        );
        let columns = create(
            "small harmonic indices",
            bytemuck::cast_slice(&system.columns),
            sf,
        );
        let weights: Vec<_> = system.weights.iter().copied().map(bits).collect();
        let weights = create("small harmonic weights", bytemuck::cast_slice(&weights), sf);
        let diagonal: Vec<_> = system
            .diagonal
            .iter()
            .copied()
            .chain(system.diagonal.iter().map(|d| 1.0 / d))
            .chain(
                system
                    .active_vertices()
                    .iter()
                    .flat_map(|&i| prepared.source_mesh().vertices()[i as usize].map(f64::from)),
            )
            .map(bits)
            .collect();
        let diagonal = create(
            "small harmonic diagonal and reciprocal",
            bytemuck::cast_slice(&diagonal),
            sf,
        );
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("small harmonic control readback"),
            size: STATE_BYTES,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        if !zero {
            let rhs: Vec<_> = system
                .right_hand_side
                .iter()
                .flatten()
                .copied()
                .map(bits)
                .collect();
            queue.write_buffer(&vectors, 24 * rows64, bytemuck::cast_slice(&rhs));
            queue.write_buffer(&vectors, 48 * rows64, bytemuck::cast_slice(&direction));
        }
        let bufs = [
            &dims, &state, &vectors, &offsets, &columns, &weights, &diagonal,
        ];
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("small harmonic solve"),
            layout: &self.layout,
            entries: &std::array::from_fn::<_, 7, _>(|i| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: bufs[i].as_entire_binding(),
            }),
        });
        if stage.pop().await.is_some() {
            return Err(GpuMeshAssetError::Allocation {
                resource: "small harmonic solve",
            }
            .into());
        }
        let mut issued = 0;
        let maximum = prepared.maximum_iterations();
        #[cfg(target_arch = "wasm32")]
        let batch_limit = self.iterations_per_submit;
        #[cfg(not(target_arch = "wasm32"))]
        let batch_limit = 8;
        loop {
            let mut encoder = device.create_command_encoder(&Default::default());
            let batch = if zero {
                0
            } else {
                (maximum - issued).min(batch_limit)
            };
            if batch > 0 {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_bind_group(0, &group, &[]);
                for _ in 0..batch {
                    for (i, pipeline) in self.pipelines[..7].iter().enumerate() {
                        let groups = match i {
                            2 | 5 => 1,
                            1 | 4 => (rows as u32).div_ceil(64),
                            _ => workgroups,
                        };
                        pass.set_pipeline(pipeline);
                        pass.dispatch_workgroups(groups, 1, 1);
                    }
                }
            }
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_bind_group(0, &group, &[]);
                pass.set_pipeline(&self.pipelines[7]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            issued += batch;
            encoder.copy_buffer_to_buffer(&state, 0, &readback, 0, STATE_BYTES);
            let submission = queue.submit([encoder.finish()]);
            let bytes = read(&self.device, &readback, STATE_BYTES, submission).await?;
            let words: [u32; 12] = bytemuck::pod_read_unaligned(&bytes);
            let status = words[11];
            if status == 4 {
                return Err(DeformationError::OutputCoordinateOverflow {
                    vertex: system.active_vertices()[words[10] as usize],
                }
                .into());
            }
            if status == 3 {
                return Err(DeformationError::SolverBreakdown.into());
            }
            if status == 1 || status == 2 {
                return Ok(Some(GpuSmallHarmonicResult {
                    device: self.device.clone(),
                    prepared,
                    system,
                    buffer: vectors,
                    rows,
                    completed: words[10],
                    converged: status == 1,
                    residual: number([words[6], words[7]]),
                }));
            }
            if status != 0 || issued >= maximum {
                return Err(GpuMeshAssetError::Execution(
                    "invalid small harmonic solve status".into(),
                )
                .into());
            }
        }
    }
}

impl GpuSmallHarmonicResult {
    /// Displacements begin at byte zero. Each row holds x, y, z as high/low
    /// binary64 word pairs. Only the first `displacement_bytes()` are output.
    pub fn displacement_buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }
    pub fn device(&self) -> &wgpu::Device {
        self.device.raw_device()
    }
    /// Queue for submitting work that consumes this result's displacement buffer.
    pub fn queue(&self) -> &wgpu::Queue {
        self.device.raw_queue()
    }
    pub fn displacement_bytes(&self) -> u64 {
        24 * self.rows as u64
    }
    /// Original vertex IDs in displacement-buffer row order.
    pub fn solved_free_vertices(&self) -> &[u32] {
        self.system.active_vertices()
    }
    pub fn completed_iterations(&self) -> u32 {
        self.completed
    }
    pub fn converged(&self) -> bool {
        self.converged
    }
    pub fn final_residual_norm(&self) -> f64 {
        self.residual
    }
    pub async fn download(self) -> Result<MeshDeformationResult, GpuDeformationError> {
        let size = self.displacement_bytes();
        let mut result = Vec::with_capacity(self.rows);
        if size > 0 {
            let device = self.device.raw_device();
            let scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("small harmonic displacements"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(&self.buffer, 0, &staging, 0, size);
            let submission = self.device.raw_queue().submit([encoder.finish()]);
            if scope.pop().await.is_some() {
                return Err(GpuMeshAssetError::Allocation {
                    resource: "small harmonic displacement download",
                }
                .into());
            }
            let bytes = read(&self.device, &staging, size, submission).await?;
            for row in bytes.chunks_exact(24) {
                let words: [[u32; 2]; 3] = bytemuck::pod_read_unaligned(row);
                result.push(words.map(number));
            }
        }
        Ok(self.prepared.gpu_finish(
            self.system,
            result,
            self.completed,
            self.converged,
            self.residual,
        )?)
    }
}
