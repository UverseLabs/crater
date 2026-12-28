//! GPU solve for [`PreparedMeshDeformation::deform`]: the Jacobi-
//! preconditioned conjugate gradient of the constrained harmonic system in
//! double-f32 (`gpu_deformation.wgsl`), which reaches the CPU's f64 residual
//! tolerance. The CPU builds the system (selection, diagonal, right-hand
//! side) and assembles the same [`MeshDeformationResult`]; the iterations
//! run on the GPU, several per submission, stopping once converged.
//!
//! Rounding differs from the CPU's serial f64 sums, so the completed
//! iteration count can differ slightly; displacements agree within the
//! solve tolerance and f32 output rounding.
mod exact;
pub use exact::{GpuSmallHarmonicResult, GpuSmallHarmonicSolver};

use futures_channel::oneshot;

use crate::deformation::{
    DeformationConstraints, DeformationError, GpuDeformationSystem, MeshDeformationResult,
    PreparedMeshDeformation,
};
use crate::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};

/// Iterations of the first submission; the run state is read between
/// submissions, and later ones are sized from the residual's decay.
const ITERATIONS_PER_SUBMISSION: u32 = 128;
/// Most iterations of one later submission (bounds the no-op dispatches
/// after an early convergence).
const MAXIMUM_ITERATIONS_PER_SUBMISSION: u32 = 512;
const STATE_BYTES: u64 = 64;
/// Up to this many row workgroups, an iteration is three dispatches
/// (`update_fused`, `direction_fused` reduce partials redundantly).
const FUSED_MAXIMUM_GROUPS: usize = 2048;
/// Below this many free vertices the CPU solve is faster than a GPU round
/// trip; the result is the same either way.
const GPU_MINIMUM_UNKNOWNS: usize = 2048;

/// Errors of a GPU deformation.
#[derive(Debug)]
pub enum GpuDeformationError {
    Gpu(GpuMeshAssetError),
    Deformation(DeformationError),
}

impl std::fmt::Display for GpuDeformationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Gpu(error) => write!(f, "{error}"),
            Self::Deformation(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for GpuDeformationError {}

impl From<GpuMeshAssetError> for GpuDeformationError {
    fn from(error: GpuMeshAssetError) -> Self {
        Self::Gpu(error)
    }
}

impl From<DeformationError> for GpuDeformationError {
    fn from(error: DeformationError) -> Self {
        Self::Deformation(error)
    }
}

/// Compiled conjugate-gradient pipelines for one device.
pub struct GpuDeformationSolver {
    device: GpuMeshDevice,
    // spmv_dot, alpha_step, update, beta_step, direction, update_fused,
    // direction_fused.
    pipelines: [wgpu::ComputePipeline; 7],
    /// Buffers and bind groups of the last solve, reused while the system
    /// fits (allocation dominated medium solves).
    workspace: Option<Workspace>,
}

/// Solve buffers for up to `rows` free vertices, `entries` off-diagonal
/// entries and `groups` row workgroups, with their bind groups.
struct Workspace {
    rows: usize,
    entries: usize,
    groups: usize,
    params: wgpu::Buffer,
    state: wgpu::Buffer,
    offsets: wgpu::Buffer,
    columns: wgpu::Buffer,
    weights: wgpu::Buffer,
    diagonal: wgpu::Buffer,
    x: wgpu::Buffer,
    r: wgpu::Buffer,
    p: wgpu::Buffer,
    readback: wgpu::Buffer,
    bind_groups: Vec<wgpu::BindGroup>,
}

impl Workspace {
    fn new(
        device: &wgpu::Device,
        pipelines: &[wgpu::ComputePipeline; 7],
        rows: usize,
        entries: usize,
        groups: usize,
    ) -> Self {
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let buffer = |label, size: usize, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        let vectors = 2 * rows * 16;
        let params = buffer(
            "BoolCompute deformation parameters",
            32,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let state = buffer(
            "BoolCompute deformation state",
            STATE_BYTES as usize,
            storage | wgpu::BufferUsages::COPY_SRC,
        );
        let offsets = buffer("BoolCompute deformation offsets", 4 * (rows + 1), storage);
        let columns = buffer("BoolCompute deformation columns", 4 * entries, storage);
        let weights = buffer("BoolCompute deformation weights", 8 * entries, storage);
        let diagonal = buffer("BoolCompute deformation diagonal", 8 * rows, storage);
        let x = buffer(
            "BoolCompute deformation solution",
            vectors,
            storage | wgpu::BufferUsages::COPY_SRC,
        );
        let r = buffer("BoolCompute deformation residual", vectors, storage);
        let p = buffer("BoolCompute deformation direction", vectors, storage);
        let ap = buffer("BoolCompute deformation product", vectors, storage);
        let partials = buffer("BoolCompute deformation partials", 16 * groups, storage);
        let update_partials = buffer(
            "BoolCompute deformation update partials",
            16 * groups,
            storage,
        );
        let readback = buffer(
            "BoolCompute deformation readback",
            STATE_BYTES as usize + vectors,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let buffers = [
            &params,
            &state,
            &offsets,
            &columns,
            &weights,
            &diagonal,
            &x,
            &r,
            &p,
            &ap,
            &partials,
            &update_partials,
        ];
        let bind_groups = pipelines
            .iter()
            .zip(BINDINGS)
            .map(|(pipeline, bindings)| {
                let entries: Vec<_> = bindings
                    .iter()
                    .map(|&binding| wgpu::BindGroupEntry {
                        binding,
                        resource: buffers[binding as usize].as_entire_binding(),
                    })
                    .collect();
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("BoolCompute GPU deformation bind group"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &entries,
                })
            })
            .collect();
        Self {
            rows,
            entries,
            groups,
            params,
            state,
            offsets,
            columns,
            weights,
            diagonal,
            x,
            r,
            p,
            readback,
            bind_groups,
        }
    }

    /// Whether a system fits without holding far more than it needs.
    fn fits(&self, rows: usize, entries: usize, groups: usize) -> bool {
        let fits = |capacity: usize, needed: usize| capacity >= needed && capacity / 4 <= needed;
        fits(self.rows, rows) && fits(self.entries, entries) && fits(self.groups, groups)
    }
}

/// Bindings each pipeline uses (auto layouts include only those).
const BINDINGS: [&[u32]; 7] = [
    &[0, 1, 2, 3, 4, 5, 8, 9, 10],
    &[0, 1, 10],
    &[0, 1, 5, 6, 7, 8, 9, 10],
    &[0, 1, 10],
    &[0, 1, 5, 7, 8],
    &[0, 1, 5, 6, 7, 8, 9, 10, 11],
    &[0, 1, 5, 7, 8, 11],
];

fn df(value: f64) -> [f32; 2] {
    let hi = value as f32;
    [hi, (value - f64::from(hi)) as f32]
}

impl GpuMeshDevice {
    pub fn prepare_deformation_solver(&self) -> Result<GpuDeformationSolver, GpuMeshAssetError> {
        self.check_device()?;
        let device = self.raw_device();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU deformation shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gpu_deformation.wgsl").into()),
        });
        let pipelines = [
            "spmv_dot",
            "alpha_step",
            "update",
            "beta_step",
            "direction",
            "update_fused",
            "direction_fused",
        ]
        .map(|entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("BoolCompute GPU deformation pipeline"),
                layout: None,
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        Ok(GpuDeformationSolver {
            device: self.clone(),
            pipelines,
            workspace: None,
        })
    }
}

impl PreparedMeshDeformation {
    /// [`Self::deform`] with the conjugate-gradient iterations on the GPU.
    pub async fn deform_gpu(
        &self,
        constraints: DeformationConstraints<'_>,
        solver: &mut GpuDeformationSolver,
    ) -> Result<MeshDeformationResult, GpuDeformationError> {
        self.solve_gpu(constraints, solver, true)
            .await?
            .download()
            .await
    }

    /// The GPU solve with its solution kept on the GPU: it returns once the
    /// run converged or stopped (the run state is read between submissions),
    /// without downloading the displacements; [`GpuResidentDeformation::download`]
    /// emits the same result as [`Self::deform_gpu`]. Systems below the GPU
    /// threshold (2048 free vertices) or without work are solved on the CPU
    /// and have no resident buffer.
    pub async fn deform_resident<'a>(
        &'a self,
        constraints: DeformationConstraints<'_>,
        solver: &'a mut GpuDeformationSolver,
    ) -> Result<GpuResidentDeformation<'a>, GpuDeformationError> {
        self.solve_gpu(constraints, solver, false).await
    }

    /// The solve; `fetch`: also copy the solution with the state of the
    /// submission expected to end the run (saves a round trip).
    async fn solve_gpu<'a>(
        &'a self,
        constraints: DeformationConstraints<'_>,
        solver: &'a mut GpuDeformationSolver,
        fetch: bool,
    ) -> Result<GpuResidentDeformation<'a>, GpuDeformationError> {
        let system = self.gpu_system(constraints)?;
        if system.diagonal.len() < GPU_MINIMUM_UNKNOWNS {
            return Ok(GpuResidentDeformation::ready(self, solver, self.deform(constraints)?));
        }
        let count = system.diagonal.len();
        if count == 0 || system.initial_residual <= system.tolerance {
            let initial = system.initial_residual;
            let result = self.gpu_finish(system, vec![[0.0; 3]; count], 0, true, initial)?;
            return Ok(GpuResidentDeformation::ready(self, solver, result));
        }
        let device = solver.device.raw_device();
        // z = r / diag and r . z in f64, then everything as double-f32.
        let vector = |values: &[[f64; 3]]| -> Vec<[f32; 4]> {
            values
                .iter()
                .flat_map(|v| {
                    let [x, y, z] = v.map(df);
                    [[x[0], y[0], z[0], 0.0], [x[1], y[1], z[1], 0.0]]
                })
                .collect()
        };
        let preconditioned: Vec<[f64; 3]> = system
            .right_hand_side
            .iter()
            .zip(&system.diagonal)
            .map(|(r, &d)| r.map(|value| value / d))
            .collect();
        let rz: f64 = system
            .right_hand_side
            .iter()
            .zip(&preconditioned)
            .map(|(r, z)| r[0] * z[0] + r[1] * z[1] + r[2] * z[2])
            .sum();
        if !rz.is_finite() || rz <= 0.0 {
            return Err(DeformationError::SolverBreakdown.into());
        }
        let groups_total = count.div_ceil(256);
        let max = solver
            .device
            .raw_limits()
            .max_compute_workgroups_per_dimension as usize;
        let gx = groups_total.min(max);
        let gy = groups_total.div_ceil(gx);
        if gy > max {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "deformation dispatch dimensions",
                required: gy as u64,
                limit: max as u64,
            }
            .into());
        }
        let entries = system.columns.len().max(1);
        // The workspace is taken for the solve and returned only after its
        // readbacks completed: an error or a dropped future may leave the
        // readback buffer mapped or with a pending map, so the next solve
        // then allocates a fresh one. Old buffers are released before new
        // ones are allocated.
        let reused = solver
            .workspace
            .take()
            .filter(|workspace| workspace.fits(count, entries, gx * gy));
        let workspace = match reused {
            Some(workspace) => workspace,
            None => Workspace::new(device, &solver.pipelines, count, entries, gx * gy),
        };
        let queue = solver.device.raw_queue();
        let write = |buffer: &wgpu::Buffer, contents: &[u8]| {
            if !contents.is_empty() {
                queue.write_buffer(buffer, 0, contents);
            }
        };
        let weights: Vec<[f32; 2]> = system.weights.iter().map(|&w| df(w)).collect();
        let diagonal: Vec<[f32; 2]> = system.diagonal.iter().map(|&d| df(d)).collect();
        write(&workspace.offsets, bytemuck::cast_slice(&system.row_offsets));
        write(&workspace.columns, bytemuck::cast_slice(&system.columns));
        write(&workspace.weights, bytemuck::cast_slice(&weights));
        write(&workspace.diagonal, bytemuck::cast_slice(&diagonal));
        write(&workspace.r, bytemuck::cast_slice(&vector(&system.right_hand_side)));
        write(&workspace.p, bytemuck::cast_slice(&vector(&preconditioned)));
        let tolerance_squared = df(system.tolerance * system.tolerance);
        let mut params = [0u32; 8];
        params[0] = count as u32;
        params[1] = (gx * gy) as u32;
        params[4] = tolerance_squared[0].to_bits();
        params[5] = tolerance_squared[1].to_bits();
        write(&workspace.params, bytemuck::cast_slice(&params));
        let mut state = [0u32; (STATE_BYTES / 4) as usize];
        let [rz_hi, rz_lo] = df(rz);
        state[0] = rz_hi.to_bits();
        state[1] = rz_lo.to_bits();
        write(&workspace.state, bytemuck::cast_slice(&state));
        let vectors = (2 * count) as u64 * 16;
        let readback_size = STATE_BYTES + vectors;
        let (x, state, readback) = (&workspace.x, &workspace.state, &workspace.readback);
        let groups = &workspace.bind_groups;
        let fused = gx * gy <= FUSED_MAXIMUM_GROUPS;
        // Stages of one iteration: (pipeline, one workgroup?).
        let stages: &[(usize, bool)] = if fused {
            &[(0, false), (5, false), (6, false)]
        } else {
            &[(0, false), (1, true), (2, false), (3, true), (4, false)]
        };
        let maximum = self.maximum_iterations();
        let initial_rr = system.initial_residual * system.initial_residual;
        let tolerance_rr = system.tolerance * system.tolerance;
        let mut encoded = 0u32;
        // Iterations the run is expected to still need (None: unknown).
        let mut expected: Option<u32> = None;
        loop {
            let chunk = match expected {
                // The prediction with some headroom, so the run usually
                // ends within this submission.
                Some(needed) => (needed + needed / 8 + 4).clamp(8, MAXIMUM_ITERATIONS_PER_SUBMISSION),
                None => ITERATIONS_PER_SUBMISSION,
            }
            .min(maximum - encoded);
            encoded += chunk;
            // Expected to end here: fetch the solution with the state.
            let likely_last = expected.is_some_and(|needed| needed <= chunk);
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute GPU deformation"),
            });
            if encoded == chunk {
                encoder.clear_buffer(x, 0, Some(vectors));
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("BoolCompute GPU deformation"),
                    timestamp_writes: None,
                });
                for _ in 0..chunk {
                    for &(stage, single) in stages {
                        pass.set_pipeline(&solver.pipelines[stage]);
                        pass.set_bind_group(0, &groups[stage], &[]);
                        if single {
                            pass.dispatch_workgroups(1, 1, 1);
                        } else {
                            pass.dispatch_workgroups(gx as u32, gy as u32, 1);
                        }
                    }
                }
            }
            let last = encoded == maximum;
            let with_solution = fetch && (last || likely_last);
            let size = if with_solution { readback_size } else { STATE_BYTES };
            encoder.copy_buffer_to_buffer(state, 0, readback, 0, STATE_BYTES);
            if with_solution {
                encoder.copy_buffer_to_buffer(
                    x,
                    0,
                    readback,
                    STATE_BYTES,
                    readback_size - STATE_BYTES,
                );
            }
            let submission = queue.submit([encoder.finish()]);
            let bytes = read(&solver.device, readback, size, submission).await?;
            let words: &[u32] = bytemuck::cast_slice(&bytes[..STATE_BYTES as usize]);
            let (done, error) = (words[10] != 0, words[11] != 0);
            if error {
                // The readback completed and is unmapped.
                solver.workspace = Some(workspace);
                return Err(DeformationError::SolverBreakdown.into());
            }
            if !last && !done {
                expected = remaining_iterations(
                    initial_rr,
                    tolerance_rr,
                    words[12],
                    f64::from(f32::from_bits(words[8])) + f64::from(f32::from_bits(words[9])),
                );
                continue;
            }
            let words: &[u32] = bytemuck::cast_slice(&bytes[..STATE_BYTES as usize]);
            let float = |index: usize| f64::from(f32::from_bits(words[index]));
            let rr = float(8) + float(9);
            let solved = Solved {
                system,
                iterations: words[12],
                converged: words[13] != 0,
                final_residual: rr.max(0.0).sqrt(),
                solution: with_solution.then(|| bytes[STATE_BYTES as usize..].to_vec()),
                readback_size,
            };
            return Ok(GpuResidentDeformation {
                prepared: self,
                solver,
                workspace: Some(workspace),
                outcome: Outcome::Solved(solved),
            });
        }
    }
}

/// The result of a solve before its download.
enum Outcome {
    /// Solved on the CPU (small or trivial systems).
    Ready(MeshDeformationResult),
    Solved(Solved),
}

struct Solved {
    system: GpuDeformationSystem,
    iterations: u32,
    converged: bool,
    final_residual: f64,
    /// The solution when it was fetched with the last state.
    solution: Option<Vec<u8>>,
    readback_size: u64,
}

/// A finished deformation solve whose displacements are still on the GPU
/// (see [`PreparedMeshDeformation::deform_resident`]).
pub struct GpuResidentDeformation<'a> {
    prepared: &'a PreparedMeshDeformation,
    solver: &'a mut GpuDeformationSolver,
    /// The solve's workspace, returned to the solver after the download.
    workspace: Option<Workspace>,
    outcome: Outcome,
}

impl<'a> GpuResidentDeformation<'a> {
    fn ready(
        prepared: &'a PreparedMeshDeformation,
        solver: &'a mut GpuDeformationSolver,
        result: MeshDeformationResult,
    ) -> Self {
        Self {
            prepared,
            solver,
            workspace: None,
            outcome: Outcome::Ready(result),
        }
    }

    /// The solved displacements on the GPU, one row per active free vertex
    /// in solve order, each as double-f32 (x, y, z): `[hi.xyz, 0]` then
    /// `[lo.xyz, 0]` (32 bytes); None for a solve that ran on the CPU.
    pub fn displacement_buffer(&self) -> Option<&wgpu::Buffer> {
        match (&self.outcome, &self.workspace) {
            (Outcome::Solved(_), Some(workspace)) => Some(&workspace.x),
            _ => None,
        }
    }

    /// Vertex IDs and iteration count for the browser renderer's displacement buffer.
    #[cfg(target_arch = "wasm32")]
    #[doc(hidden)]
    pub fn preview_rows(&self) -> Option<(&[u32], u32)> {
        match &self.outcome {
            Outcome::Solved(solved) => Some((solved.system.active_vertices(), solved.iterations)),
            Outcome::Ready(_) => None,
        }
    }

    /// Whether the solve converged (as in the report).
    pub fn converged(&self) -> bool {
        match &self.outcome {
            Outcome::Ready(result) => result.report.converged,
            Outcome::Solved(solved) => solved.converged,
        }
    }

    /// Downloads the displacements and assembles the result on the host:
    /// the same result as [`PreparedMeshDeformation::deform_gpu`].
    pub async fn download(mut self) -> Result<MeshDeformationResult, GpuDeformationError> {
        let solved = match self.outcome {
            Outcome::Ready(result) => return Ok(result),
            Outcome::Solved(solved) => solved,
        };
        let workspace = self.workspace.take().expect("a GPU solve has its workspace");
        let bytes = match solved.solution {
            Some(bytes) => bytes,
            None => {
                let device = self.solver.device.raw_device();
                let mut encoder = device.create_command_encoder(&Default::default());
                encoder.copy_buffer_to_buffer(
                    &workspace.x,
                    0,
                    &workspace.readback,
                    0,
                    solved.readback_size - STATE_BYTES,
                );
                let submission = self.solver.device.raw_queue().submit([encoder.finish()]);
                read(
                    &self.solver.device,
                    &workspace.readback,
                    solved.readback_size - STATE_BYTES,
                    submission,
                )
                .await?
            }
        };
        // The readbacks completed: the workspace can serve the next solve.
        self.solver.workspace = Some(workspace);
        let values: &[[f32; 4]] = bytemuck::cast_slice(&bytes);
        let displacements = values
            .chunks_exact(2)
            .map(|pair| {
                let [hi, lo] = [pair[0], pair[1]];
                [
                    f64::from(hi[0]) + f64::from(lo[0]),
                    f64::from(hi[1]) + f64::from(lo[1]),
                    f64::from(hi[2]) + f64::from(lo[2]),
                ]
            })
            .collect();
        Ok(self.prepared.gpu_finish(
            solved.system,
            displacements,
            solved.iterations,
            solved.converged,
            solved.final_residual,
        )?)
    }
}

/// Iterations still needed after `completed` ones reduced |r|^2 from
/// `initial` to `current`, extrapolating the average decay rate; None when
/// the run shows no decay to extrapolate.
fn remaining_iterations(initial: f64, tolerance: f64, completed: u32, current: f64) -> Option<u32> {
    if completed == 0 || !(current > 0.0 && current < initial && tolerance > 0.0) {
        return None;
    }
    let rate = (current / initial).ln() / f64::from(completed);
    let needed = ((tolerance / current).ln() / rate).ceil();
    (needed.is_finite() && rate < 0.0).then(|| needed.clamp(1.0, f64::from(u32::MAX / 2)) as u32)
}

async fn read(
    device: &GpuMeshDevice,
    buffer: &wgpu::Buffer,
    size: u64,
    submission: wgpu::SubmissionIndex,
) -> Result<Vec<u8>, GpuMeshAssetError> {
    let slice = buffer.slice(..size);
    let (sender, receiver) = oneshot::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    let pending = crate::gpu_pending_map::PendingMap::new(&buffer);
    #[cfg(not(target_arch = "wasm32"))]
    device.finish_polled(submission).await?;
    #[cfg(target_arch = "wasm32")]
    let _ = submission;
    let mapped = receiver
        .await
        .map_err(|_| GpuMeshAssetError::Execution("deformation map callback dropped".into()))?;
    pending.settled();
    if let Err(error) = mapped {
        buffer.unmap();
        return Err(GpuMeshAssetError::Execution(error.to_string()));
    }
    let bytes = slice
        .get_mapped_range()
        .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?
        .to_vec();
    buffer.unmap();
    device.check_device()?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use crate::deformation::{
        DeformationConstraints, DeformationHandle, MeshDeformationOptions, PreparedMeshDeformation,
    };
    use crate::gpu_asset::GpuMeshDevice;

    /// A solve whose readback fails (here: a device error) must not leave
    /// its mapped or pending readback buffer in the solver for reuse.
    #[test]
    fn failed_solve_releases_the_workspace() {
        let Ok(device) = pollster::block_on(GpuMeshDevice::request()) else {
            eprintln!("skipped because no WebGPU adapter is available");
            return;
        };
        let mut solver = device.prepare_deformation_solver().unwrap();
        let sphere = crate::primitives::deformed_sphere(1.0, 96, 64).unwrap();
        let handles: Vec<DeformationHandle> = sphere
            .vertices()
            .iter()
            .enumerate()
            .filter(|(_, p)| p[1].abs() > 0.8)
            .map(|(index, &[x, y, z])| DeformationHandle {
                vertex: index as u32,
                target: [x + if y > 0.0 { 0.2 } else { 0.0 }, y, z],
            })
            .collect();
        let prepared =
            PreparedMeshDeformation::new(&sphere, MeshDeformationOptions::default()).unwrap();
        let constraints = DeformationConstraints {
            handles: &handles,
            free_vertices: None,
        };
        pollster::block_on(prepared.deform_gpu(constraints, &mut solver)).unwrap();
        assert!(solver.workspace.is_some(), "a successful solve keeps its workspace");
        device.inject_device_error_for_test("injected for the test");
        assert!(pollster::block_on(prepared.deform_gpu(constraints, &mut solver)).is_err());
        assert!(
            solver.workspace.is_none(),
            "a failed solve must not keep its readback buffer"
        );
    }
}
