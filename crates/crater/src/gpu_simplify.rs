//! Deterministic GPU seeding and bounded GPU-resident greedy simplification.
//!
//! [`GpuPreparedSimplifier`] runs data-parallel seeding on the GPU (`gpu_simplify.wgsl`, in
//! exact software binary64 from `gpu_softf64.wgsl`): every vertex's summed
//! source-plane quadric (incident triangles in ascending order, the CPU
//! loop's summation order) and every undirected edge's initial queue
//! priority (`queue_priority` with edge-constrained placement). The
//! downloaded priorities, 8 bytes per edge, replace the CPU's initial edge
//! scoring; the sequential collapse loop, its local updates, the output and
//! the complete report stay the unchanged CPU code, so results are equal to
//! `simplify_mesh` in every bit. [`GpuPreparedSimplifier::simplify`] submits
//! the seeding before the CPU builds its incidence and topology, so the GPU
//! work and readback overlap that CPU setup.
//!
//! The seeding is used only where it is exact: edge-constrained placement
//! (the default) without the `experimental-simplify-midpoint` feature.
//! Other options run the CPU scoring. The sequential collapse loop dominates
//! simplification time (see `benchmarks/reports/GPU_SIMPLIFY_SCREEN.md`), which bounds
//! the possible GPU gain.
//!
//! [`GpuMeshDevice::prepare_resident_simplifier`] provides a separate small-mesh
//! operation. Its versioned candidate ordering, collapse decisions, vertex
//! positions, index stream and collapse records are computed on the device.
//! Its retained result exposes packed render and full report buffers after a completion fence.
//! [`GpuResidentSimplifiedMesh::download`] decodes the completed geometry, maps,
//! interpolation weights and numerical reductions into owned Rust structs.
use futures_channel::oneshot;
use thiserror::Error;

use crate::gpu_asset::{GpuMeshAsset, GpuMeshAssetError, GpuMeshDevice, GpuMeshGenerations};
use crate::simplify::simplify_mesh_with_initial_costs;
use crate::{Mesh, MeshSimplifyOptions, MeshSimplifyResult};

const WORKGROUP: u64 = 64;
const QUADRIC_BYTES: u64 = 80;
const COST_BYTES: u64 = 8;

#[derive(Debug, Error)]
pub enum GpuSimplifyError {
    /// The CPU contract's own error, for the same input and options.
    #[error(transparent)]
    Simplify(#[from] crate::Error),
    #[error(transparent)]
    Gpu(#[from] GpuMeshAssetError),
    #[error("the mesh does not match the GPU asset's positions and triangles")]
    MeshMismatch,
    #[error("the GPU asset changed after the simplifier was prepared")]
    StaleAsset,
}

pub type GpuSimplifyResult<T> = Result<T, GpuSimplifyError>;

/// Downloaded GPU seeding: the initial priority of every asset edge (in
/// `GpuMeshAsset::incidence().edges()` order; NaN where the CPU scores the
/// edge itself, i.e. collapsed self-edges).
#[derive(Clone, Debug, PartialEq)]
pub struct GpuSimplifySeed {
    edges: std::sync::Arc<[[u32; 2]]>,
    costs: Vec<f64>,
}

impl GpuSimplifySeed {
    pub fn edges(&self) -> &[[u32; 2]] {
        &self.edges
    }

    pub fn costs(&self) -> &[f64] {
        &self.costs
    }

    /// The costs aligned with the simplifier's sorted, self-edge-free edge
    /// list, or `None` if the edge sets differ.
    fn aligned(&self, edges: &[(u32, u32)]) -> Option<Vec<f64>> {
        let mut aligned = Vec::with_capacity(edges.len());
        let mut wanted = edges.iter();
        for (&[low, high], &cost) in self.edges.iter().zip(&self.costs) {
            if low == high {
                continue;
            }
            if wanted.next() != Some(&(low, high)) {
                return None;
            }
            aligned.push(cost);
        }
        (wanted.next().is_none()).then_some(aligned)
    }
}

/// Runs `simplify_mesh(mesh, options)` with the downloaded GPU seeding.
/// Edge-constrained greedy simplification requires a seed prepared from the
/// same vertex positions and ordered triangles. Reusing the source mesh or
/// its clone satisfies this requirement. Other strategies and placements
/// compute their own priorities.
pub fn simplify_mesh_seeded(
    mesh: &Mesh,
    options: MeshSimplifyOptions,
    seed: &GpuSimplifySeed,
) -> crate::Result<MeshSimplifyResult> {
    simplify_mesh_with_initial_costs(mesh, options, &mut |edges| Ok(seed.aligned(edges)))
}

// The register programs run by `gpu_simplify.wgsl`'s one-site interpreter.
// Opcodes, fixed registers and the uniform layout mirror the shader.
const OP_ADD: u32 = 0;
const OP_SUB: u32 = 1;
const OP_MUL: u32 = 2;
const OP_DIV: u32 = 3;
const OP_SQRT: u32 = 4;
const OP_NEG: u32 = 5;
const OP_MAX: u32 = 6;
const OP_CLAMP01: u32 = 7;
const OP_ROUND32: u32 = 8;
const OP_MAX0: u32 = 9;
const REGISTERS: u32 = 96;
const PROGRAM_CAPACITY: usize = 256;
const R_HALF: u32 = 1;
const R_TWO: u32 = 3;
const R_THREE: u32 = 4;
const R_FOUR: u32 = 5;
const R_PA: u32 = 6;
const R_SORTED: u32 = 15;
const R_ACC: u32 = 24;
const R_VERTEX_FREE: u32 = 34;
const R_QLOW: u32 = 6;
const R_QHIGH: u32 = 16;
const R_START: u32 = 26;
const R_END: u32 = 29;
const R_EDGE_FREE: u32 = 32;

type V3 = [u32; 3];

/// A straight-line program over f64 registers: every value is the CPU's
/// expression evaluated in the CPU's order.
struct Assembler {
    code: Vec<u32>,
    next: u32,
}

impl Assembler {
    fn new(first_free: u32) -> Self {
        Self {
            code: Vec::new(),
            next: first_free,
        }
    }

    fn register(&mut self) -> u32 {
        let register = self.next;
        assert!(register < REGISTERS, "simplification program register overflow");
        self.next += 1;
        register
    }

    fn emit_into(&mut self, dst: u32, op: u32, a: u32, b: u32) -> u32 {
        self.code.push(op | dst << 8 | a << 16 | b << 24);
        dst
    }

    fn emit(&mut self, op: u32, a: u32, b: u32) -> u32 {
        let dst = self.register();
        self.emit_into(dst, op, a, b)
    }

    fn sub3(&mut self, a: V3, b: V3) -> V3 {
        [0, 1, 2].map(|axis| self.emit(OP_SUB, a[axis], b[axis]))
    }

    fn div3(&mut self, a: V3, s: u32) -> V3 {
        [0, 1, 2].map(|axis| self.emit(OP_DIV, a[axis], s))
    }

    /// glam `dot`: (x*x' + y*y') + z*z'.
    fn dot(&mut self, a: V3, b: V3) -> u32 {
        let sum = self.emit(OP_MUL, a[0], b[0]);
        let term = self.emit(OP_MUL, a[1], b[1]);
        self.emit_into(sum, OP_ADD, sum, term);
        self.emit_into(term, OP_MUL, a[2], b[2]);
        self.emit_into(sum, OP_ADD, sum, term)
    }

    /// glam `cross`.
    fn cross(&mut self, a: V3, b: V3) -> V3 {
        let term = self.register();
        let component = |s: &mut Self, p: (u32, u32), q: (u32, u32)| {
            let value = s.emit(OP_MUL, p.0, p.1);
            s.emit_into(term, OP_MUL, q.0, q.1);
            s.emit_into(value, OP_SUB, value, term)
        };
        [
            component(self, (a[1], b[2]), (b[1], a[2])),
            component(self, (a[2], b[0]), (b[2], a[0])),
            component(self, (a[0], b[1]), (b[0], a[1])),
        ]
    }

    /// `Quadric::evaluate`: ten terms summed left to right, then max(0).
    fn evaluate(&mut self, q: u32, p: V3) -> u32 {
        let [x, y, z] = p;
        let sum = self.emit(OP_MUL, q, x);
        self.emit_into(sum, OP_MUL, sum, x);
        let term = self.register();
        // (coefficient, doubled, factors): doubled terms are ((2*c)*f)*g,
        // the others (c*f)*g.
        let terms: [(u32, bool, &[u32]); 9] = [
            (1, true, &[x, y]),
            (2, true, &[x, z]),
            (3, true, &[x]),
            (4, false, &[y, y]),
            (5, true, &[y, z]),
            (6, true, &[y]),
            (7, false, &[z, z]),
            (8, true, &[z]),
            (9, false, &[]),
        ];
        for (coefficient, doubled, factors) in terms {
            if factors.is_empty() {
                self.emit_into(sum, OP_ADD, sum, q + coefficient);
                continue;
            }
            let rest = if doubled {
                self.emit_into(term, OP_MUL, R_TWO, q + coefficient);
                factors
            } else {
                self.emit_into(term, OP_MUL, q + coefficient, factors[0]);
                &factors[1..]
            };
            for &factor in rest {
                self.emit_into(term, OP_MUL, term, factor);
            }
            self.emit_into(sum, OP_ADD, sum, term);
        }
        self.emit(OP_MAX0, sum, sum)
    }

    /// `round_to_mesh_position`: three consecutive registers.
    fn round3(&mut self, p: V3) -> V3 {
        p.map(|axis| self.emit(OP_ROUND32, axis, axis))
    }
}

/// The uniform block: 16 header words, then the program.
fn uniform_words(header: [u32; 16], program: &[u32]) -> Vec<u32> {
    assert!(program.len() <= PROGRAM_CAPACITY, "simplification program too long");
    let mut words = header.to_vec();
    words.extend_from_slice(program);
    words.resize(16 + PROGRAM_CAPACITY, 0);
    words
}

/// Per incident triangle: `triangle_is_degenerate` (part one; the shader
/// checks its longest squared edge and normalized cross length), then the
/// plane quadric added to the accumulators (part two). Returns the program,
/// the part boundary and the two result registers.
fn vertex_program() -> (Vec<u32>, [u32; 3]) {
    let mut asm = Assembler::new(R_VERTEX_FREE);
    let point = |base: u32| [base, base + 1, base + 2];
    let (a, b, c) = (point(R_SORTED), point(R_SORTED + 3), point(R_SORTED + 6));
    let ab = asm.sub3(b, a);
    let ac = asm.sub3(c, a);
    let bc = asm.sub3(c, b);
    let ab2 = asm.dot(ab, ab);
    let ac2 = asm.dot(ac, ac);
    let bc2 = asm.dot(bc, bc);
    let longest = asm.emit(OP_MAX, ab2, ac2);
    asm.emit_into(longest, OP_MAX, longest, bc2);
    let scale = asm.emit(OP_SQRT, longest, longest);
    let abn = asm.div3(ab, scale);
    let acn = asm.div3(ac, scale);
    let normalized = asm.cross(abn, acn);
    let normalized_length = asm.dot(normalized, normalized);
    let first_end = asm.code.len() as u32;
    // Part two reuses part one's temporaries (checked before it runs).
    asm.next = R_VERTEX_FREE;
    let (pa, pb, pc) = (point(R_PA), point(R_PA + 3), point(R_PA + 6));
    let e1 = asm.sub3(pb, pa);
    let e2 = asm.sub3(pc, pa);
    let cross = asm.cross(e1, e2);
    let length_squared = asm.dot(cross, cross);
    let twice_area = asm.emit(OP_SQRT, length_squared, length_squared);
    let normal = asm.div3(cross, twice_area);
    let offset = asm.dot(normal, pa);
    let d = asm.emit(OP_NEG, offset, offset);
    let weight = asm.emit(OP_MUL, twice_area, R_HALF);
    let [x, y, z] = normal;
    let term = asm.register();
    let products = [
        (x, x),
        (x, y),
        (x, z),
        (x, d),
        (y, y),
        (y, z),
        (y, d),
        (z, z),
        (z, d),
        (d, d),
    ];
    for (k, (left, right)) in products.into_iter().enumerate() {
        let accumulator = R_ACC + k as u32;
        asm.emit_into(term, OP_MUL, left, right);
        asm.emit_into(term, OP_MUL, term, weight);
        asm.emit_into(accumulator, OP_ADD, accumulator, term);
    }
    (asm.code, [first_end, longest, normalized_length])
}

/// `queue_priority` with edge-constrained placement: part one sums the
/// endpoint quadrics and scores the start; part two scores the end, the
/// midpoint and the rounded midpoint and forms the derivative denominator;
/// part three scores the rounded derivative-zero point. Returns the program,
/// the two part boundaries, the result registers a..f (start, end, rounded
/// midpoint, denominator, derivative point, summed constant term) and the
/// first registers of the rounded midpoint and derivative point.
fn edge_program() -> (Vec<u32>, [u32; 10]) {
    let mut asm = Assembler::new(R_EDGE_FREE);
    let q = asm.next;
    for k in 0..10 {
        asm.emit(OP_ADD, R_QLOW + k, R_QHIGH + k);
    }
    let start = [R_START, R_START + 1, R_START + 2];
    let end = [R_END, R_END + 1, R_END + 2];
    let q_start = asm.evaluate(q, start);
    let first_end = asm.code.len() as u32;
    let q_end = asm.evaluate(q, end);
    let mid = [0, 1, 2].map(|axis| {
        let sum = asm.emit(OP_ADD, start[axis], end[axis]);
        asm.emit_into(sum, OP_MUL, sum, R_HALF)
    });
    let q_mid = asm.evaluate(q, mid);
    let rounded_mid = asm.round3(mid);
    let q_rounded_mid = asm.evaluate(q, rounded_mid);
    let sum = asm.emit(OP_ADD, q_start, q_end);
    let twice_mid = asm.emit(OP_MUL, R_TWO, q_mid);
    asm.emit_into(sum, OP_SUB, sum, twice_mid);
    let denominator = asm.emit(OP_MUL, R_FOUR, sum);
    let second_end = asm.code.len() as u32;
    let numerator = asm.emit(OP_MUL, R_THREE, q_start);
    asm.emit_into(numerator, OP_ADD, numerator, q_end);
    let four_mid = asm.emit(OP_MUL, R_FOUR, q_mid);
    asm.emit_into(numerator, OP_SUB, numerator, four_mid);
    let t = asm.emit(OP_DIV, numerator, denominator);
    asm.emit_into(t, OP_CLAMP01, t, t);
    let direction = asm.sub3(end, start);
    let point = [0, 1, 2].map(|axis| {
        let step = asm.emit(OP_MUL, t, direction[axis]);
        asm.emit_into(step, OP_ADD, start[axis], step)
    });
    let rounded = asm.round3(point);
    let q_point = asm.evaluate(q, rounded);
    (
        asm.code,
        [
            first_end,
            second_end,
            q_start,
            q_end,
            q_rounded_mid,
            denominator,
            q_point,
            q + 9,
            rounded_mid[0],
            rounded[0],
        ],
    )
}

struct Step {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    dispatch: (u32, u32),
}

/// A mesh's uploaded GPU seeding passes and buffers for repeated
/// simplification runs.
pub struct GpuPreparedSimplifier {
    device: GpuMeshDevice,
    mesh: Mesh,
    asset_generations: GpuMeshGenerations,
    asset_id: usize,
    edges: std::sync::Arc<[[u32; 2]]>,
    steps: [Step; 2],
    quadrics: wgpu::Buffer,
    costs: wgpu::Buffer,
    readback: wgpu::Buffer,
}

fn dispatch(
    limits: &wgpu::Limits,
    threads: u64,
) -> Result<(u32, u32, u32), GpuMeshAssetError> {
    let groups = threads.div_ceil(WORKGROUP).max(1);
    let max = u64::from(limits.max_compute_workgroups_per_dimension);
    let x = groups.min(max);
    let y = groups.div_ceil(x);
    if y > max {
        return Err(GpuMeshAssetError::DeviceLimit {
            resource: "simplification seeding dispatch",
            required: y,
            limit: max,
        });
    }
    Ok((x as u32, y as u32, (x * WORKGROUP) as u32))
}

impl GpuMeshDevice {
    /// Prepares GPU-seeded simplification of `mesh`, whose positions and
    /// triangles `asset` holds (checked here).
    pub fn prepare_simplifier(
        &self,
        asset: &GpuMeshAsset,
        mesh: &Mesh,
    ) -> GpuSimplifyResult<GpuPreparedSimplifier> {
        self.check_device()?;
        if !self.owns_asset(asset) {
            return Err(GpuMeshAssetError::Execution(
                "the asset belongs to another GPU device".into(),
            )
            .into());
        }
        if asset.positions() != mesh.vertices() || asset.triangles() != mesh.triangles() {
            return Err(GpuSimplifyError::MeshMismatch);
        }
        let raw = self.raw_device();
        let limits = self.raw_limits();
        let vertex_count = asset.vertex_count() as u64;
        let edges: std::sync::Arc<[[u32; 2]]> = asset
            .incidence()
            .edges()
            .iter()
            .map(|edge| edge.vertices)
            .collect();
        let edge_count = edges.len() as u64;
        let max_binding = u64::from(limits.max_storage_buffer_binding_size);
        let max_buffer = limits.max_buffer_size;
        for (resource, required) in [
            ("simplification vertex quadrics", vertex_count * QUADRIC_BYTES),
            ("simplification edge costs", edge_count * COST_BYTES),
        ] {
            if required > max_binding.min(max_buffer) {
                return Err(GpuMeshAssetError::DeviceLimit {
                    resource,
                    required,
                    limit: max_binding.min(max_buffer),
                }
                .into());
            }
        }
        let module = raw.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU simplification seeding"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("shaders/gpu_softf64.wgsl"),
                    include_str!("shaders/gpu_simplify.wgsl")
                )
                .into(),
            ),
        });
        let storage = |label, size: u64, usage| {
            raw.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage,
                mapped_at_creation: false,
            })
        };
        let quadrics = storage(
            "BoolCompute simplification vertex quadrics",
            vertex_count * QUADRIC_BYTES,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let costs = storage(
            "BoolCompute simplification edge costs",
            edge_count * COST_BYTES,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let readback = storage(
            "BoolCompute simplification cost readback",
            edge_count * COST_BYTES,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        let vertex_dispatch = dispatch(limits, vertex_count)?;
        let edge_dispatch = dispatch(limits, edge_count)?;
        let params = |label, words: Vec<u32>| {
            let buffer = storage(
                label,
                words.len() as u64 * 4,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            );
            self.raw_queue()
                .write_buffer(&buffer, 0, bytemuck::cast_slice(&words));
            buffer
        };
        let counts = [vertex_count as u32, edge_count as u32];
        let (program, [first_end, longest, normalized]) = vertex_program();
        let vertex_params = params(
            "BoolCompute simplification quadric params",
            uniform_words(
                [
                    counts[0],
                    counts[1],
                    vertex_dispatch.2,
                    first_end,
                    0,
                    program.len() as u32,
                    longest,
                    normalized,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
                &program,
            ),
        );
        let (program, [first_end, second_end, a, b, c, d, e, f, point_c, point_e]) =
            edge_program();
        let edge_params = params(
            "BoolCompute simplification cost params",
            uniform_words(
                [
                    counts[0],
                    counts[1],
                    edge_dispatch.2,
                    first_end,
                    second_end,
                    program.len() as u32,
                    a,
                    b,
                    c,
                    d,
                    e,
                    f,
                    point_c,
                    point_e,
                    0,
                    0,
                ],
                &program,
            ),
        );
        let step = |entry: &str,
                    bindings: &[(u32, &wgpu::Buffer)],
                    (x, y, _): (u32, u32, u32)| {
            let pipeline = raw.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            });
            let entries: Vec<_> = bindings
                .iter()
                .map(|&(binding, buffer)| wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            let bind_group = raw.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(entry),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            Step {
                pipeline,
                bind_group,
                dispatch: (x, y),
            }
        };
        let steps = [
            step(
                "vertex_quadrics",
                &[
                    (0, &vertex_params),
                    (1, asset.position_buffer()),
                    (2, asset.triangle_buffer()),
                    (3, asset.vertex_incident_offset_buffer()),
                    (4, asset.vertex_incident_triangle_buffer()),
                    (5, &quadrics),
                ],
                vertex_dispatch,
            ),
            step(
                "edge_costs",
                &[
                    (0, &edge_params),
                    (1, asset.position_buffer()),
                    (6, asset.edge_buffer()),
                    (7, &quadrics),
                    (8, &costs),
                ],
                edge_dispatch,
            ),
        ];
        self.check_device()?;
        Ok(GpuPreparedSimplifier {
            device: self.clone(),
            mesh: mesh.clone(),
            asset_generations: asset.generations(),
            asset_id: asset as *const GpuMeshAsset as usize,
            edges,
            steps,
            quadrics,
            costs,
            readback,
        })
    }
}

impl GpuPreparedSimplifier {
    pub fn mesh(&self) -> &Mesh {
        &self.mesh
    }

    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    fn check_asset(&self, asset: &GpuMeshAsset) -> GpuSimplifyResult<()> {
        if asset as *const GpuMeshAsset as usize != self.asset_id
            || asset.generations() != self.asset_generations
        {
            return Err(GpuSimplifyError::StaleAsset);
        }
        Ok(())
    }

    /// Submits the seeding (quadrics, then edge priorities); the outputs stay
    /// resident until [`GpuResidentSimplifySeed::download`].
    pub fn seed_resident(
        &mut self,
        asset: &GpuMeshAsset,
    ) -> GpuSimplifyResult<GpuResidentSimplifySeed<'_>> {
        self.check_asset(asset)?;
        self.device.check_device()?;
        let mut encoder =
            self.device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute simplification seeding"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute simplification seeding"),
                timestamp_writes: None,
            });
            for step in &self.steps {
                pass.set_pipeline(&step.pipeline);
                pass.set_bind_group(0, &step.bind_group, &[]);
                pass.dispatch_workgroups(step.dispatch.0, step.dispatch.1, 1);
            }
        }
        let size = self.edges.len() as u64 * COST_BYTES;
        if size > 0 {
            encoder.copy_buffer_to_buffer(&self.costs, 0, &self.readback, 0, size);
        }
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentSimplifySeed {
            simplifier: self,
            submission: Some(submission),
        })
    }

    /// `simplify_mesh(self.mesh(), options)` with GPU seeding, overlapping the
    /// GPU work and readback with the CPU setup. Equal to the CPU result.
    /// Blocks the thread. In async code, await
    /// [`GpuResidentSimplifySeed::download`] and pass the seed to
    /// [`simplify_mesh_seeded`], which runs on the CPU alone.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn simplify(
        &mut self,
        asset: &GpuMeshAsset,
        options: MeshSimplifyOptions,
    ) -> GpuSimplifyResult<MeshSimplifyResult> {
        if !crate::simplify::seeded_costs_supported(options) {
            return Ok(crate::simplify_mesh(&self.mesh, options)?);
        }
        let mesh = self.mesh.clone();
        let seed = self.seed_resident(asset)?;
        seed.finish_on_cpu(&mesh, options)
    }
}

/// Submitted GPU seeding whose quadrics and priorities stay resident.
pub struct GpuResidentSimplifySeed<'a> {
    simplifier: &'a GpuPreparedSimplifier,
    submission: Option<wgpu::SubmissionIndex>,
}

impl GpuResidentSimplifySeed<'_> {
    /// Per-vertex quadrics: ten f64 (high word, low word) per vertex in
    /// `xx, xy, xz, xw, yy, yz, yw, zz, zw, ww` order.
    pub fn quadric_buffer(&self) -> &wgpu::Buffer {
        &self.simplifier.quadrics
    }

    /// Per-edge priorities as f64 (high word, low word), asset edge order.
    pub fn cost_buffer(&self) -> &wgpu::Buffer {
        &self.simplifier.costs
    }

    /// Waits for the seeding to complete; the outputs stay resident.
    pub async fn wait_retain(&mut self) -> GpuSimplifyResult<()> {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(submission) = self.submission.clone() {
            self.simplifier.device.finish_polled(submission).await?;
        }
        #[cfg(target_arch = "wasm32")]
        {
            let (sender, receiver) = oneshot::channel();
            self.simplifier.device.raw_queue().on_submitted_work_done(move || {
                let _ = sender.send(());
            });
            receiver.await.map_err(|_| {
                GpuMeshAssetError::Execution("simplification seeding callback dropped".into())
            })?;
        }
        self.simplifier.device.check_device()?;
        Ok(())
    }

    /// Emits the priorities to host memory (the GPU->CPU path).
    pub async fn download(self) -> GpuSimplifyResult<GpuSimplifySeed> {
        let costs = read_costs(
            &self.simplifier.device,
            &self.simplifier.readback,
            self.simplifier.edges.len(),
            self.submission,
        )
        .await?;
        Ok(GpuSimplifySeed {
            edges: self.simplifier.edges.clone(),
            costs,
        })
    }

    /// Runs the CPU simplification of `mesh`, downloading the seeding only
    /// when the CPU has built its topology (overlapping the GPU work). Blocks
    /// the thread; [`GpuPreparedSimplifier::simplify`] names the async way.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn finish_on_cpu(
        self,
        mesh: &Mesh,
        options: MeshSimplifyOptions,
    ) -> GpuSimplifyResult<MeshSimplifyResult> {
        if !std::ptr::eq(mesh.vertices(), self.simplifier.mesh.vertices())
            && (mesh.vertices() != self.simplifier.mesh.vertices()
                || mesh.triangles() != self.simplifier.mesh.triangles())
        {
            return Err(GpuSimplifyError::MeshMismatch);
        }
        let mut seed = Some(self);
        let mut failure = None;
        let result = simplify_mesh_with_initial_costs(mesh, options, &mut |edges| {
            let Some(seed) = seed.take() else {
                return Ok(None);
            };
            match pollster::block_on(seed.download()) {
                Ok(downloaded) => Ok(downloaded.aligned(edges)),
                Err(error) => {
                    failure = Some(error);
                    Err(crate::Error::InvalidOutput(
                        "GPU simplification seeding failed".into(),
                    ))
                }
            }
        });
        if let Some(error) = failure {
            return Err(error);
        }
        Ok(result?)
    }
}

/// Maps the cost readback once the submission is done and decodes it. The
/// buffer is unmapped on every path, including every error.
async fn read_costs(
    device: &GpuMeshDevice,
    buffer: &wgpu::Buffer,
    count: usize,
    submission: Option<wgpu::SubmissionIndex>,
) -> Result<Vec<f64>, GpuMeshAssetError> {
    if count == 0 {
        return Ok(Vec::new());
    }
    struct Unmap<'a>(&'a wgpu::Buffer);
    impl Drop for Unmap<'_> {
        fn drop(&mut self) {
            self.0.unmap();
        }
    }
    let size = count as u64 * COST_BYTES;
    let slice = buffer.slice(..size);
    let (sender, receiver) = oneshot::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    let _unmap = Unmap(buffer);
    #[cfg(not(target_arch = "wasm32"))]
    match submission {
        Some(submission) => device.finish_polled(submission).await?,
        // A repeated wait: poll until the new mapping is served.
        None => device.finish_all().await?,
    }
    #[cfg(target_arch = "wasm32")]
    let _ = submission;
    receiver
        .await
        .map_err(|_| GpuMeshAssetError::Execution("simplification map callback dropped".into()))?
        .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
    let costs = {
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        let words: &[u32] = bytemuck::cast_slice(&mapped);
        words
            .chunks_exact(2)
            .map(|pair| f64::from_bits((u64::from(pair[0]) << 32) | u64::from(pair[1])))
            .collect()
    };
    device.check_device()?;
    Ok(costs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device() -> Option<GpuMeshDevice> {
        match pollster::block_on(GpuMeshDevice::request()) {
            Ok(device) => Some(device),
            Err(GpuMeshAssetError::AdapterUnavailable) => None,
            Err(error) => panic!("unexpected GPU initialization failure: {error}"),
        }
    }

    /// Maps `buffer` afresh: succeeds only if no earlier mapping is left.
    fn remap(device: &GpuMeshDevice, buffer: &wgpu::Buffer) -> Result<(), wgpu::BufferAsyncError> {
        let (sender, receiver) = std::sync::mpsc::channel();
        buffer.slice(..).map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        device
            .raw_device()
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let result = receiver.recv().unwrap();
        buffer.unmap();
        result
    }

    #[test]
    fn failed_downloads_leave_the_readback_unmapped() {
        let Some(device) = device() else {
            eprintln!("no GPU adapter");
            return;
        };
        let mesh = crate::primitives::deformed_sphere(1.0, 16, 8).unwrap();
        let asset = device.prepare_mesh(&mesh).unwrap();
        let mut simplifier = device.prepare_simplifier(&asset, &mesh).unwrap();
        // A device failure after submission: the download fails after its
        // mapping was requested (and possibly completed).
        let seed = simplifier.seed_resident(&asset).unwrap();
        device.inject_device_error_for_test("injected simplification failure");
        assert!(matches!(
            pollster::block_on(seed.download()),
            Err(GpuSimplifyError::Gpu(GpuMeshAssetError::DeviceUnavailable(_)))
        ));
        remap(&device, &simplifier.readback).expect("the readback was left mapped");
        // Later runs on the failed device are refused before any mapping.
        assert!(simplifier.seed_resident(&asset).is_err());
        assert!(matches!(
            simplifier.simplify(&asset, MeshSimplifyOptions::default()),
            Err(GpuSimplifyError::Gpu(_))
        ));
        remap(&device, &simplifier.readback).expect("the readback was left mapped");
    }

    #[test]
    fn a_failed_overlapped_download_reports_the_gpu_error() {
        let Some(device) = device() else {
            eprintln!("no GPU adapter");
            return;
        };
        let mesh = crate::primitives::deformed_sphere(1.0, 16, 8).unwrap();
        let asset = device.prepare_mesh(&mesh).unwrap();
        let mut simplifier = device.prepare_simplifier(&asset, &mesh).unwrap();
        let seed = simplifier.seed_resident(&asset).unwrap();
        device.inject_device_error_for_test("injected simplification failure");
        assert!(matches!(
            seed.finish_on_cpu(&mesh, MeshSimplifyOptions::default()),
            Err(GpuSimplifyError::Gpu(GpuMeshAssetError::DeviceUnavailable(_)))
        ));
        remap(&device, &simplifier.readback).expect("the readback was left mapped");
    }
}

#[path = "gpu_simplify_surface.rs"]
mod fitted;
pub use fitted::GpuPreparedSurfaceSimplifier;

mod resident;
pub use resident::{GpuLargeResidentSimplifiedMesh, GpuPreparedLargeResidentSimplifier, GpuPreparedResidentSimplifier, GpuResidentSimplifiedMesh, GpuResidentSimplifyError, GpuResidentSimplifyResult};
