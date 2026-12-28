//! A bounded exact device implementation for closed, attribute-free meshes.
use super::*;

use wgpu::util::DeviceExt;

use crate::simplify::resident_report::MAX_SOURCE_FACES;
const HEADER: usize = 16;
const EVENT: usize = 8;

/// Errors from the bounded GPU-resident operation. Existing CPU and GPU
/// error values are retained for invalid options and device-resource failures.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum GpuResidentSimplifyError {
    #[error(transparent)]
    Simplify(#[from] crate::Error),
    #[error(transparent)]
    Gpu(#[from] GpuMeshAssetError),
    #[error("the mesh does not match the GPU asset's positions and triangles")]
    MeshMismatch,
    #[error("the GPU asset changed after the simplifier was prepared")]
    StaleAsset,
    #[error("resident simplification unavailable: {0}")]
    Unsupported(&'static str),
}

pub type GpuResidentSimplifyResult<T> = Result<T, GpuResidentSimplifyError>;

fn unsupported(reason: &'static str) -> GpuResidentSimplifyError {
    GpuResidentSimplifyError::Unsupported(reason)
}

fn validate_source(mesh: &Mesh) -> GpuResidentSimplifyResult<()> {
    if mesh.triangle_count() > MAX_SOURCE_FACES {
        return Err(unsupported(
            "the resident solver supports at most 32768 triangles",
        ));
    }
    validate_closed_source::<false>(mesh)
}

fn validate_closed_source<const CHECK_PUBLIC: bool>(mesh: &Mesh) -> GpuResidentSimplifyResult<()> {
    if mesh.vertex_count() > 3 * mesh.triangle_count() {
        return Err(unsupported("unreferenced source vertices"));
    }
    if mesh.attributes() != &crate::MeshAttributes::default() || mesh.triangle_materials().is_some()
    {
        return Err(unsupported("vertex channels and triangle materials"));
    }
    if !crate::simplify::resident_report::accepts_source::<CHECK_PUBLIC>(mesh) {
        return Err(unsupported(
            "a closed unconstrained source with every vertex referenced is required",
        ));
    }
    Ok(())
}

// Assemble one register program for area and the two independently ordered
// volume terms. The GPU executes the same rounded binary64 expression tree.
fn report_program() -> Vec<u32> {
    let mut a = Assembler::new(20);
    let x = [0, 1, 2];
    let y = [3, 4, 5];
    let z = [6, 7, 8];
    let xy = a.sub3(y, x);
    let xz = a.sub3(z, x);
    let cross = a.cross(xy, xz);
    let length_squared = a.dot(cross, cross);
    let length = a.emit(OP_SQRT, length_squared, length_squared);
    let area = a.emit(OP_MUL, length, 18);
    let yz = a.cross(y, z);
    let triple = a.dot(x, yz);
    let volume = a.emit(OP_DIV, triple, 19);
    let yz = a.cross([12, 13, 14], [15, 16, 17]);
    let triple = a.dot([9, 10, 11], yz);
    let rotated = a.emit(OP_DIV, triple, 19);
    let mut words = vec![a.code.len() as u32, area, volume, rotated];
    words.extend(a.code);
    words.resize(4 + PROGRAM_CAPACITY, 0);
    words
}

type Bindings<'a> = &'a [(u32, &'a wgpu::Buffer)];
fn step(
    raw: &wgpu::Device,
    module: &wgpu::ShaderModule,
    entry: &str,
    bindings: Bindings<'_>,
    work: u32,
) -> Step {
    let pipeline = raw.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: None,
        module,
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
        dispatch: (work, 1),
    }
}
// FXC can report a different pipeline error if it sees the cooperative program.
// Keep both the serial shader text and its command sequence on that backend.
fn cooperative_steps(device: &GpuMeshDevice) -> bool {
    matches!(
        device.adapter_backend(),
        wgpu::Backend::Vulkan | wgpu::Backend::BrowserWebGpu
    )
}

fn dispatch_step(encoder: &mut wgpu::CommandEncoder, step: &Step) {
    dispatch_groups(encoder, step, step.dispatch);
}

fn dispatch_groups(encoder: &mut wgpu::CommandEncoder, step: &Step, groups: (u32, u32)) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: None,
        timestamp_writes: None,
    });
    pass.set_pipeline(&step.pipeline);
    pass.set_bind_group(0, &step.bind_group, &[]);
    pass.dispatch_workgroups(groups.0, groups.1, 1);
}

/// Prepared input and reusable work buffers. A live result borrows these
/// buffers exclusively, so another run cannot overwrite a retained mesh.
pub struct GpuPreparedResidentSimplifier {
    device: GpuMeshDevice,
    mesh: Mesh,
    generations: GpuMeshGenerations,
    source_position: wgpu::Buffer,
    originals: [wgpu::Buffer; 3],
    working: [wgpu::Buffer; 3],
    source_incidence: wgpu::Buffer,
    live_incidence: wgpu::Buffer,
    steps: [Step; 8],
    state: wgpu::Buffer,
    packed: wgpu::Buffer,
    indices: wgpu::Buffer,
    report: wgpu::Buffer,
    collapses: usize,
}
impl GpuMeshDevice {
    fn validate_resident_request(
        &self,
        asset: &GpuMeshAsset,
        mesh: &Mesh,
        options: MeshSimplifyOptions,
    ) -> GpuResidentSimplifyResult<usize> {
        self.check_device()?;
        if !self.owns_asset(asset) {
            return Err(GpuMeshAssetError::Execution(
                "the asset belongs to another GPU device".into(),
            )
            .into());
        }
        if asset.positions().len() != mesh.vertex_count()
            || asset
                .positions()
                .iter()
                .zip(mesh.vertices())
                .any(|(a, b)| a.map(f32::to_bits) != b.map(f32::to_bits))
            || asset.triangles() != mesh.triangles()
        {
            return Err(GpuResidentSimplifyError::MeshMismatch);
        }
        if mesh.vertex_count() == 0 {
            return Err(crate::Error::EmptyVertices.into());
        }
        if mesh.triangle_count() == 0 {
            return Err(crate::Error::EmptyTriangles.into());
        }
        let target = crate::simplify::validate_and_resolve_target(mesh, options)?;
        let defaults = MeshSimplifyOptions {
            target: options.target,
            ..MeshSimplifyOptions::default()
        };
        if cfg!(feature = "experimental-simplify-midpoint") || options != defaults {
            return Err(unsupported(
                "only the default edge-constrained greedy policy is available",
            ));
        }
        Ok(target)
    }
    /// Prepares the exact bounded closed-manifold route for the default
    /// sequential-greedy policy and a triangle count or ratio. Both the
    /// original topology and the GPU source buffers are checked here.
    ///
    /// This route accepts at most 32,768 source triangles, an even requested
    /// reduction, and an attribute-free, coherently oriented, closed source
    /// with no vertex or topology constraints. Invalid public option values
    /// use the same error as [`crate::simplify_mesh`]. An ineligible valid
    /// request, or a geometric transition too close to this solver's
    /// certification thresholds, returns [`GpuResidentSimplifyError::Unsupported`].
    pub fn prepare_resident_simplifier(
        &self,
        asset: &GpuMeshAsset,
        mesh: &Mesh,
        options: MeshSimplifyOptions,
    ) -> GpuResidentSimplifyResult<GpuPreparedResidentSimplifier> {
        let target = self.validate_resident_request(asset, mesh, options)?;
        validate_source(mesh)?;
        let f = mesh.triangle_count();
        let v = mesh.vertex_count();
        let edges = asset.incidence().edges();
        let e = edges.len();
        if (f - target) % 2 != 0 {
            return Err(unsupported(
                "the requested reduction must contain an even number of triangles",
            ));
        }
        let count = (f - target) / 2;
        let storage_bindings = self.raw_limits().max_storage_buffers_per_shader_stage;
        if storage_bindings < 7 {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "resident greedy transition storage bindings",
                required: 7,
                limit: u64::from(storage_bindings),
            }
            .into());
        }
        let raw = self.raw_device();
        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let working = |name: &'static str, bytes: usize, extra: wgpu::BufferUsages| {
            raw.create_buffer(&wgpu::BufferDescriptor {
                label: Some(name),
                size: bytes.max(16) as u64,
                usage: storage | extra,
                mapped_at_creation: false,
            })
        };
        let initial = |label: &str, words: &[u32], usage| {
            raw.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(words),
                usage,
            })
        };
        let inputs = [
            mesh.vertices()
                .iter()
                .flat_map(|p| [p[0].to_bits(), p[1].to_bits(), p[2].to_bits(), 0])
                .collect::<Vec<_>>(),
            mesh.triangles()
                .iter()
                .flat_map(|t| [t[0], t[1], t[2], 0])
                .collect(),
            edges
                .iter()
                .flat_map(|e| [e.vertices[0], e.vertices[1], 1, 0])
                .collect(),
        ];
        let originals = inputs.each_ref().map(|data| {
            initial(
                "resident simplification input",
                data,
                wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::STORAGE,
            )
        });
        let fields = inputs.each_ref().map(|data| {
            working(
                "resident simplification working topology",
                4 * data.len(),
                wgpu::BufferUsages::empty(),
            )
        });
        let [positions, triangles, edge_buffer] = &fields;
        // At most (v-1) live neighbor edges can be invalidated at either
        // endpoint. Count every collapse, including keys still in the heap.
        let worst_stale = (count as u64) * 2 * v.min(e) as u64;
        // Preserve the original Small resource bound. On larger inputs,
        // retire dominated keys at capacity. An actually full live history
        // returns the bounded route's explicit unsupported-result status.
        let stale_slots = if f <= 2048 {
            worst_stale
        } else {
            worst_stale.min(8 * e as u64)
        };
        let state_bytes = 4 * (HEADER + EVENT * count + 8 * stale_slots as usize);
        let limit = u64::from(self.raw_limits().max_storage_buffer_binding_size)
            .min(self.raw_limits().max_buffer_size);
        for (name, size) in [
            ("resident greedy history", state_bytes),
            ("resident greedy candidate records", 48 * e),
            ("resident greedy quadrics", 80 * v),
        ] {
            if size as u64 > limit {
                return Err(GpuMeshAssetError::DeviceLimit {
                    resource: name,
                    required: size as u64,
                    limit,
                }
                .into());
            }
        }
        let none = wgpu::BufferUsages::empty();
        let state = working("resident greedy report trace", state_bytes, none);
        // Static source rows survive every collapse. The device maintains
        // circular representative memberships, epoch tags and source-ordered
        // affected rows alongside them. Copy the initialized table on replay.
        let groups = e.div_ceil(64);
        let face_offsets = v + groups;
        let face_rows = face_offsets + v + 1;
        let members = face_rows + 3 * f;
        let touched_vertices = members + v + 2 * f + 8 * (count + 1);
        let edge_offsets = touched_vertices + v;
        let edge_rows = edge_offsets + v + 1;
        let words = edge_rows + 4 * e + 1;
        let mut scratch = Vec::new();
        scratch
            .try_reserve_exact(words)
            .map_err(|_| GpuMeshAssetError::Allocation {
                resource: "resident simplification incidence and queue scratch",
            })?;
        scratch.resize(words, 0u32);
        scratch[face_offsets..face_rows].copy_from_slice(asset.incidence().vertex_offsets());
        scratch[face_rows..members].copy_from_slice(asset.incidence().vertex_triangles());
        for (vertex, next) in scratch[members..members + v].iter_mut().enumerate() {
            *next = vertex as u32;
        }
        for edge in edges {
            for &vertex in &edge.vertices {
                scratch[edge_offsets + vertex as usize + 1] += 1;
            }
        }
        for vertex in 0..v {
            scratch[edge_offsets + vertex + 1] += scratch[edge_offsets + vertex];
        }
        let mut cursor = Vec::new();
        cursor
            .try_reserve_exact(v)
            .map_err(|_| GpuMeshAssetError::Allocation {
                resource: "resident simplification edge cursors",
            })?;
        cursor.extend_from_slice(&scratch[edge_offsets..edge_offsets + v]);
        for (index, edge) in edges.iter().enumerate() {
            for &vertex in &edge.vertices {
                let offset = &mut cursor[vertex as usize];
                scratch[edge_rows + *offset as usize] = index as u32;
                *offset += 1;
            }
        }

        let source_incidence = initial(
            "resident simplification source incidence",
            &scratch,
            wgpu::BufferUsages::COPY_SRC,
        );
        let marks = working(
            "resident simplification dynamic incidences",
            4 * words,
            none,
        );
        let quadrics = working("resident greedy quadrics", 80 * v, none);
        let records = working("resident greedy edge records", 48 * e, none);
        let packed = working(
            "resident simplified packed XYZ",
            12 * v,
            wgpu::BufferUsages::VERTEX,
        );
        let indices = working(
            "resident simplified indices",
            12 * f,
            wgpu::BufferUsages::INDEX,
        );
        let config = initial(
            "resident simplification parameters",
            &[v as u32, e as u32, f as u32, count as u32],
            wgpu::BufferUsages::UNIFORM,
        );
        let (vp, [cut, longest, normalized]) = vertex_program();
        let vgroups = v.div_ceil(64) as u32;
        let egroups = e.div_ceil(64) as u32;
        let vu = initial(
            "resident vertex program",
            &uniform_words(
                [
                    v as u32,
                    e as u32,
                    64 * vgroups,
                    cut,
                    0,
                    vp.len() as u32,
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
                &vp,
            ),
            wgpu::BufferUsages::UNIFORM,
        );
        let (ep, [first, second, a, b, c, d, n, k, pc, pe]) = edge_program();
        let eu = initial(
            "resident edge program",
            &uniform_words(
                [
                    v as u32,
                    e as u32,
                    64 * egroups,
                    first,
                    second,
                    ep.len() as u32,
                    a,
                    b,
                    c,
                    d,
                    n,
                    k,
                    pc,
                    pe,
                    0,
                    0,
                ],
                &ep,
            ),
            wgpu::BufferUsages::UNIFORM,
        );
        let shader = |label, code: &'static str| {
            raw.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(code.into()),
            })
        };
        let cooperative = cooperative_steps(self);
        let score = shader(
            "resident greedy scoring",
            if !cooperative {
                concat!(
                    include_str!("../shaders/gpu_softf64.wgsl"),
                    include_str!("../shaders/gpu_simplify.wgsl"),
                    include_str!("../shaders/gpu_simplify_resident_score.wgsl")
                )
            } else {
                concat!(
                    include_str!("../shaders/gpu_softf64.wgsl"),
                    include_str!("../shaders/gpu_simplify.wgsl"),
                    include_str!("../shaders/gpu_simplify_resident_cooperative_score.wgsl"),
                    include_str!("../shaders/gpu_simplify_resident_qem.wgsl")
                )
            },
        );
        let advance = shader(
            "resident greedy transitions",
            if cooperative {
                concat!(
                    include_str!("../shaders/gpu_softf64.wgsl"),
                    include_str!("../shaders/gpu_simplify_resident_cooperative.wgsl")
                )
            } else {
                concat!(
                    include_str!("../shaders/gpu_softf64.wgsl"),
                    include_str!("../shaders/gpu_simplify_resident.wgsl")
                )
            },
        );
        let report = working(
            "complete ordered simplification report",
            4 * crate::simplify::resident_report::word_count(v, f),
            none,
        );
        let report_scratch = working(
            "ordered simplification report workspace",
            4 * (6 * v + 4 * count).max(12 * f + 2 * v),
            none,
        );
        let rp = initial(
            "simplification report arithmetic",
            &report_program(),
            wgpu::BufferUsages::UNIFORM,
        );
        let reporting = shader(
            "resident public simplification report",
            if cooperative {
                concat!(
                    include_str!("../shaders/gpu_softf64.wgsl"),
                    include_str!("../shaders/gpu_simplify_report.wgsl"),
                    include_str!("../shaders/gpu_simplify_resident_report_totals.wgsl")
                )
            } else {
                concat!(
                    include_str!("../shaders/gpu_softf64.wgsl"),
                    include_str!("../shaders/gpu_simplify_report.wgsl")
                )
            },
        );
        let steps = [
            step(
                raw,
                &score,
                "vertex_quadrics",
                &[
                    (0, &vu),
                    (1, positions),
                    (2, triangles),
                    (3, asset.vertex_incident_offset_buffer()),
                    (4, asset.vertex_incident_triangle_buffer()),
                    (5, &quadrics),
                ],
                vgroups,
            ),
            step(
                raw,
                &score,
                if !cooperative {
                    "resident_edge_costs"
                } else {
                    "medium_edge_costs"
                },
                &[
                    (0, &eu),
                    (1, positions),
                    (6, edge_buffer),
                    (7, &quadrics),
                    (9, &records),
                    (10, &marks),
                ],
                egroups,
            ),
            step(
                raw,
                &advance,
                if !cooperative {
                    "advance"
                } else {
                    "advance_cooperative"
                },
                &[
                    (0, &config),
                    (1, positions),
                    (2, triangles),
                    (3, edge_buffer),
                    (4, &records),
                    (5, &quadrics),
                    (6, &state),
                    (7, &marks),
                ],
                1,
            ),
            step(
                raw,
                &advance,
                "compact",
                &[
                    (0, &config),
                    (1, positions),
                    (2, triangles),
                    (6, &state),
                    (7, &marks),
                    (8, &packed),
                    (9, &indices),
                ],
                1,
            ),
            step(
                raw,
                &reporting,
                "report_maps",
                &[
                    (0, &config),
                    (5, &state),
                    (6, &report),
                    (7, &report_scratch),
                ],
                1,
            ),
            step(
                raw,
                &reporting,
                "report_terms",
                &[
                    (0, &config),
                    (1, &originals[0]),
                    (2, &originals[1]),
                    (3, &packed),
                    (4, &indices),
                    (5, &state),
                    (6, &report),
                    (7, &report_scratch),
                    (8, &rp),
                ],
                v.max(f).div_ceil(64) as u32,
            ),
            step(
                raw,
                &reporting,
                if cooperative { "report_ordered_totals" } else { "report_totals" },
                &[
                    (0, &config),
                    (5, &state),
                    (6, &report),
                    (7, &report_scratch),
                ],
                if cooperative { 8 } else { 1 },
            ),
            step(
                raw,
                &reporting,
                "report_fingerprint",
                &[(3, &packed), (4, &indices), (5, &state), (6, &report)],
                1,
            ),
        ];
        self.check_device()?;
        Ok(GpuPreparedResidentSimplifier {
            device: self.clone(),
            mesh: mesh.clone(),
            generations: asset.generations(),
            source_position: asset.position_buffer().clone(),
            originals,
            working: fields,
            source_incidence,
            live_incidence: marks,
            steps,
            state,
            packed,
            indices,
            report,
            collapses: count,
        })
    }
}

async fn read_words(
    device: &GpuMeshDevice,
    source: &wgpu::Buffer,
    words: usize,
) -> GpuResidentSimplifyResult<Vec<u32>> {
    if words == 0 {
        return Ok(Vec::new());
    }
    let bytes = (4 * words) as u64;
    let raw = device.raw_device();
    let target = raw.create_buffer(&wgpu::BufferDescriptor {
        label: Some("resident greedy readback"),
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = raw.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(source, 0, &target, 0, bytes);
    let submission = device.raw_queue().submit([encoder.finish()]);
    let slice = target.slice(..);
    let (tx, rx) = oneshot::channel();
    slice.map_async(wgpu::MapMode::Read, move |x| {
        let _ = tx.send(x);
    });
    let pending = crate::gpu_pending_map::PendingMap::new(&target);
    #[cfg(not(target_arch = "wasm32"))]
    device.finish_polled(submission).await?;
    #[cfg(target_arch = "wasm32")]
    let _ = submission;
    rx.await
        .map_err(|_| {
            GpuMeshAssetError::Execution("resident simplification readback callback dropped".into())
        })?
        .map_err(|e| GpuMeshAssetError::Execution(e.to_string()))?;
    pending.settled();
    let data = bytemuck::cast_slice(
        &slice
            .get_mapped_range()
            .map_err(|e| GpuMeshAssetError::Execution(e.to_string()))?,
    )
    .to_vec();
    target.unmap();
    device.check_device()?;
    Ok(data)
}

impl GpuPreparedResidentSimplifier {
    /// Runs the device state machine and fences the final mesh. Only a small
    /// status record is read to determine the logical lengths of resident buffers.
    pub async fn run(
        &mut self,
        asset: &GpuMeshAsset,
    ) -> GpuResidentSimplifyResult<GpuResidentSimplifiedMesh<'_>> {
        if !self.device.owns_asset(asset)
            || self.source_position != *asset.position_buffer()
            || self.generations != asset.generations()
        {
            return Err(GpuResidentSimplifyError::StaleAsset);
        }
        self.device.check_device()?;
        let cooperative = cooperative_steps(&self.device);
        let mut first = true;
        loop {
            let mut encoder = self
                .device
                .raw_device()
                .create_command_encoder(&Default::default());
            if first {
                for (i, o) in self.originals.iter().zip(&self.working) {
                    encoder.copy_buffer_to_buffer(i, 0, o, 0, i.size());
                }
                encoder.copy_buffer_to_buffer(
                    &self.source_incidence,
                    0,
                    &self.live_incidence,
                    0,
                    self.source_incidence.size(),
                );
                encoder.clear_buffer(&self.report, 0, None);
                encoder.clear_buffer(&self.state, 0, Some(HEADER as u64 * 4));
                dispatch_step(&mut encoder, &self.steps[0]);
            }
            let batch = if first {
                (self.collapses + 8).min(512)
            } else {
                self.collapses.clamp(64, 512)
            };
            for iteration in 0..batch {
                if cooperative && !(first && iteration == 0) {
                    // The y dispatch rescans scores from the previous contraction;
                    // the ordinary x dispatch then ranks all current edge records.
                    dispatch_groups(&mut encoder, &self.steps[1], (1, 64));
                }
                dispatch_step(&mut encoder, &self.steps[1]);
                dispatch_step(&mut encoder, &self.steps[2]);
            }
            first = false;
            for stage in &self.steps[3..] {
                dispatch_step(&mut encoder, stage);
            }
            self.device.raw_queue().submit([encoder.finish()]);
            let meta = read_words(&self.device, &self.state, HEADER).await?;
            match meta[0] {
                0 if meta[1] as usize != self.collapses => continue,
                0 | 1 => return Ok(GpuResidentSimplifiedMesh { owner: self, meta }),
                3 => {
                    return Err(unsupported(
                        "geometric predicate is outside its certified interval",
                    ));
                }
                _ => {
                    return Err(unsupported(
                        "resident topology or candidate history cannot be certified",
                    ));
                }
            }
        }
    }
}

/// Complete packed GPU-renderable geometry and device-generated collapse provenance.
pub struct GpuResidentSimplifiedMesh<'a> {
    owner: &'a mut GpuPreparedResidentSimplifier,
    meta: Vec<u32>,
}
impl GpuResidentSimplifiedMesh<'_> {
    pub fn vertex_count(&self) -> usize {
        self.meta[8] as usize
    }
    pub fn triangle_count(&self) -> usize {
        self.meta[9] as usize
    }
    /// First `vertex_count() * 12` bytes contain the ordered f32 XYZ stream.
    pub fn position_buffer(&self) -> &wgpu::Buffer {
        &self.owner.packed
    }
    /// First `triangle_count() * 12` bytes contain the ordered u32 index stream.
    pub fn index_buffer(&self) -> &wgpu::Buffer {
        &self.owner.indices
    }
    /// Accepted collapse records in device execution order. Each record has
    /// eight u32 words: the lower and higher representative, the two removed
    /// source triangles in ascending order, the interpolation parameter as
    /// binary64 high/low words and the QEM error as binary64 high/low words.
    /// The first accepted collapse has logical ordinal one. The view remains
    /// valid while this result is retained.
    pub fn collapse_events(&self) -> Option<wgpu::BufferSlice<'_>> {
        let count = self.meta[1] as usize;
        (count != 0).then(|| {
            self.owner
                .state
                .slice((4 * HEADER) as u64..(4 * (HEADER + count * EVENT)) as u64)
        })
    }
    /// The complete public report, including ordered source maps, flattened CSR
    /// provenance, binary64 reductions and the eager mesh fingerprint.
    pub fn report_buffer(&self) -> &wgpu::Buffer {
        &self.owner.report
    }
    /// Copies packed geometry and decodes the completed device report into
    /// owned Rust structs. All per-face, per-vertex and collapse calculations
    /// are complete before the resident result becomes available.
    pub async fn download(self) -> GpuResidentSimplifyResult<MeshSimplifyResult> {
        let owner = &self.owner;
        let positions = read_words(&owner.device, &owner.packed, self.vertex_count() * 3)
            .await?
            .chunks_exact(3)
            .map(|r| [r[0], r[1], r[2]].map(f32::from_bits))
            .collect();
        let indices = read_words(&owner.device, &owner.indices, self.triangle_count() * 3)
            .await?
            .chunks_exact(3)
            .map(|r| [r[0], r[1], r[2]])
            .collect();
        let words = crate::simplify::resident_report::word_count(
            owner.mesh.vertex_count(),
            owner.mesh.triangle_count(),
        );
        let report = read_words(&owner.device, &owner.report, words).await?;
        Ok(crate::simplify::resident_report::decode(
            &report, positions, indices,
        )?)
    }
}

mod large;
pub use large::{GpuPreparedLargeResidentSimplifier,GpuLargeResidentSimplifiedMesh};
