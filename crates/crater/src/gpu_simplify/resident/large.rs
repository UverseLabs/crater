//! Sparse GPU tournament and ordered reporting for the explicit large-mesh route.
use super::*;

const LIMIT: usize = 64 * 65_535 * 2 / 3;
const BATCH_KEYS: usize = 32_768;
const TRANSCRIPT_BYTES: usize = 512 * 1024 * 1024;
const STORAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
    .union(wgpu::BufferUsages::COPY_DST)
    .union(wgpu::BufferUsages::COPY_SRC);

fn initial(
    device: &GpuMeshDevice,
    label: &'static str,
    words: &[u32],
    usage: wgpu::BufferUsages,
) -> GpuResidentSimplifyResult<wgpu::Buffer> {
    #[cfg(target_arch = "wasm32")]
    {
        Ok(crate::gpu_asset::create_unmapped_upload(
            device.raw_device(),
            device.raw_queue(),
            label,
            bytemuck::cast_slice(words),
            usage,
        ))
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let raw = device.raw_device();
        let buffer = raw.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: std::mem::size_of_val(words) as u64,
            usage,
            mapped_at_creation: true,
        });
        buffer
            .get_mapped_range_mut(..)
            .map_err(|_| GpuMeshAssetError::Allocation { resource: label })?
            .copy_from_slice(bytemuck::cast_slice(words));
        buffer.unmap();
        Ok(buffer)
    }
}
fn uniform(device: &GpuMeshDevice, words: &[u32]) -> GpuResidentSimplifyResult<wgpu::Buffer> {
    initial(
        device,
        "large simplifier parameters",
        words,
        wgpu::BufferUsages::UNIFORM,
    )
}
fn staged(
    device: &GpuMeshDevice,
    label: &'static str,
    input: impl ExactSizeIterator<Item = [u32; 4]>,
) -> GpuResidentSimplifyResult<wgpu::Buffer> {
    let mut words = Vec::new();
    words
        .try_reserve_exact(input.len() * 4)
        .map_err(|_| GpuMeshAssetError::Allocation { resource: label })?;
    for row in input {
        words.extend_from_slice(&row);
    }
    initial(
        device,
        label,
        &words,
        wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::STORAGE,
    )
}
fn storage(
    raw: &wgpu::Device,
    label: &str,
    bytes: usize,
    extra: wgpu::BufferUsages,
) -> wgpu::Buffer {
    raw.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes.max(16) as u64,
        usage: STORAGE | extra,
        mapped_at_creation: false,
    })
}
fn zeros(n: usize) -> GpuResidentSimplifyResult<Vec<u32>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| GpuMeshAssetError::Allocation {
            resource: "large simplification incidence",
        })?;
    v.resize(n, 0);
    Ok(v)
}
fn pipeline(raw: &crate::gpu_kept::KeptDevice, module: &wgpu::ShaderModule, name: &str) -> wgpu::ComputePipeline {
    raw.kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(name),
        layout: None,
        module,
        entry_point: Some(name),
        compilation_options: Default::default(),
        cache: None,
    })
}
// Dispatches within one compute pass retain their order and storage
// dependencies. Keep the original encoder and submission boundaries.
fn issue_step(pass: &mut wgpu::ComputePass<'_>, step: &Step) {
    pass.set_pipeline(&step.pipeline);
    pass.set_bind_group(0, &step.bind_group, &[]);
    pass.dispatch_workgroups(step.dispatch.0, step.dispatch.1, 1);
}

fn bind(raw: &wgpu::Device, p: &wgpu::ComputePipeline, b: Bindings<'_>, n: usize) -> Step {
    bind_tile(raw, p, b, n, None)
}

fn bind_tile(
    raw: &wgpu::Device,
    p: &wgpu::ComputePipeline,
    b: Bindings<'_>,
    n: usize,
    tile: Option<(u32, &wgpu::Buffer, u64)>,
) -> Step {
    let mut entries: Vec<_> = b
        .iter()
        .map(|&(binding, buf)| wgpu::BindGroupEntry {
            binding,
            resource: buf.as_entire_binding(),
        })
        .collect();
    if let Some((binding, buffer, offset)) = tile {
        entries.push(wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer,
                offset,
                size: wgpu::BufferSize::new(16),
            }),
        });
    }
    let bind_group = raw.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &p.get_bind_group_layout(0),
        entries: &entries,
    });
    Step {
        pipeline: p.clone(),
        bind_group,
        dispatch: (n as u32, 1),
    }
}
fn slabs(
    device: &GpuMeshDevice,
    p: &wgpu::ComputePipeline,
    b: Bindings<'_>,
    spec: (usize, usize, u32, u32),
    parallel: bool,
) -> GpuResidentSimplifyResult<Vec<Step>> {
    let raw = device.raw_device();
    let (n, width, slot, mode) = spec;
    let mut steps = Vec::new();
    steps
        .try_reserve_exact(n.div_ceil(width))
        .map_err(|_| GpuMeshAssetError::Allocation {
            resource: "large simplification dispatch slabs",
        })?;
    // Each dispatch still sees a single vec4. Share its backing buffer
    // across tiles so the device tracks one resource per pass family.
    let limits = raw.limits();
    let stride = (limits.min_uniform_buffer_offset_alignment as usize).max(16) / 4;
    let count = n.div_ceil(width);
    let tile = |start: usize| [start as u32, (start + width) as u32, mode, 0];
    let mut words = Vec::new();
    let size = count.checked_mul(stride).filter(|&len| {
        count > 1 && len as u64 <= limits.max_buffer_size / 4 && words.try_reserve_exact(len).is_ok()
    });
    let packed = if let Some(len) = size {
        words.resize(len, 0u32);
        for (i, row) in words.chunks_exact_mut(stride).enumerate() {
            row[..4].copy_from_slice(&tile(i * width));
        }
        Some(uniform(device, &words)?)
    } else {
        None
    };
    for (i, start) in (0..n).step_by(width).enumerate() {
        let individual;
        let (buffer, offset) = if let Some(buffer) = &packed {
            (buffer, (4 * stride * i) as u64)
        } else {
            individual = uniform(device, &tile(start))?;
            (&individual, 0)
        };
        let groups = if parallel { (n - start).min(width).div_ceil(64) } else { 1 };
        steps.push(bind_tile(raw, p, b, groups, Some((slot, buffer, offset))));
    }
    Ok(steps)
}

// A failed optional allocation or pipeline must not become an uncaptured
// error on a device shared with other operations. Pop all thread-local
// scopes before yielding to the executor.
async fn scoped<T>(
    device: &GpuMeshDevice,
    resource: &'static str,
    build: impl FnOnce() -> T,
) -> GpuResidentSimplifyResult<T> {
    device.check_device()?;
    let raw = device.raw_device();
    let validation = raw.push_error_scope(wgpu::ErrorFilter::Validation);
    let memory = raw.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let internal = raw.push_error_scope(wgpu::ErrorFilter::Internal);
    let value = build();
    let (i, m, v) = (internal.pop(), memory.pop(), validation.pop());
    let (i, m, v) = (i.await, m.await, v.await);
    if m.is_some() {
        return Err(GpuMeshAssetError::Allocation { resource }.into());
    }
    if let Some(error) = i.or(v) {
        return Err(GpuMeshAssetError::Execution(error.to_string()).into());
    }
    device.check_device()?;
    Ok(value)
}

async fn mapped_words(
    device: &GpuMeshDevice,
    source: &wgpu::Buffer,
    count: usize,
) -> GpuResidentSimplifyResult<Vec<u32>> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let bytes = 4 * count as u64;
    let (staging, submission) = scoped(device, "large resident readback", || {
        let raw = device.raw_device();
        let staging = raw.create_buffer(&wgpu::BufferDescriptor {
            label: Some("large returned words"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut e = raw.create_command_encoder(&Default::default());
        e.copy_buffer_to_buffer(source, 0, &staging, 0, bytes);
        let index = device.raw_queue().submit([e.finish()]);
        (staging, index)
    })
    .await?;
    let slice = staging.slice(..);
    let (tx, rx) = oneshot::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let pending = crate::gpu_pending_map::PendingMap::new(&staging);
    #[cfg(not(target_arch = "wasm32"))]
    device.finish_polled(submission).await?;
    #[cfg(target_arch = "wasm32")]
    let _ = submission;
    rx.await
        .map_err(|_| GpuMeshAssetError::Execution("large readback callback dropped".into()))?
        .map_err(|e| GpuMeshAssetError::Execution(e.to_string()))?;
    pending.settled();
    let mut words = Vec::new();
    words
        .try_reserve_exact(count)
        .map_err(|_| GpuMeshAssetError::Allocation {
            resource: "large decoded words",
        })?;
    {
        let view = slice
            .get_mapped_range()
            .map_err(|e| GpuMeshAssetError::Execution(e.to_string()))?;
        words.extend_from_slice(bytemuck::cast_slice(&view));
    }
    staging.unmap();
    device.check_device()?;
    Ok(words)
}
struct Layout {
    face_offsets: usize,
    face_rows: usize,
    members: usize,
    marks: usize,
    offsets: usize,
    rows: usize,
    vertex_tags: usize,
    groups: usize,
    upper: [usize; 2],
    toc: [usize; 18],
    words: usize,
}
impl Layout {
    fn new(v: usize, e: usize, f: usize, n: usize) -> Self {
        let groups = e.div_ceil(64);
        let upper = [groups.div_ceil(64), groups.div_ceil(4096)];
        let face_offsets = v + groups;
        let face_rows = face_offsets + v + 1;
        let members = face_rows + 3 * f;
        let offsets = 4 + 16 * (n + 1);
        let rows = offsets + v + 1;
        let vertex_tags = rows + 2 * e;
        let edge_tags = vertex_tags + v;
        let touched = edge_tags + e;
        let group_tags = touched + e;
        let dirty = group_tags + groups;
        let tag0 = dirty + groups;
        let tag1 = tag0 + upper[0];
        let list0 = tag1 + upper[1];
        let list1 = list0 + upper[0];
        let win0 = list1 + upper[1];
        let win1 = win0 + upper[0];
        let root = win1 + upper[1];
        let args = root + 1;
        Self {
            face_offsets,
            face_rows,
            members,
            marks: members + v + 2 * f,
            offsets,
            rows,
            vertex_tags,
            groups,
            upper,
            toc: [
                offsets,
                rows,
                vertex_tags,
                edge_tags,
                touched,
                group_tags,
                dirty,
                args,
                tag0,
                tag1,
                list0,
                list1,
                win0,
                win1,
                root,
                args + 3,
                args + 6,
                0,
            ],
            words: args + 9 + 18,
        }
    }
    fn source_rows(
        &self,
        asset: &GpuMeshAsset,
        v: usize,
    ) -> GpuResidentSimplifyResult<(Vec<u32>, Vec<u32>)> {
        let mut marks = zeros(self.marks)?;
        marks[self.face_offsets..self.face_rows]
            .copy_from_slice(asset.incidence().vertex_offsets());
        marks[self.face_rows..self.members].copy_from_slice(asset.incidence().vertex_triangles());
        for (i, x) in marks[self.members..self.members + v].iter_mut().enumerate() {
            *x = i as u32;
        }
        let mut data = zeros(self.words)?;
        let edges = asset.incidence().edges();
        let off = &mut data[self.offsets..self.rows];
        for edge in edges {
            for &vertex in &edge.vertices {
                off[1 + vertex as usize] += 1;
            }
        }
        for i in 1..=v {
            off[i] += off[i - 1];
        }
        let mut cursors = zeros(v)?;
        cursors.copy_from_slice(&off[..v]);
        for (i, edge) in edges.iter().enumerate() {
            for &vertex in &edge.vertices {
                let cursor = &mut cursors[vertex as usize];
                data[self.rows + *cursor as usize] = i as u32;
                *cursor += 1;
            }
        }
        for slot in [7, 15, 16] {
            let at = self.toc[slot];
            data[at..at + 3].copy_from_slice(&[0, 1, 1]);
        }
        let tail = self.words - 18;
        for (i, x) in self.toc.iter().enumerate() {
            data[tail + i] = *x as u32;
        }
        Ok((marks, data))
    }
}

/// A separately requested large closed-manifold solve. Its scratch and output
/// buffers can be reused for successive runs on the same unchanged GPU asset.
pub struct GpuPreparedLargeResidentSimplifier {
    device: GpuMeshDevice,
    source_position: wgpu::Buffer,
    generations: GpuMeshGenerations,
    vertices: usize,
    faces: usize,
    collapses: usize,
    batch_keys: usize,
    layout: Layout,
    original: [wgpu::Buffer; 5],
    working: [wgpu::Buffer; 5],
    state: wgpu::Buffer,
    packed: wgpu::Buffer,
    indices: wgpu::Buffer,
    report: wgpu::Buffer,
    temp: wgpu::Buffer,
    config: wgpu::Buffer,
    indirect: wgpu::Buffer,
    initial_vertices: Vec<Step>,
    initial_edges: Vec<Step>,
    dirty: Step,
    tree: Vec<Step>,
    advance: Step,
    forecasts: Option<[Step; 3]>,
    suffix: Vec<Step>,
    classifier: wgpu::ComputePipeline,
    finish: Vec<Step>,
}

impl GpuMeshDevice {
    /// Upload the source for the explicit browser large solver using scoped,
    /// unmapped device buffers.
    #[cfg(target_arch = "wasm32")]
    pub async fn prepare_large_resident_source(
        &self,
        mesh: &Mesh,
    ) -> GpuResidentSimplifyResult<GpuMeshAsset> {
        if mesh.attributes() != &crate::MeshAttributes::default()
            || mesh.triangle_materials().is_some()
        {
            return Err(unsupported("vertex channels and triangle materials"));
        }
        Ok(scoped(self, "large resident mesh upload", || {
            self.prepare_unmapped_mesh(mesh)
        })
        .await??)
    }

    /// Prepares an opt-in GPU-resident solver for the default edge-constrained
    /// greedy policy on closed, attribute-free meshes. Available on Vulkan and
    /// browser WebGPU. The source size and requested history must fit the
    /// device's storage and dispatch limits. An uncertified geometric decision
    /// returns [`GpuResidentSimplifyError::Unsupported`].
    pub async fn prepare_large_resident_simplifier(
        &self,
        asset: &GpuMeshAsset,
        mesh: &Mesh,
        options: MeshSimplifyOptions,
    ) -> GpuResidentSimplifyResult<GpuPreparedLargeResidentSimplifier> {
        scoped(self, "large resident preparation", || {
            self.build_large_resident::<false>(asset, mesh, options)
        })
        .await?
    }

    /// Uses the large resident greedy solver with a second geometric filter.
    ///
    /// Faces outside the first filter's interval are checked on the device
    /// using software binary64 arithmetic. This method requires a closed
    /// mesh without degenerate faces. It can still return
    /// [`GpuResidentSimplifyError::Unsupported`] when a decision is too close
    /// to a boundary. The original large solver keeps its earlier limits.
    pub async fn prepare_refined_large_resident_simplifier(
        &self,
        asset: &GpuMeshAsset,
        mesh: &Mesh,
        options: MeshSimplifyOptions,
    ) -> GpuResidentSimplifyResult<GpuPreparedLargeResidentSimplifier> {
        scoped(self, "refined large resident preparation", || {
            self.build_large_resident::<true>(asset, mesh, options)
        })
        .await?
    }

    fn build_large_resident<const REFINE: bool>(
        &self,
        asset: &GpuMeshAsset,
        mesh: &Mesh,
        options: MeshSimplifyOptions,
    ) -> GpuResidentSimplifyResult<GpuPreparedLargeResidentSimplifier> {
        let target = self.validate_resident_request(asset, mesh, options)?;
        let f = mesh.triangle_count();
        let v = mesh.vertex_count();
        if f > LIMIT {
            return Err(unsupported(
                "the large resident tournament exceeds its supported index range",
            ));
        }
        validate_closed_source::<REFINE>(mesh)?;
        if REFINE {
            let generation = asset.generations();
            if [generation.positions, generation.attributes, generation.topology].contains(&u64::MAX) {
                return Err(unsupported("the asset generation is exhausted"));
            }
            // Keep even the first binary32 edge subtraction finite.
            if mesh.vertices().iter().flatten().any(|x| x.abs() > f32::MAX * 0.25) {
                return Err(unsupported("position outside the refined solver's range"));
            }
        }
        if (f - target) % 2 != 0 {
            return Err(unsupported(
                "the requested reduction must contain an even number of triangles",
            ));
        }
        if !matches!(
            self.adapter_backend(),
            wgpu::Backend::Vulkan | wgpu::Backend::BrowserWebGpu
        ) {
            return Err(unsupported(
                "large resident simplification requires Vulkan or browser WebGPU",
            ));
        }
        let edges = asset.incidence().edges();
        let e = edges.len();
        let n = (f - target) / 2;
        let layout = Layout::new(v, e, f, n);
        let limit = self.raw_limits();
        let check = |resource: &'static str,
                     required: usize,
                     available: u64|
         -> GpuResidentSimplifyResult<()> {
            if required as u64 > available {
                return Err(GpuMeshAssetError::DeviceLimit {
                    resource,
                    required: required as u64,
                    limit: available,
                }
                .into());
            }
            Ok(())
        };
        check(
            "large resident storage bindings",
            8,
            limit.max_storage_buffers_per_shader_stage.into(),
        )?;
        check(
            "large resident workgroups",
            layout.groups.max(f.max(v).div_ceil(64)),
            limit.max_compute_workgroups_per_dimension.into(),
        )?;
        let max_storage = limit
            .max_buffer_size
            .min(u64::from(limit.max_storage_buffer_binding_size));
        let batch_keys = BATCH_KEYS.min((2 * e).max(64));
        let history = HEADER + EVENT * n + 2 + 9 * batch_keys;
        let report_words = crate::simplify::resident_report::word_count(v, f);
        let temp_words = 3 + (6 * v + 4 * n).max(12 * f);
        for (label, bytes) in [
            ("large resident vertices", 16 * v),
            ("large resident faces", 16 * f),
            ("large resident candidate records", 32 * e),
            ("large resident quadrics", 80 * v),
            ("large resident history", 4 * history),
            ("large resident winner tree", 4 * layout.words),
            ("large resident source incidence", 4 * layout.marks),
            ("large resident report", 4 * report_words),
            ("large resident report scratch", 4 * temp_words),
        ] {
            check(label, bytes, max_storage)?;
        }
        let device = self;
        let raw = self.raw_device();
        let none = wgpu::BufferUsages::empty();
        let input = |name, data: &[u32]| {
            initial(
                device,
                name,
                data,
                wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::STORAGE,
            )
        };
        let xyz = staged(
            device,
            "large source positions",
            mesh.vertices()
                .iter()
                .map(|p| [p[0].to_bits(), p[1].to_bits(), p[2].to_bits(), 0]),
        )?;
        let tris = staged(
            device,
            "large source faces",
            mesh.triangles().iter().map(|p| [p[0], p[1], p[2], 0]),
        )?;
        let ed = staged(
            device,
            "large source edges",
            edges.iter().map(|e| [e.vertices[0], e.vertices[1], 1, 0]),
        )?;
        let (marks_data, tree_data) = layout.source_rows(asset, v)?;
        let original = [
            xyz,
            tris,
            ed,
            input("large initial incidence", &marks_data)?,
            input("large initial tournament", &tree_data)?,
        ];
        drop((marks_data, tree_data));
        // Larger jobs already have room in the tail of the face list.
        // For smaller solves with at least one full dispatch batch, let
        // just the mutable buffer hold a separate forecast table when it
        // fits. Keep the original admission limits and serial fallback.
        const FORECAST_WORDS: usize = 128 * 208;
        let extra = if (512..FORECAST_WORDS).contains(&f)
            && n >= 32
            && 4 * (layout.marks + FORECAST_WORDS) as u64 <= max_storage
        {
            FORECAST_WORDS
        } else {
            0
        };
        let working = std::array::from_fn(|i| {
            let bytes = original[i].size() as usize + if i == 3 { 4 * extra } else { 0 };
            storage(raw, "large mutable source state", bytes, none)
        });
        let [pos, tri, edge, marks, bounds] = &working;
        let state = storage(raw, "large collapse trace", 4 * history, none);
        let packed = storage(
            raw,
            "large simplified XYZ",
            12 * v,
            wgpu::BufferUsages::VERTEX,
        );
        let indices = storage(
            raw,
            "large simplified faces",
            12 * f,
            wgpu::BufferUsages::INDEX,
        );
        let report = storage(raw, "large complete report", 4 * report_words, none);
        let temp = storage(raw, "large report scratch", 4 * temp_words, none);
        let rec = storage(raw, "large edge scores", 32 * e, none);
        let q = storage(raw, "large quadrics", 80 * v, none);
        let disp = storage(raw, "large source displacements", 8 * v, none);
        let remap = storage(
            raw,
            "large source order scan",
            4 * (v + f + v.div_ceil(256) + f.div_ceil(256)),
            none,
        );
        let config = uniform(device, &[v as u32, e as u32, f as u32, n as u32])?;
        let (vp, [cut, longest, norm]) = vertex_program();
        let (ep, [first, second, a, b, c, d, nq, k, pc, pe]) = edge_program();
        let vu = uniform(
            device,
            &uniform_words(
                [
                    v as u32,
                    e as u32,
                    (64 * v.div_ceil(64)) as u32,
                    cut,
                    0,
                    vp.len() as u32,
                    longest,
                    norm,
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
        )?;
        let eu = uniform(
            device,
            &uniform_words(
                [
                    v as u32,
                    e as u32,
                    (64 * layout.groups) as u32,
                    first,
                    second,
                    ep.len() as u32,
                    a,
                    b,
                    c,
                    d,
                    nq,
                    k,
                    pc,
                    pe,
                    0,
                    0,
                ],
                &ep,
            ),
        )?;
        let shader = |label, code: &'static str| {
            raw.kept_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(code.into()),
            })
        };
        macro_rules! soft {
            ($file:literal) => {
                concat!(
                    include_str!("../../shaders/gpu_softf64.wgsl"),
                    "\n",
                    include_str!($file)
                )
            };
        }
        let sm = shader(
            "large edge scoring",
            soft!("../../shaders/gpu_simplify_large_score.wgsl"),
        );
        let am = shader(
            "large sparse collapse",
            if REFINE {
                concat!(
                    include_str!("../../shaders/gpu_softf64.wgsl"),
                    "\n",
                    include_str!("../../shaders/gpu_simplify_large_advance.wgsl"),
                    "\n",
                    include_str!("../../shaders/gpu_simplify_large_refine.wgsl"),
                )
            } else {
                concat!(
                    include_str!("../../shaders/gpu_softf64.wgsl"),
                    "\n",
                    include_str!("../../shaders/gpu_simplify_large_advance.wgsl"),
                    "\nfn refine_geometry(f: vec3<u32>, lo: u32, hi: u32, p: vec3<u32>) -> u32 { return 3u; }",
                )
            },
        );
        let rm = shader(
            "large full report",
            soft!("../../shaders/gpu_simplify_large_report.wgsl"),
        );
        let cm = shader(
            "large retired key classifier",
            include_str!("../../shaders/gpu_simplify_large_classify.wgsl"),
        );
        let classifier = pipeline(raw, &cm, "classify");
        let initial_vertices = slabs(
            device,
            &pipeline(raw, &sm, "vertex_quadrics"),
            &[
                (0, &vu),
                (1, pos),
                (2, tri),
                (3, asset.vertex_incident_offset_buffer()),
                (4, asset.vertex_incident_triangle_buffer()),
                (5, &q),
            ],
            (v, 8192, 13, 0),
            true,
        )?;
        let initial_edges = slabs(
            device,
            &pipeline(raw, &sm, "resident_edge_costs"),
            &[
                (0, &eu),
                (1, pos),
                (6, edge),
                (7, &q),
                (9, &rec),
                (10, marks),
            ],
            (e, 8192, 13, 0),
            true,
        )?;
        let dirty = bind(
            raw,
            &pipeline(raw, &sm, "score_dirty_groups"),
            &[
                (0, &eu),
                (1, pos),
                (6, edge),
                (7, &q),
                (9, &rec),
                (10, marks),
                (11, bounds),
            ],
            1,
        );
        let tp = pipeline(raw, &sm, "tournament");
        let mut tree = Vec::new();
        for full in [true, false] {
            for (level, children) in [layout.groups, layout.upper[0], layout.upper[1]]
                .into_iter()
                .enumerate()
            {
                let meta = uniform(device, &[level as u32, full as u32, children as u32, 0])?;
                tree.push(bind(
                    raw,
                    &tp,
                    &[
                        (0, &eu),
                        (1, pos),
                        (6, edge),
                        (9, &rec),
                        (10, marks),
                        (11, bounds),
                        (12, &meta),
                    ],
                    children.div_ceil(64),
                ));
            }
        }
        // The upper tail of the temporary face list is free between
        // transitions. A visit that reaches it invalidates every cached
        // score. Smaller meshes keep the same batched ordered fallback.
        let forecasts = if f >= FORECAST_WORDS || extra != 0 {
            let select = bind(
                raw,
                &pipeline(raw, &am, "sample_leaves"),
                &[
                    (0, &config),
                    (1, pos),
                    (3, edge),
                    (4, &rec),
                    (6, &state),
                    (7, marks),
                    (10, bounds),
                ],
                64,
            );
            let rank = bind(
                raw,
                &pipeline(raw, &am, "rank_forecasts"),
                &[
                    (0, &config),
                    (1, pos),
                    (2, tri),
                    (3, edge),
                    (4, &rec),
                    (5, &q),
                    (6, &state),
                    (7, marks),
                    (10, bounds),
                ],
                128,
            );
            let mut score = bind(
                raw,
                &pipeline(raw, &am, "score_samples"),
                &[(0, &config), (1, pos), (5, &q), (7, marks)],
                32,
            );
            score.dispatch.1 = 12;
            Some([select, rank, score])
        } else {
            None
        };
        let advance = bind(
            raw,
            &pipeline(raw, &am, "advance"),
            &[
                (0, &config),
                (1, pos),
                (2, tri),
                (3, edge),
                (4, &rec),
                (5, &q),
                (6, &state),
                (7, marks),
                (10, bounds),
            ],
            1,
        );
        let rounds = (n + 1).next_power_of_two().trailing_zeros();
        let last = rounds % 2;
        let final_cfg = uniform(device, &[0, 0, 0, last])?;
        let mut suffix = vec![bind(
            raw,
            &pipeline(raw, &am, "start_suffix"),
            &[(6, &state), (10, bounds), (11, &final_cfg)],
            1,
        )];
        let scan = pipeline(raw, &am, "suffix_max");
        for j in 0..rounds {
            let cfg = uniform(device, &[1 << j, j % 2, 1 - j % 2, last])?;
            suffix.push(bind(
                raw,
                &scan,
                &[(0, &config), (10, bounds), (11, &cfg)],
                (n + 1).div_ceil(64),
            ));
        }
        let mut finish = vec![
            bind(
                raw,
                &pipeline(raw, &am, "compact_blocks"),
                &[(0, &config), (1, pos), (2, tri), (6, &state), (12, &remap)],
                v.max(f).div_ceil(256).div_ceil(64),
            ),
            bind(
                raw,
                &pipeline(raw, &am, "compact_offsets"),
                &[(0, &config), (6, &state), (12, &remap)],
                1,
            ),
            bind(
                raw,
                &pipeline(raw, &am, "compact_emit"),
                &[
                    (0, &config),
                    (1, pos),
                    (2, tri),
                    (6, &state),
                    (8, &packed),
                    (9, &indices),
                    (12, &remap),
                ],
                v.max(f).div_ceil(64),
            ),
        ];
        let reports = [v, n, v, n, v, v, v, f, f]
            .into_iter()
            .map(|x| x.div_ceil(2048))
            .sum::<usize>()
            + v.max(f).div_ceil(4096)
            + v.max(f).max(n).div_ceil(1024)
            + (16 + 12 * (v + f)).div_ceil(64 * 512);
        finish
            .try_reserve_exact(reports)
            .map_err(|_| GpuMeshAssetError::Allocation {
                resource: "large ordered report dispatches",
            })?;
        let rp = uniform(device, &report_program())?;
        let maps = pipeline(raw, &rm, "report_maps");
        for (phase, items) in [v, n, v, n, v, v, v, f, f].into_iter().enumerate() {
            finish.extend(slabs(
                device,
                &maps,
                &[(0, &config), (5, &state), (6, &report), (7, &temp)],
                (items, 2048, 10, phase as u32),
                false,
            )?);
        }
        finish.extend(slabs(
            device,
            &pipeline(raw, &rm, "report_terms"),
            &[
                (0, &config),
                (1, &original[0]),
                (2, &original[1]),
                (3, &packed),
                (4, &indices),
                (5, &state),
                (6, &report),
                (7, &temp),
                (8, &rp),
                (9, &disp),
            ],
            (v.max(f), 4096, 10, 0),
            true,
        )?);
        finish.extend(slabs(
            device,
            &pipeline(raw, &rm, "report_totals"),
            &[
                (0, &config),
                (5, &state),
                (6, &report),
                (7, &temp),
                (9, &disp),
            ],
            (v.max(f).max(n), 1024, 10, 0),
            false,
        )?);
        finish.extend(slabs(
            device,
            &pipeline(raw, &rm, "report_fingerprint"),
            &[
                (3, &packed),
                (4, &indices),
                (5, &state),
                (6, &report),
                (7, &temp),
            ],
            ((16 + 12 * (v + f)).div_ceil(64), 512, 10, 0),
            false,
        )?);
        let indirect = raw.create_buffer(&wgpu::BufferDescriptor {
            label: Some("large dirty dispatch arguments"),
            size: 12,
            usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.check_device()?;
        Ok(GpuPreparedLargeResidentSimplifier {
            device: self.clone(),
            source_position: asset.position_buffer().clone(),
            generations: asset.generations(),
            vertices: v,
            faces: f,
            collapses: n,
            batch_keys,
            layout,
            original,
            working,
            state,
            packed,
            indices,
            report,
            temp,
            config,
            indirect,
            initial_vertices,
            initial_edges,
            dirty,
            tree,
            advance,
            forecasts,
            suffix,
            classifier,
            finish,
        })
    }
}

impl GpuPreparedLargeResidentSimplifier {
    fn indirect_step(&self, encoder: &mut wgpu::CommandEncoder, step: &Step, offset: usize) {
        encoder.copy_buffer_to_buffer(&self.working[4], 4 * offset as u64, &self.indirect, 0, 12);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        pass.set_pipeline(&step.pipeline);
        pass.set_bind_group(0, &step.bind_group, &[]);
        pass.dispatch_workgroups_indirect(&self.indirect, 0);
    }

    fn reset(&self, encoder: &mut wgpu::CommandEncoder, replay: bool) {
        for i in 0..4 {
            encoder.copy_buffer_to_buffer(
                &self.original[i],
                0,
                &self.working[i],
                0,
                self.original[i].size(),
            );
        }
        let bounds = &self.working[4];
        if replay {
            // Keep the suffix maxima and the immutable source rows. Initialize
            // all edge/vertex tags, dirty lists and tournament levels afresh.
            let begin = self.layout.vertex_tags;
            let end = self.layout.toc[7];
            encoder.clear_buffer(bounds, 4 * begin as u64, Some(4 * (end - begin) as u64));
        } else {
            encoder.copy_buffer_to_buffer(&self.original[4], 0, bounds, 0, bounds.size());
            encoder.clear_buffer(&self.report, 0, None);
            encoder.clear_buffer(&self.temp, 0, None);
        }
        encoder.clear_buffer(&self.state, 0, None);
        for step in &self.initial_vertices {
            dispatch_step(encoder, step);
        }
    }

    /// Finishes a device-resident greedy solve. The retained result provides
    /// the original compact position/index streams, events and complete report.
    /// An outstanding result borrows this prepared solver until it is released.
    pub async fn run(
        &mut self,
        asset: &GpuMeshAsset,
    ) -> GpuResidentSimplifyResult<GpuLargeResidentSimplifiedMesh<'_>> {
        if !self.device.owns_asset(asset)
            || self.source_position != *asset.position_buffer()
            || self.generations != asset.generations()
        {
            return Err(GpuResidentSimplifyError::StaleAsset);
        }
        self.device.check_device()?;
        let raw = self.device.raw_device();
        let queue = self.device.raw_queue();
        let status_buffer = scoped(&self.device, "large progress", || {
            storage(
                raw,
                "large resident progress",
                16,
                wgpu::BufferUsages::empty(),
            )
        })
        .await?;
        let header = 4 * (HEADER + EVENT * self.collapses) as u64;
        let mut retired = Vec::new();
        let mut total = 0usize;
        let mut fallback = false;
        for sweep in 0..2 {
            scoped(&self.device, "large initial dispatch", || {
                let mut enc = raw.create_command_encoder(&Default::default());
                self.reset(&mut enc, sweep == 1);
                queue.submit([enc.finish()]);
            })
            .await?;
            let mut attempts = 0;
            // Left by the breaks on the device's status; skipped when there is nothing to do.
            #[allow(clippy::while_immutable_condition)]
            while self.collapses > 0 {
                let quota = if attempts < self.collapses {
                    512.min(self.collapses - attempts)
                } else {
                    32
                };
                scoped(&self.device, "large greedy dispatch", || {
                    for start in (0..quota).step_by(32) {
                        let mut enc = raw.create_command_encoder(&Default::default());
                        if sweep == 0 {
                            if attempts == 0 {
                                for s in &self.initial_edges {
                                    dispatch_step(&mut enc, s);
                                }
                                for s in &self.tree[..3] {
                                    dispatch_step(&mut enc, s);
                                }
                            }
                            // Keep the same encoder count and progress checks.
                            // Within a progress interval the device redistributes
                            // ordered attempts across these fixed dispatches.
                            let length = (quota - start).min(32);
                            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                label: None,
                                timestamp_writes: None,
                            });
                            for _ in 0..length.div_ceil(8) {
                                if let Some(steps) = &self.forecasts {
                                    for step in steps {
                                        issue_step(&mut pass, step);
                                    }
                                }
                                issue_step(&mut pass, &self.advance);
                            }
                            attempts += length;
                        } else {
                            for _ in start..(start + 32).min(quota) {
                                if attempts == 0 {
                                    for s in &self.initial_edges {
                                        dispatch_step(&mut enc, s);
                                    }
                                    for s in &self.tree[..3] {
                                        dispatch_step(&mut enc, s);
                                    }
                                } else {
                                    self.indirect_step(&mut enc, &self.dirty, self.layout.toc[7]);
                                    self.indirect_step(
                                        &mut enc,
                                        &self.tree[3],
                                        self.layout.toc[15],
                                    );
                                    self.indirect_step(
                                        &mut enc,
                                        &self.tree[4],
                                        self.layout.toc[16],
                                    );
                                    dispatch_step(&mut enc, &self.tree[5]);
                                }
                                dispatch_step(&mut enc, &self.advance);
                                attempts += 1;
                            }
                        }
                        queue.submit([enc.finish()]);
                    }
                    let mut check = raw.create_command_encoder(&Default::default());
                    check.copy_buffer_to_buffer(&self.state, 0, &status_buffer, 0, 8);
                    check.copy_buffer_to_buffer(&self.state, header, &status_buffer, 8, 8);
                    queue.submit([check.finish()]);
                })
                .await?;
                let status = mapped_words(&self.device, &status_buffer, 4).await?;
                if status[1] as usize > self.collapses {
                    return Err(unsupported(
                        "invalid large resident accepted-collapse count",
                    ));
                }
                match status[0] {
                    0 | 1 => {}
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
                if sweep == 0 && !fallback {
                    scoped(
                        &self.device,
                        "large retired key batch",
                        || -> GpuResidentSimplifyResult<()> {
                            let records = status[2] as usize;

                            if records > self.batch_keys {
                                return Err(unsupported("invalid retired-key cursor"));
                            }
                            let bytes = 36 * records;
                            if status[3] != 0 || total + bytes > TRANSCRIPT_BYTES {
                                retired.clear();
                                fallback = true;
                                queue.write_buffer(
                                    &self.state,
                                    header + 4,
                                    bytemuck::bytes_of(&1u32),
                                );
                            } else {
                                if records > 0 {
                                    let buffer = storage(
                                        raw,
                                        "large resident retired keys",
                                        bytes,
                                        wgpu::BufferUsages::empty(),
                                    );
                                    let mut enc = raw.create_command_encoder(&Default::default());
                                    enc.copy_buffer_to_buffer(
                                        &self.state,
                                        header + 8,
                                        &buffer,
                                        0,
                                        bytes as u64,
                                    );
                                    queue.submit([enc.finish()]);
                                    retired.try_reserve(1).map_err(|_| {
                                        GpuMeshAssetError::Allocation {
                                            resource: "retired key batch table",
                                        }
                                    })?;
                                    retired.push((records, buffer));
                                    total += bytes;
                                }
                                queue.write_buffer(&self.state, header, bytemuck::bytes_of(&0u32));
                            }
                            Ok(())
                        },
                    )
                    .await??;
                }
                if status[0] == 1 || status[1] as usize == self.collapses {
                    break;
                }
            }
            if sweep == 0 {
                scoped(&self.device, "large suffix maxima", || {
                    let mut enc = raw.create_command_encoder(&Default::default());
                    for s in &self.suffix {
                        dispatch_step(&mut enc, s);
                    }
                    queue.submit([enc.finish()]);
                })
                .await?;
                if fallback {
                    continue;
                }
                scoped(&self.device, "large stale-key classification", || {
                    for (records, buffer) in &retired {
                        let s = bind(
                            raw,
                            &self.classifier,
                            &[
                                (0, &self.config),
                                (1, &self.working[4]),
                                (2, buffer),
                                (3, &self.state),
                            ],
                            records.div_ceil(64),
                        );
                        let mut enc = raw.create_command_encoder(&Default::default());
                        dispatch_step(&mut enc, &s);
                        queue.submit([enc.finish()]);
                    }
                })
                .await?;
            }
            break;
        }
        scoped(&self.device, "large complete report", || {
            for group in self.finish.chunks(64) {
                let mut enc = raw.create_command_encoder(&Default::default());
                for s in group {
                    dispatch_step(&mut enc, s);
                }
                queue.submit([enc.finish()]);
            }
        })
        .await?;
        let meta = mapped_words(&self.device, &self.state, HEADER).await?;
        let accepted = meta[1] as usize;
        if accepted > self.collapses
            || accepted > self.vertices
            || 2 * accepted >= self.faces
            || meta[8] as usize != self.vertices - accepted
            || meta[9] as usize != self.faces - 2 * accepted
            || !(meta[0] == 1 || (meta[0] == 0 && accepted == self.collapses))
        {
            return Err(unsupported("resident compaction did not complete"));
        }
        Ok(GpuLargeResidentSimplifiedMesh { owner: self, meta })
    }
}

/// A fenced, exclusively borrowed large result, with device-renderable geometry
/// and all original ordered simplification report data.
pub struct GpuLargeResidentSimplifiedMesh<'a> {
    owner: &'a mut GpuPreparedLargeResidentSimplifier,
    meta: Vec<u32>,
}
impl GpuLargeResidentSimplifiedMesh<'_> {
    /// Owning device for rendering or chaining commands on the retained buffers.
    pub fn device(&self) -> &wgpu::Device {
        self.owner.device.raw_device()
    }
    /// Ordered submission queue paired with [`Self::device`].
    pub fn queue(&self) -> &wgpu::Queue {
        self.owner.device.raw_queue()
    }
    pub fn vertex_count(&self) -> usize {
        self.meta[8] as usize
    }
    pub fn triangle_count(&self) -> usize {
        self.meta[9] as usize
    }
    pub fn position_buffer(&self) -> &wgpu::Buffer {
        &self.owner.packed
    }
    pub fn index_buffer(&self) -> &wgpu::Buffer {
        &self.owner.indices
    }
    pub fn report_buffer(&self) -> &wgpu::Buffer {
        &self.owner.report
    }
    pub fn collapse_events(&self) -> Option<wgpu::BufferSlice<'_>> {
        let n = self.meta[1] as usize;
        (n > 0).then(|| {
            self.owner
                .state
                .slice((4 * HEADER) as u64..(4 * (HEADER + EVENT * n)) as u64)
        })
    }
    /// Downloads and decodes the already-computed resident result.
    pub async fn download(self) -> GpuResidentSimplifyResult<MeshSimplifyResult> {
        let o = &self.owner;
        let vx = mapped_words(&o.device, &o.packed, 3 * self.vertex_count()).await?;
        let mut pos = Vec::new();
        pos.try_reserve_exact(self.vertex_count())
            .map_err(|_| GpuMeshAssetError::Allocation {
                resource: "large host positions",
            })?;
        pos.extend(
            vx.chunks_exact(3)
                .map(|x| [x[0], x[1], x[2]].map(f32::from_bits)),
        );
        drop(vx);
        let ix = mapped_words(&o.device, &o.indices, 3 * self.triangle_count()).await?;
        let mut faces = Vec::new();
        faces
            .try_reserve_exact(self.triangle_count())
            .map_err(|_| GpuMeshAssetError::Allocation {
                resource: "large host faces",
            })?;
        faces.extend(ix.chunks_exact(3).map(|x| [x[0], x[1], x[2]]));
        drop(ix);
        let report = mapped_words(
            &o.device,
            &o.report,
            crate::simplify::resident_report::word_count(o.vertices, o.faces),
        )
        .await?;
        Ok(crate::simplify::resident_report::decode_with_limit(
            &report, pos, faces, LIMIT,
        )?)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn oversized_host_storage_reports_typed_allocation() {
        assert!(matches!(
            zeros(usize::MAX),
            Err(GpuResidentSimplifyError::Gpu(
                GpuMeshAssetError::Allocation { .. }
            ))
        ));
    }
    #[test]
    fn optional_validation_error_leaves_legacy_operation_usable() {
        let device = match pollster::block_on(GpuMeshDevice::request_with_backends(
            wgpu::Backends::VULKAN,
        )) {
            Ok(d) => d,
            Err(GpuMeshAssetError::AdapterUnavailable) => return,
            Err(e) => panic!("{e}"),
        };
        let raw = device.raw_device();
        let failed = pollster::block_on(scoped(&device, "oversized validation probe", || {
            raw.create_buffer(&wgpu::BufferDescriptor {
                label: Some("over maximum buffer size"),
                size: device.raw_limits().max_buffer_size + 4,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        }));
        assert!(matches!(
            failed,
            Err(GpuResidentSimplifyError::Gpu(GpuMeshAssetError::Execution(
                _
            )))
        ));
        let mesh = crate::primitives::deformed_sphere(1., 32, 16).unwrap();
        let asset = device.prepare_mesh(&mesh).unwrap();
        let options = MeshSimplifyOptions::triangle_ratio(0.5);
        let mut stock = device
            .prepare_resident_simplifier(&asset, &mesh, options)
            .unwrap();
        assert_eq!(
            pollster::block_on(stock.run(&asset))
                .unwrap()
                .triangle_count(),
            480
        );
    }
}
