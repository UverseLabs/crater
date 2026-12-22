//! A separately prepared offset whose device format can represent ordered exact contacts.
use super::{HEADER_WORDS, STORAGE, append_node, buffer, read, split, triangle_bounds};
use crate::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crate::gpu_convex::checked_gpu_batch;
use crate::gpu_offset::GpuOffsetError;
use crate::offset::{
    OffsetError, OffsetIntersectionKind, OffsetIntersectionPolicy, PreparedMeshOffset,
};
use wgpu::{BindingType as BT, BufferBindingType as BBT, BufferUsages as U};

const FACE_TILE: u32 = 32768;
const PREDICATE_COLUMNS: u64 = 75;
const VOLUME_TILE: u32 = 32768;

fn upload<T: bytemuck::Pod>(
    gpu: &GpuMeshDevice,
    name: &'static str,
    data: &[T],
    usage: U,
) -> wgpu::Buffer {
    let bytes = bytemuck::cast_slice(data);
    let b = buffer(gpu, name, bytes.len() as u64, usage | U::COPY_DST);
    gpu.raw_queue().write_buffer(&b, 0, bytes);
    b
}

fn reserve<T>(n: usize, label: &'static str) -> Result<Vec<T>, GpuMeshAssetError> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| GpuMeshAssetError::Allocation { resource: label })?;
    Ok(v)
}

fn layout(gpu: &GpuMeshDevice, readonly: &[bool]) -> wgpu::BindGroupLayout {
    let entries: Vec<_> = readonly
        .iter()
        .enumerate()
        .map(|(i, &read_only)| wgpu::BindGroupLayoutEntry {
            binding: i as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: BT::Buffer {
                ty: if i == 6 {
                    BBT::Uniform
                } else {
                    BBT::Storage { read_only }
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    gpu.raw_device()
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("contact offset"),
            entries: &entries,
        })
}

fn pipelines<const N: usize>(
    gpu: &GpuMeshDevice,
    layout: &wgpu::BindGroupLayout,
    code: &str,
    names: [&str; N],
) -> [wgpu::ComputePipeline; N] {
    let d = gpu.raw_device();
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("exact contact offset"),
        source: wgpu::ShaderSource::Wgsl(code.into()),
    });
    let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    names.map(|name| {
        d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(name),
            layout: Some(&layout),
            module: &module,
            entry_point: Some(name),
            compilation_options: Default::default(),
            cache: None,
        })
    })
}
fn bind<const N: usize>(
    gpu: &GpuMeshDevice,
    l: &wgpu::BindGroupLayout,
    buffers: [&wgpu::Buffer; N],
) -> wgpu::BindGroup {
    let mut i = 0;
    let entries = buffers.map(|b| {
        let binding = i;
        i += 1;
        wgpu::BindGroupEntry {
            binding,
            resource: b.as_entire_binding(),
        }
    });
    gpu.raw_device()
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("contact offset"),
            layout: l,
            entries: &entries,
        })
}
fn dispatch(
    enc: &mut wgpu::CommandEncoder,
    p: &wgpu::ComputePipeline,
    b: &wgpu::BindGroup,
    x: u32,
    y: u32,
) {
    let mut c = enc.begin_compute_pass(&Default::default());
    c.set_pipeline(p);
    c.set_bind_group(0, b, &[]);
    c.dispatch_workgroups(x, y, 1);
}

/// Owned storage for a contact-bearing surface offset. The header, vertices and triangles
/// follow the layout of `GpuCertifiedSurfaceOffset`. Word 4 is the exact contact count.
/// After the last indexed triangle come that many triples (triangle A, triangle B, kind),
/// in source-pair order. Kind 1 is Crossing, 2 DegenerateContact, 3 SharedCornerOverlap,
/// 4 SharedEdgeFold, and 5 CoincidentFacets. Nonempty contacts imply NotEmbedded.
/// Like the first certificate, successful meshes have no degenerate output facets.
pub struct GpuContactSurfaceOffset {
    gpu: GpuMeshDevice,
    data: wgpu::Buffer,
}
impl GpuContactSurfaceOffset {
    /// Device owning this result and its buffer.
    pub fn device(&self) -> &wgpu::Device {
        self.gpu.raw_device()
    }
    /// Queue for independent device consumption after the returned fence.
    pub fn queue(&self) -> &wgpu::Queue {
        self.gpu.raw_queue()
    }
    /// Complete result in separately owned storage, including all sorted contact triples.
    /// The preparation never reuses this buffer. Writes submitted by its caller are visible to later downloads.
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.data
    }
    /// Copies the already computed result to host memory.
    pub async fn read_words(&self) -> Result<Vec<u32>, GpuMeshAssetError> {
        let (st, sub) = checked_gpu_batch(&self.gpu, "contact offset readback", || {
            let st = buffer(
                &self.gpu,
                "contact offset readback",
                self.data.size(),
                U::MAP_READ | U::COPY_DST,
            );
            let mut e = self.device().create_command_encoder(&Default::default());
            e.copy_buffer_to_buffer(&self.data, 0, &st, 0, st.size());
            let sub = self.queue().submit([e.finish()]);
            (st, sub)
        })
        .await?;
        let (sender, receiver) = futures_channel::oneshot::channel();
        st.slice(..).map_async(wgpu::MapMode::Read, move |status| {
            let _ = sender.send(status);
        });
        if let Err(error) = super::super::finish_read(&self.gpu, sub, receiver).await {
            st.unmap();
            return Err(error);
        }
        let words = (|| {
            let bytes = st
                .slice(..)
                .get_mapped_range()
                .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
            let mut words = reserve(bytes.len() / 4, "contact offset downloaded words")?;
            words.extend(
                bytes
                    .chunks_exact(4)
                    .map(|word| u32::from_le_bytes(word.try_into().unwrap())),
            );
            Ok(words)
        })();
        st.unmap();
        self.gpu.check_device()?;
        words
    }
}

/// Reusable source and workspace for the optional contact-bearing resident query.
pub struct GpuPreparedContactSurfaceOffset {
    gpu: GpuMeshDevice,
    source: wgpu::Buffer,
    faces: wgpu::Buffer,
    trees: Vec<wgpu::Buffer>,
    meta: wgpu::Buffer,
    pos: wgpu::Buffer,
    terms: wgpu::Buffer,
    status: wgpu::Buffer,
    pending: wgpu::Buffer,
    signs: wgpu::Buffer,
    contacts: wgpu::Buffer,
    base_layout: wgpu::BindGroupLayout,
    base: [wgpu::ComputePipeline; 5],
    exact: wgpu::ComputePipeline,
    finish: [wgpu::ComputePipeline; 3],
    secondary: wgpu::BindGroup,
    sorting: Vec<wgpu::BindGroup>,
    nv: u32,
    nf: u32,
    exponent: u32,
    pcap: u32,
    ccap: u32,
    max_pairs: usize,
    max_contacts: usize,
    reject: bool,
}

impl PreparedMeshOffset {
    /// Prepares an additional GPU route for DiagnoseExact or RejectExact, including
    /// nonempty exact contacts. Unsupported device limits, attributes, topology, or
    /// numerical ranges return `Ok(None)`; the ordinary offset remains available.
    pub async fn try_prepare_contact_surface_gpu(
        &self,
        gpu: &GpuMeshDevice,
    ) -> Result<Option<GpuPreparedContactSurfaceOffset>, GpuOffsetError> {
        gpu.check_device()?;
        let mesh = self.source_mesh();
        let opt = self.options();
        let a = mesh.attributes();
        if !matches!(
            opt.intersections,
            OffsetIntersectionPolicy::DiagnoseExact | OffsetIntersectionPolicy::RejectExact
        ) || a.normals.is_some()
            || a.tex_coords_0.is_some()
            || a.tangents.is_some()
            || a.colors_0.is_some()
            || mesh.triangle_materials().is_some()
        {
            return Ok(None);
        }
        let Some(norm) = self.resident_surface_normals() else {
            return Ok(None);
        };
        let v = mesh.vertex_count() as u64;
        let f = mesh.triangle_count() as u64;
        let lim = gpu.raw_limits();
        let bound = lim.max_buffer_size.min(lim.max_storage_buffer_binding_size);
        if f == 0 || v > u32::MAX as u64 || f > u64::from(u32::MAX) / 4 {
            return Ok(None);
        }
        let pcap = f.clamp(64, 131072) as u32;
        let ccap = (f.clamp(64, 8192) as u32).next_power_of_two();
        let groups = f.div_ceil(64);
        let bytes = [
            v * 48,
            f * 16,
            (2 * f.div_ceil(2) - 1) * 32,
            f * 8 + groups * 5 * 16,
            PREDICATE_COLUMNS * 4 * u64::from(pcap),
            HEADER_WORDS * 4 + (v + f) * 16 + 12 * u64::from(ccap),
        ];
        if lim.max_storage_buffers_per_shader_stage < 7
            || lim.max_compute_invocations_per_workgroup < 64
            || lim.max_compute_workgroup_size_x < 64
            || lim.max_compute_workgroup_storage_size < 1024
            || u64::from(lim.max_compute_workgroups_per_dimension)
                < groups.max(v.div_ceil(64)).max(u64::from(VOLUME_TILE))
            || bytes.into_iter().any(|x| x > bound)
            || mesh
                .vertices()
                .iter()
                .flatten()
                .any(|x| !x.is_finite() || x.abs() > 4.)
            || norm
                .iter()
                .any(|n| !n.is_finite() || n.abs().max_element() > 1.00000001)
        {
            return Ok(None);
        }
        let n = v as u32;
        let f = f as u32;
        let diag = self.input_diagnostics();
        let t = &diag.topology;
        let mut meta = [0u32; 16];
        let vals = [
            t.vertex_count,
            t.triangle_count,
            t.degenerate_triangles,
            t.boundary_edges,
            t.non_manifold_edges,
            t.orientation_conflicts,
            t.unreferenced_vertices,
            diag.f64_degenerate_triangles,
            diag.exact_coordinate_duplicate_facets,
            diag.disconnected_vertex_fans,
            diag.boundary_vertices,
            diag.boundary_junction_vertices,
            diag.referenced_components,
            diag.closed_referenced_components,
        ];
        for (i, val) in vals.into_iter().enumerate() {
            let Ok(val) = u32::try_from(val) else {
                return Ok(None);
            };
            meta[i + if i >= 7 { 2 } else { 0 }] = val;
        }
        meta[7..9].copy_from_slice(&split(t.signed_volume));
        let mut sr = reserve(n as usize, "contact offset source normals")?;
        for (p, norm) in mesh.vertices().iter().zip(norm) {
            let mut row = [0u32; 12];
            row[..3].copy_from_slice(&p.map(f32::to_bits));
            row[3] = u32::from(norm.length_squared() != 0.);
            for i in 0..3 {
                row[4 + 2 * i..6 + 2 * i].copy_from_slice(&split(norm[i]));
            }
            sr.push(row);
        }
        let mut fs = reserve(f as usize, "contact offset source triangles")?;
        let mut bounds = reserve(f as usize, "contact offset source bounds")?;
        for (i, &t) in mesh.triangles().iter().enumerate() {
            fs.push([t[0], t[1], t[2], i as u32]);
            let b = triangle_bounds(mesh, t);
            bounds.push((b.min, b.max));
        }
        let mut trees = Vec::with_capacity(2);
        for region in [0..f / 2, f / 2..f] {
            if region.is_empty() {
                continue;
            }
            let mut ids = reserve(region.len(), "contact offset BVH indices")?;
            ids.extend(region);
            let mut nodes = reserve(2 * ids.len() - 1, "contact offset BVH nodes")?;
            append_node(&mut ids, &bounds, &mut nodes);
            trees.push(
                checked_gpu_batch(gpu, "contact offset BVH", || {
                    upload(gpu, "contact offset BVH", &nodes, STORAGE)
                })
                .await?,
            );
        }
        let op = checked_gpu_batch(gpu, "contact offset preparation", || {
            let source = upload(gpu, "contact offset vertices", &sr, STORAGE);
            let faces = upload(gpu, "contact offset triangles", &fs, STORAGE);
            let meta = upload(gpu, "contact offset metadata", &meta, STORAGE);
            let mk = |label, b| buffer(gpu, label, b, STORAGE | U::COPY_DST);
            let pos = mk("contact offset positions", v * 16);
            let terms = mk(
                "contact offset volume terms",
                u64::from(f) * 8 + groups * 80,
            );
            let status = mk("contact offset counts and flags", 64);
            let pending = mk("contact offset unresolved pairs", 8 * u64::from(pcap));
            let signs = mk(
                "contact offset predicate workspace",
                4 * PREDICATE_COLUMNS * u64::from(pcap),
            );
            let contacts = mk("contact offset sorted report", 16 * u64::from(ccap));
            let base_layout = layout(gpu, &[true, true, true, false, false, false, false, false]);
            let sec = layout(gpu, &[true, true, true, false, false, false, false]);
            let base = pipelines(
                gpu,
                &base_layout,
                concat!(
                    include_str!("../../shaders/gpu_softf64.wgsl"),
                    "\n",
                    include_str!("../../shaders/gpu_offset_pair_filter.wgsl"),
                    "\n",
                    include_str!("../../shaders/gpu_offset_resident.wgsl"),
                    "\n",
                    include_str!("../../shaders/gpu_offset_volume_blocks.wgsl"),
                    "\n",
                    include_str!("../../shaders/gpu_offset_contact_screen.wgsl")
                ),
                [
                    "positions",
                    "triangle_terms",
                    "classify_contacts",
                    "summarize_volume_2d",
                    "volume_from_blocks",
                ],
            );
            macro_rules! predicate_code {
                ($integer:literal) => {
                    concat!(
                        include_str!("../../shaders/gpu_offset_contact_bindings.wgsl"),
                        "\n",
                        include_str!("../../shaders/gpu_hull_surface_filter.wgsl"),
                        "\n",
                        include_str!($integer),
                        "\n",
                        include_str!("../../shaders/gpu_hull_surface_orient.wgsl"),
                        "\n",
                        include_str!("../../shaders/gpu_offset_contact_predicates.wgsl")
                    )
                };
            }
            let pred = if gpu.adapter_backend() == wgpu::Backend::Dx12 {
                predicate_code!("../../shaders/gpu_hull_surface_integer_dx12.wgsl")
            } else {
                predicate_code!("../../shaders/gpu_hull_surface_integer.wgsl")
            };
            let [exact] = pipelines(gpu, &sec, pred, ["predicates"]);
            let finish = pipelines(
                gpu,
                &sec,
                concat!(
                    include_str!("../../shaders/gpu_offset_contact_bindings.wgsl"),
                    "\n",
                    include_str!("../../shaders/gpu_offset_contact_classify.wgsl")
                ),
                ["contact_kind", "sort_contacts", "pack_contacts"],
            );
            let group = |k, j| {
                let cfg = upload(
                    gpu,
                    "contact offset comparison parameters",
                    &[pcap, ccap, k, j],
                    U::UNIFORM,
                );
                bind(
                    gpu,
                    &sec,
                    [&faces, &pos, &pending, &status, &signs, &contacts, &cfg],
                )
            };
            let secondary = group(0, 0);
            let mut sorting = Vec::new();
            let mut k = 2;
            while k <= ccap {
                let mut j = k / 2;
                while j > 0 {
                    sorting.push(group(k, j));
                    j /= 2;
                }
                k *= 2;
            }
            GpuPreparedContactSurfaceOffset {
                gpu: gpu.clone(),
                source,
                faces,
                trees,
                meta,
                pos,
                terms,
                status,
                pending,
                signs,
                contacts,
                base_layout,
                base,
                exact,
                finish,
                secondary,
                sorting,
                nv: n,
                nf: f,
                exponent: ((t.signed_volume.to_bits() >> 52) & 2047) as u32,
                pcap,
                ccap,
                max_pairs: opt.limits.maximum_candidate_pair_tests,
                max_contacts: opt.limits.maximum_retained_potential_pairs,
                reject: opt.intersections == OffsetIntersectionPolicy::RejectExact,
            }
        })
        .await?;
        Ok(Some(op))
    }
}

impl GpuPreparedContactSurfaceOffset {
    /// Runs the contact-bearing offset and fences its complete output. Numerical or workspace
    /// capacity uncertainty returns None. Computed policy/budget errors follow the ordinary CPU ordering.
    pub async fn try_surface(
        &mut self,
        distance: f64,
    ) -> Result<Option<GpuContactSurfaceOffset>, GpuOffsetError> {
        if !distance.is_finite() {
            return Err(OffsetError::NonFiniteDistance.into());
        }
        if distance.abs() > 1. / 32. {
            return Ok(None);
        }
        let gpu = &self.gpu;
        let groups = self.nf.div_ceil(64);
        let totals = groups * 5;
        let [hi, lo] = split(distance);
        let (status_read, params, sub) = checked_gpu_batch(gpu, "contact offset operation", || {
            let build = |base| {
                upload(
                    gpu,
                    "contact offset operation",
                    &[
                        hi,
                        lo,
                        self.nv,
                        self.nf,
                        0,
                        self.max_pairs.min(u32::MAX as usize) as u32,
                        self.exponent,
                        base,
                    ],
                    U::UNIFORM | U::COPY_SRC,
                )
            };
            let params = build(0);
            let g = |tree: &wgpu::Buffer, args: &wgpu::Buffer| {
                bind(
                    gpu,
                    &self.base_layout,
                    [
                        &self.source,
                        &self.faces,
                        tree,
                        &self.pos,
                        &self.status,
                        &self.terms,
                        args,
                        &self.pending,
                    ],
                )
            };
            let first = g(&self.trees[0], &params);
            let mut enc = gpu.raw_device().create_command_encoder(&Default::default());
            enc.clear_buffer(&self.status, 0, None);
            enc.clear_buffer(&self.contacts, 0, None);
            dispatch(&mut enc, &self.base[0], &first, self.nv.div_ceil(64), 1);
            dispatch(&mut enc, &self.base[1], &first, groups, 1);
            dispatch(
                &mut enc,
                &self.base[3],
                &first,
                VOLUME_TILE.min(totals),
                totals.div_ceil(VOLUME_TILE),
            );
            dispatch(&mut enc, &self.base[4], &first, 1, 1);
            for start in (0..self.nf).step_by(FACE_TILE as usize) {
                let op = build(start);
                let jobs = FACE_TILE.min(self.nf - start).div_ceil(64);
                for tree in &self.trees {
                    dispatch(&mut enc, &self.base[2], &g(tree, &op), jobs, 1);
                }
            }
            dispatch(
                &mut enc,
                &self.exact,
                &self.secondary,
                VOLUME_TILE.min(self.pcap),
                self.pcap.div_ceil(VOLUME_TILE),
            );
            dispatch(
                &mut enc,
                &self.finish[0],
                &self.secondary,
                self.pcap.div_ceil(64),
                1,
            );
            for group in &self.sorting {
                dispatch(&mut enc, &self.finish[1], group, self.ccap.div_ceil(64), 1);
            }
            dispatch(
                &mut enc,
                &self.finish[2],
                &self.secondary,
                self.ccap.div_ceil(64),
                1,
            );
            let stage = buffer(gpu, "contact offset status", 48, U::MAP_READ | U::COPY_DST);
            enc.copy_buffer_to_buffer(&self.status, 0, &stage, 0, 36);
            enc.copy_buffer_to_buffer(&self.signs, 0, &stage, 36, 12);
            let id = gpu.raw_queue().submit([enc.finish()]);
            (stage, params, id)
        })
        .await?;
        let data = read(gpu, &status_read, sub).await?;
        let word = |i: usize| u32::from_le_bytes(data[4 * i..4 * i + 4].try_into().unwrap());
        // Overflow/uncertainty declines to the original implementation. Once the counts are
        // certified, its pair budget precedes RejectExact, which precedes the retained-pair limit.
        if word(3) != 0 {
            return Ok(None);
        }
        if word(1) as usize > self.max_pairs {
            return Err(OffsetError::ResourceLimit {
                resource: "exact embedding pair tests",
                actual: self.max_pairs.saturating_add(1),
                limit: self.max_pairs,
            }
            .into());
        }
        let count = word(8);
        if self.reject && count > 0 {
            let kind = match word(11) {
                1 => OffsetIntersectionKind::Crossing,
                2 => OffsetIntersectionKind::DegenerateContact,
                3 => OffsetIntersectionKind::SharedCornerOverlap,
                4 => OffsetIntersectionKind::SharedEdgeFold,
                5 => OffsetIntersectionKind::CoincidentFacets,
                _ => return Ok(None),
            };
            return Err(OffsetError::SelfIntersection {
                triangle_a: word(9),
                triangle_b: word(10),
                kind,
            }
            .into());
        }
        if count as usize > self.max_contacts {
            return Err(OffsetError::ResourceLimit {
                resource: "retained exact intersections",
                actual: count as usize,
                limit: self.max_contacts,
            }
            .into());
        }
        let start = HEADER_WORDS * 4;
        let face_start = start + self.pos.size();
        let contacts_start = face_start + self.faces.size();
        let (out, stage, id) = checked_gpu_batch(gpu, "contact offset result", || {
            let out = buffer(
                gpu,
                "complete contact surface offset",
                contacts_start + 12 * u64::from(count),
                STORAGE | U::COPY_DST,
            );
            let mut e = gpu.raw_device().create_command_encoder(&Default::default());
            // Cleared word 3 encodes zero degenerate faces. Word 7 is reserved.
            e.clear_buffer(&out, 0, Some(start));
            e.copy_buffer_to_buffer(&self.status, 0, &out, 0, 12);
            e.copy_buffer_to_buffer(&self.status, 32, &out, 16, 4);
            e.copy_buffer_to_buffer(&self.status, 20, &out, 20, 8);
            e.copy_buffer_to_buffer(&params, 0, &out, 32, 8);
            e.copy_buffer_to_buffer(&self.meta, 0, &out, 40, 64);
            e.copy_buffer_to_buffer(&self.pos, 0, &out, start, self.pos.size());
            e.copy_buffer_to_buffer(&self.faces, 0, &out, face_start, self.faces.size());
            if count > 0 {
                e.copy_buffer_to_buffer(
                    &self.signs,
                    0,
                    &out,
                    contacts_start,
                    12 * u64::from(count),
                );
            }
            let stage = buffer(
                gpu,
                "contact offset ready fence",
                4,
                U::MAP_READ | U::COPY_DST,
            );
            e.copy_buffer_to_buffer(&out, 0, &stage, 0, 4);
            let id = gpu.raw_queue().submit([e.finish()]);
            (out, stage, id)
        })
        .await?;
        read(gpu, &stage, id).await?;
        Ok(Some(GpuContactSurfaceOffset {
            gpu: gpu.clone(),
            data: out,
        }))
    }
}
