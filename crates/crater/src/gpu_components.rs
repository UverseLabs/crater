//! GPU-resident connected triangle components of a [`GpuMeshAsset`] with
//! the exact labels of [`crate::MeshComponents::analyze`]: component IDs in
//! order of each component's lowest triangle index, edge connectivity over
//! every non-collapsed edge (non-manifold edges join all their triangles) or
//! vertex connectivity over shared vertices. It uses the asset's resident
//! incidence (`gpu_components.wgsl`); labels and per-component triangle
//! counts stay on the GPU until downloaded.
use futures_channel::oneshot;

use crate::ComponentConnectivity;
use crate::gpu_asset::{GpuMeshAsset, GpuMeshAssetError, GpuMeshAssetResult, GpuMeshDevice};

/// Triangles per root-counting block (`BLOCK` in the shader).
const BLOCK: usize = 1024;
/// Largest block count `scan_blocks` handles in one 256-thread workgroup
/// (each thread scans a contiguous run; any count works, this bounds its
/// sequential part).
const MAX_BLOCKS: usize = 1 << 22;
/// Sources of at most this many triangles run every stage in one workgroup
/// (`SMALL_TRIANGLES` in the shader).
const SMALL_TRIANGLES: usize = 4096;

/// Downloaded component analysis.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuComponentLabels {
    /// Component of every source triangle, as `MeshComponents::triangle_components`.
    pub triangle_components: Vec<u32>,
    /// Triangles per component.
    pub component_sizes: Vec<u32>,
}

impl GpuComponentLabels {
    pub fn component_count(&self) -> usize {
        self.component_sizes.len()
    }
}

/// Entry point, its (binding, buffer) entries and workgroup counts.
type PassSpec<'a> = (&'a str, Vec<(u32, &'a wgpu::Buffer)>, (u32, u32));

struct Pass {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    dispatch: (u32, u32),
}

/// Reusable component buffers and passes for one asset and connectivity.
pub struct GpuPreparedComponents {
    device: GpuMeshDevice,
    triangle_count: usize,
    labels: wgpu::Buffer,
    block_roots: wgpu::Buffer,
    sizes: wgpu::Buffer,
    count_readback: wgpu::Buffer,
    passes: Vec<Pass>,
    emit_packed: bool,
    label_pack: Option<LabelPack>,
    /// The source mesh and connectivity of a mesh small enough for the
    /// host-emit route (see [`COMPONENTS_HOST_ROUTE_MAX_TRIANGLES`]).
    host_mesh: Option<(crate::Mesh, ComponentConnectivity)>,
    /// Whether an eligible source takes the host route (default on).
    host_route: bool,
}

/// Up to this many triangles a [`crate::gpu_host_emit::GpuHostEmitter`]
/// frame of the components computes the labels on the CPU
/// ([`crate::MeshComponents::analyze`], whose labels the GPU reproduces
/// exactly), where one GPU submit-and-map round trip costs more than the
/// whole CPU analysis. `CRATER_HOST_EMIT_CPU_MAX_TRIANGLES` overrides it
/// at preparation.
pub const COMPONENTS_HOST_ROUTE_MAX_TRIANGLES: usize = 4096;

fn dispatch(limits: &wgpu::Limits, groups: usize) -> GpuMeshAssetResult<(u32, u32)> {
    let max = limits.max_compute_workgroups_per_dimension as usize;
    let x = groups.clamp(1, max);
    let y = groups.div_ceil(x).max(1);
    if y > max {
        return Err(GpuMeshAssetError::DeviceLimit {
            resource: "component dispatch dimensions",
            required: y as u64,
            limit: max as u64,
        });
    }
    Ok((x as u32, y as u32))
}

impl GpuMeshDevice {
    /// Prepares component analysis of `asset`'s fixed topology.
    pub fn prepare_components(
        &self,
        asset: &GpuMeshAsset,
        connectivity: ComponentConnectivity,
    ) -> GpuMeshAssetResult<GpuPreparedComponents> {
        self.check_device()?;
        let triangle_count = asset.triangle_count();
        if triangle_count == 0 {
            return Err(GpuMeshAssetError::EmptyTopology);
        }
        let blocks = triangle_count.div_ceil(BLOCK);
        if blocks > MAX_BLOCKS || u32::try_from(triangle_count).is_err() {
            return Err(GpuMeshAssetError::IndexCapacity);
        }
        let limits = self.raw_limits();
        let device = self.raw_device();
        let storage = |label, size: u64, extra| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE | extra,
                mapped_at_creation: false,
            })
        };
        let words = triangle_count as u64 * 4;
        let copy = wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let parent = storage(
            "BoolCompute component parents",
            words,
            wgpu::BufferUsages::empty(),
        );
        let labels = storage("BoolCompute component labels", words, copy);
        let sizes = storage("BoolCompute component sizes", words, copy);
        let block_roots = storage(
            "BoolCompute component block roots",
            (blocks as u64 + 1) * 4,
            copy,
        );
        let count_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute component count readback"),
            size: 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU components shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gpu_components.wgsl").into()),
        });
        let triangles = dispatch(limits, triangle_count.div_ceil(256))?;
        let edge_buffers = [(1, asset.edge_buffer()), (2, asset.edge_incident_buffer())];
        let vertex_buffers = [
            (3, asset.vertex_incident_offset_buffer()),
            (4, asset.vertex_incident_triangle_buffer()),
            (8, asset.triangle_buffer()),
        ];
        let specs: Vec<PassSpec<'_>> = if triangle_count <= SMALL_TRIANGLES {
            let mut buffers = vec![(0, &parent), (5, &labels), (6, &block_roots), (7, &sizes)];
            let entry_point = match connectivity {
                ComponentConnectivity::Edge => {
                    buffers.extend(edge_buffers);
                    "small_edges"
                }
                ComponentConnectivity::Vertex => {
                    buffers.extend(vertex_buffers);
                    "small_vertices"
                }
            };
            vec![(entry_point, buffers, (1, 1))]
        } else {
            let union: PassSpec<'_> = match connectivity {
                ComponentConnectivity::Edge => (
                    "union_edges",
                    [(0, &parent)].into_iter().chain(edge_buffers).collect(),
                    dispatch(limits, asset.incidence().edges().len().div_ceil(256))?,
                ),
                ComponentConnectivity::Vertex => (
                    "union_vertices",
                    [(0, &parent)].into_iter().chain(vertex_buffers).collect(),
                    triangles,
                ),
            };
            vec![
                ("init", vec![(0, &parent), (7, &sizes)], triangles),
                union,
                ("flatten", vec![(0, &parent), (5, &labels)], triangles),
                (
                    "count_roots",
                    vec![(5, &labels), (6, &block_roots)],
                    dispatch(limits, blocks)?,
                ),
                ("scan_blocks", vec![(6, &block_roots)], (1, 1)),
                (
                    "rank_roots",
                    vec![(0, &parent), (5, &labels), (6, &block_roots)],
                    dispatch(limits, blocks)?,
                ),
                (
                    "relabel",
                    vec![(0, &parent), (5, &labels), (7, &sizes)],
                    triangles,
                ),
            ]
        };
        let passes = specs
            .into_iter()
            .map(|(entry_point, buffers, dispatch)| {
                let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("BoolCompute GPU components pipeline"),
                    layout: None,
                    module: &shader,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    cache: None,
                });
                let entries: Vec<_> = buffers
                    .iter()
                    .map(|&(binding, buffer)| wgpu::BindGroupEntry {
                        binding,
                        resource: buffer.as_entire_binding(),
                    })
                    .collect();
                let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("BoolCompute GPU components bind group"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &entries,
                });
                Pass {
                    pipeline,
                    bind_group,
                    dispatch,
                }
            })
            .collect();
        Ok(GpuPreparedComponents {
            device: self.clone(),
            triangle_count,
            labels,
            block_roots,
            sizes,
            count_readback,
            passes,
            emit_packed: true,
            label_pack: None,
            host_mesh: crate::gpu_host_emit::sealed::host_route_fits(
                triangle_count,
                COMPONENTS_HOST_ROUTE_MAX_TRIANGLES,
            )
            .then(|| crate::Mesh::new(asset.positions().to_vec(), asset.triangles().to_vec()).ok())
            .flatten()
            .map(|mesh| (mesh, connectivity)),
            host_route: true,
        })
    }
}

impl GpuPreparedComponents {
    /// Records the members' passes stage by stage in one compute pass (the
    /// members' buffers are disjoint), then each member's count copy.
    fn encode(members: &[&GpuPreparedComponents], encoder: &mut wgpu::CommandEncoder) {
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU components"),
                timestamp_writes: None,
            });
            let stages = members.iter().map(|m| m.passes.len()).max().unwrap_or(0);
            for stage in 0..stages {
                for step in members.iter().filter_map(|m| m.passes.get(stage)) {
                    pass.set_pipeline(&step.pipeline);
                    pass.set_bind_group(0, &step.bind_group, &[]);
                    pass.dispatch_workgroups(step.dispatch.0, step.dispatch.1, 1);
                }
            }
        }
        for member in members {
            let count_offset = (member.block_roots.size() - 4) as wgpu::BufferAddress;
            encoder.copy_buffer_to_buffer(
                &member.block_roots,
                count_offset,
                &member.count_readback,
                0,
                4,
            );
        }
    }

    /// Labels every triangle into the resident buffers, in one submission.
    pub fn analyze_resident(&mut self) -> GpuMeshAssetResult<GpuResidentComponents<'_>> {
        self.device.check_device()?;
        let mut encoder =
            self.device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU components"),
                });
        Self::encode(&[&*self], &mut encoder);
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentComponents {
            batch: self,
            submission: Some(submission),
            component_count: None,
        })
    }

    /// Several analyses (each its own asset) in ONE submission.
    pub fn analyze_resident_group<'a>(
        members: impl IntoIterator<Item = &'a mut GpuPreparedComponents>,
    ) -> GpuMeshAssetResult<Vec<GpuResidentComponents<'a>>> {
        let members: Vec<_> = members.into_iter().collect();
        let Some(first) = members.first() else {
            return Ok(Vec::new());
        };
        let device = first.device.clone();
        device.check_device()?;
        if let Some(index) = members
            .iter()
            .position(|member| !member.device.same_device(&device))
        {
            return Err(GpuMeshAssetError::ForeignGroupMember { index });
        }
        let mut encoder =
            device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU component group"),
                });
        let views: Vec<&GpuPreparedComponents> = members.iter().map(|m| &**m).collect();
        Self::encode(&views, &mut encoder);
        let submission = device.raw_queue().submit([encoder.finish()]);
        Ok(members
            .into_iter()
            .map(|batch| GpuResidentComponents {
                batch,
                submission: Some(submission.clone()),
                component_count: None,
            })
            .collect())
    }

    /// Uploads CPU labels (`MeshComponents::triangle_components`) and sizes
    /// into the same resident buffers, for a same-destination A/B.
    pub fn upload_cpu_components_resident(
        &mut self,
        triangle_components: &[u32],
        component_sizes: &[u32],
    ) -> GpuMeshAssetResult<GpuResidentComponents<'_>> {
        self.device.check_device()?;
        if triangle_components.len() != self.triangle_count
            || component_sizes.len() > self.triangle_count
        {
            return Err(GpuMeshAssetError::Execution(
                "component upload does not match the triangle count".into(),
            ));
        }
        let queue = self.device.raw_queue();
        queue.write_buffer(&self.labels, 0, bytemuck::cast_slice(triangle_components));
        queue.write_buffer(&self.sizes, 0, bytemuck::cast_slice(component_sizes));
        let count_offset = self.block_roots.size() - 4;
        queue.write_buffer(
            &self.block_roots,
            count_offset,
            &(component_sizes.len() as u32).to_le_bytes(),
        );
        let mut encoder = self
            .device
            .raw_device()
            .create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.block_roots, count_offset, &self.count_readback, 0, 4);
        let submission = queue.submit([encoder.finish()]);
        Ok(GpuResidentComponents {
            batch: self,
            submission: Some(submission),
            component_count: None,
        })
    }
}

/// Resident labels ([`Self::labels_buffer`]) and sizes once complete.
pub struct GpuResidentComponents<'a> {
    batch: &'a mut GpuPreparedComponents,
    submission: Option<wgpu::SubmissionIndex>,
    component_count: Option<u32>,
}

impl GpuResidentComponents<'_> {
    /// u32 component per source triangle.
    pub fn labels_buffer(&self) -> &wgpu::Buffer {
        &self.batch.labels
    }

    /// u32 triangle count per component (the first `component_count`).
    pub fn sizes_buffer(&self) -> &wgpu::Buffer {
        &self.batch.sizes
    }

    /// Waits and reads the component count (a 4-byte fence).
    pub async fn wait_retain(&mut self) -> GpuMeshAssetResult<u32> {
        if let Some(count) = self.component_count {
            return Ok(count);
        }
        let bytes = read(
            &self.batch.device,
            &self.batch.count_readback,
            4,
            self.submission.take(),
        )
        .await?;
        let count = u32::from_le_bytes(bytes[..4].try_into().expect("four bytes"));
        self.component_count = Some(count);
        Ok(count)
    }

    pub async fn download(mut self) -> GpuMeshAssetResult<GpuComponentLabels> {
        let count = self.wait_retain().await? as usize;
        let device = &self.batch.device;
        let label_bytes = self.batch.triangle_count as u64 * 4;
        let size_bytes = (count as u64 * 4).max(4);
        let readback = device.raw_device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute component readback"),
            size: label_bytes + size_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device
            .raw_device()
            .create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.batch.labels, 0, &readback, 0, label_bytes);
        encoder.copy_buffer_to_buffer(&self.batch.sizes, 0, &readback, label_bytes, size_bytes);
        let submission = device.raw_queue().submit([encoder.finish()]);
        let bytes = read(
            device,
            &readback,
            label_bytes + size_bytes,
            Some(submission),
        )
        .await?;
        let words: &[u32] = bytemuck::cast_slice(&bytes);
        let triangle_count = self.batch.triangle_count;
        Ok(GpuComponentLabels {
            triangle_components: words[..triangle_count].to_vec(),
            component_sizes: words[triangle_count..triangle_count + count].to_vec(),
        })
    }
}

async fn read(
    device: &GpuMeshDevice,
    buffer: &wgpu::Buffer,
    size: u64,
    submission: Option<wgpu::SubmissionIndex>,
) -> GpuMeshAssetResult<Vec<u8>> {
    let slice = buffer.slice(..size);
    let (sender, receiver) = oneshot::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    // Without a submission (a retry after a failed wait) still poll, so
    // the new mapping callback fires.
    #[cfg(not(target_arch = "wasm32"))]
    match submission {
        Some(submission) => device.finish_polled(submission)?,
        None => {
            device
                .raw_device()
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        }
    }
    #[cfg(target_arch = "wasm32")]
    let _ = submission;
    let mapped = receiver
        .await
        .map_err(|_| GpuMeshAssetError::Execution("component map callback dropped".into()))?;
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

impl crate::gpu_host_emit::sealed::EmitSource for GpuPreparedComponents {
    type Params = ();
    type Output = GpuComponentLabels;
    type Error = GpuMeshAssetError;

    fn emit_device(&self) -> &GpuMeshDevice {
        &self.device
    }

    fn emit_prepare(&mut self, (): ()) -> GpuMeshAssetResult<()> {
        self.ensure_label_pack();
        Ok(())
    }

    fn emit_stage_count(&self) -> usize {
        self.passes.len() + self.label_pack.as_ref().map_or(0, |pack| pack.passes.len())
    }

    fn emit_stage(&self, pass: &mut wgpu::ComputePass<'_>, stage: usize, _group: usize) {
        if let Some(index) = stage.checked_sub(self.passes.len()) {
            let pack = self.label_pack.as_ref().expect("label pack stage");
            let (pipeline, bindings, groups) = &pack.passes[index];
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bindings, &[]);
            pass.dispatch_workgroups(groups[0], groups[1], 1);
            return;
        }
        let step = &self.passes[stage];
        pass.set_pipeline(&step.pipeline);
        pass.set_bind_group(0, &step.bind_group, &[]);
        pass.dispatch_workgroups(step.dispatch.0, step.dispatch.1, 1);
    }

    fn emit_status(&self) -> crate::gpu_host_emit::sealed::Region<'_> {
        (&self.block_roots, self.block_roots.size() - 4, 4)
    }

    fn emit_count(&self, status: &[u32]) -> GpuMeshAssetResult<u64> {
        let count = u64::from(status[0]);
        if count > self.triangle_count as u64 {
            return Err(GpuMeshAssetError::Execution(
                "component count exceeds the triangle count".into(),
            ));
        }
        Ok(count)
    }

    fn emit_initial_hint(&self) -> u64 {
        256
    }

    fn emit_max_hint(&self) -> u64 {
        self.triangle_count as u64
    }

    /// Labels, then the first `hint` sizes. Every label is below the count,
    /// so a frame whose count fits its hint holds labels below the hint: up
    /// to 256 (65536) components the packed u8 (u16) copy of the labels is
    /// emitted, otherwise one word per triangle.
    fn emit_regions(&self, hint: u64) -> Vec<crate::gpu_host_emit::sealed::Region<'_>> {
        let n = self.triangle_count as u64;
        let labels = match (&self.label_pack, label_width(hint)) {
            (Some(pack), 1) => (&pack.packed, 0, n.div_ceil(4) * 4),
            (Some(pack), 2) => (&pack.packed, pack.u16_base * 4, n.div_ceil(2) * 4),
            _ => (&self.labels, 0, n * 4),
        };
        vec![labels, (&self.sizes, 0, hint * 4)]
    }

    fn emit_decode(
        &self,
        _status: &[u32],
        count: u64,
        hint: u64,
        payload: &[u32],
    ) -> GpuMeshAssetResult<GpuComponentLabels> {
        use crate::gpu_host_emit::{decode_words, parallel_fill};
        let n = self.triangle_count;
        let width = if self.label_pack.is_some() { label_width(hint) } else { 4 };
        let words = (n * width).div_ceil(4);
        let triangle_components = match width {
            1 | 2 => {
                let bytes: &[u8] = bytemuck::cast_slice(&payload[..words]);
                parallel_fill(n, 1 << 15, |first, out: &mut [u32]| {
                    for (k, slot) in out.iter_mut().enumerate() {
                        let at = (first + k) * width;
                        *slot = if width == 1 {
                            u32::from(bytes[at])
                        } else {
                            u32::from(u16::from_le_bytes([bytes[at], bytes[at + 1]]))
                        };
                    }
                })?
            }
            _ => decode_words(&payload[..n])?,
        };
        Ok(GpuComponentLabels {
            triangle_components,
            component_sizes: payload[words..words + count as usize].to_vec(),
        })
    }

    /// [`Self::emit_decode`] into reused label and size vectors.
    fn emit_decode_into(
        &self,
        _status: &[u32],
        count: u64,
        hint: u64,
        payload: &[u32],
        output: &mut GpuComponentLabels,
    ) -> GpuMeshAssetResult<()> {
        use crate::gpu_host_emit::{fill_into, map_into};
        let n = self.triangle_count;
        let width = if self.label_pack.is_some() { label_width(hint) } else { 4 };
        let words = (n * width).div_ceil(4);
        match width {
            1 | 2 => {
                let bytes: &[u8] = bytemuck::cast_slice(&payload[..words]);
                fill_into(n, 1 << 15, &mut output.triangle_components, |first, out| {
                    for (k, slot) in out.iter_mut().enumerate() {
                        let at = (first + k) * width;
                        *slot = if width == 1 {
                            u32::from(bytes[at])
                        } else {
                            u32::from(u16::from_le_bytes([bytes[at], bytes[at + 1]]))
                        };
                    }
                })?
            }
            _ => map_into(&payload[..n], &mut output.triangle_components, |&word| word)?,
        }
        output.component_sizes.clear();
        output
            .component_sizes
            .extend_from_slice(&payload[words..words + count as usize]);
        Ok(())
    }

    fn emit_host_eligible(&self, (): ()) -> bool {
        self.host_route && self.host_mesh.is_some()
    }

    fn emit_host(
        &self,
        (): (),
        into: Option<&mut GpuComponentLabels>,
    ) -> GpuMeshAssetResult<Option<GpuComponentLabels>> {
        let (mesh, connectivity) = self
            .host_mesh
            .as_ref()
            .ok_or_else(|| GpuMeshAssetError::Execution("components host route above its cutoff".into()))?;
        let (labels, counts) = crate::MeshComponents::labels(mesh, *connectivity);
        let sizes = counts.into_iter().map(|count| count as u32);
        match into {
            Some(output) => {
                output.triangle_components.clear();
                output.triangle_components.extend_from_slice(&labels);
                output.component_sizes.clear();
                output.component_sizes.extend(sizes);
                Ok(None)
            }
            None => Ok(Some(GpuComponentLabels {
                triangle_components: labels,
                component_sizes: sizes.collect(),
            })),
        }
    }
}

/// Bytes per emitted label for a count hint.
fn label_width(hint: u64) -> usize {
    match hint {
        0..=256 => 1,
        257..=65536 => 2,
        _ => 4,
    }
}

/// u8 and u16 copies of the labels for the host emit
/// (`shaders/gpu_host_pack.wgsl`).
struct LabelPack {
    packed: wgpu::Buffer,
    passes: Vec<crate::gpu_host_emit::PackPass>,
    u16_base: u64,
}

impl GpuPreparedComponents {
    /// Whether host-emit frames of a source at or below
    /// [`COMPONENTS_HOST_ROUTE_MAX_TRIANGLES`] compute the labels on the CPU
    /// (the default; bit-identical) or always run on the GPU.
    pub fn set_host_emit_route(&mut self, enabled: bool) {
        self.host_route = enabled;
    }

    /// Selects the packed label emit (the default) or one word per label.
    /// Call only while no emit frame of this source is in flight.
    pub fn set_emit_packed(&mut self, packed: bool) {
        self.emit_packed = packed;
        if !packed {
            self.label_pack = None;
        }
    }

    /// Creates the label pack passes on first use; devices whose limits do
    /// not fit them emit one word per label.
    fn ensure_label_pack(&mut self) {
        use crate::gpu_host_emit::{pack_buffer, pack_fits, pack_passes};
        if !self.emit_packed || self.label_pack.is_some() {
            return;
        }
        let n = self.triangle_count as u64;
        let u16_base = n.div_ceil(4);
        let words = u16_base + n.div_ceil(2);
        if !pack_fits(&self.device, words) {
            self.emit_packed = false;
            return;
        }
        let packed = pack_buffer(&self.device, "components emit packed labels", words);
        let params = [0, n as u32, 0, 0, 0, u16_base as u32, 0, 0];
        let bindings: &[(u32, &wgpu::Buffer)] = &[(5, &self.labels), (6, &packed)];
        let passes = pack_passes(
            &self.device,
            params,
            &[("labels_u8", n.div_ceil(4), bindings), ("labels_u16", n.div_ceil(2), bindings)],
        );
        let Some(passes) = passes else {
            self.emit_packed = false;
            return;
        };
        self.label_pack = Some(LabelPack {
            packed,
            passes,
            u16_base,
        });
    }
}
