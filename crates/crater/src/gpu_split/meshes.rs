//! Uncapped split geometry, retained as two indexed meshes on the GPU.
mod contour;
mod owned;
pub use owned::GpuOwnedPlaneSplit;
use super::{GpuSplitError, Pass, dispatch, map, readback_buffer};
use crate::{
    PlaneSplitOptions, SlicePlane, SliceResult,
    gpu_asset::{GpuMeshAsset, GpuMeshAssetError, GpuMeshAssetResult, GpuMeshDevice, NeighborBuffers},
};
pub use contour::GpuSplitContourBuffers;
use wgpu::util::DeviceExt;

const SHADER: &str = concat!(
    include_str!("../shaders/gpu_softf64.wgsl"),
    "\n",
    include_str!("../shaders/gpu_split_meshes.wgsl"),
    "\n",
    include_str!("../shaders/gpu_split_contour.wgsl")
);

/// Four words per vertex (xyz binary32 and padding) and per triangle
/// (three indices and its source triangle). Only the counted prefixes are live.
pub struct GpuSplitSideBuffers {
    pub positions: wgpu::Buffer,
    pub triangles: wgpu::Buffer,
}

/// Reusable GPU storage for both sides of an uncapped plane split.
/// The operation emits positions, ordered triangle indices and source face IDs.
pub struct GpuPreparedSplitMeshes {
    device: GpuMeshDevice,
    positions: wgpu::Buffer,
    triangles: wgpu::Buffer,
    slots: wgpu::Buffer,
    uniforms: [wgpu::Buffer; 2],
    passes: [Vec<Pass>; 2],
    sides: [GpuSplitSideBuffers; 2],
    contour: GpuSplitContourBuffers,
    graph_passes: Vec<Pass>,
    groups: wgpu::Buffer,
    counts: wgpu::Buffer,
    read_counts: wgpu::Buffer,
}

/// The two exact, ordered geometry buffers. Index 0 is negative and 1 positive.
/// Use `wait_retain` to certify the complete contours before consuming output.
pub struct GpuSplitMeshPair<'a> {
    prepared: &'a mut GpuPreparedSplitMeshes,
    submission: Option<wgpu::SubmissionIndex>,
    lengths: Option<([[u32; 2]; 2], [u32; 8])>,
}

/// A complete exact plane split. The resident variant owns a completed GPU
/// submission through its prepared storage borrow. The host variant carries
/// the ordinary result when the GPU cannot certify the requested geometry.
pub enum GpuPlaneSplitOutput<'a> {
    Resident(GpuSplitMeshPair<'a>),
    Host(crate::PlaneSplit),
}

impl GpuPlaneSplitOutput<'_> {
    /// Returns the ordinary CPU result. For a resident split this transfers
    /// both live mesh buffers, every source ID and the complete device contour.
    pub async fn download(self) -> Result<crate::PlaneSplit, GpuSplitError> {
        let mut resident = match self {
            Self::Host(host) => return Ok(host),
            Self::Resident(output) => output,
        };
        let missing = || GpuMeshAssetError::Execution("uncertified plane split readback".into());
        let contour = resident.readback_contour().await?.ok_or_else(missing)?;
        let sides = resident.readback().await?.ok_or_else(missing)?;
        let [negative, positive] = sides.map(|(vertices, triangles)| {
            let source = triangles
                .iter()
                .map(|t| crate::SplitTriangleSource::Source { triangle: t[3] })
                .collect();
            let mesh = if triangles.is_empty() {
                None
            } else {
                Some(
                    crate::Mesh::new(
                        vertices.into_iter().map(|[x, y, z, _]| [x, y, z]).collect(),
                        triangles
                            .into_iter()
                            .map(|[a, b, c, _]| [a, b, c])
                            .collect(),
                    )
                    .map_err(crate::SliceError::from)?,
                )
            };
            Ok::<_, crate::SliceError>(crate::SplitMeshSide {
                mesh,
                triangle_provenance: source,
            })
        });
        Ok(crate::PlaneSplit {
            negative: negative?,
            positive: positive?,
            contour,
            capped: false,
        })
    }
}

fn buffer(device: &wgpu::Device, label: &'static str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

impl GpuMeshDevice {
    /// Prepares topology and work buffers, independent of the requested plane.
    pub fn prepare_split_meshes(
        &self,
        asset: &GpuMeshAsset,
    ) -> GpuMeshAssetResult<GpuPreparedSplitMeshes> {
        self.check_device()?;
        if !self.owns_asset(asset) {
            return Err(GpuMeshAssetError::Execution(
                "the asset belongs to another GPU device".into(),
            ));
        }
        let f = asset.triangle_count();
        // Source incidence assigns one stable key to every undirected edge.
        // Preparation transfers only the three input edge IDs of each triangle.
        let mut indices = Vec::<[u32; 4]>::new();
        indices
            .try_reserve_exact(f)
            .map_err(|_| GpuMeshAssetError::Allocation {
                resource: "plane split input edge IDs",
            })?;
        indices.resize(f, [0; 4]);
        let incidence = asset.incidence();
        for (id, edge) in incidence.edges().iter().enumerate() {
            let start = edge.incident_offset as usize;
            for item in &incidence.edge_incidents()[start..start + edge.incident_count as usize] {
                indices[item.triangle as usize][item.local_edge as usize] = id as u32;
            }
        }
        self.prepare_split_meshes_of(asset.into(), |device| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("split input edge IDs"),
                contents: bytemuck::cast_slice(&indices),
                usage: wgpu::BufferUsages::STORAGE,
            })
        })
    }

    /// The same for a mesh that may be only on the GPU. `edge_ids` gives four
    /// numbers for each triangle, the edge of each side and one without a
    /// meaning, once the sizes fit the device.
    pub(crate) fn prepare_split_meshes_of(
        &self,
        mesh: NeighborBuffers<'_>,
        edge_ids: impl FnOnce(&wgpu::Device) -> wgpu::Buffer,
    ) -> GpuMeshAssetResult<GpuPreparedSplitMeshes> {
        self.check_device()?;
        let n = mesh.vertex_count;
        let f = mesh.triangle_count;
        if f == 0 {
            return Err(GpuMeshAssetError::EmptyTopology);
        }
        let e = mesh.edge_count;
        if f > (u32::MAX as usize) / 4 || n.checked_add(e).is_none_or(|i| i >= u32::MAX as usize) {
            return Err(GpuMeshAssetError::IndexCapacity);
        }
        let keys = n + e;
        let limits = self.raw_limits();
        let largest = (keys as u64 * 16).max(f as u64 * 32);
        if largest
            > limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size)
        {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "plane split mesh storage",
                required: largest,
                limit: limits
                    .max_storage_buffer_binding_size
                    .min(limits.max_buffer_size),
            });
        }
        let workgroups = f.div_ceil(128);
        let df = dispatch(limits, workgroups)?;
        let dv = dispatch(limits, n.div_ceil(128))?;
        let device = self.raw_device();
        let make = |label, size| buffer(device, label, size);
        let edge_ids = edge_ids(device);
        let distances = make("split signed binary64 distances", n as u64 * 16);
        let polys = make("split clipped polygon keys", f as u64 * 16);
        let slots = make("split first occurrences and output IDs", keys as u64 * 4);
        let cuts = make("split edge positions", e as u64 * 16);
        let records = make("split local prefixes and masks", f as u64 * 16);
        let groups = make("split group offsets", (workgroups as u64 + 1) * 8);
        let counts = make("split output lengths", 16);
        let read_counts = readback_buffer(device, "split output count readback", 48);
        let uniforms = std::array::from_fn(|_| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("split plane and side"),
                size: 48,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let sides = std::array::from_fn(|_| GpuSplitSideBuffers {
            positions: make("split side positions", keys as u64 * 16),
            triangles: make("split side triangles and provenance", f as u64 * 32),
        });
        let specs: &[(&str, &[u32], (u32, u32))] = &[
            ("vertex_distance", &[0, 3, 11], dv),
            ("clip", &[1, 2, 3, 4, 5, 11], df),
            ("crossings", &[0, 1, 2, 3, 4, 5, 6], df),
            ("count", &[0, 4, 5, 6, 7, 8], df),
            ("group_scan", &[8], (1, 1)),
            ("scatter_vertices", &[0, 4, 5, 6, 7, 8, 9], df),
            ("scatter_faces", &[4, 5, 7, 8, 10], df),
        ];
        let pipelines: Vec<_> = specs
            .iter()
            .map(|(name, _, _)| self.kernel(SHADER, name, &[]))
            .collect();
        let passes = std::array::from_fn(|side| {
            let buffers = [
                mesh.positions,
                mesh.triangles,
                &edge_ids,
                &distances,
                &polys,
                &slots,
                &cuts,
                &records,
                &groups,
                &sides[side].positions,
                &sides[side].triangles,
                &uniforms[side],
            ];
            specs
                .iter()
                .zip(&pipelines)
                .map(|((name, used, dispatch), pipeline)| {
                    let entries: Vec<_> = used
                        .iter()
                        .map(|&binding| wgpu::BindGroupEntry {
                            binding,
                            resource: buffers[binding as usize].as_entire_binding(),
                        })
                        .collect();
                    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some(name),
                        layout: &pipeline.get_bind_group_layout(0),
                        entries: &entries,
                    });
                    Pass {
                        pipeline: pipeline.clone(),
                        bind_group,
                        dispatch: *dispatch,
                    }
                })
                .collect()
        });
        let (contour, graph_passes) =
            GpuSplitContourBuffers::prepare(self, mesh, &edge_ids, &distances)?;
        Ok(GpuPreparedSplitMeshes {
            contour,
            graph_passes,
            device: self.clone(),
            positions: mesh.positions.clone(),
            triangles: mesh.triangles.clone(),
            uniforms,
            slots,
            passes,
            sides,
            groups,
            counts,
            read_counts,
        })
    }
}

impl GpuPreparedSplitMeshes {
    /// Returns both sides, provenance, and contour, retaining every output on
    /// the device when the cut is regular and un-attributed. Otherwise the
    /// standard splitter supplies the complete result and its ordinary errors.
    pub async fn split_complete<'a>(
        &'a mut self,
        asset: &GpuMeshAsset,
        plane: SlicePlane,
        options: PlaneSplitOptions,
    ) -> Result<GpuPlaneSplitOutput<'a>, GpuSplitError> {
        if let Some(mut output) = self.split(asset, plane, options)?
            && output.wait_retain().await?.is_some()
        {
            return Ok(GpuPlaneSplitOutput::Resident(output));
        }
        let source = crate::Mesh::new_with_attributes(
            asset.positions().to_vec(),
            asset.triangles().to_vec(),
            asset.attributes().clone(),
            asset.triangle_materials().map(<[u32]>::to_vec),
        )
        .map_err(crate::SliceError::from)?;
        Ok(GpuPlaneSplitOutput::Host(crate::split_mesh_by_plane(
            &source, plane, options,
        )?))
    }

    /// Dispatches an uncapped split with explicit GPU eligibility. Returns None
    /// for requested caps, material output, or source attribute channels.
    /// The returned handle must then certify that every contour is a regular closed
    /// transverse cut. Use the general plane splitter for other geometries.
    pub fn split<'a>(
        &'a mut self,
        asset: &GpuMeshAsset,
        plane: SlicePlane,
        options: PlaneSplitOptions,
    ) -> Result<Option<GpuSplitMeshPair<'a>>, GpuSplitError> {
        self.device.check_device()?;
        crate::slice::validate_slice_options(options.slice)?;
        if asset.position_buffer() != &self.positions || asset.triangle_buffer() != &self.triangles
        {
            return Err(GpuSplitError::ForeignAsset);
        }
        if asset.triangle_materials().is_some() || asset.attributes() != &Default::default() {
            return Ok(None);
        }
        self.split_bare(plane, options)
    }

    /// [`Self::split`] of the prepared mesh, which has nothing but positions.
    pub(crate) fn split_bare(
        &mut self,
        plane: SlicePlane,
        options: PlaneSplitOptions,
    ) -> Result<Option<GpuSplitMeshPair<'_>>, GpuSplitError> {
        self.device.check_device()?;
        crate::slice::validate_slice_options(options.slice)?;
        if options.cap || options.cap_material.is_some() {
            return Ok(None);
        }
        let queue = self.device.raw_queue();
        let normal = plane.normal();
        let mut params = [0u32; 12];
        for (i, x) in normal
            .into_iter()
            .chain([plane.offset(), options.slice.tolerance.abs()])
            .enumerate()
        {
            params[i * 2] = (x.to_bits() >> 32) as u32;
            params[i * 2 + 1] = x.to_bits() as u32;
        }
        params[11] = normal
            .iter()
            .position(|&v| v == 1.0)
            .filter(|&i| (0..3).all(|j| j == i || normal[j] == 0.0))
            .map_or(3, |i| i as u32);
        let mut cmd = self
            .device
            .raw_device()
            .create_command_encoder(&Default::default());
        for side in 0..2 {
            params[10] = u32::from(side == 0);
            queue.write_buffer(&self.uniforms[side], 0, bytemuck::cast_slice(&params));
            cmd.clear_buffer(&self.slots, 0, None);
            {
                let mut pass = cmd.begin_compute_pass(&Default::default());
                for step in self.passes[side].iter().skip(side) {
                    pass.set_pipeline(&step.pipeline);
                    pass.set_bind_group(0, &step.bind_group, &[]);
                    pass.dispatch_workgroups(step.dispatch.0, step.dispatch.1, 1);
                }
            }
            cmd.copy_buffer_to_buffer(
                &self.groups,
                self.groups.size() - 8,
                &self.counts,
                side as u64 * 8,
                8,
            );
        }
        self.contour.encode(&mut cmd, &self.graph_passes);
        cmd.copy_buffer_to_buffer(&self.contour.metadata, 0, &self.read_counts, 16, 32);
        cmd.copy_buffer_to_buffer(&self.counts, 0, &self.read_counts, 0, 16);
        let submission = queue.submit([cmd.finish()]);
        Ok(Some(GpuSplitMeshPair {
            prepared: self,
            submission: Some(submission),
            lengths: None,
        }))
    }
}

impl GpuSplitMeshPair<'_> {
    /// Negative and positive side buffers in that order.
    pub fn sides(&self) -> &[GpuSplitSideBuffers; 2] {
        &self.prepared.sides
    }
    /// Two pairs (vertex count, triangle count), negative followed by positive.
    pub fn counts_buffer(&self) -> &wgpu::Buffer {
        &self.prepared.counts
    }
    /// Complete regular contour buffers; use only after successful certification.
    pub fn contour_buffers(&self) -> &GpuSplitContourBuffers {
        &self.prepared.contour
    }
    /// Waits for completion and reads twelve words of counts and diagnostics.
    /// None indicates non-transverse/open geometry or contour capacity overflow.
    pub async fn wait_retain(&mut self) -> GpuMeshAssetResult<Option<[[u32; 2]; 2]>> {
        if self.lengths.is_none() {
            let p = &self.prepared;
            let view = map(&p.device, &p.read_counts, 48, self.submission.take()).await?;
            self.lengths = Some((
                *bytemuck::from_bytes(&view[..16]),
                *bytemuck::from_bytes(&view[16..48]),
            ));
            drop(view);
            p.read_counts.unmap();
        }
        let (sides, metadata) = self.lengths.unwrap();
        let complete = metadata[0] == 0
            && metadata[4] == metadata[5]
            && metadata[5].checked_add(metadata[6]) == Some(metadata[7]);
        Ok(complete.then_some(sides))
    }
    /// Downloads and decodes the device-written complete contour. None requests
    /// the general exact splitter on an uncertified cut.
    pub async fn readback_contour(&mut self) -> GpuMeshAssetResult<Option<SliceResult>> {
        if self.wait_retain().await?.is_none() {
            return Ok(None);
        }
        let metadata = self.lengths.unwrap().1;
        Ok(Some(
            self.prepared
                .contour
                .download(&self.prepared.device, metadata)
                .await?,
        ))
    }
    /// Copies all live geometry and source triangle IDs from each resident side.
    pub async fn readback(
        mut self,
    ) -> GpuMeshAssetResult<Option<[(Vec<[f32; 4]>, Vec<[u32; 4]>); 2]>> {
        let Some(counts) = self.wait_retain().await? else {
            return Ok(None);
        };
        let p = &self.prepared;
        let mut result = std::array::from_fn(|_| (Vec::new(), Vec::new()));
        for (i, [vertices, triangles]) in counts.into_iter().enumerate() {
            if triangles == 0 {
                continue;
            }
            let v = u64::from(vertices) * 16;
            let t = u64::from(triangles) * 16;
            let staging = readback_buffer(p.device.raw_device(), "split mesh readback", v + t);
            let mut cmd = p
                .device
                .raw_device()
                .create_command_encoder(&Default::default());
            cmd.copy_buffer_to_buffer(&p.sides[i].positions, 0, &staging, 0, v);
            cmd.copy_buffer_to_buffer(&p.sides[i].triangles, 0, &staging, v, t);
            let submission = p.device.raw_queue().submit([cmd.finish()]);
            let view = map(&p.device, &staging, v + t, Some(submission)).await?;
            result[i] = (
                bytemuck::cast_slice(&view[..v as usize]).to_vec(),
                bytemuck::cast_slice(&view[v as usize..]).to_vec(),
            );
            drop(view);
            staging.unmap();
        }
        Ok(Some(result))
    }
}
