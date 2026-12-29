//! GPU-resident exact mesh cleanup with the result of
//! [`crate::cleanup_mesh_geometry`]: exact position welding to the lowest
//! source vertex, degenerate-face removal, same- or any-winding duplicate
//! removal keeping the first surviving source triangle, and optional
//! compaction of unreferenced vertices, all in source order
//! (`gpu_mesh_cleanup.wgsl`).
//!
//! Welding and duplicate detection are hash tables over exact bit patterns
//! and stable ordered compactions, so they are exact. The f64 area test of
//! degenerate removal is certified in f32 with a conservative error bound;
//! the rare triangles that bound cannot decide are read back and decided by
//! the CPU's own f64 area before the duplicate and compaction passes are
//! repeated. The output mesh stays resident (packed `f32` xyz positions,
//! packed `u32` triangles, and the source of every output vertex and
//! triangle); [`GpuResidentMeshCleanup::download`] returns the same [`Mesh`]
//! as the CPU, including the unchanged source mesh when nothing is removed.
//! Epsilon welding (greedy, order dependent) and averaged weld channels stay
//! CPU-only and are rejected.
use futures_channel::oneshot;

use crate::cleanup::{
    representative_attributes, single_source_attributes, triangle_area, validate_options,
};
use crate::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crate::{
    DegenerateFacePolicy, DuplicateFacePolicy, Error, Mesh, MeshCleanupOptions, VertexWeld,
    WeldAttributePolicy,
};

/// Elements per compaction block (`BLOCK` in the shader).
const BLOCK: usize = 1024;
const WORKGROUP: usize = 256;
/// Ambiguous area decisions read back as a compact list; more are resolved
/// from the full triangle state.
const AMBIGUOUS_CAPACITY: usize = 1 << 16;
const STATE_KEPT: u32 = 0;
const STATE_REMOVED: u32 = 1;
const STATE_AMBIGUOUS: u32 = 2;

#[derive(Debug, thiserror::Error)]
pub enum GpuMeshCleanupError {
    #[error(transparent)]
    Gpu(#[from] GpuMeshAssetError),
    /// The error the CPU cleanup reports for the same mesh and options.
    #[error(transparent)]
    Cleanup(#[from] Error),
    #[error("GPU mesh cleanup does not support {0}")]
    Unsupported(&'static str),
}

pub type GpuMeshCleanupResult<T> = std::result::Result<T, GpuMeshCleanupError>;

/// Output size of a completed resident cleanup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuMeshCleanupCounts {
    pub vertex_count: usize,
    pub triangle_count: usize,
    /// Nothing was welded or removed: the CPU returns the source mesh.
    pub identity: bool,
    /// Triangles whose area test the f32 bound left to the CPU.
    pub cpu_area_decisions: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    vertex_count: u32,
    triangle_count: u32,
    vertex_mask: u32,
    triangle_mask: u32,
    weld: u32,
    degenerate: u32,
    duplicates: u32,
    compact: u32,
    minimum_area: f32,
    ambiguous_capacity: u32,
    decision_count: u32,
    vertex_blocks: u32,
    triangle_blocks: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

struct Pass {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    dispatch: (u32, u32),
}

struct Buffers {
    positions: wgpu::Buffer,
    triangles: wgpu::Buffer,
    vertex_table: wgpu::Buffer,
    representatives: wgpu::Buffer,
    triangle_state: wgpu::Buffer,
    counters: wgpu::Buffer,
    ambiguous: wgpu::Buffer,
    triangle_table: wgpu::Buffer,
    triangle_slot: wgpu::Buffer,
    vertex_referenced: wgpu::Buffer,
    vertex_blocks: wgpu::Buffer,
    vertex_map: wgpu::Buffer,
    out_positions: wgpu::Buffer,
    out_vertex_sources: wgpu::Buffer,
    triangle_blocks: wgpu::Buffer,
    out_triangles: wgpu::Buffer,
    out_triangle_sources: wgpu::Buffer,
    decisions: wgpu::Buffer,
    params: wgpu::Buffer,
    status_readback: wgpu::Buffer,
}

impl Buffers {
    fn binding(&self, binding: u32) -> &wgpu::Buffer {
        match binding {
            0 => &self.positions,
            1 => &self.triangles,
            2 => &self.vertex_table,
            4 => &self.representatives,
            5 => &self.triangle_state,
            6 => &self.counters,
            7 => &self.ambiguous,
            8 => &self.triangle_table,
            10 => &self.triangle_slot,
            11 => &self.vertex_referenced,
            12 => &self.vertex_blocks,
            13 => &self.vertex_map,
            14 => &self.out_positions,
            15 => &self.out_vertex_sources,
            16 => &self.triangle_blocks,
            17 => &self.out_triangles,
            18 => &self.out_triangle_sources,
            19 => &self.decisions,
            20 => &self.params,
            _ => unreachable!("cleanup binding {binding}"),
        }
    }
}

/// Reusable cleanup buffers and passes for one immutable source mesh.
pub struct GpuPreparedMeshCleanup {
    device: GpuMeshDevice,
    mesh: Mesh,
    buffers: Buffers,
    /// Weld, then the area/degenerate classification.
    classify: Vec<Pass>,
    apply: Pass,
    /// Duplicates, references and both ordered compactions.
    finish: Vec<Pass>,
    params: Params,
    params_written: bool,
}

fn dispatch(limits: &wgpu::Limits, groups: usize) -> Result<(u32, u32), GpuMeshAssetError> {
    let max = limits.max_compute_workgroups_per_dimension as usize;
    let x = groups.clamp(1, max);
    let y = groups.div_ceil(x).max(1);
    if y > max {
        return Err(GpuMeshAssetError::DeviceLimit {
            resource: "cleanup dispatch dimensions",
            required: y as u64,
            limit: max as u64,
        });
    }
    Ok((x as u32, y as u32))
}

/// Hash-table slots: a power of two at least twice the key count.
fn table_slots(keys: usize) -> usize {
    (2 * keys.max(1)).next_power_of_two()
}

impl GpuMeshDevice {
    /// Uploads `mesh` and prepares every cleanup pass; the mesh is retained
    /// (shared, not copied) as the identity result. Natively this blocks the
    /// thread until the upload is complete;
    /// [`Self::prepare_mesh_cleanup_async`] does not.
    pub fn prepare_mesh_cleanup(&self, mesh: &Mesh) -> GpuMeshCleanupResult<GpuPreparedMeshCleanup> {
        let (prepared, submission) = self.start_mesh_cleanup(mesh)?;
        #[cfg(not(target_arch = "wasm32"))]
        self.finish_polled_blocking(submission)?;
        #[cfg(target_arch = "wasm32")]
        let _ = submission;
        Ok(prepared)
    }

    /// [`Self::prepare_mesh_cleanup`] that gives its thread back while the
    /// GPU works.
    pub async fn prepare_mesh_cleanup_async(
        &self,
        mesh: &Mesh,
    ) -> GpuMeshCleanupResult<GpuPreparedMeshCleanup> {
        let (prepared, submission) = self.start_mesh_cleanup(mesh)?;
        self.finish_submitted(submission).await?;
        Ok(prepared)
    }

    fn start_mesh_cleanup(
        &self,
        mesh: &Mesh,
    ) -> GpuMeshCleanupResult<(GpuPreparedMeshCleanup, wgpu::SubmissionIndex)> {
        self.check_device()?;
        let vertex_count = mesh.vertex_count();
        let triangle_count = mesh.triangle_count();
        if vertex_count >= i32::MAX as usize || triangle_count >= i32::MAX as usize {
            return Err(GpuMeshAssetError::IndexCapacity.into());
        }
        let limits = self.raw_limits();
        let vertex_slots = table_slots(vertex_count);
        let triangle_slots = table_slots(triangle_count);
        let vertex_blocks = vertex_count.div_ceil(BLOCK);
        let triangle_blocks = triangle_count.div_ceil(BLOCK);
        let ambiguous_capacity = triangle_count.clamp(1, AMBIGUOUS_CAPACITY);
        let binding_limit = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        for (resource, bytes) in [
            ("cleanup positions", vertex_count as u64 * 12),
            ("cleanup triangles", triangle_count as u64 * 12),
            ("cleanup vertex table", vertex_slots as u64 * 4),
            ("cleanup triangle table", triangle_slots as u64 * 4),
        ] {
            if bytes > binding_limit {
                return Err(GpuMeshAssetError::DeviceLimit {
                    resource,
                    required: bytes,
                    limit: binding_limit,
                }
                .into());
            }
        }
        let device = self.raw_device();
        let storage = wgpu::BufferUsages::STORAGE;
        let copy = wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let buffer = |label, size: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage,
                mapped_at_creation: false,
            })
        };
        let positions = buffer(
            "BoolCompute cleanup positions",
            vertex_count as u64 * 12,
            storage | wgpu::BufferUsages::COPY_DST,
        );
        let triangles = buffer(
            "BoolCompute cleanup triangles",
            triangle_count as u64 * 12,
            storage | wgpu::BufferUsages::COPY_DST,
        );
        let queue = self.raw_queue();
        if vertex_count > 0 {
            queue.write_buffer(&positions, 0, bytemuck::cast_slice(mesh.vertices()));
        }
        if triangle_count > 0 {
            queue.write_buffer(&triangles, 0, bytemuck::cast_slice(mesh.triangles()));
        }
        let buffers = Buffers {
            positions,
            triangles,
            vertex_table: buffer("BoolCompute cleanup vertex table", vertex_slots as u64 * 4, storage | copy),
            representatives: buffer(
                "BoolCompute cleanup representatives",
                vertex_count as u64 * 4,
                storage | copy,
            ),
            triangle_state: buffer(
                "BoolCompute cleanup triangle states",
                triangle_count as u64 * 4,
                storage | copy,
            ),
            counters: buffer("BoolCompute cleanup counters", 16, storage | copy),
            ambiguous: buffer(
                "BoolCompute cleanup ambiguous triangles",
                ambiguous_capacity as u64 * 16,
                storage | copy,
            ),
            triangle_table: buffer(
                "BoolCompute cleanup triangle table",
                triangle_slots as u64 * 4,
                storage | copy,
            ),
            triangle_slot: buffer(
                "BoolCompute cleanup triangle slots",
                triangle_count as u64 * 4,
                storage | copy,
            ),
            vertex_referenced: buffer(
                "BoolCompute cleanup vertex references",
                vertex_count as u64 * 4,
                storage | copy,
            ),
            vertex_blocks: buffer(
                "BoolCompute cleanup vertex blocks",
                (vertex_blocks as u64 + 1) * 4,
                storage | copy,
            ),
            vertex_map: buffer("BoolCompute cleanup vertex map", vertex_count as u64 * 4, storage | copy),
            out_positions: buffer(
                "BoolCompute resident cleaned positions",
                vertex_count as u64 * 12,
                storage | copy,
            ),
            out_vertex_sources: buffer(
                "BoolCompute resident cleaned vertex sources",
                vertex_count as u64 * 4,
                storage | copy,
            ),
            triangle_blocks: buffer(
                "BoolCompute cleanup triangle blocks",
                (triangle_blocks as u64 + 1) * 4,
                storage | copy,
            ),
            out_triangles: buffer(
                "BoolCompute resident cleaned triangles",
                triangle_count as u64 * 12,
                storage | copy,
            ),
            out_triangle_sources: buffer(
                "BoolCompute resident cleaned triangle sources",
                triangle_count as u64 * 4,
                storage | copy,
            ),
            decisions: buffer(
                "BoolCompute cleanup area decisions",
                ambiguous_capacity as u64 * 8,
                storage | copy,
            ),
            params: buffer(
                "BoolCompute cleanup parameters",
                std::mem::size_of::<Params>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            status_readback: buffer(
                "BoolCompute cleanup status readback",
                16,
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            ),
        };
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU mesh cleanup shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gpu_mesh_cleanup.wgsl").into()),
        });
        let vertex_groups = dispatch(limits, vertex_count.div_ceil(WORKGROUP))?;
        let triangle_groups = dispatch(limits, triangle_count.div_ceil(WORKGROUP))?;
        let vertex_block_groups = dispatch(limits, vertex_blocks)?;
        let both_block_groups = dispatch(limits, vertex_blocks + triangle_blocks)?;
        let decision_groups = dispatch(limits, ambiguous_capacity.div_ceil(WORKGROUP))?;
        let pass = |entry_point: &str, bindings: &[u32], dispatch: (u32, u32)| {
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: None,
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            });
            let entries: Vec<_> = bindings
                .iter()
                .map(|&binding| wgpu::BindGroupEntry {
                    binding,
                    resource: buffers.binding(binding).as_entire_binding(),
                })
                .collect();
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("BoolCompute GPU mesh cleanup bind group"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            Pass {
                pipeline,
                bind_group,
                dispatch,
            }
        };
        let classify = vec![
            pass("weld_insert", &[0, 2, 4, 20], vertex_groups),
            pass("weld_resolve", &[2, 4, 20], vertex_groups),
            pass("classify_triangles", &[0, 1, 4, 5, 6, 7, 20], triangle_groups),
        ];
        let apply = pass("apply_decisions", &[5, 19, 20], decision_groups);
        let finish = vec![
            pass("duplicate_insert", &[1, 4, 5, 8, 10, 20], triangle_groups),
            pass("duplicate_resolve", &[1, 4, 5, 8, 10, 11, 20], triangle_groups),
            pass("count_blocks", &[4, 10, 11, 12, 16, 20], both_block_groups),
            pass("scan_blocks", &[6, 12, 16, 20], (2, 1)),
            pass("scatter_vertices", &[0, 4, 11, 12, 13, 14, 15, 20], vertex_block_groups),
            pass("scatter_triangles", &[1, 4, 10, 13, 16, 17, 18, 20], dispatch(limits, triangle_blocks)?),
        ];
        let params = Params {
            vertex_count: vertex_count as u32,
            triangle_count: triangle_count as u32,
            vertex_mask: vertex_slots as u32 - 1,
            triangle_mask: triangle_slots as u32 - 1,
            weld: 0,
            degenerate: 0,
            duplicates: 0,
            compact: 0,
            minimum_area: 0.0,
            ambiguous_capacity: ambiguous_capacity as u32,
            decision_count: 0,
            vertex_blocks: vertex_blocks as u32,
            triangle_blocks: triangle_blocks as u32,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        // Complete the upload and initialize every buffer now, so neither the
        // transfer nor wgpu's lazy zero-fill lands on the first cleanup.
        let mut encoder = device.create_command_encoder(&Default::default());
        for binding in [2, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19] {
            encoder.clear_buffer(buffers.binding(binding), 0, None);
        }
        let submission = queue.submit([encoder.finish()]);
        let prepared = GpuPreparedMeshCleanup {
            device: self.clone(),
            mesh: mesh.clone(),
            buffers,
            classify,
            apply,
            finish,
            params,
            params_written: false,
        };
        Ok((prepared, submission))
    }
}

fn record(encoder: &mut wgpu::CommandEncoder, passes: &[&Pass]) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("BoolCompute GPU mesh cleanup"),
        timestamp_writes: None,
    });
    for step in passes {
        pass.set_pipeline(&step.pipeline);
        pass.set_bind_group(0, &step.bind_group, &[]);
        pass.dispatch_workgroups(step.dispatch.0, step.dispatch.1, 1);
    }
}

impl GpuPreparedMeshCleanup {
    pub fn source_mesh(&self) -> &Mesh {
        &self.mesh
    }

    /// Writes the source mesh to the GPU again: what preparing a new mesh of
    /// the same size uploads (for host-facing timings).
    pub fn upload_source(&mut self) {
        let queue = self.device.raw_queue();
        if self.mesh.vertex_count() > 0 {
            queue.write_buffer(&self.buffers.positions, 0, bytemuck::cast_slice(self.mesh.vertices()));
        }
        if self.mesh.triangle_count() > 0 {
            queue.write_buffer(&self.buffers.triangles, 0, bytemuck::cast_slice(self.mesh.triangles()));
        }
    }

    /// Validates `options` exactly as the CPU does, then rejects the
    /// CPU-only modes.
    fn check_options(&self, options: MeshCleanupOptions) -> GpuMeshCleanupResult<()> {
        validate_options(options)?;
        if matches!(options.weld, VertexWeld::Epsilon { .. }) {
            return Err(GpuMeshCleanupError::Unsupported("epsilon welding"));
        }
        let attributes = self.mesh.attributes();
        let has_channels = attributes.normals.is_some()
            || attributes.tangents.is_some()
            || attributes.tex_coords_0.is_some()
            || attributes.colors_0.is_some();
        if options.weld != VertexWeld::Disabled
            && options.weld_attributes == WeldAttributePolicy::Average
            && has_channels
        {
            return Err(GpuMeshCleanupError::Unsupported(
                "averaged channels of welded vertices",
            ));
        }
        Ok(())
    }

    fn write_params(&mut self, params: Params) {
        if !self.params_written || self.params != params {
            self.device
                .raw_queue()
                .write_buffer(&self.buffers.params, 0, bytemuck::bytes_of(&params));
            self.params = params;
            self.params_written = true;
        }
    }

    fn encode_finish(&self, encoder: &mut wgpu::CommandEncoder, with_decisions: bool) {
        let b = &self.buffers;
        encoder.clear_buffer(&b.triangle_table, 0, None);
        encoder.clear_buffer(&b.vertex_referenced, 0, None);
        let mut passes: Vec<&Pass> = Vec::with_capacity(self.finish.len() + 1);
        if with_decisions {
            passes.push(&self.apply);
        }
        passes.extend(self.finish.iter());
        record(encoder, &passes);
        encoder.copy_buffer_to_buffer(&b.counters, 0, &b.status_readback, 0, 16);
    }

    /// Runs the whole cleanup into the resident output in one submission.
    pub fn cleanup_resident(
        &mut self,
        options: MeshCleanupOptions,
    ) -> GpuMeshCleanupResult<GpuResidentMeshCleanup<'_>> {
        self.device.check_device()?;
        self.check_options(options)?;
        let (degenerate, minimum_area) = match options.degenerate_faces {
            DegenerateFacePolicy::Keep => (0, 0.0),
            DegenerateFacePolicy::Remove { minimum_area } => (1, minimum_area),
        };
        let params = Params {
            weld: u32::from(options.weld == VertexWeld::Exact),
            degenerate,
            duplicates: match options.duplicate_faces {
                DuplicateFacePolicy::Keep => 0,
                DuplicateFacePolicy::SameWinding => 1,
                DuplicateFacePolicy::AnyWinding => 2,
            },
            compact: u32::from(options.compact_unreferenced_vertices),
            minimum_area,
            decision_count: 0,
            ..self.params
        };
        self.write_params(params);
        if self.mesh.triangle_count() == 0 {
            return Ok(GpuResidentMeshCleanup {
                prepared: self,
                options,
                submission: None,
                counts: None,
                removed_all: false,
            });
        }
        let mut encoder =
            self.device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU mesh cleanup"),
                });
        let b = &self.buffers;
        encoder.clear_buffer(&b.vertex_table, 0, None);
        encoder.clear_buffer(&b.counters, 0, None);
        record(&mut encoder, &self.classify.iter().collect::<Vec<_>>());
        self.encode_finish(&mut encoder, false);
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentMeshCleanup {
            prepared: self,
            options,
            submission: Some(submission),
            counts: None,
            removed_all: false,
        })
    }
}

/// Resident cleaned mesh, valid once [`Self::wait_retain`] succeeded:
/// [`Self::vertex_buffer`] (`vertex_count` packed `f32` xyz),
/// [`Self::triangle_buffer`] (`triangle_count` packed `u32` triples) and the
/// representative source vertex / source triangle of each output element.
pub struct GpuResidentMeshCleanup<'a> {
    prepared: &'a mut GpuPreparedMeshCleanup,
    options: MeshCleanupOptions,
    submission: Option<wgpu::SubmissionIndex>,
    counts: Option<GpuMeshCleanupCounts>,
    removed_all: bool,
}

impl GpuResidentMeshCleanup<'_> {
    pub fn vertex_buffer(&self) -> &wgpu::Buffer {
        &self.prepared.buffers.out_positions
    }

    pub fn triangle_buffer(&self) -> &wgpu::Buffer {
        &self.prepared.buffers.out_triangles
    }

    pub fn vertex_source_buffer(&self) -> &wgpu::Buffer {
        &self.prepared.buffers.out_vertex_sources
    }

    pub fn triangle_source_buffer(&self) -> &wgpu::Buffer {
        &self.prepared.buffers.out_triangle_sources
    }

    /// The weld representative (source vertex) of every source vertex.
    pub fn representative_buffer(&self) -> &wgpu::Buffer {
        &self.prepared.buffers.representatives
    }

    /// Waits for the output counts (a 16-byte fence); decides ambiguous
    /// area tests on the CPU first when there are any. Reports the CPU's
    /// error when every triangle is removed.
    pub async fn wait_retain(&mut self) -> GpuMeshCleanupResult<GpuMeshCleanupCounts> {
        if let Some(counts) = self.counts {
            return Ok(counts);
        }
        let mesh = self.prepared.mesh.clone();
        if mesh.triangle_count() == 0 || self.removed_all {
            return Err(removed_every_triangle());
        }
        let device = self.prepared.device.clone();
        let status = read_status(&device, &self.prepared.buffers, self.submission.clone()).await?;
        let mut counts = [status[1] as usize, status[2] as usize];
        let ambiguous = status[0] as usize;
        if ambiguous > 0 {
            counts = self.resolve_ambiguous(&device, &mesh, ambiguous).await?;
        }
        if counts[1] == 0 {
            self.removed_all = true;
            return Err(removed_every_triangle());
        }
        let counts = GpuMeshCleanupCounts {
            vertex_count: counts[0],
            triangle_count: counts[1],
            identity: counts[0] == mesh.vertex_count() && counts[1] == mesh.triangle_count(),
            cpu_area_decisions: ambiguous,
        };
        self.counts = Some(counts);
        Ok(counts)
    }

    async fn resolve_ambiguous(
        &mut self,
        device: &GpuMeshDevice,
        mesh: &Mesh,
        ambiguous: usize,
    ) -> GpuMeshCleanupResult<[usize; 2]> {
        let DegenerateFacePolicy::Remove { minimum_area } = self.options.degenerate_faces else {
            unreachable!("only degenerate removal classifies areas");
        };
        let minimum_area = f64::from(minimum_area);
        let removed = |welded: [u32; 3]| triangle_area(mesh.vertices(), welded) <= minimum_area;
        let prepared = &mut *self.prepared;
        let b = &prepared.buffers;
        let with_decisions = if ambiguous <= prepared.params.ambiguous_capacity as usize {
            let entries: Vec<[u32; 4]> = read_buffer(device, &b.ambiguous, ambiguous as u64 * 16).await?;
            let decisions: Vec<[u32; 2]> = entries
                .iter()
                .map(|&[triangle, x, y, z]| {
                    let state = if removed([x, y, z]) { STATE_REMOVED } else { STATE_KEPT };
                    [triangle, state]
                })
                .collect();
            device
                .raw_queue()
                .write_buffer(&b.decisions, 0, bytemuck::cast_slice(&decisions));
            true
        } else {
            let mut states: Vec<u32> =
                read_buffer(device, &b.triangle_state, mesh.triangle_count() as u64 * 4).await?;
            let representatives: Vec<u32> =
                read_buffer(device, &b.representatives, mesh.vertex_count() as u64 * 4).await?;
            for (state, triangle) in states.iter_mut().zip(mesh.triangles()) {
                if *state == STATE_AMBIGUOUS {
                    let welded = triangle.map(|vertex| representatives[vertex as usize]);
                    *state = if removed(welded) { STATE_REMOVED } else { STATE_KEPT };
                }
            }
            device
                .raw_queue()
                .write_buffer(&b.triangle_state, 0, bytemuck::cast_slice(&states));
            false
        };
        let decision_count = if with_decisions { ambiguous as u32 } else { 0 };
        let params = Params {
            decision_count,
            ..prepared.params
        };
        prepared.write_params(params);
        let mut encoder = device
            .raw_device()
            .create_command_encoder(&Default::default());
        prepared.encode_finish(&mut encoder, with_decisions);
        let submission = device.raw_queue().submit([encoder.finish()]);
        let status = read_status(device, &prepared.buffers, Some(submission)).await?;
        Ok([status[1] as usize, status[2] as usize])
    }

    /// Waits, then returns the cleaned mesh: the source mesh itself when
    /// nothing changed, else positions, triangles and (when the source has
    /// them) the representative channels and source materials.
    pub async fn download(mut self) -> GpuMeshCleanupResult<Mesh> {
        let counts = self.wait_retain().await?;
        let mesh = &self.prepared.mesh;
        if counts.identity {
            return Ok(mesh.clone());
        }
        let attributes = mesh.attributes();
        let has_channels = attributes.normals.is_some()
            || attributes.tangents.is_some()
            || attributes.tex_coords_0.is_some()
            || attributes.colors_0.is_some();
        let materials = mesh.triangle_materials();
        let b = &self.prepared.buffers;
        let vertex_bytes = counts.vertex_count as u64 * 12;
        let triangle_bytes = counts.triangle_count as u64 * 12;
        let source_bytes = if has_channels { counts.vertex_count as u64 * 4 } else { 0 };
        let material_bytes = if materials.is_some() {
            counts.triangle_count as u64 * 4
        } else {
            0
        };
        let total = vertex_bytes + triangle_bytes + source_bytes + material_bytes;
        let device = &self.prepared.device;
        let readback = device.raw_device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute cleaned mesh readback"),
            size: total.max(16),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device
            .raw_device()
            .create_command_encoder(&Default::default());
        let mut offset = 0;
        for (source, bytes) in [
            (&b.out_positions, vertex_bytes),
            (&b.out_triangles, triangle_bytes),
            (&b.out_vertex_sources, source_bytes),
            (&b.out_triangle_sources, material_bytes),
        ] {
            if bytes > 0 {
                encoder.copy_buffer_to_buffer(source, 0, &readback, offset, bytes);
                offset += bytes;
            }
        }
        let submission = device.raw_queue().submit([encoder.finish()]);
        let (vertices, triangles, sources, triangle_sources) =
            map_read(device, &readback, total, Some(submission), |bytes| {
                let (vertices, rest) = bytes.split_at(vertex_bytes as usize);
                let (triangles, rest) = rest.split_at(triangle_bytes as usize);
                let (sources, rest) = rest.split_at(source_bytes as usize);
                let triangle_sources = &rest[..material_bytes as usize];
                (
                    bytemuck::pod_collect_to_vec::<u8, [f32; 3]>(vertices),
                    bytemuck::pod_collect_to_vec::<u8, [u32; 3]>(triangles),
                    bytemuck::pod_collect_to_vec::<u8, u32>(sources),
                    bytemuck::pod_collect_to_vec::<u8, u32>(triangle_sources),
                )
            })
            .await?;
        // Without a weld every output vertex has one source; Average still
        // normalizes normals and tangents there, as on the CPU. (Average
        // with a weld and channels is rejected by `check_options`.)
        let attributes = if self.options.weld == VertexWeld::Disabled {
            single_source_attributes(attributes, &sources, self.options.weld_attributes)
        } else {
            representative_attributes(attributes, &sources)
        };
        let materials = materials.map(|materials| {
            triangle_sources
                .iter()
                .map(|&source| materials[source as usize])
                .collect()
        });
        Ok(Mesh::new_with_attributes(vertices, triangles, attributes, materials)?)
    }
}

fn removed_every_triangle() -> GpuMeshCleanupError {
    GpuMeshCleanupError::Cleanup(Error::InvalidOutput(
        "mesh cleanup removed every source triangle".to_owned(),
    ))
}

async fn read_status(
    device: &GpuMeshDevice,
    buffers: &Buffers,
    submission: Option<wgpu::SubmissionIndex>,
) -> GpuMeshCleanupResult<[u32; 4]> {
    map_read(device, &buffers.status_readback, 16, submission, |bytes| {
        let words: Vec<u32> = bytemuck::pod_collect_to_vec(bytes);
        [words[0], words[1], words[2], words[3]]
    })
    .await
}

/// Copies `size` bytes of a storage buffer into a fresh readback buffer.
async fn read_buffer<T: bytemuck::Pod>(
    device: &GpuMeshDevice,
    buffer: &wgpu::Buffer,
    size: u64,
) -> GpuMeshCleanupResult<Vec<T>> {
    let readback = device.raw_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("BoolCompute cleanup readback"),
        size: size.max(16),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device
        .raw_device()
        .create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &readback, 0, size);
    let submission = device.raw_queue().submit([encoder.finish()]);
    map_read(device, &readback, size, Some(submission), |bytes| {
        bytemuck::pod_collect_to_vec(bytes)
    })
    .await
}

async fn map_read<R>(
    device: &GpuMeshDevice,
    buffer: &wgpu::Buffer,
    size: u64,
    submission: Option<wgpu::SubmissionIndex>,
    decode: impl FnOnce(&[u8]) -> R,
) -> GpuMeshCleanupResult<R> {
    let slice = buffer.slice(..size.max(4));
    let (sender, receiver) = oneshot::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    let pending = crate::gpu_pending_map::PendingMap::new(&buffer);
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(submission) = submission
        && let Err(error) = device.finish_polled(submission).await
    {
        return Err(error.into());
    }
    #[cfg(target_arch = "wasm32")]
    let _ = submission;
    let mapped = receiver
        .await
        .map_err(|_| GpuMeshAssetError::Execution("cleanup map callback dropped".into()))?;
    pending.settled();
    if let Err(error) = mapped {
        buffer.unmap();
        return Err(GpuMeshAssetError::Execution(error.to_string()).into());
    }
    let result = {
        let view = slice
            .get_mapped_range()
            .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        decode(&view[..size as usize])
    };
    buffer.unmap();
    device.check_device()?;
    Ok(result)
}
