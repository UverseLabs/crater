//! A mesh that is only in GPU buffers, such as the result of a Boolean, ready
//! for the next operation: vertices at the same place count as one, and each
//! has the list of its triangles (`gpu_resident_mesh.wgsl`). No vertex or
//! triangle comes back to the CPU.
use futures_channel::oneshot;

use crate::gpu_asset::{
    GpuMeshAssetError, GpuMeshAssetResult as Result, GpuMeshDevice, NeighborBuffers,
};
use crate::gpu_components::GpuPreparedComponents;
use crate::gpu_creases::GpuPreparedCreases;
use crate::gpu_curvature_field::{GpuPreparedCurvature, length_unit};
use crate::gpu_mesh_smoothing::{GpuPreparedMeshSmoothing, encoded::dispatch_dimensions};
use crate::gpu_split::{GpuPreparedSplitMeshes, GpuSplitError, GpuSplitMeshPair};
use crate::{
    ComponentConnectivity, PlaneSplitOptions, SlicePlane, VertexNormalWeighting,
    curvature::CurvatureOptions,
};

/// Vertices per block, and blocks per block of blocks.
const BLOCK: u32 = 256;
const GROUP: u32 = 64;

const MESH: &str = concat!(
    include_str!("shaders/gpu_resident_mesh.wgsl"),
    include_str!("shaders/gpu_rows.wgsl"),
);
const EDGES: &str = concat!(
    include_str!("shaders/gpu_resident_edges.wgsl"),
    include_str!("shaders/gpu_rows.wgsl"),
);

/// The mesh and what the operations need to know about it.
#[doc(hidden)]
pub struct GpuResidentMesh {
    device: GpuMeshDevice,
    vertices: u32,
    triangles: u32,
    buffers: Buffers,
    largest_coordinate: f32,
    collapsed: u32,
    kept: Option<Kept>,
}

/// The triangles that are left after some collapsed.
struct Kept {
    /// The number of each source triangle here, or `u32::MAX`.
    places: wgpu::Buffer,
    /// The source triangle of each one here.
    origins: wgpu::Buffer,
}

struct Buffers {
    params: wgpu::Buffer,
    source: wgpu::Buffer,
    indices: wgpu::Buffer,
    rows: wgpu::Buffer,
    table: wgpu::Buffer,
    joined: wgpu::Buffer,
    sums: wgpu::Buffer,
    positions: wgpu::Buffer,
    corners: wgpu::Buffer,
    triangles: wgpu::Buffer,
    entries: wgpu::Buffer,
    found: wgpu::Buffer,
    /// Where each row starts, and the end of the last one.
    offsets: wgpu::Buffer,
}

impl Buffers {
    fn at(&self, binding: u32) -> &wgpu::Buffer {
        match binding {
            0 => &self.params,
            1 => &self.source,
            2 => &self.indices,
            3 => &self.rows,
            4 => &self.table,
            5 => &self.joined,
            6 => &self.sums,
            7 => &self.positions,
            8 => &self.corners,
            9 => &self.triangles,
            10 => &self.entries,
            _ => &self.found,
        }
    }
}

fn buffer(device: &GpuMeshDevice, label: &str, words: u64) -> Result<wgpu::Buffer> {
    let (limits, size) = (device.raw_limits(), words.max(1) * 4);
    let limit = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size);
    if size > limit {
        return Err(GpuMeshAssetError::DeviceLimit {
            resource: "a mesh on the GPU",
            required: size,
            limit,
        });
    }
    Ok(device.raw_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::VERTEX
            | wgpu::BufferUsages::INDEX
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    }))
}

/// How many blocks the rows of so many items have, and blocks of blocks.
fn blocks(items: u32) -> (u32, u32) {
    let blocks = items.div_ceil(BLOCK);
    (blocks, blocks.div_ceil(BLOCK))
}

fn parameters(device: &GpuMeshDevice, words: [u32; 8]) -> wgpu::Buffer {
    let params = device.raw_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("BoolCompute resident mesh parameters"),
        size: 32,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let queue = device.raw_queue();
    queue.write_buffer(&params, 0, bytemuck::cast_slice(&words));
    params
}

/// The first words of a buffer, once all work before is done.
async fn read(device: &GpuMeshDevice, source: &wgpu::Buffer, words: u64) -> Result<Vec<u32>> {
    let raw = device.raw_device();
    let readback = raw.create_buffer(&wgpu::BufferDescriptor {
        label: Some("BoolCompute resident mesh readback"),
        size: words * 4,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = raw.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(source, 0, &readback, 0, words * 4);
    let submission = device.raw_queue().submit([encoder.finish()]);
    let (sender, mapped) = oneshot::channel();
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
    device.finish_submitted(submission).await?;
    let failed = |error: String| GpuMeshAssetError::Execution(error);
    mapped
        .await
        .map_err(|error| failed(error.to_string()))?
        .map_err(|error| failed(error.to_string()))?;
    let view = readback.slice(..).get_mapped_range();
    let view = view.map_err(|error| failed(error.to_string()))?;
    Ok(bytemuck::pod_collect_to_vec(&view))
}

/// One step of a shader over so many items.
fn step(
    device: &GpuMeshDevice,
    pass: &mut wgpu::ComputePass<'_>,
    shader: &'static str,
    entry: &str,
    buffers: &[(u32, &wgpu::Buffer)],
    items: u32,
) -> Result<()> {
    let raw = device.raw_device();
    let pipeline = device.kernel(shader, entry, &[]);
    let entries: Vec<_> = buffers
        .iter()
        .map(|&(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    let group = raw.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("BoolCompute GPU resident mesh bind group"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let groups = items.div_ceil(GROUP) as usize;
    let (x, y) = dispatch_dimensions(device.raw_limits(), groups)?;
    pass.set_pipeline(&pipeline);
    pass.set_bind_group(0, &group, &[]);
    pass.dispatch_workgroups(x, y, 1);
    Ok(())
}

impl GpuMeshDevice {
    /// Prepares a mesh in GPU buffers of this device: `positions` has three
    /// `f32` for each vertex, and `indices` three `u32` for each triangle, all
    /// below `vertices`. Both need the usage `STORAGE` and must not change
    /// while the result is in use.
    #[doc(hidden)]
    pub async fn prepare_resident_mesh(
        &self,
        positions: &wgpu::Buffer,
        vertices: u32,
        indices: &wgpu::Buffer,
        triangles: u32,
    ) -> Result<GpuResidentMesh> {
        let mesh = self
            .join_mesh(positions, vertices, indices, triangles)
            .await?;
        if mesh.collapsed == 0 {
            return Ok(mesh);
        }
        // Joining turned triangles into lines or points. No operation wants
        // these, so the rest becomes the mesh.
        let left = triangles - mesh.collapsed;
        let (indices, kept) = mesh.without_collapsed()?;
        let mut mesh = self.join_mesh(positions, vertices, &indices, left).await?;
        mesh.kept = Some(kept);
        Ok(mesh)
    }

    async fn join_mesh(
        &self,
        positions: &wgpu::Buffer,
        vertices: u32,
        indices: &wgpu::Buffer,
        triangles: u32,
    ) -> Result<GpuResidentMesh> {
        self.check_device()?;
        if vertices == 0 || triangles == 0 {
            return Err(GpuMeshAssetError::EmptyTopology);
        }
        if vertices > BLOCK * BLOCK * BLOCK || triangles > u32::MAX / 12 {
            return Err(GpuMeshAssetError::IndexCapacity);
        }
        let (count, corners) = (u64::from(vertices), u64::from(triangles) * 3);
        if positions.size() < count * 12 || indices.size() < corners * 4 {
            return Err(GpuMeshAssetError::Execution(
                "a buffer is smaller than the mesh in it".into(),
            ));
        }
        let (blocks, tops) = blocks(vertices);
        // At most half full, so that a search ends soon.
        let slots = (vertices * 2).next_power_of_two();
        let make = |label, words| buffer(self, label, words);
        let device = self.raw_device();
        let buffers = Buffers {
            params: parameters(self, [vertices, triangles, blocks, tops, slots - 1, 0, 0, 0]),
            source: positions.clone(),
            indices: indices.clone(),
            rows: make("BoolCompute resident mesh rows", count * 2)?,
            table: make("BoolCompute resident mesh places", u64::from(slots))?,
            joined: make("BoolCompute resident mesh joined vertices", count)?,
            sums: make("BoolCompute resident mesh sums", u64::from(blocks + tops))?,
            positions: make("BoolCompute resident mesh positions", count * 4)?,
            corners: make("BoolCompute resident mesh corners", corners)?,
            triangles: make(
                "BoolCompute resident mesh triangles",
                u64::from(triangles) * 4,
            )?,
            entries: make("BoolCompute resident mesh incidence", corners)?,
            found: make("BoolCompute resident mesh findings", 2)?,
            offsets: make("BoolCompute resident mesh offsets", count + 1)?,
        };
        let queue = self.raw_queue();
        queue.write_buffer(&buffers.offsets, count * 4, &(triangles * 3).to_ne_bytes());
        let mut mesh = GpuResidentMesh {
            device: self.clone(),
            vertices,
            triangles,
            buffers,
            largest_coordinate: 0.0,
            collapsed: 0,
            kept: None,
        };
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for (entry, bindings, items) in [
                ("put_vertices", &[0, 1, 4, 7, 11][..], vertices),
                ("join_vertices", &[0, 1, 4, 5], vertices),
                ("count_corners", &[0, 2, 3, 5, 8, 9, 11], triangles),
                ("sum_vertices", &[0, 3, 6], blocks),
                ("sum_blocks", &[0, 6], tops),
                ("place_tops", &[0, 6], 1),
                ("place_blocks", &[0, 6], tops),
                ("place_rows", &[0, 3, 6], blocks),
                ("fill_corners", &[0, 3, 8, 10], triangles),
                ("sort_corners", &[0, 3, 10], vertices),
            ] {
                mesh.encode(&mut pass, entry, bindings, &[], items)?;
            }
        }
        let own = &mesh.buffers;
        encoder.copy_buffer_to_buffer(&own.rows, 0, &own.offsets, 0, count * 4);
        queue.submit([encoder.finish()]);
        let found = read(self, &own.found, 2).await?;
        mesh.largest_coordinate = f32::from_bits(found[0]);
        mesh.collapsed = found[1];
        Ok(mesh)
    }
}

impl GpuResidentMesh {
    /// One step of the shader. `others` replaces or adds buffers.
    fn encode(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        entry: &str,
        bindings: &[u32],
        others: &[(u32, &wgpu::Buffer)],
        items: u32,
    ) -> Result<()> {
        let own = bindings.iter().map(|&at| (at, self.buffers.at(at)));
        let all: Vec<_> = own.chain(others.iter().copied()).collect();
        step(&self.device, pass, MESH, entry, &all, items)
    }

    /// The indices of the source without the triangles that joining collapsed.
    fn without_collapsed(&self) -> Result<(wgpu::Buffer, Kept)> {
        let make = |label, words| buffer(&self.device, label, words);
        let (count, left) = (self.triangles, self.triangles - self.collapsed);
        let (blocks, tops) = blocks(count);
        let params = parameters(&self.device, [count, count, blocks, tops, 0, 0, 0, 0]);
        let rows = make("BoolCompute kept triangle rows", u64::from(count) * 2)?;
        let sums = make("BoolCompute kept triangle sums", u64::from(blocks + tops))?;
        let places = make("BoolCompute kept triangles", count.into())?;
        let origins = make("BoolCompute triangle origins", left.into())?;
        let indices = make("BoolCompute kept indices", u64::from(left) * 3)?;
        self.submit(|pass| {
            let own = [(0, &params), (3, &rows), (6, &sums)];
            self.encode(pass, "mark_kept", &[9], &own[..2], count)?;
            for (entry, used, items) in [
                ("sum_vertices", &own[..], blocks),
                ("sum_blocks", &[own[0], own[2]], tops),
                ("place_tops", &[own[0], own[2]], 1),
                ("place_blocks", &[own[0], own[2]], tops),
                ("place_rows", &own, blocks),
            ] {
                self.encode(pass, entry, &[], used, items)?;
            }
            let new = [(14, &places), (15, &origins), (16, &indices)];
            let used = [&own[..2], &new].concat();
            self.encode(pass, "keep", &[2, 9], &used, count)
        })?;
        Ok((indices, Kept { places, origins }))
    }

    /// The number of each source triangle here, or `u32::MAX` for one that
    /// joining turned into a line or a point. `None`: all are here, in order.
    pub fn triangle_places(&self) -> Option<&wgpu::Buffer> {
        self.kept.as_ref().map(|kept| &kept.places)
    }

    /// The source triangle of each triangle here. `None`: all, in order.
    pub fn triangle_origins(&self) -> Option<&wgpu::Buffer> {
        self.kept.as_ref().map(|kept| &kept.origins)
    }

    /// The vertex that stands for each vertex of the source.
    pub fn joined_vertices(&self) -> &wgpu::Buffer {
        &self.buffers.joined
    }

    /// Four `f32` for each vertex, the last without a meaning.
    pub fn position_buffer(&self) -> &wgpu::Buffer {
        &self.buffers.positions
    }

    pub fn triangle_count(&self) -> u32 {
        self.triangles
    }

    fn submit(
        &self,
        encode: impl FnOnce(&mut wgpu::ComputePass<'_>) -> Result<()>,
    ) -> Result<wgpu::SubmissionIndex> {
        self.device.check_device()?;
        let device = self.device.raw_device();
        let mut encoder = device.create_command_encoder(&Default::default());
        encode(&mut encoder.begin_compute_pass(&Default::default()))?;
        Ok(self.device.raw_queue().submit([encoder.finish()]))
    }

    /// Smoothing of this mesh, as
    /// [`GpuMeshDevice::prepare_mesh_smoothing`] prepares it.
    pub fn prepare_smoothing(&self) -> Result<GpuPreparedMeshSmoothing> {
        self.device.prepare_mesh_smoothing_from_buffers(
            &self.buffers.positions,
            self.vertices,
            &self.buffers.corners,
            self.triangles,
        )
    }

    /// The mesh with other positions, four `f32` for each vertex as an
    /// operation on the joined vertices leaves them. The result has three for
    /// each vertex of the source. `normals`, three for each vertex as well,
    /// gives new normals, too: hard edges stay hard.
    pub async fn moved(
        &self,
        positions: &wgpu::Buffer,
        normals: Option<&wgpu::Buffer>,
    ) -> Result<(wgpu::Buffer, Option<wgpu::Buffer>)> {
        let words = u64::from(self.vertices) * 3;
        let places = buffer(&self.device, "BoolCompute moved positions", words)?;
        let turned = normals
            .map(|_| buffer(&self.device, "BoolCompute moved normals", words))
            .transpose()?;
        let submission = self.submit(|pass| {
            let others = [(7, positions), (13, &places)];
            self.encode(pass, "spread", &[0, 5], &others, self.vertices)?;
            if let (Some(old), Some(new)) = (normals, &turned) {
                let others = [(7, positions), (12, old), (13, new)];
                let own = [0, 2, 3, 5, 8, 10];
                self.encode(pass, "turn_normals", &own, &others, self.vertices)?;
            }
            Ok(())
        })?;
        self.device.finish_submitted(submission).await?;
        Ok((places, turned))
    }

    /// Three `f32` for each vertex of the source, with the bits of
    /// [`crate::measure::vertex_normals`] unless the weights are angles. Zero
    /// where no triangle with an area is.
    pub async fn vertex_normals(&self, weights: VertexNormalWeighting) -> Result<wgpu::Buffer> {
        let own = &self.buffers;
        let count = u64::from(self.vertices);
        let found = buffer(&self.device, "BoolCompute normals", count * 4)?;
        let result = buffer(&self.device, "BoolCompute vertex normals", count * 3)?;
        let submission = self.submit(|pass| {
            self.device.encode_vertex_normals_of(
                pass,
                weights,
                [
                    &own.positions,
                    &own.triangles,
                    &own.offsets,
                    &own.entries,
                    &found,
                ],
                self.vertices as usize,
                self.triangles as usize,
                self.largest_coordinate,
            )?;
            let others = [(7, &found), (13, &result)];
            self.encode(pass, "spread", &[0, 5], &others, self.vertices)
        })?;
        self.device.finish_submitted(submission).await?;
        Ok(result)
    }

    /// Four `f32` for each triangle here, the last without a meaning, with the
    /// bits of [`crate::measure::face_normals`].
    pub async fn face_normals(&self) -> Result<wgpu::Buffer> {
        let count = u64::from(self.triangles);
        let result = buffer(&self.device, "BoolCompute face normals", count * 4)?;
        let submission = self.submit(|pass| {
            self.device.encode_face_normals_of(
                pass,
                [&self.buffers.positions, &self.buffers.triangles, &result],
                self.triangles as usize,
                self.largest_coordinate,
            )
        })?;
        self.device.finish_submitted(submission).await?;
        Ok(result)
    }
}

/// The edges of a [`GpuResidentMesh`] and what needs them.
#[doc(hidden)]
pub struct GpuResidentEdges<'a> {
    mesh: &'a GpuResidentMesh,
    params: wgpu::Buffer,
    count: u32,
    /// The two vertices, the first incident and how many there are.
    edges: wgpu::Buffer,
    /// The triangle, its side and the direction there.
    incidents: wgpu::Buffer,
    /// The edges of the three sides of each triangle, and one number more.
    of_triangles: wgpu::Buffer,
}

impl GpuResidentMesh {
    /// Finds the edges, in the order that [`crate::gpu_asset::GpuMeshAsset`]
    /// has them.
    pub async fn edges(&self) -> Result<GpuResidentEdges<'_>> {
        let device = &self.device;
        device.check_device()?;
        let (vertices, triangles) = (self.vertices, self.triangles);
        let (blocks, tops) = blocks(vertices);
        let make = |label, words| buffer(device, label, words);
        let unit = length_unit(&[[self.largest_coordinate; 3]]);
        let words = [vertices, triangles, blocks, tops, unit.recip().to_bits(), 0, 0, 0];
        let params = parameters(device, words);
        let sides = u64::from(triangles) * 3;
        let side_rows = make("BoolCompute side rows", u64::from(vertices) * 2)?;
        let edge_rows = make("BoolCompute edge rows", u64::from(vertices) * 2)?;
        let sums = make("BoolCompute edge sums", u64::from(blocks + tops))?;
        let entries = make("BoolCompute sorted sides", sides)?;
        let total = make("BoolCompute edge count", 1)?;
        let incidents = make("BoolCompute resident edge incidents", sides * 4)?;
        let of_triangles = make("BoolCompute edges of triangles", u64::from(triangles) * 4)?;
        let corners = &self.buffers.corners;
        self.submit(|pass| {
            let mut run = |entry: &str, used: &[(u32, &wgpu::Buffer)], items| {
                let used = [&[(0, &params)], used].concat();
                step(device, pass, EDGES, entry, &used, items)
            };
            // Turns the counts of these rows into places.
            let place = |run: &mut dyn FnMut(&str, &[_], u32) -> Result<()>, rows| {
                run("sum_vertices", &[(2, rows), (4, &sums)], blocks)?;
                run("sum_blocks", &[(4, &sums)], tops)?;
                run("place_tops", &[(4, &sums)], 1)?;
                run("place_blocks", &[(4, &sums)], tops)?;
                run("place_rows", &[(2, rows), (4, &sums)], blocks)
            };
            let own = [(1, corners), (2, &side_rows), (5, &entries)];
            run("count_sides", &own[..2], triangles)?;
            place(&mut run, &side_rows)?;
            run("fill_sides", &own, triangles)?;
            run("sort_sides", &own, vertices)?;
            let own = [
                (1, corners),
                (2, &edge_rows),
                (3, &side_rows),
                (5, &entries),
                (6, &total),
            ];
            run("count_edges", &own, vertices)?;
            place(&mut run, &edge_rows)
        })?;
        let count = read(device, &total, 1).await?[0];
        let edges = make("BoolCompute resident edges", u64::from(count) * 4)?;
        self.submit(|pass| {
            let used = [
                (0, &params),
                (1, corners),
                (2, &edge_rows),
                (3, &side_rows),
                (5, &entries),
                (7, &edges),
                (8, &incidents),
                (9, &of_triangles),
            ];
            step(device, pass, EDGES, "write_edges", &used, vertices)
        })?;
        Ok(GpuResidentEdges {
            mesh: self,
            params,
            count,
            edges,
            incidents,
            of_triangles,
        })
    }
}

impl GpuResidentEdges<'_> {
    pub fn count(&self) -> u32 {
        self.count
    }

    /// Four `u32` for each edge, first its two vertices.
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.edges
    }

    fn run(&self, entry: &str, used: &[(u32, &wgpu::Buffer)], items: u32) -> Result<()> {
        let used = [&[(0, &self.params)], used].concat();
        let device = &self.mesh.device;
        self.mesh
            .submit(|pass| step(device, pass, EDGES, entry, &used, items))
            .map(|_| ())
    }

    /// The triangle across each of the three sides of every triangle here, or
    /// `u32::MAX` where the edge does not have exactly two.
    pub fn neighbors(&self) -> Result<wgpu::Buffer> {
        let count = self.mesh.triangles;
        let output = buffer(
            &self.mesh.device,
            "BoolCompute triangle neighbors",
            u64::from(count) * 3,
        )?;
        let used = [
            (7, &self.edges),
            (8, &self.incidents),
            (9, &self.of_triangles),
            (12, &output),
        ];
        self.run("across", &used, count)?;
        Ok(output)
    }

    fn lists(&self) -> NeighborBuffers<'_> {
        let own = &self.mesh.buffers;
        NeighborBuffers {
            vertex_count: self.mesh.vertices as usize,
            triangle_count: self.mesh.triangles as usize,
            edge_count: self.count as usize,
            positions: &own.positions,
            triangles: &own.triangles,
            vertex_offsets: &own.offsets,
            vertex_triangles: &own.entries,
            edges: &self.edges,
            edge_incidents: &self.incidents,
        }
    }

    /// As [`GpuMeshDevice::prepare_components`] prepares them.
    pub fn prepare_components(
        &self,
        connectivity: ComponentConnectivity,
    ) -> Result<GpuPreparedComponents> {
        self.mesh
            .device
            .prepare_components_of(self.lists(), connectivity)
    }

    /// As [`GpuMeshDevice::prepare_creases`] prepares them.
    pub fn prepare_creases(&self) -> Result<GpuPreparedCreases> {
        self.mesh.device.prepare_creases_of(self.lists())
    }

    /// As [`GpuMeshDevice::prepare_split_meshes`] prepares it.
    pub fn prepare_split(&self) -> Result<GpuResidentSplit> {
        let edge_ids = |_: &wgpu::Device| self.of_triangles.clone();
        let device = &self.mesh.device;
        let prepared = device.prepare_split_meshes_of(self.lists(), edge_ids)?;
        Ok(GpuResidentSplit(prepared))
    }

    /// As [`GpuMeshDevice::prepare_curvature`] prepares it, but the values
    /// can only be used in their buffer.
    pub fn prepare_curvature(&self, options: CurvatureOptions) -> Result<GpuPreparedCurvature> {
        let (mesh, own) = (self.mesh, &self.mesh.buffers);
        let count = u64::from(mesh.vertices);
        let make = |label, words| buffer(&mesh.device, label, words);
        let classes = make("BoolCompute vertex classes", count)?;
        let scaled = make("BoolCompute scaled positions", count * 4)?;
        let used = [
            (1, &own.corners),
            (7, &self.edges),
            (8, &self.incidents),
            (9, &self.of_triangles),
            (10, &own.offsets),
            (11, &own.entries),
            (12, &classes),
        ];
        self.run("classify", &used, mesh.vertices)?;
        let used = [(13, &own.positions), (14, &scaled)];
        self.run("scale", &used, mesh.vertices)?;
        let lists = [&own.triangles, &own.offsets, &own.entries, &classes];
        let largest = mesh.largest_coordinate;
        mesh.device
            .prepare_curvature_of(options, mesh.vertices, scaled, largest, lists)
    }
}

/// The two sides of a plane, for a mesh that is only on the GPU.
#[doc(hidden)]
pub struct GpuResidentSplit(GpuPreparedSplitMeshes);

impl GpuResidentSplit {
    /// As [`GpuPreparedSplitMeshes::split`] for a mesh with nothing but
    /// positions.
    pub fn split(
        &mut self,
        plane: SlicePlane,
        options: PlaneSplitOptions,
    ) -> std::result::Result<Option<GpuSplitMeshPair<'_>>, GpuSplitError> {
        self.0.split_bare(plane, options)
    }
}
