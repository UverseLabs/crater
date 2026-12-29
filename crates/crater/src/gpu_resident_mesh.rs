//! A mesh that is only in GPU buffers, such as the result of a Boolean, ready
//! for the next operation: vertices at the same place count as one, and each
//! has the list of its triangles (`gpu_resident_mesh.wgsl`). No vertex or
//! triangle comes back to the CPU.
use futures_channel::oneshot;

use crate::VertexNormalWeighting;
use crate::gpu_asset::{GpuMeshAssetError, GpuMeshAssetResult as Result, GpuMeshDevice};
use crate::gpu_mesh_smoothing::{GpuPreparedMeshSmoothing, encoded::dispatch_dimensions};

/// Vertices per block, and blocks per block of blocks.
const BLOCK: u32 = 256;
const GROUP: u32 = 64;

/// The mesh and what the operations need to know about it.
#[doc(hidden)]
pub struct GpuResidentMesh {
    device: GpuMeshDevice,
    shader: wgpu::ShaderModule,
    vertices: u32,
    triangles: u32,
    buffers: Buffers,
    largest_coordinate: f32,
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
    largest: wgpu::Buffer,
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
            _ => &self.largest,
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
        let blocks = vertices.div_ceil(BLOCK);
        let tops = blocks.div_ceil(BLOCK);
        // At most half full, so that a search ends soon.
        let slots = (vertices * 2).next_power_of_two();
        let make = |label, words| buffer(self, label, words);
        let device = self.raw_device();
        let buffers = Buffers {
            params: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute resident mesh parameters"),
                size: 32,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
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
            largest: make("BoolCompute resident mesh largest coordinate", 1)?,
            offsets: make("BoolCompute resident mesh offsets", count + 1)?,
        };
        let queue = self.raw_queue();
        let params = [vertices, triangles, blocks, tops, slots - 1, 0, 0, 0];
        queue.write_buffer(&buffers.params, 0, bytemuck::cast_slice(&params));
        queue.write_buffer(&buffers.offsets, count * 4, &(triangles * 3).to_ne_bytes());
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU resident mesh shader"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("shaders/gpu_resident_mesh.wgsl"),
                    include_str!("shaders/gpu_rows.wgsl"),
                )
                .into(),
            ),
        });
        let mut mesh = GpuResidentMesh {
            device: self.clone(),
            shader,
            vertices,
            triangles,
            buffers,
            largest_coordinate: 0.0,
        };
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for (entry, bindings, items) in [
                ("put_vertices", &[0, 1, 4, 7, 11][..], vertices),
                ("join_vertices", &[0, 1, 4, 5], vertices),
                ("count_corners", &[0, 2, 3, 5, 8, 9], triangles),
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
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute resident mesh readback"),
            size: 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(&own.largest, 0, &readback, 0, 4);
        let submission = queue.submit([encoder.finish()]);
        let (sender, mapped) = oneshot::channel();
        readback.slice(..).map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.finish_submitted(submission).await?;
        let failed = |error: String| GpuMeshAssetError::Execution(error);
        mapped
            .await
            .map_err(|error| failed(error.to_string()))?
            .map_err(|error| failed(error.to_string()))?;
        let view = readback.slice(..).get_mapped_range();
        let view = view.map_err(|error| failed(error.to_string()))?;
        let bits = u32::from_ne_bytes(view[..4].try_into().expect("four bytes"));
        mesh.largest_coordinate = f32::from_bits(bits);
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
        let device = self.device.raw_device();
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("BoolCompute GPU resident mesh pipeline"),
            layout: None,
            module: &self.shader,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        let own = bindings.iter().map(|&at| (at, self.buffers.at(at)));
        let entries: Vec<_> = own
            .chain(others.iter().copied())
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BoolCompute GPU resident mesh bind group"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let groups = items.div_ceil(GROUP) as usize;
        let (x, y) = dispatch_dimensions(self.device.raw_limits(), groups)?;
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(x, y, 1);
        Ok(())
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

    /// Four `f32` for each triangle, the last without a meaning, with the bits
    /// of [`crate::measure::face_normals`].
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
