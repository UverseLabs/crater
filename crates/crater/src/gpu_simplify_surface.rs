//! Device-side patch ownership and fan validation for fitted simplification.
use super::{GpuSimplifyError, GpuSimplifyResult, Step, dispatch};
use crate::gpu_asset::{GpuMeshAsset, GpuMeshAssetError, GpuMeshDevice, GpuMeshGenerations};
use crate::simplify::surface::{self, FirstPass};
use crate::{Mesh, MeshSimplifyResult, SimplifyTarget};
use futures_channel::oneshot;
use wgpu::{Buffer, BufferUsages as Usage};

#[cfg(target_arch = "wasm32")]
#[path = "gpu_simplify_surface_output.rs"]
mod output;

/// A fixed mesh and its spatial partition for repeated surface simplification.
/// Each call computes the movable vertices of each first-pass patch and validates vertex
/// links on the GPU. The CPU checks longer links, plans contractions and
/// returns the complete fitted mesh and report.
pub struct GpuPreparedSurfaceSimplifier {
    device: GpuMeshDevice,
    mesh: Mesh,
    triangles: Buffer,
    generations: GpuMeshGenerations,
    partition: Option<(Partition, surface::FixedSource)>,
    #[cfg(target_arch = "wasm32")]
    assembler: Option<wgpu::ComputePipeline>,
}

struct Partition {
    step: Step,
    order: Vec<u32>,
    ranks: Vec<u32>,
    status: Buffer,
    readback: Buffer,
}

impl GpuMeshDevice {
    /// Prepares the surface partition and geometry for repeated fits.
    /// The device checks ownership on every call. Compatible calls can
    /// reuse input edge scores. Each call selects and validates its own
    /// collapses and returns the same result as [Mesh::simplified_surface].
    /// Position bits and triangle indices must match the asset. Keep the asset
    /// unchanged, and prepare again after any edit.
    pub fn prepare_surface_simplifier(
        &self,
        asset: &GpuMeshAsset,
        mesh: &Mesh,
    ) -> GpuSimplifyResult<GpuPreparedSurfaceSimplifier> {
        self.check_device()?;
        if !self.owns_asset(asset) {
            return Err(GpuMeshAssetError::Execution(
                "the asset belongs to another GPU device".into(),
            ).into());
        }
        if bytemuck::cast_slice::<_, u32>(asset.positions())
            != bytemuck::cast_slice::<_, u32>(mesh.vertices())
            || asset.triangles() != mesh.triangles()
        {
            return Err(GpuSimplifyError::MeshMismatch);
        }
        let partition = surface::prepare(mesh).map(|(order, ranks, fixed)| {
            Partition::new(self, asset, order, ranks).map(|plan| (plan, fixed))
        }).transpose()?;
        self.check_device()?;
        Ok(GpuPreparedSurfaceSimplifier {
            device: self.clone(),
            mesh: mesh.clone(),
            triangles: asset.triangle_buffer().clone(),
            generations: asset.generations(),
            partition,
            #[cfg(target_arch = "wasm32")]
            assembler: None,
        })
    }
}

impl Partition {
    fn new(
        device: &GpuMeshDevice,
        asset: &GpuMeshAsset,
        order: Vec<u32>,
        ranks: Vec<u32>,
    ) -> Result<Self, GpuMeshAssetError> {
        let raw = device.raw_device();
        let limits = device.raw_limits();
        let count = order.len() as u64;
        let bytes = count * 4;
        let limit = limits.max_buffer_size.min(u64::from(limits.max_storage_buffer_binding_size));
        if bytes > limit {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "surface simplification link status",
                required: bytes,
                limit,
            });
        }
        let (x, y, pitch) = dispatch(limits, count)?;
        let allocate = |label, size, usage| {
            raw.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let params = allocate("Surface link parameters", 16, Usage::UNIFORM | Usage::COPY_DST);
        let owners = allocate("Surface patch ranks", bytes, Usage::STORAGE | Usage::COPY_DST);
        let status = allocate("Surface link status", bytes, Usage::STORAGE | Usage::COPY_SRC);
        let readback = allocate("Surface link readback", bytes, Usage::MAP_READ | Usage::COPY_DST);
        let header = [count as u32, pitch, 0, 0];
        device.raw_queue().write_buffer(&params, 0, bytemuck::cast_slice(&header));
        device.raw_queue().write_buffer(&owners, 0, bytemuck::cast_slice(&ranks));
        let module = raw.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Surface simplification links"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gpu_simplify_surface.wgsl").into()),
        });
        let pipeline = raw.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Surface simplification links"),
            layout: None,
            module: &module,
            entry_point: Some("surface_links"),
            compilation_options: Default::default(),
            cache: None,
        });
        let inputs = [
            &params,
            asset.triangle_buffer(),
            asset.vertex_incident_offset_buffer(),
            asset.vertex_incident_triangle_buffer(),
            &owners,
            &status,
        ];
        let entries = inputs.iter().enumerate().map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding: binding as u32,
            resource: buffer.as_entire_binding(),
        }).collect::<Vec<_>>();
        let bind_group = raw.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Surface simplification links"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let step = Step { pipeline, bind_group, dispatch: (x, y) };
        Ok(Self { step, order, ranks, status, readback })
    }

    async fn links(&mut self, device: &GpuMeshDevice) -> Result<Vec<u32>, GpuMeshAssetError> {
        let bytes = self.order.len() as u64 * 4;
        let mut encoder = device.raw_device().create_command_encoder(
            &wgpu::CommandEncoderDescriptor { label: Some("Surface simplification links") },
        );
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Surface simplification links"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.step.pipeline);
            pass.set_bind_group(0, &self.step.bind_group, &[]);
            pass.dispatch_workgroups(self.step.dispatch.0, self.step.dispatch.1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.status, 0, &self.readback, 0, bytes);
        let submission = device.raw_queue().submit([encoder.finish()]);
        let slice = self.readback.slice(..bytes);
        let (sender, receiver) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        struct Unmap<'a>(&'a Buffer);
        impl Drop for Unmap<'_> {
            fn drop(&mut self) {
                self.0.unmap();
            }
        }
        let _guard = Unmap(&self.readback);
        #[cfg(not(target_arch = "wasm32"))]
        if let Err(error) = device.finish_polled_until(submission, || false) {
            device.check_device()?;
            return Err(error);
        }
        #[cfg(target_arch = "wasm32")]
        let _ = submission;
        let failure = GpuMeshAssetError::Execution;
        let map = receiver.await;
        device.check_device()?;
        map.map_err(|_| failure("surface link map callback dropped".into()))?
            .map_err(|error| failure(error.to_string()))?;
        let mapped = slice.get_mapped_range().map_err(|error| failure(error.to_string()))?;
        Ok(bytemuck::cast_slice(&mapped).to_vec())
    }
}

impl GpuPreparedSurfaceSimplifier {
    /// Whether a valid request on this preparation dispatches the patch-link shader.
    /// The browser preview uses this to avoid timing a CPU-only fallback as GPU work.
    #[cfg(target_arch = "wasm32")]
    #[doc(hidden)]
    pub fn uses_gpu_links(&self, target: SimplifyTarget) -> GpuSimplifyResult<bool> {
        let (_, count) = surface::resolve(&self.mesh, target)?;
        Ok(self.partition.is_some() && count.is_some())
    }

    /// Returns exactly the result of [Mesh::simplified_surface]. Inputs that
    /// lack a spatial partition use the same CPU fallback as that method.
    pub async fn simplify_async(
        &mut self,
        asset: &GpuMeshAsset,
        target: SimplifyTarget,
    ) -> GpuSimplifyResult<MeshSimplifyResult> {
        if !self.device.owns_asset(asset)
            || asset.triangle_buffer() != &self.triangles
            || asset.generations() != self.generations
            // Position generations saturate. Compare values if subsequent
            // writes can no longer advance the counter.
            || (self.generations.positions == u64::MAX
                && bytemuck::cast_slice::<_, u32>(asset.positions())
                    != bytemuck::cast_slice::<_, u32>(self.mesh.vertices()))
        {
            return Err(GpuSimplifyError::StaleAsset);
        }
        self.device.check_device()?;
        let (options, count) = surface::resolve(&self.mesh, target)?;
        let (Some((layout, fixed)), Some(_)) = (&mut self.partition, count) else {
            return Ok(surface::simplify_with_links(&self.mesh, options, count, None)?);
        };
        let mut status = layout.links(&self.device).await?;
        let first = FirstPass::new(&layout.order, &layout.ranks, &mut status, fixed);
        Ok(surface::simplify_with_links(&self.mesh, options, count, Some(first))?)
    }

    /// Blocking native variant of [Self::simplify_async].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn simplify(
        &mut self,
        asset: &GpuMeshAsset,
        target: SimplifyTarget,
    ) -> GpuSimplifyResult<MeshSimplifyResult> {
        pollster::block_on(self.simplify_async(asset, target))
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn link_status_matches_an_independent_ordered_map() {
    use std::collections::BTreeMap;
    let device = match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => device,
        Err(GpuMeshAssetError::AdapterUnavailable) => return,
        Err(err) => panic!("{err}"),
    };
    let sphere = crate::primitives::uv_sphere(1.0, 96, 24).unwrap();
    let mut faces = sphere.triangles().to_vec();
    faces[78].swap(1, 2);
    faces.push(faces[140]);
    faces.remove(356);
    let broken = Mesh::new(sphere.vertices().to_vec(), faces).unwrap();
    let mut seen = [false; 4];
    for mesh in [sphere, broken] {
        let asset = device.prepare_mesh(&mesh).unwrap();
        let mut prepared = device.prepare_surface_simplifier(&asset, &mesh).unwrap();
        let (partition, _) = prepared.partition.as_mut().unwrap();
        let result = pollster::block_on(partition.links(&device)).unwrap();
        let mut fans = vec![Vec::new(); mesh.vertex_count()];
        for &[a, b, c] in mesh.triangles() {
            for (id, left, right) in [(a, b, c), (b, c, a), (c, a, b)] {
                fans[id as usize].push((left, right));
            }
        }
        for (id, row) in fans.iter().enumerate() {
            let mut next: BTreeMap<_, _> = row.iter().copied().collect();
            let expected = if row.len() > 16 {
                3
            } else if row.len() < 3 || next.len() != row.len() {
                0
            } else {
                let first = row[0].0;
                let mut at = first;
                while let Some(neighbor) = next.remove(&at) {
                    at = neighbor;
                }
                if !next.is_empty() || at != first {
                    0
                } else if row.iter().any(|&(v, _)| partition.ranks[v as usize] > partition.ranks[id]) {
                    1
                } else {
                    2
                }
            };
            assert_eq!(result[id], expected, "link at vertex {id}");
            seen[expected as usize] = true;
        }
    }
    assert_eq!(seen, [true; 4]);
    let mesh = crate::primitives::uv_sphere(1.0, 16, 8).unwrap();
    let asset = device.prepare_mesh(&mesh).unwrap();
    let mut prepared = device.prepare_surface_simplifier(&asset, &mesh).unwrap();
    let (partition, _) = prepared.partition.as_mut().unwrap();
    device.inject_device_error_for_test("lost during surface link readback");
    assert!(matches!(
        pollster::block_on(partition.links(&device)),
        Err(GpuMeshAssetError::DeviceUnavailable(_)),
    ));
    let (sender, receiver) = oneshot::channel();
    partition.readback.slice(..).map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    device.raw_device().poll(wgpu::PollType::wait_indefinitely()).unwrap();
    pollster::block_on(receiver).unwrap().expect("failed read left the buffer mapped");
    partition.readback.unmap();
}
