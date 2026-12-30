//! Booleans whose result stays on the GPU. The TypeScript half keeps both
//! inputs with all their attributes in GPU buffers. This half decides, exactly,
//! which of their triangles the result keeps, and makes the few new ones along
//! the cut.
use crate::host::*;
use crater::{Backend, BooleanOperand, BooleanRequest, GpuEngine, Mat4, SurfaceSelection};

use crate::{MeshHandle, Origin, Pair, Result, attach, err, operation_named};

#[wasm_bindgen]
impl MeshHandle {
    /// The triangles in the order that [`Cut::words`] counts them, with the
    /// vertices of the source, and the source triangle of each.
    pub fn drawn_triangles(&self) -> Result<Vec<Uint32Array>> {
        let shape = self.shape()?;
        let sources: Vec<u32> = (0..shape.mesh.triangle_count() as u32)
            .map(|t| shape.source(t))
            .collect();
        let indices: Vec<[u32; 3]> = sources
            .iter()
            .map(|&t| self.mesh.triangles()[t as usize])
            .collect();
        Ok(vec![
            indices.as_flattened().into(),
            sources.as_slice().into(),
        ])
    }
}

#[wasm_bindgen]
pub struct GpuBooleanEngine {
    engine: GpuEngine,
}

impl GpuBooleanEngine {
    fn builder() -> crater::GpuEngineBuilder {
        GpuEngine::builder()
            .cpu_threads(crate::host::threads())
            .cache_capacity_bytes(256 << 20)
    }

    async fn build(builder: crater::GpuEngineBuilder) -> Result<GpuBooleanEngine> {
        let engine = builder.build().await.map_err(err)?;
        Ok(Self { engine })
    }

    /// On the graphics device of another program.
    ///
    /// # Safety
    ///
    /// As in [`crater::GpuEngineBuilder::shared_device`].
    #[cfg(not(target_arch = "wasm32"))]
    pub async unsafe fn create_shared(
        device: crater::gpu_share::SharedDevice,
    ) -> Result<GpuBooleanEngine> {
        // SAFETY: The caller promises the same.
        Self::build(unsafe { Self::builder().shared_device(device) }).await
    }
}

#[wasm_bindgen]
impl GpuBooleanEngine {
    pub async fn create() -> Result<GpuBooleanEngine> {
        Self::build(Self::builder()).await
    }

    /// The other operations, on the same device.
    pub async fn mesh_engine(&self) -> Result<crate::gpu_mesh::GpuMeshEngine> {
        let device = self.engine.mesh_device().await.map_err(err)?;
        Ok(crate::gpu_mesh::GpuMeshEngine::new(device))
    }

    /// The approximate Boolean through distances on a grid.
    #[allow(clippy::too_many_arguments)]
    pub async fn field(
        &self,
        operation: String,
        a: &MeshHandle,
        matrix_a: Vec<f32>,
        b: &MeshHandle,
        matrix_b: Vec<f32>,
        resolution: u32,
        sheets: Vec<u8>,
    ) -> Result<Value> {
        let request = crate::field_request(&operation, resolution, &sheets, Backend::Gpu)?;
        let pair = Pair::new(a, &matrix_a, b, &matrix_b)?;
        let (left, right) = pair.instances();
        let result = self.engine.boolean_instances(left, right, request).await;
        let result = result.map_err(err)?;
        note!(&result, a.as_input()?, b.as_input()?);
        Ok(crate::ops::mesh_data(&result.mesh))
    }

    /// The same with its surface left on the GPU.
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name = fieldOnGpu)]
    pub async fn field_on_gpu(
        &self,
        operation: String,
        a: &MeshHandle,
        matrix_a: Vec<f32>,
        b: &MeshHandle,
        matrix_b: Vec<f32>,
        resolution: u32,
        sheets: Vec<u8>,
    ) -> Result<FieldSurface> {
        let request = crate::field_request(&operation, resolution, &sheets, Backend::Gpu)?;
        let pair = Pair::new(a, &matrix_a, b, &matrix_b)?;
        let (left, right) = pair.instances();
        let field = self
            .engine
            .dispatch_resident_instances(left, right, request);
        let mesh = self.engine.prepare_render_mesh(field.await.map_err(err)?);
        let mesh = mesh.map_err(err)?;
        let info = self.engine.inspect_render_mesh(&mesh).await.map_err(err)?;
        if info.capacity_overflow {
            return Err(err("GPU execution failed: the surface did not fit"));
        }
        Ok(FieldSurface {
            mesh,
            vertices: info.vertices,
            indices: info.indices,
        })
    }

    /// The result stands in the space of `a`. `matrix_b` goes from `b` to `a`.
    pub async fn cut(
        &self,
        operation: String,
        a: &MeshHandle,
        b: &MeshHandle,
        matrix_b: Vec<f32>,
        sheets: Vec<u8>,
    ) -> Result<Cut> {
        let request = BooleanRequest {
            operation: operation_named(&operation)?,
            backend: Backend::Gpu,
            fill_rule_a: crate::sheet_at(&sheets, 0),
            fill_rule_b: crate::sheet_at(&sheets, 1),
            ..Default::default()
        };
        let pair = Pair::new(a, &Mat4::IDENTITY.to_cols_array(), b, &matrix_b)?;
        let (left, right) = pair.instances();
        let selection = self
            .engine
            .select_surface_instances(left, right, request)
            .await
            .map_err(err)?;
        let sources = selection.patch_provenance();
        let patch = attach(selection.patch(), &pair.placed(request.operation), |t| {
            Origin::Source {
                operand: usize::from(sources[t].operand == BooleanOperand::B),
                triangle: sources[t].source_triangle,
            }
        })?;
        Ok(Cut {
            patch: Some(MeshHandle::from_mesh(patch)),
            selection,
        })
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
impl GpuBooleanEngine {
    /// The `GPUDevice` that a renderer must share.
    pub fn device(&self) -> Result<Value> {
        let device = self.engine.device().as_webgpu();
        let device = device.ok_or_else(|| err("WebGPU is not available"))?;
        Ok(device.clone().into())
    }
}

#[wasm_bindgen]
pub struct Cut {
    pub(crate) selection: SurfaceSelection,
    patch: Option<MeshHandle>,
}

#[wasm_bindgen]
impl Cut {
    /// One bit per triangle, those of `a` first.
    pub fn words(&self) -> Uint32Array {
        self.selection.words().into()
    }

    /// The number of bits set before each word.
    pub fn prefix(&self) -> Uint32Array {
        self.selection.prefix().into()
    }

    pub fn kept_a(&self) -> u32 {
        self.selection.kept()[0] as u32
    }

    pub fn kept_b(&self) -> u32 {
        self.selection.kept()[1] as u32
    }

    /// Whether the kept triangles of `b` show their back.
    pub fn b_reversed(&self) -> bool {
        self.selection.reversed()[1]
    }

    /// The new triangles, once.
    pub fn patch(&mut self) -> Option<MeshHandle> {
        self.patch.take()
    }

    /// 1 for each new triangle that lies on `b`.
    pub fn patch_operands(&self) -> Vec<u8> {
        let sources = self.selection.patch_provenance().iter();
        sources
            .map(|s| u8::from(s.operand == BooleanOperand::B))
            .collect()
    }
}

/// The surface of a Boolean on a grid, in buffers of the engine.
#[wasm_bindgen]
pub struct FieldSurface {
    mesh: crater::GpuResidentRenderMesh,
    pub(crate) vertices: usize,
    pub(crate) indices: usize,
}

impl FieldSurface {
    pub(crate) fn positions(&self) -> Option<&wgpu::Buffer> {
        self.mesh.vertex_buffer()
    }
    pub(crate) fn order(&self) -> Option<&wgpu::Buffer> {
        self.mesh.index_buffer()
    }
}

/// What only bindings on real devices need.
#[cfg(not(target_arch = "wasm32"))]
impl GpuBooleanEngine {
    pub fn device(&self) -> &wgpu::Device {
        self.engine.device()
    }

    pub fn queue(&self) -> &wgpu::Queue {
        self.engine.queue()
    }

    pub fn clear(&self) {
        self.engine.clear_cache();
    }

    /// [`crate::BooleanEngine::compute`] on the GPU.
    pub async fn compute(
        &self,
        operation: &str,
        a: &MeshHandle,
        matrix_a: &[f32],
        b: &MeshHandle,
        matrix_b: &[f32],
        sheets: &[u8],
    ) -> Result<crate::BooleanOutput> {
        let request = BooleanRequest {
            operation: operation_named(operation)?,
            backend: Backend::Gpu,
            fill_rule_a: crate::sheet_at(sheets, 0),
            fill_rule_b: crate::sheet_at(sheets, 1),
            ..Default::default()
        };
        let pair = Pair::new(a, matrix_a, b, matrix_b)?;
        let (left, right) = pair.instances();
        let result = self.engine.boolean_instances(left, right, request).await;
        pair.finish(result.map_err(err)?, request.operation)
    }
}
