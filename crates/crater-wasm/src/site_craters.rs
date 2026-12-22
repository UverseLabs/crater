//! The site's hero: a body that impactors carve live. Every update is one
//! robust surface Boolean, `body − (impactor₀ ∪ impactor₁ ∪ …)`, where the
//! impactors are arbitrary closed meshes (spheres, boxes, pyramids, tori, …)
//! that the page keeps apart, so the tool operand is one closed mesh of
//! disjoint shells and a single Boolean carves every crater.
//!
//! Three lanes:
//! - `cpu`: the CPU engine; the mesh comes back to JavaScript.
//! - `gpu`: the GPU engine with the mesh read back to JavaScript.
//! - `resident` ([`WasmSiteCraters::carve_resident`]): the GPU engine keeps
//!   the result in render-ready GPU buffers and hands out their WebGPU
//!   handles; nothing is read back. The exact contact, splitting and
//!   classification stages still run on the CPU in every lane.
use std::cell::RefCell;

use crater::{
    Backend, BooleanAlgorithm, BooleanOperand, BooleanOperation, BooleanRequest, Engine, GpuEngine,
    GpuResidentSurfaceMesh, Mesh, MeshInstance, SurfacePreviewPayload,
};
use js_sys::{Float32Array, Object, Reflect, Uint32Array};
use wasm_bindgen::prelude::*;

use super::{js_error, mesh_from_flat_buffers};

fn err(error: impl ToString) -> JsValue {
    js_error(error.to_string())
}

/// The hero body, and the engines that carve it.
#[wasm_bindgen(js_name = SiteCraters)]
pub struct WasmSiteCraters {
    body: Mesh,
    cpu: Engine,
    gpu: Option<GpuEngine>,
    gpu_error: String,
    /// The latest resident result: its buffers are what the page draws, so
    /// it lives until the next resident result replaces it.
    resident: RefCell<Option<GpuResidentSurfaceMesh>>,
}

#[wasm_bindgen(js_class = SiteCraters)]
impl WasmSiteCraters {
    /// With `gpu` the GPU engine is created too (it needs WebGPU); without
    /// it, or when that fails, only the CPU lane exists.
    pub async fn create(positions: Vec<f32>, indices: Vec<u32>, gpu: bool) -> Result<WasmSiteCraters, JsValue> {
        console_error_panic_hook::set_once();
        let body = mesh_from_flat_buffers(positions, indices, "crater body")?;
        let cpu = Engine::builder().cpu_threads(1).build();
        let (gpu, gpu_error) = if gpu {
            match GpuEngine::builder().cpu_threads(1).build().await {
                Ok(engine) => (Some(engine), String::new()),
                Err(error) => (None, error.to_string()),
            }
        } else {
            (None, String::new())
        };
        Ok(Self { body, cpu, gpu, gpu_error, resident: RefCell::new(None) })
    }

    /// Replaces the body (another subdivision level); the engines stay.
    #[wasm_bindgen(js_name = setBody)]
    pub fn set_body(&mut self, positions: Vec<f32>, indices: Vec<u32>) -> Result<(), JsValue> {
        self.body = mesh_from_flat_buffers(positions, indices, "crater body")?;
        Ok(())
    }

    /// The GPU adapter's name, or an empty string for the CPU lane only.
    #[wasm_bindgen(getter, js_name = gpuAdapter)]
    pub fn gpu_adapter(&self) -> String {
        self.gpu.as_ref().map(|g| g.adapter_info().name.clone()).unwrap_or_default()
    }

    /// Why the GPU engine is missing when it was asked for, else empty.
    #[wasm_bindgen(getter, js_name = gpuError)]
    pub fn gpu_error(&self) -> String {
        self.gpu_error.clone()
    }

    /// Borrow the latest exact cut for a full readback without invalidating redraw.
    /// The caller must finish copying before submitting another cut.
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(js_name = previewBuffers)]
    pub fn preview_buffers(&self) -> Result<JsValue, JsValue> {
        crate::surface_preview_buffers(
            self.gpu.as_ref().ok_or_else(|| js_error("the GPU lane needs WebGPU"))?,
            self.resident.borrow().as_ref(),
        )
    }

    /// The GPU engine's `GPUDevice`, for drawing resident results with
    /// WebGPU in the same worker; `null` without the GPU engine.
    #[wasm_bindgen(getter, js_name = gpuDevice)]
    pub fn gpu_device(&self) -> JsValue {
        #[cfg(target_arch = "wasm32")]
        if let Some(device) = self.gpu.as_ref().and_then(|g| g.device().as_webgpu().cloned()) {
            return JsValue::from(device);
        }
        JsValue::NULL
    }

    #[wasm_bindgen(getter, js_name = bodyTriangles)]
    pub fn body_triangle_count(&self) -> u32 {
        self.body.triangle_count() as u32
    }

    /// One Boolean: the body minus the tool mesh (`positions`, `indices`:
    /// the impactors, disjoint closed shells), on `lane` ("cpu" or "gpu").
    /// Returns `{ positions, indices, source }`; `source[t]` is the tool
    /// triangle a result triangle was cut from, `0xffffffff` for the body,
    /// and `0xfffffffe` when the lane reports no provenance.
    pub async fn carve(&self, positions: Vec<f32>, indices: Vec<u32>, lane: String) -> Result<JsValue, JsValue> {
        if indices.is_empty() {
            return result_object(&self.body, Some(vec![u32::MAX; self.body.triangle_count()]));
        }
        let tool = mesh_from_flat_buffers(positions, indices, "impactors")?;
        let a = MeshInstance::new(&self.body);
        let b = MeshInstance::new(&tool);
        let result = if lane == "gpu" {
            let gpu = self.gpu.as_ref().ok_or_else(|| js_error("the GPU lane needs WebGPU"))?;
            gpu.boolean_instances(a, b, request(Backend::Gpu)).await
        } else {
            self.cpu.boolean_instances(a, b, request(Backend::Cpu))
        }
        .map_err(err)?;
        let source = result.triangle_provenance.as_ref().map(|provenance| {
            provenance
                .iter()
                .map(|p| match p.operand {
                    BooleanOperand::A => u32::MAX,
                    BooleanOperand::B => p.source_triangle,
                })
                .collect::<Vec<u32>>()
        });
        result_object(&result.mesh, source)
    }

    /// One Boolean whose result stays on the GPU: the body minus the tool
    /// mesh, kept in render-ready buffers. Resolves once the work is
    /// submitted to the GPU queue, with `{ vertices, indices, indirect,
    /// triangles }`: the WebGPU vertex buffer (`vec4<f32>` positions, 16-byte
    /// stride), the `u32` index buffer, the indexed-indirect draw arguments
    /// and the triangle count. The buffers stay valid until the next call.
    #[wasm_bindgen(js_name = carveResident)]
    pub async fn carve_resident(&self, positions: Vec<f32>, indices: Vec<u32>) -> Result<JsValue, JsValue> {
        let gpu = self.gpu.as_ref().ok_or_else(|| js_error("the GPU lane needs WebGPU"))?;
        if indices.is_empty() {
            return Err(js_error("the resident lane needs at least one impactor"));
        }
        let tool = mesh_from_flat_buffers(positions, indices, "impactors")?;
        let mesh = gpu
            .prepare_surface_preview_instances(MeshInstance::new(&self.body), MeshInstance::new(&tool), request(Backend::Gpu))
            .await
            .map_err(err)?;
        self.hand_out(mesh)
    }

    /// The exact Boolean's plan, without the mesh: the body minus the tool
    /// (`positions`, `indices`), planned on the CPU engine and packed into
    /// `u32` words for [`Self::carve_resident_plan`] in another worker
    /// (whose body must be the same mesh).
    pub fn plan(&self, positions: Vec<f32>, indices: Vec<u32>) -> Result<Uint32Array, JsValue> {
        let tool = mesh_from_flat_buffers(positions, indices, "impactors")?;
        let payload = self
            .cpu
            .surface_preview_payload_instances(MeshInstance::new(&self.body), MeshInstance::new(&tool), request(Backend::Cpu))
            .map_err(err)?;
        Ok(Uint32Array::from(payload.as_words()))
    }

    /// The resident lane drawn from a plan made elsewhere ([`Self::plan`] on
    /// the same body and tool): the GPU engine assembles the exact result
    /// into render-ready buffers; nothing is computed or read back here.
    /// The body's geometry stays on the GPU across calls; only the tool's is
    /// written. Resolves as [`Self::carve_resident`] does.
    #[wasm_bindgen(js_name = carveResidentPlan)]
    pub fn carve_resident_plan(&self, positions: Vec<f32>, indices: Vec<u32>, plan: Vec<u32>) -> Result<JsValue, JsValue> {
        let gpu = self.gpu.as_ref().ok_or_else(|| js_error("the GPU lane needs WebGPU"))?;
        if indices.is_empty() {
            return Err(js_error("the resident lane needs at least one impactor"));
        }
        let tool = mesh_from_flat_buffers(positions, indices, "impactors")?;
        let mesh = gpu
            .prepare_surface_preview_from_payload(
                MeshInstance::new(&self.body),
                MeshInstance::new(&tool),
                request(Backend::Gpu),
                &SurfacePreviewPayload::from_words(plan),
            )
            .map_err(err)?;
        self.hand_out(mesh)
    }
}

impl WasmSiteCraters {
    /// The resident result's WebGPU handles for the page; it keeps the
    /// buffers alive until the next result replaces it.
    fn hand_out(&self, mesh: GpuResidentSurfaceMesh) -> Result<JsValue, JsValue> {
        let handle =|buffer: Option<&wgpu::Buffer>| -> Result<JsValue, JsValue> {
            #[cfg(target_arch = "wasm32")]
            if let Some(buffer) = buffer.and_then(|b| b.as_webgpu().cloned()) {
                return Ok(JsValue::from(buffer));
            }
            let _ = buffer;
            Err(js_error("the resident result has no WebGPU buffers"))
        };
        let object = Object::new();
        Reflect::set(&object, &"vertices".into(), &handle(mesh.vertex_buffer())?)?;
        Reflect::set(&object, &"indices".into(), &handle(mesh.index_buffer())?)?;
        Reflect::set(&object, &"indirect".into(), &handle(mesh.indirect_buffer())?)?;
        Reflect::set(&object, &"triangles".into(), &(mesh.triangle_count() as u32).into())?;
        // The previous result's buffers go back to the engine only now, after
        // the page has the new ones.
        self.resident.replace(Some(mesh));
        Ok(object.into())
    }
}

fn request(backend: Backend) -> BooleanRequest {
    BooleanRequest {
        algorithm: BooleanAlgorithm::Surface,
        operation: BooleanOperation::Difference,
        backend,
        ..BooleanRequest::default()
    }
}

fn result_object(mesh: &Mesh, source: Option<Vec<u32>>) -> Result<JsValue, JsValue> {
    let positions: Vec<f32> = mesh.vertices().iter().flatten().copied().collect();
    let indices: Vec<u32> = mesh.triangles().iter().flatten().copied().collect();
    let source = source.unwrap_or_else(|| vec![u32::MAX - 1; mesh.triangle_count()]);
    let object = Object::new();
    Reflect::set(&object, &"positions".into(), &Float32Array::from(positions.as_slice()))?;
    Reflect::set(&object, &"indices".into(), &Uint32Array::from(indices.as_slice()))?;
    Reflect::set(&object, &"source".into(), &Uint32Array::from(source.as_slice()))?;
    Ok(object.into())
}
