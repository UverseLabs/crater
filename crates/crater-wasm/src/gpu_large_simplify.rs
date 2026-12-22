//! Explicit large closed-mesh simplification for browser WebGPU consumers.
use crater::MeshSimplifyOptions;
use crater::gpu_asset::GpuMeshAsset;
use crater::gpu_simplify::{GpuPreparedLargeResidentSimplifier, GpuResidentSimplifyError};
use wasm_bindgen::prelude::*;

use crate::{gpu_queries::WasmGpuQueryDevice, mesh_from_flat_buffers};

fn query_error(error: GpuResidentSimplifyError) -> JsValue {
    let name = match error {
        GpuResidentSimplifyError::Simplify(_) => "Simplify",
        GpuResidentSimplifyError::Gpu(_) => "Gpu",
        GpuResidentSimplifyError::Unsupported(_) => "Unsupported",
        GpuResidentSimplifyError::MeshMismatch => "MeshMismatch",
        GpuResidentSimplifyError::StaleAsset => "StaleAsset",
        _ => "GpuResidentSimplifyError",
    };
    let value = js_sys::Error::new(&error.to_string());
    value.set_name(name);
    value.into()
}

#[wasm_bindgen(js_class = GpuQueryDevice)]
impl WasmGpuQueryDevice {
    /// Uploads a closed, attribute-free indexed mesh and prepares the GPU
    /// greedy solver for its requested output triangle count.
    #[wasm_bindgen(js_name = prepareLargeResidentSimplifier)]
    pub async fn prepare_large_resident_simplifier(
        &self,
        positions: Vec<f32>,
        triangles: Vec<u32>,
        target_triangles: u32,
    ) -> Result<WasmLargeSimplifier, JsValue> {
        let mesh = mesh_from_flat_buffers(positions, triangles, "large resident simplification")?;
        let device = self.device();
        let asset = device
            .prepare_large_resident_source(&mesh)
            .await
            .map_err(query_error)?;
        let options = MeshSimplifyOptions::triangle_count(target_triangles as usize);
        let solver = device
            .prepare_large_resident_simplifier(&asset, &mesh, options)
            .await
            .map_err(query_error)?;
        Ok(WasmLargeSimplifier { asset, solver })
    }
}

#[wasm_bindgen(js_name = LargeResidentSimplifier)]
pub struct WasmLargeSimplifier {
    asset: GpuMeshAsset,
    solver: GpuPreparedLargeResidentSimplifier,
}

#[wasm_bindgen(js_class = LargeResidentSimplifier)]
impl WasmLargeSimplifier {
    /// Consumes this preparation. The returned buffers and event range belong
    /// to this completed solve and can be copied or rendered on its device.
    pub async fn run(mut self) -> Result<WasmLargeSimplifiedMesh, JsValue> {
        let r = self.solver.run(&self.asset).await.map_err(query_error)?;
        Ok(WasmLargeSimplifiedMesh {
            device: r.device().clone(),
            queue: r.queue().clone(),
            positions: r.position_buffer().clone(),
            indices: r.index_buffer().clone(),
            report: r.report_buffer().clone(),
            events: r
                .collapse_events()
                .map(|s| (s.buffer().clone(), s.offset() as u32, s.size() as u32)),
            vertices: r.vertex_count() as u32,
            faces: r.triangle_count() as u32,
        })
    }
}

/// A fenced result. Use the first three binary32 coordinates per vertex and
/// three u32 indices per face from their respective buffers. The report is
/// the complete native packed report. The optional event range holds eight
/// u32 words per accepted collapse in original acceptance order.
#[wasm_bindgen(js_name = LargeResidentSimplifiedMesh)]
pub struct WasmLargeSimplifiedMesh {
    device: wgpu::Device,
    queue: wgpu::Queue,
    positions: wgpu::Buffer,
    indices: wgpu::Buffer,
    report: wgpu::Buffer,
    events: Option<(wgpu::Buffer, u32, u32)>,
    vertices: u32,
    faces: u32,
}

fn buffer(buffer: &wgpu::Buffer) -> JsValue {
    buffer
        .as_webgpu()
        .map_or(JsValue::NULL, |b| b.clone().into())
}

#[wasm_bindgen(js_class = LargeResidentSimplifiedMesh)]
impl WasmLargeSimplifiedMesh {
    #[wasm_bindgen(getter, js_name = gpuDevice)]
    pub fn gpu_device(&self) -> JsValue {
        self.device
            .as_webgpu()
            .map_or(JsValue::NULL, |d| d.clone().into())
    }
    #[wasm_bindgen(getter, js_name = gpuQueue)]
    pub fn gpu_queue(&self) -> JsValue {
        self.queue
            .as_webgpu()
            .map_or(JsValue::NULL, |q| q.clone().into())
    }
    #[wasm_bindgen(getter, js_name = positionBuffer)]
    pub fn position_buffer(&self) -> JsValue {
        buffer(&self.positions)
    }
    #[wasm_bindgen(getter, js_name = indexBuffer)]
    pub fn index_buffer(&self) -> JsValue {
        buffer(&self.indices)
    }
    #[wasm_bindgen(getter, js_name = reportBuffer)]
    pub fn report_buffer(&self) -> JsValue {
        buffer(&self.report)
    }
    #[wasm_bindgen(getter, js_name = vertexCount)]
    pub fn vertex_count(&self) -> u32 {
        self.vertices
    }
    #[wasm_bindgen(getter, js_name = triangleCount)]
    pub fn triangle_count(&self) -> u32 {
        self.faces
    }
    #[wasm_bindgen(getter, js_name = collapseEventBuffer)]
    pub fn event_buffer(&self) -> JsValue {
        self.events.as_ref().map_or(JsValue::NULL, |e| buffer(&e.0))
    }
    #[wasm_bindgen(getter, js_name = collapseEventOffset)]
    pub fn event_offset(&self) -> u32 {
        self.events.as_ref().map_or(0, |e| e.1)
    }
    #[wasm_bindgen(getter, js_name = collapseEventBytes)]
    pub fn event_bytes(&self) -> u32 {
        self.events.as_ref().map_or(0, |e| e.2)
    }
}
