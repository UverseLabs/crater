use crater::gpu_ply_export::{GpuPlyExporter, GpuResidentPly};
use js_sys::Uint8Array;
use wasm_bindgen::prelude::*;

use crate::{WasmMeshResource, gpu_queries::WasmGpuQueryDevice, js_error};

#[wasm_bindgen(js_class = GpuQueryDevice)]
impl WasmGpuQueryDevice {
    #[wasm_bindgen(js_name = plyExporter)]
    pub async fn ply_exporter(&self) -> Result<WasmPlyExporter, JsValue> {
        self.device().ply_exporter().await.map(WasmPlyExporter)
            .map_err(|error| js_error(error.to_string()))
    }
}

#[wasm_bindgen(js_name = GpuPlyExporter)]
pub struct WasmPlyExporter(GpuPlyExporter);

#[wasm_bindgen(js_class = GpuPlyExporter)]
impl WasmPlyExporter {
    /// Fully encode a MeshResource with positions and triangle indices.
    #[wasm_bindgen(js_name = tryExportPositionOnly)]
    pub async fn try_export_position_only(
        &self, mesh: &WasmMeshResource,
    ) -> Result<Option<WasmResidentPly>, JsValue> {
        self.0.try_export_position_only(&mesh.mesh, Default::default()).await
            .map(|file| file.map(WasmResidentPly)).map_err(|error| js_error(error.to_string()))
    }
}

#[wasm_bindgen(js_name = GpuResidentPly)]
pub struct WasmResidentPly(GpuResidentPly);

#[wasm_bindgen(js_class = GpuResidentPly)]
impl WasmResidentPly {
    #[wasm_bindgen(getter, js_name = byteLength)]
    pub fn byte_length(&self) -> u32 { self.0.byte_len() as u32 }

    #[wasm_bindgen(getter)]
    pub fn device(&self) -> Result<JsValue, JsValue> {
        self.0.device().as_webgpu().map(|device| device.clone().into())
            .ok_or_else(|| js_error("PLY export requires the WebGPU backend"))
    }

    #[wasm_bindgen(getter)]
    pub fn buffer(&self) -> Result<JsValue, JsValue> {
        self.0.buffer().as_webgpu().map(|buffer| buffer.clone().into())
            .ok_or_else(|| js_error("PLY export requires the WebGPU backend"))
    }

    pub async fn download(&self) -> Result<Uint8Array, JsValue> {
        let result = self.0.download().await.map_err(|error| js_error(error.to_string()))?;
        Ok(Uint8Array::from(result.bytes.as_slice()))
    }
}
