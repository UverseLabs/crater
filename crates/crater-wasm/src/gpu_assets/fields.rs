//! Read-only render handles for a field on a single preview's asset.
//! A subsequent update or solve may overwrite these buffers. The preview
//! serializes the draw commands before beginning its next solve.
use super::{borrow, gpu_error, js_error, WasmGpuMeshAsset};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::future_to_promise;

fn handle(buffer: &wgpu::Buffer) -> Result<JsValue, JsValue> {
    buffer
        .as_webgpu()
        .map(|b| b.clone().into())
        .ok_or_else(|| js_error("WebGPU field buffer unavailable"))
}

#[wasm_bindgen(js_class = GpuMeshAsset)]
impl WasmGpuMeshAsset {
    /// Complete a normal or angle-defect pass, retaining the data on the
    /// device for the foreground vectors and occluding triangle pass.
    #[wasm_bindgen(js_name = previewField)]
    pub fn preview_field(&self, kind: String) -> js_sys::Promise {
        let state = self.state.clone();
        let device = self.device.clone();
        future_to_promise(async move {
            let mut state = borrow(&state)?;
            let state = &mut *state;
            let asset = &mut state.asset;
            let result = match kind.as_str() {
                "face" => {
                    let mut field = asset.compute_face_normals_resident().map_err(gpu_error)?;
                    field.wait_retain().await.map_err(gpu_error)?;
                    handle(field.buffer())?
                }
                "defects" => {
                    if state.angle_defects.is_none() {
                        state.angle_defects =
                            Some(device.prepare_angle_defects(asset).map_err(gpu_error)?);
                    }
                    let mut field = state
                        .angle_defects
                        .as_mut()
                        .expect("prepared above")
                        .compute_resident()
                        .map_err(gpu_error)?;
                    field.wait_retain().await.map_err(gpu_error)?;
                    handle(field.buffer())?
                }
                "area" | "uniform" | "angle" => {
                    let mut field = match kind.as_str() {
                        "area" => asset.compute_vertex_normals_resident(),
                        "uniform" => asset.compute_uniform_vertex_normals_resident(),
                        _ => asset.compute_angle_weighted_vertex_normals_resident(),
                    }
                    .map_err(gpu_error)?;
                    field.wait_retain().await.map_err(gpu_error)?;
                    handle(field.buffer())?
                }
                _ => return Err(js_error("unknown preview field")),
            };
            let buffers = js_sys::Array::new();
            buffers.push(&handle(asset.position_buffer())?);
            buffers.push(&handle(asset.triangle_buffer())?);
            buffers.push(&result);
            buffers.push(&handle(asset.vertex_incident_offset_buffer())?);
            buffers.push(&handle(asset.vertex_incident_triangle_buffer())?);
            Ok(buffers.into())
        })
    }
}
