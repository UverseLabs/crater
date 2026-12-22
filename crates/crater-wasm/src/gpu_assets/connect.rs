//! The label map and the size of each region stay on the asset's device.
//! Only the component count crosses the completion fence.
use super::{borrow, gpu_error, js_error, ComponentConnectivity, WasmGpuMeshAsset};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::future_to_promise;

fn handle(buffer: &wgpu::Buffer) -> Result<JsValue, JsValue> {
    buffer
        .as_webgpu()
        .map(|b| b.clone().into())
        .ok_or_else(|| js_error("WebGPU component buffer unavailable"))
}

#[wasm_bindgen(js_class = GpuMeshAsset)]
impl WasmGpuMeshAsset {
    /// Edge-connected labels in the input triangle order. The preview owns
    /// this asset until the view closes or a cut changes the topology.
    #[wasm_bindgen(js_name = previewComponents)]
    pub fn preview_components(&self) -> js_sys::Promise {
        let state = self.state.clone();
        let device = self.device.clone();
        future_to_promise(async move {
            let mut state = borrow(&state)?;
            let state = &mut *state;
            let plan = &mut state.components[0];
            if plan.is_none() {
                *plan = Some(
                    device
                        .prepare_components(&state.asset, ComponentConnectivity::Edge)
                        .map_err(gpu_error)?,
                );
            }
            let mut labels = plan
                .as_mut()
                .expect("prepared above")
                .analyze_resident()
                .map_err(gpu_error)?;
            let count = labels.wait_retain().await.map_err(gpu_error)?;
            let result = js_sys::Array::new();
            result.push(&handle(state.asset.position_buffer())?);
            result.push(&handle(state.asset.triangle_buffer())?);
            result.push(&handle(labels.labels_buffer())?);
            result.push(&handle(labels.sizes_buffer())?);
            result.push(&JsValue::from(count));
            Ok(result.into())
        })
    }
}
