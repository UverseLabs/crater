//! Compact, CPU-compatible input tables for the WebGPU construction viewer.
use crater::generators::gpu_preview;
use wasm_bindgen::prelude::*;

#[wasm_bindgen(js_name = siteConstructionFactors)]
pub fn site_construction_factors(
    call: &str,
    dimensions: Vec<f32>,
    input: Vec<f32>,
    caps: bool,
) -> Result<Vec<u32>, JsValue> {
    gpu_preview::parameters(call, &dimensions, &input, caps).map_err(|e| crate::js_error(e.to_string()))
}
