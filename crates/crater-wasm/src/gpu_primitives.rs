//! Browser bindings for an owned indexed UV sphere on the WebGPU device.
use crater::gpu_primitives::{GpuResidentSphere, GpuSphereGenerator};
use js_sys::{Float32Array, Object, Reflect, Uint32Array};
use wasm_bindgen::prelude::*;

use crate::{gpu_queries::WasmGpuQueryDevice, js_error};

#[wasm_bindgen(js_class = GpuQueryDevice)]
impl WasmGpuQueryDevice {
    #[wasm_bindgen(js_name = sphereGenerator)]
    pub async fn sphere_generator(&self) -> Result<WasmSphereGenerator, JsValue> {
        self.device().sphere_generator().await
            .map(WasmSphereGenerator)
            .map_err(|error| js_error(error.to_string()))
    }
}

#[wasm_bindgen(js_name = GpuSphereGenerator)]
pub struct WasmSphereGenerator(GpuSphereGenerator);

#[wasm_bindgen(js_class = GpuSphereGenerator)]
impl WasmSphereGenerator {
    #[wasm_bindgen(js_name = uvSphere)]
    pub async fn uv_sphere(&self, radius: f32, segments: u32, rings: u32) -> Result<WasmResidentSphere, JsValue> {
        self.0.uv_sphere(radius, segments, rings).await
            .map(WasmResidentSphere)
            .map_err(|error| js_error(error.to_string()))
    }
}

#[wasm_bindgen(js_name = GpuResidentSphere)]
pub struct WasmResidentSphere(GpuResidentSphere);

#[wasm_bindgen(js_class = GpuResidentSphere)]
impl WasmResidentSphere {
    #[wasm_bindgen(getter)]
    pub fn device(&self) -> Result<JsValue, JsValue> {
        self.0.device().as_webgpu().map(|device| device.clone().into())
            .ok_or_else(|| js_error("sphere requires the WebGPU backend"))
    }

    #[wasm_bindgen(getter, js_name = positionBuffer)]
    pub fn position_buffer(&self) -> Result<JsValue, JsValue> {
        self.0.position_buffer().as_webgpu().map(|buffer| buffer.clone().into())
            .ok_or_else(|| js_error("sphere requires the WebGPU backend"))
    }

    #[wasm_bindgen(getter, js_name = indexBuffer)]
    pub fn index_buffer(&self) -> Result<JsValue, JsValue> {
        self.0.index_buffer().as_webgpu().map(|buffer| buffer.clone().into())
            .ok_or_else(|| js_error("sphere requires the WebGPU backend"))
    }

    pub async fn download(&self) -> Result<JsValue, JsValue> {
        let mesh = self.0.download().await.map_err(|error| js_error(error.to_string()))?;
        let result = Object::new();
        let positions = Float32Array::from(mesh.vertices().as_flattened());
        let indices = Uint32Array::from(mesh.triangles().as_flattened());
        Reflect::set(&result, &"positions".into(), &positions)?;
        Reflect::set(&result, &"indices".into(), &indices)?;
        Ok(result.into())
    }
}
