//! Keep completed point queries on their WebGPU device for direct display.
use super::{WasmGpuPointCloud, browser_query_points, gpu_error};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::future_to_promise;

#[wasm_bindgen(js_name = GpuCloudRows)]
pub struct WasmGpuCloudRows(wgpu::Buffer);

#[wasm_bindgen(js_class = GpuCloudRows)]
impl WasmGpuCloudRows {
    #[wasm_bindgen(getter)]
    pub fn buffer(&self) -> Result<JsValue, JsValue> {
        self.0
            .as_webgpu()
            .map(|buffer| buffer.clone().into())
            .ok_or_else(|| gpu_error("resident point queries require WebGPU"))
    }
}

#[wasm_bindgen(js_class = GpuPointCloud)]
impl WasmGpuPointCloud {
    /// For each query, k pairs of (sample index, squared f32 distance bits).
    #[wasm_bindgen(js_name = knnResident)]
    pub fn knn_resident(&self, packed: Vec<f32>, k: u32) -> Result<js_sys::Promise, JsValue> {
        let points = browser_query_points(packed, "GPU kNN batch")?;
        let mut batch = self.query.prepare_knn(&points, k as usize).map_err(gpu_error)?;
        Ok(future_to_promise(async move {
            let mut rows = batch.knn_resident().map_err(gpu_error)?;
            rows.wait_retain().await.map_err(gpu_error)?;
            Ok(WasmGpuCloudRows(rows.buffer().clone()).into())
        }))
    }

    /// One u32 per source sample. The completion fence does not read the counts.
    #[wasm_bindgen(js_name = radiusCountsResident)]
    pub fn radius_counts_resident(&self, radius: f64) -> Result<js_sys::Promise, JsValue> {
        let mut batch = self.query.prepare_radius_counts().map_err(gpu_error)?;
        Ok(future_to_promise(async move {
            let mut rows = batch.count_resident(radius).map_err(gpu_error)?;
            rows.wait_retain().await.map_err(gpu_error)?;
            Ok(WasmGpuCloudRows(rows.buffer().clone()).into())
        }))
    }
}

use super::{WasmGpuClosestBatch, WasmGpuRayBatch, borrow_batch};

#[wasm_bindgen(js_class = GpuClosestBatch)]
impl WasmGpuClosestBatch {
    /// Consume the batch and retain its completed xyzw projection buffer.
    /// The fourth word is the (possibly signed) squared distance.
    #[wasm_bindgen(js_name = intoResidentRows)]
    pub async fn into_resident_rows(self) -> Result<WasmGpuCloudRows, JsValue> {
        let mut batch = borrow_batch(&self.0)?;
        let mut rows = batch.project_resident().map_err(gpu_error)?;
        rows.wait_retain().await.map_err(gpu_error)?;
        Ok(WasmGpuCloudRows(rows.buffer().clone()))
    }
}

#[wasm_bindgen(js_class = GpuRayBatch)]
impl WasmGpuRayBatch {
    /// Consume the batch and retain first-hit xyz and distance (-1 on misses).
    #[wasm_bindgen(js_name = intoResidentRows)]
    pub async fn into_resident_rows(self) -> Result<WasmGpuCloudRows, JsValue> {
        let mut batch = borrow_batch(&self.0)?;
        let mut rows = batch.raycast_first_resident().map_err(gpu_error)?;
        rows.wait_retain().await.map_err(gpu_error)?;
        Ok(WasmGpuCloudRows(rows.buffer().clone()))
    }
}
