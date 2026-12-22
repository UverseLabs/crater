//! Exact GPU extraction of the live gyroid, using the CPU preview's sampler.
use super::{err, gyroid_grid, gyroid_samples, mesh_object};
use crate::gpu_queries::WasmGpuQueryDevice;
use crater::gpu_level_set::{GpuLevelSetKernels, GpuPreparedLevelSet};
use crater::level_set::{LevelSetOptions, PreparedLevelSet};
use wasm_bindgen::prelude::*;

#[wasm_bindgen(js_class = GpuQueryDevice)]
impl WasmGpuQueryDevice {
    /// Reuse the extraction pipelines as the thickness and phase change.
    #[wasm_bindgen(js_name = gyroidExtractor)]
    pub fn gyroid_extractor(&self) -> Result<WasmGyroidExtractor, JsValue> {
        self.device().level_set_kernels().map(WasmGyroidExtractor).map_err(err)
    }
}

#[wasm_bindgen(js_name = GyroidExtractor)]
pub struct WasmGyroidExtractor(GpuLevelSetKernels);

impl WasmGyroidExtractor {
    fn prepare(
        &self, n: u32, thickness: f64, phase: f64, options: LevelSetOptions,
    ) -> Result<GpuPreparedLevelSet, JsValue> {
        let samples = PreparedLevelSet::from_batched_callback(
            gyroid_grid(n)?,
            options.batch_size,
            options.limits,
            gyroid_samples(thickness, phase),
        )
        .map_err(err)?;
        self.0.prepare(samples).map_err(err)
    }
}

#[wasm_bindgen(js_class = GyroidExtractor)]
impl WasmGyroidExtractor {
    /// Sample the field in f64, extract on WebGPU and download the indexed surface.
    pub async fn extract(&self, n: u32, thickness: f64, phase: f64) -> Result<JsValue, JsValue> {
        let options = LevelSetOptions::default();
        let mut field = self.prepare(n, thickness, phase, options)?;
        // The grouped host-emission API can select a CPU solver for small grids.
        let output = field.extract_resident(options).map_err(err)?;
        let level = output.download().await.map_err(err)?;
        mesh_object(&level.mesh)
    }

    /// Read the counters after any growth reruns. Mesh data stays on the device.
    #[wasm_bindgen(js_name = extractResident)]
    pub async fn extract_resident(
        &self, n: u32, thickness: f64, phase: f64,
    ) -> Result<WasmGyroidSurface, JsValue> {
        let options = LevelSetOptions::default();
        let mut field = self.prepare(n, thickness, phase, options)?;
        let mut output = field.extract_resident(options).map_err(err)?;
        let counts = output.wait_retain().await.map_err(err)?;
        // This field is never reused. Keep just the two final buffer handles
        // alive across redraws, without copying or retaining the grid workspace.
        Ok(WasmGyroidSurface {
            positions: output.vertex_buffer().clone(),
            indices: output.triangle_buffer().clone(),
            vertices: counts.output_vertices,
            triangles: counts.output_triangles,
        })
    }
}

/// Packed f32 xyz and u32 index triples on the extractor's WebGPU device.
#[wasm_bindgen(js_name = GyroidSurface)]
pub struct WasmGyroidSurface {
    positions: wgpu::Buffer,
    indices: wgpu::Buffer,
    vertices: usize,
    triangles: usize,
}

#[wasm_bindgen(js_class = GyroidSurface)]
impl WasmGyroidSurface {
    #[wasm_bindgen(getter, js_name = positionBuffer)]
    pub fn position_buffer(&self) -> Result<JsValue, JsValue> {
        self.positions.as_webgpu().map(|b| b.clone().into())
            .ok_or_else(|| err("Gyroid display requires WebGPU"))
    }

    #[wasm_bindgen(getter, js_name = indexBuffer)]
    pub fn index_buffer(&self) -> Result<JsValue, JsValue> {
        self.indices.as_webgpu().map(|b| b.clone().into())
            .ok_or_else(|| err("Gyroid display requires WebGPU"))
    }

    #[wasm_bindgen(getter, js_name = vertexCount)]
    pub fn vertex_count(&self) -> usize { self.vertices }

    #[wasm_bindgen(getter, js_name = triangleCount)]
    pub fn triangle_count(&self) -> usize { self.triangles }
}
