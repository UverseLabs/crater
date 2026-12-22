//! Browser geometry previews over Crater's prepared GPU operations.
use super::{WasmGpuQueryDevice, flatten, gpu_error, js_error, mesh_from_flat_buffers};
use crater::curvature::CurvatureOptions;
use crater::gpu_asset::GpuMeshDevice;
use crater::gpu_curvature_field::GpuPreparedCurvature;
use crater::gpu_mesh_ops::GpuMeshCopyEngine;
use crater::gpu_sampling::GpuPreparedSurfaceSampler;
use crater::sampling::{
    PreparedSurfaceSampler, SurfaceSamplerPreparationOptions, SurfaceSamplingOptions,
};
use crater::{Mesh, MeshOpsLimits, MeshSubdivisionOptions, SubdivisionScheme};
use js_sys::Float32Array;
use wasm_bindgen::prelude::*;

#[wasm_bindgen(js_class = GpuQueryDevice)]
impl WasmGpuQueryDevice {
    /// Prepares the default area distribution and uploads it for repeated sampling.
    #[wasm_bindgen(js_name = prepareSurfaceSampler)]
    pub fn prepare_surface_sampler(
        &self,
        positions: Vec<f32>,
        indices: Vec<u32>,
    ) -> Result<WasmGpuSurfaceSampler, JsValue> {
        let mesh = mesh_from_flat_buffers(positions, indices, "surface sampling")?;
        let cpu = PreparedSurfaceSampler::new(&mesh, SurfaceSamplerPreparationOptions::default())
            .map_err(gpu_error)?;
        self.device()
            .prepare_surface_sampler(cpu)
            .map(WasmGpuSurfaceSampler)
            .map_err(gpu_error)
    }

    /// Prepares the fixed indexed topology for changing vertex positions.
    #[wasm_bindgen(js_name = prepareCurvature)]
    pub fn prepare_curvature(
        &self,
        positions: Vec<f32>,
        indices: Vec<u32>,
    ) -> Result<WasmGpuCurvature, JsValue> {
        let mesh = mesh_from_flat_buffers(positions, indices, "curvature")?;
        self.device()
            .prepare_curvature(&mesh, CurvatureOptions::default())
            .map(WasmGpuCurvature)
            .map_err(gpu_error)
    }

    /// Opt into compensated signed curvature for the animated browser preview.
    #[wasm_bindgen(js_name = preparePreviewCurvature)]
    pub fn prepare_preview_curvature(
        &self,
        positions: Vec<f32>,
        indices: Vec<u32>,
    ) -> Result<WasmGpuCurvature, JsValue> {
        let mesh = mesh_from_flat_buffers(positions, indices, "curvature")?;
        self.device()
            .prepare_preview_curvature(&mesh, CurvatureOptions::default())
            .map(WasmGpuCurvature)
            .map_err(gpu_error)
    }

    /// Creates the reusable device pipelines for both subdivision schemes.
    #[wasm_bindgen(js_name = subdivisionEngine)]
    pub async fn subdivision_engine(&self) -> Result<WasmGpuSubdivision, JsValue> {
        let device = self.device().clone();
        let engine = GpuMeshCopyEngine::new(device.clone())
            .await
            .map_err(gpu_error)?;
        Ok(WasmGpuSubdivision { device, engine })
    }
}

#[wasm_bindgen(js_name = GpuSurfaceSampler)]
pub struct WasmGpuSurfaceSampler(GpuPreparedSurfaceSampler);

fn sampling_options(count: u32, seed: f64) -> SurfaceSamplingOptions {
    SurfaceSamplingOptions {
        count: count as usize,
        seed: seed as u64,
        ..SurfaceSamplingOptions::default()
    }
}

fn handle(buffer: &wgpu::Buffer) -> Result<JsValue, JsValue> {
    buffer
        .as_webgpu()
        .map(|b| b.clone().into())
        .ok_or_else(|| js_error("WebGPU geometry buffer unavailable"))
}

#[wasm_bindgen(js_class = GpuSurfaceSampler)]
impl WasmGpuSurfaceSampler {
    /// Packed XYZ, in the CPU sampler's proposal order, copied from the resident channel.
    pub async fn sample(&mut self, count: u32, seed: f64) -> Result<Float32Array, JsValue> {
        let mut points = Vec::new();
        self.0
            .sample_resident(sampling_options(count, seed))
            .map_err(gpu_error)?
            .download_positions_into(&mut points)
            .await
            .map_err(gpu_error)?;
        Ok(flatten(&points))
    }

    /// One packed XYZ channel for a nonempty, single-chunk request.
    /// Borrowed until the next sample call or the sampler is freed.
    #[wasm_bindgen(js_name = sampleResident)]
    pub async fn sample_resident(&mut self, count: u32, seed: f64) -> Result<JsValue, JsValue> {
        let mut samples = self
            .0
            .sample_resident(sampling_options(count, seed))
            .map_err(gpu_error)?;
        samples.wait_retain().await.map_err(gpu_error)?;
        let chunk = samples
            .chunk(0)
            .filter(|c| c.first == 0 && c.len == count as usize)
            .ok_or_else(|| js_error("Sampling preview requires one complete chunk"))?;
        handle(chunk.positions)
    }
}

#[wasm_bindgen(js_name = GpuCurvature)]
pub struct WasmGpuCurvature(GpuPreparedCurvature);

impl WasmGpuCurvature {
    fn update(&mut self, positions: &[f32]) -> Result<(), JsValue> {
        if !positions.len().is_multiple_of(3) || !positions.iter().all(|x| x.is_finite()) {
            return Err(js_error("Curvature requires finite xyz positions"));
        }
        self.0
            .update_positions(bytemuck::cast_slice(positions))
            .map_err(gpu_error)
    }
}

#[wasm_bindgen(js_class = GpuCurvature)]
impl WasmGpuCurvature {
    /// Signed mean curvature in source order. Undefined values remain NaN.
    #[wasm_bindgen(js_name = signedMean)]
    pub async fn signed_mean(&mut self, positions: Vec<f32>) -> Result<Float32Array, JsValue> {
        self.update(&positions)?;
        let scalars = self
            .0
            .analyze_resident()
            .map_err(gpu_error)?
            .download_mean_gaussian()
            .await
            .map_err(gpu_error)?;
        let mean: Vec<f32> = scalars.into_iter().map(|[signed, _]| signed).collect();
        Ok(Float32Array::from(mean.as_slice()))
    }

    /// Crater's complete 16-word field, borrowed until the next call or free.
    /// Signed mean is word 8 when bit 4 of word 13 is set.
    #[wasm_bindgen(js_name = signedMeanResident)]
    pub async fn signed_mean_resident(&mut self, positions: Vec<f32>) -> Result<JsValue, JsValue> {
        self.update(&positions)?;
        let field = self.0.analyze_resident().map_err(gpu_error)?;
        let buffer = handle(field.buffer())?;
        field.wait().await.map_err(gpu_error)?;
        Ok(buffer)
    }
}

#[wasm_bindgen(js_name = GpuSubdivision)]
pub struct WasmGpuSubdivision {
    device: GpuMeshDevice,
    engine: GpuMeshCopyEngine,
}

#[wasm_bindgen(js_class = GpuSubdivision)]
impl WasmGpuSubdivision {
    /// One to four Loop or midpoint refinements. Each intermediate mesh is
    /// downloaded to construct the next plan. The final mesh stays on-device.
    pub async fn subdivide(
        &self,
        positions: Vec<f32>,
        indices: Vec<u32>,
        levels: u32,
        loop_scheme: bool,
    ) -> Result<WasmResidentSubdivision, JsValue> {
        if !(1..=4).contains(&levels) {
            return Err(js_error("GPU subdivision requires one to four levels"));
        }
        let mut mesh = mesh_from_flat_buffers(positions, indices, "subdivision cage")?;
        let options = MeshSubdivisionOptions {
            scheme: if loop_scheme {
                SubdivisionScheme::Loop
            } else {
                SubdivisionScheme::Midpoint
            },
            ..MeshSubdivisionOptions::default()
        };
        let prepare = |input: &Mesh| {
            // Loop stencils depend on geometric degeneracy. Always use the
            // current cage and each actual preceding result.
            let asset = self.device.prepare_mesh(input).map_err(gpu_error)?;
            self.engine
                .prepare_subdivision(&asset, options, MeshOpsLimits::default())
                .map_err(gpu_error)
        };
        for _ in 1..levels {
            let mut plan = prepare(&mesh)?;
            let refined = plan.subdivide_resident().map_err(gpu_error)?;
            mesh = refined.download().await.map_err(gpu_error)?.mesh;
        }
        let mut plan = prepare(&mesh)?;
        let mut refined = plan.subdivide_resident().map_err(gpu_error)?;
        refined.wait_retain().await.map_err(gpu_error)?;
        Ok(WasmResidentSubdivision {
            vertices: refined.vertex_count() as u32,
            triangles: refined.triangle_count() as u32,
            positions: refined.position_buffer().clone(),
            indices: refined.index_buffer().clone(),
        })
    }
}

/// The completed mesh owns the two WebGPU buffers on the originating device.
#[wasm_bindgen(js_name = GpuResidentSubdivision)]
pub struct WasmResidentSubdivision {
    vertices: u32,
    triangles: u32,
    positions: wgpu::Buffer,
    indices: wgpu::Buffer,
}

#[wasm_bindgen(js_class = GpuResidentSubdivision)]
impl WasmResidentSubdivision {
    #[wasm_bindgen(getter, js_name = vertexCount)]
    pub fn vertex_count(&self) -> u32 {
        self.vertices
    }

    #[wasm_bindgen(getter, js_name = triangleCount)]
    pub fn triangle_count(&self) -> u32 {
        self.triangles
    }

    /// One vec4 per vertex. The fourth component is padding.
    #[wasm_bindgen(getter, js_name = positionBuffer)]
    pub fn position_buffer(&self) -> Result<JsValue, JsValue> {
        handle(&self.positions)
    }

    /// Three consecutive u32 vertex indices per triangle.
    #[wasm_bindgen(getter, js_name = indexBuffer)]
    pub fn index_buffer(&self) -> Result<JsValue, JsValue> {
        handle(&self.indices)
    }
}
