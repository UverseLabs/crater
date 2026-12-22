//! Readback and resident fits with the same inputs and JS result shapes as SiteMesh.
use crate::gpu_queries::{WasmGpuMeshQuery, WasmGpuQueryDevice};
use crate::site_ops::{set, similarity_options, similarity_reply};
use crate::{js_error, point_positions};
use crater::Mat4;
use crater::gpu_asset::GpuMeshDevice;
use crater::gpu_oriented_bounds::{GpuPreparedSolidBounds, GpuResidentSolidBounds};
use crater::gpu_registration::GpuRegistrationError;
use crater::oriented_bounds::{BoundsMethod, FacetFrameOptions, PreparedOrientedBounds};
use crater::registration::{PointToPlaneIcpOptions, RigidIcpOptions};
use js_sys::{Float32Array, Float64Array, Object};
use wasm_bindgen::prelude::*;

fn shown(error: impl std::fmt::Display) -> JsValue {
    js_error(error.to_string())
}

// A rejected scan is input-specific. Device failures must still invalidate the lane.
fn fit_error(error: GpuRegistrationError) -> JsValue {
    match error {
        GpuRegistrationError::Gpu(cause) => shown(cause),
        GpuRegistrationError::Registration(cause) => {
            js_error(format!("GPU preview unavailable: {cause}"))
        }
        GpuRegistrationError::Similarity(cause) => {
            js_error(format!("GPU preview unavailable: {cause}"))
        }
    }
}

/// Own the actual result buffer independently of the per-scan plan.
#[wasm_bindgen(js_name = GpuAlignmentResult)]
pub struct WasmGpuAlignmentResult(wgpu::Buffer);

#[wasm_bindgen(js_class = GpuAlignmentResult)]
impl WasmGpuAlignmentResult {
    #[wasm_bindgen(getter)]
    pub fn buffer(&self) -> Result<JsValue, JsValue> {
        self.0
            .as_webgpu()
            .map(|buffer| buffer.clone().into())
            .ok_or_else(|| js_error("resident alignment requires WebGPU"))
    }
}

fn pose(initial: Vec<f32>) -> Result<Mat4, JsValue> {
    let columns: [f32; 16] = initial
        .try_into()
        .map_err(|_| js_error("initial pose must have 16 floats"))?;
    Ok(Mat4::from_cols_array(&columns))
}

fn plane_options(initial: Vec<f32>, iterations: u32) -> Result<PointToPlaneIcpOptions, JsValue> {
    let mut options = PointToPlaneIcpOptions::default();
    options.rigid.initial_transform = pose(initial)?;
    options.rigid.maximum_iterations = iterations.max(1) as usize;
    Ok(options)
}

#[wasm_bindgen(js_class = GpuMeshQuery)]
impl WasmGpuMeshQuery {
    /// Keep the quaternion, translation and any fitted scale in the solver's
    /// own state buffer. The worker checks the error and iteration status
    /// separately before drawing from that buffer.
    #[wasm_bindgen(js_name = registrationResident)]
    pub async fn registration_resident(
        &self,
        kind: String,
        points: Vec<f32>,
        initial: Vec<f32>,
        iterations: u32,
    ) -> Result<WasmGpuAlignmentResult, JsValue> {
        let source = point_positions(points, "GPU ICP source")?;
        let query = self.prepared();
        macro_rules! solve {
            ($prepare:expr) => {{
                let mut plan = $prepare.map_err(fit_error)?;
                let mut run = plan.submit_resident().map_err(fit_error)?;
                run.wait().await.map_err(fit_error)?;
                Ok(WasmGpuAlignmentResult(run.state_buffer().clone()))
            }};
        }
        match kind.as_str() {
            "icp" => {
                let options = RigidIcpOptions {
                    initial_transform: pose(initial)?,
                    maximum_iterations: iterations.max(1) as usize,
                    ..RigidIcpOptions::default()
                };
                solve!(query.prepare_rigid_icp(&source, options))
            }
            "icpPlane" => {
                let options = plane_options(initial, iterations)?;
                solve!(query.prepare_point_to_plane_icp(None, &source, options))
            }
            "similarityIcp" => {
                let options = similarity_options(initial, iterations)?;
                solve!(query.prepare_similarity_icp(&source, options))
            }
            _ => Err(js_error("unknown registration method")),
        }
    }

    /// Return the final column-major pose followed by the iteration count.
    #[wasm_bindgen(js_name = icpPlane)]
    pub async fn icp_plane(
        &self,
        points: Vec<f32>,
        initial: Vec<f32>,
        iterations: u32,
    ) -> Result<Float32Array, JsValue> {
        let options = plane_options(initial, iterations)?;
        let source = point_positions(points, "point-to-plane scan")?;
        // As in SiteMesh, the target has only positions and indices.
        let mut plan = self
            .prepared()
            .prepare_point_to_plane_icp(None, &source, options)
            .map_err(fit_error)?;
        let fit = plan.run().await.map_err(fit_error)?;
        let mut out = fit.transform.to_cols_array().to_vec();
        out.push(fit.iterations.len() as f32);
        Ok(Float32Array::from(out.as_slice()))
    }

    /// Return the final column-major pose, iteration count and uniform scale.
    #[wasm_bindgen(js_name = similarityIcp)]
    pub async fn similarity_icp(
        &self,
        points: Vec<f32>,
        initial: Vec<f32>,
        iterations: u32,
    ) -> Result<Float32Array, JsValue> {
        let source = point_positions(points, "similarity scan")?;
        let options = similarity_options(initial, iterations)?;
        let mut plan = self
            .prepared()
            .prepare_similarity_icp(&source, options)
            .map_err(fit_error)?;
        let fit = plan.run().await.map_err(fit_error)?;
        Ok(similarity_reply(
            fit.transform,
            fit.report.iterations.len(),
            fit.report.final_scale,
        ))
    }
}

/// One worker-local pipeline cache. Each call uploads the current pose.
#[wasm_bindgen(js_name = GpuPreviewBounds)]
pub struct WasmGpuPreviewBounds {
    device: GpuMeshDevice,
    previous: Option<GpuPreparedSolidBounds>,
}

#[wasm_bindgen(js_class = GpuQueryDevice)]
impl WasmGpuQueryDevice {
    #[wasm_bindgen(js_name = preparePreviewBounds)]
    pub fn prepare_preview_bounds(&self) -> WasmGpuPreviewBounds {
        WasmGpuPreviewBounds {
            device: self.device().clone(),
            previous: None,
        }
    }
}

impl WasmGpuPreviewBounds {
    async fn submit_bounds(
        &mut self,
        positions: Vec<f32>,
        method: u32,
    ) -> Result<Option<GpuResidentSolidBounds>, JsValue> {
        let method = match method {
            0 => BoundsMethod::AxisAligned,
            2 => BoundsMethod::HullFacetFrames(FacetFrameOptions::default()),
            _ => return Err(js_error("expected axis-aligned or hull facet frames")),
        };
        if !positions.len().is_multiple_of(3) {
            return Err(js_error("bounds positions must be triples"));
        }
        let points: Vec<[f32; 3]> = positions.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect();
        let points = PreparedOrientedBounds::from_points(&points).map_err(shown)?;
        let next = match &self.previous {
            Some(previous) => previous.prepare_another(&points, method).await,
            None => points.prepare_solid_bounds_gpu(method, &self.device).await,
        }
        .map_err(shown)?;
        let Some(plan) = next else {
            return Ok(None);
        };
        let pending = plan.submit().map_err(shown)?;
        self.previous = Some(plan);
        Ok(Some(pending))
    }
}

#[wasm_bindgen(js_class = GpuPreviewBounds)]
impl WasmGpuPreviewBounds {
    /// Keep the complete 80-word geometric report on the GPU.
    #[wasm_bindgen(js_name = orientedBoundsResident)]
    pub async fn oriented_bounds_resident(
        &mut self,
        positions: Vec<f32>,
        method: u32,
    ) -> Result<Option<WasmGpuAlignmentResult>, JsValue> {
        let Some(pending) = self.submit_bounds(positions, method).await? else {
            return Ok(None);
        };
        pending.wait().await.map_err(shown)?;
        Ok(Some(WasmGpuAlignmentResult(pending.buffer().clone())))
    }

    /// Solve and download the complete box. Null means the input is not solid.
    #[wasm_bindgen(js_name = orientedBounds)]
    pub async fn oriented_bounds(
        &mut self,
        positions: Vec<f32>,
        method: u32,
    ) -> Result<JsValue, JsValue> {
        let Some(pending) = self.submit_bounds(positions, method).await? else {
            return Ok(JsValue::NULL);
        };
        let b = pending.read().await.map_err(shown)?;
        let axes: Vec<f64> = b.axes.iter().flatten().copied().collect();
        let object = Object::new();
        set(&object, "center", &Float64Array::from(b.center.as_slice()))?;
        set(&object, "axes", &Float64Array::from(axes.as_slice()))?;
        set(
            &object,
            "halfExtents",
            &Float64Array::from(b.half_extents.as_slice()),
        )?;
        set(&object, "volume", &b.volume.into())?;
        Ok(object.into())
    }
}
