//! WebGPU-resident mesh assets for the browser: normals, area and volume,
//! connected components, angle defects and uniform smoothing on the GPU, from one upload of
//! the mesh. Each call runs in one submission and downloads one compact
//! result (in browsers every readback costs about 2 ms of `mapAsync`
//! latency, so batching work per call matters more than kernel time).
// A call holds its `RefCell` borrow across the GPU wait on purpose: the
// buffers are in use until the download completes, and a second call
// started meanwhile fails at `try_borrow_mut` instead of racing.
#![allow(clippy::await_holding_refcell_ref)]
#[cfg(target_arch = "wasm32")]
mod fields;
#[cfg(target_arch = "wasm32")]
mod connect;
#[cfg(target_arch = "wasm32")]
mod split_meshes;
#[cfg(target_arch = "wasm32")]
mod contact_offset;
#[cfg(target_arch = "wasm32")]
mod processing;
use std::cell::RefCell;
use std::rc::Rc;

use crater::gpu_asset::{GpuMeshAsset, GpuMeshDevice};
use crater::gpu_components::GpuPreparedComponents;
use crater::gpu_curvature::GpuPreparedAngleDefects;
use crater::gpu_measure::GpuPreparedMeasurement;
use crater::gpu_smoothing::GpuPreparedUniformSmoothing;
use crater::{ComponentConnectivity, VertexNormalWeighting};
use js_sys::{Float32Array, Object, Reflect, Uint32Array};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::future_to_promise;

use super::{js_error, mesh_from_flat_buffers};
use crate::gpu_queries::WasmGpuQueryDevice;

fn gpu_error(error: impl std::fmt::Display) -> JsValue {
    js_error(error.to_string())
}

fn flatten(values: &[[f32; 3]]) -> Float32Array {
    Float32Array::from(bytemuck::cast_slice::<[f32; 3], f32>(values))
}

struct AssetState {
    asset: GpuMeshAsset,
    measurement: Option<GpuPreparedMeasurement>,
    components: [Option<GpuPreparedComponents>; 2],
    angle_defects: Option<GpuPreparedAngleDefects>,
}

#[wasm_bindgen(js_class = GpuQueryDevice)]
impl WasmGpuQueryDevice {
    /// Uploads an indexed triangle soup (xyz positions, three indices per
    /// triangle) with its incidence, for the `GpuMeshAsset` operations.
    #[wasm_bindgen(js_name = prepareAsset)]
    pub fn prepare_asset(
        &self,
        positions: Vec<f32>,
        indices: Vec<u32>,
    ) -> Result<WasmGpuMeshAsset, JsValue> {
        let mesh = mesh_from_flat_buffers(positions, indices, "GPU mesh asset")?;
        let asset = self.device().prepare_mesh(&mesh).map_err(gpu_error)?;
        Ok(WasmGpuMeshAsset {
            device: self.device().clone(),
            state: Rc::new(RefCell::new(AssetState {
                asset,
                measurement: None,
                components: [None, None],
                angle_defects: None,
            })),
        })
    }

    /// Prepares uniform Laplacian smoothing (lambda 0.5, every vertex free)
    /// of an indexed mesh; `run(passes)` always starts from these positions.
    /// Resolves to a `GpuSmoothing`.
    #[wasm_bindgen(js_name = prepareSmoothing)]
    pub fn prepare_smoothing(
        &self,
        positions: Vec<f32>,
        indices: Vec<u32>,
    ) -> Result<js_sys::Promise, JsValue> {
        let mesh = mesh_from_flat_buffers(positions, indices, "GPU smoothing")?;
        let device = self.device().clone();
        Ok(future_to_promise(async move {
            let smoothing = device
                .prepare_uniform_smoothing(&mesh)
                .await
                .map_err(gpu_error)?;
            Ok(WasmGpuSmoothing(Rc::new(RefCell::new(smoothing))).into())
        }))
    }
}

/// GPU-resident mesh with its incidence.
#[wasm_bindgen(js_name = GpuMeshAsset)]
pub struct WasmGpuMeshAsset {
    device: GpuMeshDevice,
    state: Rc<RefCell<AssetState>>,
}

fn borrow(state: &Rc<RefCell<AssetState>>) -> Result<std::cell::RefMut<'_, AssetState>, JsValue> {
    state
        .try_borrow_mut()
        .map_err(|_| js_error("the GPU mesh asset is busy with another call"))
}

#[wasm_bindgen(js_class = GpuMeshAsset)]
impl WasmGpuMeshAsset {
    /// Replaces every position (packed xyz); later calls see the new shape.
    #[wasm_bindgen(js_name = updatePositions)]
    pub fn update_positions(&self, positions: Vec<f32>) -> Result<(), JsValue> {
        if !positions.len().is_multiple_of(3) {
            return Err(js_error("positions must be packed xyz"));
        }
        let mut state = borrow(&self.state)?;
        state
            .asset
            .update_positions(0, bytemuck::cast_slice(&positions))
            .map_err(gpu_error)
    }

    /// Resolves to packed xyz unit face normals.
    #[wasm_bindgen(js_name = faceNormals)]
    pub fn face_normals(&self) -> js_sys::Promise {
        let state = self.state.clone();
        future_to_promise(async move {
            let mut state = borrow(&state)?;
            let normals = state
                .asset
                .compute_face_normals_resident()
                .map_err(gpu_error)?
                .download()
                .await
                .map_err(gpu_error)?;
            Ok(flatten(&normals).into())
        })
    }

    /// Resolves to packed xyz vertex normals; `weighting` is "area"
    /// (default), "uniform" or "angle".
    #[wasm_bindgen(js_name = vertexNormals)]
    pub fn vertex_normals(&self, weighting: Option<String>) -> Result<js_sys::Promise, JsValue> {
        let weighting = match weighting.as_deref().unwrap_or("area") {
            "area" => VertexNormalWeighting::Area,
            "uniform" => VertexNormalWeighting::Uniform,
            "angle" => VertexNormalWeighting::Angle,
            _ => return Err(js_error("weighting must be area, uniform or angle")),
        };
        let state = self.state.clone();
        Ok(future_to_promise(async move {
            let mut state = borrow(&state)?;
            let asset = &mut state.asset;
            let resident = match weighting {
                VertexNormalWeighting::Area => asset.compute_vertex_normals_resident(),
                VertexNormalWeighting::Uniform => asset.compute_uniform_vertex_normals_resident(),
                VertexNormalWeighting::Angle => {
                    asset.compute_angle_weighted_vertex_normals_resident()
                }
            }
            .map_err(gpu_error)?;
            let normals = resident.download().await.map_err(gpu_error)?;
            Ok(flatten(&normals).into())
        }))
    }

    /// Submit an area/volume reduction without copying the result. The
    /// preview owns this asset until the queued render pass is submitted.
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(js_name = previewMeasurement)]
    pub fn preview_measurement(&self) -> Result<JsValue, JsValue> {
        let mut state = borrow(&self.state)?;
        let state = &mut *state;
        if state.measurement.is_none() {
            state.measurement = Some(self.device.prepare_measurement(&state.asset).map_err(gpu_error)?);
        }
        state.measurement.as_ref().expect("prepared above")
            .submit_preview().map_err(gpu_error)?
            .as_webgpu().map(|b| b.clone().into())
            .ok_or_else(|| js_error("WebGPU measurement buffer unavailable"))
    }

    /// Resolves to `{ surfaceArea, signedVolume }` (f32 class, compensated
    /// final sum).
    pub fn measure(&self) -> js_sys::Promise {
        let state = self.state.clone();
        let device = self.device.clone();
        future_to_promise(async move {
            let mut state = borrow(&state)?;
            let state = &mut *state;
            if state.measurement.is_none() {
                state.measurement = Some(
                    device
                        .prepare_measurement(&state.asset)
                        .map_err(gpu_error)?,
                );
            }
            let measurement = state.measurement.as_mut().expect("prepared above");
            let result = measurement
                .measure_resident()
                .map_err(gpu_error)?
                .download()
                .await
                .map_err(gpu_error)?;
            let object = Object::new();
            Reflect::set(&object, &"surfaceArea".into(), &result.surface_area.into())?;
            Reflect::set(&object, &"signedVolume".into(), &result.signed_volume.into())?;
            Ok(object.into())
        })
    }

    /// Connected triangle components, labelled as `MeshComponents`: resolves
    /// to `{ labels: Uint32Array, sizes: Uint32Array }`. `vertex` selects
    /// vertex connectivity (default: shared edges).
    pub fn components(&self, vertex: Option<bool>) -> js_sys::Promise {
        let connectivity = if vertex.unwrap_or(false) {
            ComponentConnectivity::Vertex
        } else {
            ComponentConnectivity::Edge
        };
        let slot = usize::from(vertex.unwrap_or(false));
        let state = self.state.clone();
        let device = self.device.clone();
        future_to_promise(async move {
            let mut state = borrow(&state)?;
            let state = &mut *state;
            if state.components[slot].is_none() {
                state.components[slot] = Some(
                    device
                        .prepare_components(&state.asset, connectivity)
                        .map_err(gpu_error)?,
                );
            }
            let prepared = state.components[slot].as_mut().expect("prepared above");
            let labels = prepared
                .analyze_resident()
                .map_err(gpu_error)?
                .download()
                .await
                .map_err(gpu_error)?;
            let object = Object::new();
            Reflect::set(
                &object,
                &"labels".into(),
                &Uint32Array::from(labels.triangle_components.as_slice()),
            )?;
            Reflect::set(
                &object,
                &"sizes".into(),
                &Uint32Array::from(labels.component_sizes.as_slice()),
            )?;
            Ok(object.into())
        })
    }
}

#[wasm_bindgen(js_class = GpuMeshAsset)]
impl WasmGpuMeshAsset {
    /// Interior Gaussian angle defect per vertex (`2π − Σ` corner angles);
    /// meaningful for closed interior-manifold meshes. Resolves to a
    /// `Float32Array`.
    #[wasm_bindgen(js_name = angleDefects)]
    pub fn angle_defects(&self) -> js_sys::Promise {
        let state = self.state.clone();
        let device = self.device.clone();
        future_to_promise(async move {
            let mut state = borrow(&state)?;
            let state = &mut *state;
            if state.angle_defects.is_none() {
                state.angle_defects = Some(
                    device
                        .prepare_angle_defects(&state.asset)
                        .map_err(gpu_error)?,
                );
            }
            let defects = state
                .angle_defects
                .as_mut()
                .expect("prepared above")
                .compute_resident()
                .map_err(gpu_error)?
                .download()
                .await
                .map_err(gpu_error)?;
            Ok(Float32Array::from(defects.as_slice()).into())
        })
    }
}

/// Prepared GPU uniform smoothing (see `GpuQueryDevice.prepareSmoothing`).
#[wasm_bindgen(js_name = GpuSmoothing)]
pub struct WasmGpuSmoothing(Rc<RefCell<GpuPreparedUniformSmoothing>>);

#[wasm_bindgen(js_class = GpuSmoothing)]
impl WasmGpuSmoothing {
    /// The four-word source-order output stays borrowed until the next run.
    /// Consumers must draw it or copy it on the device before reusing the plan.
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(js_name = runResident)]
    pub fn run_resident(&self, passes: u32) -> js_sys::Promise {
        let smoothing = self.0.clone();
        future_to_promise(async move {
            let mut smoothing = smoothing
                .try_borrow_mut()
                .map_err(|_| js_error("the GPU smoothing is busy with another run"))?;
            let mut held = smoothing.smooth_resident(passes).map_err(gpu_error)?;
            held.wait_retain().await.map_err(gpu_error)?;
            held.buffer()
                .map_err(gpu_error)?
                .as_webgpu()
                .map(|buffer| buffer.clone().into())
                .ok_or_else(|| js_error("resident smoothing requires WebGPU"))
        })
    }

    /// Resolves to packed xyz positions after `passes` (0..=50) passes.
    pub fn run(&self, passes: u32) -> js_sys::Promise {
        let smoothing = self.0.clone();
        future_to_promise(async move {
            let mut smoothing = smoothing
                .try_borrow_mut()
                .map_err(|_| js_error("the GPU smoothing is busy with another run"))?;
            let positions = smoothing
                .smooth_resident(passes)
                .map_err(gpu_error)?
                .download()
                .await
                .map_err(gpu_error)?;
            Ok(flatten(&positions).into())
        })
    }
}

#[wasm_bindgen(js_class = GpuMeshAsset)]
impl WasmGpuMeshAsset {
    /// Prepares exact plane slicing of this asset on the GPU (see
    /// `GpuSlicer`). Later `updatePositions` calls are seen by the slicer.
    #[wasm_bindgen(js_name = prepareSlicer)]
    pub fn prepare_slicer(&self) -> Result<WasmGpuSlicer, JsValue> {
        let state = borrow(&self.state)?;
        let slicer = self.device.prepare_plane_slicer(&state.asset).map_err(gpu_error)?;
        Ok(WasmGpuSlicer {
            state: self.state.clone(),
            slicer: Rc::new(RefCell::new(slicer)),
        })
    }
}

/// Prepared GPU plane slicer of one `GpuMeshAsset`. Results are exactly the
/// CPU `MeshSlicer.slice` segments.
#[wasm_bindgen(js_name = GpuSlicer)]
pub struct WasmGpuSlicer {
    state: Rc<RefCell<AssetState>>,
    slicer: Rc<RefCell<crater::gpu_slice::GpuPreparedPlaneSlicer>>,
}

impl WasmGpuSlicer {
    fn run(&self, point: [f64; 3], normal: [f64; 3], download: bool) -> Result<js_sys::Promise, JsValue> {
        let plane = crate::slicing::plane(point, normal)?;
        let state = self.state.clone();
        let slicer = self.slicer.clone();
        Ok(future_to_promise(async move {
            let state = borrow(&state)?;
            let mut slicer = slicer
                .try_borrow_mut()
                .map_err(|_| js_error("the GPU slicer is busy with another slice"))?;
            let mut slice = slicer
                .slice_resident(&state.asset, plane, crater::SliceOptions::default())
                .map_err(gpu_error)?;
            if download {
                let result = slice.download().await.map_err(gpu_error)?;
                Ok(crate::slicing::segment_endpoints(&result).into())
            } else {
                let counts = slice.wait_retain().await.map_err(gpu_error)?;
                Ok(JsValue::from(counts.active_triangles))
            }
        }))
    }
}

#[wasm_bindgen(js_class = GpuSlicer)]
impl WasmGpuSlicer {
    /// GPU → CPU: slices by the plane through (px, py, pz) with normal
    /// (nx, ny, nz) and resolves to packed segment endpoints (six floats per
    /// segment), as `MeshSlicer.slice`.
    pub fn slice(&self, px: f64, py: f64, pz: f64, nx: f64, ny: f64, nz: f64) -> Result<js_sys::Promise, JsValue> {
        self.run([px, py, pz], [nx, ny, nz], true)
    }

    /// Constructs the complete exact closed contour in GPU storage. Returns null for
    /// uncertified inputs or other graph types. The returned buffer remains owned by
    /// the result and can be passed to subsequent WebGPU work on its device.
    #[wasm_bindgen(js_name = trySliceClosedResident)]
    pub fn try_slice_closed_resident(&self, px: f64, py: f64, pz: f64, nx: f64, ny: f64, nz: f64) -> Result<js_sys::Promise, JsValue> {
        let plane = crate::slicing::plane([px, py, pz], [nx, ny, nz])?;
        let state = self.state.clone();
        let slicer = self.slicer.clone();
        Ok(future_to_promise(async move {
            let state = borrow(&state)?;
            let mut slicer = slicer.try_borrow_mut()
                .map_err(|_| js_error("the GPU slicer is busy with another slice"))?;
            let contour = slicer.try_slice_closed_resident(&state.asset, plane, crater::SliceOptions::default())
                .await.map_err(gpu_error)?;
            Ok(match contour {
                Some(contour) => JsValue::from(WasmClosedPlaneContour { contour }),
                None => JsValue::NULL,
            })
        }))
    }

    /// GPU resident: classifies and compacts the crossing triangles on the
    /// GPU and keeps them there; resolves to the number of active triangles.
    #[wasm_bindgen(js_name = sliceResident)]
    pub fn slice_resident(&self, px: f64, py: f64, pz: f64, nx: f64, ny: f64, nz: f64) -> Result<js_sys::Promise, JsValue> {
        self.run([px, py, pz], [nx, ny, nz], false)
    }
}

/// Owned packed contour. Its record layout is documented on Rust's GpuClosedPlaneContour.
#[wasm_bindgen(js_name = ClosedPlaneContour)]
pub struct WasmClosedPlaneContour {
    contour: crater::gpu_slice::GpuClosedPlaneContour,
}

#[wasm_bindgen(js_class = ClosedPlaneContour)]
impl WasmClosedPlaneContour {
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(getter)]
    pub fn device(&self) -> Result<JsValue, JsValue> {
        self.contour.device().as_webgpu().map(|device| device.clone().into())
            .ok_or_else(|| js_error("closed contour requires the WebGPU backend"))
    }

    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(getter)]
    pub fn buffer(&self) -> Result<JsValue, JsValue> {
        self.contour.buffer().as_webgpu().map(|buffer| buffer.clone().into())
            .ok_or_else(|| js_error("closed contour requires the WebGPU backend"))
    }

    #[wasm_bindgen(getter, js_name = pointCount)]
    pub fn point_count(&self) -> u32 { self.contour.point_count() }

    #[wasm_bindgen(getter, js_name = polylineCount)]
    pub fn polyline_count(&self) -> u32 { self.contour.polyline_count() }
}
