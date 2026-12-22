//! Contact-bearing surface offsets for callers using a browser GPUDevice.
use super::{WasmGpuQueryDevice, gpu_error, js_error, mesh_from_flat_buffers};
use crater::gpu_offset::{GpuContactSurfaceOffset, GpuPreparedContactSurfaceOffset};
use crater::offset::{MeshOffsetOptions, OffsetIntersectionPolicy, PreparedMeshOffset};
use js_sys::{Promise, Uint32Array};
use std::{cell::RefCell, rc::Rc};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::future_to_promise;

fn budget(value: Option<f64>, default: usize, name: &str) -> Result<usize, JsValue> {
    match value {
        None => Ok(default),
        Some(v) if v.is_finite() && v.fract() == 0. && (1.0..=u32::MAX as f64).contains(&v) => {
            Ok(v as usize)
        }
        Some(_) => {
            Err(js_sys::RangeError::new(&format!("{name} must be a positive u32 integer")).into())
        }
    }
}

#[wasm_bindgen(js_class = GpuQueryDevice)]
impl WasmGpuQueryDevice {
    /// Prepares an exact GPU offset from source-ordered XYZ and triangle indices.
    /// Resolves to null for an unsupported source or device. Defaults to DiagnoseExact.
    #[wasm_bindgen(js_name=prepareContactSurfaceOffset)]
    pub fn prepare_contact_surface_offset(
        &self,
        positions: Vec<f32>,
        indices: Vec<u32>,
        reject_exact: Option<bool>,
        max_pair_tests: Option<f64>,
        max_contacts: Option<f64>,
    ) -> Result<Promise, JsValue> {
        let mut options = MeshOffsetOptions::default();
        if reject_exact == Some(true) {
            options.intersections = OffsetIntersectionPolicy::RejectExact;
        }
        options.limits.maximum_candidate_pair_tests = budget(
            max_pair_tests,
            options.limits.maximum_candidate_pair_tests,
            "maxPairTests",
        )?;
        options.limits.maximum_retained_potential_pairs = budget(
            max_contacts,
            options.limits.maximum_retained_potential_pairs,
            "maxContacts",
        )?;
        let mesh = mesh_from_flat_buffers(positions, indices, "GPU contact surface offset")?;
        let device = self.device().clone();
        Ok(future_to_promise(async move {
            let prep = PreparedMeshOffset::new(&mesh, options).map_err(gpu_error)?;
            Ok(
                match prep
                    .try_prepare_contact_surface_gpu(&device)
                    .await
                    .map_err(gpu_error)?
                {
                    Some(op) => WasmPreparedContactSurfaceOffset(Rc::new(RefCell::new(op))).into(),
                    None => JsValue::NULL,
                },
            )
        }))
    }
}

#[wasm_bindgen(js_name=PreparedContactSurfaceOffset)]
pub struct WasmPreparedContactSurfaceOffset(Rc<RefCell<GpuPreparedContactSurfaceOffset>>);

#[wasm_bindgen(js_class=PreparedContactSurfaceOffset)]
impl WasmPreparedContactSurfaceOffset {
    /// Resolves to the owned, completed GPU mesh and contact report, or null for an
    /// uncertified query. Invalid distance, confirmed policy/budget and device errors reject.
    #[wasm_bindgen(js_name=trySurface)]
    pub fn try_surface(&self, distance: f64) -> Promise {
        let prep = self.0.clone();
        future_to_promise(async move {
            let mut op = prep
                .try_borrow_mut()
                .map_err(|_| js_error("contact surface offset is already running"))?;
            Ok(match op.try_surface(distance).await.map_err(gpu_error)? {
                Some(v) => WasmContactSurfaceOffset(Rc::new(v)).into(),
                None => JsValue::NULL,
            })
        })
    }
}

#[wasm_bindgen(js_name=ResidentContactSurfaceOffset)]
pub struct WasmContactSurfaceOffset(Rc<GpuContactSurfaceOffset>);

#[wasm_bindgen(js_class=ResidentContactSurfaceOffset)]
impl WasmContactSurfaceOffset {
    /// Owning WebGPU device. Its queue can consume buffer directly.
    #[wasm_bindgen(getter)]
    pub fn device(&self) -> Result<JsValue, JsValue> {
        self.0
            .device()
            .as_webgpu()
            .map(|d| d.clone().into())
            .ok_or_else(|| js_error("WebGPU device required"))
    }
    /// Complete, explicitly sized u32 storage; each contact is (source face A, source face B, kind).
    #[wasm_bindgen(getter)]
    pub fn buffer(&self) -> Result<JsValue, JsValue> {
        self.0
            .buffer()
            .as_webgpu()
            .map(|b| b.clone().into())
            .ok_or_else(|| js_error("WebGPU buffer required"))
    }
    /// Copies the finished packed mesh and ordered diagnostic report into a Uint32Array.
    pub fn download(&self) -> Promise {
        let output = self.0.clone();
        future_to_promise(async move {
            let words = output.read_words().await.map_err(gpu_error)?;
            Ok(Uint32Array::from(words.as_slice()).into())
        })
    }
}
