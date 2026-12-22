//! WebGPU forms of three site previews: plane splitting, Euclidean vertex
//! neighbourhoods and harmonic deformation. Each is the library's GPU call
//! with the result downloaded (the GPU → CPU mode) and returns the layout of
//! its CPU entry point in `site_ops`.
// A call holds its `RefCell` borrow across the GPU wait on purpose: the
// buffers are in use until the download completes, and a second call
// started meanwhile fails at `try_borrow_mut` instead of racing.
#![allow(clippy::await_holding_refcell_ref)]
#[cfg(target_arch = "wasm32")]
mod neighbours;

use std::cell::RefCell;
use std::rc::Rc;

use crater::deformation::{DeformationConstraints, MeshDeformationOptions, PreparedMeshDeformation};
use crater::gpu_asset::GpuMeshAsset;
use crater::gpu_deformation::GpuDeformationSolver;
use crater::gpu_euclidean_neighborhood::GpuEuclideanNeighborhoodIndex;
use crater::gpu_split::GpuPreparedPlaneSplitter;
use crater::neighborhood::{NeighborhoodLimits, NeighborhoodOptions, VertexNeighborhoodIndex};
use crater::PlaneSplitOptions;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::future_to_promise;

use super::{js_error, mesh_from_flat_buffers};
use crate::gpu_queries::WasmGpuQueryDevice;
use crate::site_ops::{deformation_handles, deformation_object, rows_object, split_object};

fn gpu_error(error: impl std::fmt::Debug) -> JsValue {
    js_error(format!("{error:?}"))
}

fn shown(error: impl std::fmt::Display) -> JsValue {
    js_error(error.to_string())
}

fn busy<T>(cell: &RefCell<T>) -> Result<std::cell::RefMut<'_, T>, JsValue> {
    cell.try_borrow_mut().map_err(|_| js_error("the GPU preview is busy with another call"))
}

#[wasm_bindgen(js_class = GpuQueryDevice)]
impl WasmGpuQueryDevice {
    /// Uploads an indexed mesh and prepares plane splitting over it (see
    /// `GpuSplitter`).
    #[wasm_bindgen(js_name = prepareSplitter)]
    pub fn prepare_splitter(&self, positions: Vec<f32>, indices: Vec<u32>) -> Result<WasmGpuSplitter, JsValue> {
        let mesh = mesh_from_flat_buffers(positions, indices, "GPU plane split")?;
        let asset = self.device().prepare_mesh(&mesh).map_err(shown)?;
        let splitter = self.device().prepare_plane_splitter(&asset).map_err(shown)?;
        Ok(WasmGpuSplitter(Rc::new(RefCell::new((asset, splitter)))))
    }

    /// Builds the vertex neighbourhood index of an indexed mesh and uploads
    /// its vertices as a GPU point tree (see `GpuNeighbourhoods`).
    #[wasm_bindgen(js_name = prepareNeighbourhoods)]
    pub fn prepare_neighbourhoods(&self, positions: Vec<f32>, indices: Vec<u32>) -> Result<WasmGpuNeighbourhoods, JsValue> {
        let mesh = mesh_from_flat_buffers(positions, indices, "GPU neighbourhoods")?;
        let index = VertexNeighborhoodIndex::new(&mesh, NeighborhoodLimits::default()).map_err(shown)?;
        let gpu = index.prepare_gpu_euclidean(self.device()).map_err(shown)?;
        Ok(WasmGpuNeighbourhoods { index: Rc::new(index), gpu: Rc::new(RefCell::new(gpu)) })
    }

    /// Builds the edge graph of an indexed mesh (default options) and the
    /// GPU conjugate-gradient solver (see `GpuDeformation`).
    #[wasm_bindgen(js_name = prepareDeformation)]
    pub fn prepare_deformation(&self, positions: Vec<f32>, indices: Vec<u32>) -> Result<WasmGpuDeformation, JsValue> {
        let mesh = mesh_from_flat_buffers(positions, indices, "GPU deformation")?;
        let prepared = PreparedMeshDeformation::new(&mesh, MeshDeformationOptions::default()).map_err(shown)?;
        let solver = self.device().prepare_deformation_solver().map_err(shown)?;
        Ok(WasmGpuDeformation { prepared: Rc::new(prepared), solver: Rc::new(RefCell::new(solver)) })
    }
}

/// Prepared GPU plane splitter of one uploaded mesh. `split` resolves to
/// exactly the CPU `SiteMesh.splitByPlane` result.
#[wasm_bindgen(js_name = GpuSplitter)]
pub struct WasmGpuSplitter(Rc<RefCell<(GpuMeshAsset, GpuPreparedPlaneSplitter)>>);

#[wasm_bindgen(js_class = GpuSplitter)]
impl WasmGpuSplitter {
    /// GPU → CPU: classifies on the device, clips the crossing triangles on
    /// the host and resolves to `{ negative, positive, contour, capped }`.
    #[allow(clippy::too_many_arguments)]
    pub fn split(&self, px: f64, py: f64, pz: f64, nx: f64, ny: f64, nz: f64, cap: bool) -> Result<js_sys::Promise, JsValue> {
        let plane = crate::slicing::plane([px, py, pz], [nx, ny, nz])?;
        let options = PlaneSplitOptions { cap, ..PlaneSplitOptions::default() };
        let state = self.0.clone();
        Ok(future_to_promise(async move {
            let mut state = busy(&state)?;
            let (asset, splitter) = &mut *state;
            let split = splitter.split_resident(asset, plane, options).map_err(shown)?.download().await.map_err(shown)?;
            split_object(&split)
        }))
    }
}

/// Prepared GPU Euclidean neighbourhoods of one mesh's vertices.
#[wasm_bindgen(js_name = GpuNeighbourhoods)]
pub struct WasmGpuNeighbourhoods {
    index: Rc<VertexNeighborhoodIndex>,
    gpu: Rc<RefCell<GpuEuclideanNeighborhoodIndex>>,
}

#[wasm_bindgen(js_class = GpuNeighbourhoods)]
impl WasmGpuNeighbourhoods {
    /// GPU → CPU: `all_euclidean_neighbor_ids_gpu` at `radius`; resolves to
    /// `{ offsets, neighbours }`, the CPU's rows of ids.
    pub fn ids(&self, radius: f64) -> js_sys::Promise {
        let index = self.index.clone();
        let gpu = self.gpu.clone();
        future_to_promise(async move {
            let mut gpu = busy(&gpu)?;
            let rows = index
                .all_euclidean_neighbor_ids_gpu(&mut *gpu, radius, NeighborhoodOptions::default(), NeighborhoodLimits::default())
                .await
                .map_err(shown)?;
            rows_object(rows.packed_offsets(), rows.packed_neighbor_vertices())
        })
    }
}

/// Prepared GPU harmonic deformation of one mesh.
#[wasm_bindgen(js_name = GpuDeformation)]
pub struct WasmGpuDeformation {
    prepared: Rc<PreparedMeshDeformation>,
    solver: Rc<RefCell<GpuDeformationSolver>>,
}

#[wasm_bindgen(js_class = GpuDeformation)]
impl WasmGpuDeformation {
    /// Return the completed double-f32 displacement field without reading it back.
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(js_name = deformResident)]
    pub async fn deform_resident(
        &self, handles: Vec<u32>, targets: Vec<f32>,
    ) -> Result<Option<WasmDeformationRows>, JsValue> {
        let handles = deformation_handles(&handles, &targets)?;
        let constraints = DeformationConstraints { handles: &handles, free_vertices: None };
        let mut solver = busy(&self.solver)?;
        let held = self.prepared.deform_resident(constraints, &mut *solver).await.map_err(gpu_error)?;
        let Some((rows, iterations)) = held.preview_rows() else { return Ok(None) };
        let field = held.displacement_buffer().ok_or_else(|| js_error("missing deformation buffer"))?;
        Ok(Some(WasmDeformationRows {
            field: field.clone(),
            rows: rows.to_vec(),
            iterations,
            converged: held.converged(),
        }))
    }

    /// GPU → CPU: `deform_gpu` with one handle per entry of `handles` and
    /// its xyz target in `targets`; resolves to `{ positions, iterations,
    /// converged }`. Systems under the library's GPU threshold (2048 free
    /// vertices) are solved on the CPU inside the call.
    pub fn deform(&self, handles: Vec<u32>, targets: Vec<f32>) -> Result<js_sys::Promise, JsValue> {
        let handles = deformation_handles(&handles, &targets)?;
        let prepared = self.prepared.clone();
        let solver = self.solver.clone();
        Ok(future_to_promise(async move {
            let mut solver = busy(&solver)?;
            let constraints = DeformationConstraints { handles: &handles, free_vertices: None };
            let result = prepared.deform_gpu(constraints, &mut *solver).await.map_err(gpu_error)?;
            deformation_object(&result)
        }))
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = DeformationRows)]
pub struct WasmDeformationRows {
    field: wgpu::Buffer,
    rows: Vec<u32>,
    iterations: u32,
    converged: bool,
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_class = DeformationRows)]
impl WasmDeformationRows {
    #[wasm_bindgen(getter, js_name = displacementBuffer)]
    pub fn field(&self) -> Result<JsValue, JsValue> {
        self.field.as_webgpu().map(|buffer| buffer.clone().into())
            .ok_or_else(|| js_error("resident deformation requires WebGPU"))
    }

    #[wasm_bindgen(getter, js_name = solvedFreeVertices)]
    pub fn rows(&self) -> js_sys::Uint32Array {
        js_sys::Uint32Array::from(self.rows.as_slice())
    }

    #[wasm_bindgen(getter, js_name = completedIterations)]
    pub fn iterations(&self) -> u32 {
        self.iterations
    }

    #[wasm_bindgen(getter)]
    pub fn converged(&self) -> bool {
        self.converged
    }
}
