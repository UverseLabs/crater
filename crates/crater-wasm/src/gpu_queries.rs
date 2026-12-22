//! WebGPU-resident spatial queries for the browser. The prepared mesh or
//! point-cloud acceleration stays on the GPU; each call uploads its query
//! batch, runs it in one submission and downloads one compact result array.
//! Results equal the native GPU queries (same shaders and tie rules).
// A run holds its batch's `RefCell` borrow across the GPU wait on purpose:
// the buffers are in use until the download completes, and a second run
// started meanwhile fails at `try_borrow_mut` instead of racing.
#![allow(clippy::await_holding_refcell_ref)]
#[cfg(target_arch = "wasm32")]
mod cloud_views;
use crater::gpu_asset::GpuMeshDevice;
use std::cell::RefCell;
use std::rc::Rc;

use crater::ClosestProjection;
use crater::gpu_mesh_query::GpuRayHitProjection;
use crater::gpu_mesh_query::{
    GpuPreparedClosestPointBatch, GpuPreparedFirstHitRayBatch, GpuPreparedMeshQuery,
    GpuPreparedPointCloudClosestBatch, GpuPreparedPointCloudQuery, GpuRefittableMeshQuery,
};
use crater::pointcloud::{PointCloud, PointProjection};
use js_sys::{Float32Array, Uint32Array};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::future_to_promise;

use super::{
    browser_query_points, browser_raycast_batch, js_error, mesh_from_flat_buffers, point_positions,
};

fn gpu_error(error: impl std::fmt::Display) -> JsValue {
    js_error(error.to_string())
}

fn pack_closest(projections: &[ClosestProjection]) -> JsValue {
    let packed: Vec<f32> = projections
        .iter()
        .flat_map(|p| [p.position.x, p.position.y, p.position.z, p.distance_squared])
        .collect();
    Float32Array::from(packed.as_slice()).into()
}

fn pack_hits(hits: &[Option<GpuRayHitProjection>]) -> JsValue {
    let packed: Vec<f32> = hits
        .iter()
        .flat_map(|hit| match hit {
            Some(h) => [h.position.x, h.position.y, h.position.z, h.distance],
            None => [f32::NAN; 4],
        })
        .collect();
    Float32Array::from(packed.as_slice()).into()
}

fn pack_nearest(projections: &[PointProjection]) -> JsValue {
    let indices: Vec<u32> = projections.iter().map(|p| p.index).collect();
    let distances: Vec<f32> = projections.iter().map(|p| p.distance_squared).collect();
    let result = js_sys::Array::new();
    result.push(&Uint32Array::from(indices.as_slice()));
    result.push(&Float32Array::from(distances.as_slice()));
    result.into()
}

/// The `Float32Array` elements of a nonempty JS array.
fn float_arrays(batches: &js_sys::Array, label: &str) -> Result<Vec<Vec<f32>>, JsValue> {
    if batches.length() == 0 {
        return Err(js_error(format!("{label} needs at least one batch")));
    }
    batches
        .iter()
        .map(|value| {
            value
                .dyn_into::<Float32Array>()
                .map(|array| array.to_vec())
                .map_err(|_| js_error(format!("{label} elements must be Float32Array")))
        })
        .collect()
}

/// One WebGPU device for resident queries. Create it once and reuse it.
#[wasm_bindgen(js_name = GpuQueryDevice)]
pub struct WasmGpuQueryDevice {
    device: GpuMeshDevice,
}

impl WasmGpuQueryDevice {
    pub(crate) fn device(&self) -> &GpuMeshDevice {
        &self.device
    }
}

#[wasm_bindgen(js_class = GpuQueryDevice)]
impl WasmGpuQueryDevice {
    /// Requests a high-performance adapter with every limit it offers.
    pub async fn create() -> Result<WasmGpuQueryDevice, JsValue> {
        let device = GpuMeshDevice::request().await.map_err(gpu_error)?;
        Ok(Self { device })
    }

    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(getter, js_name = gpuDevice)]
    pub fn gpu_device(&self) -> Result<JsValue, JsValue> {
        self.device().preview_device().as_webgpu()
            .map(|d| d.clone().into())
            .ok_or_else(|| js_error("WebGPU device required"))
    }

    #[wasm_bindgen(getter, js_name = adapterName)]
    pub fn adapter_name(&self) -> String {
        self.device.adapter_name().to_owned()
    }

    /// Uploads an indexed triangle soup (xyz positions, three indices per
    /// triangle) and its BVH. Open, non-manifold and degenerate input is kept.
    #[wasm_bindgen(js_name = prepareMesh)]
    pub fn prepare_mesh(
        &self,
        positions: Vec<f32>,
        indices: Vec<u32>,
    ) -> Result<WasmGpuMeshQuery, JsValue> {
        let mesh = mesh_from_flat_buffers(positions, indices, "GPU mesh query")?;
        let query = self.device.prepare_mesh_query(&mesh).map_err(gpu_error)?;
        Ok(WasmGpuMeshQuery { query })
    }

    /// Like `prepareMesh`, for a deforming mesh: `updatePositions` uploads
    /// new xyz positions and refits the BVH on the GPU before later queries.
    #[wasm_bindgen(js_name = prepareRefittableMesh)]
    pub fn prepare_refittable_mesh(
        &self,
        positions: Vec<f32>,
        indices: Vec<u32>,
    ) -> Result<WasmGpuRefittableMesh, JsValue> {
        let mesh = mesh_from_flat_buffers(positions, indices, "GPU refittable mesh query")?;
        let query = self
            .device
            .prepare_refittable_mesh_query(&mesh)
            .map_err(gpu_error)?;
        Ok(WasmGpuRefittableMesh { query })
    }

    /// Uploads a point cloud (xyz positions) and its tree.
    #[wasm_bindgen(js_name = preparePointCloud)]
    pub fn prepare_point_cloud(&self, positions: Vec<f32>) -> Result<WasmGpuPointCloud, JsValue> {
        let cloud =
            PointCloud::new(point_positions(positions, "GPU point cloud")?).map_err(gpu_error)?;
        let query = self
            .device
            .prepare_point_cloud_query(&cloud)
            .map_err(gpu_error)?;
        Ok(WasmGpuPointCloud { query })
    }
}

/// GPU-resident mesh whose positions change (fixed topology).
#[wasm_bindgen(js_name = GpuRefittableMesh)]
pub struct WasmGpuRefittableMesh {
    query: GpuRefittableMeshQuery,
}

#[wasm_bindgen(js_class = GpuRefittableMesh)]
impl WasmGpuRefittableMesh {
    /// New xyz positions for every vertex (same count); the BVH refit runs
    /// on the GPU and orders before every query submitted afterwards.
    #[wasm_bindgen(js_name = updatePositions)]
    pub fn update_positions(&mut self, positions: Vec<f32>) -> Result<(), JsValue> {
        if !positions.len().is_multiple_of(3) {
            return Err(js_error("positions must be packed xyz"));
        }
        let positions: &[[f32; 3]] = bytemuck::cast_slice(&positions);
        self.query.update_positions(positions).map_err(gpu_error)
    }

    /// The query view: closest points, signed distances and rays as on
    /// `GpuMeshQuery`, always against the latest positions.
    pub fn query(&self) -> WasmGpuMeshQuery {
        WasmGpuMeshQuery {
            query: self.query.query().clone(),
        }
    }
}

/// GPU-resident mesh for closest-point and first-hit ray batches.
#[wasm_bindgen(js_name = GpuMeshQuery)]
pub struct WasmGpuMeshQuery {
    query: GpuPreparedMeshQuery,
}

impl WasmGpuMeshQuery {
    pub(crate) fn prepared(&self) -> &GpuPreparedMeshQuery {
        &self.query
    }
}

#[wasm_bindgen(js_class = GpuMeshQuery)]
impl WasmGpuMeshQuery {
    #[wasm_bindgen(getter, js_name = triangleCount)]
    pub fn triangle_count(&self) -> u32 {
        self.query.triangle_count() as u32
    }

    /// Packed xyz points. Resolves to a `Float32Array` of x, y, z and squared
    /// distance per point, in input order.
    #[wasm_bindgen(js_name = closestPoints)]
    pub fn closest_points(&self, packed_points: Vec<f32>) -> Result<js_sys::Promise, JsValue> {
        Ok(self.prepare_closest_points(packed_points)?.run())
    }

    /// Uploads the points once; `run()` repeats the query without new GPU
    /// allocations, for interactive per-frame use.
    #[wasm_bindgen(js_name = prepareClosestPoints)]
    pub fn prepare_closest_points(
        &self,
        packed_points: Vec<f32>,
    ) -> Result<WasmGpuClosestBatch, JsValue> {
        let points = browser_query_points(packed_points, "GPU closest-point batch")?;
        let batch = self
            .query
            .prepare_closest_points(&points)
            .map_err(gpu_error)?;
        Ok(WasmGpuClosestBatch::new(batch))
    }

    /// Signed distances (packed xyz points), negative inside, by the CPU
    /// `signedDistance` rule: `evenOdd` ray parity (the default fill rule) or
    /// otherwise the nearest triangle's winding (OrientedSheet). Resolves to
    /// a `Float32Array` with one signed distance per point; its sign also
    /// answers containment.
    #[wasm_bindgen(js_name = signedDistances)]
    pub fn signed_distances(
        &self,
        packed_points: Vec<f32>,
        even_odd: bool,
    ) -> Result<js_sys::Promise, JsValue> {
        Ok(self
            .prepare_signed_distances(packed_points, even_odd)?
            .run())
    }

    /// Dense distance map over a grid (`origin` and `step` xyz, `dimensions`
    /// xyz sample counts, X fastest). `sign` is "unsigned", "even-odd" or
    /// "oriented". Resolves to a `Float32Array` of (signed) distances.
    #[wasm_bindgen(js_name = distanceMap)]
    pub fn distance_map(
        &self,
        origin: Vec<f64>,
        step: Vec<f64>,
        dimensions: Vec<u32>,
        sign: String,
    ) -> Result<js_sys::Promise, JsValue> {
        use crater::distance_map::{DistanceGrid, DistanceMapSign};
        let (Ok(origin), Ok(step), Ok(dimensions)) = (
            <[f64; 3]>::try_from(origin),
            <[f64; 3]>::try_from(step),
            <[u32; 3]>::try_from(dimensions),
        ) else {
            return Err(js_error("origin, step and dimensions need three values"));
        };
        if origin.iter().chain(&step).any(|v| !v.is_finite())
            || dimensions.contains(&0)
            || dimensions.iter().map(|&d| u64::from(d)).product::<u64>() > 64 * 1024 * 1024
        {
            return Err(js_error("invalid distance-map grid"));
        }
        let sign = match sign.as_str() {
            "unsigned" => DistanceMapSign::Unsigned,
            "even-odd" => DistanceMapSign::EvenOdd,
            "oriented" => DistanceMapSign::OrientedSheet,
            _ => return Err(js_error("sign must be unsigned, even-odd or oriented")),
        };
        let grid = DistanceGrid {
            origin,
            step,
            dimensions,
        };
        let batch = self
            .query
            .prepare_distance_map(grid, sign)
            .map_err(gpu_error)?;
        Ok(WasmGpuClosestBatch::with_distances(batch).run())
    }

    /// Directed sampled surface fidelity from a source mesh (packed xyz,
    /// indices) to this mesh, `subdivisions`² samples per source triangle;
    /// `run()` resolves to `{ mean, rms, hausdorff, upperBound, samples }`.
    #[wasm_bindgen(js_name = prepareFidelity)]
    pub fn prepare_fidelity(
        &self,
        source_positions: Vec<f32>,
        source_indices: Vec<u32>,
        subdivisions: u32,
    ) -> Result<WasmGpuFidelity, JsValue> {
        let source = mesh_from_flat_buffers(source_positions, source_indices, "GPU fidelity")?;
        let prepared = self
            .query
            .prepare_sampled_fidelity(&source, subdivisions)
            .map_err(gpu_error)?;
        Ok(WasmGpuFidelity(Rc::new(RefCell::new(prepared))))
    }

    /// Reusable form of `signedDistances`; its `run()` resolves to the
    /// signed distances.
    #[wasm_bindgen(js_name = prepareSignedDistances)]
    pub fn prepare_signed_distances(
        &self,
        packed_points: Vec<f32>,
        even_odd: bool,
    ) -> Result<WasmGpuClosestBatch, JsValue> {
        let points = browser_query_points(packed_points, "GPU signed-distance batch")?;
        let rule = if even_odd {
            crater::FillRule::EvenOdd
        } else {
            crater::FillRule::OrientedSheet
        };
        let batch = self
            .query
            .prepare_signed_distances(&points, rule)
            .map_err(gpu_error)?;
        Ok(WasmGpuClosestBatch::new(batch))
    }

    /// Seven floats per ray: origin xyz, direction xyz, maximum distance.
    /// Resolves to a `Float32Array` of hit x, y, z and distance per ray; a
    /// miss is four NaNs.
    #[wasm_bindgen(js_name = raycastFirst)]
    pub fn raycast_first(&self, packed_rays: Vec<f32>) -> Result<js_sys::Promise, JsValue> {
        Ok(self.prepare_raycast_first(packed_rays)?.run())
    }

    /// Several closest-point batches (an array of packed xyz `Float32Array`s)
    /// in one GPU submission with one readback. In browsers each readback
    /// costs milliseconds, so batching amortizes it. Resolves to an array of
    /// results in the `closestPoints` layout.
    #[wasm_bindgen(js_name = closestPointsMany)]
    pub fn closest_points_many(&self, batches: js_sys::Array) -> Result<js_sys::Promise, JsValue> {
        let mut prepared = Vec::new();
        for points in float_arrays(&batches, "closestPointsMany")? {
            let points = browser_query_points(points, "GPU closest-point batch")?;
            prepared.push(
                self.query
                    .prepare_closest_points(&points)
                    .map_err(gpu_error)?,
            );
        }
        Ok(future_to_promise(async move {
            let group = GpuPreparedClosestPointBatch::project_resident_group(prepared.iter_mut())
                .map_err(gpu_error)?;
            let outputs = group.download_all().await.map_err(gpu_error)?;
            let result = js_sys::Array::new();
            for output in &outputs {
                result.push(&pack_closest(output));
            }
            Ok(result.into())
        }))
    }

    /// Several first-hit ray batches in one submission and one readback;
    /// resolves to an array of results in the `raycastFirst` layout.
    #[wasm_bindgen(js_name = raycastFirstMany)]
    pub fn raycast_first_many(&self, batches: js_sys::Array) -> Result<js_sys::Promise, JsValue> {
        let mut prepared = Vec::new();
        for rays in float_arrays(&batches, "raycastFirstMany")? {
            let rays = browser_raycast_batch(rays, "GPU raycast batch")?;
            prepared.push(
                self.query
                    .prepare_first_hit_rays(&rays)
                    .map_err(gpu_error)?,
            );
        }
        Ok(future_to_promise(async move {
            let group =
                GpuPreparedFirstHitRayBatch::raycast_first_resident_group(prepared.iter_mut())
                    .map_err(gpu_error)?;
            let outputs = group.download_all().await.map_err(gpu_error)?;
            let result = js_sys::Array::new();
            for output in &outputs {
                result.push(&pack_hits(output));
            }
            Ok(result.into())
        }))
    }

    /// Reusable form of `raycastFirst`.
    #[wasm_bindgen(js_name = prepareRaycastFirst)]
    pub fn prepare_raycast_first(&self, packed_rays: Vec<f32>) -> Result<WasmGpuRayBatch, JsValue> {
        let rays = browser_raycast_batch(packed_rays, "GPU raycast batch")?;
        let batch = self
            .query
            .prepare_first_hit_rays(&rays)
            .map_err(gpu_error)?;
        Ok(WasmGpuRayBatch(Rc::new(RefCell::new(batch))))
    }
}

/// Runs need exclusive use of a batch's buffers; overlapping runs fail.
fn borrow_batch<T>(batch: &RefCell<T>) -> Result<std::cell::RefMut<'_, T>, JsValue> {
    batch
        .try_borrow_mut()
        .map_err(|_| js_error("GPU batch is already running; await the previous run"))
}

/// Prepared closest-point batch (see `GpuMeshQuery.prepareClosestPoints`).
#[wasm_bindgen(js_name = GpuClosestBatch)]
pub struct WasmGpuClosestBatch(Rc<RefCell<GpuPreparedClosestPointBatch>>, bool);

impl WasmGpuClosestBatch {
    fn new(batch: GpuPreparedClosestPointBatch) -> Self {
        Self(Rc::new(RefCell::new(batch)), false)
    }

    /// `run()` resolves to distances even for an unsigned batch.
    fn with_distances(batch: GpuPreparedClosestPointBatch) -> Self {
        Self(Rc::new(RefCell::new(batch)), true)
    }
}

/// Prepared directed fidelity (see `GpuMeshQuery.prepareFidelity`).
#[wasm_bindgen(js_name = GpuFidelity)]
pub struct WasmGpuFidelity(Rc<RefCell<crater::gpu_fidelity::GpuPreparedFidelity>>);

#[wasm_bindgen(js_class = GpuFidelity)]
impl WasmGpuFidelity {
    /// Submit the full reduction without downloading it. The covering
    /// radius and sample count are fixed by the input preparation.
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(js_name = previewFidelity)]
    pub fn preview_fidelity(&self) -> Result<JsValue, JsValue> {
        let plan = self.0.try_borrow()
            .map_err(|_| js_error("the GPU fidelity is busy with another run"))?;
        let buffer = plan.submit_preview().map_err(gpu_error)?
            .as_webgpu().cloned()
            .ok_or_else(|| js_error("WebGPU fidelity buffer unavailable"))?;
        let parts = js_sys::Array::new();
        parts.push(&JsValue::from(buffer));
        parts.push(&JsValue::from_f64(plan.preview_covering_radius()));
        parts.push(&JsValue::from_f64(plan.sample_count() as f64));
        Ok(parts.into())
    }

    pub fn run(&self) -> js_sys::Promise {
        let prepared = self.0.clone();
        future_to_promise(async move {
            let mut prepared = prepared
                .try_borrow_mut()
                .map_err(|_| js_error("the GPU fidelity is busy with another run"))?;
            let f = prepared
                .evaluate_resident()
                .map_err(gpu_error)?
                .download()
                .await
                .map_err(gpu_error)?;
            let object = js_sys::Object::new();
            let set = |key: &str, value: f64| {
                js_sys::Reflect::set(&object, &key.into(), &value.into()).map(|_| ())
            };
            set("mean", f.sampled_chamfer_mean_distance)?;
            set("rms", f.sampled_chamfer_root_mean_square_distance)?;
            set("hausdorff", f.sampled_hausdorff_lower_bound)?;
            set("upperBound", f.covering_hausdorff_upper_bound)?;
            set("samples", f.sample_count as f64)?;
            Ok(object.into())
        })
    }
}

#[wasm_bindgen(js_class = GpuClosestBatch)]
impl WasmGpuClosestBatch {
    /// Resolves to x, y, z and squared distance per point, or for a
    /// signed-distance batch to one signed distance per point.
    pub fn run(&self) -> js_sys::Promise {
        let batch = self.0.clone();
        let distances_only = self.1;
        future_to_promise(async move {
            let mut batch = borrow_batch(&batch)?;
            let signed = batch.is_signed() || distances_only;
            let projections = batch
                .project_resident()
                .map_err(gpu_error)?
                .download()
                .await
                .map_err(gpu_error)?;
            if signed {
                let distances = crater::gpu_mesh_query::signed_distances(&projections);
                return Ok(Float32Array::from(distances.as_slice()).into());
            }
            Ok(pack_closest(&projections))
        })
    }

    /// GPU-resident run: the projections stay in GPU buffers and the promise
    /// resolves when the submission has finished. Nothing is read back.
    #[wasm_bindgen(js_name = runResident)]
    pub fn run_resident(&self) -> js_sys::Promise {
        let batch = self.0.clone();
        future_to_promise(async move {
            let mut batch = borrow_batch(&batch)?;
            let mut resident = batch.project_resident().map_err(gpu_error)?;
            resident.wait_retain().await.map_err(gpu_error)?;
            Ok(JsValue::UNDEFINED)
        })
    }
}

/// Prepared first-hit ray batch (see `GpuMeshQuery.prepareRaycastFirst`).
#[wasm_bindgen(js_name = GpuRayBatch)]
pub struct WasmGpuRayBatch(Rc<RefCell<GpuPreparedFirstHitRayBatch>>);

#[wasm_bindgen(js_class = GpuRayBatch)]
impl WasmGpuRayBatch {
    /// Resolves to hit x, y, z and distance per ray; a miss is four NaNs.
    pub fn run(&self) -> js_sys::Promise {
        let batch = self.0.clone();
        future_to_promise(async move {
            let mut batch = borrow_batch(&batch)?;
            let hits = batch
                .raycast_first_resident()
                .map_err(gpu_error)?
                .download()
                .await
                .map_err(gpu_error)?;
            Ok(pack_hits(&hits))
        })
    }

    /// GPU-resident run: the hits stay in GPU buffers and the promise
    /// resolves when the submission has finished. Nothing is read back.
    #[wasm_bindgen(js_name = runResident)]
    pub fn run_resident(&self) -> js_sys::Promise {
        let batch = self.0.clone();
        future_to_promise(async move {
            let mut batch = borrow_batch(&batch)?;
            let mut resident = batch.raycast_first_resident().map_err(gpu_error)?;
            resident.wait_retain().await.map_err(gpu_error)?;
            Ok(JsValue::UNDEFINED)
        })
    }
}

/// GPU-resident point cloud for nearest-sample batches.
#[wasm_bindgen(js_name = GpuPointCloud)]
pub struct WasmGpuPointCloud {
    query: GpuPreparedPointCloudQuery,
}

#[wasm_bindgen(js_class = GpuPointCloud)]
impl WasmGpuPointCloud {
    #[wasm_bindgen(getter, js_name = pointCount)]
    pub fn point_count(&self) -> u32 {
        self.query.point_count() as u32
    }

    /// Packed xyz points. Resolves to `[indices: Uint32Array,
    /// distancesSquared: Float32Array]`, in input order; on equal distance
    /// the smaller sample index wins.
    pub fn nearest(&self, packed_points: Vec<f32>) -> Result<js_sys::Promise, JsValue> {
        Ok(self.prepare_nearest(packed_points)?.run())
    }

    /// Several nearest-sample batches in one submission and one readback;
    /// resolves to an array of results in the `nearest` layout.
    #[wasm_bindgen(js_name = nearestMany)]
    pub fn nearest_many(&self, batches: js_sys::Array) -> Result<js_sys::Promise, JsValue> {
        let mut prepared = Vec::new();
        for points in float_arrays(&batches, "nearestMany")? {
            let points = browser_query_points(points, "GPU nearest-point batch")?;
            prepared.push(
                self.query
                    .prepare_nearest_points(&points)
                    .map_err(gpu_error)?,
            );
        }
        Ok(future_to_promise(async move {
            let group =
                GpuPreparedPointCloudClosestBatch::project_resident_group(prepared.iter_mut())
                    .map_err(gpu_error)?;
            let outputs = group.download_all().await.map_err(gpu_error)?;
            let result = js_sys::Array::new();
            for output in &outputs {
                result.push(&pack_nearest(output));
            }
            Ok(result.into())
        }))
    }

    /// The `k` (1..=32) nearest samples of every query (packed xyz), sorted
    /// by (distance, index). Resolves to `[Uint32Array indices, Float32Array
    /// squared distances]` with `k` entries per query; a cloud with fewer
    /// than `k` samples pads with index 0xffffffff and distance +Infinity.
    pub fn knn(&self, packed_points: Vec<f32>, k: u32) -> Result<js_sys::Promise, JsValue> {
        let points = browser_query_points(packed_points, "GPU kNN batch")?;
        let mut batch = self
            .query
            .prepare_knn(&points, k as usize)
            .map_err(gpu_error)?;
        Ok(future_to_promise(async move {
            let rows = batch
                .knn_resident()
                .map_err(gpu_error)?
                .download()
                .await
                .map_err(gpu_error)?;
            let k = k as usize;
            let mut indices = Vec::with_capacity(rows.len() * k);
            let mut distances = Vec::with_capacity(rows.len() * k);
            for row in &rows {
                indices.extend(row.iter().map(|n| n.index));
                distances.extend(row.iter().map(|n| n.distance_squared));
                indices.extend(std::iter::repeat_n(u32::MAX, k - row.len()));
                distances.extend(std::iter::repeat_n(f32::INFINITY, k - row.len()));
            }
            let result = js_sys::Array::new();
            result.push(&Uint32Array::from(indices.as_slice()));
            result.push(&Float32Array::from(distances.as_slice()));
            Ok(result.into())
        }))
    }

    /// Radius-outlier neighbor counts: for every sample (source order), the
    /// other samples within `radius`. Resolves to a `Uint32Array`; a sample
    /// is a radius outlier when its count is below the caller's minimum.
    #[wasm_bindgen(js_name = radiusCounts)]
    pub fn radius_counts(&self, radius: f64) -> Result<js_sys::Promise, JsValue> {
        let mut prepared = self.query.prepare_radius_counts().map_err(gpu_error)?;
        Ok(future_to_promise(async move {
            let counts = prepared
                .count_emit(radius)
                .map_err(gpu_error)?
                .download()
                .await
                .map_err(gpu_error)?;
            Ok(Uint32Array::from(counts.as_slice()).into())
        }))
    }

    /// Reusable form of `nearest`.
    #[wasm_bindgen(js_name = prepareNearest)]
    pub fn prepare_nearest(&self, packed_points: Vec<f32>) -> Result<WasmGpuNearestBatch, JsValue> {
        let points = browser_query_points(packed_points, "GPU nearest-point batch")?;
        let batch = self
            .query
            .prepare_nearest_points(&points)
            .map_err(gpu_error)?;
        Ok(WasmGpuNearestBatch(Rc::new(RefCell::new(batch))))
    }
}

/// Prepared nearest-sample batch (see `GpuPointCloud.prepareNearest`).
#[wasm_bindgen(js_name = GpuNearestBatch)]
pub struct WasmGpuNearestBatch(Rc<RefCell<GpuPreparedPointCloudClosestBatch>>);

#[wasm_bindgen(js_class = GpuNearestBatch)]
impl WasmGpuNearestBatch {
    /// Resolves to `[indices: Uint32Array, distancesSquared: Float32Array]`.
    pub fn run(&self) -> js_sys::Promise {
        let batch = self.0.clone();
        future_to_promise(async move {
            let mut batch = borrow_batch(&batch)?;
            let projections = batch
                .project_resident()
                .map_err(gpu_error)?
                .download()
                .await
                .map_err(gpu_error)?;
            Ok(pack_nearest(&projections))
        })
    }
}
