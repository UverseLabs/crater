//! Browser access to a complete, reusable statistical-outlier classification.
use crate::{gpu_queries::WasmGpuQueryDevice, js_error, point_positions};
use crater::gpu_mesh_query::{GpuClassifiedStatisticalOutliers, GpuPreparedStatisticalClassifier};
use crater::pointcloud::PointCloud;
use js_sys::{Float32Array, Object, Reflect, Uint32Array};
use std::cell::RefCell;
use std::rc::Rc;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::future_to_promise;

#[wasm_bindgen(js_class = GpuQueryDevice)]
impl WasmGpuQueryDevice {
    #[wasm_bindgen(js_name = prepareStatisticalOutliers)]
    pub fn prepare_statistical_outliers(
        &self,
        positions: Vec<f32>,
        neighbors: u32,
    ) -> Result<WasmStatisticalClassifier, JsValue> {
        let cloud = PointCloud::new(point_positions(positions, "statistical outlier positions")?)
            .map_err(|e| js_error(e.to_string()))?;
        let query = self
            .device()
            .prepare_point_cloud_query(&cloud)
            .map_err(|e| js_error(e.to_string()))?;
        // The native validator includes two extra kNN rows. Keep that addition
        // representable on wasm32 and let it report the usual error in order.
        let neighbors = (neighbors as usize).min(usize::MAX - 2);
        let scoring = query
            .prepare_statistical_outliers(&cloud, neighbors)
            .map_err(|e| js_error(e.to_string()))?;
        Ok(WasmStatisticalClassifier(Rc::new(RefCell::new(
            scoring
                .into_classifier()
                .map_err(|e| js_error(e.to_string()))?,
        ))))
    }
}

#[wasm_bindgen(js_name = GpuStatisticalClassifier)]
pub struct WasmStatisticalClassifier(Rc<RefCell<GpuPreparedStatisticalClassifier>>);

#[wasm_bindgen(js_class = GpuStatisticalClassifier)]
impl WasmStatisticalClassifier {
    #[wasm_bindgen(js_name = classifyResident)]
    #[allow(clippy::await_holding_refcell_ref)]
    pub fn classify_resident(&self, multiplier: f64) -> js_sys::Promise {
        let owner = self.0.clone();
        future_to_promise(async move {
            let mut plan = owner
                .try_borrow_mut()
                .map_err(|_| js_error("statistical classifier already in use"))?;
            let result = plan
                .classify_resident(multiplier)
                .await
                .map_err(|e| js_error(e.to_string()))?;
            Ok(WasmStatisticalClassification(result).into())
        })
    }
}

#[wasm_bindgen(js_name = GpuStatisticalClassification)]
pub struct WasmStatisticalClassification(GpuClassifiedStatisticalOutliers);

fn buffer(b: &wgpu::Buffer) -> Result<JsValue, JsValue> {
    b.as_webgpu()
        .map(|b| b.clone().into())
        .ok_or_else(|| js_error("classification requires the WebGPU backend"))
}

#[wasm_bindgen(js_class = GpuStatisticalClassification)]
impl WasmStatisticalClassification {
    #[wasm_bindgen(getter,js_name = gpuDevice)]
    pub fn gpu_device(&self) -> Result<JsValue, JsValue> {
        self.0
            .device()
            .as_webgpu()
            .map(|d| d.clone().into())
            .ok_or_else(|| js_error("classification requires the WebGPU backend"))
    }
    #[wasm_bindgen(getter,js_name = meansBuffer)]
    pub fn means_buffer(&self) -> Result<JsValue, JsValue> {
        buffer(self.0.means_buffer())
    }
    #[wasm_bindgen(getter,js_name = scoresBuffer)]
    pub fn scores_buffer(&self) -> Result<JsValue, JsValue> {
        buffer(self.0.scores_buffer())
    }
    #[wasm_bindgen(getter,js_name = inliersBuffer)]
    pub fn inliers_buffer(&self) -> Result<JsValue, JsValue> {
        buffer(self.0.inliers_buffer())
    }
    #[wasm_bindgen(getter,js_name = outliersBuffer)]
    pub fn outliers_buffer(&self) -> Result<JsValue, JsValue> {
        buffer(self.0.outliers_buffer())
    }
    #[wasm_bindgen(getter,js_name = summaryBuffer)]
    pub fn summary_buffer(&self) -> Result<JsValue, JsValue> {
        buffer(self.0.summary_buffer())
    }
    #[wasm_bindgen(getter,js_name = inlierCount)]
    pub fn inlier_count(&self) -> u32 {
        self.0.inlier_count() as u32
    }
    #[wasm_bindgen(getter,js_name = outlierCount)]
    pub fn outlier_count(&self) -> u32 {
        self.0.outlier_count() as u32
    }
    #[wasm_bindgen(getter,js_name = usedHostFallback)]
    pub fn used_host_fallback(&self) -> bool {
        self.0.used_host_fallback()
    }
    #[wasm_bindgen(getter)]
    pub fn threshold(&self) -> f64 {
        self.0.threshold()
    }

    pub async fn download(&self) -> Result<JsValue, JsValue> {
        let h = self
            .0
            .download()
            .await
            .map_err(|e| js_error(e.to_string()))?;
        let o = Object::new();
        for (name, value) in [
            (
                "scores",
                Float32Array::from(h.mean_neighbor_distances.as_slice()).into(),
            ),
            (
                "inlierIndices",
                Uint32Array::from(h.inlier_indices.as_slice()).into(),
            ),
            (
                "outlierIndices",
                Uint32Array::from(h.outlier_indices.as_slice()).into(),
            ),
            ("globalMean", JsValue::from_f64(h.global_mean)),
            (
                "populationStandardDeviation",
                JsValue::from_f64(h.population_standard_deviation),
            ),
            ("threshold", JsValue::from_f64(h.threshold)),
            (
                "effectiveNeighbors",
                JsValue::from_f64(h.effective_neighbors as f64),
            ),
            (
                "recheckedSamples",
                JsValue::from_f64(h.rechecked_samples as f64),
            ),
            (
                "thresholdRechecks",
                JsValue::from_f64(h.threshold_rechecks as f64),
            ),
            ("exactThreshold", JsValue::from_bool(h.exact_threshold)),
        ] {
            Reflect::set(&o, &name.into(), &value)?;
        }
        Ok(o.into())
    }
}
