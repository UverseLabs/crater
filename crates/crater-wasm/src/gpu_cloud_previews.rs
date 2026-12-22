//! GPU → CPU point previews. Each call owns its input, GPU plan and readback.
//! Keep the result layouts of the site's CPU calls in site_ops.
use crate::{gpu_queries::WasmGpuQueryDevice, js_error, point_positions};
use crater::gpu_point_filters::GpuPointGroups;
use crater::pointcloud::{NormalOrientation, PointCloud};
use crater::pointcloud_filters::{DuplicateConsolidationOptions, VoxelDownsampleOptions};
use js_sys::{Float32Array, Object, Reflect, Uint32Array};
use wasm_bindgen::prelude::*;

const LONG_VOXEL: &str =
    "GPU preview unavailable: A voxel has over 2,048 samples. Try a smaller voxel size.";

fn error(e: impl std::fmt::Display) -> JsValue {
    js_error(e.to_string())
}

fn samples(xyz: Vec<f32>) -> Result<Vec<crater::Vec3>, JsValue> {
    if xyz.is_empty() {
        return Err(js_error(
            "GPU preview unavailable: The sample cloud is empty.",
        ));
    }
    point_positions(xyz, "point preview")
}

fn source_map(groups: &GpuPointGroups) -> Result<Object, JsValue> {
    let output = Object::new();
    let map = Uint32Array::from(groups.source_to_output.as_slice());
    Reflect::set(&output, &"sourceToOutput".into(), &map)?;
    Ok(output)
}

#[wasm_bindgen(js_class = GpuQueryDevice)]
impl WasmGpuQueryDevice {
    /// One output per distinct position in first-occurrence order.
    #[wasm_bindgen(js_name = exactDuplicates)]
    pub async fn exact_duplicates(&self, xyz: Vec<f32>) -> Result<JsValue, JsValue> {
        let points = samples(xyz)?;
        let mut plan = self
            .device()
            .prepare_duplicate_consolidation(&points, None)
            .map_err(error)?;
        let groups = plan
            .consolidate_resident(DuplicateConsolidationOptions::default())
            .map_err(error)?
            .download()
            .await
            .map_err(error)?;
        let output = source_map(&groups)?;
        Reflect::set(
            &output,
            &"unique".into(),
            &(groups.output_count() as u32).into(),
        )?;
        Ok(output.into())
    }

    /// Centroids and source indices for a grid anchored at the origin.
    #[wasm_bindgen(js_name = voxelCentroids)]
    pub async fn voxel_centroids(&self, xyz: Vec<f32>, size: f64) -> Result<JsValue, JsValue> {
        let points = samples(xyz)?;
        let mut plan = self
            .device()
            .prepare_voxel_downsample(&points)
            .map_err(error)?;
        let mut result = plan
            .downsample_resident(VoxelDownsampleOptions::new(size))
            .map_err(error)?;
        result
            .try_wait_on_gpu()
            .await
            .map_err(error)?
            .ok_or_else(|| js_error(LONG_VOXEL))?;
        let groups = result.download().await.map_err(error)?;
        let output = source_map(&groups)?;
        let xyz: Vec<_> = groups.points.iter().flat_map(|p| p.to_array()).collect();
        Reflect::set(
            &output,
            &"points".into(),
            &Float32Array::from(xyz.as_slice()),
        )?;
        Ok(output.into())
    }

    /// Canonical PCA normals, in source order, with Crater's GPU f32 tolerances.
    #[wasm_bindgen(js_name = pointNormals)]
    pub async fn point_normals(&self, xyz: Vec<f32>, k: u32) -> Result<Float32Array, JsValue> {
        let cloud = PointCloud::new(samples(xyz)?).map_err(error)?;
        let query = self
            .device()
            .prepare_point_cloud_query(&cloud)
            .map_err(error)?;
        let mut plan = query
            .prepare_normal_estimation(&cloud, k as usize)
            .map_err(error)?;
        let rows = plan
            .estimate_resident(NormalOrientation::Canonical)
            .map_err(error)?
            .download()
            .await
            .map_err(error)?;
        let xyz: Vec<_> = rows.iter().flat_map(|row| row.normal.to_array()).collect();
        Ok(Float32Array::from(xyz.as_slice()))
    }
}

fn web_buffer(buffer: &wgpu::Buffer) -> Result<JsValue, JsValue> {
    buffer
        .as_webgpu()
        .map(|b| b.clone().into())
        .ok_or_else(|| js_error("Point previews require WebGPU"))
}

// Own the buffers needed for drawing after the one-shot plans are dropped.
#[wasm_bindgen(js_name = GpuGroupedPoints)]
pub struct WasmGroupedPoints {
    points: wgpu::Buffer,
    offsets: wgpu::Buffer,
    count: u32,
}

#[wasm_bindgen(js_class = GpuGroupedPoints)]
impl WasmGroupedPoints {
    #[wasm_bindgen(getter)]
    pub fn points(&self) -> Result<JsValue, JsValue> {
        web_buffer(&self.points)
    }
    #[wasm_bindgen(getter)]
    pub fn offsets(&self) -> Result<JsValue, JsValue> {
        web_buffer(&self.offsets)
    }
    #[wasm_bindgen(getter)]
    pub fn count(&self) -> u32 {
        self.count
    }
}

async fn grouped(
    mut result: crater::gpu_point_filters::GpuResidentPointGroups<'_>,
) -> Result<WasmGroupedPoints, JsValue> {
    let count = result
        .try_wait_on_gpu()
        .await
        .map_err(error)?
        .ok_or_else(|| js_error(LONG_VOXEL))?;
    Ok(WasmGroupedPoints {
        points: result.points_buffer().map_err(error)?.clone(),
        offsets: result.offsets_buffer().map_err(error)?.clone(),
        count: count as u32,
    })
}

#[wasm_bindgen(js_name = GpuPointNormalField)]
pub struct WasmPointNormalField(wgpu::Buffer);

#[wasm_bindgen(js_class = GpuPointNormalField)]
impl WasmPointNormalField {
    #[wasm_bindgen(getter)]
    pub fn buffer(&self) -> Result<JsValue, JsValue> {
        web_buffer(&self.0)
    }
}

#[wasm_bindgen(js_class = GpuQueryDevice)]
impl WasmGpuQueryDevice {
    #[wasm_bindgen(js_name = exactDuplicatesResident)]
    pub async fn exact_duplicates_resident(
        &self,
        xyz: Vec<f32>,
    ) -> Result<WasmGroupedPoints, JsValue> {
        let points = samples(xyz)?;
        let mut plan = self
            .device()
            .prepare_duplicate_consolidation(&points, None)
            .map_err(error)?;
        let result = plan
            .consolidate_resident(DuplicateConsolidationOptions::default())
            .map_err(error)?;
        grouped(result).await
    }

    #[wasm_bindgen(js_name = voxelCentroidsResident)]
    pub async fn voxel_centroids_resident(
        &self,
        xyz: Vec<f32>,
        size: f64,
    ) -> Result<WasmGroupedPoints, JsValue> {
        let points = samples(xyz)?;
        let mut plan = self
            .device()
            .prepare_voxel_downsample(&points)
            .map_err(error)?;
        let result = plan
            .downsample_resident(VoxelDownsampleOptions::new(size))
            .map_err(error)?;
        grouped(result).await
    }

    #[wasm_bindgen(js_name = pointNormalsResident)]
    pub async fn point_normals_resident(
        &self,
        xyz: Vec<f32>,
        k: u32,
    ) -> Result<WasmPointNormalField, JsValue> {
        let cloud = PointCloud::new(samples(xyz)?).map_err(error)?;
        let query = self
            .device()
            .prepare_point_cloud_query(&cloud)
            .map_err(error)?;
        let mut plan = query
            .prepare_normal_estimation(&cloud, k as usize)
            .map_err(error)?;
        let mut field = plan
            .estimate_on_gpu(NormalOrientation::Canonical)
            .map_err(error)?;
        field.wait_retain().await.map_err(error)?;
        Ok(WasmPointNormalField(field.buffer().clone()))
    }
}
