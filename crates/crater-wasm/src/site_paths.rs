//! GPU previews with the same fields, thresholds and ordering as SiteMesh.
//! Resident views borrow the prepared buffers until the next call on that mesh.
use crater::geodesic::{GeodesicOptions, SurfaceGeodesic};
use crater::gpu_asset::GpuMeshAsset;
use crater::gpu_geodesic::GpuPreparedGeodesic;
use crater::gpu_segmentation::GpuPreparedSegmentation;
use crater::segmentation::{FaceSegmentationSignals, SegmentationOptions};
use js_sys::{Float32Array, Uint32Array};
use wasm_bindgen::prelude::*;

use crate::gpu_queries::WasmGpuQueryDevice;
use crate::{js_error, mesh_from_flat_buffers};

fn shown(error: impl std::fmt::Display) -> JsValue {
    js_error(error.to_string())
}

// The display pass reads the same buffers used for CPU readback.
fn view_buffers(buffers: &[&wgpu::Buffer], count: u32) -> Result<JsValue, JsValue> {
    #[cfg(target_arch = "wasm32")]
    {
        let view = js_sys::Array::new();
        for buffer in buffers {
            let raw = buffer
                .as_webgpu()
                .ok_or_else(|| js_error("The preview needs WebGPU buffers"))?;
            view.push(&JsValue::from(raw.clone()));
        }
        view.push(&JsValue::from(count));
        Ok(view.into())
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = (buffers, count);
        Err(js_error("The preview needs WebGPU buffers"))
    }
}

#[wasm_bindgen(js_class = GpuQueryDevice)]
impl WasmGpuQueryDevice {
    /// Uploads a fixed mesh for repeated dihedral threshold changes.
    #[wasm_bindgen(js_name = prepareSegmentation)]
    pub fn prepare_segmentation(
        &self,
        positions: Vec<f32>,
        indices: Vec<u32>,
    ) -> Result<WasmGpuSegmentation, JsValue> {
        let mesh = mesh_from_flat_buffers(positions, indices, "GPU segmentation")?;
        let asset = self.device().prepare_mesh(&mesh).map_err(shown)?;
        let prepared = self.device().prepare_segmentation(&asset).map_err(shown)?;
        Ok(WasmGpuSegmentation { asset, prepared })
    }

    /// Uploads the same edge graph used by SiteMesh.geodesic.
    #[wasm_bindgen(js_name = prepareEdgeGeodesic)]
    pub fn prepare_edge_geodesic(
        &self,
        positions: Vec<f32>,
        indices: Vec<u32>,
    ) -> Result<WasmGpuEdgeGeodesic, JsValue> {
        let mesh = mesh_from_flat_buffers(positions, indices, "GPU edge geodesic")?;
        let graph = SurfaceGeodesic::new(&mesh, GeodesicOptions::default()).map_err(shown)?;
        let prepared = self.device().prepare_geodesic(&graph).map_err(shown)?;
        let asset = self.device().prepare_mesh(&mesh).map_err(shown)?;
        Ok(WasmGpuEdgeGeodesic { asset, prepared })
    }
}

#[wasm_bindgen(js_name = GpuSegmentation)]
pub struct WasmGpuSegmentation {
    asset: GpuMeshAsset,
    prepared: GpuPreparedSegmentation,
}

#[wasm_bindgen(js_class = GpuSegmentation)]
impl WasmGpuSegmentation {
    /// One region ID per source triangle, including u32::MAX for unassigned faces.
    /// Resident mode returns the mesh, labels, edge incidence buffers and region count.
    pub async fn segment(&mut self, angle_degrees: f64, resident: bool) -> Result<JsValue, JsValue> {
        let mut options = SegmentationOptions::default();
        options.criteria.max_dihedral_angle_radians = Some(angle_degrees.to_radians());
        // The resident form bypasses the CPU shortcut for small host emits.
        let mut field = self
            .prepared
            .segment_resident(&self.asset, FaceSegmentationSignals::default(), options)
            .map_err(shown)?;
        let count = field.wait_retain().await.map_err(shown)?;
        if resident {
            return view_buffers(
                &[
                    self.asset.position_buffer(),
                    self.asset.triangle_buffer(),
                    field.regions_buffer(),
                    self.asset.edge_buffer(),
                    self.asset.edge_incident_buffer(),
                ],
                count,
            );
        }
        let partition = field.download().await.map_err(shown)?;
        Ok(Uint32Array::from(partition.face_regions.as_slice()).into())
    }
}

#[wasm_bindgen(js_name = GpuEdgeGeodesic)]
pub struct WasmGpuEdgeGeodesic {
    asset: GpuMeshAsset,
    prepared: GpuPreparedGeodesic,
}

#[wasm_bindgen(js_class = GpuEdgeGeodesic)]
impl WasmGpuEdgeGeodesic {
    /// Distances in original vertex order, or null when the exact field required a CPU solve.
    /// Resident mode returns the mesh, f64 distance buffer and vertex count.
    pub async fn distances(&mut self, sources: Vec<u32>, resident: bool) -> Result<JsValue, JsValue> {
        let mut field = self.prepared.distances_resident(&sources).map_err(shown)?;
        let stats = field.wait().await.map_err(shown)?;
        if stats.cpu_finish || stats.submissions == 0 {
            return Ok(JsValue::NULL);
        }
        if resident {
            return view_buffers(
                &[
                    self.asset.position_buffer(),
                    self.asset.triangle_buffer(),
                    field.distances_buffer(),
                ],
                self.asset.vertex_count() as u32,
            );
        }
        let fields = field.download_vertex_distances().await.map_err(shown)?;
        let distances = fields
            .first()
            .ok_or_else(|| js_error("Missing geodesic field"))?;
        let out: Vec<f32> = distances.iter().map(|&d| d as f32).collect();
        Ok(Float32Array::from(out.as_slice()).into())
    }
}
