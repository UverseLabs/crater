//! Fitted grid inputs for WebGPU marching tetrahedra in the oriented cloud preview.
use super::js_error;
use crater::Vec3;
use crater::pointcloud_reconstruction::{OrientedPoint, preview_reconstruction_grid};
use wasm_bindgen::prelude::*;

#[wasm_bindgen(js_name = siteReconstructionGrid)]
pub fn site_reconstruction_grid(
    positions: Vec<f32>,
    normals: Vec<f32>,
    size: u32,
) -> Result<Vec<u32>, JsValue> {
    if positions.len() != normals.len() || positions.len() % 3 != 0 {
        return Err(js_error("expected one XYZ normal per XYZ position"));
    }
    let samples: Vec<_> = positions.chunks_exact(3).zip(normals.chunks_exact(3))
        .map(|(p, n)| OrientedPoint::new(Vec3::from_slice(p), Vec3::from_slice(n)))
        .collect();
    preview_reconstruction_grid(&samples, size)
        .map_err(|e| js_error(e.to_string()))?
        .ok_or_else(|| js_error("GPU preview unavailable: This field needs endpoint welding on the CPU."))
}
