//! Exact plane slicing for the browser: a CPU slicer over one prepared mesh,
//! and (in `gpu_assets`) the GPU slicer of a `GpuMeshAsset`. Both return the
//! contour as segment endpoints, the same segments in the same order.
use crater::{Mesh, SliceOptions, SlicePlane, SliceResult, slice_plane};
use js_sys::Float32Array;
use wasm_bindgen::prelude::*;

use super::{js_error, mesh_from_flat_buffers};

pub(crate) fn plane(point: [f64; 3], normal: [f64; 3]) -> Result<SlicePlane, JsValue> {
    SlicePlane::from_point_normal(point, normal).map_err(|error| js_error(error.to_string()))
}

/// Packed segment endpoints: x, y, z of the first point, then of the
/// second, per segment (f64 positions rounded to f32).
pub(crate) fn segment_endpoints(result: &SliceResult) -> Float32Array {
    let mut flat = Vec::with_capacity(result.segments.len() * 6);
    for segment in &result.segments {
        for &point in &segment.points {
            let p = result.points[point as usize].position;
            flat.extend([p[0] as f32, p[1] as f32, p[2] as f32]);
        }
    }
    Float32Array::from(flat.as_slice())
}

/// A mesh prepared for repeated exact plane slices on the CPU.
#[wasm_bindgen(js_name = MeshSlicer)]
pub struct WasmMeshSlicer {
    mesh: Mesh,
}

#[wasm_bindgen(js_class = MeshSlicer)]
impl WasmMeshSlicer {
    /// Takes an indexed mesh: xyz positions, three indices per triangle.
    #[wasm_bindgen(constructor)]
    pub fn new(positions: Vec<f32>, indices: Vec<u32>) -> Result<WasmMeshSlicer, JsValue> {
        Ok(Self {
            mesh: mesh_from_flat_buffers(positions, indices, "mesh slicer")?,
        })
    }

    /// Exact slice by the plane through (px, py, pz) with normal (nx, ny,
    /// nz). Returns packed segment endpoints (six floats per segment).
    pub fn slice(
        &self,
        px: f64,
        py: f64,
        pz: f64,
        nx: f64,
        ny: f64,
        nz: f64,
    ) -> Result<Float32Array, JsValue> {
        let result = slice_plane(&self.mesh, plane([px, py, pz], [nx, ny, nz])?, SliceOptions::default())
            .map_err(|error| js_error(error.to_string()))?;
        Ok(segment_endpoints(&result))
    }
}
