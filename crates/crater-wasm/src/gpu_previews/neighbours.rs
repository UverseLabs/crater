//! Fenced Euclidean neighbourhood rows for the site's direct overlay.
use super::{NeighborhoodLimits, NeighborhoodOptions, WasmGpuNeighbourhoods, busy, shown};
use wasm_bindgen::prelude::*;

#[wasm_bindgen(js_class = GpuNeighbourhoods)]
impl WasmGpuNeighbourhoods {
    /// Packed words and their two offset tables. These are scratch buffers
    /// borrowed until the next query on this index. Consume them immediately.
    #[wasm_bindgen(js_name = idsResident)]
    pub async fn ids_resident(&self, radius: f64) -> Result<WasmNeighbourRows, JsValue> {
        let mut gpu = busy(&self.gpu)?;
        let result = self.index
            .all_euclidean_neighbor_ids_gpu_resident(
                &mut *gpu, radius, NeighborhoodOptions::default(), NeighborhoodLimits::default(),
            )
            .await
            .map_err(shown)?;
        let buffers = result.buffers().map(|(offsets, words, rows)| {
            [offsets.clone(), words.clone(), rows.clone()]
        });
        Ok(WasmNeighbourRows { entries: result.entry_count() as u32, buffers })
    }
}

#[wasm_bindgen(js_name = GpuNeighbourRows)]
pub struct WasmNeighbourRows {
    entries: u32,
    buffers: Option<[wgpu::Buffer; 3]>,
}

#[wasm_bindgen(js_class = GpuNeighbourRows)]
impl WasmNeighbourRows {
    #[wasm_bindgen(getter)]
    pub fn entries(&self) -> u32 {
        self.entries
    }

    /// Empty for an empty result, otherwise entry offsets, word offsets,
    /// and packed rows as documented by GpuResidentEuclideanNeighborIds.
    #[wasm_bindgen(getter)]
    pub fn buffers(&self) -> Result<js_sys::Array, JsValue> {
        let out = js_sys::Array::new();
        if let Some(buffers) = &self.buffers {
            for buffer in buffers {
                let raw = buffer.as_webgpu().ok_or_else(|| shown("neighbour rows require WebGPU"))?;
                out.push(&JsValue::from(raw.clone()));
            }
        }
        Ok(out)
    }
}
