//! The opt-in complete plane split. An owned output can outlive its asset.
use super::{AssetState, WasmGpuMeshAsset, borrow, gpu_error, js_error};
use crater::gpu_split::{GpuOwnedPlaneSplit, GpuPreparedSplitMeshes};
use crater::{PlaneSplitOptions, SliceOptions};
use js_sys::{Float32Array, Float64Array, Object, Reflect, Uint32Array};
use std::{cell::RefCell, rc::Rc};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::future_to_promise;

#[wasm_bindgen(js_class = GpuMeshAsset)]
impl WasmGpuMeshAsset {
    /// Prepares the device kernels for both split meshes, face provenance, and the full contour.
    #[wasm_bindgen(js_name = prepareSplitMeshes)]
    pub fn prepare_split_meshes(&self) -> Result<WasmPreparedSplitMeshes, JsValue> {
        let state = borrow(&self.state)?;
        let prepared = self
            .device
            .prepare_split_meshes(&state.asset)
            .map_err(gpu_error)?;
        Ok(WasmPreparedSplitMeshes {
            asset: self.state.clone(),
            prepared: Rc::new(RefCell::new(prepared)),
        })
    }
}

#[wasm_bindgen(js_name = PreparedSplitMeshes)]
pub struct WasmPreparedSplitMeshes {
    asset: Rc<RefCell<AssetState>>,
    prepared: Rc<RefCell<GpuPreparedSplitMeshes>>,
}

#[wasm_bindgen(js_class = PreparedSplitMeshes)]
impl WasmPreparedSplitMeshes {
    /// Resolves to a fenced, owned result, or null for an unsupported cut
    /// (such as cap=true, open boundaries or exhausted contour scratch).
    /// Invalid inputs and a final buffer beyond maxOutputBytes reject.
    #[wasm_bindgen(js_name = trySplitResident)]
    #[allow(clippy::too_many_arguments)]
    pub fn try_split_resident(
        &self,
        px: f64,
        py: f64,
        pz: f64,
        nx: f64,
        ny: f64,
        nz: f64,
        cap: bool,
        tolerance: Option<f64>,
        max_output_bytes: Option<f64>,
    ) -> Result<js_sys::Promise, JsValue> {
        let plane = crate::slicing::plane([px, py, pz], [nx, ny, nz])?;
        let options = PlaneSplitOptions {
            cap,
            slice: SliceOptions {
                tolerance: tolerance.unwrap_or(0.0),
                ..Default::default()
            },
            ..Default::default()
        };
        let limit = match max_output_bytes {
            None => u64::MAX,
            Some(n) if (0.0..=9_007_199_254_740_991.0).contains(&n) && n.fract() == 0.0 => n as u64,
            Some(_) => {
                return Err(js_sys::RangeError::new(
                    "maxOutputBytes must be a nonnegative safe integer",
                )
                .into());
            }
        };
        let asset = self.asset.clone();
        let prepared = self.prepared.clone();
        Ok(future_to_promise(async move {
            let asset = borrow(&asset)?;
            let mut prepared = prepared
                .try_borrow_mut()
                .map_err(|_| js_error("the GPU plane splitter is busy"))?;
            let Some(pair) = prepared
                .split(&asset.asset, plane, options)
                .map_err(gpu_error)?
            else {
                return Ok(JsValue::NULL);
            };
            Ok(match pair.retain_owned(limit).await.map_err(gpu_error)? {
                Some(output) => WasmResidentPlaneSplit(Rc::new(output)).into(),
                None => JsValue::NULL,
            })
        }))
    }
}

/// The packed storage layout is documented on GpuOwnedPlaneSplit::buffer.
/// The buffer stays valid across subsequent splits. free() releases the handle.
#[wasm_bindgen(js_name = ResidentPlaneSplit)]
pub struct WasmResidentPlaneSplit(Rc<GpuOwnedPlaneSplit>);

#[wasm_bindgen(js_class = ResidentPlaneSplit)]
impl WasmResidentPlaneSplit {
    #[wasm_bindgen(getter)]
    pub fn device(&self) -> Result<JsValue, JsValue> {
        self.0
            .device()
            .as_webgpu()
            .map(|d| d.clone().into())
            .ok_or_else(|| js_error("plane split requires WebGPU"))
    }
    #[wasm_bindgen(getter)]
    pub fn buffer(&self) -> Result<JsValue, JsValue> {
        self.0
            .buffer()
            .as_webgpu()
            .map(|b| b.clone().into())
            .ok_or_else(|| js_error("plane split requires WebGPU"))
    }
    /// Returns both indexed sides and source triangle IDs, the ordered f64
    /// contour with its edge/face provenance and closed paths, and diagnostics.
    pub fn download(&self) -> js_sys::Promise {
        let output = self.0.clone();
        future_to_promise(async move { decode(&output.download().await.map_err(gpu_error)?) })
    }
}

fn field(object: &Object, key: &str, value: impl Into<JsValue>) -> Result<(), JsValue> {
    Reflect::set(object, &key.into(), &value.into())?;
    Ok(())
}

fn invalid() -> JsValue {
    js_error("invalid retained plane split buffer")
}

fn records<'a>(rest: &mut &'a [u32], count: u32, stride: usize) -> Result<&'a [u32], JsValue> {
    let n = (count as usize).checked_mul(stride).ok_or_else(invalid)?;
    let (records, tail) = rest.split_at_checked(n).ok_or_else(invalid)?;
    *rest = tail;
    Ok(records)
}

fn words<I: Iterator<Item = u32>>(it: I) -> Uint32Array {
    Uint32Array::from(it.collect::<Vec<_>>().as_slice())
}

fn decode(mut data: &[u32]) -> Result<JsValue, JsValue> {
    let h = records(&mut data, 1, 12)?;
    if h[4] != 0 || h[8] != h[9] || h[9].checked_add(h[10]) != Some(h[11]) {
        return Err(invalid());
    }
    let result = Object::new();
    for (key, counts) in ["negative", "positive"]
        .into_iter()
        .zip(h[..4].chunks_exact(2))
    {
        let vs = records(&mut data, counts[0], 4)?;
        let ts = records(&mut data, counts[1], 4)?;
        if ts.is_empty() {
            field(&result, key, JsValue::NULL)?;
        } else {
            let side = Object::new();
            let positions: Vec<_> = vs
                .chunks_exact(4)
                .flat_map(|r| r[..3].iter().copied().map(f32::from_bits))
                .collect();
            field(&side, "positions", Float32Array::from(positions.as_slice()))?;
            field(
                &side,
                "indices",
                words(ts.chunks_exact(4).flat_map(|r| r[..3].iter().copied())),
            )?;
            field(
                &side,
                "sourceTriangles",
                words(ts.chunks_exact(4).map(|r| r[3])),
            )?;
            field(&result, key, side)?;
        }
    }
    let pts = records(&mut data, h[8], 8)?;
    let edges = records(&mut data, h[9], 4)?;
    let paths = records(&mut data, h[10], 2)?;
    let trail = records(&mut data, h[11], 2)?;
    if !data.is_empty() {
        return Err(invalid());
    }
    let graph = Object::new();
    let positions: Vec<_> = pts
        .chunks_exact(8)
        .flat_map(|r| {
            r[2..]
                .chunks_exact(2)
                .map(|p| f64::from_bits(u64::from(p[0]) << 32 | u64::from(p[1])))
        })
        .collect();
    field(
        &graph,
        "positions",
        Float64Array::from(positions.as_slice()),
    )?;
    field(
        &graph,
        "sourceEdges",
        words(pts.chunks_exact(8).flat_map(|r| r[..2].iter().copied())),
    )?;
    field(
        &graph,
        "segments",
        words(edges.chunks_exact(4).flat_map(|r| r[..2].iter().copied())),
    )?;
    field(
        &graph,
        "sourceTriangles",
        words(edges.chunks_exact(4).map(|r| r[2])),
    )?;
    field(&graph, "closedPaths", Uint32Array::from(paths))?;
    field(&graph, "trail", Uint32Array::from(trail))?;
    for key in [
        "junctions",
        "tangents",
        "coplanarTriangles",
        "onContourEdges",
    ] {
        field(&graph, key, Uint32Array::new_with_length(0))?;
    }
    let diagnostics = Object::new();
    for (key, value) in [
        "positiveTriangles",
        "negativeTriangles",
        "crossingTriangles",
        "coplanarTriangles",
        "tangentTriangles",
    ]
    .into_iter()
    .zip([h[5], h[6], h[7], 0, 0])
    {
        field(&diagnostics, key, value)?;
    }
    field(&graph, "diagnostics", diagnostics)?;
    field(&result, "contour", graph)?;
    field(&result, "capped", false)?;
    Ok(result.into())
}
