//! Complete, source-indexed 3D hulls for browser GPU consumers.
use crater::convex::{
    ConvexHull3d, ConvexHull3dDimension, ConvexHullOptions, DuplicatePointPolicy,
    InputPointDisposition, NonFinitePointPolicy,
};
use crater::gpu_convex::{
    GpuHullOutput, GpuOwnedCompleteResidentHullBuilder, GpuResidentHullBuilder,
};
use js_sys::{Float32Array, Float64Array, Object, Reflect, Uint32Array};
use wasm_bindgen::prelude::*;

use crate::{gpu_queries::WasmGpuQueryDevice, js_error};

#[wasm_bindgen(js_class = GpuQueryDevice)]
impl WasmGpuQueryDevice {
    /// Creates a reusable whole-cloud hull builder on this device.
    #[wasm_bindgen(js_name = prepareCompleteHull)]
    pub fn prepare_complete_hull(&self) -> Result<WasmCompleteHullBuilder, JsValue> {
        let builder =
            GpuResidentHullBuilder::new(self.device()).map_err(|e| js_error(e.to_string()))?;
        Ok(WasmCompleteHullBuilder(builder.into_complete_resident()))
    }
}

#[wasm_bindgen(js_name = CompleteHullBuilder)]
pub struct WasmCompleteHullBuilder(GpuOwnedCompleteResidentHullBuilder);

#[wasm_bindgen(js_class = CompleteHullBuilder)]
impl WasmCompleteHullBuilder {
    /// Takes flat binary32 XYZ coordinates. The default policies reject
    /// nonfinite coordinates and retain the first of geometrically equal rows.
    #[wasm_bindgen(js_name = hull3d)]
    pub async fn hull_3d(
        &self,
        xyz: Vec<f32>,
        ignore_nonfinite: Option<bool>,
        reject_duplicates: Option<bool>,
    ) -> Result<WasmCompleteHullResult, JsValue> {
        if xyz.len() % 3 != 0 {
            return Err(js_error(
                "complete hull requires a whole number of XYZ triples",
            ));
        }
        let options = ConvexHullOptions {
            non_finite: if ignore_nonfinite.unwrap_or(false) {
                NonFinitePointPolicy::Ignore
            } else {
                NonFinitePointPolicy::Reject
            },
            duplicates: if reject_duplicates.unwrap_or(false) {
                DuplicatePointPolicy::Reject
            } else {
                DuplicatePointPolicy::MergeKeepFirst
            },
        };
        let points: &[[f32; 3]] = bytemuck::cast_slice(&xyz);
        self.0
            .hull_3d(points, options)
            .await
            .map(WasmCompleteHullResult)
            .map_err(|e| js_error(e.to_string()))
    }
}

/// An independent complete result. A resident result exposes its packed
/// storage and owning WebGPU device and queue; a host result returns null for
/// each GPU accessor. Both placements support materialize().
#[wasm_bindgen(js_name = CompleteHullResult)]
pub struct WasmCompleteHullResult(GpuHullOutput);

#[wasm_bindgen(js_class = CompleteHullResult)]
impl WasmCompleteHullResult {
    #[wasm_bindgen(getter, js_name = isResident)]
    pub fn is_resident(&self) -> bool {
        matches!(&self.0, GpuHullOutput::Resident(_))
    }

    #[wasm_bindgen(getter, js_name = inputCount)]
    pub fn input_count(&self) -> usize {
        match &self.0 {
            GpuHullOutput::Resident(hull) => hull.input_count(),
            GpuHullOutput::Host(hull) => hull.input_disposition.len(),
        }
    }

    /// Read-only-by-contract packed storage in the native resident hull layout.
    /// Bind a range when the complete storage exceeds a WebGPU binding limit.
    #[wasm_bindgen(getter, js_name = gpuBuffer)]
    pub fn gpu_buffer(&self) -> JsValue {
        match &self.0 {
            GpuHullOutput::Resident(hull) => hull
                .buffer()
                .as_webgpu()
                .map_or(JsValue::NULL, |v| v.clone().into()),
            GpuHullOutput::Host(_) => JsValue::NULL,
        }
    }

    #[wasm_bindgen(getter, js_name = gpuDevice)]
    pub fn gpu_device(&self) -> JsValue {
        match &self.0 {
            GpuHullOutput::Resident(hull) => hull
                .device()
                .as_webgpu()
                .map_or(JsValue::NULL, |v| v.clone().into()),
            GpuHullOutput::Host(_) => JsValue::NULL,
        }
    }

    #[wasm_bindgen(getter, js_name = gpuQueue)]
    pub fn gpu_queue(&self) -> JsValue {
        match &self.0 {
            GpuHullOutput::Resident(hull) => hull
                .queue()
                .as_webgpu()
                .map_or(JsValue::NULL, |v| v.clone().into()),
            GpuHullOutput::Host(_) => JsValue::NULL,
        }
    }

    /// Returns ordered positions, triangles, vertexSources, triangleFacets,
    /// facetOffsets, facetVertices, facetSourcePoints, facetTriangleRanges,
    /// dimension and planarNormal. inputDispositions stores (tag, index)
    /// pairs: 0 hull vertex, 1 interior, 2 duplicate of source, 3 ignored.
    pub async fn materialize(&self) -> Result<JsValue, JsValue> {
        match &self.0 {
            GpuHullOutput::Host(hull) => rich_hull(hull),
            GpuHullOutput::Resident(hull) => {
                let rich = hull
                    .materialize()
                    .await
                    .map_err(|e| js_error(e.to_string()))?;
                rich_hull(&rich)
            }
        }
    }
}

fn rich_hull(hull: &ConvexHull3d) -> Result<JsValue, JsValue> {
    let object = Object::new();
    let set = |name: &str, value: JsValue| Reflect::set(&object, &JsValue::from_str(name), &value);
    let dimension = match hull.dimension() {
        ConvexHull3dDimension::Empty => "empty",
        ConvexHull3dDimension::Point => "point",
        ConvexHull3dDimension::Segment => "segment",
        ConvexHull3dDimension::Planar => "planar",
        ConvexHull3dDimension::Volume => "volume",
    };
    set("dimension", JsValue::from_str(dimension))?;
    let positions: &[f32] = bytemuck::cast_slice(hull.vertices());
    let triangles: &[u32] = hull
        .mesh()
        .map_or(&[][..], |m| bytemuck::cast_slice(m.triangles()));
    set("positions", Float32Array::from(positions).into())?;
    set("triangles", Uint32Array::from(triangles).into())?;
    let vertex_sources: Vec<u32> = hull.vertex_sources.iter().map(|&i| i as u32).collect();
    set(
        "vertexSources",
        Uint32Array::from(vertex_sources.as_slice()).into(),
    )?;
    set(
        "triangleFacets",
        Uint32Array::from(hull.triangle_facets.as_slice()).into(),
    )?;
    let dispositions: Vec<[u32; 2]> = hull
        .input_disposition
        .iter()
        .map(|d| match *d {
            InputPointDisposition::HullVertex(i) => [0, i],
            InputPointDisposition::NotHullVertex => [1, 0],
            InputPointDisposition::DuplicateOf(i) => [2, i as u32],
            InputPointDisposition::IgnoredNonFinite => [3, 0],
        })
        .collect();
    let packed: &[u32] = bytemuck::cast_slice(&dispositions);
    set("inputDispositions", Uint32Array::from(packed).into())?;

    let mut offsets = Vec::with_capacity(hull.facets.len() + 1);
    let mut vertices = Vec::new();
    let mut sources = Vec::new();
    let mut ranges = Vec::with_capacity(hull.facets.len());
    offsets.push(0);
    for facet in &hull.facets {
        vertices.extend_from_slice(&facet.vertices);
        sources.extend(facet.source_points.iter().map(|&i| i as u32));
        offsets.push(vertices.len() as u32);
        ranges.push([facet.triangles.start as u32, facet.triangles.end as u32]);
    }
    let packed_ranges: &[u32] = bytemuck::cast_slice(&ranges);
    set("facetOffsets", Uint32Array::from(offsets.as_slice()).into())?;
    set(
        "facetVertices",
        Uint32Array::from(vertices.as_slice()).into(),
    )?;
    set(
        "facetSourcePoints",
        Uint32Array::from(sources.as_slice()).into(),
    )?;
    set(
        "facetTriangleRanges",
        Uint32Array::from(packed_ranges).into(),
    )?;
    let normal = hull
        .planar_normal
        .map_or(JsValue::NULL, |p| Float64Array::from(p.as_slice()).into());
    set("planarNormal", normal)?;
    Ok(object.into())
}
