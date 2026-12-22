use super::{err, site_polygon, site_polygon_result, site_refinement};
use crater::triangulation::preview_regions;
use js_sys::{Function, Promise, Uint32Array};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;

#[wasm_bindgen(js_name = siteTriangulateRegions)]
pub async fn site_triangulate_regions(
    vertices: Vec<f64>,
    ring_sizes: Vec<u32>,
    refine: bool,
    min_angle_degrees: f64,
    max_triangle_area: f64,
    region_kernel: Function,
) -> Result<JsValue, JsValue> {
    let polygon = site_polygon(&vertices, &ring_sizes)?;
    let classify = move |graph: Vec<u32>| async move {
        let fail = |_: JsValue| "GPU preview unavailable: Region selection failed on this device.".to_owned();
        let input = Uint32Array::from(graph.as_slice());
        let promise = region_kernel.call1(&JsValue::UNDEFINED, &input).map_err(fail)?;
        let result = JsFuture::from(Promise::resolve(&promise)).await.map_err(fail)?;
        Ok(result.dyn_into::<Uint32Array>().map_err(fail)?.to_vec())
    };
    if refine {
        let options = site_refinement(min_angle_degrees, max_triangle_area);
        let output = preview_regions::refine(&polygon, &options, classify)
            .await
            .map_err(err)?;
        let added = output.quality.segment_steiner_vertices + output.quality.interior_steiner_vertices;
        site_polygon_result(
            output.vertices,
            output.triangles,
            added,
            output.quality.actual_min_angle_degrees,
        )
    } else {
        let output = preview_regions::contour(&polygon, classify).await.map_err(err)?;
        site_polygon_result(output.vertices, output.triangles, 0, f64::NAN)
    }
}
