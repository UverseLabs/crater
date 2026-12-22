//! The preview performs exact arrangement analysis on the host. The GPU
//! selects, winds, compacts and emits the requested shell from these labels.
use super::{js_error, mesh_from_flat_buffers};
use crater::{DomainFaceSide, MeshDomainOptions, decompose_mesh_domains};
use wasm_bindgen::prelude::*;

#[wasm_bindgen(js_name = siteDomainPlan)]
pub fn site_domain_plan(
    positions: Vec<f32>,
    indices: Vec<u32>,
    face: u32,
    side: &str,
) -> Result<Vec<u32>, JsValue> {
    let mesh = mesh_from_flat_buffers(positions, indices, "domain arrangement")?;
    let domains = decompose_mesh_domains(&mesh, MeshDomainOptions::default())
        .map_err(|e| js_error(e.to_string()))?;
    let id = match side {
        "forward" => domains.domain_of(face, DomainFaceSide::Forward),
        "reversed" => domains.domain_of(face, DomainFaceSide::Reversed),
        "outer" => domains.outer_domain(),
        _ => return Err(js_error("expected forward, reversed or outer")),
    }
    .ok_or_else(|| js_error("the selected domain is unavailable"))?;
    // One 64-lane workgroup handles both orientations of each chamber face.
    // Size the result without constructing either output array on the host.
    if mesh.vertex_count() > 32 || mesh.triangles().len() > 32 {
        return Err(js_error("GPU preview unavailable: This arrangement needs more than one workgroup."));
    }
    let faces = domains.side_count(id).ok_or_else(|| js_error("the selected domain is unavailable"))?;
    let mut keys = 0_u64;
    let mut plan = vec![id, domains.domain_count(), faces as u32, 0];
    for (face_labels, triangle) in domains.labels().iter().zip(mesh.triangles()) {
        for (side, label) in [face_labels.reversed, face_labels.forward].into_iter().enumerate() {
            plan.push(label);
            if label == id {
                for &vertex in triangle {
                    keys |= 1_u64 << (vertex * 2 + side as u32);
                }
            }
        }
    }
    plan[3] = keys.count_ones();
    Ok(plan)
}
