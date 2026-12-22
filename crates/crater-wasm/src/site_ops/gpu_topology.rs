//! GPU paths for the topology previews. CPU and GPU use the same options and
//! pack their results with the same site helpers.
use super::{
    err, mesh_from_flat_buffers, mesh_object, repair_diagnosis_object, repair_object,
    repair_preview_options, soup_mesh, soup_options,
};
use crate::{gpu_queries::WasmGpuQueryDevice, js_error};
use crater::{
    Mat4, OrientationOptions,
    gpu_adjacency::GpuPreparedAdjacency,
    gpu_asset::GpuMeshAsset,
    gpu_cleanup::GpuPreparedMeshCleanup,
    gpu_orientation::GpuPreparedOrientation,
    gpu_creases::GpuPreparedCreases,
    gpu_mesh_ops::{
        GpuMeshCopyEngine, GpuMeshCopyInstance, GpuMeshCopyOptions, GpuResidentMeshCopy,
    },
    gpu_repair::GpuMeshRepair,
    repair::{RepairResourceLimits, SelfIntersectionPolicy},
};
use js_sys::Uint32Array;
use wasm_bindgen::prelude::*;

fn decline(reason: &str) -> JsValue {
    js_error(format!("GPU preview unavailable: {reason}"))
}

/// Fenced device-side output. Buffer clones retain their WebGPU storage
/// while the renderer is drawing, without copying the geometry to the host.
#[wasm_bindgen(js_name = SiteTopologyBuffers)]
pub struct WasmSiteTopologyBuffers {
    buffers: Vec<wgpu::Buffer>,
    count: u32,
    extra: u32,
}

#[wasm_bindgen(js_class = SiteTopologyBuffers)]
impl WasmSiteTopologyBuffers {
    #[wasm_bindgen(getter)]
    pub fn count(&self) -> u32 { self.count }

    #[wasm_bindgen(getter)]
    pub fn extra(&self) -> u32 { self.extra }

    pub fn buffer(&self, index: u32) -> Result<JsValue, JsValue> {
        self.buffers.get(index as usize).and_then(|buffer| buffer.as_webgpu())
            .cloned().map(JsValue::from)
            .ok_or_else(|| js_error("missing WebGPU topology buffer"))
    }
}

impl WasmGpuQueryDevice {
    async fn site_adjacency_plan(
        &self, vertex_count: u32, indices: &[u32],
    ) -> Result<GpuPreparedAdjacency, JsValue> {
        if indices.is_empty() {
            return Err(decline("Leave some faces to build GPU adjacency."));
        }
        let triangles = bytemuck::try_cast_slice::<u32, [u32; 3]>(indices)
            .map_err(|_| js_error("adjacency needs triangle triples"))?;
        self.device().prepare_adjacency(vertex_count, triangles, indices.len() as u32)
            .await.map_err(err)
    }

    fn site_orientation_plan(
        &self, positions: Vec<f32>, indices: Vec<u32>,
    ) -> Result<GpuPreparedOrientation, JsValue> {
        let mesh = mesh_from_flat_buffers(positions, indices, "orientation input")?;
        let asset = self.device().prepare_mesh(&mesh).map_err(err)?;
        self.device().prepare_orientation(&asset, OrientationOptions::default()).map_err(err)
    }

    fn site_cleanup_plan(&self, positions: Vec<f32>) -> Result<GpuPreparedMeshCleanup, JsValue> {
        let soup = soup_mesh(&positions)?;
        self.device().prepare_mesh_cleanup(&soup).map_err(err)
    }
}

#[wasm_bindgen(js_class = GpuQueryDevice)]
impl WasmGpuQueryDevice {
    /// Edges, paired-word CSR offsets, incident face IDs. Counts: edges, uses.
    #[wasm_bindgen(js_name = siteAdjacencyResident)]
    pub async fn site_adjacency_resident(
        &self, vertex_count: u32, indices: Vec<u32>,
    ) -> Result<WasmSiteTopologyBuffers, JsValue> {
        let mut plan = self.site_adjacency_plan(vertex_count, &indices).await?;
        let mut out = plan.compute_resident().map_err(err)?;
        out.wait_retain().await.map_err(err)?;
        let (count, extra) = out.counts().map_err(err)?;
        if extra as usize != indices.len() || count > extra {
            return Err(js_error("incomplete GPU adjacency result"));
        }
        let (edges, offsets, faces) = out.buffers().map_err(err)?;
        Ok(WasmSiteTopologyBuffers {
            buffers: vec![edges.clone(), offsets.clone(), faces.clone()], count, extra,
        })
    }

    /// Oriented triangles and region/flip words. Counts: faces, flipped faces.
    #[wasm_bindgen(js_name = siteOrientationResident)]
    pub async fn site_orientation_resident(
        &self, positions: Vec<f32>, indices: Vec<u32>,
    ) -> Result<WasmSiteTopologyBuffers, JsValue> {
        let mut plan = self.site_orientation_plan(positions, indices)?;
        let count = plan.triangle_count() as u32;
        let mut out = plan.orient_resident().map_err(err)?;
        let summary = out.wait_retain().await.map_err(err)?;
        if summary.cpu_fallback {
            return Err(decline("This orientation needs the CPU. Try another mesh."));
        }
        Ok(WasmSiteTopologyBuffers {
            buffers: vec![out.triangles_buffer().clone(), out.provenance_buffer().clone()],
            count, extra: summary.flipped_triangle_count as u32,
        })
    }

    /// Packed xyz, triangle indices and source triangle IDs. Counts: faces, vertices.
    #[wasm_bindgen(js_name = siteCleanupResident)]
    pub async fn site_cleanup_resident(
        &self, positions: Vec<f32>,
    ) -> Result<WasmSiteTopologyBuffers, JsValue> {
        let mut plan = self.site_cleanup_plan(positions)?;
        let mut out = plan.cleanup_resident(soup_options()).map_err(err)?;
        let counts = out.wait_retain().await.map_err(err)?;
        Ok(WasmSiteTopologyBuffers {
            buffers: vec![
                out.vertex_buffer().clone(), out.triangle_buffer().clone(),
                out.triangle_source_buffer().clone(),
            ],
            count: counts.triangle_count as u32, extra: counts.vertex_count as u32,
        })
    }

    /// Each bite changes the entire index input. Upload it and build all edge
    /// uses inside the call, then pick exactly the one-use edges in key order.
    #[wasm_bindgen(js_name = siteBoundaryEdges)]
    pub async fn site_boundary_edges(
        &self,
        vertex_count: u32,
        indices: Vec<u32>,
    ) -> Result<Uint32Array, JsValue> {
        let mut plan = self.site_adjacency_plan(vertex_count, &indices).await?;
        let csr = plan.compute_resident().map_err(err)?.download().await.map_err(err)?;
        if csr.face_ids.len() != indices.len() || csr.offsets.len() != csr.edges.len() + 1 {
            return Err(js_error("incomplete GPU adjacency result"));
        }
        let mut pairs = Vec::new();
        for (edge, offsets) in csr.edges.iter().zip(csr.offsets.windows(2)) {
            if offsets[1] == offsets[0] + 1 {
                pairs.extend_from_slice(edge);
            }
        }
        Ok(Uint32Array::from(pairs.as_slice()))
    }

    /// Reuse only immutable source data. The normal/measurement previews
    /// update positions on their own separate asset.
    #[wasm_bindgen(js_name = prepareSiteCreases)]
    pub fn prepare_site_creases(
        &self,
        positions: Vec<f32>,
        indices: Vec<u32>,
    ) -> Result<WasmSiteCreases, JsValue> {
        let mesh = mesh_from_flat_buffers(positions, indices, "crease input")?;
        let asset = self.device().prepare_mesh(&mesh).map_err(err)?;
        let plan = self.device().prepare_creases(&asset).map_err(err)?;
        Ok(WasmSiteCreases { plan, _asset: asset })
    }

    #[wasm_bindgen(js_name = siteOrientation)]
    pub async fn site_orientation(
        &self,
        positions: Vec<f32>,
        indices: Vec<u32>,
    ) -> Result<Uint32Array, JsValue> {
        let mut plan = self.site_orientation_plan(positions, indices)?;
        let n = plan.triangle_count();
        let output = plan.orient_resident().map_err(err)?.download().await.map_err(err)?;
        if output.summary.cpu_fallback {
            return Err(decline("This orientation needs the CPU. Try another mesh."));
        }
        let flipped: Vec<u32> = output.provenance.iter().enumerate()
            .filter_map(|(face, p)| p.flipped.then_some(face as u32)).collect();
        if output.provenance.len() != n || output.triangles.len() != n
            || output.summary.flipped_triangle_count != flipped.len()
        {
            return Err(js_error("incomplete GPU orientation result"));
        }
        Ok(Uint32Array::from(flipped.as_slice()))
    }

    #[wasm_bindgen(js_name = siteCleanup)]
    pub async fn site_cleanup(&self, positions: Vec<f32>) -> Result<JsValue, JsValue> {
        let mut plan = self.site_cleanup_plan(positions)?;
        let cleaned = plan.cleanup_resident(soup_options()).map_err(err)?
            .download().await.map_err(err)?;
        mesh_object(&cleaned)
    }

    #[wasm_bindgen(js_name = prepareSiteInstances)]
    pub async fn prepare_site_instances(
        &self,
        positions: Vec<f32>,
        indices: Vec<u32>,
    ) -> Result<WasmSiteInstances, JsValue> {
        let mesh = mesh_from_flat_buffers(positions, indices, "instance input")?;
        let asset = self.device().prepare_mesh(&mesh).map_err(err)?;
        let engine = GpuMeshCopyEngine::new(self.device().clone()).await.map_err(err)?;
        Ok(WasmSiteInstances { engine, asset })
    }

    #[wasm_bindgen(js_name = prepareSiteRepair)]
    pub fn prepare_site_repair(&self) -> Result<WasmSiteRepair, JsValue> {
        let mut plan = self.device().mesh_repair().map_err(err)?;
        // Even a small example must go through the certified GPU diagnoses.
        plan.set_cpu_below_triangles(0);
        Ok(WasmSiteRepair { plan })
    }
}

#[wasm_bindgen(js_name = SiteCreases)]
pub struct WasmSiteCreases {
    plan: GpuPreparedCreases,
    _asset: GpuMeshAsset,
}

#[wasm_bindgen(js_class = SiteCreases)]
impl WasmSiteCreases {
    /// Packed crease pairs, valid until the next extraction on this plan.
    /// The worker snapshots the active range on-device before the next call.
    #[wasm_bindgen(js_name = extractResident)]
    pub async fn extract_resident(
        &mut self, degrees: f64,
    ) -> Result<WasmSiteTopologyBuffers, JsValue> {
        let mut out = self.plan.extract_resident(degrees.to_radians()).map_err(err)?;
        let count = out.wait_retain().await.map_err(err)?;
        Ok(WasmSiteTopologyBuffers {
            buffers: vec![out.buffer().clone()], count, extra: 0,
        })
    }

    pub async fn extract(&mut self, degrees: f64) -> Result<Uint32Array, JsValue> {
        let pairs = self.plan.extract_resident(degrees.to_radians()).map_err(err)?
            .download().await.map_err(err)?;
        Ok(Uint32Array::from(bytemuck::cast_slice::<[u32; 2], u32>(&pairs)))
    }
}

#[wasm_bindgen(js_name = SiteInstances)]
pub struct WasmSiteInstances {
    engine: GpuMeshCopyEngine,
    asset: GpuMeshAsset,
}

#[wasm_bindgen(js_class = SiteInstances)]
impl WasmSiteInstances {
    /// Both modes dispatch exactly this concatenation. Keep its buffer lease
    /// until the renderer releases it or the complete readback is finished.
    pub async fn run(&self, transforms: Vec<f32>) -> Result<WasmSiteInstanceMesh, JsValue> {
        let matrices = bytemuck::try_cast_slice::<f32, [f32; 16]>(&transforms)
            .map_err(|_| js_error("expected column-major instance matrices"))?;
        let instances: Vec<_> = matrices.iter()
            .map(|m| GpuMeshCopyInstance::all(&self.asset, Mat4::from_cols_array(m)))
            .collect();
        let mut output = self.engine
            .copy_instances_resident(&instances, GpuMeshCopyOptions::default()).map_err(err)?;
        output.wait().await.map_err(err)?;
        Ok(WasmSiteInstanceMesh { output })
    }
}

#[wasm_bindgen(js_name = SiteInstanceMesh)]
pub struct WasmSiteInstanceMesh {
    output: GpuResidentMeshCopy,
}

#[wasm_bindgen(js_class = SiteInstanceMesh)]
impl WasmSiteInstanceMesh {
    #[wasm_bindgen(getter, js_name = vertexCount)]
    pub fn vertex_count(&self) -> u32 {
        self.output.vertex_count() as u32
    }

    #[wasm_bindgen(getter, js_name = triangleCount)]
    pub fn triangle_count(&self) -> u32 {
        self.output.triangle_count() as u32
    }

    #[wasm_bindgen(getter, js_name = positionBuffer)]
    pub fn position_buffer(&self) -> Result<JsValue, JsValue> {
        self.output.position_buffer().as_webgpu().cloned().map(JsValue::from)
            .ok_or_else(|| js_error("missing WebGPU instance positions"))
    }

    #[wasm_bindgen(getter, js_name = indexBuffer)]
    pub fn index_buffer(&self) -> Result<JsValue, JsValue> {
        self.output.index_buffer().as_webgpu().cloned().map(JsValue::from)
            .ok_or_else(|| js_error("missing WebGPU instance indices"))
    }
}

#[wasm_bindgen(js_name = SiteRepair)]
pub struct WasmSiteRepair {
    plan: GpuMeshRepair,
}

#[wasm_bindgen(js_class = SiteRepair)]
impl WasmSiteRepair {
    /// The library keeps sequential predicates and mesh mutation on the host.
    /// Reject a whole CPU diagnosis instead of recording it as GPU work.
    pub async fn diagnose(
        &mut self,
        positions: Vec<f32>,
        indices: Vec<u32>,
    ) -> Result<JsValue, JsValue> {
        let mesh = mesh_from_flat_buffers(positions, indices, "repair input")?;
        let before = self.plan.diagnosis_counts().0;
        let fallback = self.plan.cpu_diagnosis_count();
        let result = self.plan
            .diagnose(&mesh, SelfIntersectionPolicy::Diagnose, RepairResourceLimits::default())
            .await.map_err(err)?;
        if self.plan.diagnosis_counts().0 == before || self.plan.cpu_diagnosis_count() != fallback
            || self.plan.host_pair_decisions() == usize::MAX
        {
            return Err(decline("This diagnosis needs the CPU. Try another mesh."));
        }
        repair_diagnosis_object(&result)
    }

    pub async fn repair(
        &mut self,
        positions: Vec<f32>,
        indices: Vec<u32>,
    ) -> Result<JsValue, JsValue> {
        let mesh = mesh_from_flat_buffers(positions, indices, "repair input")?;
        let before = self.plan.diagnosis_counts().0;
        let fallback = self.plan.cpu_diagnosis_count();
        let repairs = self.plan.cpu_repair_count();
        let result = self.plan.repair(&mesh, repair_preview_options()).await.map_err(err)?;
        if self.plan.diagnosis_counts().0 == before || self.plan.cpu_diagnosis_count() != fallback
            || self.plan.cpu_repair_count() != repairs
        {
            return Err(decline("This repair needs the CPU. Try another mesh."));
        }
        repair_object(&result)
    }
}
