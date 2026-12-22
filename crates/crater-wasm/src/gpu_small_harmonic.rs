//! Device-resident binary64 displacements for small prepared harmonic systems.
use std::sync::Arc;

use crater::deformation::{
    DeformationConstraints, DeformationWeighting, MeshDeformationOptions, MeshDeformationReport,
    PreparedMeshDeformation,
};
use crater::gpu_deformation::{GpuSmallHarmonicResult, GpuSmallHarmonicSolver};
use js_sys::{Object, Reflect, Uint32Array};
use wasm_bindgen::prelude::*;

use crate::{
    WasmMeshBuffers, WasmMeshResource, gpu_queries::WasmGpuQueryDevice, js_error,
    site_ops::deformation_handles,
};

fn error(e: impl std::fmt::Display) -> JsValue {
    js_error(e.to_string())
}

#[wasm_bindgen(js_class=GpuQueryDevice)]
impl WasmGpuQueryDevice {
    /// Same default small solve with the live viewer's submission schedule.
    #[wasm_bindgen(js_name=preparePreviewSmallHarmonic)]
    pub async fn prepare_preview_small_harmonic(
        &self,
        mesh: &WasmMeshResource,
    ) -> Result<WasmSmallHarmonic, JsValue> {
        let prepared = PreparedMeshDeformation::new(&mesh.mesh, MeshDeformationOptions::default())
            .map_err(error)?;
        let solver = self.device().preview_small_harmonic_solver().await.map_err(error)?;
        Ok(WasmSmallHarmonic {
            prepared: Arc::new(prepared),
            solver,
            channel_mask: mesh.channel_mask,
        })
    }

    /// Prepare an indexed mesh with the ordinary harmonic options. Optional
    /// arguments override the weighting, iteration cap and residual tolerances.
    #[wasm_bindgen(js_name=prepareSmallHarmonic)]
    pub async fn prepare_small_harmonic(
        &self,
        mesh: &WasmMeshResource,
        inverse_length: Option<bool>,
        maximum_iterations: Option<u32>,
        relative_tolerance: Option<f64>,
        absolute_tolerance: Option<f64>,
    ) -> Result<WasmSmallHarmonic, JsValue> {
        let mut options = MeshDeformationOptions::default();
        if inverse_length == Some(true) {
            options.weighting = DeformationWeighting::InverseSourceEdgeLength;
        }
        if let Some(n) = maximum_iterations {
            options.maximum_iterations = n;
        }
        if let Some(t) = relative_tolerance {
            options.relative_tolerance = t;
        }
        if let Some(t) = absolute_tolerance {
            options.absolute_tolerance = t;
        }
        let prepared = PreparedMeshDeformation::new(&mesh.mesh, options).map_err(error)?;
        let solver = self.device().small_harmonic_solver().await.map_err(error)?;
        Ok(WasmSmallHarmonic {
            prepared: Arc::new(prepared),
            solver,
            channel_mask: mesh.channel_mask,
        })
    }
}

#[wasm_bindgen(js_name=SmallHarmonic)]
pub struct WasmSmallHarmonic {
    prepared: Arc<PreparedMeshDeformation>,
    solver: GpuSmallHarmonicSolver,
    channel_mask: u32,
}

#[wasm_bindgen(js_class=SmallHarmonic)]
impl WasmSmallHarmonic {
    /// Returns undefined when more than 2047 active free vertices are requested.
    #[wasm_bindgen(js_name=tryDeform)]
    pub async fn try_deform(
        &self,
        handles: Vec<u32>,
        targets: Vec<f32>,
        free_vertices: Option<Vec<u32>>,
    ) -> Result<Option<WasmSmallHarmonicResult>, JsValue> {
        let handles = deformation_handles(&handles, &targets)?;
        let constraints = DeformationConstraints {
            handles: &handles,
            free_vertices: free_vertices.as_deref(),
        };
        Ok(self
            .solver
            .try_deform(self.prepared.clone(), constraints)
            .await
            .map_err(error)?
            .map(|result| WasmSmallHarmonicResult {
                result,
                channel_mask: self.channel_mask,
            }))
    }
}

#[wasm_bindgen(js_name=SmallHarmonicResult)]
pub struct WasmSmallHarmonicResult {
    result: GpuSmallHarmonicResult,
    channel_mask: u32,
}

#[wasm_bindgen(js_class=SmallHarmonicResult)]
impl WasmSmallHarmonicResult {
    #[wasm_bindgen(getter)]
    pub fn device(&self) -> Result<JsValue, JsValue> {
        self.result
            .device()
            .as_webgpu()
            .map(|v| v.clone().into())
            .ok_or_else(|| js_error("WebGPU device required"))
    }
    /// Three binary64 high/low u32 pairs per solved vertex, starting at offset zero.
    #[wasm_bindgen(getter,js_name=displacementBuffer)]
    pub fn buffer(&self) -> Result<JsValue, JsValue> {
        self.result
            .displacement_buffer()
            .as_webgpu()
            .map(|v| v.clone().into())
            .ok_or_else(|| js_error("WebGPU buffer required"))
    }
    #[wasm_bindgen(getter,js_name=displacementBytes)]
    pub fn bytes(&self) -> f64 {
        self.result.displacement_bytes() as f64
    }
    #[wasm_bindgen(getter, js_name = solvedFreeVertices)]
    pub fn solved_free_vertices(&self) -> Uint32Array {
        Uint32Array::from(self.result.solved_free_vertices())
    }
    #[wasm_bindgen(getter,js_name=completedIterations)]
    pub fn iterations(&self) -> u32 {
        self.result.completed_iterations()
    }
    #[wasm_bindgen(getter)]
    pub fn converged(&self) -> bool {
        self.result.converged()
    }
    #[wasm_bindgen(getter,js_name=finalResidualNorm)]
    pub fn residual(&self) -> f64 {
        self.result.final_residual_norm()
    }
    /// Consume the resident handle, producing attribute-complete MeshBuffers and report.
    pub async fn download(self) -> Result<JsValue, JsValue> {
        let result = self.result.download().await.map_err(error)?;
        let out = Object::new();
        let buffers = WasmMeshBuffers::from_mesh(&result.mesh, self.channel_mask)?;
        set(&out, "mesh", JsValue::from(buffers))?;
        set(&out, "report", report_object(&result.report)?)?;
        Ok(out.into())
    }
}

fn set(o: &Object, k: &str, v: impl Into<JsValue>) -> Result<(), JsValue> {
    Reflect::set(o, &k.into(), &v.into()).map(|_| ())
}

fn topology(r: &crater::TopologyReport) -> Result<JsValue, JsValue> {
    let o = Object::new();
    for (k, v) in [
        ("vertexCount", r.vertex_count),
        ("triangleCount", r.triangle_count),
        ("degenerateTriangles", r.degenerate_triangles),
        ("boundaryEdges", r.boundary_edges),
        ("nonManifoldEdges", r.non_manifold_edges),
        ("orientationConflicts", r.orientation_conflicts),
        ("unreferencedVertices", r.unreferenced_vertices),
    ] {
        set(&o, k, v as f64)?;
    }
    set(&o, "signedVolume", r.signed_volume)?;
    Ok(o.into())
}

fn report_object(r: &MeshDeformationReport) -> Result<JsValue, JsValue> {
    let o = Object::new();
    set(&o, "topologyBefore", topology(&r.topology_before)?)?;
    set(&o, "topologyAfter", topology(&r.topology_after)?)?;
    set(
        &o,
        "weighting",
        match r.weighting {
            DeformationWeighting::Uniform => "uniform",
            DeformationWeighting::InverseSourceEdgeLength => "inverseSourceEdgeLength",
        },
    )?;
    for (k, v) in [
        ("handleCount", r.handle_count),
        ("requestedFreeVertices", r.requested_free_vertices),
        ("solvedFreeVertices", r.solved_free_vertices),
        (
            "unchangedUnanchoredVertices",
            r.unchanged_unanchored_vertices,
        ),
        ("movedVertices", r.moved_vertices),
    ] {
        set(&o, k, v as f64)?;
    }
    set(
        &o,
        "requestedMaximumIterations",
        r.requested_maximum_iterations,
    )?;
    set(&o, "completedIterations", r.completed_iterations)?;
    set(&o, "converged", r.converged)?;
    set(&o, "initialResidualNorm", r.initial_residual_norm)?;
    set(&o, "finalResidualNorm", r.final_residual_norm)?;
    set(&o, "maximumDisplacement", r.maximum_displacement)?;
    set(&o, "maximumHandleError", r.maximum_handle_error)?;
    let provenance = Object::new();
    set(
        &provenance,
        "identityVertexMap",
        r.provenance.identity_vertex_map,
    )?;
    set(
        &provenance,
        "identityTriangleMap",
        r.provenance.identity_triangle_map,
    )?;
    set(
        &provenance,
        "handleVertices",
        Uint32Array::from(r.provenance.handle_vertices.as_slice()),
    )?;
    set(
        &provenance,
        "solvedFreeVertices",
        Uint32Array::from(r.provenance.solved_free_vertices.as_slice()),
    )?;
    set(&o, "provenance", provenance)?;
    Ok(o.into())
}
