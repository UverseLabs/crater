//! Prepared operands and device-owned buffers for certified solid Minkowski reports.
use crate::{WasmMeshBuffers, gpu_queries::WasmGpuQueryDevice, js_error};
use crater::convex::InputPointDisposition;
use crater::gpu_minkowski::{GpuConvexMinkowski, GpuMinkowskiOperand, GpuOwnedMinkowskiReport};
use crater::minkowski::{
    ConvexMinkowskiLimits, ConvexMinkowskiOperation, ConvexMinkowskiOptions, MinkowskiOperand,
    PreparedMinkowskiOperand,
};
use js_sys::{Object, Reflect, Uint32Array};
use wasm_bindgen::prelude::*;

fn error(e: impl std::fmt::Display) -> JsValue {
    js_error(e.to_string())
}

fn budget(value: Option<f64>, default: usize, name: &str) -> Result<usize, JsValue> {
    match value {
        None => Ok(default),
        Some(n) if n.is_finite() && n.fract() == 0.0 && (0.0..=u32::MAX as f64).contains(&n) => {
            Ok(n as usize)
        }
        Some(_) => Err(js_error(format!(
            "{name} must be an integer from 0 through {}",
            u32::MAX
        ))),
    }
}

fn operand(
    flat: &[f32],
    side: MinkowskiOperand,
    limits: ConvexMinkowskiLimits,
) -> Result<PreparedMinkowskiOperand, JsValue> {
    if flat.len() % 3 != 0 {
        return Err(js_error("operand positions require xyz triples"));
    }
    let points: &[[f32; 3]] = bytemuck::cast_slice(flat);
    PreparedMinkowskiOperand::from_points(points, side, limits).map_err(error)
}

#[wasm_bindgen(js_class = GpuQueryDevice)]
impl WasmGpuQueryDevice {
    /// Prepare the operands once. Omitted limits select the ordinary Minkowski defaults.
    #[wasm_bindgen(js_name=prepareMinkowskiReport)]
    pub async fn prepare_minkowski_report(
        &self,
        left: Vec<f32>,
        right: Vec<f32>,
        max_points: Option<f64>,
        max_pairs: Option<f64>,
        max_unique: Option<f64>,
        max_provenance: Option<f64>,
    ) -> Result<WasmPreparedMinkowskiReport, JsValue> {
        let defaults = ConvexMinkowskiLimits::default();
        let limits = ConvexMinkowskiLimits {
            maximum_points_per_operand: budget(
                max_points,
                defaults.maximum_points_per_operand,
                "maxPoints",
            )?,
            maximum_candidate_pairs: budget(
                max_pairs,
                defaults.maximum_candidate_pairs,
                "maxPairs",
            )?,
            maximum_unique_candidates: budget(
                max_unique,
                defaults.maximum_unique_candidates,
                "maxUnique",
            )?,
            maximum_output_provenance_pairs: budget(
                max_provenance,
                defaults.maximum_output_provenance_pairs,
                "maxProvenance",
            )?,
        };
        let left = operand(&left, MinkowskiOperand::Left, limits)?;
        let right = operand(&right, MinkowskiOperand::Right, limits)?;
        let solver = GpuConvexMinkowski::new_for_owned_reports(self.device())
            .await
            .map_err(error)?;
        let left = solver.prepare_owned_operand(left).await.map_err(error)?;
        let right = solver.prepare_owned_operand(right).await.map_err(error)?;
        Ok(WasmPreparedMinkowskiReport {
            solver,
            left,
            right,
            options: ConvexMinkowskiOptions { limits },
        })
    }
}

#[wasm_bindgen(js_name=PreparedMinkowskiReport)]
pub struct WasmPreparedMinkowskiReport {
    solver: GpuConvexMinkowski,
    left: GpuMinkowskiOperand,
    right: GpuMinkowskiOperand,
    options: ConvexMinkowskiOptions,
}

#[wasm_bindgen(js_class=PreparedMinkowskiReport)]
impl WasmPreparedMinkowskiReport {
    /// Return an independent complete report, or undefined when the device certificate declines.
    #[wasm_bindgen(js_name=tryResident)]
    pub async fn try_resident(
        &self,
        difference: bool,
    ) -> Result<Option<WasmResidentMinkowskiReport>, JsValue> {
        let op = if difference {
            ConvexMinkowskiOperation::Difference
        } else {
            ConvexMinkowskiOperation::Sum
        };
        let builder = self
            .solver
            .resident_hull_builder_for_reports()
            .await
            .map_err(error)?;
        let owned = builder.owned_reports().await.map_err(error)?;
        Ok(owned
            .try_prepared(&self.left, &self.right, op, self.options)
            .await
            .map_err(error)?
            .map(|result| WasmResidentMinkowskiReport { result }))
    }
}

#[wasm_bindgen(js_name=ResidentMinkowskiReport)]
pub struct WasmResidentMinkowskiReport {
    result: GpuOwnedMinkowskiReport,
}

fn prop(o: &Object, name: &str, value: impl Into<JsValue>) -> Result<(), JsValue> {
    Reflect::set(o, &name.into(), &value.into()).map(|_| ())
}
fn array(o: &Object, name: &str, items: impl IntoIterator<Item = u32>) -> Result<(), JsValue> {
    let v = items.into_iter().collect::<Vec<_>>();
    prop(o, name, Uint32Array::from(v.as_slice()))
}

#[wasm_bindgen(js_class=ResidentMinkowskiReport)]
impl WasmResidentMinkowskiReport {
    #[wasm_bindgen(getter)]
    pub fn device(&self) -> Result<JsValue, JsValue> {
        self.result
            .device()
            .as_webgpu()
            .map(|v| v.clone().into())
            .ok_or_else(|| js_error("WebGPU device required"))
    }
    #[wasm_bindgen(getter,js_name=hullBuffer)]
    pub fn hull_buffer(&self) -> Result<JsValue, JsValue> {
        self.result
            .hull()
            .buffer()
            .as_webgpu()
            .map(|v| v.clone().into())
            .ok_or_else(|| js_error("WebGPU buffer required"))
    }
    #[wasm_bindgen(getter,js_name=provenanceBuffer)]
    pub fn provenance_buffer(&self) -> Result<JsValue, JsValue> {
        self.result
            .provenance_records()
            .as_webgpu()
            .map(|v| v.clone().into())
            .ok_or_else(|| js_error("WebGPU buffer required"))
    }
    #[wasm_bindgen(getter,js_name=sourcePairsBuffer)]
    pub fn source_pairs_buffer(&self) -> Result<JsValue, JsValue> {
        self.result
            .source_pairs()
            .as_webgpu()
            .map(|v| v.clone().into())
            .ok_or_else(|| js_error("WebGPU buffer required"))
    }
    #[wasm_bindgen(getter,js_name=sourcePairCount)]
    pub fn source_pairs(&self) -> usize {
        self.result.source_pair_count()
    }
    #[wasm_bindgen(getter,js_name=candidatePairCount)]
    pub fn candidate_pairs(&self) -> usize {
        self.result.candidate_pair_count()
    }
    #[wasm_bindgen(getter,js_name=outputPairCount)]
    pub fn pairs(&self) -> usize {
        self.result.pair_count()
    }
    #[wasm_bindgen(getter,js_name=vertexCount)]
    pub fn vertices(&self) -> usize {
        self.result.vertex_count()
    }

    /// Materialize all mesh, hull, and original operand-pair fields. Each pair uses two source IDs.
    /// Disposition kinds 0, 1, 2 and 3 mean interior, hull vertex, duplicate and ignored, respectively.
    pub async fn download(&self) -> Result<JsValue, JsValue> {
        let report = self.result.materialize().await.map_err(error)?;
        let h = &report.candidate_hull;
        let mesh = h
            .mesh()
            .ok_or_else(|| js_error("resident device result must be a solid"))?;
        let out = Object::new();
        prop(
            &out,
            "mesh",
            JsValue::from(WasmMeshBuffers::from_mesh(mesh, 0)?),
        )?;
        prop(
            &out,
            "operation",
            match report.operation {
                ConvexMinkowskiOperation::Sum => "sum",
                ConvexMinkowskiOperation::Difference => "difference",
            },
        )?;
        prop(&out, "sourcePairCount", report.source_pair_count as f64)?;
        prop(
            &out,
            "candidatePairCount",
            report.candidate_pair_count as f64,
        )?;
        prop(
            &out,
            "uniqueCandidateCount",
            report.unique_candidate_count as f64,
        )?;
        prop(&out, "dimension", "volume")?;
        prop(&out, "planarNormal", JsValue::NULL)?;
        array(
            &out,
            "vertexSources",
            h.vertex_sources.iter().map(|&x| x as u32),
        )?;
        let mut kinds = Vec::with_capacity(h.input_disposition.len());
        let mut ids = Vec::with_capacity(h.input_disposition.len());
        for state in &h.input_disposition {
            let (k, v) = match *state {
                InputPointDisposition::NotHullVertex => (0, 0),
                InputPointDisposition::HullVertex(i) => (1, i),
                InputPointDisposition::DuplicateOf(i) => (2, i as u32),
                InputPointDisposition::IgnoredNonFinite => (3, 0),
            };
            kinds.push(k);
            ids.push(v);
        }
        array(&out, "dispositionKinds", kinds)?;
        array(&out, "dispositionIndices", ids)?;
        array(&out, "triangleFacets", h.triangle_facets.iter().copied())?;
        let mut offsets = vec![0];
        let mut facet_vertices = Vec::new();
        let mut facet_sources = Vec::new();
        let mut ranges = Vec::new();
        for facet in &h.facets {
            facet_vertices.extend_from_slice(&facet.vertices);
            facet_sources.extend(facet.source_points.iter().map(|&x| x as u32));
            offsets.push(facet_vertices.len() as u32);
            ranges.extend([facet.triangles.start as u32, facet.triangles.end as u32]);
        }
        array(&out, "facetOffsets", offsets)?;
        array(&out, "facetVertices", facet_vertices)?;
        array(&out, "facetSources", facet_sources)?;
        array(&out, "facetTriangleRanges", ranges)?;
        let mut pair_offsets = vec![0];
        let mut pairs = Vec::new();
        let mut output_vertices = Vec::new();
        for row in report.vertex_provenance {
            output_vertices.push(row.output_vertex);
            for pair in row.source_pairs {
                pairs.extend([pair.left_point as u32, pair.right_point as u32]);
            }
            pair_offsets.push((pairs.len() / 2) as u32);
        }
        array(&out, "outputVertices", output_vertices)?;
        array(&out, "sourcePairOffsets", pair_offsets)?;
        array(&out, "sourcePairs", pairs)?;
        Ok(out.into())
    }
}
