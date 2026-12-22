//! Complete segmentation output and explicitly separate fresh-owned timing.
use crater::segmentation::{
    FaceSegmentationSignals, MeshSegmentation, SegmentationCriteria, SegmentationInputPolicy,
    SegmentationOptions, segment_mesh,
};
use crater::{Mesh, MeshFingerprint};
use serde_json::{Value, json};
use std::{
    error::Error,
    fs::File,
    hint::black_box,
    io::{Read, Write},
    time::Instant,
};

struct Input {
    points: Vec<[f32; 3]>,
    faces: Vec<[u32; 3]>,
}
#[derive(Clone)]
struct Owned {
    source_vertex_bits: Vec<[u32; 3]>,
    source_faces: Vec<[u32; 3]>,
    source_fingerprint: MeshFingerprint,
    result: MeshSegmentation,
    face_regions: Vec<Option<u32>>,
    crease_edges: Vec<[u32; 2]>,
}
fn decode(path: &str) -> Result<Input, Box<dyn Error>> {
    const MAX_BYTES: u64 = 20 + 12 * (16_384 + 32_768);
    let file = File::open(path)?;
    if file.metadata()?.len() > MAX_BYTES {
        return Err("SGP1 byte bound".into());
    }
    let mut bytes = Vec::new();
    file.take(MAX_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() < 20 || bytes.len() as u64 > MAX_BYTES || &bytes[..4] != b"SGP1" {
        return Err("invalid SGP1 framing".into());
    }
    let word = |offset: usize| -> Result<u32, Box<dyn Error>> {
        Ok(u32::from_le_bytes(
            bytes
                .get(offset..offset + 4)
                .ok_or("truncated SGP1 word")?
                .try_into()?,
        ))
    };
    if word(4)? != 1 {
        return Err("SGP1 version mismatch".into());
    }
    let nv = word(8)? as usize;
    let nf = word(12)? as usize;
    if nv == 0 || nv > 16_384 || nf == 0 || nf > 32_768 || bytes.len() != 20 + 12 * (nv + nf) {
        return Err("SGP1 counts or exact byte count".into());
    }
    if &bytes[bytes.len() - 4..] != b"END1" {
        return Err("SGP1 end tag".into());
    }
    let mut points = Vec::with_capacity(nv);
    let mut faces = Vec::with_capacity(nf);
    for i in 0..nv {
        let offset = 16 + 12 * i;
        points.push([
            f32::from_bits(word(offset)?),
            f32::from_bits(word(offset + 4)?),
            f32::from_bits(word(offset + 8)?),
        ]);
    }
    for i in 0..nf {
        let offset = 16 + 12 * (nv + i);
        faces.push([word(offset)?, word(offset + 4)?, word(offset + 8)?]);
    }
    if points.iter().flatten().any(|v| !v.is_finite())
        || faces.iter().flatten().any(|v| *v as usize >= nv)
    {
        return Err("SGP1 nonfinite point or invalid index".into());
    }
    Ok(Input { points, faces })
}
fn bits(value: Option<f64>) -> Option<String> {
    value.map(|v| format!("{:016x}", v.to_bits()))
}
fn rich(result: &MeshSegmentation) -> Value {
    let d = &result.diagnostics;
    let o = result.options;
    let limits = o.limits;
    json!({
        "source_fingerprint": result.source_fingerprint.to_string(),
        "options": {
            "criteria": {"max_dihedral_angle_f64_bits": bits(o.criteria.max_dihedral_angle_radians),
                "max_shading_normal_angle_f64_bits": bits(o.criteria.max_shading_normal_angle_radians),
                "max_curvature_difference_f64_bits": bits(o.criteria.max_curvature_difference),
                "preserve_material_boundaries": o.criteria.preserve_material_boundaries,
                "preserve_feature_boundaries": o.criteria.preserve_feature_boundaries},
            "boundary_policy": format!("{:?}", o.boundary_policy), "non_manifold_policy": format!("{:?}", o.non_manifold_policy),
            "orientation_conflict_policy": format!("{:?}", o.orientation_conflict_policy),
            "duplicate_policy": format!("{:?}", o.duplicate_policy), "degenerate_policy": format!("{:?}", o.degenerate_policy),
            "disconnected_policy": format!("{:?}", o.disconnected_policy), "unseeded_face_policy": format!("{:?}", o.unseeded_face_policy),
            "build_strategy": format!("{:?}", o.build_strategy), "execution": format!("{:?}", o.execution),
            "limits": {"max_vertices": limits.max_vertices,"max_triangles":limits.max_triangles,"max_edge_events":limits.max_edge_events,
                "max_seeds":limits.max_seeds,"max_regions":limits.max_regions,"max_working_bytes":limits.max_working_bytes}},
        "faces": result.faces.iter().map(|f| json!({"source_triangle":f.source_triangle,"source_vertices":f.source_vertices,
            "source_material":f.source_material,"region":f.region,"seed_label":f.seed_label})).collect::<Vec<_>>(),
        "edges": result.edges.iter().map(|e| {
            let b = e.barrier;
            json!({"source_vertices":e.source_vertices,"incident_range":[e.incident_range.start,e.incident_range.end],
                "dihedral_angle_f64_bits":bits(e.dihedral_angle_radians),"shading_normal_angle_f64_bits":bits(e.shading_normal_angle_radians),
                "curvature_difference_f64_bits":bits(e.curvature_difference),"topology_traversable":e.topology_traversable,"traversable":e.traversable,
                "barrier":{"boundary":b.boundary,"non_manifold":b.non_manifold,"orientation_conflict":b.orientation_conflict,
                    "duplicate_involvement":b.duplicate_involvement,"degenerate_involvement":b.degenerate_involvement,
                    "material_boundary":b.material_boundary,"geometric_feature":b.geometric_feature,"shading_normal_boundary":b.shading_normal_boundary,
                    "invalid_shading_normal":b.invalid_shading_normal,"curvature_boundary":b.curvature_boundary,"feature_label_boundary":b.feature_label_boundary}})
        }).collect::<Vec<_>>(),
        "incidents": result.incidents.iter().map(|i|json!({"source_triangle":i.source_triangle,"local_edge":i.local_edge,
            "follows_canonical_direction":i.follows_canonical_direction})).collect::<Vec<_>>(),
        "regions":result.regions.iter().map(|r|json!({"region":r.region,"seed_label":r.seed_label,"source_triangles":r.source_triangles,
            "source_materials":r.source_materials,"boundary_edges":r.boundary_edges})).collect::<Vec<_>>(),
        "boundaries":result.boundaries.iter().map(|b|json!({"segmentation_edge":b.segmentation_edge,"source_vertices":b.source_vertices,
            "source_triangles":b.source_triangles,"adjacent_regions":b.adjacent_regions,"partition_boundary":b.partition_boundary})).collect::<Vec<_>>(),
        "junctions":result.junctions.iter().map(|j|json!({"source_vertex":j.source_vertex,"boundary_edges":j.boundary_edges,
            "adjacent_regions":j.adjacent_regions})).collect::<Vec<_>>(),
        "diagnostics":{"boundary_edges":d.boundary_edges,"non_manifold_edges":d.non_manifold_edges,"orientation_conflict_edges":d.orientation_conflict_edges,
            "duplicate_triangles":d.duplicate_triangles,"degenerate_triangles":d.degenerate_triangles,"unreferenced_vertices":d.unreferenced_vertices,
            "topology_face_components":d.topology_face_components,"geometric_feature_edges":d.geometric_feature_edges,"shading_normal_boundaries":d.shading_normal_boundaries,
            "invalid_shading_normal_edges":d.invalid_shading_normal_edges,"curvature_boundaries":d.curvature_boundaries,"material_boundaries":d.material_boundaries,
            "feature_label_boundaries":d.feature_label_boundaries,"region_count":d.region_count,"assigned_triangles":d.assigned_triangles,
            "unassigned_triangles":d.unassigned_triangles,"seeds":d.seeds}
    })
}
fn compute(source: &Input) -> Result<Owned, Box<dyn Error>> {
    let options = SegmentationOptions {
        criteria: SegmentationCriteria {
            max_dihedral_angle_radians: Some(std::f64::consts::FRAC_PI_4),
            ..SegmentationCriteria::connected_components()
        },
        boundary_policy: SegmentationInputPolicy::Reject,
        non_manifold_policy: SegmentationInputPolicy::Reject,
        orientation_conflict_policy: SegmentationInputPolicy::Reject,
        duplicate_policy: SegmentationInputPolicy::Reject,
        degenerate_policy: SegmentationInputPolicy::Reject,
        ..SegmentationOptions::default()
    };
    let mesh = Mesh::new(source.points.clone(), source.faces.clone())?;
    let result = segment_mesh(
        black_box(&mesh),
        FaceSegmentationSignals::default(),
        options,
    )?;
    Ok(Owned {
        source_vertex_bits: mesh
            .vertices()
            .iter()
            .map(|p| p.map(f32::to_bits))
            .collect(),
        source_faces: mesh.triangles().to_vec(),
        source_fingerprint: mesh.fingerprint(),
        face_regions: result.faces.iter().map(|f| f.region).collect(),
        crease_edges: result
            .edges
            .iter()
            .filter(|e| e.barrier.geometric_feature)
            .map(|e| e.source_vertices)
            .collect(),
        result,
    }) // Fresh mesh/input temporaries are destroyed before returning.
}
fn record(owned: &Owned, repeat: usize, timed: bool) -> Value {
    json!({"schema":"segmentation-axis-capability-output-1","library":"photonmesh",
            "source_state":env!("CRATER_BINARY_SOURCE_STATE"),"build_profile":env!("CRATER_BUILD_PROFILE"),
            "build_flags":env!("CRATER_BUILD_FLAGS"),"timed":timed,"repeat":repeat,"result_cache_hits":0,
            "source_vertex_bits":owned.source_vertex_bits,"source_faces":owned.source_faces,
            "source_mesh_fingerprint":owned.source_fingerprint.to_string(),
            "face_regions":owned.face_regions,"region_count":owned.result.regions.len(),"crease_edges":owned.crease_edges,
            "rich":rich(black_box(&owned.result)),"benchmark_rows_publishable":false})
}
fn exact_equal(a: &Owned, b: &Owned) -> bool {
    let equal_bits = |x: Option<f64>, y: Option<f64>| x.map(f64::to_bits) == y.map(f64::to_bits);
    a.source_vertex_bits == b.source_vertex_bits
        && a.source_faces == b.source_faces
        && a.source_fingerprint == b.source_fingerprint
        && a.face_regions == b.face_regions
        && a.crease_edges == b.crease_edges
        && a.result == b.result
        && equal_bits(
            a.result.options.criteria.max_dihedral_angle_radians,
            b.result.options.criteria.max_dihedral_angle_radians,
        )
        && equal_bits(
            a.result.options.criteria.max_shading_normal_angle_radians,
            b.result.options.criteria.max_shading_normal_angle_radians,
        )
        && equal_bits(
            a.result.options.criteria.max_curvature_difference,
            b.result.options.criteria.max_curvature_difference,
        )
        && a.result.edges.iter().zip(&b.result.edges).all(|(x, y)| {
            equal_bits(x.dihedral_angle_radians, y.dihedral_angle_radians)
                && equal_bits(
                    x.shading_normal_angle_radians,
                    y.shading_normal_angle_radians,
                )
                && equal_bits(x.curvature_difference, y.curvature_difference)
        })
}
fn timed_compute(source: &Input) -> Result<(Owned, f64), Box<dyn Error>> {
    let start = Instant::now();
    let owned = compute(black_box(source))?;
    black_box(&owned);
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    Ok((owned, ms))
}
fn emit(value: &Value) -> Result<(), Box<dyn Error>> {
    let mut out = std::io::stdout().lock();
    serde_json::to_writer(&mut out, value)?;
    out.write_all(b"\n")?;
    Ok(())
}
fn run() -> Result<(), Box<dyn Error>> {
    let args = std::env::args().collect::<Vec<_>>();
    if args.len() == 2 {
        let source = decode(&args[1])?;
        for repeat in 0..3 {
            let owned = black_box(compute(&source)?);
            emit(&record(&owned, repeat, false))?;
        }
        return Ok(());
    }
    if args.len() != 4 || args[1] != "--bench" {
        return Err("usage: photon-segmentation-axis-probe [--bench] INPUT.sgp [SAMPLES]".into());
    }
    let samples = args[3].parse::<usize>()?;
    if !(1..=10_000).contains(&samples) {
        return Err("samples must be in 1..=10000".into());
    }
    let source = decode(&args[2])?;
    let (cold, one_shot_ms) = timed_compute(&source)?;
    let mut durations = Vec::with_capacity(samples);
    for i in 0..20 + samples {
        let (owned, ms) = timed_compute(&source)?;
        if !exact_equal(black_box(&owned), black_box(&cold)) {
            return Err("complete timed result differs from cold".into());
        }
        if i >= 20 {
            durations.push(ms);
        }
    }
    emit(
        &json!({"schema":"segmentation-axis-timing-development-1","library":"photonmesh",
        "contract":"closed-axis-dihedral-partition-fresh-owned-v1","timed":true,"cold":record(&cold,0,true),
        "one_shot_ms":one_shot_ms,"samples_ms":durations,"warmup_count":20,"complete_repeat_result_checks":samples+20,
        "cold_complete_output_requires_external_audit":true,
        "clock_contract":"fresh-input/native-segmentation/import-retention-checks/owned-source-and-complete-result/temp-drop; no-json-or-repeat-oracle-validation",
        "full_result_observed_before_clock_stop":true,"result_cache_hits":0,"benchmark_rows_publishable":false}),
    )
}
fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cube() -> Owned {
        let mesh = crater::primitives::cube(1.0).unwrap();
        compute(&Input {
            points: mesh.vertices().to_vec(),
            faces: mesh.triangles().to_vec(),
        })
        .unwrap()
    }
    #[test]
    fn exact_repeat_comparator_covers_float_bits_beyond_partial_eq() {
        let expected = cube();
        let mut changed = expected.clone();
        assert!(exact_equal(&expected, &changed));
        let index = changed
            .result
            .edges
            .iter()
            .position(|e| e.dihedral_angle_radians == Some(0.0))
            .unwrap();
        changed.result.edges[index].dihedral_angle_radians = Some(-0.0);
        assert_eq!(changed.result, expected.result);
        assert!(!exact_equal(&expected, &changed));
        let mut expected = expected.clone();
        expected.result.options.criteria.max_curvature_difference = Some(0.0);
        changed = expected.clone();
        changed.result.options.criteria.max_curvature_difference = Some(-0.0);
        assert_eq!(changed.result, expected.result);
        assert!(!exact_equal(&expected, &changed));
    }
    #[test]
    fn exact_repeat_comparator_observes_owned_source_common_and_rich_fields() {
        let expected = cube();
        let mut changed = expected.clone();
        changed.source_vertex_bits[0][0] ^= 1;
        assert!(!exact_equal(&expected, &changed));
        changed = expected.clone();
        changed.source_faces[0].swap(0, 1);
        assert!(!exact_equal(&expected, &changed));
        changed = expected.clone();
        changed.face_regions[0] = None;
        assert!(!exact_equal(&expected, &changed));
        changed = expected.clone();
        changed.crease_edges.pop();
        assert!(!exact_equal(&expected, &changed));
        changed = expected.clone();
        changed.result.diagnostics.seeds += 1;
        assert!(!exact_equal(&expected, &changed));
        changed = expected.clone();
        changed.result.incidents.swap(0, 1);
        assert!(!exact_equal(&expected, &changed));
        changed = expected.clone();
        changed.result.junctions[0].adjacent_regions.clear();
        assert!(!exact_equal(&expected, &changed));
    }
}
