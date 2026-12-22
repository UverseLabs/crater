//! Development screen: geometric quality of simplification results.
//!
//! `simplify-quality SCALE RATIO [TRUEFORM_OUTPUT.sfp]` simplifies the
//! screens' deformed sphere (SCALE = small | medium | huge | giant) with the
//! sequential greedy and the parallel independent-set strategies, reads an
//! optional Trueform `tf::decimated` output (SFP1), and prints one JSON object
//! with, per result:
//!
//! - `hausdorff`: symmetric Hausdorff distance sampled at vertices and
//!   triangle centroids of both surfaces (closest points on the other
//!   surface);
//! - `rms_source_to_output`: RMS distance from source vertices and centroids
//!   to the output surface;
//! - `relative_volume_change`, `relative_area_change`;
//! - `quadric_error_max` / `quadric_error_sum` (BoolCompute report only).
use std::error::Error;

use crater::{
    Mesh, MeshQuery, MeshSimplifyOptions, SimplifyStrategy, Vec3, primitives, simplify_mesh,
};
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// `SIMPLIFY_PLACEMENT` = `edge` (default) | `unconstrained`.
fn placement() -> Result<crater::SimplifyPlacement> {
    match std::env::var("SIMPLIFY_PLACEMENT").as_deref() {
        Err(_) | Ok("edge") => Ok(crater::SimplifyPlacement::EdgeConstrained),
        Ok("unconstrained") => Ok(crater::SimplifyPlacement::Unconstrained),
        Ok(other) => Err(format!("unknown placement {other}").into()),
    }
}

fn read_sfp1(path: &str) -> Result<Mesh> {
    let data = std::fs::read(path)?;
    if data.len() < 20 || &data[..4] != b"SFP1" {
        return Err("invalid SFP1".into());
    }
    let word = |offset: usize| u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap());
    let (vertices, faces) = (word(4) as usize, word(8) as usize);
    if data.len() != 20 + 12 * (vertices + faces) {
        return Err("SFP1 size mismatch".into());
    }
    let points = (0..vertices)
        .map(|v| [0, 1, 2].map(|axis| f32::from_bits(word(20 + 12 * v + 4 * axis))))
        .collect();
    let base = 20 + 12 * vertices;
    let triangles = (0..faces)
        .map(|f| [0, 1, 2].map(|corner| word(base + 12 * f + 4 * corner)))
        .collect();
    Ok(Mesh::new(points, triangles)?)
}

fn samples(mesh: &Mesh) -> Vec<Vec3> {
    let points = mesh.vertices();
    let mut out: Vec<Vec3> = points.iter().map(|&p| Vec3::from_array(p)).collect();
    out.extend(mesh.triangles().iter().map(|&[a, b, c]| {
        (Vec3::from_array(points[a as usize])
            + Vec3::from_array(points[b as usize])
            + Vec3::from_array(points[c as usize]))
            / 3.0
    }));
    out
}

fn integrals(mesh: &Mesh) -> (f64, f64) {
    let p = |i: u32| mesh.vertices()[i as usize].map(f64::from);
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    };
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    mesh.triangles().iter().fold((0.0, 0.0), |(area, volume), &[a, b, c]| {
        let (pa, pb, pc) = (p(a), p(b), p(c));
        let n = cross(sub(pb, pa), sub(pc, pa));
        (area + dot(n, n).sqrt() * 0.5, volume + dot(pa, cross(pb, pc)) / 6.0)
    })
}

fn quality(source: &Mesh, source_query: &MeshQuery, output: &Mesh) -> Value {
    let output_query = MeshQuery::new(output);
    let forward = output_query.closest_points(&samples(source));
    let backward = source_query.closest_points(&samples(output));
    let max = |points: &[crater::ClosestPoint]| {
        points.iter().map(|p| f64::from(p.distance())).fold(0.0, f64::max)
    };
    let rms = (forward
        .iter()
        .map(|p| f64::from(p.distance()).powi(2))
        .sum::<f64>()
        / forward.len() as f64)
        .sqrt();
    let (area_before, volume_before) = integrals(source);
    let (area_after, volume_after) = integrals(output);
    json!({
        "triangles": output.triangle_count(),
        "vertices": output.vertex_count(),
        "hausdorff": max(&forward).max(max(&backward)),
        "rms_source_to_output": rms,
        "relative_volume_change": (volume_after - volume_before) / volume_before,
        "relative_area_change": (area_after - area_before) / area_before,
    })
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (scale, ratio, trueform) = match args.as_slice() {
        [scale, ratio] => (scale, ratio.parse::<f32>()?, None),
        [scale, ratio, path] => (scale, ratio.parse::<f32>()?, Some(path)),
        _ => return Err("usage: simplify-quality SCALE RATIO [TRUEFORM_OUTPUT.sfp]".into()),
    };
    let (segments, rings) = match scale.as_str() {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        _ => return Err("scale must be small|medium|huge|giant".into()),
    };
    let source = primitives::deformed_sphere(1.0, segments, rings)?;
    let source_query = MeshQuery::new(&source);
    let mut results = serde_json::Map::new();
    for (name, strategy) in [
        ("greedy", SimplifyStrategy::SequentialGreedy),
        ("parallel", SimplifyStrategy::ParallelIndependentSet),
    ] {
        let options = MeshSimplifyOptions {
            strategy,
            placement: placement()?,
            ..MeshSimplifyOptions::triangle_ratio(ratio)
        };
        let result = simplify_mesh(&source, options)?;
        let mut entry = quality(&source, &source_query, &result.mesh);
        entry["quadric_error_max"] = json!(result.report.maximum_accepted_quadric_error);
        entry["quadric_error_sum"] = json!(result.report.accumulated_quadric_error);
        entry["closed_manifold"] = json!(result.mesh.topology_report().is_closed_manifold());
        results.insert(name.into(), entry);
    }
    if let Some(path) = trueform {
        let output = read_sfp1(path)?;
        let mut entry = quality(&source, &source_query, &output);
        entry["closed_manifold"] = json!(output.topology_report().is_closed_manifold());
        results.insert("trueform".into(), entry);
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "simplify-quality",
            "fixture": "sphere", "scale": scale, "ratio": ratio,
            "placement": format!("{:?}", placement()?),
            "source_triangles": source.triangle_count(), "results": results,
        }))?
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}
