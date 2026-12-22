//! Development screen, not certified competitor-matrix evidence.
//!
//! `exact-geodesic-screen SCALE COPIES SAMPLES SOURCES LANES [key=value...]`
//! with SCALE = small | medium | huge | giant (the deformed spheres of
//! `geodesic-gpu-screen`), SOURCES seed vertices spread over the index range
//! (same formula) and LANES a comma list of:
//!
//! - `edge`: `SurfaceGeodesic::distances` in `GeodesicMode::Edge` per copy,
//!   copies one after another (the existing CPU lane, an upper bound);
//! - `exact`: the same in `GeodesicMode::Exact` (exact polyhedral geodesic),
//!   copies one after another, one thread;
//! - `exact-par`: `GeodesicMode::Exact` with the copies solved in parallel
//!   (rayon, one field per copy); at x1 this is `exact`.
//! - `exact-path`: one exact field from the first source plus
//!   `exact_path_to(TARGET)` (copy 0 only).
//!
//! Preparation (`SurfaceGeodesic::new`) is untimed, as in the GPU screen; its
//! time is reported once. Warmup of at least two calls and 500 ms (at most
//! 20 calls), two lane orders; one-hit is the first call of the first order.
//!
//! Options: `export=MESH.sfp` writes the mesh for the MeshLib bench,
//! `field=OUT.f64` writes the exact copy-0 field, `meshlib=FIELD.f32` reads a
//! MeshLib `computeSurfaceDistances` field and reports its error against the
//! exact field, `target=V` sets the path target (default: the vertex farthest
//! from the first source).
use std::{error::Error, hint::black_box, io::Write, time::Instant};

use crater::geodesic::{GeodesicField, GeodesicMode, GeodesicOptions, SurfaceGeodesic};
use crater::primitives;
use rayon::prelude::*;
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const MAX_WARMUPS: usize = 20;
const WARMUP_TIME: std::time::Duration = std::time::Duration::from_millis(500);

fn distribution(samples: &[f64]) -> Value {
    let mut ordered = samples.to_vec();
    ordered.sort_by(f64::total_cmp);
    let quantile = |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    let mean = ordered.iter().sum::<f64>() / ordered.len() as f64;
    json!({"median_ms": quantile(0.5), "p95_ms": quantile(0.95), "p99_ms": quantile(0.99),
        "mean_ms": mean, "samples": ordered.len()})
}

/// Error statistics of `approx` against `exact` (finite entries only).
fn error_stats(approx: &[f64], exact: &[f64]) -> Value {
    let mut max_abs = 0.0_f64;
    let mut max_rel = 0.0_f64;
    let mut sum_rel = 0.0_f64;
    let mut below = 0usize;
    let mut count = 0usize;
    for (&a, &e) in approx.iter().zip(exact) {
        if !e.is_finite() || !a.is_finite() || e == 0.0 {
            continue;
        }
        let rel = (a - e) / e;
        max_abs = max_abs.max((a - e).abs());
        max_rel = max_rel.max(rel.abs());
        sum_rel += rel.abs();
        if a < e * (1.0 - 1.0e-9) {
            below += 1;
        }
        count += 1;
    }
    json!({"max_abs": max_abs, "max_rel": max_rel, "mean_rel": sum_rel / count.max(1) as f64,
        "vertices_shorter_than_exact": below, "compared": count})
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() < 5 {
        return Err(
            "usage: exact-geodesic-screen SCALE COPIES SAMPLES SOURCES LANES [key=value...]".into(),
        );
    }
    let (scale, lanes) = (&args[0], &args[4]);
    let copies: usize = args[1].parse()?;
    let samples: usize = args[2].parse()?;
    let source_count: usize = args[3].parse()?;
    let option = |key: &str| {
        args[5..]
            .iter()
            .find_map(|arg| arg.strip_prefix(&format!("{key}=")).map(str::to_owned))
    };
    let (segments, rings) = match scale.as_str() {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        _ => return Err("scale must be small|medium|huge|giant".into()),
    };
    let lanes: Vec<&str> = lanes.split(',').collect();
    rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build_global()?;
    let mesh = primitives::deformed_sphere(1.0, segments, rings)?;
    let n = mesh.vertex_count();
    let sources: Vec<u32> = (0..source_count)
        .map(|i| ((i * n) / source_count + i * 7) as u32 % n as u32)
        .collect();
    if let Some(path) = option("export") {
        let mut file = std::fs::File::create(path)?;
        file.write_all(b"SFP1")?;
        for word in [n as u32, mesh.triangle_count() as u32, 0, 0] {
            file.write_all(&word.to_le_bytes())?;
        }
        for vertex in mesh.vertices() {
            for value in vertex {
                file.write_all(&value.to_le_bytes())?;
            }
        }
        for triangle in mesh.triangles() {
            for index in triangle {
                file.write_all(&index.to_le_bytes())?;
            }
        }
    }
    let prepare = |mode: GeodesicMode| -> Result<(Vec<SurfaceGeodesic>, f64)> {
        let start = Instant::now();
        let graphs = (0..copies)
            .map(|_| {
                SurfaceGeodesic::new(
                    &mesh,
                    GeodesicOptions {
                        mode,
                        ..GeodesicOptions::default()
                    },
                )
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok((graphs, start.elapsed().as_secs_f64() * 1000.0 / copies as f64))
    };
    let (edge_graphs, edge_prepare_ms) = prepare(GeodesicMode::Edge)?;
    let (exact_graphs, exact_prepare_ms) = prepare(GeodesicMode::Exact)?;

    let exact_reference = exact_graphs[0].distances(&sources)?;
    let edge_reference = edge_graphs[0].distances(&sources)?;
    let first_source_field = if sources.len() == 1 {
        exact_reference.clone()
    } else {
        exact_graphs[0].distances(&sources[..1])?
    };
    let target = match option("target") {
        Some(value) => value.parse::<u32>()?,
        None => first_source_field
            .vertex_distances()
            .iter()
            .enumerate()
            .filter(|(_, d)| d.is_finite())
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(v, _)| v as u32)
            .unwrap_or(0),
    };
    let reference_path = first_source_field
        .exact_path_to(target)?
        .ok_or("no exact path to the target")?;
    if let Some(path) = option("field") {
        let mut file = std::fs::File::create(path)?;
        for value in exact_reference.vertex_distances() {
            file.write_all(&value.to_le_bytes())?;
        }
    }
    let meshlib_error = match option("meshlib") {
        Some(path) => {
            let bytes = std::fs::read(path)?;
            if bytes.len() != 4 * n {
                return Err("MeshLib field size mismatch".into());
            }
            let field: Vec<f64> = bytes
                .chunks_exact(4)
                .map(|chunk| {
                    let value = f32::from_le_bytes(chunk.try_into().unwrap());
                    if value == f32::MAX {
                        f64::INFINITY
                    } else {
                        f64::from(value)
                    }
                })
                .collect();
            Some(error_stats(&field, exact_reference.vertex_distances()))
        }
        None => None,
    };

    // Large scales: `warmups=0 rounds=1` keeps one process inside the
    // timing-lock budget (the first sample is then the one-hit time).
    let min_warmups: usize = option("warmups").map(|v| v.parse()).transpose()?.unwrap_or(2);
    let round_count: usize = option("rounds").map(|v| v.parse()).transpose()?.unwrap_or(2);
    let mut rounds = Vec::new();
    let reversed: Vec<&str> = lanes.iter().rev().copied().collect();
    for (round, order) in [lanes.clone(), reversed].into_iter().take(round_count).enumerate() {
        for &lane in &order {
            let mut times = Vec::with_capacity(samples);
            let warm_start = Instant::now();
            let mut warmups = 0usize;
            let mut first = None;
            let last_fields: Vec<GeodesicField>;
            loop {
                let warming =
                    warmups < min_warmups
                        || (min_warmups > 0
                            && warmups < MAX_WARMUPS
                            && warm_start.elapsed() < WARMUP_TIME);
                let start = Instant::now();
                let fields: Vec<GeodesicField> = match lane {
                    "edge" => edge_graphs
                        .iter()
                        .map(|graph| graph.distances(black_box(&sources)))
                        .collect::<std::result::Result<_, _>>()?,
                    "exact" => exact_graphs
                        .iter()
                        .map(|graph| graph.distances(black_box(&sources)))
                        .collect::<std::result::Result<_, _>>()?,
                    "exact-par" => exact_graphs
                        .par_iter()
                        .map(|graph| graph.distances(black_box(&sources)))
                        .collect::<std::result::Result<_, _>>()?,
                    "exact-path" => {
                        let field = exact_graphs[0].distances(black_box(&sources[..1]))?;
                        let path = field.exact_path_to(black_box(target))?;
                        black_box(&path);
                        vec![field]
                    }
                    _ => return Err(format!("unknown lane {lane}").into()),
                };
                let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                black_box(&fields);
                first.get_or_insert(elapsed);
                if warming {
                    warmups += 1;
                } else {
                    times.push(elapsed);
                }
                if !warming && times.len() == samples {
                    last_fields = fields;
                    break;
                }
            }
            // Every copy's field must equal the reference bit for bit.
            let reference = match lane {
                "edge" => &edge_reference,
                "exact-path" => &first_source_field,
                _ => &exact_reference,
            };
            for field in &last_fields {
                if field
                    .vertex_distances()
                    .iter()
                    .zip(reference.vertex_distances())
                    .any(|(a, b)| a.to_bits() != b.to_bits())
                {
                    return Err(format!("{lane} field differs between calls").into());
                }
            }
            eprintln!("exact-geodesic {scale} x{copies} round {round} {lane} done");
            rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                "warmups": warmups, "distribution": distribution(&times)}));
        }
    }
    let stats = exact_reference.exact_stats().unwrap_or_default();
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "exact-geodesic-distances",
            "scale": scale, "copies": copies, "vertices": n,
            "triangles": mesh.triangle_count(), "sources": sources,
            "prepare_ms_per_copy": {"edge": edge_prepare_ms, "exact": exact_prepare_ms},
            "exact_stats": {"pseudo_source_vertices": stats.pseudo_source_vertices,
                "windows_queued": stats.windows_queued,
                "windows_propagated": stats.windows_propagated,
                "vertices_emitted": stats.vertices_emitted,
                "peak_live_windows": stats.peak_live_windows},
            "edge_error_vs_exact": error_stats(edge_reference.vertex_distances(),
                exact_reference.vertex_distances()),
            "meshlib_fmm_error_vs_exact": meshlib_error,
            "path": {"source": sources[0], "target": target,
                "distance": reference_path.distance, "points": reference_path.points.len()},
            "samples": samples, "rounds": rounds,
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
