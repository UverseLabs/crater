//! Development screen, not certified competitor-matrix evidence.
//!
//! `simplify-parallel-screen SCALE COPIES SAMPLES [RATIO]`: the screens'
//! deformed sphere (SCALE = small | medium | huge | giant) simplified to
//! RATIO (default 0.5) of its triangles. Lanes (`SIMPLIFY_LANES`, default
//! `parallel,greedy`), each in host memory:
//!
//! - `parallel`: `SimplifyStrategy::ParallelIndependentSet` on the global
//!   rayon pool; x10 runs the copies one after another, each using every
//!   thread (Trueform's adapter does the same);
//! - `parallel-batch`: the same strategy with the copies concurrent on the
//!   global pool (each call's own parallel work nests inside);
//! - `greedy`: the sequential greedy strategy, copies concurrent on
//!   min(COPIES, 16) threads (its best x10 throughput).
//!
//! Warmup of at least `SIMPLIFY_WARMUPS` (default 3) calls and
//! `SIMPLIFY_WARMUP_MS` (default 500) ms; `SIMPLIFY_ROUNDS` lane orders
//! (default 2). The last sample of every copy must equal a fresh reference
//! run of the same strategy (determinism).
use std::{error::Error, hint::black_box, time::Instant};

use crater::{
    Mesh, MeshSimplifyOptions, MeshSimplifyResult, SimplifyStrategy, primitives, simplify_mesh,
};
use rayon::prelude::*;
use serde_json::{Value, json};

#[cfg(windows)]
#[global_allocator]
static GLOBAL_ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// `SIMPLIFY_PLACEMENT` = `edge` (default) | `unconstrained`.
fn placement() -> Result<crater::SimplifyPlacement> {
    match std::env::var("SIMPLIFY_PLACEMENT").as_deref() {
        Err(_) | Ok("edge") => Ok(crater::SimplifyPlacement::EdgeConstrained),
        Ok("unconstrained") => Ok(crater::SimplifyPlacement::Unconstrained),
        Ok(other) => Err(format!("unknown placement {other}").into()),
    }
}

fn distribution(samples: &[f64]) -> Value {
    let mut ordered = samples.to_vec();
    ordered.sort_by(f64::total_cmp);
    let quantile = |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    json!({"samples": ordered.len(), "median_ms": quantile(0.5), "p95_ms": quantile(0.95),
        "p99_ms": quantile(0.99), "min_ms": ordered[0]})
}

fn env_usize(name: &str, default: usize) -> Result<usize> {
    Ok(std::env::var(name).map_or(Ok(default), |v| v.parse())?)
}

fn same(left: &MeshSimplifyResult, right: &MeshSimplifyResult) -> bool {
    left.mesh == right.mesh && left.report == right.report
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (scale, copies, samples, ratio) = match args.as_slice() {
        [scale, copies, samples] => (scale, copies.parse::<usize>()?, samples.parse::<usize>()?, 0.5),
        [scale, copies, samples, ratio] => {
            (scale, copies.parse()?, samples.parse()?, ratio.parse::<f32>()?)
        }
        _ => return Err("usage: simplify-parallel-screen SCALE COPIES SAMPLES [RATIO]".into()),
    };
    let (segments, rings) = match scale.as_str() {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        _ => return Err("scale must be small|medium|huge|giant".into()),
    };
    let mesh: Mesh = primitives::deformed_sphere(1.0, segments, rings)?;
    let meshes: Vec<_> = (0..copies).map(|_| mesh.clone()).collect();
    let lanes: Vec<String> = std::env::var("SIMPLIFY_LANES")
        .unwrap_or_else(|_| "parallel,greedy".into())
        .split(',')
        .map(str::to_owned)
        .collect();
    let placement = placement()?;
    let options = |strategy| MeshSimplifyOptions {
        strategy,
        placement,
        ..MeshSimplifyOptions::triangle_ratio(ratio)
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(copies.clamp(1, 16))
        .build()?;
    let warmup_calls = env_usize("SIMPLIFY_WARMUPS", 3)?;
    let warmup_time = std::time::Duration::from_millis(env_usize("SIMPLIFY_WARMUP_MS", 500)? as u64);
    let round_count = env_usize("SIMPLIFY_ROUNDS", 2)?;
    let mut references = serde_json::Map::new();
    let mut reference_results = Vec::new();
    for lane in &lanes {
        let strategy = match lane.as_str() {
            "parallel" | "parallel-batch" => SimplifyStrategy::ParallelIndependentSet,
            "greedy" => SimplifyStrategy::SequentialGreedy,
            other => return Err(format!("unknown lane {other}").into()),
        };
        let start = Instant::now();
        let result = simplify_mesh(&mesh, options(strategy))?;
        if std::env::var_os("SIMPLIFY_PROFILE").is_some() {
            for _ in 0..2 {
                let (_, times) = crater::simplify_mesh_profiled(&mesh, options(strategy))?;
                eprintln!("profile {lane}: {times:?}");
            }
        }
        references.insert(
            lane.clone(),
            json!({"cold_ms": start.elapsed().as_secs_f64() * 1000.0,
                "output_triangles": result.mesh.triangle_count(),
                "accepted_collapses": result.report.accepted_collapses,
                "candidate_attempts": result.report.candidate_attempts,
                "maximum_quadric_error": result.report.maximum_accepted_quadric_error}),
        );
        reference_results.push((lane.clone(), strategy, result));
    }
    let mut rounds = Vec::new();
    let reversed: Vec<String> = lanes.iter().rev().cloned().collect();
    for (round, order) in [lanes.clone(), reversed].into_iter().take(round_count).enumerate() {
        for lane in &order {
            let (_, strategy, reference) = reference_results
                .iter()
                .find(|(name, _, _)| name == lane)
                .expect("reference");
            let options = options(*strategy);
            let mut times = Vec::with_capacity(samples);
            let warm_start = Instant::now();
            let mut warmups = 0usize;
            let mut first = None;
            loop {
                let warming = warmups < warmup_calls || warm_start.elapsed() < warmup_time;
                let last = !warming && times.len() + 1 == samples;
                let start = Instant::now();
                let results: Vec<MeshSimplifyResult> = if lane == "parallel-batch" && copies > 1 {
                    meshes
                        .par_iter()
                        .map(|mesh| simplify_mesh(mesh, options))
                        .collect::<std::result::Result<_, _>>()?
                } else if *strategy == SimplifyStrategy::ParallelIndependentSet || copies == 1 {
                    meshes
                        .iter()
                        .map(|mesh| simplify_mesh(mesh, options))
                        .collect::<std::result::Result<_, _>>()?
                } else {
                    pool.install(|| {
                        meshes
                            .par_iter()
                            .map(|mesh| simplify_mesh(mesh, options))
                            .collect::<std::result::Result<_, _>>()
                    })?
                };
                let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                black_box(&results);
                first.get_or_insert(elapsed);
                if warming {
                    warmups += 1;
                } else {
                    times.push(elapsed);
                }
                if last {
                    if results.iter().any(|result| !same(result, reference)) {
                        return Err(format!("{lane} result differs from its reference").into());
                    }
                    break;
                }
            }
            eprintln!("simplify-parallel {scale} x{copies} round {round} {lane} done");
            rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                "warmups": warmups, "distribution": distribution(&times)}));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "simplify-parallel",
            "fixture": "sphere", "scale": scale, "copies": copies, "ratio": ratio,
            "placement": format!("{placement:?}"),
            "threads": rayon::current_num_threads(),
            "triangles": mesh.triangle_count(), "vertices": mesh.vertex_count(),
            "references": references, "samples": samples, "rounds": rounds,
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
