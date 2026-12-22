//! Development screen, not certified competitor-matrix evidence.
//!
//! `simplify-gpu-screen SCALE COPIES SAMPLES [RATIO] [FIXTURE]` with SCALE =
//! small | medium | huge | giant and FIXTURE = sphere (default; the screens'
//! deformed spheres) | grid (a wavy open grid with the sphere's vertex
//! count), simplified to RATIO (default 0.5) of its triangles with the
//! conservative default options.
//!
//! Lanes (`SIMPLIFY_LANES`, default `cpu-only,gpu-cpu,gpu-seed-only`):
//!
//! - `cpu-only`: `simplify_mesh` per member, result in host memory;
//! - `gpu-cpu` (GPU->CPU emit): `GpuPreparedSimplifier::simplify` per member:
//!   the GPU seeding (quadrics and initial edge priorities, exact soft f64)
//!   is submitted first and downloaded once the CPU has built its topology;
//!   the unchanged sequential CPU loop then produces the same host result as
//!   `cpu-only`;
//! - `gpu-seed-only` (GPU preview of the seeding only): every member's
//!   seeding submitted, then each fence waited; quadrics and priorities stay
//!   resident. This is NOT a simplification result (the collapse loop is
//!   sequential CPU code); it bounds what a GPU stage costs.
//!
//! Members run concurrently on `SIMPLIFY_THREADS` threads (default
//! min(COPIES, 16)); a member simplification called from a pool worker keeps
//! its setup sequential. With one thread the members run on the main thread,
//! where large inputs use the concurrent setup. Warmup of at
//! least `SIMPLIFY_WARMUPS` (default 3) calls and `SIMPLIFY_WARMUP_MS`
//! (default 500) ms, two lane orders (`SIMPLIFY_ROUNDS`, default 2; 1 runs
//! only the given order, for Giant). The last sample of every lane must
//! equal `simplify_mesh` exactly (mesh and complete report).
use std::{error::Error, hint::black_box, time::Instant};

use crater::gpu_asset::GpuMeshDevice;
use crater::gpu_simplify::GpuPreparedSimplifier;
use crater::{Mesh, MeshSimplifyOptions, MeshSimplifyResult, primitives, simplify_mesh};
use rayon::prelude::*;
use serde_json::{Value, json};

#[cfg(windows)]
#[global_allocator]
static GLOBAL_ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

fn fixture(scale: &str, kind: &str) -> Result<Mesh> {
    let (segments, rings) = match scale {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        _ => return Err("scale must be small|medium|huge|giant".into()),
    };
    match kind {
        "sphere" => Ok(primitives::deformed_sphere(1.0, segments, rings)?),
        "grid" => {
            let (w, h) = (segments, rings + 1);
            let vertices = (0..h)
                .flat_map(|y| {
                    (0..w).map(move |x| {
                        let (u, v) = (x as f32 / w as f32, y as f32 / h as f32);
                        let z = 0.08 * (u * 9.0).sin() * (v * 7.0).cos()
                            + 0.04 * (u * v * 13.0).sin();
                        [u, v, z]
                    })
                })
                .collect();
            let mut triangles = Vec::new();
            for y in 0..h - 1 {
                for x in 0..w - 1 {
                    let a = y * w + x;
                    triangles.push([a, a + 1, a + w]);
                    triangles.push([a + 1, a + w + 1, a + w]);
                }
            }
            Ok(Mesh::new(vertices, triangles)?)
        }
        _ => Err("fixture must be sphere|grid".into()),
    }
}

fn distribution(samples: &[f64]) -> Value {
    let mut ordered = samples.to_vec();
    ordered.sort_by(f64::total_cmp);
    let quantile = |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    json!({"samples": ordered.len(), "median_ms": quantile(0.5), "p95_ms": quantile(0.95),
        "p99_ms": quantile(0.99), "min_ms": ordered[0]})
}

fn same(left: &MeshSimplifyResult, right: &MeshSimplifyResult) -> bool {
    left.mesh == right.mesh && left.report == right.report
}

fn env_usize(name: &str, default: usize) -> Result<usize> {
    Ok(std::env::var(name).map_or(Ok(default), |v| v.parse())?)
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (scale, copies, samples, ratio, kind) = match args.as_slice() {
        [scale, copies, samples] => (scale, copies, samples, 0.5, "sphere"),
        [scale, copies, samples, ratio] => (scale, copies, samples, ratio.parse()?, "sphere"),
        [scale, copies, samples, ratio, kind] => {
            (scale, copies, samples, ratio.parse()?, kind.as_str())
        }
        _ => return Err("usage: simplify-gpu-screen SCALE COPIES SAMPLES [RATIO] [FIXTURE]".into()),
    };
    let (copies, samples): (usize, usize) = (copies.parse()?, samples.parse()?);
    let lanes: Vec<String> = std::env::var("SIMPLIFY_LANES")
        .unwrap_or_else(|_| "cpu-only,gpu-cpu,gpu-seed-only".into())
        .split(',')
        .map(str::to_owned)
        .collect();
    let threads = env_usize("SIMPLIFY_THREADS", copies.min(16))?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads.max(1)).build()?;
    let warmup_calls = env_usize("SIMPLIFY_WARMUPS", 3)?;
    let warmup_time = std::time::Duration::from_millis(env_usize("SIMPLIFY_WARMUP_MS", 500)? as u64);
    let mesh = fixture(scale, kind)?;
    let options = MeshSimplifyOptions::triangle_ratio(ratio);
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let assets: Vec<_> = (0..copies)
        .map(|_| device.prepare_mesh(&mesh))
        .collect::<std::result::Result<_, _>>()?;
    let mut simplifiers: Vec<GpuPreparedSimplifier> = assets
        .iter()
        .map(|asset| device.prepare_simplifier(asset, &mesh))
        .collect::<std::result::Result<_, _>>()?;
    let meshes: Vec<_> = (0..copies).map(|_| mesh.clone()).collect();
    let reference_start = Instant::now();
    let reference = simplify_mesh(&mesh, options)?;
    let reference_ms = reference_start.elapsed().as_secs_f64() * 1000.0;
    let mut rounds = Vec::new();
    let reversed: Vec<String> = lanes.iter().rev().cloned().collect();
    let round_count = env_usize("SIMPLIFY_ROUNDS", 2)?;
    for (round, order) in [lanes.clone(), reversed]
        .into_iter()
        .take(round_count)
        .enumerate()
    {
        for lane in &order {
            let mut times = Vec::with_capacity(samples);
            let warm_start = Instant::now();
            let mut warmups = 0usize;
            let mut first = None;
            loop {
                let warming = warmups < warmup_calls || warm_start.elapsed() < warmup_time;
                let last = !warming && times.len() + 1 == samples;
                let start = Instant::now();
                let stop;
                let mut finals = Vec::new();
                match lane.as_str() {
                    "cpu-only" => {
                        let results: Vec<_> = if threads <= 1 {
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
                        stop = start.elapsed();
                        black_box(&results);
                        if last {
                            finals = results;
                        }
                    }
                    "gpu-cpu" => {
                        let results: Vec<_> = if threads <= 1 {
                            simplifiers
                                .iter_mut()
                                .zip(&assets)
                                .map(|(simplifier, asset)| simplifier.simplify(asset, options))
                                .collect::<std::result::Result<_, _>>()?
                        } else {
                            pool.install(|| {
                                simplifiers
                                    .par_iter_mut()
                                    .zip(assets.par_iter())
                                    .map(|(simplifier, asset)| simplifier.simplify(asset, options))
                                    .collect::<std::result::Result<_, _>>()
                            })?
                        };
                        stop = start.elapsed();
                        black_box(&results);
                        if last {
                            finals = results;
                        }
                    }
                    "gpu-seed-only" => {
                        let mut outputs = Vec::with_capacity(copies);
                        for (simplifier, asset) in simplifiers.iter_mut().zip(&assets) {
                            outputs.push(simplifier.seed_resident(asset)?);
                        }
                        for output in outputs.iter_mut() {
                            pollster::block_on(output.wait_retain())?;
                        }
                        stop = start.elapsed();
                        black_box(&outputs);
                        if last {
                            // Exactness of the resident seed: the first
                            // downloaded seed must reproduce the CPU result,
                            // every other member's seed must equal it bitwise
                            // (the members share one mesh).
                            let mut first_seed: Option<Vec<u64>> = None;
                            for output in outputs {
                                let seed = pollster::block_on(output.download())?;
                                let bits: Vec<u64> =
                                    seed.costs().iter().map(|cost| cost.to_bits()).collect();
                                match &first_seed {
                                    None => {
                                        finals.push(
                                            crater::gpu_simplify::simplify_mesh_seeded(
                                                &mesh, options, &seed,
                                            )?,
                                        );
                                        first_seed = Some(bits);
                                    }
                                    Some(first) if *first == bits => {
                                        finals.push(finals[0].clone());
                                    }
                                    Some(_) => return Err("member seeds differ".into()),
                                }
                            }
                        }
                    }
                    other => return Err(format!("unknown lane {other}").into()),
                }
                let elapsed = stop.as_secs_f64() * 1000.0;
                first.get_or_insert(elapsed);
                if warming {
                    warmups += 1;
                } else {
                    times.push(elapsed);
                }
                if last {
                    if finals.len() != copies || finals.iter().any(|result| !same(result, &reference))
                    {
                        return Err(format!("{lane} result differs from simplify_mesh").into());
                    }
                    break;
                }
            }
            eprintln!("simplify {kind} {scale} x{copies} round {round} {lane} done");
            rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                "warmups": warmups, "distribution": distribution(&times)}));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "simplify",
            "fixture": kind, "scale": scale, "copies": copies, "ratio": ratio,
            "threads": threads,
            "triangles": mesh.triangle_count(), "vertices": mesh.vertex_count(),
            "output_triangles": reference.mesh.triangle_count(),
            "output_vertices": reference.mesh.vertex_count(),
            "accepted_collapses": reference.report.accepted_collapses,
            "reference_cold_ms": reference_ms,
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
