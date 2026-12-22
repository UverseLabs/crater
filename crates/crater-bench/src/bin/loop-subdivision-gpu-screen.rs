//! Development screen, not certified competitor-matrix evidence.
//!
//! `loop-subdivision-gpu-screen SCALE COPIES SAMPLES [WARMUPS]`: one Loop
//! subdivision step (default boundary and irregular rules) of a deformed
//! sphere (SCALE = small | medium | huge | giant) for COPIES meshes:
//!
//! - `cpu`: `subdivide_mesh` (mesh and full report);
//! - `gpu`: `GpuPreparedMidpointSubdivision::subdivide_resident` of a plan
//!   from `GpuMeshCopyEngine::prepare_subdivision`, then `download` (mesh,
//!   vertex origins and triangle provenance on the CPU);
//! - `gpu-resident`: the same dispatch, waited on, output kept on the GPU.
//!
//! Warmup of at least WARMUPS (default 3) calls and 500 ms, two lane orders;
//! the last downloaded mesh must equal the CPU mesh bitwise.
//! `CRATER_SCREEN_LANES=gpu,gpu-resident` skips the CPU lane where one
//! call takes many seconds; `reference_ms` times the one-hit CPU call.
//! `CRATER_SUBDIVISION_SCHEME=midpoint` screens midpoint subdivision.
//! `CRATER_SCREEN_DUMP=PATH` only writes the fixture for the Manifold
//! proxy (`benchmarks/adapters/manifold-subdivision-proxy`).
//! `one_hit_ms` times the COPIES calls before any warmup of this mesh: CPU
//! `subdivide_mesh`; GPU `prepare_subdivision`, dispatch and download (or
//! wait, resident) from a just-uploaded asset (pipelines are compiled on a
//! tiny mesh first). `asset_upload_ms` is that upload (`prepare_mesh`),
//! which a CPU-resident input adds once. `CRATER_ONE_HIT_REPEATS=R`
//! repeats the one-hit lanes R times, interleaved, each GPU repeat from a
//! freshly uploaded asset: `one_hit_ms` is then the median of the R
//! samples (`one_hit_first_ms` the first, `one_hit_samples_ms` all), and
//! `one_hit_prepare_ms` the median `prepare_subdivision` share of a copy.
use std::{error::Error, hint::black_box, time::Instant};

use crater::gpu_asset::GpuMeshDevice;
use crater::{
    GpuMeshCopyEngine, MeshSubdivisionOptions, SubdivisionScheme, primitives, subdivide_mesh,
};
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const WARMUPS: usize = 3;
const WARMUP_TIME: std::time::Duration = std::time::Duration::from_millis(500);

fn distribution(samples: Vec<f64>) -> Value {
    let mut ordered = samples.clone();
    ordered.sort_by(f64::total_cmp);
    let quantile = |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    json!({"median_ms": quantile(0.5), "p95_ms": quantile(0.95), "p99_ms": quantile(0.99)})
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (scale, copies, samples, warmup_calls) = match args.as_slice() {
        [scale, copies, samples] => (scale, copies.parse()?, samples.parse()?, WARMUPS),
        [scale, copies, samples, warmups] => {
            (scale, copies.parse()?, samples.parse()?, warmups.parse()?)
        }
        _ => {
            return Err("usage: loop-subdivision-gpu-screen SCALE COPIES SAMPLES [WARMUPS]".into());
        }
    };
    let (copies, samples): (usize, usize) = (copies, samples);
    let (segments, rings) = match scale.as_str() {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        _ => return Err("scale must be small|medium|huge|giant".into()),
    };
    let mesh = primitives::deformed_sphere(1.0, segments, rings)?;
    if let Ok(path) = std::env::var("CRATER_SCREEN_DUMP") {
        // Vertex and triangle counts (u32), positions (f32), indices (u32).
        let mut bytes = Vec::new();
        bytes.extend((mesh.vertex_count() as u32).to_le_bytes());
        bytes.extend((mesh.triangle_count() as u32).to_le_bytes());
        bytes.extend(mesh.vertices().as_flattened().iter().flat_map(|v| v.to_le_bytes()));
        bytes.extend(mesh.triangles().as_flattened().iter().flat_map(|v| v.to_le_bytes()));
        std::fs::write(path, bytes)?;
        return Ok(());
    }
    let scheme = match std::env::var("CRATER_SUBDIVISION_SCHEME").as_deref() {
        Ok("midpoint") => SubdivisionScheme::Midpoint,
        Ok("loop") | Err(_) => SubdivisionScheme::Loop,
        Ok(other) => return Err(format!("unknown subdivision scheme {other}").into()),
    };
    let options = MeshSubdivisionOptions {
        scheme,
        ..Default::default()
    };
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let engine = pollster::block_on(GpuMeshCopyEngine::new(device.clone()))?;
    // Process warmup on a tiny mesh: pipelines compile on first use.
    {
        let tiny = primitives::deformed_sphere(1.0, 8, 4)?;
        let asset = device.prepare_mesh(&tiny)?;
        let mut plan = engine.prepare_subdivision(&asset, options, Default::default())?;
        black_box(pollster::block_on(plan.subdivide_resident()?.download())?);
    }
    // One hit per copy from a CPU mesh: asset upload (`asset_ms`), then
    // prepare, dispatch and download (or wait) from the resident asset.
    // `CRATER_ONE_HIT_REPEATS` repeats the three one-hit lanes
    // (download, resident, CPU), interleaved, each from a fresh asset.
    let repeats: usize = std::env::var("CRATER_ONE_HIT_REPEATS")
        .ok()
        .map(|value| value.parse())
        .transpose()?
        .unwrap_or(1)
        .max(1);
    let mut asset_ms = Vec::new();
    let mut prepare_one_hit_ms = Vec::new();
    let mut one_hit: [Vec<f64>; 3] = Default::default();
    for _ in 0..repeats {
        for (lane, samples) in one_hit.iter_mut().enumerate() {
            let mut total = 0.0;
            for _ in 0..copies {
                if lane == 2 {
                    let start = Instant::now();
                    black_box(subdivide_mesh(&mesh, options)?);
                    total += start.elapsed().as_secs_f64() * 1000.0;
                    continue;
                }
                let start = Instant::now();
                let asset = device.prepare_mesh(&mesh)?;
                let uploaded = Instant::now();
                let mut plan = engine.prepare_subdivision(&asset, options, Default::default())?;
                let prepared = Instant::now();
                if lane == 0 {
                    black_box(pollster::block_on(plan.subdivide_resident()?.download())?);
                } else {
                    pollster::block_on(plan.subdivide_resident()?.wait())?;
                }
                total += uploaded.elapsed().as_secs_f64() * 1000.0;
                asset_ms.push((uploaded - start).as_secs_f64() * 1000.0);
                prepare_one_hit_ms.push((prepared - uploaded).as_secs_f64() * 1000.0);
            }
            samples.push(total);
        }
    }
    let median = |values: &[f64]| {
        let mut ordered = values.to_vec();
        ordered.sort_by(f64::total_cmp);
        ordered[(ordered.len() - 1) / 2]
    };
    let asset = device.prepare_mesh(&mesh)?;
    let start = Instant::now();
    let mut plans = (0..copies)
        .map(|_| engine.prepare_subdivision(&asset, options, Default::default()))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let prepare_ms = start.elapsed().as_secs_f64() * 1000.0 / copies as f64;
    let start = Instant::now();
    let reference = subdivide_mesh(&mesh, options)?.mesh;
    let reference_ms = start.elapsed().as_secs_f64() * 1000.0;
    let only = std::env::var("CRATER_SCREEN_LANES").ok();
    let lanes = ["cpu", "gpu", "gpu-resident"];
    let mut rounds = Vec::new();
    for (round, order) in [lanes, [lanes[2], lanes[1], lanes[0]]]
        .into_iter()
        .enumerate()
    {
        for lane in order {
            if only
                .as_deref()
                .is_some_and(|only| !only.split(',').any(|l| l == lane))
            {
                continue;
            }
            let mut times = Vec::with_capacity(samples);
            let warm_start = Instant::now();
            let mut warmups = 0usize;
            let mut first = None;
            loop {
                let warming = warmups < warmup_calls || warm_start.elapsed() < WARMUP_TIME;
                let last = !warming && times.len() + 1 == samples;
                let start = Instant::now();
                let mut meshes = Vec::new();
                match lane {
                    "cpu" => {
                        for _ in 0..copies {
                            meshes.push(subdivide_mesh(&mesh, options)?.mesh);
                        }
                    }
                    "gpu" => {
                        for plan in &mut plans {
                            let resident = plan.subdivide_resident()?;
                            meshes.push(pollster::block_on(resident.download())?.mesh);
                        }
                    }
                    _ => {
                        // Every copy in flight, then each waited on.
                        let mut pending = Vec::new();
                        for plan in &mut plans {
                            pending.push(plan.subdivide_resident()?);
                        }
                        for resident in pending {
                            pollster::block_on(resident.wait())?;
                        }
                    }
                }
                black_box(&meshes);
                let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                first.get_or_insert(elapsed);
                if warming {
                    warmups += 1;
                } else {
                    times.push(elapsed);
                }
                if last {
                    for result in &meshes {
                        if result.vertices() != reference.vertices()
                            || result.triangles() != reference.triangles()
                        {
                            return Err(format!("{lane} result differs from the CPU").into());
                        }
                    }
                    break;
                }
            }
            eprintln!("loop subdivision {scale} x{copies} round {round} {lane} done");
            rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                "distribution": distribution(times)}));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified",
            "op": if scheme == SubdivisionScheme::Loop { "loop-subdivision-one-step" } else { "midpoint-subdivision-one-step" },
            "one_hit_ms": {"cpu": median(&one_hit[2]), "gpu": median(&one_hit[0]), "gpu-resident": median(&one_hit[1])},
            "one_hit_first_ms": {"cpu": one_hit[2][0], "gpu": one_hit[0][0], "gpu-resident": one_hit[1][0]},
            "one_hit_samples_ms": {"cpu": one_hit[2], "gpu": one_hit[0], "gpu-resident": one_hit[1]},
            "one_hit_prepare_ms": median(&prepare_one_hit_ms),
            "asset_upload_ms": median(&asset_ms), "one_hit_repeats": repeats,
            "scale": scale, "copies": copies, "vertices": mesh.vertex_count(),
            "output_vertices": reference.vertex_count(), "prepare_ms": prepare_ms, "reference_ms": reference_ms,
            "warmups": warmup_calls, "samples": samples, "rounds": rounds,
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
