//! Development screen, not certified competitor-matrix evidence.
//!
//! `curvature-gpu-screen SCALE COPIES SAMPLES [WARMUPS [CPU_SAMPLES]]`: curvature analysis
//! (mixed Voronoi areas) of a deformed sphere (SCALE = small | medium | huge
//! | giant) for COPIES prepared meshes. Three lanes (the user's three-lane
//! protocol, 2026-11-07):
//!
//! - `cpu-only`: `analyze_curvature`, the CPU's `MeshCurvature`;
//! - `gpu-cpu`: `GpuPreparedCurvature::analyze_resident` for every copy, then
//!   each downloaded into a `MeshCurvature` (topology and provenance from
//!   the preparation, values from the GPU), back-to-back calls;
//! - `gpu-only`: `analyze_resident` for every copy, then each waited (the
//!   values stay on the GPU; the clock stops at the fence);
//! - `gpu-cpu-scalars`: `analyze_resident` for every copy, then each emitted
//!   with `download_mean_gaussian` (signed mean and Gaussian curvature only,
//!   8 bytes per vertex instead of the full analysis). Its last call must
//!   equal the same fields of a full download bit for bit.
//!
//! `first_ms` is the first call of round 0 (one hit); `sustained_ms` is the
//! wall time of the measured back-to-back stream divided by its calls.
//! Warmup of at least WARMUPS (default 5) calls and 500 ms, two lane orders;
//! the last call of each lane must match the CPU (signed mean curvature and
//! Gaussian curvature within 1e-4 of the curvature scale, same definedness).
// The competitors' runners allocate with mimalloc (Trueform's own, MeshLib's
// packaged one). With the Windows system heap every large fresh output is
// mapped and faulted in again per call, which the lanes that return an owned
// result would pay and the competitors would not.
#[cfg(windows)]
#[global_allocator]
static GLOBAL_ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::{error::Error, hint::black_box, time::Instant};

use crater::curvature::{CurvatureOptions, MeshCurvature, analyze_curvature};
use crater::gpu_asset::GpuMeshDevice;
use crater::primitives;
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const WARMUPS: usize = 5;
const WARMUP_TIME: std::time::Duration = std::time::Duration::from_millis(500);

fn distribution(samples: Vec<f64>) -> Value {
    let mut ordered = samples.clone();
    ordered.sort_by(f64::total_cmp);
    let quantile = |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    let mean = ordered.iter().sum::<f64>() / ordered.len() as f64;
    json!({"median_ms": quantile(0.5), "p95_ms": quantile(0.95), "p99_ms": quantile(0.99),
        "mean_ms": mean})
}

fn check(result: &MeshCurvature, reference: &MeshCurvature) -> Result<()> {
    for (g, c) in result.vertices.iter().zip(&reference.vertices) {
        let close = |a: Option<f64>, b: Option<f64>| match (a, b) {
            (Some(a), Some(b)) => (a - b).abs() <= 1.0e-4 * b.abs().max(1.0),
            (None, None) => true,
            _ => false,
        };
        if !close(g.signed_mean_curvature, c.signed_mean_curvature)
            || !close(g.gaussian_curvature, c.gaussian_curvature)
        {
            return Err(format!("vertex {} differs", c.source_vertex).into());
        }
    }
    Ok(())
}

/// The compact emit must carry the full download's f32 values bit for bit,
/// NaN exactly where the full analysis has no value.
fn check_scalars(scalars: &[[f32; 2]], full: &MeshCurvature) -> Result<()> {
    if scalars.len() != full.vertices.len() {
        return Err("scalar emit has a different vertex count".into());
    }
    for (pair, vertex) in scalars.iter().zip(&full.vertices) {
        let fields = [vertex.signed_mean_curvature, vertex.gaussian_curvature];
        for (value, field) in pair.iter().zip(fields) {
            let same = match field {
                Some(expected) => {
                    !expected.is_nan() && value.to_bits() == (expected as f32).to_bits()
                }
                None => value.is_nan(),
            };
            if !same {
                return Err(
                    format!("scalar emit differs at vertex {}", vertex.source_vertex).into(),
                );
            }
        }
    }
    Ok(())
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (scale, copies, samples, warmup_calls) = match args.as_slice() {
        [scale, copies, samples] => (scale, copies.parse()?, samples.parse()?, WARMUPS),
        [scale, copies, samples, warmups] => {
            (scale, copies.parse()?, samples.parse()?, warmups.parse()?)
        }
        [scale, copies, samples, warmups, _] => {
            (scale, copies.parse()?, samples.parse()?, warmups.parse()?)
        }
        _ => {
            return Err(
                "usage: curvature-gpu-screen SCALE COPIES SAMPLES [WARMUPS [CPU_SAMPLES]]".into(),
            );
        }
    };
    let (copies, samples): (usize, usize) = (copies, samples);
    // The CPU lane of Giant x10 takes ~10 s per call; CPU_SAMPLES bounds it.
    let cpu_samples: usize = match args.get(4) {
        Some(value) => value.parse()?,
        None => samples,
    };
    let (segments, rings) = match scale.as_str() {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        _ => return Err("scale must be small|medium|huge|giant".into()),
    };
    let mesh = primitives::deformed_sphere(1.0, segments, rings)?;
    let options = CurvatureOptions::default();
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let mut gpu = (0..copies)
        .map(|_| device.prepare_curvature(&mesh, options))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let reference = analyze_curvature(&mesh, options)?;
    let lanes = ["cpu-only", "gpu-cpu", "gpu-cpu-scalars", "gpu-only"];
    let reversed = ["gpu-only", "gpu-cpu-scalars", "gpu-cpu", "cpu-only"];
    let mut rounds = Vec::new();
    for (round, order) in [lanes, reversed].into_iter().enumerate() {
        for lane in order {
            let samples = if lane == "cpu-only" {
                cpu_samples
            } else {
                samples
            };
            let mut times = Vec::with_capacity(samples);
            let warm_start = Instant::now();
            let mut warmups = 0usize;
            let mut first = None;
            let mut stream_start = None;
            let mut stream_wall = 0.0;
            loop {
                let warming = warmups < warmup_calls || warm_start.elapsed() < WARMUP_TIME;
                let last = !warming && times.len() + 1 == samples;
                let start = Instant::now();
                let mut results = Vec::with_capacity(copies);
                // Like `results`, dropped after the clock stops.
                let mut scalars: Vec<Vec<[f32; 2]>> = Vec::new();
                if lane == "cpu-only" {
                    for _ in 0..copies {
                        results.push(analyze_curvature(&mesh, options)?);
                    }
                } else if lane == "gpu-only" {
                    let runs = gpu
                        .iter_mut()
                        .map(|prepared| prepared.analyze_resident())
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    for run in runs {
                        pollster::block_on(run.wait())?;
                    }
                    if last {
                        // Verification only, after the timer below.
                        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                        let stream = *stream_start.get_or_insert(start);
                        stream_wall = stream.elapsed().as_secs_f64() * 1000.0;
                        times.push(elapsed);
                        for prepared in gpu.iter_mut() {
                            let result =
                                pollster::block_on(prepared.analyze_resident()?.download())?;
                            check(&result, &reference)?;
                        }
                        break;
                    }
                } else if lane == "gpu-cpu-scalars" {
                    let runs = gpu
                        .iter_mut()
                        .map(|prepared| prepared.analyze_resident())
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    for run in runs {
                        scalars.push(pollster::block_on(run.download_mean_gaussian())?);
                    }
                    black_box(&scalars);
                    if last {
                        // Verification only, after the timer below.
                        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                        let stream = *stream_start.get_or_insert(start);
                        stream_wall = stream.elapsed().as_secs_f64() * 1000.0;
                        times.push(elapsed);
                        for (prepared, scalars) in gpu.iter_mut().zip(&scalars) {
                            let full = pollster::block_on(prepared.analyze_resident()?.download())?;
                            check(&full, &reference)?;
                            check_scalars(scalars, &full)?;
                        }
                        break;
                    }
                } else {
                    let runs = gpu
                        .iter_mut()
                        .map(|prepared| prepared.analyze_resident())
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    for run in runs {
                        results.push(pollster::block_on(run.download())?);
                    }
                }
                black_box(&results);
                let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                first.get_or_insert(elapsed);
                if warming {
                    warmups += 1;
                } else {
                    let stream = *stream_start.get_or_insert(start);
                    stream_wall = stream.elapsed().as_secs_f64() * 1000.0;
                    times.push(elapsed);
                }
                if last {
                    for result in &results {
                        check(result, &reference)?;
                    }
                    break;
                }
            }
            eprintln!("curvature {scale} x{copies} round {round} {lane} done");
            let calls = times.len();
            rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                "samples": calls, "sustained_ms": stream_wall / calls as f64,
                "distribution": distribution(times)}));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "curvature-analysis",
            "scale": scale, "copies": copies, "vertices": mesh.vertex_count(),
            "warmups": warmup_calls, "samples": samples, "cpu_samples": cpu_samples,
            "adapter": format!("{} ({:?})", device.adapter_name(), device.adapter_backend()),
            "protocol": "three-lanes-2026-11-07", "rounds": rounds,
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
