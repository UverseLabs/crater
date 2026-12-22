//! Development screen, not certified competitor-matrix evidence.
//!
//! `smoothing-policy-gpu-screen SCALE COPIES SAMPLES SET [WARMUPS]`: 10
//! smoothing iterations of a deformed sphere (SCALE = small | medium | huge |
//! giant) for COPIES prepared sources, with SET = `laplacian` (default
//! options: Laplacian 0.5, uniform, fixed features) or `taubin-id` (Taubin
//! 0.6 / -0.63 with inverse-distance weights). Both lanes return CPU
//! positions:
//!
//! - `cpu`: `PreparedMeshSmoothing::smooth_positions`;
//! - `gpu-download`: `GpuPreparedMeshSmoothing::smooth_resident` for every
//!   copy, then each downloaded (tight xyz);
//! - `cpu-upload`: CPU positions uploaded into the resident destination,
//!   then a fence, against
//! - `gpu-resident`: `smooth_resident` for every copy, then each waited.
//!
//! `SMOOTH_ITERATIONS=n` overrides the 10 iterations (per-pass slopes).
//! Warmup of at least WARMUPS (default 10) calls and 500 ms, two lane
//! orders; the last call of each lane must be within 1e-5 of the bounding
//! diagonal of the CPU positions.
// The competitors' runners allocate with mimalloc (Trueform's own, MeshLib's
// packaged one). With the Windows system heap every large fresh output is
// mapped and faulted in again per call, which the lanes that return an owned
// result would pay and the competitors would not.
#[cfg(windows)]
#[global_allocator]
static GLOBAL_ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::{error::Error, hint::black_box, time::Instant};

use crater::gpu_asset::GpuMeshDevice;
use crater::{
    MeshSmoothingOptions, PreparedMeshSmoothing, SmoothingMethod, SmoothingWeighting, Vec3,
    primitives,
};
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const WARMUPS: usize = 10;
const WARMUP_TIME: std::time::Duration = std::time::Duration::from_millis(500);

fn distribution(samples: Vec<f64>) -> Value {
    let mut ordered = samples.clone();
    ordered.sort_by(f64::total_cmp);
    let quantile = |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    json!({"median_ms": quantile(0.5), "p95_ms": quantile(0.95), "p99_ms": quantile(0.99)})
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (scale, copies, samples, set, warmup_calls) = match args.as_slice() {
        [scale, copies, samples, set] => (scale, copies.parse()?, samples.parse()?, set, WARMUPS),
        [scale, copies, samples, set, warmups] => (
            scale,
            copies.parse()?,
            samples.parse()?,
            set,
            warmups.parse()?,
        ),
        _ => {
            return Err(
                "usage: smoothing-policy-gpu-screen SCALE COPIES SAMPLES SET [WARMUPS]".into(),
            );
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
    let options = match set.as_str() {
        "laplacian" => MeshSmoothingOptions {
            iterations: 10,
            ..Default::default()
        },
        "taubin-id" => MeshSmoothingOptions {
            iterations: 10,
            method: SmoothingMethod::Taubin {
                forward_relaxation: 0.6,
                reverse_relaxation: -0.63,
            },
            weighting: SmoothingWeighting::InverseDistance,
            ..Default::default()
        },
        _ => return Err("set must be laplacian|taubin-id".into()),
    };
    let mut options = options;
    if let Ok(iterations) = std::env::var("SMOOTH_ITERATIONS") {
        options.iterations = iterations.parse()?;
    }
    let mesh = primitives::deformed_sphere(1.0, segments, rings)?;
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let cpu: Vec<_> = (0..copies)
        .map(|_| PreparedMeshSmoothing::new(&mesh))
        .collect();
    let mut gpu = cpu
        .iter()
        .map(|prepared| device.prepare_mesh_smoothing(prepared))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let reference = cpu[0].smooth_positions(options)?;
    let bounds = mesh.bounds();
    let tolerance = 1.0e-5 * (bounds.max - bounds.min).length();
    let check = |positions: &[[f32; 3]]| -> Result<()> {
        let worst = positions
            .iter()
            .zip(&reference)
            .map(|(a, b)| (Vec3::from(*a) - Vec3::from(*b)).length())
            .fold(0.0f32, f32::max);
        if worst > tolerance {
            return Err(format!("GPU positions differ by {worst}").into());
        }
        Ok(())
    };
    let lanes = ["cpu", "gpu-download", "cpu-upload", "gpu-resident"];
    let reversed = ["gpu-resident", "cpu-upload", "gpu-download", "cpu"];
    let mut rounds = Vec::new();
    for (round, order) in [lanes, reversed].into_iter().enumerate() {
        for lane in order {
            let mut times = Vec::with_capacity(samples);
            let warm_start = Instant::now();
            let mut warmups = 0usize;
            let mut first = None;
            loop {
                let warming = warmups < warmup_calls || warm_start.elapsed() < WARMUP_TIME;
                let last = !warming && times.len() + 1 == samples;
                let start = Instant::now();
                let mut results = Vec::with_capacity(copies);
                match lane {
                    "cpu" => {
                        for prepared in &cpu {
                            results.push(prepared.smooth_positions(options)?);
                        }
                    }
                    "cpu-upload" => {
                        for (prepared, resident) in cpu.iter().zip(gpu.iter_mut()) {
                            let positions = prepared.smooth_positions(options)?;
                            pollster::block_on(
                                resident
                                    .upload_cpu_positions_resident(&positions, options)?
                                    .wait(),
                            )?;
                            if last {
                                results.push(positions);
                            }
                        }
                    }
                    "gpu-resident" => {
                        let runs = gpu
                            .iter_mut()
                            .map(|prepared| prepared.smooth_resident(options))
                            .collect::<std::result::Result<Vec<_>, _>>()?;
                        for run in runs {
                            pollster::block_on(run.wait())?;
                        }
                    }
                    _ => {
                        let runs = gpu
                            .iter_mut()
                            .map(|prepared| prepared.smooth_resident(options))
                            .collect::<std::result::Result<Vec<_>, _>>()?;
                        for run in runs {
                            results.push(pollster::block_on(run.download())?.positions);
                        }
                    }
                }
                black_box(&results);
                let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                first.get_or_insert(elapsed);
                if warming {
                    warmups += 1;
                } else {
                    times.push(elapsed);
                }
                if last {
                    for positions in &results {
                        check(positions)?;
                    }
                    break;
                }
            }
            eprintln!("smoothing {scale} {set} x{copies} round {round} {lane} done");
            rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                "distribution": distribution(times)}));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "mesh-smoothing-positions",
            "scale": scale, "copies": copies, "set": set, "iterations": options.iterations,
            "vertices": mesh.vertex_count(), "warmups": warmup_calls, "samples": samples,
            "rounds": rounds,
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
