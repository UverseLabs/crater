//! Development screen, not certified competitor-matrix evidence.
//!
//! `oriented-bounds-gpu-screen SCALE COPIES SAMPLES [WARMUPS]`: minimum-volume
//! hull facet-frame box (`BoundsMethod::HullFacetFrames`, default options) of
//! a deformed sphere's vertices (SCALE = small | medium | huge | giant),
//! rotated and stretched, for COPIES prepared point sets (hull cached by a
//! first call). Both lanes return the CPU's `OrientedBox`:
//!
//! - `cpu`: `PreparedOrientedBounds::bounds` (parallel exact frame scoring);
//! - `gpu`: `PreparedOrientedBounds::bounds_gpu` (f32 frame scoring on the
//!   GPU, exact CPU evaluation of the frames near the best).
//!
//! Warmup of at least WARMUPS (default 3) calls and 500 ms, two lane orders;
//! the last call of each lane must equal the CPU box. `reference_ms` times
//! the first (one-hit) CPU call; `CRATER_SCREEN_LANES=gpu` skips the
//! CPU lane for sizes where it takes minutes, and `OBB_GPU_REFERENCE=1`
//! replaces the CPU reference call by the first GPU call (GPU A/B only).
//!
//! Minute-long CPU cells (2026-11-08): `OBB_REFERENCE_OUT=FILE` writes the
//! reference box's `Debug` text (shortest round-trip f64s, so equal text
//! means bit-equal values, -0.0 included); `OBB_REFERENCE_IN=FILE` requires
//! the reference to have that exact text, so a GPU-referenced run (in the
//! GPU lock) is still checked bit for bit against a CPU box computed in a
//! separate process. Every lane's last call is compared by `Debug` text as
//! well as `==`. `OBB_ROUNDS=1` runs one lane order only; WARMUPS = 0 means
//! no warmup at all (CPU one-hit + SAMPLES calls). Lane `screen` times
//! `gpu_screen_selection` alone (GPU screen + selection readback, without
//! the exact CPU finish), for profiling only.
use std::{error::Error, hint::black_box, time::Instant};

use crater::gpu_asset::GpuMeshDevice;
use crater::oriented_bounds::{BoundsMethod, FacetFrameOptions, PreparedOrientedBounds};
use crater::primitives;
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const WARMUPS: usize = 3;
const WARMUP_TIME: std::time::Duration = std::time::Duration::from_millis(500);

fn distribution(samples: Vec<f64>) -> Value {
    let mut ordered = samples.clone();
    ordered.sort_by(f64::total_cmp);
    let quantile = |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    json!({"median_ms": quantile(0.5), "p95_ms": quantile(0.95), "p99_ms": quantile(0.99),
        "max_ms": ordered[ordered.len() - 1], "count": ordered.len()})
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (scale, copies, samples, warmup_calls) = match args.as_slice() {
        [scale, copies, samples] => (scale, copies.parse()?, samples.parse()?, WARMUPS),
        [scale, copies, samples, warmups] => {
            (scale, copies.parse()?, samples.parse()?, warmups.parse()?)
        }
        _ => return Err("usage: oriented-bounds-gpu-screen SCALE COPIES SAMPLES [WARMUPS]".into()),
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
    let (s, c) = 0.7f32.sin_cos();
    let points: Vec<[f32; 3]> = mesh
        .vertices()
        .iter()
        .map(|&[x, y, z]| {
            let (x, y) = (2.5 * x, 0.8 * y);
            let (x, y) = (c * x - s * y, s * x + c * y);
            let (y, z) = (c * y - s * z, s * y + c * z);
            [x + 10.0, y - 3.0, z + 0.5]
        })
        .collect();
    let method = BoundsMethod::HullFacetFrames(FacetFrameOptions::default());
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let prepared: Vec<_> = (0..copies)
        .map(|_| PreparedOrientedBounds::from_points(&points))
        .collect::<std::result::Result<_, _>>()?;
    // `OBB_GPU_REFERENCE=1` (GPU A/B screens of minute-long CPU cells):
    // the reference is the first GPU call, whose equality with the CPU box
    // the tests and the CPU-referenced screens establish.
    let gpu_reference = std::env::var("OBB_GPU_REFERENCE").is_ok_and(|v| v == "1");
    let start = Instant::now();
    let reference = if gpu_reference {
        pollster::block_on(prepared[0].bounds_gpu(method, &device))?
    } else {
        prepared[0].bounds(method)?
    };
    let reference_ms = start.elapsed().as_secs_f64() * 1000.0;
    let reference_text = format!("{reference:?}");
    if let Ok(path) = std::env::var("OBB_REFERENCE_OUT") {
        std::fs::write(path, &reference_text)?;
    }
    let reference_checked = match std::env::var("OBB_REFERENCE_IN") {
        Ok(path) => {
            if std::fs::read_to_string(path)? != reference_text {
                return Err("reference differs from the stored CPU box".into());
            }
            true
        }
        Err(_) => !gpu_reference,
    };
    let rounds_wanted: usize = std::env::var("OBB_ROUNDS")
        .ok()
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(2);
    for bounds in &prepared[1..] {
        // Builds and caches the hull of every copy.
        pollster::block_on(bounds.bounds_gpu(method, &device))?;
    }
    let only = std::env::var("CRATER_SCREEN_LANES").ok();
    let lanes = ["cpu", "gpu", "screen"];
    let mut rounds = Vec::new();
    for (round, order) in [lanes, [lanes[2], lanes[1], lanes[0]]]
        .into_iter()
        .enumerate()
        .take(rounds_wanted)
    {
        for lane in order {
            // `screen` is opt-in (profiling).
            if lane == "screen" && only.is_none() {
                continue;
            }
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
                let warming = warmups < warmup_calls
                    || (warmup_calls > 0 && warm_start.elapsed() < WARMUP_TIME);
                let last = !warming && times.len() + 1 == samples;
                let start = Instant::now();
                let mut results = Vec::with_capacity(copies);
                let mut selections = Vec::new();
                for bounds in &prepared {
                    match lane {
                        "cpu" => results.push(bounds.bounds(method)?),
                        "gpu" => {
                            results.push(pollster::block_on(bounds.bounds_gpu(method, &device))?)
                        }
                        _ => selections.push(pollster::block_on(
                            bounds.gpu_screen_selection(FacetFrameOptions::default(), &device),
                        )?),
                    }
                }
                black_box((&results, &selections));
                let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                first.get_or_insert(elapsed);
                if warming {
                    warmups += 1;
                } else {
                    times.push(elapsed);
                }
                if last {
                    if results.iter().any(|result| {
                        *result != reference || format!("{result:?}") != reference_text
                    }) {
                        return Err("result differs from the CPU box".into());
                    }
                    break;
                }
            }
            eprintln!("oriented bounds {scale} x{copies} round {round} {lane} done");
            rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                "distribution": distribution(times)}));
        }
    }
    // Frames the certified GPU screen hands to the exact CPU evaluation.
    let selection = pollster::block_on(
        prepared[0].gpu_screen_selection(FacetFrameOptions::default(), &device),
    )?;
    let (candidate_frames, selected_frames) = selection.unzip();
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "oriented-bounds-hull-facet-frames",
            "scale": scale, "copies": copies, "points": points.len(),
            "volume": reference.volume, "reference_ms": reference_ms,
            "reference": if gpu_reference { "first-gpu-call" } else { "cpu" },
            "reference_bit_checked_against_cpu": reference_checked,
            "last_call_bit_equal": true,
            "warmups": warmup_calls, "samples": samples, "rounds": rounds,
            "candidate_frames": candidate_frames, "selected_frames": selected_frames,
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
