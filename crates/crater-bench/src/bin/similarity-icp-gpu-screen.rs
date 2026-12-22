//! Development screen, not certified competitor-matrix evidence.
//!
//! `similarity-icp-gpu-screen SCALE COPIES SAMPLES MAX_SAMPLES [WARMUPS]`:
//! point-to-surface proper-similarity ICP of a deformed sphere's vertices
//! (SCALE = small | medium | huge | giant), scaled by 1.08, rotated 6° and
//! translated, back onto the sphere, for COPIES independent registrations,
//! with MAX_SAMPLES evenly sampled source points (`all` for every vertex)
//! and otherwise default options (50 iterations, trim 0.9, Huber 0.05).
//! Lanes:
//!
//! - `cpu` (cpu-only): `register_points_similarity_to_prepared_surface`
//!   (certified f64 closest points, 16 threads) per registration;
//! - `gpu` (gpu-cpu): `GpuPreparedSimilarityIcp::run` per registration:
//!   every iteration in one submission and one readback, result on the
//!   host;
//! - `gpu-resident` (gpu-only): `submit_resident` per registration, clock
//!   stopped at the completion fences (downloaded after the clock).
//!
//! Warmup of at least WARMUPS (default 5) calls and 500 ms, two lane orders;
//! the last call of each lane must agree with the CPU transform within 1e-4
//! (every matrix entry) with the same termination and count.
use std::{error::Error, hint::black_box, time::Instant};

use crater::gpu_asset::GpuMeshDevice;
use crater::registration::PreparedRegistrationSurface;
use crater::similarity_registration::{
    SimilarityIcpOptions, register_points_similarity_to_prepared_surface,
};
use crater::{Mat4, Quat, Vec3, primitives};
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const WARMUPS: usize = 5;
const WARMUP_TIME: std::time::Duration = std::time::Duration::from_millis(500);

fn distribution(samples: Vec<f64>) -> Value {
    let mut ordered = samples.clone();
    ordered.sort_by(f64::total_cmp);
    let quantile = |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    json!({"median_ms": quantile(0.5), "p95_ms": quantile(0.95), "p99_ms": quantile(0.99)})
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (scale, copies, samples, maximum, warmup_calls) = match args.as_slice() {
        [scale, copies, samples, maximum] => {
            (scale, copies.parse()?, samples.parse()?, maximum, WARMUPS)
        }
        [scale, copies, samples, maximum, warmups] => (
            scale,
            copies.parse()?,
            samples.parse()?,
            maximum,
            warmups.parse()?,
        ),
        _ => {
            return Err(
                "usage: similarity-icp-gpu-screen SCALE COPIES SAMPLES MAX_SAMPLES [WARMUPS]"
                    .into(),
            );
        }
    };
    let (copies, samples): (usize, usize) = (copies, samples);
    let maximum_samples = if maximum == "all" {
        None
    } else {
        Some(maximum.parse()?)
    };
    let (segments, rings) = match scale.as_str() {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        _ => return Err("scale must be small|medium|huge|giant".into()),
    };
    rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build_global()?;
    let target = primitives::deformed_sphere(1.0, segments, rings)?;
    let moved = Mat4::from_scale_rotation_translation(
        Vec3::splat(1.08),
        Quat::from_axis_angle(Vec3::new(0.3, 1.0, 0.2).normalize(), 6f32.to_radians()),
        Vec3::new(0.04, -0.03, 0.02),
    );
    let source: Vec<Vec3> = target
        .vertices()
        .iter()
        .map(|&p| moved.transform_point3(Vec3::from(p)))
        .collect();
    let options = SimilarityIcpOptions {
        maximum_samples,
        ..Default::default()
    };
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let cpu: Vec<_> = (0..copies)
        .map(|_| PreparedRegistrationSurface::new(&target))
        .collect::<std::result::Result<_, _>>()?;
    let mut gpu = (0..copies)
        .map(|_| -> Result<_> {
            Ok(device
                .prepare_mesh_query(&target)?
                .prepare_similarity_icp(&source, options)?)
        })
        .collect::<Result<Vec<_>>>()?;
    let reference = register_points_similarity_to_prepared_surface(&source, &cpu[0], options)?;
    let check = |transform: Mat4, termination, iterations: usize| -> Result<()> {
        let difference = (transform - reference.transform)
            .to_cols_array()
            .iter()
            .fold(0.0f32, |m, v| m.max(v.abs()));
        if difference > 1.0e-4
            || termination != reference.report.termination
            || iterations != reference.report.iterations.len()
        {
            return Err(format!("result differs by {difference}").into());
        }
        Ok(())
    };
    let lanes = ["cpu", "gpu", "gpu-resident"];
    let mut rounds = Vec::new();
    for (round, order) in [lanes, [lanes[2], lanes[1], lanes[0]]].into_iter().enumerate() {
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
                // The GPU-only lane stops the clock at the completion fence
                // and downloads afterwards (for the check).
                let mut fence = None;
                if lane == "gpu-resident" {
                    let mut runs = gpu
                        .iter_mut()
                        .map(|prepared| prepared.submit_resident())
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    for run in &mut runs {
                        pollster::block_on(run.wait())?;
                    }
                    fence = Some(start.elapsed());
                    for run in runs {
                        let result = pollster::block_on(run.download())?;
                        results.push((
                            result.transform,
                            result.report.termination,
                            result.report.iterations.len(),
                        ));
                    }
                } else if lane == "cpu" {
                    for surface in &cpu {
                        let result = register_points_similarity_to_prepared_surface(
                            &source, surface, options,
                        )?;
                        results.push((
                            result.transform,
                            result.report.termination,
                            result.report.iterations.len(),
                        ));
                    }
                } else {
                    for prepared in gpu.iter_mut() {
                        let result = pollster::block_on(prepared.run())?;
                        results.push((
                            result.transform,
                            result.report.termination,
                            result.report.iterations.len(),
                        ));
                    }
                }
                black_box(&results);
                let elapsed = fence.unwrap_or_else(|| start.elapsed()).as_secs_f64() * 1000.0;
                first.get_or_insert(elapsed);
                if warming {
                    warmups += 1;
                } else {
                    times.push(elapsed);
                }
                if last {
                    for &(transform, termination, iterations) in &results {
                        check(transform, termination, iterations)?;
                    }
                    break;
                }
            }
            eprintln!("similarity icp {scale} {maximum} x{copies} round {round} {lane} done");
            rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                "distribution": distribution(times)}));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "similarity-icp-point-to-surface",
            "scale": scale, "copies": copies, "maximum_samples": maximum,
            "sampled_points": reference.report.sampled_point_count,
            "triangles": target.triangle_count(),
            "iterations": reference.report.iterations.len(),
            "termination": format!("{:?}", reference.report.termination),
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
