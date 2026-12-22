//! Development screen, not certified competitor-matrix evidence.
//!
//! `icp-gpu-screen SCALE COPIES SAMPLES MAX_SAMPLES [WARMUPS]`: point-to-
//! surface rigid ICP of a deformed sphere's vertices (SCALE = small | medium
//! | huge | giant), moved by a 6° rotation and a translation, back onto the
//! sphere, for COPIES independent registrations, with MAX_SAMPLES evenly
//! sampled source points (`all` for every vertex) and otherwise default
//! options (50 iterations, trim 0.9, Huber 0.05). Lanes:
//!
//! - `cpu` (cpu-only): `register_points_to_prepared_surface` (certified
//!   f64 closest points, 16 threads) per registration;
//! - `gpu` (gpu-cpu): `GpuPreparedRigidIcp::submit` for every registration,
//!   then each finished: every iteration in one submission and one
//!   readback, result on the host;
//! - `gpu-resident` (gpu-only): `submit_resident` for every registration,
//!   clock stopped at the completion fences (downloaded after the clock);
//! - ×N only, `gpu-batch` (gpu-cpu) and `gpu-batch-resident` (gpu-only):
//!   one batch of the N registrations against one prepared mesh, every
//!   iteration's dispatches serving all of them.
//!
//! Warmup of at least WARMUPS (default 5) calls and 500 ms, two lane orders;
//! the last call of each lane must agree with the CPU transform within 1e-4
//! (rotation angle and translation) with the same termination and count.
//! `CRATER_ICP_EXPORT=PATH` writes the fixture for the Trueform screen
//! (`TICP`: vertex and source counts, target vertices, zero normals, source
//! points, f32) and exits.
use std::{error::Error, hint::black_box, time::Instant};

use crater::gpu_asset::GpuMeshDevice;
use crater::registration::{
    PreparedRegistrationSurface, RigidIcpOptions, register_points_to_prepared_surface,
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

/// Pool threads: `CRATER_SCREEN_THREADS` (default 16; MeshLib's TBB arena
/// uses all 32 logical processors of the host).
fn screen_threads() -> usize {
    std::env::var("CRATER_SCREEN_THREADS").map_or(16, |value| value.parse().expect("thread count"))
}

/// `CRATER_ICP_MAX_ITERATIONS` (default 50): the iteration cap, e.g. 3 to
/// match the iterations MeshLib's native ICP ran on these fixtures.
fn maximum_iterations() -> usize {
    std::env::var("CRATER_ICP_MAX_ITERATIONS").map_or(50, |value| value.parse().expect("iterations"))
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
            return Err("usage: icp-gpu-screen SCALE COPIES SAMPLES MAX_SAMPLES [WARMUPS]".into());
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
        .num_threads(screen_threads())
        .build_global()?;
    let target = primitives::deformed_sphere(1.0, segments, rings)?;
    let moved = Mat4::from_rotation_translation(
        Quat::from_axis_angle(Vec3::new(0.3, 1.0, 0.2).normalize(), 6f32.to_radians()),
        Vec3::new(0.04, -0.03, 0.02),
    );
    let source: Vec<Vec3> = target
        .vertices()
        .iter()
        .map(|&p| moved.transform_point3(Vec3::from(p)))
        .collect();
    if let Ok(path) = std::env::var("CRATER_ICP_EXPORT") {
        let mut bytes = b"TICP".to_vec();
        bytes.extend((target.vertex_count() as u32).to_le_bytes());
        bytes.extend((source.len() as u32).to_le_bytes());
        let floats = target
            .vertices()
            .iter()
            .flatten()
            .copied()
            .chain(std::iter::repeat_n(0.0f32, target.vertex_count() * 3))
            .chain(source.iter().flat_map(|p| p.to_array()));
        for value in floats {
            bytes.extend(value.to_le_bytes());
        }
        std::fs::write(path, bytes)?;
        return Ok(());
    }
    let options = RigidIcpOptions {
        maximum_samples,
        maximum_iterations: maximum_iterations(),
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
                .prepare_rigid_icp(&source, options)?)
        })
        .collect::<Result<Vec<_>>>()?;
    let reference = register_points_to_prepared_surface(&source, &cpu[0], options)?;
    let check = |transform: Mat4, termination, iterations: usize| -> Result<()> {
        let angle = Quat::from_mat4(&transform)
            .normalize()
            .angle_between(Quat::from_mat4(&reference.transform).normalize());
        let offset = (transform.w_axis - reference.transform.w_axis).length();
        if angle > 1.0e-4
            || offset > 1.0e-4
            || termination != reference.report.termination
            || iterations != reference.report.iterations.len()
        {
            return Err(format!("result differs: angle {angle} offset {offset}").into());
        }
        Ok(())
    };
    // ×N: also one batch of every registration in one submission.
    let batch_query = device.prepare_mesh_query(&target)?;
    let sources = vec![source.as_slice(); copies];
    let mut batch = batch_query.prepare_rigid_icp_batch(&sources, options)?;
    let lanes: Vec<&str> = if copies > 1 {
        vec!["cpu", "gpu", "gpu-resident", "gpu-batch", "gpu-batch-resident"]
    } else {
        vec!["cpu", "gpu", "gpu-resident"]
    };
    let lanes: Vec<&str> = match std::env::var("CRATER_SCREEN_LANES") {
        Ok(only) => lanes.into_iter().filter(|lane| only.split(',').any(|o| o == *lane)).collect(),
        Err(_) => lanes,
    };
    let reversed: Vec<&str> = lanes.iter().rev().copied().collect();
    let mut rounds = Vec::new();
    for (round, order) in [lanes.clone(), reversed].into_iter().enumerate() {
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
                // GPU-only lanes stop the clock at the completion fence and
                // download afterwards (for the check).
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
                        results.push((result.transform, result.report.termination, result.report.iterations.len()));
                    }
                } else if lane == "gpu-batch-resident" {
                    let mut run = batch.submit_resident()?;
                    pollster::block_on(run.wait())?;
                    fence = Some(start.elapsed());
                    for result in pollster::block_on(run.download_rigid())? {
                        let result = result?;
                        results.push((result.transform, result.report.termination, result.report.iterations.len()));
                    }
                } else if lane == "cpu" {
                    for surface in &cpu {
                        let result =
                            register_points_to_prepared_surface(&source, surface, options)?;
                        results.push((
                            result.transform,
                            result.report.termination,
                            result.report.iterations.len(),
                        ));
                    }
                } else if lane == "gpu-batch" {
                    for result in pollster::block_on(batch.run())? {
                        let result = result?;
                        results.push((
                            result.transform,
                            result.report.termination,
                            result.report.iterations.len(),
                        ));
                    }
                } else {
                    // Every registration in flight, then each finished.
                    let runs = gpu
                        .iter_mut()
                        .map(|prepared| prepared.submit())
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    for run in runs {
                        let result = pollster::block_on(run.finish())?;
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
            eprintln!("icp {scale} {maximum} x{copies} round {round} {lane} done");
            rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                "distribution": distribution(times)}));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "rigid-icp-point-to-surface",
            "scale": scale, "copies": copies, "maximum_samples": maximum,
            "sampled_points": reference.report.sampled_point_count,
            "triangles": target.triangle_count(),
            "iterations": reference.report.iterations.len(),
            "termination": format!("{:?}", reference.report.termination),
            "warmups": warmup_calls, "samples": samples, "rounds": rounds,
            "maximum_iterations": options.maximum_iterations,
            "threads": rayon::current_num_threads(),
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
