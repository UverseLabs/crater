//! Development screen, not certified competitor-matrix evidence.
//!
//! `deformation-gpu-screen SCALE COPIES SAMPLES [WARMUPS]`: harmonic
//! deformation (default options: uniform weights, at most 1024 iterations,
//! relative tolerance 1e-10) of a deformed sphere (SCALE = small | medium |
//! huge | giant) for COPIES prepared meshes: vertices with y > 0.8 are
//! handles moved by +0.2 in x, vertices with y < -0.8 are held, every other
//! vertex is free. Lanes:
//!
//! - `cpu` (cpu-only): `PreparedMeshDeformation::deform` (serial f64
//!   conjugate gradient);
//! - `gpu` (gpu-cpu): `PreparedMeshDeformation::deform_gpu` (the same
//!   system, solved by a double-f32 conjugate gradient on the GPU), the
//!   `MeshDeformationResult` on the host;
//! - `gpu-resident` (gpu-only): `deform_resident`, the clock stopped once
//!   the solve finished with the displacements still on the GPU (the run
//!   state is read between submissions); downloaded after the clock.
//!
//! Warmup of at least WARMUPS (default 3) calls and 500 ms, two lane orders;
//! the last call of each lane must match the CPU positions within 2e-6 and
//! its convergence.
use std::{error::Error, hint::black_box, time::Instant};

use crater::deformation::{
    DeformationConstraints, DeformationHandle, MeshDeformationOptions, MeshDeformationResult,
    PreparedMeshDeformation,
};
use crater::gpu_asset::GpuMeshDevice;
use crater::primitives;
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
        _ => return Err("usage: deformation-gpu-screen SCALE COPIES SAMPLES [WARMUPS]".into()),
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
    let handles: Vec<DeformationHandle> = mesh
        .vertices()
        .iter()
        .enumerate()
        .filter_map(|(index, &[x, y, z])| {
            if y > 0.8 {
                Some(DeformationHandle {
                    vertex: index as u32,
                    target: [x + 0.2, y, z],
                })
            } else if y < -0.8 {
                Some(DeformationHandle {
                    vertex: index as u32,
                    target: [x, y, z],
                })
            } else {
                None
            }
        })
        .collect();
    let constraints = DeformationConstraints {
        handles: &handles,
        free_vertices: None,
    };
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let mut solver = device.prepare_deformation_solver()?;
    let prepared: Vec<_> = (0..copies)
        .map(|_| PreparedMeshDeformation::new(&mesh, MeshDeformationOptions::default()))
        .collect::<std::result::Result<_, _>>()?;
    let reference = prepared[0].deform(constraints)?;
    let check = |result: &MeshDeformationResult| -> Result<()> {
        let worst = result
            .mesh
            .vertices()
            .iter()
            .zip(reference.mesh.vertices())
            .map(|(a, b)| (0..3).map(|i| (a[i] - b[i]).abs()).fold(0.0f32, f32::max))
            .fold(0.0f32, f32::max);
        if worst > 2.0e-6 || result.report.converged != reference.report.converged {
            return Err(format!("result differs by {worst}").into());
        }
        Ok(())
    };
    let lanes = ["cpu", "gpu", "gpu-resident"];
    let mut rounds = Vec::new();
    // SCREEN_LANES=gpu (A/B screens of the GPU path only) skips the CPU lane.
    let gpu_only = std::env::var("SCREEN_LANES").is_ok_and(|lanes| lanes == "gpu");
    for (round, order) in [lanes, [lanes[2], lanes[1], lanes[0]]].into_iter().enumerate() {
        for lane in order {
            if gpu_only && lane == "cpu" {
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
                let mut results = Vec::with_capacity(copies);
                // GPU-only: the solves are timed, the downloads are not.
                let mut resident_time = std::time::Duration::ZERO;
                for deformation in &prepared {
                    results.push(if lane == "cpu" {
                        deformation.deform(constraints)?
                    } else if lane == "gpu-resident" {
                        let solve = Instant::now();
                        let resident = pollster::block_on(
                            deformation.deform_resident(constraints, &mut solver),
                        )?;
                        resident_time += solve.elapsed();
                        pollster::block_on(resident.download())?
                    } else {
                        pollster::block_on(deformation.deform_gpu(constraints, &mut solver))?
                    });
                }
                black_box(&results);
                let elapsed = if lane == "gpu-resident" {
                    resident_time.as_secs_f64() * 1000.0
                } else {
                    start.elapsed().as_secs_f64() * 1000.0
                };
                first.get_or_insert(elapsed);
                if warming {
                    warmups += 1;
                } else {
                    times.push(elapsed);
                }
                if last {
                    for result in &results {
                        check(result)?;
                    }
                    break;
                }
            }
            eprintln!("deformation {scale} x{copies} round {round} {lane} done");
            rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                "distribution": distribution(times)}));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "harmonic-deformation",
            "scale": scale, "copies": copies, "vertices": mesh.vertex_count(),
            "handles": handles.len(),
            "iterations": reference.report.completed_iterations,
            "converged": reference.report.converged,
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
