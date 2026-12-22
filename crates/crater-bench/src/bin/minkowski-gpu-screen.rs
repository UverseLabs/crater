//! Development screen, not certified competitor-matrix evidence.
//!
//! `minkowski-gpu-screen SCALE COPIES SAMPLES [WARMUPS]`: exact convex
//! Minkowski sum of the shared deformed-sphere fixture's vertices (SCALE =
//! small | medium | huge | giant, `primitives::deformed_sphere(1.0, segments,
//! rings)` as in the hull screen) with a 12-vertex icosahedron tool of radius
//! 0.05 centered at the origin, COPIES operations per sample, on prepared
//! operands. Resource limits are raised to 2^26 so Giant (15.9M pairs) runs.
//! Lanes:
//!
//! - `cpu-only`: `convex_minkowski_prepared` (result in host memory);
//! - `gpu-cpu`: `GpuConvexMinkowski::minkowski_prepared` (the full result,
//!   with ranks, dispositions and provenance, emitted to host memory);
//! - `gpu-cpu-group`: the same full results for all COPIES operations from
//!   one `minkowski_prepared_group` call (members pipelined on worker
//!   threads; only when COPIES > 1);
//! - `gpu-only`: `GpuConvexMinkowski::minkowski_geometry_resident` (the hull
//!   mesh resident on the GPU, clock stops at the upload fence; the hull
//!   assembly itself runs on the CPU and is inside the clock; the resident
//!   mesh is downloaded after the clock for the exactness check).
//!
//! The last call of every lane is checked against `convex_minkowski_prepared`
//! (full struct, or its geometry). Warmup of at least WARMUPS (default 2)
//! calls and 300 ms. `first_ms` is the first call of a lane (one-hit; it
//! includes buffer allocation for the first GPU lane). `CRATER_SCREEN_LANES`
//! selects lanes; `CRATER_SCREEN_CPU_SAMPLES` caps the CPU lane's
//! samples (it can take seconds per call). `CRATER_SCREEN_EXPORT_OBJ=DIR`
//! writes `left.obj` and `right.obj` (the competitor adapter inputs) and exits.
use std::{error::Error, hint::black_box, time::Instant};

use crater::gpu_asset::GpuMeshDevice;
use crater::gpu_minkowski::GpuConvexMinkowski;
use crater::minkowski::{
    ConvexMinkowskiLimits, ConvexMinkowskiOperation, ConvexMinkowskiOptions, MinkowskiOperand,
    PreparedMinkowskiOperand, convex_minkowski_prepared,
};
use crater::primitives;
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const WARMUPS: usize = 2;
const WARMUP_TIME: std::time::Duration = std::time::Duration::from_millis(300);
const LANES: [&str; 4] = ["gpu-only", "gpu-cpu", "gpu-cpu-group", "cpu-only"];

fn distribution(samples: &[f64]) -> Value {
    if samples.is_empty() {
        return Value::Null;
    }
    let mut ordered = samples.to_vec();
    ordered.sort_by(f64::total_cmp);
    let quantile = |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    json!({"median_ms": quantile(0.5), "p95_ms": quantile(0.95), "p99_ms": quantile(0.99),
        "mean_ms": samples.iter().sum::<f64>() / samples.len() as f64})
}

/// The 12 vertices of an icosahedron of circumradius `radius`.
fn icosahedron(radius: f32) -> Vec<[f32; 3]> {
    let phi = (1.0 + 5.0_f64.sqrt()) / 2.0;
    let scale = f64::from(radius) / (1.0 + phi * phi).sqrt();
    let mut points = Vec::new();
    for a in [-1.0, 1.0] {
        for b in [-phi, phi] {
            points.push([0.0, a, b]);
            points.push([a, b, 0.0]);
            points.push([b, 0.0, a]);
        }
    }
    points
        .into_iter()
        .map(|p: [f64; 3]| p.map(|v| (v * scale) as f32))
        .collect()
}

fn obj(points: &[[f32; 3]]) -> String {
    points
        .iter()
        .map(|p| format!("v {:?} {:?} {:?}\n", p[0], p[1], p[2]))
        .collect()
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (scale, copies, samples, warmup_calls) = match args.as_slice() {
        [scale, copies, samples] => (scale, copies.parse()?, samples.parse()?, WARMUPS),
        [scale, copies, samples, warmups] => {
            (scale, copies.parse()?, samples.parse()?, warmups.parse()?)
        }
        _ => return Err("usage: minkowski-gpu-screen SCALE COPIES SAMPLES [WARMUPS]".into()),
    };
    let (copies, samples): (usize, usize) = (copies, samples);
    let (segments, rings) = match scale.as_str() {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        _ => return Err("scale must be small|medium|huge|giant".into()),
    };
    let left_points = primitives::deformed_sphere(1.0, segments, rings)?
        .vertices()
        .to_vec();
    let right_points = icosahedron(0.05);
    if let Ok(dir) = std::env::var("CRATER_SCREEN_EXPORT_OBJ") {
        std::fs::create_dir_all(&dir)?;
        std::fs::write(format!("{dir}/left.obj"), obj(&left_points))?;
        std::fs::write(format!("{dir}/right.obj"), obj(&right_points))?;
        return Ok(());
    }
    let limits = ConvexMinkowskiLimits {
        maximum_points_per_operand: 1 << 26,
        maximum_candidate_pairs: 1 << 26,
        maximum_unique_candidates: 1 << 26,
        maximum_output_provenance_pairs: 1 << 26,
    };
    let options = ConvexMinkowskiOptions { limits };
    let operation = ConvexMinkowskiOperation::Sum;
    let left = PreparedMinkowskiOperand::from_points(&left_points, MinkowskiOperand::Left, limits)?;
    let right =
        PreparedMinkowskiOperand::from_points(&right_points, MinkowskiOperand::Right, limits)?;
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let minkowski = GpuConvexMinkowski::new(&device)?;
    let start = Instant::now();
    let gpu_left = pollster::block_on(minkowski.prepare_operand(&left))?;
    let gpu_right = pollster::block_on(minkowski.prepare_operand(&right))?;
    let prepare_ms = start.elapsed().as_secs_f64() * 1000.0;
    let start = Instant::now();
    let reference = convex_minkowski_prepared(&left, &right, operation, options)?;
    let reference_ms = start.elapsed().as_secs_f64() * 1000.0;
    let only = std::env::var("CRATER_SCREEN_LANES").ok();
    let cpu_samples = std::env::var("CRATER_SCREEN_CPU_SAMPLES")
        .ok()
        .map(|value| value.parse::<usize>())
        .transpose()?
        .unwrap_or(samples)
        .clamp(1, samples.max(1));
    let mut rounds = Vec::new();
    let mut used_gpu = json!({});
    for lane in LANES {
        if only
            .as_deref()
            .is_some_and(|only| !only.split(',').any(|l| l == lane))
        {
            continue;
        }
        if lane == "gpu-cpu-group" && copies < 2 {
            continue;
        }
        let lane_samples = if lane == "cpu-only" { cpu_samples } else { samples };
        let lane_warmups = if lane == "cpu-only" && cpu_samples < samples {
            0
        } else {
            warmup_calls
        };
        let mut times = Vec::with_capacity(lane_samples);
        let warm_start = Instant::now();
        let mut warmups = 0usize;
        let mut first = None;
        loop {
            let warming = warmups < lane_warmups
                || (lane_warmups > 0 && warm_start.elapsed() < WARMUP_TIME);
            let last = !warming && times.len() + 1 == lane_samples;
            let start = Instant::now();
            let mut full = Vec::new();
            let mut resident = Vec::new();
            if lane == "gpu-cpu-group" {
                let members = vec![(&gpu_left, &gpu_right, operation); copies];
                for result in pollster::block_on(minkowski.minkowski_prepared_group(&members, options)) {
                    full.push(result?);
                }
            }
            for _ in 0..if lane == "gpu-cpu-group" { 0 } else { copies } {
                match lane {
                    "cpu-only" => full.push(convex_minkowski_prepared(&left, &right, operation, options)?),
                    "gpu-cpu" => full.push(pollster::block_on(minkowski.minkowski_prepared(
                        &gpu_left, &gpu_right, operation, options,
                    ))?),
                    _ => resident.push(pollster::block_on(minkowski.minkowski_geometry_resident(
                        &gpu_left, &gpu_right, operation, options,
                    ))?),
                }
            }
            black_box((&full, &resident));
            let elapsed = start.elapsed().as_secs_f64() * 1000.0;
            first.get_or_insert(elapsed);
            if warming {
                warmups += 1;
            } else {
                times.push(elapsed);
            }
            if last {
                if lane.starts_with("gpu") {
                    used_gpu[lane] = json!(minkowski.last_call_used_gpu());
                }
                for result in &full {
                    if *result != reference {
                        return Err(format!("{lane}: result differs from the CPU").into());
                    }
                }
                // Downloaded after the clock (the gpu-only lane stops at the
                // upload fence).
                for result in &resident {
                    let downloaded = match &result.resident {
                        Some(mesh) => Some(pollster::block_on(mesh.download())?),
                        None => None,
                    };
                    if result.geometry != reference.candidate_hull.geometry
                        || downloaded.as_ref() != reference.candidate_hull.mesh()
                    {
                        return Err(format!("{lane}: geometry differs from the CPU").into());
                    }
                }
                break;
            }
        }
        eprintln!("minkowski {scale} x{copies} {lane} done");
        rounds.push(json!({"lane": lane, "first_ms": first, "samples_ms": times,
            "distribution": distribution(&times)}));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "convex-minkowski-sum",
            "scale": scale, "copies": copies, "left_points": left_points.len(),
            "right_points": right_points.len(),
            "candidate_pairs": reference.candidate_pair_count,
            "unique_candidates": reference.unique_candidate_count,
            "hull_vertices": reference.candidate_hull.vertex_sources.len(),
            "adapter": device.adapter_name(),
            "gpu_limits": std::env::var("CRATER_GPU_LIMITS").unwrap_or_default(),
            "rayon_threads": rayon::current_num_threads(),
            "prepare_ms": prepare_ms, "reference_ms": reference_ms, "used_gpu": used_gpu,
            "warmups": warmup_calls, "samples": samples, "cpu_samples": cpu_samples,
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
