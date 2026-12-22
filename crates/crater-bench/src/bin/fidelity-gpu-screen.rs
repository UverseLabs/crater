//! Development screen, not certified competitor-matrix evidence.
//!
//! `fidelity-gpu-screen SCALE COPIES SAMPLES SUBDIVISIONS`: directed sampled
//! surface fidelity (Chamfer mean/RMS and sampled Hausdorff bounds) from a
//! deformed sphere of SCALE = small | medium | huge | giant to a scaled,
//! shifted copy, with SUBDIVISIONS² samples per source triangle, for COPIES
//! independent pairs. Lanes (the brief's three lanes):
//!
//! - `cpu-only`: `PreparedProximityMesh` directed fidelity (f64) per pair,
//!   results in host memory, no upload (`FIDELITY_CPU_UPLOAD=1` adds the
//!   older `cpu-upload` lane: the same, then an upload of the totals and a
//!   wait);
//! - `gpu` (gpu-only): every pair's evaluation submitted, then each waited
//!   (totals resident; the fence is the 32-byte totals readback);
//! - `gpu-group` (gpu-only, COPIES > 1): every pair in one submission
//!   (`evaluate_resident_group`) and one wait;
//! - `gpu-cpu`: the group (or the single evaluation for one pair), then
//!   every pair's fidelity emitted to host memory (`download_all` /
//!   `download`) inside the clock, back to back.
//!
//! Warmup of at least 3 calls and 500 ms (a CPU call takes up to seconds),
//! two lane orders; timing ends before the last call's verification, which
//! requires every value within 2e-5 (relative) of the CPU.
use std::{error::Error, hint::black_box, time::Instant};

use crater::gpu_asset::GpuMeshDevice;
use crater::gpu_fidelity::{GpuPreparedFidelity, GpuSurfaceFidelity};
use crater::proximity::{PreparedProximityMesh, SurfaceFidelityOptions};
use crater::{Mesh, primitives};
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
    let [scale, copies, samples, subdivisions] = args.as_slice() else {
        return Err("usage: fidelity-gpu-screen SCALE COPIES SAMPLES SUBDIVISIONS".into());
    };
    let (copies, samples, subdivisions): (usize, usize, u32) =
        (copies.parse()?, samples.parse()?, subdivisions.parse()?);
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
    let source = primitives::deformed_sphere(1.0, segments, rings)?;
    let target = Mesh::new(
        source
            .vertices()
            .iter()
            .map(|&[x, y, z]| [x * 1.05 + 0.1, y * 1.05, z * 1.15])
            .collect(),
        source.triangles().to_vec(),
    )?;
    let options = SurfaceFidelityOptions {
        subdivisions_per_edge: subdivisions,
        ..Default::default()
    };
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let cpu: Vec<_> = (0..copies)
        .map(|_| -> Result<_> {
            Ok((
                PreparedProximityMesh::new(&source)?,
                PreparedProximityMesh::new(&target)?,
            ))
        })
        .collect::<Result<_>>()?;
    let mut gpu: Vec<GpuPreparedFidelity> = (0..copies)
        .map(|_| -> Result<_> {
            Ok(device
                .prepare_mesh_query(&target)?
                .prepare_sampled_fidelity(&source, subdivisions)?)
        })
        .collect::<Result<_>>()?;
    let reference = cpu[0]
        .0
        .identity()
        .directed_fidelity_to(cpu[0].1.identity(), options)?;
    let check = |f: &GpuSurfaceFidelity| -> Result<()> {
        let close = |g: f64, c: f64| (g - c).abs() <= 2.0e-5 * c.abs().max(1.0e-3);
        if !close(
            f.sampled_chamfer_mean_distance,
            reference.sampled_chamfer_mean_distance,
        ) || !close(
            f.sampled_chamfer_root_mean_square_distance,
            reference.sampled_chamfer_root_mean_square_distance,
        ) || !close(
            f.sampled_hausdorff_lower_bound,
            reference.hausdorff.sampled_lower_bound,
        ) {
            return Err(format!("fidelity {f:?} vs CPU {reference:?}").into());
        }
        Ok(())
    };
    let mut lanes = vec!["cpu-only", "gpu"];
    if std::env::var("FIDELITY_CPU_UPLOAD").is_ok_and(|v| v == "1") {
        lanes.push("cpu-upload");
    }
    if copies > 1 {
        lanes.push("gpu-group");
    }
    lanes.push("gpu-cpu");
    // FIDELITY_CPU_ONE_HIT=1 (Giant x10, about 70 s per CPU call): the CPU
    // lane runs once per round, without warmup, and that call is its sample.
    let cpu_one_hit = std::env::var("FIDELITY_CPU_ONE_HIT").is_ok_and(|v| v == "1");
    // FIDELITY_GPU_ONLY=1: GPU lanes only, for GPU A/B runs.
    if std::env::var("FIDELITY_GPU_ONLY").is_ok_and(|v| v == "1") {
        lanes.retain(|&lane| !lane.starts_with("cpu"));
    }
    let mut reversed = lanes.clone();
    reversed.reverse();
    let mut rounds = Vec::new();
    for (round, order) in [lanes, reversed].into_iter().enumerate() {
        for lane in order {
            let one_hit = cpu_one_hit && lane.starts_with("cpu");
            let samples = if one_hit { 1 } else { samples };
            let mut times = Vec::with_capacity(samples);
            let warm_start = Instant::now();
            let mut warmups = 0usize;
            let mut first = None;
            loop {
                let warming =
                    !one_hit && (warmups < WARMUPS || warm_start.elapsed() < WARMUP_TIME);
                let last = !warming && times.len() + 1 == samples;
                let start = Instant::now();
                // Timing ends before the last call's verification download.
                let mut stop = None;
                let mut finals = Vec::new();
                if lane == "cpu-only" {
                    let results: Vec<_> = cpu
                        .iter()
                        .map(|(s, t)| s.identity().directed_fidelity_to(t.identity(), options))
                        .collect::<std::result::Result<_, _>>()?;
                    black_box(&results);
                    stop.get_or_insert(start.elapsed());
                } else if lane == "gpu-cpu" {
                    let results = if copies > 1 {
                        let group = GpuPreparedFidelity::evaluate_resident_group(gpu.iter_mut())?;
                        pollster::block_on(group.download_all())?
                    } else {
                        vec![pollster::block_on(gpu[0].evaluate_resident()?.download())?]
                    };
                    black_box(&results);
                    stop.get_or_insert(start.elapsed());
                    if last {
                        finals = results;
                    }
                } else if lane == "cpu-upload" {
                    let results: Vec<_> = cpu
                        .iter()
                        .map(|(s, t)| s.identity().directed_fidelity_to(t.identity(), options))
                        .collect::<std::result::Result<_, _>>()?;
                    let mut outputs = Vec::with_capacity(copies);
                    for (batch, r) in gpu.iter_mut().zip(&results) {
                        outputs.push(batch.upload_cpu_fidelity_resident(
                            r.sampled_chamfer_mean_distance,
                            r.sampled_chamfer_root_mean_square_distance,
                            r.hausdorff.sampled_lower_bound,
                        )?);
                    }
                    for output in outputs.iter_mut() {
                        pollster::block_on(output.wait_retain())?;
                    }
                    black_box(&outputs);
                    stop.get_or_insert(start.elapsed());
                    if last {
                        for output in outputs {
                            finals.push(pollster::block_on(output.download())?);
                        }
                    }
                } else if lane == "gpu-group" {
                    let mut group = GpuPreparedFidelity::evaluate_resident_group(gpu.iter_mut())?;
                    pollster::block_on(group.wait_retain())?;
                    black_box(&group);
                    stop.get_or_insert(start.elapsed());
                    if last {
                        finals = pollster::block_on(group.download_all())?;
                    }
                } else {
                    let mut outputs = Vec::with_capacity(copies);
                    for batch in gpu.iter_mut() {
                        outputs.push(batch.evaluate_resident()?);
                    }
                    for output in outputs.iter_mut() {
                        pollster::block_on(output.wait_retain())?;
                    }
                    black_box(&outputs);
                    stop.get_or_insert(start.elapsed());
                    if last {
                        for output in outputs {
                            finals.push(pollster::block_on(output.download())?);
                        }
                    }
                }
                let elapsed = stop.unwrap_or_else(|| start.elapsed()).as_secs_f64() * 1000.0;
                first.get_or_insert(elapsed);
                if warming {
                    warmups += 1;
                } else {
                    times.push(elapsed);
                }
                if last {
                    for fidelity in &finals {
                        check(fidelity)?;
                    }
                    break;
                }
            }
            eprintln!("fidelity {scale} x{copies} round {round} {lane} done");
            rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                "distribution": distribution(times)}));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "sampled-directed-fidelity",
            "scale": scale, "copies": copies, "subdivisions": subdivisions,
            "samples_per_pair": reference.sample_count, "triangles": source.triangle_count(),
            "cpu_reference": {
                "chamfer_mean": reference.sampled_chamfer_mean_distance,
                "chamfer_rms": reference.sampled_chamfer_root_mean_square_distance,
                "hausdorff_lower_bound": reference.hausdorff.sampled_lower_bound,
            },
            "warmups": WARMUPS, "samples": samples, "rounds": rounds,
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
