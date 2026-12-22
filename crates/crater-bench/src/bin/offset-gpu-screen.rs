//! Development screen, not certified competitor-matrix evidence.
//!
//! `offset-gpu-screen SCALE COPIES SAMPLES [WARMUPS]`: a prepared surface
//! offset (distance 0.01, default options, so the conservative embedding is
//! diagnosed) of a deformed sphere (SCALE = small | medium | huge | giant),
//! for COPIES independent prepared offsets. Results end on the CPU in both
//! lanes:
//!
//! - `cpu`: `PreparedMeshOffset::apply` (the x-sweep embedding check);
//! - `gpu`: `PreparedMeshOffset::apply_gpu` (GPU pair search, then the
//!   sweep's counts and failures replayed from sorted x-intervals).
//!
//! `OFFSET_SCREEN_POLICY=exact` (default, `DiagnoseExact`: exact predicates
//! on every index-adjacent pair and every index-disjoint box-overlap pair)
//! or `potential` (the legacy `DiagnosePotential` box screen, the default
//! before the exact check). With the box screen, default limits make Huge
//! and Giant fail the test budget in both lanes, with the same error. Warmup of at least WARMUPS (default 10) calls and
//! 500 ms, two lane orders; the last call of each lane must equal the CPU
//! result (report, or error).
use std::{error::Error, hint::black_box, time::Instant};

use crater::gpu_asset::GpuMeshDevice;
use crater::offset::{
    MeshOffsetOptions, OffsetIntersectionPolicy, OffsetOperation, PreparedMeshOffset,
};
use crater::primitives;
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
    let (scale, copies, samples, warmup_calls) = match args.as_slice() {
        [scale, copies, samples] => (scale, copies.parse()?, samples.parse()?, WARMUPS),
        [scale, copies, samples, warmups] => {
            (scale, copies.parse()?, samples.parse()?, warmups.parse()?)
        }
        _ => return Err("usage: offset-gpu-screen SCALE COPIES SAMPLES [WARMUPS]".into()),
    };
    let (copies, samples): (usize, usize) = (copies, samples);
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
    let mesh = primitives::deformed_sphere(1.0, segments, rings)?;
    let operation = OffsetOperation::Surface { distance: 0.01 };
    let policy_name = std::env::var("OFFSET_SCREEN_POLICY").unwrap_or_else(|_| "exact".into());
    let policy = match policy_name.as_str() {
        "exact" => OffsetIntersectionPolicy::DiagnoseExact,
        "potential" => OffsetIntersectionPolicy::DiagnosePotential,
        _ => return Err("OFFSET_SCREEN_POLICY must be exact|potential".into()),
    };
    let options = MeshOffsetOptions {
        intersections: policy,
        ..MeshOffsetOptions::default()
    };
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let adapter = device.adapter_name().to_owned();
    let prepared: Vec<_> = (0..copies)
        .map(|_| PreparedMeshOffset::new(&mesh, options))
        .collect::<std::result::Result<_, _>>()?;
    let shape = PreparedMeshOffset::new(
        &mesh,
        MeshOffsetOptions {
            intersections: OffsetIntersectionPolicy::Unchecked,
            ..Default::default()
        },
    )?
    .apply(operation)?;
    let mut embeddings = (0..copies)
        .map(|_| device.prepare_offset_embedding(&shape.mesh))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let summarize = |result: &std::result::Result<
        crater::offset::MeshOffsetResult,
        String,
    >| match result {
        Ok(result) => format!("{:?}", result.report),
        Err(error) => error.clone(),
    };
    let reference = summarize(&prepared[0].apply(operation).map_err(|e| format!("{e:?}")));
    let outcome = match prepared[0].apply(operation) {
        Ok(result) => json!({
            "status": format!("{:?}", result.report.embedding.status),
            "candidate_pair_tests": result.report.embedding.candidate_pair_tests,
            "index_adjacent_pair_tests": result.report.embedding.index_adjacent_pair_tests,
            "potential_pairs": result.report.embedding.potential_pairs.len(),
            "exact_intersections": result.report.embedding.intersections.len(),
            "degenerate_triangles": result.report.embedding.degenerate_triangles.len(),
        }),
        Err(error) => json!({"error": error.to_string()}),
    };
    let lanes = ["cpu", "gpu"];
    let mut rounds = Vec::new();
    // SCREEN_LANES=gpu (A/B screens of the GPU path only) skips the CPU lane.
    let gpu_only = std::env::var("SCREEN_LANES").is_ok_and(|lanes| lanes == "gpu");
    for (round, order) in [lanes, [lanes[1], lanes[0]]].into_iter().enumerate() {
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
                if lane == "cpu" {
                    for offset in &prepared {
                        results.push(offset.apply(operation).map_err(|e| format!("{e:?}")));
                    }
                } else {
                    for (offset, embedding) in prepared.iter().zip(embeddings.iter_mut()) {
                        results.push(
                            pollster::block_on(offset.apply_gpu(operation, embedding)).map_err(
                                |e| match e {
                                    crater::gpu_offset::GpuOffsetError::Offset(e) => {
                                        format!("{e:?}")
                                    }
                                    other => format!("gpu: {other}"),
                                },
                            ),
                        );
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
                    if results.iter().any(|r| summarize(r) != reference) {
                        return Err(format!("{lane} result differs from the CPU").into());
                    }
                    break;
                }
            }
            eprintln!("offset {scale} x{copies} round {round} {lane} done");
            rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                "distribution": distribution(times)}));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "surface-offset-embedding",
            "policy": policy_name, "adapter": adapter,
            "gpu_only": "N/A: the result is the CPU-materialized mesh and report",
            "scale": scale, "copies": copies, "triangles": mesh.triangle_count(),
            "outcome": outcome, "warmups": warmup_calls, "samples": samples, "rounds": rounds,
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
