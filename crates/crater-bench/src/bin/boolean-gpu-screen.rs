//! Development screen, not certified competitor-matrix evidence.
//!
//! `boolean-gpu-screen SCALE COPIES SAMPLES CPU_SAMPLES ALGORITHM [ROUNDS]`:
//! moving-pose Boolean difference of the benchmark runner's procedural
//! fixture (deformed sphere SCALE = small | medium | huge | giant minus a
//! 160×96 UV sphere of radius 0.82 at the runner's moving cutter poses).
//! Every call evaluates COPIES pairs, each at its own pose; poses cycle
//! through `resident_translation(base, 1..=30, 30)`. Exact-result caches are
//! disabled (surface preview plan cache capacity 0), so every call solves;
//! the screen fails on any exact plan or materialized-result hit.
//!
//! ALGORITHM = `surface` (exact Surface Boolean, GPU-assisted):
//!
//! - `gpu-only`: `prepare_surface_preview_instances`, then a device wait;
//!   the exact result is resident in render buffers;
//! - `gpu-cpu`: every member's preview, then each `readback_surface_preview`,
//!   the explicit GPU->CPU emit of the resident vertex/index buffers into a
//!   host `Mesh` (later members' GPU assembly overlaps earlier readbacks);
//! - `gpu-cpu-bake`: the preview, then `materialize_surface_preview`, the
//!   bake/export that rebuilds the validated host `Mesh` and provenance from
//!   the CPU plan (no geometry readback), for reference;
//! - `cpu-only`: `Engine::boolean_instances` with `Backend::Cpu`.
//!
//! ALGORITHM = `field` (optional field/SDF Boolean at the runner's
//! resolution 32/64/128/192):
//!
//! - `gpu-only`: `dispatch_resident_instances`, `prepare_render_mesh`, then
//!   `inspect_render_mesh` (the 48-byte count state is the completion fence);
//! - `gpu-cpu`: the same render mesh, then `readback_render_mesh`, the GPU-
//!   extracted mesh emitted into a host `Mesh`;
//! - `gpu-cpu-field`: `dispatch_resident_instances` then
//!   `download_resident_field`, the field samples emitted into host memory;
//! - `gpu-cpu-materialize`: `dispatch_resident_instances` then
//!   `materialize_resident` (field readback, CPU extraction and validation);
//! - `cpu-only`: `Engine::boolean_instances` with `Backend::Cpu`.
//!
//! Warmup of at least 3 calls and 500 ms; ROUNDS (default 2) alternates the
//! lane order. For the Huge/Giant budget, `BOOLEAN_SCREEN_WARMUPS` overrides
//! the warmup call count (and drops the 500 ms floor) and
//! `BOOLEAN_SCREEN_LANES` (comma list) keeps only the named lanes; both are
//! recorded in the JSON. `first_ms` is the first call of round 0 (one hit);
//! `sustained_ms` is the wall time of the measured back-to-back stream divided
//! by its calls. After every lane's last call (outside the clock) each member
//! is checked: Surface outputs closed manifold, triangle count equal to the
//! CPU result at the same pose (the preview lanes within 0.01%, recorded as
//! `worst_triangle_delta_vs_cpu`) and volume within 1e-9 relative (1e-6 for the
//! GPU readback, whose vertices the GPU transformed in f32); field outputs
//! closed manifold and volume within 2% of the CPU field result; field
//! samples finite and complete.
use std::{error::Error, hint::black_box, time::Instant};

use crater::primitives::{deformed_sphere, uv_sphere};
use crater::{
    Backend, BooleanAlgorithm, BooleanOperation, BooleanRequest, Engine, GpuEngine, Mesh,
    MeshInstance, Vec3,
};
use crater_bench::workload::resident_translation;
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const WARMUPS: usize = 3;
const WARMUP_TIME: std::time::Duration = std::time::Duration::from_millis(500);
const CUTTER_TRANSLATION: Vec3 = Vec3::new(0.55, 0.08, 0.0);
const POSES: usize = 30;

fn distribution(samples: Vec<f64>) -> Value {
    let mut ordered = samples.clone();
    ordered.sort_by(f64::total_cmp);
    let quantile = |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    let mean = ordered.iter().sum::<f64>() / ordered.len() as f64;
    json!({"median_ms": quantile(0.5), "p95_ms": quantile(0.95), "p99_ms": quantile(0.99),
        "mean_ms": mean})
}

/// One member's host-visible output, checked after the clock.
struct Output {
    pose: usize,
    triangles: usize,
    volume: f64,
    closed: bool,
}

fn output_of(pose: usize, mesh: &Mesh) -> Output {
    let topology = mesh.topology_report();
    Output {
        pose,
        triangles: mesh.triangle_count(),
        volume: topology.absolute_volume(),
        closed: topology.is_closed_manifold(),
    }
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (scale, copies, samples, cpu_samples, algorithm, round_count) = match args.as_slice() {
        [scale, copies, samples, cpu, algorithm] => (scale, copies, samples, cpu, algorithm, "2"),
        [scale, copies, samples, cpu, algorithm, rounds] => {
            (scale, copies, samples, cpu, algorithm, rounds.as_str())
        }
        _ => {
            return Err("usage: boolean-gpu-screen SCALE COPIES SAMPLES CPU_SAMPLES \
                 surface|field [ROUNDS]"
                .into());
        }
    };
    let (copies, samples, cpu_samples, round_count): (usize, usize, usize, usize) = (
        copies.parse()?,
        samples.parse()?,
        cpu_samples.parse()?,
        round_count.parse()?,
    );
    let (segments, rings, resolution) = match scale.as_str() {
        "small" => (32, 16, 32),
        "medium" => (160, 96, 64),
        "huge" => (512, 512, 128),
        "giant" => (1152, 1152, 192),
        _ => return Err("scale must be small|medium|huge|giant".into()),
    };
    let surface = match algorithm.as_str() {
        "surface" => true,
        "field" => false,
        _ => return Err("algorithm must be surface|field".into()),
    };
    let a = deformed_sphere(1.0, segments, rings)?;
    let b = uv_sphere(0.82, 160, 96)?;
    let request = |backend| BooleanRequest {
        algorithm: if surface {
            BooleanAlgorithm::Surface
        } else {
            BooleanAlgorithm::Field
        },
        operation: BooleanOperation::Difference,
        backend,
        resolution,
        ..BooleanRequest::default()
    };
    let gpu = GpuEngine::builder()
        .surface_preview_plan_cache_capacity_bytes(0)
        .build_blocking()?;
    let cpu = Engine::default();
    if surface {
        gpu.prepare_surface_inputs(&a, &b)?;
    } else {
        gpu.prepare_meshes(&a, &b);
    }
    cpu.prepare_meshes(&a, &b);
    let adapter = gpu.adapter_info().clone();
    // CPU reference per pose, outside every clock.
    let mut reference: Vec<Option<(usize, f64)>> = vec![None; POSES + 1];
    let mut reference_for = |pose: usize| -> Result<(usize, f64)> {
        if let Some(value) = reference[pose] {
            return Ok(value);
        }
        let translation = resident_translation(CUTTER_TRANSLATION, pose, POSES);
        let result = cpu.boolean_instances(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, translation),
            request(Backend::Cpu),
        )?;
        let value = (
            result.mesh.triangle_count(),
            result.mesh.topology_report().absolute_volume(),
        );
        reference[pose] = Some(value);
        Ok(value)
    };
    let lanes = if surface {
        vec!["cpu-only", "gpu-only", "gpu-cpu", "gpu-cpu-bake"]
    } else {
        vec![
            "cpu-only",
            "gpu-only",
            "gpu-cpu",
            "gpu-cpu-field",
            "gpu-cpu-materialize",
        ]
    };
    let mut lanes = lanes;
    let lane_filter = std::env::var("BOOLEAN_SCREEN_LANES").ok();
    if let Some(filter) = lane_filter.as_deref() {
        lanes.retain(|lane| filter.split(',').any(|name| name == *lane));
    }
    let (warmup_calls, warmup_time) = match std::env::var("BOOLEAN_SCREEN_WARMUPS") {
        Ok(value) => (value.parse::<usize>()?, std::time::Duration::ZERO),
        Err(_) => (WARMUPS, WARMUP_TIME),
    };
    let reversed: Vec<_> = lanes.iter().rev().copied().collect();
    let mut rounds = Vec::new();
    let mut call = 0usize;
    let mut plan_hits = 0u64;
    let mut materialized_hits = 0u64;
    let mut output_triangles = 0usize;
    let mut field_inside_fraction = 0.0f64;
    for (round, order) in [lanes.clone(), reversed].into_iter().take(round_count).enumerate() {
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
            let mut finals: Vec<Output> = Vec::new();
            loop {
                let warming = warmups < warmup_calls || warm_start.elapsed() < warmup_time;
                let last = !warming && times.len() + 1 == samples;
                let poses: Vec<usize> = (0..copies)
                    .map(|member| (call * copies + member) % POSES + 1)
                    .collect();
                call += 1;
                let start = Instant::now();
                let stop;
                match (surface, lane) {
                    (_, "cpu-only") => {
                        for &pose in &poses {
                            let translation = resident_translation(CUTTER_TRANSLATION, pose, POSES);
                            let result = cpu.boolean_instances(
                                MeshInstance::new(&a),
                                MeshInstance::translated(&b, translation),
                                request(Backend::Cpu),
                            )?;
                            black_box(&result);
                            if last {
                                finals.push(output_of(pose, &result.mesh));
                            }
                        }
                        stop = start.elapsed();
                    }
                    (true, "gpu-only") => {
                        let mut previews = Vec::with_capacity(copies);
                        for &pose in &poses {
                            let translation = resident_translation(CUTTER_TRANSLATION, pose, POSES);
                            previews.push(gpu.prepare_surface_preview_instances_blocking(
                                MeshInstance::new(&a),
                                MeshInstance::translated(&b, translation),
                                request(Backend::Gpu),
                            )?);
                        }
                        gpu.device()
                            .poll(wgpu::PollType::Wait {
                                submission_index: None,
                                timeout: None,
                            })
                            .map_err(|error| error.to_string())?;
                        black_box(&previews);
                        stop = start.elapsed();
                        for preview in &previews {
                            plan_hits += preview.stats().cache.surface_preview_plan_hits;
                        }
                        if last {
                            for (preview, &pose) in previews.into_iter().zip(&poses) {
                                let triangles = preview.triangle_count();
                                let mesh = gpu.readback_surface_preview_blocking(preview)?;
                                if triangles != mesh.triangle_count() {
                                    return Err("preview and readback triangle counts differ".into());
                                }
                                finals.push(output_of(pose, &mesh));
                            }
                        }
                    }
                    (true, "gpu-cpu") => {
                        let mut previews = Vec::with_capacity(copies);
                        for &pose in &poses {
                            let translation = resident_translation(CUTTER_TRANSLATION, pose, POSES);
                            let preview = gpu.prepare_surface_preview_instances_blocking(
                                MeshInstance::new(&a),
                                MeshInstance::translated(&b, translation),
                                request(Backend::Gpu),
                            )?;
                            plan_hits += preview.stats().cache.surface_preview_plan_hits;
                            previews.push(preview);
                        }
                        for (preview, &pose) in previews.into_iter().zip(&poses) {
                            let mesh = gpu.readback_surface_preview_blocking(preview)?;
                            black_box(&mesh);
                            if last {
                                finals.push(output_of(pose, &mesh));
                            }
                        }
                        stop = start.elapsed();
                    }
                    (true, _) => {
                        for &pose in &poses {
                            let translation = resident_translation(CUTTER_TRANSLATION, pose, POSES);
                            let preview = gpu.prepare_surface_preview_instances_blocking(
                                MeshInstance::new(&a),
                                MeshInstance::translated(&b, translation),
                                request(Backend::Gpu),
                            )?;
                            plan_hits += preview.stats().cache.surface_preview_plan_hits;
                            let result = gpu.materialize_surface_preview_blocking(preview)?;
                            materialized_hits += result.stats.cache.surface_materialized_hits;
                            black_box(&result);
                            if last {
                                finals.push(output_of(pose, &result.mesh));
                            }
                        }
                        stop = start.elapsed();
                    }
                    (false, "gpu-only") => {
                        let mut renders = Vec::with_capacity(copies);
                        for &pose in &poses {
                            let translation = resident_translation(CUTTER_TRANSLATION, pose, POSES);
                            let field = gpu.dispatch_resident_instances_blocking(
                                MeshInstance::new(&a),
                                MeshInstance::translated(&b, translation),
                                request(Backend::Gpu),
                            )?;
                            renders.push(gpu.prepare_render_mesh(field)?);
                        }
                        for render in &renders {
                            black_box(gpu.inspect_render_mesh_blocking(render)?);
                        }
                        stop = start.elapsed();
                        if last {
                            for (render, &pose) in renders.into_iter().zip(&poses) {
                                let mesh = gpu.readback_render_mesh_blocking(render)?;
                                finals.push(output_of(pose, &mesh));
                            }
                        }
                    }
                    (false, "gpu-cpu") => {
                        let mut renders = Vec::with_capacity(copies);
                        for &pose in &poses {
                            let translation = resident_translation(CUTTER_TRANSLATION, pose, POSES);
                            let field = gpu.dispatch_resident_instances_blocking(
                                MeshInstance::new(&a),
                                MeshInstance::translated(&b, translation),
                                request(Backend::Gpu),
                            )?;
                            renders.push(gpu.prepare_render_mesh(field)?);
                        }
                        for (render, &pose) in renders.into_iter().zip(&poses) {
                            let mesh = gpu.readback_render_mesh_blocking(render)?;
                            black_box(&mesh);
                            if last {
                                finals.push(output_of(pose, &mesh));
                            }
                        }
                        stop = start.elapsed();
                    }
                    (false, "gpu-cpu-field") => {
                        let mut fields = Vec::with_capacity(copies);
                        for &pose in &poses {
                            let translation = resident_translation(CUTTER_TRANSLATION, pose, POSES);
                            fields.push(gpu.dispatch_resident_instances_blocking(
                                MeshInstance::new(&a),
                                MeshInstance::translated(&b, translation),
                                request(Backend::Gpu),
                            )?);
                        }
                        for field in fields {
                            let samples = gpu.download_resident_field_blocking(field)?;
                            black_box(&samples);
                            if last {
                                let expected: usize =
                                    samples.dimensions.iter().map(|&d| d as usize).product();
                                if samples.values.len() != expected
                                    || expected == 0
                                    || !samples.values.iter().all(|v| v.is_finite())
                                {
                                    return Err("field samples incomplete or non-finite".into());
                                }
                                field_inside_fraction = samples
                                    .values
                                    .iter()
                                    .filter(|v| v.is_sign_negative())
                                    .count() as f64
                                    / expected as f64;
                            }
                        }
                        stop = start.elapsed();
                    }
                    (false, _) => {
                        for &pose in &poses {
                            let translation = resident_translation(CUTTER_TRANSLATION, pose, POSES);
                            let field = gpu.dispatch_resident_instances_blocking(
                                MeshInstance::new(&a),
                                MeshInstance::translated(&b, translation),
                                request(Backend::Gpu),
                            )?;
                            let result = gpu.materialize_resident_blocking(field)?;
                            black_box(&result);
                            if last {
                                finals.push(output_of(pose, &result.mesh));
                            }
                        }
                        stop = start.elapsed();
                    }
                }
                let elapsed = stop.as_secs_f64() * 1000.0;
                first.get_or_insert(elapsed);
                if warming {
                    warmups += 1;
                } else {
                    let stream = *stream_start.get_or_insert(start);
                    stream_wall = (start + stop - stream).as_secs_f64() * 1000.0;
                    times.push(elapsed);
                }
                if last {
                    break;
                }
            }
            if plan_hits != 0 || materialized_hits != 0 {
                return Err(format!(
                    "exact-result reuse: plan hits {plan_hits}, materialized hits {materialized_hits}"
                )
                .into());
            }
            let mut worst_volume_error = 0.0f64;
            let mut worst_triangle_delta = 0i64;
            for output in &finals {
                let (triangles, volume) = reference_for(output.pose)?;
                let error = (output.volume - volume).abs() / volume.max(f64::MIN_POSITIVE);
                worst_volume_error = worst_volume_error.max(error);
                let delta = output.triangles as i64 - triangles as i64;
                if delta.abs() > worst_triangle_delta.abs() {
                    worst_triangle_delta = delta;
                }
                // The preview defers the full topology cleanup, so its GPU
                // geometry (gpu-only, gpu-cpu) may differ from the validated
                // CPU result by a few triangles; it must stay closed with the
                // same volume, and the delta is recorded. The bake must match.
                let preview = lane == "gpu-only" || lane == "gpu-cpu";
                let triangle_bound = if preview { triangles / 10_000 } else { 0 };
                let bad = !output.closed
                    || if surface {
                        let bound = if lane == "gpu-cpu-bake" { 1.0e-9 } else { 1.0e-6 };
                        delta.unsigned_abs() as usize > triangle_bound || error > bound
                    } else {
                        error > 2.0e-2
                    };
                if bad {
                    return Err(format!(
                        "{lane} pose {}: {} triangles (CPU {triangles}), volume {} (CPU {volume}), closed {}",
                        output.pose, output.triangles, output.volume, output.closed
                    )
                    .into());
                }
                output_triangles = output.triangles;
            }
            eprintln!("boolean {algorithm} {scale} x{copies} round {round} {lane} done");
            let calls = times.len();
            rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                "samples": calls, "sustained_ms": stream_wall / calls as f64,
                "worst_relative_volume_error_vs_cpu": worst_volume_error,
                "worst_triangle_delta_vs_cpu": worst_triangle_delta,
                "distribution": distribution(times)}));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": format!("boolean-{algorithm}"),
            "protocol": "three-lanes-2026-11-07", "scale": scale, "copies": copies,
            "operation": "difference", "resolution": if surface { 0 } else { resolution },
            "input_triangles": a.triangle_count() + b.triangle_count(),
            "output_triangles_last_checked": output_triangles,
            "adapter": format!("{} ({})", adapter.name, adapter.backend),
            "poses": POSES, "warmups": warmup_calls, "warmup_ms": warmup_time.as_millis(),
            "lanes": lanes, "samples": samples, "cpu_samples": cpu_samples,
            "field_inside_fraction_last": field_inside_fraction,
            "exact_plan_hits": plan_hits, "exact_materialized_hits": materialized_hits,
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
