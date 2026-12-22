//! Development screen, not certified competitor-matrix evidence.
//!
//! `crease-gpu-screen SCALE COPIES SAMPLES DEGREES` with SCALE = small |
//! medium | huge | giant (deformed spheres). Crease edges above DEGREES, in
//! three lanes (see `crater_bench::topology_lanes`):
//!
//! - `gpu-only`: every member's extraction in one submission; the edge list
//!   stays resident, the clock stops at the fence;
//! - `gpu-cpu`: the same submission also copies every member's edge list
//!   into a host slot (`GpuHostEmitter`), decoded into owned `Vec<[u32; 2]>`
//!   inside the clock; `gpu-cpu-reuse` decodes the same frame into
//!   caller-owned lists reused across calls (`receive_group_into`);
//!   `gpu-cpu-stream` keeps `STREAM_DEPTH` (default 2) such frames in
//!   flight, `gpu-cpu-stream-reuse` the same decoding into reused lists;
//! - `cpu-only`: `extract_crease_edges` per member;
//! - with `LANES` only: `cpu-upload` (CPU result uploaded into the resident
//!   list) and `gpu-separate` (one submission per member).
//!
//! Two lane orders; the clock stops before the last call's verification,
//! which requires the CPU's exact crease list. `exactness` reports how many
//! edges the f32 screen left to the exact path and how many reached the
//! host's acos (last gpu-only call, per member).
// The competitors' runners allocate with mimalloc (Trueform's own, MeshLib's
// packaged one). With the Windows system heap every large fresh output is
// mapped and faulted in again per call, which the lanes that return an owned
// result would pay and the competitors would not.
#[cfg(windows)]
#[global_allocator]
static GLOBAL_ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::{error::Error, hint::black_box, time::Instant};

use crater::features::extract_crease_edges;
use crater::gpu_asset::GpuMeshDevice;
use crater::gpu_creases::GpuPreparedCreases;
use crater::gpu_host_emit::GpuHostEmitter;
use crater::primitives;
use crater_bench::topology_lanes::{
    StreamStep, lanes, run_lane, run_stream, sphere_segments,
};
use serde_json::json;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [scale, copies, samples, degrees] = args.as_slice() else {
        return Err("usage: crease-gpu-screen SCALE COPIES SAMPLES DEGREES".into());
    };
    let (copies, samples, degrees): (usize, usize, f64) =
        (copies.parse()?, samples.parse()?, degrees.parse()?);
    let (segments, rings) = sphere_segments(scale)?;
    let depth: usize = std::env::var("STREAM_DEPTH")
        .ok()
        .map(|value| value.parse())
        .transpose()?
        .unwrap_or(2);
    rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build_global()?;
    let mesh = primitives::deformed_sphere(1.0, segments, rings)?;
    let angle = degrees.to_radians();
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let assets: Vec<_> = (0..copies)
        .map(|_| device.prepare_mesh(&mesh))
        .collect::<std::result::Result<_, _>>()?;
    // Includes building the shader and pipelines once per member.
    let prepare_start = Instant::now();
    let mut prepared: Vec<GpuPreparedCreases> = assets
        .iter()
        .map(|asset| device.prepare_creases(asset))
        .collect::<std::result::Result<_, _>>()?;
    let prepare_ms = ms(prepare_start);
    let meshes: Vec<_> = (0..copies).map(|_| mesh.clone()).collect();
    let reference = extract_crease_edges(&mesh, angle)?;
    let check = |edges: &Vec<[u32; 2]>| -> Result<()> {
        if edges != &reference {
            return Err(format!(
                "GPU creases differ from the CPU: {} vs {}",
                edges.len(),
                reference.len()
            )
            .into());
        }
        Ok(())
    };
    let mut exactness = Vec::new();
    let mut reused = vec![Vec::new(); prepared.len()];
    let mut emitter = GpuHostEmitter::<GpuPreparedCreases>::new();
    let lane_list = lanes(&[
        "gpu-only",
        "gpu-cpu",
        "gpu-cpu-reuse",
        "gpu-cpu-stream",
        "gpu-cpu-stream-reuse",
        "cpu-only",
    ]);
    let reversed: Vec<_> = lane_list.iter().rev().cloned().collect();
    let mut rounds = Vec::new();
    for (round, order) in [lane_list.clone(), reversed].into_iter().enumerate() {
        for lane in order {
            // The stream lane's final frame, checked after its clock.
            let mut kept = None;
            let mut result = match lane.as_str() {
                "gpu-only" | "gpu-separate" => run_lane(&lane, samples, |last| {
                    let start = Instant::now();
                    let mut outputs = if lane == "gpu-only" {
                        GpuPreparedCreases::extract_resident_group(prepared.iter_mut(), angle)?
                    } else {
                        let mut outputs = Vec::with_capacity(copies);
                        for batch in prepared.iter_mut() {
                            outputs.push(batch.extract_resident(angle)?);
                        }
                        outputs
                    };
                    for output in outputs.iter_mut() {
                        pollster::block_on(output.wait_retain())?;
                    }
                    black_box(&outputs);
                    let elapsed = ms(start);
                    if last {
                        exactness = outputs.iter().map(|o| o.exactness_counts()).collect();
                        for output in outputs {
                            check(&pollster::block_on(output.download())?)?;
                        }
                    }
                    Ok(elapsed)
                })?,
                "gpu-cpu-reuse" => run_lane(&lane, samples, |last| {
                    let start = Instant::now();
                    emitter.submit_group(prepared.iter_mut(), angle)?;
                    pollster::block_on(emitter.receive_group_into(prepared.iter_mut(), &mut reused))?;
                    black_box(&reused);
                    let elapsed = ms(start);
                    if last {
                        reused.iter().try_for_each(check)?;
                    }
                    Ok(elapsed)
                })?,
                "gpu-cpu-stream-reuse" => run_stream(&lane, samples, depth, |step| {
                    match step {
                        StreamStep::Submit => emitter.submit_group(prepared.iter_mut(), angle)?,
                        StreamStep::Receive { .. } => {
                            pollster::block_on(
                                emitter.receive_group_into(prepared.iter_mut(), &mut reused),
                            )?;
                            black_box(&reused);
                        }
                        StreamStep::Verify => reused.iter().try_for_each(check)?,
                    }
                    Ok(())
                })?,
                "gpu-cpu" => run_lane(&lane, samples, |last| {
                    let start = Instant::now();
                    emitter.submit_group(prepared.iter_mut(), angle)?;
                    let outputs = pollster::block_on(emitter.receive_group(prepared.iter_mut()))?;
                    black_box(&outputs);
                    let elapsed = ms(start);
                    if last {
                        outputs.iter().try_for_each(check)?;
                    }
                    Ok(elapsed)
                })?,
                "gpu-cpu-stream" => run_stream(&lane, samples, depth, |step| {
                    match step {
                        StreamStep::Submit => emitter.submit_group(prepared.iter_mut(), angle)?,
                        StreamStep::Receive { last } => {
                            let outputs =
                                pollster::block_on(emitter.receive_group(prepared.iter_mut()))?;
                            black_box(&outputs);
                            if last {
                                kept = Some(outputs);
                            }
                        }
                        StreamStep::Verify => kept
                            .take()
                            .ok_or("no stream frame kept")?
                            .iter()
                            .try_for_each(check)?,
                    }
                    Ok(())
                })?,
                "cpu-only" => run_lane(&lane, samples, |last| {
                    let start = Instant::now();
                    let results: Vec<_> = meshes
                        .iter()
                        .map(|mesh| extract_crease_edges(mesh, angle))
                        .collect::<std::result::Result<_, _>>()?;
                    black_box(&results);
                    let elapsed = ms(start);
                    if last && results.iter().any(|edges| edges != &reference) {
                        return Err("CPU creases changed".into());
                    }
                    Ok(elapsed)
                })?,
                "cpu-upload" => run_lane(&lane, samples, |last| {
                    let start = Instant::now();
                    let results: Vec<_> = meshes
                        .iter()
                        .map(|mesh| extract_crease_edges(mesh, angle))
                        .collect::<std::result::Result<_, _>>()?;
                    let mut outputs = Vec::with_capacity(copies);
                    for (batch, edges) in prepared.iter_mut().zip(&results) {
                        outputs.push(batch.upload_cpu_creases_resident(edges)?);
                    }
                    for output in outputs.iter_mut() {
                        pollster::block_on(output.wait_retain())?;
                    }
                    black_box(&outputs);
                    let elapsed = ms(start);
                    if last {
                        for output in outputs {
                            check(&pollster::block_on(output.download())?)?;
                        }
                    }
                    Ok(elapsed)
                })?,
                other => return Err(format!("unknown lane {other}").into()),
            };
            eprintln!("creases {scale} x{copies} round {round} {lane} done");
            result["round"] = json!(round);
            rounds.push(result);
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "crease-edges",
            "scale": scale, "copies": copies, "degrees": degrees,
            "triangles": mesh.triangle_count(), "creases": reference.len(),
            "samples": samples, "stream_depth": depth, "adapter": device.adapter_name(),
            "emit_readback_bytes_total": emitter.readback_bytes(), "prepare_ms": prepare_ms,
            "exactness": exactness.iter().map(|&(undecided, host)| json!({
                "screen_undecided_edges": undecided, "host_decided_edges": host,
            })).collect::<Vec<_>>(),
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
