//! Development screen, not certified competitor-matrix evidence.
//!
//! `measure-gpu-screen SCALE COPIES SAMPLES` with SCALE = small | medium |
//! huge | giant (deformed spheres). Surface area and signed volume of COPIES
//! independently prepared meshes, with results resident on the GPU:
//!
//! - `cpu` (lane `cpu-only`): `surface_area_f32` and `signed_volume_f32`
//!   per member (the faster f32 CPU contract), totals on the host;
//! - `cpu-f64`: `surface_area` and `signed_volume` per member, the f64 CPU
//!   functions in the GPU result's precision class, totals on the host;
//! - `cpu-upload` (only with `MEASURE_CPU_UPLOAD=1`): the f32 CPU totals
//!   uploaded into the resident buffer, then wait;
//! - `gpu-group` (lane `gpu-only`): every member's reductions in one
//!   submission, totals resident; the fence is the 16-byte readback of the
//!   totals (the measurement's completion signal);
//! - `gpu-cpu`: the same, then every member's totals emitted to the host as
//!   f64 values (`download`) inside the clock, back to back;
//! - `gpu-cpu-stream` (lane `gpu-cpu`, pipelined): `GpuMeasurementStream`
//!   with 8 calls in flight (`MEASURE_STREAM_DEPTH`); every iteration submits one call and emits the
//!   oldest call's totals to the host, so each sample is the sustained time
//!   per emitted call (call N's readback overlaps call N + 1's reductions).
//!   Its one-hit is the first call's own latency (submit to emit).
//!
//! `MEASURE_SHUFFLE=1` permutes the triangles (no structured runs).
//! Warmup of at least 20 calls and 500 ms, two lane orders. The last call of
//! each lane is checked against the f64 CPU measurement (2e-6 of the area),
//! and its first member's f64 result bits are recorded (`result_bits`), so
//! two builds can be compared bit for bit.
use std::{error::Error, hint::black_box, time::Instant};

use crater::gpu_asset::GpuMeshDevice;
use crater::gpu_measure::{GpuMeasurement, GpuMeasurementStream, GpuPreparedMeasurement};
use crater::{primitives, signed_volume, signed_volume_f32, surface_area, surface_area_f32};
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const WARMUPS: usize = 20;
const WARMUP_TIME: std::time::Duration = std::time::Duration::from_millis(500);
/// Calls in flight in the `gpu-cpu-stream` lane (`MEASURE_STREAM_DEPTH`).
const STREAM_DEPTH: usize = 8;

fn distribution(samples: Vec<f64>) -> Value {
    let mut ordered = samples.clone();
    ordered.sort_by(f64::total_cmp);
    let quantile = |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    json!({"median_ms": quantile(0.5), "p95_ms": quantile(0.95), "p99_ms": quantile(0.99)})
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [scale, copies, samples] = args.as_slice() else {
        return Err("usage: measure-gpu-screen SCALE COPIES SAMPLES".into());
    };
    let (copies, samples): (usize, usize) = (copies.parse()?, samples.parse()?);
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
    // MEASURE_SHUFFLE=1: deterministic triangle permutation, a general mesh
    // without the grid's structured triangle runs the CPU f32 path exploits.
    let shuffled = std::env::var("MEASURE_SHUFFLE").is_ok_and(|v| v == "1");
    let mesh = if shuffled {
        let mut triangles = mesh.triangles().to_vec();
        let mut seed = 0x2545_f491u64;
        for i in (1..triangles.len()).rev() {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            triangles.swap(i, (seed >> 33) as usize % (i + 1));
        }
        crater::Mesh::new(mesh.vertices().to_vec(), triangles)?
    } else {
        mesh
    };
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let assets: Vec<_> = (0..copies)
        .map(|_| device.prepare_mesh(&mesh))
        .collect::<std::result::Result<_, _>>()?;
    let mut prepared: Vec<GpuPreparedMeasurement> = assets
        .iter()
        .map(|asset| device.prepare_measurement(asset))
        .collect::<std::result::Result<_, _>>()?;
    let meshes: Vec<_> = (0..copies).map(|_| mesh.clone()).collect();
    let reference = (surface_area(&mesh), signed_volume(&mesh));
    // MEASURE_SKIP_CHECK=1: timing of diagnostic shader variants only.
    let skip_check = std::env::var("MEASURE_SKIP_CHECK").is_ok_and(|v| v == "1");
    let check = |measurement: GpuMeasurement| -> Result<()> {
        if skip_check {
            return Ok(());
        }
        let tolerance = 2.0e-6 * reference.0;
        if (measurement.surface_area - reference.0).abs() > tolerance
            || (measurement.signed_volume - reference.1).abs() > tolerance
        {
            return Err(format!("measurement {measurement:?} vs CPU {reference:?}").into());
        }
        Ok(())
    };
    let depth = std::env::var("MEASURE_STREAM_DEPTH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(STREAM_DEPTH);
    let mut lanes = vec!["cpu", "cpu-f64", "gpu-group", "gpu-cpu", "gpu-cpu-stream"];
    if std::env::var("MEASURE_CPU_UPLOAD").is_ok_and(|v| v == "1") {
        lanes.insert(2, "cpu-upload");
    }
    let reversed: Vec<_> = lanes.iter().rev().copied().collect();
    let mut rounds = Vec::new();
    for (round, order) in [lanes.clone(), reversed].into_iter().enumerate() {
        for lane in order {
            let mut times = Vec::with_capacity(samples);
            let warm_start = Instant::now();
            let mut warmups = 0usize;
            let mut first = None;
            let result_bits;
            let mut stream = GpuMeasurementStream::new(&device, depth);
            loop {
                let warming = warmups < WARMUPS || warm_start.elapsed() < WARMUP_TIME;
                let last = !warming && times.len() + 1 == samples;
                let start = Instant::now();
                // Timing ends before the last call's verification download.
                let mut stop = None;
                let mut finals = Vec::new();
                if lane == "cpu" {
                    let results: Vec<_> = meshes
                        .iter()
                        .map(|mesh| GpuMeasurement {
                            surface_area: surface_area_f32(mesh),
                            signed_volume: signed_volume_f32(mesh),
                        })
                        .collect();
                    black_box(&results);
                    stop.get_or_insert(start.elapsed());
                    if last {
                        finals = results;
                    }
                } else if lane == "cpu-f64" {
                    let results: Vec<_> = meshes
                        .iter()
                        .map(|mesh| GpuMeasurement {
                            surface_area: surface_area(mesh),
                            signed_volume: signed_volume(mesh),
                        })
                        .collect();
                    black_box(&results);
                    stop.get_or_insert(start.elapsed());
                    if last {
                        finals = results;
                    }
                } else if lane == "cpu-upload" {
                    let results: Vec<_> = meshes
                        .iter()
                        .map(|mesh| GpuMeasurement {
                            surface_area: surface_area_f32(mesh),
                            signed_volume: signed_volume_f32(mesh),
                        })
                        .collect();
                    let mut outputs = Vec::with_capacity(copies);
                    for (batch, &result) in prepared.iter_mut().zip(&results) {
                        outputs.push(batch.upload_cpu_measurement_resident(result)?);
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
                } else if lane == "gpu-cpu-stream" {
                    // Submit this call, emit the oldest one in flight (the
                    // very first call waits for itself: the one-hit latency).
                    stream.submit(prepared.iter_mut())?;
                    let mut results = None;
                    if stream.in_flight() == depth || first.is_none() {
                        results = pollster::block_on(stream.receive())?;
                    }
                    black_box(&results);
                    stop.get_or_insert(start.elapsed());
                    if last {
                        let mut latest = results;
                        while let Some(drained) = pollster::block_on(stream.receive())? {
                            latest = Some(drained);
                        }
                        finals = latest.unwrap_or_default();
                    }
                } else if lane == "gpu-cpu" {
                    let outputs =
                        GpuPreparedMeasurement::measure_resident_group(prepared.iter_mut())?;
                    let mut results = Vec::with_capacity(copies);
                    for output in outputs {
                        results.push(pollster::block_on(output.download())?);
                    }
                    black_box(&results);
                    stop.get_or_insert(start.elapsed());
                    if last {
                        finals = results;
                    }
                } else {
                    let mut outputs =
                        GpuPreparedMeasurement::measure_resident_group(prepared.iter_mut())?;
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
                    result_bits = finals.first().map(|m| {
                        [m.surface_area, m.signed_volume].map(|v| format!("{:016x}", v.to_bits()))
                    });
                    for measurement in finals {
                        check(measurement)?;
                    }
                    break;
                }
            }
            eprintln!("measure {scale} x{copies} round {round} {lane} done");
            rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                "result_bits": result_bits, "distribution": distribution(times)}));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "measure-area-volume",
            "scale": scale, "copies": copies, "triangles": mesh.triangle_count(),
            "shuffled_triangles": shuffled,
            "warmups": WARMUPS, "samples": samples, "stream_depth": depth, "rounds": rounds,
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
