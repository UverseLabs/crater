//! Development screen, not certified competitor-matrix evidence.
//!
//! `orientation-gpu-screen SCALE COPIES SAMPLES SHAPE [LANES]` with SCALE =
//! small | medium | huge | giant and SHAPE = scrambled (one deformed-sphere
//! shell with about a third of its faces flipped), inward (the shell fully
//! reversed: one closed component to flip) or islands (as many 256-triangle
//! UV spheres as the scale has triangles, interleaved triangle by triangle,
//! every third one inward and all scrambled). Positive orientation with the
//! default options (`NonManifoldEdgePolicy::Barrier`).
//!
//! Lanes (comma-separated; default `gpu-only,gpu-cpu,gpu-cpu-pipelined,cpu-only`):
//! - `gpu-only` (GPU preview): every member's orientation in one submission
//!   plus its 32-byte status fence; results stay resident;
//! - `gpu-cpu` (GPU->CPU emit): `orient_emit_group` (compute and result copy
//!   in one submission) and `wait`, every member's oriented faces and
//!   provenance in host memory inside the clock, calls back to back;
//! - `gpu-cpu-pipelined`: the same emits with call N+1 submitted before
//!   call N is waited for; the sample is the interval between successive
//!   completed emits (the sustained per-call time is their mean);
//! - `cpu-only`: `orient_mesh` per member (owned mesh and report);
//! - `cpu-upload` (extra): `orient_mesh`, upload into the resident buffers,
//!   wait;
//! - `gpu-download` (extra): `gpu-only` then `download_group`.
//!
//! Warmup of at least 20 calls and 500 ms, two lane orders; the last call
//! of each lane must equal the CPU result exactly.
//!
//! `orientation-gpu-screen SCALE COPIES 0 SHAPE ofi:PATH` instead writes the
//! fixture as an OFI1 file for the native competitor screens: COPIES
//! disjoint copies (translated, own vertex IDs) in one mesh.
use std::{error::Error, hint::black_box, time::Instant};

use crater::gpu_asset::GpuMeshDevice;
use crater::gpu_orientation::{
    GpuOrientationEmit, GpuOrientationOutput, GpuPreparedOrientation, GpuResidentOrientation,
};
use crater::{Mesh, OrientationOptions, orient_mesh, primitives, reverse_winding};
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Default warmup calls; `ORIENTATION_SCREEN_WARMUPS` lowers it for the
/// slow CPU lanes at Giant x10 (the 500 ms warmup floor still applies).
const WARMUPS: usize = 20;
const WARMUP_TIME: std::time::Duration = std::time::Duration::from_millis(500);

fn distribution(samples: Vec<f64>) -> Value {
    let mean = samples.iter().sum::<f64>() / samples.len().max(1) as f64;
    let mut ordered = samples.clone();
    ordered.sort_by(f64::total_cmp);
    let quantile = |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    json!({"median_ms": quantile(0.5), "p95_ms": quantile(0.95), "p99_ms": quantile(0.99),
        "mean_ms": mean})
}

fn scramble(mesh: &Mesh) -> Result<Mesh> {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let triangles = mesh
        .triangles()
        .iter()
        .map(|&[a, b, c]| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            if state % 3 == 0 { [a, c, b] } else { [a, b, c] }
        })
        .collect();
    Ok(Mesh::new(mesh.vertices().to_vec(), triangles)?)
}

fn islands(count: usize) -> Result<Mesh> {
    let base = primitives::uv_sphere(1.0, 16, 8)?;
    let n = base.vertex_count() as u32;
    let mut vertices = Vec::with_capacity(base.vertex_count() * count);
    for part in 0..count {
        let (x, y) = ((part % 128) as f32 * 3.0, (part / 128) as f32 * 3.0);
        vertices.extend(base.vertices().iter().map(|&[a, b, c]| [a + x, b + y, c]));
    }
    let mut triangles = Vec::with_capacity(base.triangle_count() * count);
    for &[a, b, c] in base.triangles() {
        for part in 0..count as u32 {
            let o = part * n;
            triangles.push(if part % 3 == 1 {
                [a + o, c + o, b + o]
            } else {
                [a + o, b + o, c + o]
            });
        }
    }
    scramble(&Mesh::new(vertices, triangles)?)
}

fn fixture(scale: &str, shape: &str) -> Result<Mesh> {
    let (segments, rings) = match scale {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        _ => return Err("scale must be small|medium|huge|giant".into()),
    };
    let sphere = primitives::deformed_sphere(1.0, segments, rings)?;
    match shape {
        "scrambled" => scramble(&sphere),
        "inward" => Ok(reverse_winding(&sphere)?),
        "islands" => islands((sphere.triangle_count() / 256).max(2)),
        _ => Err("shape must be scrambled|inward|islands".into()),
    }
}

fn write_ofi(scale: &str, copies: usize, shape: &str, path: &str) -> Result<()> {
    let mesh = fixture(scale, shape)?;
    let (n, f) = (mesh.vertex_count(), mesh.triangle_count());
    let mut words: Vec<u32> = vec![0x3149_464f, (n * copies) as u32, (f * copies) as u32, 0];
    for copy in 0..copies {
        let dx = copy as f32 * 4.0;
        words.extend(
            mesh.vertices()
                .iter()
                .flat_map(|&[x, y, z]| [(x + dx).to_bits(), y.to_bits(), z.to_bits()]),
        );
    }
    for copy in 0..copies {
        let o = (copy * n) as u32;
        words.extend(mesh.triangles().iter().flat_map(|t| t.map(|v| v + o)));
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(path, bytes)?;
    Ok(())
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (scale, copies, samples, shape) = match args.as_slice() {
        [scale, copies, samples, shape] | [scale, copies, samples, shape, _] => {
            (scale, copies.parse::<usize>()?, samples.parse::<usize>()?, shape)
        }
        _ => return Err("usage: orientation-gpu-screen SCALE COPIES SAMPLES SHAPE [LANES]".into()),
    };
    if let Some(path) = args.get(4).and_then(|lane| lane.strip_prefix("ofi:")) {
        return write_ofi(scale, copies, shape, path);
    }
    let all = [
        "gpu-only",
        "gpu-cpu",
        "gpu-cpu-pipelined",
        "cpu-only",
        "cpu-upload",
        "gpu-download",
    ];
    let lanes: Vec<&str> = match args.get(4) {
        Some(list) => list
            .split(',')
            .map(|lane| {
                all.iter()
                    .copied()
                    .find(|known| *known == lane)
                    .ok_or_else(|| format!("unknown lane {lane}"))
            })
            .collect::<std::result::Result<_, _>>()?,
        None => all[..4].to_vec(),
    };
    rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build_global()?;
    let mesh = fixture(scale, shape)?;
    let options = OrientationOptions::default();
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let assets: Vec<_> = (0..copies)
        .map(|_| device.prepare_mesh(&mesh))
        .collect::<std::result::Result<_, _>>()?;
    let mut prepared: Vec<GpuPreparedOrientation> = assets
        .iter()
        .map(|asset| device.prepare_orientation(asset, options))
        .collect::<std::result::Result<_, _>>()?;
    let meshes: Vec<_> = (0..copies).map(|_| mesh.clone()).collect();
    let reference = orient_mesh(&mesh, options)?;
    let check = |output: &GpuOrientationOutput| -> Result<()> {
        if output.triangles != reference.mesh.triangles()
            || output.provenance != reference.report.provenance
            || output.summary.region_count != reference.report.region_count
        {
            return Err("orientation differs from the CPU".into());
        }
        Ok(())
    };
    let warmup_calls: usize = match std::env::var("ORIENTATION_SCREEN_WARMUPS") {
        Ok(value) => value.parse()?,
        Err(_) => WARMUPS,
    };
    let mut fallbacks = 0usize;
    let mut rounds = Vec::new();
    let reversed: Vec<&str> = lanes.iter().rev().copied().collect();
    for (round, order) in [lanes.clone(), reversed].into_iter().enumerate() {
        for lane in order {
            let mut times = Vec::with_capacity(samples);
            let warm_start = Instant::now();
            let mut warmups = 0usize;
            let mut first = None;
            let mut pending: Option<GpuOrientationEmit> = None;
            loop {
                let warming = warmups < warmup_calls || warm_start.elapsed() < WARMUP_TIME;
                let last = !warming && times.len() + 1 == samples;
                let start = Instant::now();
                // Timing ends before the last call's verification download
                // (except in gpu-owned, where the download is the lane).
                let mut stop = None;
                let mut finals = Vec::new();
                match lane {
                    "cpu-upload" => {
                        let results: Vec<_> = meshes
                            .iter()
                            .map(|mesh| orient_mesh(mesh, options))
                            .collect::<std::result::Result<_, _>>()?;
                        let mut outputs = Vec::with_capacity(copies);
                        for (batch, result) in prepared.iter_mut().zip(&results) {
                            outputs.push(batch.upload_cpu_orientation_resident(result)?);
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
                    "cpu-only" => {
                        let results: Vec<_> = meshes
                            .iter()
                            .map(|mesh| orient_mesh(mesh, options))
                            .collect::<std::result::Result<_, _>>()?;
                        black_box(&results);
                        stop.get_or_insert(start.elapsed());
                        if last {
                            for result in &results {
                                if result.mesh.triangles() != reference.mesh.triangles()
                                    || result.report != reference.report
                                {
                                    return Err("CPU orientation is not deterministic".into());
                                }
                            }
                        }
                    }
                    "gpu-only" => {
                        let mut outputs =
                            GpuPreparedOrientation::orient_resident_group(prepared.iter_mut())?;
                        for output in outputs.iter_mut() {
                            if pollster::block_on(output.wait_retain())?.cpu_fallback {
                                fallbacks += 1;
                            }
                        }
                        black_box(&outputs);
                        stop.get_or_insert(start.elapsed());
                        if last {
                            for output in outputs {
                                finals.push(pollster::block_on(output.download())?);
                            }
                        }
                    }
                    "gpu-cpu" => {
                        let emit = GpuPreparedOrientation::orient_emit_group(prepared.iter_mut())?;
                        let outputs = pollster::block_on(emit.wait())?;
                        fallbacks += outputs.iter().filter(|o| o.summary.cpu_fallback).count();
                        black_box(&outputs);
                        stop.get_or_insert(start.elapsed());
                        finals = outputs;
                    }
                    "gpu-cpu-pipelined" => {
                        if pending.is_none() {
                            pending = Some(GpuPreparedOrientation::orient_emit_group(
                                prepared.iter_mut(),
                            )?);
                        }
                        let next = GpuPreparedOrientation::orient_emit_group(prepared.iter_mut())?;
                        let previous = pending.replace(next).expect("primed");
                        let outputs = pollster::block_on(previous.wait())?;
                        fallbacks += outputs.iter().filter(|o| o.summary.cpu_fallback).count();
                        black_box(&outputs);
                        stop.get_or_insert(start.elapsed());
                        finals = outputs;
                        if last {
                            // Drain the frame in flight outside the clock.
                            let tail = pending.take().expect("in flight");
                            for output in pollster::block_on(tail.wait())? {
                                check(&output)?;
                            }
                        }
                    }
                    _ => {
                        let outputs =
                            GpuPreparedOrientation::orient_resident_group(prepared.iter_mut())?;
                        let downloaded =
                            pollster::block_on(GpuResidentOrientation::download_group(outputs))?;
                        fallbacks += downloaded.iter().filter(|o| o.summary.cpu_fallback).count();
                        black_box(&downloaded);
                        stop.get_or_insert(start.elapsed());
                        finals = downloaded;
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
                    for output in &finals {
                        check(output)?;
                    }
                    break;
                }
            }
            eprintln!("orientation {scale} x{copies} {shape} round {round} {lane} done");
            rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                "distribution": distribution(times)}));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "positive-orientation",
            "scale": scale, "copies": copies, "shape": shape,
            "triangles": mesh.triangle_count(), "regions": reference.report.region_count,
            "flipped": reference.report.flipped_triangles.len(),
            "gpu_cpu_fallbacks": fallbacks,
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
