//! Development screen, not certified competitor-matrix evidence.
//!
//! `components-gpu-screen SCALE COPIES SAMPLES CONNECTIVITY SHAPE` with
//! SCALE = small | medium | huge | giant, CONNECTIVITY = edge | vertex and
//! SHAPE = one (one deformed-sphere shell) | islands (as many 256-triangle
//! UV spheres as the scale's triangle count, interleaved triangle by
//! triangle). Three lanes (see `crater_bench::topology_lanes`):
//!
//! - `gpu-only`: every member's analysis in one submission; labels and sizes
//!   stay resident, the clock stops at the fence;
//! - `gpu-cpu`: the same submission also copies every member's labels and
//!   sizes into host slots (`GpuHostEmitter`), decoded into owned
//!   `GpuComponentLabels` inside the clock; `gpu-cpu-reuse` decodes the
//!   same frame into caller-owned labels reused across calls
//!   (`receive_group_into`); `gpu-cpu-stream` keeps `STREAM_DEPTH`
//!   (default 2) such frames in flight, `gpu-cpu-stream-reuse` the same
//!   decoding into reused labels;
//! - `cpu-only`: `MeshComponents::analyze` per member;
//! - `cpu-upload` (only with `LANES`): the CPU result uploaded into the
//!   resident buffers, the older same-destination lane.
//!
//! Two lane orders; the last call of each lane must equal the CPU labels
//! exactly (downloaded after the clock for `gpu-only`).
use std::{error::Error, hint::black_box, time::Instant};

use crater::gpu_asset::GpuMeshDevice;
use crater::gpu_components::{GpuComponentLabels, GpuPreparedComponents};
use crater::gpu_host_emit::GpuHostEmitter;
use crater::{ComponentConnectivity, Mesh, MeshComponents, primitives};
use crater_bench::topology_lanes::{
    StreamStep, lanes, run_lane, run_stream, sphere_segments,
};
use serde_json::json;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn islands(count: usize) -> Result<Mesh> {
    let base = primitives::uv_sphere(1.0, 16, 8)?;
    let n = base.vertex_count() as u32;
    let mut vertices = Vec::with_capacity(base.vertex_count() * count);
    for part in 0..count {
        let (x, y) = ((part % 128) as f32 * 3.0, (part / 128) as f32 * 3.0);
        vertices.extend(base.vertices().iter().map(|&[a, b, c]| [a + x, b + y, c]));
    }
    let mut triangles = Vec::with_capacity(base.triangle_count() * count);
    for t in base.triangles() {
        for part in 0..count as u32 {
            triangles.push(t.map(|v| v + part * n));
        }
    }
    Ok(Mesh::new(vertices, triangles)?)
}

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [scale, copies, samples, connectivity, shape] = args.as_slice() else {
        return Err("usage: components-gpu-screen SCALE COPIES SAMPLES CONNECTIVITY SHAPE".into());
    };
    let (copies, samples): (usize, usize) = (copies.parse()?, samples.parse()?);
    let (segments, rings) = sphere_segments(scale)?;
    let connectivity = match connectivity.as_str() {
        "edge" => ComponentConnectivity::Edge,
        "vertex" => ComponentConnectivity::Vertex,
        _ => return Err("connectivity must be edge|vertex".into()),
    };
    let depth: usize = std::env::var("STREAM_DEPTH")
        .ok()
        .map(|value| value.parse())
        .transpose()?
        .unwrap_or(2);
    rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build_global()?;
    let sphere = primitives::deformed_sphere(1.0, segments, rings)?;
    let mesh = match shape.as_str() {
        "one" => sphere,
        "islands" => islands((sphere.triangle_count() / 256).max(2))?,
        _ => return Err("shape must be one|islands".into()),
    };
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let assets: Vec<_> = (0..copies)
        .map(|_| device.prepare_mesh(&mesh))
        .collect::<std::result::Result<_, _>>()?;
    let mut prepared: Vec<GpuPreparedComponents> = assets
        .iter()
        .map(|asset| device.prepare_components(asset, connectivity))
        .collect::<std::result::Result<_, _>>()?;
    // CRATER_EMIT_PACKED=0 emits one word per label (A/B of the pack).
    let packed = std::env::var("CRATER_EMIT_PACKED").map_or(true, |value| value != "0");
    for member in &mut prepared {
        member.set_emit_packed(packed);
    }
    let meshes: Vec<_> = (0..copies).map(|_| mesh.clone()).collect();
    let reference = MeshComponents::analyze(&mesh, connectivity);
    let reference_sizes: Vec<u32> = (0..reference.component_count())
        .map(|c| reference.triangle_count(c).unwrap_or(0) as u32)
        .collect();
    let check = |labels: &GpuComponentLabels| -> Result<()> {
        if labels.triangle_components != reference.triangle_components()
            || labels.component_sizes != reference_sizes
        {
            return Err("component labels or sizes differ from the CPU".into());
        }
        Ok(())
    };
    let mut emitter = GpuHostEmitter::<GpuPreparedComponents>::new();
    let lane_list = lanes(&[
        "gpu-only",
        "gpu-cpu",
        "gpu-cpu-reuse",
        "gpu-cpu-stream",
        "gpu-cpu-stream-reuse",
        "cpu-only",
    ]);
    let mut reused = vec![GpuComponentLabels::default(); prepared.len()];
    let reversed: Vec<_> = lane_list.iter().rev().cloned().collect();
    let mut rounds = Vec::new();
    for (round, order) in [lane_list.clone(), reversed].into_iter().enumerate() {
        for lane in order {
            // The stream lane's final frame, checked after its clock.
            let mut kept = None;
            let result = match lane.as_str() {
                "gpu-only" => run_lane(&lane, samples, |last| {
                    let start = Instant::now();
                    let mut outputs =
                        GpuPreparedComponents::analyze_resident_group(prepared.iter_mut())?;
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
                "gpu-cpu" => run_lane(&lane, samples, |last| {
                    let start = Instant::now();
                    emitter.submit_group(prepared.iter_mut(), ())?;
                    let outputs = pollster::block_on(emitter.receive_group(prepared.iter_mut()))?;
                    black_box(&outputs);
                    let elapsed = ms(start);
                    if last {
                        outputs.iter().try_for_each(check)?;
                    }
                    Ok(elapsed)
                })?,
                "gpu-cpu-reuse" => run_lane(&lane, samples, |last| {
                    let start = Instant::now();
                    emitter.submit_group(prepared.iter_mut(), ())?;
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
                        StreamStep::Submit => emitter.submit_group(prepared.iter_mut(), ())?,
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
                "gpu-cpu-stream" => run_stream(&lane, samples, depth, |step| {
                    match step {
                        StreamStep::Submit => emitter.submit_group(prepared.iter_mut(), ())?,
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
                        .map(|mesh| MeshComponents::analyze(mesh, connectivity))
                        .collect();
                    black_box(&results);
                    let elapsed = ms(start);
                    if last
                        && results
                            .iter()
                            .any(|r| r.triangle_components() != reference.triangle_components())
                    {
                        return Err("CPU labels changed".into());
                    }
                    Ok(elapsed)
                })?,
                "cpu-upload" => run_lane(&lane, samples, |last| {
                    let start = Instant::now();
                    let results: Vec<_> = meshes
                        .iter()
                        .map(|mesh| {
                            let components = MeshComponents::analyze(mesh, connectivity);
                            let sizes: Vec<u32> = (0..components.component_count())
                                .map(|c| components.triangle_count(c).unwrap_or(0) as u32)
                                .collect();
                            (components, sizes)
                        })
                        .collect();
                    let mut outputs = Vec::with_capacity(copies);
                    for (batch, (components, sizes)) in prepared.iter_mut().zip(&results) {
                        outputs.push(batch.upload_cpu_components_resident(
                            components.triangle_components(),
                            sizes,
                        )?);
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
            eprintln!("components {scale} x{copies} round {round} {lane} done");
            let mut result = result;
            result["round"] = json!(round);
            rounds.push(result);
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "connected-components",
            "scale": scale, "copies": copies, "shape": shape,
            "connectivity": format!("{connectivity:?}"), "triangles": mesh.triangle_count(),
            "components": reference.component_count(), "samples": samples,
            "stream_depth": depth, "emit_packed": packed, "adapter": device.adapter_name(),
            "emit_readback_bytes_total": emitter.readback_bytes(), "rounds": rounds,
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
