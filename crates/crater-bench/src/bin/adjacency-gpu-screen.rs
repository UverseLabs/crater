//! Development screen, not certified competitor-matrix evidence.
//!
//! `adjacency-gpu-screen SCALE COPIES SAMPLES` with SCALE = small | medium |
//! huge | giant (deformed spheres). The canonical source-edge -> face CSR
//! (`GpuEdgeFaceCsr`, every one of the 3F edge uses kept), in three lanes
//! (see `crater_bench::topology_lanes`):
//!
//! - `gpu-only`: every member's build in one submission
//!   (`compute_resident_group`); the CSR stays resident, the clock stops at
//!   the status fence;
//! - `gpu-cpu`: the same submission also copies every member's CSR into a
//!   host slot (`GpuHostEmitter`), decoded into an owned `GpuEdgeFaceCsr`
//!   inside the clock; `gpu-cpu-reuse` decodes the same frame into
//!   caller-owned outputs reused across calls (`receive_group_into`);
//!   `gpu-cpu-stream` keeps `STREAM_DEPTH` (default 2) such frames in flight
//!   (`gpu-cpu-stream-reuse`: decoded into reused outputs);
//! - `cpu-only`: `MeshAdjacency::build` per member, flattened into the same
//!   CSR (the CPU side of the earlier `photon-cpu` comparator lane, without
//!   its upload);
//! - `cpu-upload` (only with `LANES`): that CPU CSR uploaded into the
//!   resident buffers.
//!
//! Two lane orders; the last call of each lane must equal the CPU CSR.
use std::{error::Error, hint::black_box, time::Instant};

use crater::gpu_adjacency::{GpuEdgeFaceCsr, GpuPreparedAdjacency};
use crater::gpu_asset::GpuMeshDevice;
use crater::gpu_host_emit::GpuHostEmitter;
use crater::{Mesh, MeshAdjacency, primitives};
use crater_bench::topology_lanes::{
    StreamStep, lanes, run_lane, run_stream, sphere_segments,
};
use serde_json::json;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn cpu_csr(mesh: &Mesh) -> Result<GpuEdgeFaceCsr> {
    let native = MeshAdjacency::build(black_box(mesh))?;
    let mut result = GpuEdgeFaceCsr {
        edges: native.edges().to_vec(),
        offsets: Vec::with_capacity(native.edge_count() + 1),
        face_ids: Vec::with_capacity(mesh.triangle_count() * 3),
    };
    result.offsets.push(0);
    for edge in 0..native.edge_count() {
        let incidents = native
            .edge_incidents(edge as u32)
            .ok_or("edge without incidents")?;
        result.face_ids.extend_from_slice(incidents.triangles());
        result.offsets.push(result.face_ids.len() as u64);
    }
    Ok(result)
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [scale, copies, samples] = args.as_slice() else {
        return Err("usage: adjacency-gpu-screen SCALE COPIES SAMPLES".into());
    };
    let (copies, samples): (usize, usize) = (copies.parse()?, samples.parse()?);
    let (segments, rings) = sphere_segments(scale)?;
    let depth: usize = std::env::var("STREAM_DEPTH")
        .ok()
        .map(|value| value.parse())
        .transpose()?
        .unwrap_or(2);
    // CRATER_EMIT_PACKED=0 emits the wide CSR layout (A/B of the pack).
    let packed = std::env::var("CRATER_EMIT_PACKED").map_or(true, |value| value != "0");
    rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build_global()?;
    let mesh = primitives::deformed_sphere(1.0, segments, rings)?;
    let expected = cpu_csr(&mesh)?;
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let (v, f) = (mesh.vertex_count() as u32, mesh.triangle_count() as u32);
    let mut prepared: Vec<GpuPreparedAdjacency> = (0..copies)
        .map(|_| {
            pollster::block_on(device.prepare_adjacency(
                v,
                mesh.triangles(),
                expected.edges.len() as u32,
            ))
        })
        .collect::<std::result::Result<_, _>>()?;
    for member in &mut prepared {
        member.set_emit_packed(packed);
    }
    let meshes: Vec<_> = (0..copies).map(|_| mesh.clone()).collect();
    let check = |csr: &GpuEdgeFaceCsr| -> Result<()> {
        if csr != &expected {
            return Err("adjacency CSR differs from the CPU".into());
        }
        Ok(())
    };
    let mut emitter = GpuHostEmitter::<GpuPreparedAdjacency>::new();
    let lane_list = lanes(&[
        "gpu-only",
        "gpu-cpu",
        "gpu-cpu-reuse",
        "gpu-cpu-stream",
        "gpu-cpu-stream-reuse",
        "cpu-only",
    ]);
    let mut reused = vec![GpuEdgeFaceCsr::default(); prepared.len()];
    let reversed: Vec<_> = lane_list.iter().rev().cloned().collect();
    let mut rounds = Vec::new();
    for (round, order) in [lane_list.clone(), reversed].into_iter().enumerate() {
        for lane in order {
            // The stream lane's final frame, checked after its clock.
            let mut kept = None;
            let mut result = match lane.as_str() {
                "gpu-only" => run_lane(&lane, samples, |last| {
                    let start = Instant::now();
                    let mut group = GpuPreparedAdjacency::compute_resident_group(prepared.iter_mut())?;
                    pollster::block_on(group.wait_retain())?;
                    black_box(group.counts(0)?);
                    let elapsed = ms(start);
                    if last {
                        pollster::block_on(group.download_all())?
                            .iter()
                            .try_for_each(check)?;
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
                    let results: Vec<_> = meshes.iter().map(cpu_csr).collect::<Result<_>>()?;
                    black_box(&results);
                    let elapsed = ms(start);
                    if last {
                        results.iter().try_for_each(check)?;
                    }
                    Ok(elapsed)
                })?,
                "cpu-upload" => run_lane(&lane, samples, |last| {
                    let start = Instant::now();
                    let results: Vec<_> = meshes.iter().map(cpu_csr).collect::<Result<_>>()?;
                    let mut residents = Vec::with_capacity(copies);
                    for (batch, csr) in prepared.iter_mut().zip(&results) {
                        residents.push(batch.upload_cpu_csr_resident(v, f, csr)?);
                    }
                    drop(results);
                    for resident in residents.iter_mut() {
                        pollster::block_on(resident.wait_retain())?;
                    }
                    let elapsed = ms(start);
                    if last {
                        for resident in residents {
                            check(&pollster::block_on(resident.download())?)?;
                        }
                    }
                    Ok(elapsed)
                })?,
                other => return Err(format!("unknown lane {other}").into()),
            };
            eprintln!("adjacency {scale} x{copies} round {round} {lane} done");
            result["round"] = json!(round);
            rounds.push(result);
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "edge-face-csr",
            "scale": scale, "copies": copies, "vertices": v, "triangles": f,
            "edges": expected.edges.len(), "samples": samples, "stream_depth": depth, "emit_packed": packed,
            "adapter": device.adapter_name(),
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
