//! Development screen, not a certified competitor-matrix evidence producer.
//!
//! `neighborhood-gpu-screen SCALE [SAMPLES] [global|local] [remerge|scratch]`
//! with `NEIGHBORHOOD_COPIES=N` members (default 1) and `NEIGHBORHOOD_GRID`
//! for pole-free grids. All-vertex within-two-hop sorted neighbor-ID sets
//! (center excluded), in three lanes (see `crater_bench::topology_lanes`):
//!
//! - `gpu-only`: every member's query in one submission
//!   (`compute_resident_group`); the CSR sets stay resident, the clock stops
//!   at the status fence;
//! - `gpu-cpu`: the same submission also copies every member's sets into a
//!   host slot (`GpuHostEmitter`), decoded into owned
//!   `GpuVertexNeighborhoodSets` inside the clock; `gpu-cpu-stream` keeps
//!   `STREAM_DEPTH` (default 2) such frames in flight
//!   (`gpu-cpu-stream-reuse`: decoded into reused outputs);
//! - `cpu-only`: `all_k_ring_neighborhoods(2, Within)` per member (it also
//!   emits hop distances);
//! - `cpu-resident` (only with `LANES`): the CPU sets uploaded into the
//!   resident buffers.
//!
//! The heap defaults to local at Huge and Giant (as the topology comparator)
//! and the merge scratch is on. Two lane orders; the last call of each lane
//! must equal the CPU sets.
use std::{error::Error, hint::black_box, time::Instant};

use crater::gpu_host_emit::GpuHostEmitter;
use crater::{
    GpuNeighborhoodOptions, GpuPreparedVertexNeighborhoods, GpuVertexNeighborhoodSets,
    KRingNeighborhoods, KRingSelection, NeighborhoodLimits, NeighborhoodOptions,
    VertexNeighborhoodIndex, gpu_asset::GpuMeshDevice, primitives,
};
use crater_bench::topology_lanes::{
    StreamStep, lanes, run_lane, run_stream, sphere_segments,
};
use serde_json::json;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn cpu(index: &VertexNeighborhoodIndex) -> Result<KRingNeighborhoods> {
    Ok(index.all_k_ring_neighborhoods(
        2,
        KRingSelection::Within,
        NeighborhoodOptions::default(),
        NeighborhoodLimits::default(),
    )?)
}

fn verify(expected: &KRingNeighborhoods, actual: &GpuVertexNeighborhoodSets) -> Result<()> {
    if actual.offsets.len() != expected.vertex_count() + 1
        || actual.offsets.first() != Some(&0)
        || actual.offsets.last().copied().map(|n| n as usize) != Some(expected.entry_count())
        || actual.vertices.len() != expected.entry_count()
    {
        return Err("CSR counts differ".into());
    }
    for center in 0..expected.vertex_count() {
        let start = actual.offsets[center] as usize;
        let end = actual.offsets[center + 1] as usize;
        if actual.vertices.get(start..end) != expected.neighbor_vertices(center as u32) {
            return Err(format!("neighbor IDs differ at center {center}").into());
        }
    }
    Ok(())
}

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let scale = args.first().map(String::as_str).unwrap_or("medium");
    let (segments, rings) = sphere_segments(scale)?;
    let samples: usize = args.get(1).map(|s| s.parse()).transpose()?.unwrap_or(101);
    let local_heap = match args.get(2).map(String::as_str) {
        None => matches!(scale, "huge" | "giant"),
        Some("global") => false,
        Some("local") => true,
        _ => return Err("heap must be global|local".into()),
    };
    let merge_scratch = match args.get(3).map(String::as_str).unwrap_or("scratch") {
        "remerge" => false,
        "scratch" => true,
        _ => return Err("fill must be remerge|scratch".into()),
    };
    let copies: usize = std::env::var("NEIGHBORHOOD_COPIES")
        .ok()
        .map(|value| value.parse())
        .transpose()?
        .unwrap_or(1);
    let depth: usize = std::env::var("STREAM_DEPTH")
        .ok()
        .map(|value| value.parse())
        .transpose()?
        .unwrap_or(2);
    rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build_global()?;
    // `NEIGHBORHOOD_GRID`: pole-free regular grids with the sphere's vertex
    // count: UV-sphere poles have valence `segments`, grids at most six.
    let mesh = if std::env::var_os("NEIGHBORHOOD_GRID").is_some() {
        let (w, h) = (segments as usize, rings as usize + 1);
        let vertices = (0..h)
            .flat_map(|y| (0..w).map(move |x| [x as f32, y as f32, 0.0]))
            .collect();
        let mut triangles = Vec::new();
        for y in 0..h - 1 {
            for x in 0..w - 1 {
                let a = (y * w + x) as u32;
                triangles.push([a, a + 1, a + w as u32]);
                triangles.push([a + 1, a + w as u32 + 1, a + w as u32]);
            }
        }
        crater::Mesh::new(vertices, triangles)?
    } else {
        primitives::deformed_sphere(1.0, segments, rings)?
    };
    let index = VertexNeighborhoodIndex::new(&mesh, NeighborhoodLimits::default())?;
    let device = pollster::block_on(GpuMeshDevice::request())?;
    // Explicit conservative allocation budget, independent of CPU query output.
    let options = GpuNeighborhoodOptions {
        local_heap,
        output_capacity: u32::try_from(index.vertex_count())?
            .checked_mul(32)
            .ok_or("capacity overflow")?,
        max_merge_steps: 262_144,
        merge_scratch,
    };
    let mut batches: Vec<GpuPreparedVertexNeighborhoods> = (0..copies)
        .map(|_| pollster::block_on(device.prepare_vertex_neighborhoods(&index, options)))
        .collect::<std::result::Result<_, _>>()?;
    // CRATER_EMIT_PACKED=0 emits the wide sets (A/B of the pack).
    let packed = std::env::var("CRATER_EMIT_PACKED").map_or(true, |value| value != "0");
    for member in &mut batches {
        member.set_emit_packed(packed);
    }
    let expected = cpu(&index)?;
    let mut emitter = GpuHostEmitter::<GpuPreparedVertexNeighborhoods>::new();
    let lane_list = lanes(&[
        "gpu-only",
        "gpu-cpu",
        "gpu-cpu-reuse",
        "gpu-cpu-stream",
        "gpu-cpu-stream-reuse",
        "cpu-only",
    ]);
    let mut reused = vec![GpuVertexNeighborhoodSets::default(); batches.len()];
    let reversed: Vec<_> = lane_list.iter().rev().cloned().collect();
    let mut rounds = Vec::new();
    for (round, order) in [lane_list.clone(), reversed].into_iter().enumerate() {
        for lane in order {
            // The stream lane's final frame, checked after its clock.
            let mut kept = None;
            let mut result = match lane.as_str() {
                "gpu-only" => run_lane(&lane, samples, |last| {
                    let start = Instant::now();
                    let mut group =
                        GpuPreparedVertexNeighborhoods::compute_resident_group(batches.iter_mut())?;
                    pollster::block_on(group.wait_retain())?;
                    black_box(group.output_count(0)?);
                    let elapsed = ms(start);
                    if last {
                        for sets in pollster::block_on(group.download_all())? {
                            verify(&expected, &sets)?;
                        }
                    }
                    Ok(elapsed)
                })?,
                "gpu-cpu" => run_lane(&lane, samples, |last| {
                    let start = Instant::now();
                    emitter.submit_group(batches.iter_mut(), ())?;
                    let outputs = pollster::block_on(emitter.receive_group(batches.iter_mut()))?;
                    black_box(&outputs);
                    let elapsed = ms(start);
                    if last {
                        for sets in &outputs {
                            verify(&expected, sets)?;
                        }
                    }
                    Ok(elapsed)
                })?,
                "gpu-cpu-reuse" => run_lane(&lane, samples, |last| {
                    let start = Instant::now();
                    emitter.submit_group(batches.iter_mut(), ())?;
                    pollster::block_on(emitter.receive_group_into(batches.iter_mut(), &mut reused))?;
                    black_box(&reused);
                    let elapsed = ms(start);
                    if last {
                        for sets in &reused {
                            verify(&expected, sets)?;
                        }
                    }
                    Ok(elapsed)
                })?,
                "gpu-cpu-stream-reuse" => run_stream(&lane, samples, depth, |step| {
                    match step {
                        StreamStep::Submit => emitter.submit_group(batches.iter_mut(), ())?,
                        StreamStep::Receive { .. } => {
                            pollster::block_on(
                                emitter.receive_group_into(batches.iter_mut(), &mut reused),
                            )?;
                            black_box(&reused);
                        }
                        StreamStep::Verify => reused.iter().try_for_each(|sets| verify(&expected, sets))?,
                    }
                    Ok(())
                })?,
                "gpu-cpu-stream" => run_stream(&lane, samples, depth, |step| {
                    match step {
                        StreamStep::Submit => emitter.submit_group(batches.iter_mut(), ())?,
                        StreamStep::Receive { last } => {
                            let outputs =
                                pollster::block_on(emitter.receive_group(batches.iter_mut()))?;
                            black_box(&outputs);
                            if last {
                                kept = Some(outputs);
                            }
                        }
                        StreamStep::Verify => {
                            for sets in &kept.take().ok_or("no stream frame kept")? {
                                verify(&expected, sets)?;
                            }
                        }
                    }
                    Ok(())
                })?,
                "cpu-only" => run_lane(&lane, samples, |last| {
                    let start = Instant::now();
                    let results: Vec<_> = (0..copies).map(|_| cpu(&index)).collect::<Result<_>>()?;
                    black_box(&results);
                    let elapsed = ms(start);
                    if last && results.iter().any(|result| result != &expected) {
                        return Err("CPU output changed".into());
                    }
                    Ok(elapsed)
                })?,
                "cpu-resident" => run_lane(&lane, samples, |last| {
                    let start = Instant::now();
                    let sets: Vec<_> = (0..copies).map(|_| cpu(&index)).collect::<Result<_>>()?;
                    let mut outputs = Vec::with_capacity(copies);
                    for (batch, sets) in batches.iter_mut().zip(&sets) {
                        outputs.push(batch.upload_cpu_sets_resident(sets)?);
                    }
                    for output in outputs.iter_mut() {
                        pollster::block_on(output.wait_retain())?;
                        black_box(output.output_count()?);
                    }
                    let elapsed = ms(start);
                    if last {
                        for output in outputs {
                            verify(&expected, &pollster::block_on(output.download())?)?;
                        }
                    }
                    Ok(elapsed)
                })?,
                other => return Err(format!("unknown lane {other}").into()),
            };
            eprintln!("neighborhoods {scale} x{copies} round {round} {lane} done");
            result["round"] = json!(round);
            rounds.push(result);
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "within2-k-ring-ids",
            "scale": scale, "copies": copies, "adapter": device.adapter_name(),
            "local_heap": local_heap, "merge_scratch": merge_scratch, "thread_budget": 16,
            "vertices": mesh.vertex_count(), "triangles": mesh.triangle_count(),
            "neighbor_ids": expected.entry_count(), "samples": samples, "stream_depth": depth, "emit_packed": packed,
            "query": "all-source-vertex-within2-sorted-neighbor-ids-center-excluded",
            "emit_readback_bytes_total": emitter.readback_bytes(),
            "limitations": ["CPU additionally emits hop distances; GPU emits only ID sets"],
            "rounds": rounds,
        }))?
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("screen failed: {error}");
        std::process::exit(1);
    }
}
