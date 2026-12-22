//! Development screen, not certified competitor-matrix evidence.
//!
//! `slice-gpu-screen SCALE COPIES SAMPLES [Z]` with SCALE = small | medium |
//! huge | giant (the screens' deformed spheres), sliced by the plane
//! `z = Z` (default 0.125, the MeshLib XY-section fixture level):
//!
//! - `cpu-only`: `slice_plane` per member (host result);
//! - `gpu-cpu` (GPU->CPU emit): every member's GPU slice submitted, then all
//!   downloaded as exact host `SliceResult`s inside the clock
//!   (`download_all`: readbacks in order, the CPU finishes in parallel; same
//!   contract as `cpu-only`), calls back to back;
//! - `gpu-only` (GPU preview): every member's slice submitted, then each
//!   waited through a 16-byte completion/count header; the active-triangle
//!   list and contour topology records stay resident. Full record readback
//!   and verification happen after the clock.
//!
//! `SLICE_EMIT` selects how the `gpu-cpu` lane takes its host results:
//! `download` (default: a new `SliceResult` per call), `into` (the previous
//! call's results are handed back and their allocations reused), `stream`
//! and `stream-into` (pipelined: `SLICE_STREAM_LAG` slices, default 1, stay
//! in flight behind the one received, so the host emit of slice N overlaps
//! the GPU work of slice N+1; every clocked iteration submits one slice per
//! member and receives one, and `latency` is the time from a slice's submit
//! to its received result). `SLICE_VERIFY_ALL=1` compares every measured
//! result with `slice_plane` outside the clock. `SLICE_Z_CYCLE=z0,z1,...`
//! makes the calls of every lane cycle through these plane levels (changing
//! planes) instead of the fixed `Z`. `SLICE_AXIS_EXACT=0` disables the
//! exact thresholds of axis-aligned planes (A/B), `SLICE_EMIT_HELPER=0` the
//! emit helper thread of single calls (A/B), `SLICE_HOST_TOPOLOGY=1` leaves
//! the contour numbering to the host (A/B). The `cpu-prepared` lane slices
//! a `PreparedPlaneSlicer` per mesh. Every round reports
//! `stats`: how the first member's slices of that lane were completed.
//!
//! `sustained_ms` is the mean per-call time of the back-to-back measured
//! calls.
//!
//! Warmup of at least 20 calls and 500 ms, two lane orders. Timing ends
//! before the last call's verification, which requires the downloaded
//! results to equal `slice_plane` exactly.
use std::{collections::VecDeque, error::Error, hint::black_box, time::Instant};

use crater::gpu_asset::{GpuMeshAsset, GpuMeshDevice};
use crater::gpu_slice::{GpuPlaneSliceStats, GpuPreparedPlaneSlicer, GpuResidentPlaneSlice};
use crater::{
    Mesh, PreparedPlaneSlicer, SliceOptions, SlicePlane, SlicePointSource, SliceResult, primitives,
    slice_plane,
};
use sha2::{Digest, Sha256};
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// How the first member's slices of one lane were completed (warmups
/// included): the difference of two [`GpuPreparedPlaneSlicer::stats`].
fn stats_json(before: GpuPlaneSliceStats, after: GpuPlaneSliceStats) -> Value {
    json!({"topology": after.topology - before.topology,
        "classified": after.classified - before.classified,
        "topology_fallbacks": after.topology_fallbacks - before.topology_fallbacks,
        "fallback_flags": after.fallback_flags,
        "incomplete_readbacks": after.incomplete_readbacks - before.incomplete_readbacks,
        "resliced": after.resliced - before.resliced})
}

/// One measured pipelined `gpu-cpu` lane.
struct StreamLane {
    first_ms: f64,
    times: Vec<f64>,
    latencies: Vec<f64>,
    finals: Vec<SliceResult>,
    verified: usize,
}

/// The pipelined `gpu-cpu` lane: `lag` slices stay in flight behind the one
/// received. Every clocked iteration submits one slice per member and
/// receives one (the first also submits the `lag` slices ahead).
#[allow(clippy::too_many_arguments)]
fn stream_lane(
    slicers: &mut [GpuPreparedPlaneSlicer],
    assets: &[GpuMeshAsset],
    planes: &[SlicePlane],
    references: &[SliceResult],
    options: SliceOptions,
    samples: usize,
    lag: usize,
    reuse: bool,
    verify: bool,
) -> Result<StreamLane> {
    let copies = slicers.len();
    let (mut sent, mut taken) = (0usize, 0usize);
    let mut streams: Vec<_> = slicers
        .iter_mut()
        .zip(assets)
        .map(|(slicer, asset)| slicer.host_stream(asset))
        .collect();
    let mut reused: Vec<SliceResult> = Vec::new();
    let mut submitted = VecDeque::new();
    let (mut times, mut latencies) = (Vec::with_capacity(samples), Vec::with_capacity(samples));
    let warm_start = Instant::now();
    let (mut warmups, mut first, mut verified) = (0usize, None, 0usize);
    let mut finals = Vec::new();
    loop {
        let warming = warmups < WARMUPS || warm_start.elapsed() < WARMUP_TIME;
        let last = !warming && times.len() + 1 == samples;
        let start = Instant::now();
        while streams[0].in_flight() <= lag {
            submitted.push_back(Instant::now());
            for stream in &mut streams {
                stream.submit(planes[sent % planes.len()], options)?;
            }
            sent += 1;
        }
        let mut fresh = Vec::new();
        if reuse && reused.len() == copies {
            for (stream, out) in streams.iter_mut().zip(&mut reused) {
                pollster::block_on(stream.receive_into(out))?;
            }
        } else {
            for stream in &mut streams {
                fresh.push(pollster::block_on(stream.receive())?);
            }
        }
        let stop = start.elapsed();
        let latency = submitted.pop_front().expect("one submit per receive").elapsed();
        let results = if fresh.is_empty() { &reused } else { &fresh };
        black_box(results);
        let reference = &references[taken % planes.len()];
        taken += 1;
        if (verify && !warming) || last {
            if results.iter().any(|result| result != reference) {
                return Err("a pipelined result differs from slice_plane".into());
            }
            verified += results.len();
        }
        if last {
            finals = results.clone();
        }
        if reuse && reused.len() != copies {
            reused = fresh;
        }
        let elapsed = stop.as_secs_f64() * 1000.0;
        first.get_or_insert(elapsed);
        if warming {
            warmups += 1;
        } else {
            times.push(elapsed);
            latencies.push(latency.as_secs_f64() * 1000.0);
        }
        if last {
            break;
        }
    }
    // The slices still in flight are received and checked after the clock.
    while streams[0].in_flight() > 0 {
        for stream in &mut streams {
            let result = pollster::block_on(stream.receive())?;
            if result != references[taken % planes.len()] {
                return Err("a drained pipelined result differs from slice_plane".into());
            }
            verified += 1;
        }
        taken += 1;
    }
    Ok(StreamLane {
        first_ms: first.unwrap_or(0.0),
        times,
        latencies,
        finals,
        verified,
    })
}

const WARMUPS: usize = 20;
const WARMUP_TIME: std::time::Duration = std::time::Duration::from_millis(500);

fn distribution(samples: Vec<f64>) -> Value {
    let mut ordered = samples.clone();
    ordered.sort_by(f64::total_cmp);
    let quantile = |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    json!({"median_ms": quantile(0.5), "p95_ms": quantile(0.95), "p99_ms": if samples.len() >= 500 { Some(quantile(0.99)) } else { None },
        "tail_label": if samples.len() >= 500 { "p99" } else { "max" },
        "max_ms": ordered.last(), "samples_ms": samples})
}

// Fixed-width little-endian encoding of every SliceResult field, including
// the exact f64 position bits and all topology/provenance/diagnostics.
fn full_slice_hash(result: &SliceResult) -> String {
    fn length(hash: &mut Sha256, value: usize) {
        hash.update((value as u64).to_le_bytes());
    }
    fn indices(hash: &mut Sha256, values: &[u32]) {
        length(hash, values.len());
        for value in values { hash.update(value.to_le_bytes()); }
    }
    let mut hash = Sha256::new();
    hash.update(b"crater-plane-slice-v1\0");
    length(&mut hash, result.points.len());
    for point in &result.points {
        for value in point.position { hash.update(value.to_bits().to_le_bytes()); }
        match point.source {
            SlicePointSource::Vertex { vertex } => {
                hash.update([0]); hash.update(vertex.to_le_bytes());
            }
            SlicePointSource::Edge { vertices } => {
                hash.update([1]); indices(&mut hash, &vertices);
            }
        }
    }
    length(&mut hash, result.segments.len());
    for segment in &result.segments {
        indices(&mut hash, &segment.points);
        indices(&mut hash, &segment.source_triangles);
        hash.update([segment.kind as u8]);
    }
    length(&mut hash, result.polylines.len());
    for polyline in &result.polylines {
        indices(&mut hash, &polyline.points);
        indices(&mut hash, &polyline.segments);
        hash.update([u8::from(polyline.closed)]);
    }
    length(&mut hash, result.junctions.len());
    for junction in &result.junctions {
        hash.update(junction.point.to_le_bytes());
        indices(&mut hash, &junction.incident_segments);
    }
    length(&mut hash, result.tangents.len());
    for tangent in &result.tangents {
        hash.update(tangent.point.to_le_bytes());
        hash.update(tangent.source_triangle.to_le_bytes());
    }
    indices(&mut hash, &result.coplanar_triangles);
    length(&mut hash, result.on_contour_edges.len());
    for edge in &result.on_contour_edges {
        indices(&mut hash, &edge.vertices);
        indices(&mut hash, &edge.points);
        indices(&mut hash, &edge.source_triangles);
        indices(&mut hash, &edge.coplanar_triangles);
        hash.update([edge.kind as u8]);
    }
    for count in [result.diagnostics.positive_triangles, result.diagnostics.negative_triangles,
        result.diagnostics.crossing_triangles, result.diagnostics.coplanar_triangles,
        result.diagnostics.tangent_triangles] {
        length(&mut hash, count);
    }
    format!("{:x}", hash.finalize())
}

// Same geometry, deterministic random vertex keys and triangle order. This
// is an adversarial ordering screen, not the MeshLib reference fixture.
fn shuffled(mesh: &Mesh) -> Result<Mesh> {
    let mut seed = 0x13511ce_u64;
    let mut pick = |bound: usize| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 32) as usize % bound
    };
    let mut order: Vec<usize> = (0..mesh.vertex_count()).collect();
    for i in (1..order.len()).rev() {
        let other = pick(i + 1); order.swap(i, other);
    }
    let mut inverse = vec![0_u32; order.len()];
    let vertices = order.iter().enumerate().map(|(new, &old)| {
        inverse[old] = new as u32;
        mesh.vertices()[old]
    }).collect();
    let mut triangles: Vec<_> = mesh.triangles().iter()
        .map(|t| t.map(|v| inverse[v as usize])).collect();
    for i in (1..triangles.len()).rev() {
        let other = pick(i + 1); triangles.swap(i, other);
    }
    Ok(Mesh::new(vertices, triangles)?)
}

/// Pool threads: `CRATER_SCREEN_THREADS` (default 16; MeshLib's TBB arena
/// uses all 32 logical processors of the host).
fn screen_threads() -> usize {
    std::env::var("CRATER_SCREEN_THREADS").map_or(16, |value| value.parse().expect("thread count"))
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (scale, copies, samples, z) = match args.as_slice() {
        [scale, copies, samples] => (scale, copies, samples, 0.125),
        [scale, copies, samples, z] => (scale, copies, samples, z.parse()?),
        _ => return Err("usage: slice-gpu-screen SCALE COPIES SAMPLES [Z]".into()),
    };
    let (copies, samples): (usize, usize) = (copies.parse()?, samples.parse()?);
    let (segments, rings) = match scale.as_str() {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        _ => return Err("scale must be small|medium|huge|giant".into()),
    };
    let lanes: Vec<String> = std::env::var("SLICE_LANES")
        .unwrap_or_else(|_| "cpu-only,gpu-cpu,gpu-only".into())
        .split(',')
        .map(str::to_owned)
        .collect();
    rayon::ThreadPoolBuilder::new()
        .num_threads(screen_threads())
        .build_global()?;
    let original_mesh = primitives::deformed_sphere(1.0, segments, rings)?;
    let shuffle = std::env::var("SLICE_SHUFFLE").is_ok_and(|v| v == "1");
    let mesh = if shuffle { shuffled(&original_mesh)? } else { original_mesh };
    let plane = SlicePlane::from_point_normal([0.0, 0.0, z], [0.0, 0.0, 1.0])?;
    let options = SliceOptions::default();
    let device_start = Instant::now();
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let device_creation_ms = device_start.elapsed().as_secs_f64() * 1000.0;
    let prepare_start = Instant::now();
    let assets: Vec<_> = (0..copies)
        .map(|_| device.prepare_mesh(&mesh))
        .collect::<std::result::Result<_, _>>()?;
    let mut slicers: Vec<GpuPreparedPlaneSlicer> = assets
        .iter()
        .map(|asset| device.prepare_plane_slicer(asset))
        .collect::<std::result::Result<_, _>>()?;
    let prepare_ms = prepare_start.elapsed().as_secs_f64() * 1000.0;
    // SLICE_CULL=0: classify every block (A/B of the block culling).
    let cull = std::env::var("SLICE_CULL").map_or(true, |value| value != "0");
    // SLICE_AXIS_EXACT=0: the general certified bounds for axis-aligned
    // planes too (A/B of their exact thresholds).
    let axis_exact = std::env::var("SLICE_AXIS_EXACT").map_or(true, |value| value != "0");
    // SLICE_EMIT_HELPER=0: the whole emit of a single call on the calling
    // thread (A/B of the helper thread).
    let emit_helper = std::env::var("SLICE_EMIT_HELPER").map_or(true, |value| value != "0");
    // SLICE_HOST_TOPOLOGY=1: the GPU only classifies and compacts; the host
    // numbers the contour (A/B of the GPU topology passes).
    let host_topology = std::env::var("SLICE_HOST_TOPOLOGY").is_ok_and(|value| value == "1");
    for slicer in &mut slicers {
        slicer.set_block_cull(cull);
        slicer.set_exact_axis_classification(axis_exact);
        slicer.set_emit_helper(emit_helper);
        if host_topology {
            slicer.set_topology_min_active(usize::MAX);
        }
    }
    // Trace: blocks whose z range reaches the plane (the ones a box cull
    // keeps, up to the certification margin).
    let straddling = |ranges: Vec<(f32, f32)>| {
        ranges.iter().filter(|(low, high)| *low <= z as f32 && *high >= z as f32).count()
    };
    let positions = mesh.vertices();
    let z_range = |points: &mut dyn Iterator<Item = usize>| {
        points.fold((f32::MAX, f32::MIN), |(low, high), v| {
            (low.min(positions[v][2]), high.max(positions[v][2]))
        })
    };
    let triangle_blocks: Vec<_> = mesh
        .triangles()
        .chunks(1024)
        .map(|block| z_range(&mut block.iter().flatten().map(|&v| v as usize)))
        .collect();
    let vertex_blocks: Vec<_> = (0..mesh.vertex_count())
        .step_by(256)
        .map(|first| z_range(&mut (first..(first + 256).min(mesh.vertex_count()))))
        .collect();
    let block_trace = json!({
        "cull": cull,
        "triangle_blocks": triangle_blocks.len(),
        "straddling_triangle_blocks": straddling(triangle_blocks),
        "vertex_blocks": vertex_blocks.len(),
        "straddling_vertex_blocks": straddling(vertex_blocks),
    });
    let meshes: Vec<_> = (0..copies).map(|_| mesh.clone()).collect();
    // The CPU lane on prepared meshes (bounding hierarchy built once).
    let cpu_prepare_start = Instant::now();
    let mut prepared: Vec<PreparedPlaneSlicer> = meshes.iter().map(PreparedPlaneSlicer::new).collect();
    // SLICE_CPU_PARALLEL=0: the prepared CPU lane without helper threads (A/B).
    let cpu_parallel = std::env::var("SLICE_CPU_PARALLEL").map_or(true, |value| value != "0");
    for slicer in &mut prepared {
        slicer.set_parallel(cpu_parallel);
    }
    let cpu_prepare_ms = cpu_prepare_start.elapsed().as_secs_f64() * 1000.0;
    let reference = slice_plane(&mesh, plane, options)?;
    let reference_hash = full_slice_hash(&reference);
    // Changing planes: every lane's calls cycle through these levels.
    let levels: Vec<f64> = match std::env::var("SLICE_Z_CYCLE") {
        Ok(list) => list
            .split(',')
            .map(str::parse)
            .collect::<std::result::Result<_, _>>()?,
        Err(_) => vec![z],
    };
    let planes: Vec<SlicePlane> = levels
        .iter()
        .map(|&level| SlicePlane::from_point_normal([0.0, 0.0, level], [0.0, 0.0, 1.0]))
        .collect::<std::result::Result<_, _>>()?;
    let references: Vec<SliceResult> = planes
        .iter()
        .map(|&plane| slice_plane(&mesh, plane, options))
        .collect::<std::result::Result<_, _>>()?;
    let reference_hashes: Vec<String> = references.iter().map(full_slice_hash).collect();
    let mut active_triangles = 0;
    let mut rounds = Vec::new();
    if std::env::var("SLICE_PROBE").is_ok_and(|value| value == "1") {
        // Trace-only probe: per-slice GPU time of the classification passes
        // and of classification + topology, from the difference of two
        // single-submission repeat counts (best of 5 each).
        let slicer = &mut slicers[0];
        let asset = &assets[0];
        let mut probe = serde_json::Map::new();
        for topology in [false, true] {
            let mut time = |repeats| -> Result<f64> {
                let mut best = f64::MAX;
                for _ in 0..5 {
                    let elapsed = slicer.probe_pass_time(asset, plane, options, topology, repeats)?;
                    best = best.min(elapsed.as_secs_f64() * 1000.0);
                }
                Ok(best)
            };
            let (one, many) = (time(1)?, time(41)?);
            let name = if topology { "classify_topology_ms" } else { "classify_ms" };
            probe.insert(name.into(), json!((many - one) / 40.0));
            probe.insert(format!("{name}_single_submit"), json!(one));
        }
        println!("{}", json!({"scale": scale, "cull": cull, "block_trace": block_trace, "probe": probe}));
        return Ok(());
    }
    // A/B controls: both eager and deferred staging use the same header-only
    // completion contract. The legacy wait is a separate instrumentation
    // control, not the baseline for claiming deferred-copy savings.
    let resident_eager = std::env::var("SLICE_RESIDENT_EAGER").is_ok_and(|v| v == "1");
    let emit = std::env::var("SLICE_EMIT").unwrap_or_else(|_| "download".into());
    if !["download", "into", "stream", "stream-into"].contains(&emit.as_str()) {
        return Err("SLICE_EMIT must be download|into|stream|stream-into".into());
    }
    let stream_lag: usize = match std::env::var("SLICE_STREAM_LAG") {
        Ok(value) => value.parse()?,
        Err(_) => 1,
    };
    let verify_all = std::env::var("SLICE_VERIFY_ALL").is_ok_and(|v| v == "1");
    let legacy_wait = std::env::var("SLICE_LEGACY_WAIT").is_ok_and(|v| v == "1");
    let reversed: Vec<String> = lanes.iter().rev().cloned().collect();
    for (round, order) in [lanes.clone(), reversed].into_iter().enumerate() {
        for lane in &order {
            let gpu_cpu = matches!(lane.as_str(), "gpu-cpu" | "gpu-readback" | "gpu");
            let stats_before = slicers[0].stats();
            if gpu_cpu && emit.starts_with("stream") {
                let run = stream_lane(
                    &mut slicers,
                    &assets,
                    &planes,
                    &references,
                    options,
                    samples,
                    stream_lag,
                    emit == "stream-into",
                    verify_all,
                )?;
                if run.finals.len() != copies {
                    return Err(format!("{lane} returned no final results").into());
                }
                // The lane compared its final results with their plane's
                // reference; their bits must match one of the references.
                let mut output_hash = String::new();
                for result in &run.finals {
                    output_hash = full_slice_hash(result);
                    if !reference_hashes.contains(&output_hash) {
                        return Err(format!("{lane} result bits differ from slice_plane").into());
                    }
                }
                eprintln!("slice {scale} x{copies} round {round} {lane} ({emit}, lag {stream_lag}) done");
                let sustained = run.times.iter().sum::<f64>() / run.times.len().max(1) as f64;
                rounds.push(json!({"round": round, "lane": lane, "mode": format!("{emit}-lag{stream_lag}"),
                    "first_ms": run.first_ms, "sustained_ms": sustained,
                    "distribution": distribution(run.times), "latency": distribution(run.latencies),
                    "stats": stats_json(stats_before, slicers[0].stats()),
                    "verified_results": run.verified, "output_sha256": output_hash}));
                continue;
            }
            let mut reused: Vec<SliceResult> = Vec::new();
            let mut verified = 0usize;
            let mut times = Vec::with_capacity(samples);
            let warm_start = Instant::now();
            let mut warmups = 0usize;
            let mut first = None;
            let mut output_hash = String::new();
            let mut call = 0usize;
            loop {
                let warming = warmups < WARMUPS || warm_start.elapsed() < WARMUP_TIME;
                let last = !warming && times.len() + 1 == samples;
                let level = call % planes.len();
                call += 1;
                let (plane, reference, reference_hash) =
                    (planes[level], &references[level], &reference_hashes[level]);
                let start = Instant::now();
                let stop;
                let mut finals = Vec::new();
                match lane.as_str() {
                    "cpu-only" | "cpu" => {
                        let results: Vec<_> = meshes
                            .iter()
                            .map(|mesh| slice_plane(mesh, plane, options))
                            .collect::<std::result::Result<_, _>>()?;
                        stop = start.elapsed();
                        black_box(&results);
                        if last {
                            finals = results;
                        }
                    }
                    "cpu-prepared" => {
                        if emit == "into" && reused.len() == copies {
                            for (slicer, out) in prepared.iter_mut().zip(reused.iter_mut()) {
                                slicer.slice_into(plane, options, out)?;
                            }
                            stop = start.elapsed();
                            black_box(&reused);
                        } else {
                            let results: Vec<_> = prepared
                                .iter_mut()
                                .map(|slicer| slicer.slice(plane, options))
                                .collect::<std::result::Result<_, _>>()?;
                            stop = start.elapsed();
                            black_box(&results);
                            reused = results;
                        }
                        if verify_all && !warming {
                            if reused.iter().any(|result| result != reference) {
                                return Err(format!("{lane} result differs from slice_plane").into());
                            }
                            verified += reused.len();
                        }
                        if last {
                            finals = std::mem::take(&mut reused);
                        } else if emit != "into" {
                            reused = Vec::new();
                        }
                    }
                    "gpu-cpu" | "gpu-readback" | "gpu" => {
                        let mut outputs = Vec::with_capacity(copies);
                        for (slicer, asset) in slicers.iter_mut().zip(&assets) {
                            outputs.push(slicer.slice_resident(asset, plane, options)?);
                        }
                        if emit == "into" && reused.len() == copies {
                            pollster::block_on(GpuResidentPlaneSlice::download_all_into(
                                outputs,
                                &mut reused,
                            ))?;
                            stop = start.elapsed();
                            black_box(&reused);
                        } else {
                            let results =
                                pollster::block_on(GpuResidentPlaneSlice::download_all(outputs))?;
                            stop = start.elapsed();
                            black_box(&results);
                            reused = results;
                        }
                        if verify_all && !warming {
                            if reused.iter().any(|result| result != reference) {
                                return Err(format!("{lane} result differs from slice_plane").into());
                            }
                            verified += reused.len();
                        }
                        if last {
                            finals = std::mem::take(&mut reused);
                        } else if emit != "into" {
                            // The previous results are freed between calls, as before.
                            reused = Vec::new();
                        }
                    }
                    "gpu-only" | "gpu-resident" => {
                        let mut outputs = Vec::with_capacity(copies);
                        for (slicer, asset) in slicers.iter_mut().zip(&assets) {
                            outputs.push(if resident_eager || legacy_wait {
                                slicer.slice_resident(asset, plane, options)?
                            } else {
                                slicer.slice_resident_deferred(asset, plane, options)?
                            });
                        }
                        for output in outputs.iter_mut() {
                            let counts = if legacy_wait {
                                pollster::block_on(output.wait_retain())?
                            } else {
                                pollster::block_on(output.wait_resident())?
                            };
                            active_triangles = counts.active_triangles;
                        }
                        black_box(&outputs);
                        stop = start.elapsed();
                        if last {
                            for output in outputs {
                                finals.push(pollster::block_on(output.download())?);
                            }
                        }
                    }
                    other => return Err(format!("unknown lane {other}").into()),
                }
                let elapsed = stop.as_secs_f64() * 1000.0;
                first.get_or_insert(elapsed);
                if warming {
                    warmups += 1;
                } else {
                    times.push(elapsed);
                }
                if last {
                    if finals.len() != copies || finals.iter().any(|result| result != reference) {
                        return Err(format!("{lane} result differs from slice_plane").into());
                    }
                    for result in &finals {
                        output_hash = full_slice_hash(result);
                        if output_hash != *reference_hash {
                            return Err(format!("{lane} result bits differ from slice_plane").into());
                        }
                    }
                    break;
                }
            }
            eprintln!("slice {scale} x{copies} round {round} {lane} done");
            let sustained = times.iter().sum::<f64>() / times.len().max(1) as f64;
            rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                "mode": if gpu_cpu { emit.as_str() } else { "" }, "verified_results": verified,
                "stats": stats_json(stats_before, slicers[0].stats()),
                "sustained_ms": sustained, "distribution": distribution(times),
                "output_sha256": output_hash}));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "plane-slice",
            "scale": scale, "copies": copies, "z": z,
            "triangles": mesh.triangle_count(), "vertices": mesh.vertex_count(),
            "segments": reference.segments.len(), "polylines": reference.polylines.len(),
            "active_triangles": active_triangles, "prepare_ms": prepare_ms,
            "cpu_prepare_ms": cpu_prepare_ms,
            "device_creation_ms": device_creation_ms,
            "first_ms_scope": "first slice call after device creation and mesh/slicer preparation",
            "gpu_only_scope": "resident active-list/topology preparation; f64 contour positions and polylines require download",
            "shuffle": shuffle, "cpu_reference_sha256": reference_hash,
            "block_trace": block_trace,
            "resident_eager": resident_eager, "legacy_wait": legacy_wait,
            "emit": emit, "stream_lag": stream_lag, "verify_all": verify_all,
            "z_cycle": levels, "axis_exact": axis_exact, "emit_helper": emit_helper, "host_topology": host_topology, "cpu_parallel": cpu_parallel,
            "cycle_segments": references.iter().map(|result| result.segments.len()).collect::<Vec<_>>(),
            "cycle_sha256": reference_hashes,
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
