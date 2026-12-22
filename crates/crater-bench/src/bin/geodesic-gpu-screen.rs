//! Development screen, not certified competitor-matrix evidence.
//!
//! `geodesic-gpu-screen SCALE COPIES SAMPLES SOURCES LANES [EXPORT.sfp]` with
//! SCALE = small | medium | huge | giant (deformed spheres as in the other
//! GPU screens), SOURCES seed vertices spread over the index range and LANES
//! a comma list of:
//!
//! - `cpu-only` (alias `cpu`): `SurfaceGeodesic::distances` per member
//!   (host field);
//! - `cpu-upload`: the same plus upload into the resident buffers, then wait;
//! - `gpu-only` (alias `gpu`): every copy's field in one submission, until
//!   the exact resident fields are complete (a 16-byte status);
//! - `gpu-vertex-download`: `gpu` plus download of the vertex distances;
//! - `gpu-download`: `gpu`, then `download_members` of the whole field
//!   (distance, nearest source and predecessor per node; a second round
//!   trip);
//! - `gpu-cpu` (lane `gpu-emit`): `distances_to_host_members`, the field
//!   emitted into host memory with the copy in the compute submission (one
//!   round trip, one mapping for the field and the status); calls back to
//!   back (not pipelined: the next call starts after the decode);
//! - `gpu-cpu-stream` (lane `gpu-cpu`, pipelined): `submit_to_host_members`
//!   / `receive_to_host` with `GEODESIC_STREAM_DEPTH` (default 2) calls in
//!   flight; every iteration submits one call and emits the oldest call's
//!   whole field into host memory, so each sample is the sustained time per
//!   emitted call (call N's readback and decode overlap call N + 1's
//!   rounds). Its one-hit is the first call's own latency (submit to emit).
//!
//! Every distribution also reports the mean, the sustained per-call time of
//! the back-to-back samples.
//!
//! The COPIES graphs are members of one prepared object (not timed), relaxed
//! together. Warmup of at least two calls and 500 ms (at most 20 calls), two lane orders. Each GPU lane's last
//! call must equal the CPU field bit for bit (checked after timing). EXPORT
//! writes the mesh as SFP1 for the MeshLib field bench.
use std::{error::Error, hint::black_box, io::Write, time::Instant};

use crater::geodesic::{GeodesicField, GeodesicOptions, SurfaceGeodesic};
use crater::gpu_asset::GpuMeshDevice;
use crater::gpu_geodesic::GpuPreparedGeodesic;
use crater::primitives;
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const MAX_WARMUPS: usize = 20;
/// Calls in flight in the `gpu-cpu-stream` lane (`GEODESIC_STREAM_DEPTH`).
const STREAM_DEPTH: usize = 2;
const WARMUP_TIME: std::time::Duration = std::time::Duration::from_millis(500);

fn distribution(samples: Vec<f64>) -> Value {
    let mut ordered = samples.clone();
    ordered.sort_by(f64::total_cmp);
    let quantile = |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    let mean = ordered.iter().sum::<f64>() / ordered.len() as f64;
    json!({"median_ms": quantile(0.5), "p95_ms": quantile(0.95), "p99_ms": quantile(0.99),
        "mean_ms": mean})
}

fn same(gpu: &GeodesicField, cpu: &GeodesicField) -> bool {
    gpu.node_distances()
        .iter()
        .zip(cpu.node_distances())
        .all(|(a, b)| a.to_bits() == b.to_bits())
        && gpu.node_sources() == cpu.node_sources()
        && gpu.node_predecessors() == cpu.node_predecessors()
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() < 5 {
        return Err(
            "usage: geodesic-gpu-screen SCALE COPIES SAMPLES SOURCES LANES [EXPORT.sfp]".into(),
        );
    }
    let (scale, lanes) = (&args[0], &args[4]);
    let copies: usize = args[1].parse()?;
    let samples: usize = args[2].parse()?;
    let source_count: usize = args[3].parse()?;
    let (segments, rings) = match scale.as_str() {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        _ => return Err("scale must be small|medium|huge|giant".into()),
    };
    let lanes: Vec<&str> = lanes
        .split(',')
        .map(|lane| match lane {
            "cpu-only" => "cpu",
            "gpu-only" => "gpu",
            "gpu-cpu" => "gpu-emit",
            other => other,
        })
        .collect();
    let depth = std::env::var("GEODESIC_STREAM_DEPTH")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(STREAM_DEPTH)
        .max(1);
    rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build_global()?;
    let mesh = primitives::deformed_sphere(1.0, segments, rings)?;
    let n = mesh.vertex_count();
    let sources: Vec<u32> = (0..source_count)
        .map(|i| ((i * n) / source_count + i * 7) as u32 % n as u32)
        .collect();
    if let Some(path) = args.get(5) {
        let mut file = std::fs::File::create(path)?;
        file.write_all(b"SFP1")?;
        for word in [n as u32, mesh.triangle_count() as u32, 0, 0] {
            file.write_all(&word.to_le_bytes())?;
        }
        for vertex in mesh.vertices() {
            for value in vertex {
                file.write_all(&value.to_le_bytes())?;
            }
        }
        for triangle in mesh.triangles() {
            for index in triangle {
                file.write_all(&index.to_le_bytes())?;
            }
        }
    }
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let graphs: Vec<SurfaceGeodesic> = (0..copies)
        .map(|_| SurfaceGeodesic::new(&mesh, GeodesicOptions::default()))
        .collect::<std::result::Result<_, _>>()?;
    let graph_refs: Vec<&SurfaceGeodesic> = graphs.iter().collect();
    // Every copy is a member of one prepared object, relaxed together.
    let mut prepared: GpuPreparedGeodesic = device.prepare_geodesic_group(&graph_refs)?;
    let reference = graphs[0].distances(&sources)?;
    let mut rounds = Vec::new();
    let mut stats_seen = None;
    let reversed: Vec<&str> = lanes.iter().rev().copied().collect();
    for (round, order) in [lanes.clone(), reversed].into_iter().enumerate() {
        for lane in order {
            let mut times = Vec::with_capacity(samples);
            let mut encode_times = Vec::with_capacity(samples);
            let warm_start = Instant::now();
            let mut warmups = 0usize;
            let mut first = None;
            loop {
                let warming = warmups < 2
                    || (warmups < MAX_WARMUPS && warm_start.elapsed() < WARMUP_TIME);
                let last = !warming && times.len() + 1 == samples;
                let start = Instant::now();
                let stop;
                let mut finals: Vec<GeodesicField> = Vec::new();
                match lane {
                    "cpu" => {
                        let fields: Vec<_> = graphs
                            .iter()
                            .map(|graph| graph.distances(&sources))
                            .collect::<std::result::Result<_, _>>()?;
                        black_box(&fields);
                        stop = Some(start.elapsed());
                    }
                    "cpu-upload" => {
                        let fields: Vec<_> = graphs
                            .iter()
                            .map(|graph| graph.distances(&sources))
                            .collect::<std::result::Result<_, _>>()?;
                        let mut output = prepared.upload_cpu_fields_resident(&fields)?;
                        pollster::block_on(output.wait())?;
                        black_box(&output);
                        stop = Some(start.elapsed());
                    }
                    "gpu" | "gpu-vertex-download" | "gpu-download" => {
                        let mut output = prepared.distances_resident(&sources)?;
                        if !warming {
                            encode_times.push(start.elapsed().as_secs_f64() * 1000.0);
                        }
                        stats_seen = Some(pollster::block_on(output.wait())?);
                        if lane == "gpu" {
                            stop = Some(start.elapsed());
                            if last {
                                finals = pollster::block_on(output.download_members())?;
                            }
                        } else if lane == "gpu-vertex-download" {
                            let distances =
                                pollster::block_on(output.download_vertex_distances())?;
                            black_box(&distances);
                            stop = Some(start.elapsed());
                            if last
                                && distances.iter().any(|values| {
                                    values.iter().zip(reference.vertex_distances()).any(
                                        |(a, b)| a.to_bits() != b.to_bits(),
                                    )
                                })
                            {
                                return Err("vertex distances differ from the CPU".into());
                            }
                        } else {
                            finals = pollster::block_on(output.download_members())?;
                            black_box(&finals);
                            stop = Some(start.elapsed());
                            if !last {
                                finals.clear();
                            }
                        }
                    }
                    "gpu-emit" => {
                        let sets = vec![&sources[..]; copies];
                        let fields = pollster::block_on(prepared.distances_to_host_members(&sets))?;
                        black_box(&fields);
                        stop = Some(start.elapsed());
                        if last {
                            finals = fields;
                        }
                    }
                    "gpu-cpu-stream" => {
                        // Submit this call, emit the oldest one in flight (the
                        // very first call waits for itself: the one-hit latency).
                        let sets = vec![&sources[..]; copies];
                        prepared.submit_to_host_members(&sets)?;
                        let mut fields = None;
                        if prepared.host_calls_in_flight() >= depth || first.is_none() {
                            fields = pollster::block_on(prepared.receive_to_host())?;
                        }
                        black_box(&fields);
                        stop = Some(start.elapsed());
                        if last {
                            // Drain; every drained call is checked.
                            finals = fields.unwrap_or_default();
                            while let Some(drained) =
                                pollster::block_on(prepared.receive_to_host())?
                            {
                                finals.extend(drained);
                            }
                        }
                    }
                    _ => return Err(format!("unknown lane {lane}").into()),
                }
                let elapsed = stop.unwrap_or_else(|| start.elapsed()).as_secs_f64() * 1000.0;
                first.get_or_insert(elapsed);
                if warming {
                    warmups += 1;
                } else {
                    times.push(elapsed);
                }
                if last {
                    for field in &finals {
                        if !same(field, &reference) {
                            return Err("GPU field differs from the CPU".into());
                        }
                    }
                    break;
                }
            }
            eprintln!("geodesic {scale} x{copies} round {round} {lane} done");
            let label = match lane {
                "cpu" => "cpu-only",
                "gpu" => "gpu-only",
                "gpu-emit" => "gpu-cpu",
                other => other,
            };
            rounds.push(json!({"round": round, "lane": lane, "label": label, "first_ms": first,
                "warmups": warmups, "distribution": distribution(times),
                "submit_distribution": (!encode_times.is_empty()).then(|| distribution(encode_times))}));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "geodesic-distances",
            "scale": scale, "copies": copies, "vertices": n,
            "triangles": mesh.triangle_count(), "sources": sources,
            "gpu_stats": stats_seen.map(|s| json!({"iterations": s.iterations,
                "submissions": s.submissions, "relaxed_blocks": s.relaxed_blocks,
                "cpu_finish": s.cpu_finish})),
            "samples": samples, "stream_depth": depth, "rounds": rounds,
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
