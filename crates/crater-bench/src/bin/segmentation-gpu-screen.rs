//! Development screen, not certified competitor-matrix evidence.
//!
//! `segmentation-gpu-screen SCALE COPIES SAMPLES MODE [CPU_SAMPLES]` with
//! SCALE = small | medium | huge | giant (deformed spheres, as the other
//! topology screens) and MODE = unseeded (default criteria: 35 degree
//! dihedral) | seeded (the same criteria, 16 evenly spaced seeds with four
//! labels). Lanes:
//!
//! - `cpu-only`: `segment_mesh` / `segment_mesh_from_seeds` per member, the
//!   complete result (faces, edges, boundaries, junctions, diagnostics) in
//!   host memory (no upload);
//! - `cpu-partition`: `PreparedMeshSegmentation::partition` /
//!   `partition_from_seeds` per member on edge incidence prepared once
//!   outside the clock: the region partition only, which is what the GPU
//!   lanes return;
//! - `cpu-partition-upload` (only with `SEGMENT_LANES`, unseeded): the
//!   `cpu-partition` call, then its labels and region count written into the
//!   member's resident GPU region buffer and fenced
//!   (`upload_cpu_regions`): a CPU path that ends where `gpu-only` ends;
//! - `cpu-reference` (only with `SEGMENT_LANES`): `segment_mesh_reference`,
//!   the frozen implementation the two lanes above must equal;
//! - `gpu-only` (GPU preview): every member's segmentation in one
//!   submission, regions resident; the clock stops at each member's
//!   region-count fence;
//! - `gpu-cpu` (GPU->CPU): `segment_download_group`, every member's regions
//!   (and seed labels when seeded) decoded into host memory inside the clock;
//! - `gpu-cpu-stream`: SAMPLES back-to-back GPU->CPU calls with two prepared
//!   sets, call N + 1 submitted before call N is downloaded, each set
//!   decoding into reused host partitions (`download_group_into`); the
//!   samples are the intervals between completions and `sustained_ms` is the
//!   total over the call count.
//!
//! `SEGMENT_LANES=gpu-cpu,gpu-cpu-stream` runs a subset of the lanes.
//!
//! `SEGMENT_PROFILE=1` prints, instead of the lanes and without a GPU
//! device, the median wall time of every phase of the complete CPU
//! segmentation over SAMPLES calls of one member: for the frozen reference
//! implementation and for the current one, plus the prepared partition.
//!
//! Warmup of at least 2 calls, up to 20 calls or 500 ms, two lane orders;
//! the last call of each lane must equal the CPU partition exactly (outside
//! the clock). `SEGMENT_DUMP=path` writes the mesh as an SGP1 file for the
//! MeshLib screen.
use std::{error::Error, hint::black_box, time::Instant};

use crater::gpu_asset::{GpuMeshAsset, GpuMeshDevice};
use crater::gpu_segmentation::{
    GpuPreparedSegmentation, GpuResidentSegmentation, GpuSegmentationPartition,
};
use crater::segmentation::{
    FaceSegmentationSignals, MeshSegmentation, PreparedMeshSegmentation, SegmentationOptions,
    SegmentationPartition, SegmentationSeed, segment_mesh, segment_mesh_from_seeds,
    segment_mesh_phase_times, segment_mesh_reference,
};
use crater::{Mesh, primitives};
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const WARMUPS: usize = 20;
const WARMUP_TIME: std::time::Duration = std::time::Duration::from_millis(500);

fn distribution(samples: Vec<f64>) -> Value {
    let mut ordered = samples.clone();
    ordered.sort_by(f64::total_cmp);
    let quantile = |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    json!({"median_ms": quantile(0.5), "p95_ms": quantile(0.95), "p99_ms": quantile(0.99),
        "samples": ordered.len()})
}

fn write_sgp1(path: &str, mesh: &Mesh) -> Result<()> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"SGP1");
    bytes.extend_from_slice(&1u32.to_le_bytes());
    bytes.extend_from_slice(&(mesh.vertex_count() as u32).to_le_bytes());
    bytes.extend_from_slice(&(mesh.triangle_count() as u32).to_le_bytes());
    for vertex in mesh.vertices() {
        for value in vertex {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    for triangle in mesh.triangles() {
        for index in triangle {
            bytes.extend_from_slice(&index.to_le_bytes());
        }
    }
    bytes.extend_from_slice(b"END1");
    std::fs::write(path, bytes)?;
    Ok(())
}

fn emit<'a>(
    slot: &'a mut [GpuPreparedSegmentation],
    assets: &'a [GpuMeshAsset],
    signals: FaceSegmentationSignals<'a>,
    seeds: &[SegmentationSeed],
    options: SegmentationOptions,
) -> Result<Vec<GpuResidentSegmentation<'a>>> {
    Ok(GpuPreparedSegmentation::segment_emit_group(
        slot.iter_mut().zip(assets.iter()),
        signals,
        seeds,
        options,
    )?)
}

/// `calls` pipelined GPU->CPU calls alternating two prepared sets, each
/// decoding into its own reused host partitions: the completion times (ms
/// from the start) and the last call's partitions.
fn stream(
    slot_a: &mut [GpuPreparedSegmentation],
    slot_b: &mut [GpuPreparedSegmentation],
    assets: &[GpuMeshAsset],
    signals: FaceSegmentationSignals<'_>,
    seeds: &[SegmentationSeed],
    options: SegmentationOptions,
    calls: usize,
) -> Result<(Vec<f64>, Vec<GpuSegmentationPartition>)> {
    let mut parts_a = vec![GpuSegmentationPartition::default(); assets.len()];
    let mut parts_b = parts_a.clone();
    let start = Instant::now();
    let mut completions = Vec::with_capacity(calls);
    let mut last_b;
    let mut done = 0;
    let mut pending_a = Some(emit(slot_a, assets, signals, seeds, options)?);
    loop {
        let pending_b = if done + 1 < calls {
            Some(emit(slot_b, assets, signals, seeds, options)?)
        } else {
            None
        };
        let outputs = pending_a.take().expect("pending call");
        pollster::block_on(GpuResidentSegmentation::download_group_into(outputs, &mut parts_a))?;
        black_box(&parts_a);
        last_b = false;
        done += 1;
        completions.push(start.elapsed().as_secs_f64() * 1000.0);
        let Some(outputs) = pending_b else { break };
        pending_a = if done + 1 < calls {
            Some(emit(slot_a, assets, signals, seeds, options)?)
        } else {
            None
        };
        pollster::block_on(GpuResidentSegmentation::download_group_into(outputs, &mut parts_b))?;
        black_box(&parts_b);
        last_b = true;
        done += 1;
        completions.push(start.elapsed().as_secs_f64() * 1000.0);
        if pending_a.is_none() {
            break;
        }
    }
    Ok((completions, if last_b { parts_b } else { parts_a }))
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (scale, copies, samples, mode, cpu_samples) = match args.as_slice() {
        [scale, copies, samples, mode] => (scale, copies, samples, mode, None),
        [scale, copies, samples, mode, cpu] => (scale, copies, samples, mode, Some(cpu)),
        _ => {
            return Err(
                "usage: segmentation-gpu-screen SCALE COPIES SAMPLES MODE [CPU_SAMPLES]".into(),
            );
        }
    };
    let (copies, samples): (usize, usize) = (copies.parse()?, samples.parse()?);
    let cpu_samples: usize = match cpu_samples {
        Some(value) => value.parse()?,
        None => samples,
    };
    let (segments, rings) = match scale.as_str() {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        // SEGMENTSxRINGS, for crossover screens.
        other => match other.split_once('x').map(|(a, b)| (a.parse::<u32>(), b.parse::<u32>())) {
            Some((Ok(segments), Ok(rings))) => (segments, rings),
            _ => return Err("scale must be small|medium|huge|giant|SEGMENTSxRINGS".into()),
        },
    };
    // 16 threads unless RAYON_NUM_THREADS sets the count (thread probes).
    let threads = std::env::var("RAYON_NUM_THREADS").ok().and_then(|value| value.parse().ok()).unwrap_or(16);
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()?;
    let mesh = primitives::deformed_sphere(1.0, segments, rings)?;
    if let Ok(path) = std::env::var("SEGMENT_DUMP") {
        write_sgp1(&path, &mesh)?;
    }
    let n = mesh.triangle_count() as u32;
    let seeds: Vec<SegmentationSeed> = match mode.as_str() {
        "unseeded" => Vec::new(),
        "seeded" => (0..16)
            .map(|i| SegmentationSeed {
                source_triangle: (i * (n / 16) + n / 32).min(n - 1),
                label: i % 4,
            })
            .collect(),
        _ => return Err("mode must be unseeded|seeded".into()),
    };
    let options = SegmentationOptions::default();
    let signals = FaceSegmentationSignals::default();
    let cpu = |mesh: &Mesh| -> Result<MeshSegmentation> {
        Ok(if seeds.is_empty() {
            segment_mesh(mesh, signals, options)?
        } else {
            segment_mesh_from_seeds(mesh, signals, &seeds, options)?
        })
    };
    if std::env::var("SEGMENT_PROFILE").is_ok_and(|value| value == "1") {
        let median = |mut values: Vec<f64>| {
            values.sort_by(f64::total_cmp);
            values[values.len() / 2]
        };
        let mut report = serde_json::Map::new();
        for (name, reference) in [("reference", true), ("current", false)] {
            let mut runs: Vec<Vec<(&'static str, f64)>> = Vec::new();
            for call in 0..samples + 3 {
                let phases = segment_mesh_phase_times(&mesh, signals, &seeds, options, reference)?;
                if call >= 3 {
                    runs.push(phases);
                }
            }
            let mut phases = Vec::new();
            let mut total = 0.0;
            for index in 0..runs[0].len() {
                let value = median(runs.iter().map(|run| run[index].1).collect());
                total += value;
                phases.push(json!({"phase": runs[0][index].0, "median_ms": value}));
            }
            let whole = median(runs.iter().map(|run| run.iter().map(|p| p.1).sum::<f64>()).collect());
            report.insert(name.into(), json!({"phases": phases, "sum_of_phase_medians_ms": total,
                "median_total_ms": whole}));
        }
        let prepare_start = Instant::now();
        let prepared = PreparedMeshSegmentation::new(&mesh, options.limits)?;
        let prepare_ms = prepare_start.elapsed().as_secs_f64() * 1000.0;
        let mut times = Vec::new();
        for call in 0..samples + 3 {
            let start = Instant::now();
            let partition = if seeds.is_empty() {
                prepared.partition(signals, options)?
            } else {
                prepared.partition_from_seeds(signals, &seeds, options)?
            };
            let elapsed = start.elapsed().as_secs_f64() * 1000.0;
            black_box(&partition);
            if call >= 3 {
                times.push(elapsed);
            }
        }
        let mut runs: Vec<Vec<(&'static str, f64)>> = Vec::new();
        for call in 0..samples + 3 {
            let phases = prepared.partition_phase_times(signals, &seeds, options)?;
            if call >= 3 {
                runs.push(phases);
            }
        }
        let phases: Vec<_> = (0..runs[0].len())
            .map(|index| json!({"phase": runs[0][index].0,
                "median_ms": median(runs.iter().map(|run| run[index].1).collect())}))
            .collect();
        report.insert("prepared_partition".into(), json!({"prepare_ms": prepare_ms,
            "median_ms": median(times), "phases": phases}));
        println!("{}", serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "segmentation-cpu-phase-profile",
            "scale": scale, "mode": mode, "triangles": mesh.triangle_count(),
            "samples": samples, "threads": rayon::current_num_threads(), "profile": report,
        }))?);
        return Ok(());
    }
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let assets: Vec<_> = (0..copies)
        .map(|_| device.prepare_mesh(&mesh))
        .collect::<std::result::Result<_, _>>()?;
    let prepare = || -> Result<Vec<GpuPreparedSegmentation>> {
        Ok(assets
            .iter()
            .map(|asset| device.prepare_segmentation(asset))
            .collect::<std::result::Result<_, _>>()?)
    };
    let (mut prepared, mut second) = (prepare()?, prepare()?);
    // The gpu-cpu strategy: the CPU partition below the host-route cutoff.
    let gpu_cpu_route = if prepared.iter().all(GpuPreparedSegmentation::host_emit_route) { "cpu" } else { "gpu" };
    let meshes: Vec<_> = (0..copies).map(|_| mesh.clone()).collect();
    let reference = cpu(&mesh)?;
    let seeded = !seeds.is_empty();
    let expected = GpuSegmentationPartition::from_segmentation(&reference, seeded);
    // The complete result must equal the frozen implementation, field for field.
    if reference != segment_mesh_reference(&mesh, signals, &seeds, options)? {
        return Err("segment_mesh differs from the frozen reference implementation".into());
    }
    let cpu_prepared: Vec<PreparedMeshSegmentation> = meshes
        .iter()
        .map(|mesh| PreparedMeshSegmentation::new(mesh, options.limits))
        .collect::<std::result::Result<_, _>>()?;
    let same_partition = |cpu: &SegmentationPartition| {
        cpu.face_regions == expected.face_regions
            && cpu.seed_label_indices == expected.seed_label_indices
            && cpu.seed_label_values == expected.seed_label_values
            && cpu.region_count == expected.region_count
    };
    let lanes = [
        "cpu-only",
        "cpu-reference",
        "cpu-partition",
        "cpu-partition-upload",
        "gpu-only",
        "gpu-cpu",
        "gpu-cpu-stream",
    ];
    // `SEGMENT_LANES=a,b` runs a subset (e.g. to re-measure one lane).
    let selected_env = std::env::var("SEGMENT_LANES").unwrap_or_default();
    let selected: Vec<&str> = if selected_env.is_empty() {
        lanes
            .into_iter()
            .filter(|&lane| lane != "cpu-reference" && lane != "cpu-partition-upload")
            .collect()
    } else {
        selected_env.split(',').collect()
    };
    let mut reversed = lanes;
    reversed.reverse();
    let mut rounds = Vec::new();
    for (round, order) in [lanes, reversed].into_iter().enumerate() {
        for lane in order {
            if !selected.iter().any(|&chosen| chosen == lane) {
                continue;
            }
            if lane == "gpu-cpu-stream" {
                // Warm both sets, then one timed stream.
                stream(&mut prepared, &mut second, &assets, signals, &seeds, options, 4)?;
                let calls = samples.max(2);
                let (completions, finals) =
                    stream(&mut prepared, &mut second, &assets, signals, &seeds, options, calls)?;
                for partition in &finals {
                    if partition != &expected {
                        return Err(format!("{lane} partition differs from the CPU").into());
                    }
                }
                let total = *completions.last().expect("calls");
                let intervals: Vec<f64> = completions
                    .iter()
                    .scan(0.0, |last, &t| {
                        let interval = t - *last;
                        *last = t;
                        Some(interval)
                    })
                    .collect();
                eprintln!("segmentation {scale} x{copies} {mode} round {round} {lane} done");
                rounds.push(json!({"round": round, "lane": lane, "first_ms": intervals[0],
                    "sustained_ms": total / calls as f64, "calls": calls,
                    "distribution": distribution(intervals)}));
                continue;
            }
            let lane_samples = if lane == "cpu-only" || lane == "cpu-reference" {
                cpu_samples
            } else {
                samples
            };
            let mut times = Vec::with_capacity(lane_samples);
            let warm_start = Instant::now();
            let mut warmups = 0usize;
            let mut first = None;
            loop {
                let warming = warmups < 2
                    || (warmups < WARMUPS && warm_start.elapsed() < WARMUP_TIME);
                let last = !warming && times.len() + 1 == lane_samples;
                let start = Instant::now();
                let mut finals = Vec::new();
                let elapsed;
                match lane {
                    "cpu-only" => {
                        let results: Vec<_> = meshes.iter().map(cpu).collect::<Result<_>>()?;
                        elapsed = start.elapsed();
                        black_box(&results);
                        if last {
                            for result in &results {
                                finals.push(GpuSegmentationPartition::from_segmentation(
                                    result, seeded,
                                ));
                            }
                        }
                    }
                    "cpu-reference" => {
                        let results: Vec<_> = meshes
                            .iter()
                            .map(|mesh| segment_mesh_reference(mesh, signals, &seeds, options))
                            .collect::<std::result::Result<_, _>>()?;
                        elapsed = start.elapsed();
                        black_box(&results);
                        if last {
                            for result in &results {
                                finals.push(GpuSegmentationPartition::from_segmentation(
                                    result, seeded,
                                ));
                            }
                        }
                    }
                    "cpu-partition" => {
                        let results: Vec<SegmentationPartition> = cpu_prepared
                            .iter()
                            .map(|prepared| {
                                if seeded {
                                    prepared.partition_from_seeds(signals, &seeds, options)
                                } else {
                                    prepared.partition(signals, options)
                                }
                            })
                            .collect::<std::result::Result<_, _>>()?;
                        elapsed = start.elapsed();
                        black_box(&results);
                        if last && !results.iter().all(same_partition) {
                            return Err(format!("{lane} partition differs from the CPU").into());
                        }
                    }
                    "cpu-partition-upload" => {
                        if seeded {
                            return Err("cpu-partition-upload is unseeded only".into());
                        }
                        let mut results = Vec::with_capacity(cpu_prepared.len());
                        for (cpu_member, gpu_member) in cpu_prepared.iter().zip(prepared.iter_mut()) {
                            let partition = cpu_member.partition(signals, options)?;
                            let count = pollster::block_on(gpu_member.upload_cpu_regions(
                                &partition.face_regions,
                                partition.region_count as u32,
                            ))?;
                            if count as usize != partition.region_count {
                                return Err("uploaded region count differs".into());
                            }
                            results.push(partition);
                        }
                        elapsed = start.elapsed();
                        black_box(&results);
                        if last && !results.iter().all(same_partition) {
                            return Err(format!("{lane} partition differs from the CPU").into());
                        }
                    }
                    "gpu-only" => {
                        let mut outputs = GpuPreparedSegmentation::segment_resident_group(
                            prepared.iter_mut().zip(assets.iter()),
                            signals,
                            &seeds,
                            options,
                        )?;
                        for output in outputs.iter_mut() {
                            pollster::block_on(output.wait_retain())?;
                        }
                        elapsed = start.elapsed();
                        black_box(&outputs);
                        if last {
                            for output in outputs {
                                finals.push(pollster::block_on(output.download())?);
                            }
                        }
                    }
                    _ => {
                        let partitions =
                            pollster::block_on(GpuPreparedSegmentation::segment_download_group(
                                prepared.iter_mut().zip(assets.iter()),
                                signals,
                                &seeds,
                                options,
                            ))?;
                        elapsed = start.elapsed();
                        black_box(&partitions);
                        if last {
                            finals = partitions;
                        }
                    }
                }
                let elapsed = elapsed.as_secs_f64() * 1000.0;
                first.get_or_insert(elapsed);
                if warming {
                    warmups += 1;
                } else {
                    times.push(elapsed);
                }
                if last {
                    for partition in &finals {
                        if partition != &expected {
                            return Err(format!("{lane} partition differs from the CPU").into());
                        }
                    }
                    break;
                }
            }
            eprintln!("segmentation {scale} x{copies} {mode} round {round} {lane} done");
            rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                "warmups": warmups, "distribution": distribution(times)}));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "segmentation",
            "scale": scale, "copies": copies, "mode": mode,
            "triangles": mesh.triangle_count(), "regions": reference.diagnostics.region_count,
            "assigned": reference.diagnostics.assigned_triangles,
            "threads": rayon::current_num_threads(),
            "gpu_cpu_route": gpu_cpu_route,
            "partition_hash": format!("{:016x}", {
                // FNV-1a over the expected partition (regions, seed labels).
                let mut hash = 0xcbf2_9ce4_8422_2325_u64;
                for value in expected.face_regions.iter().chain(&expected.seed_label_indices)
                    .chain(&expected.seed_label_values).copied().chain([expected.region_count as u32])
                {
                    for byte in value.to_le_bytes() {
                        hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
                    }
                }
                hash
            }),
            "samples": samples, "cpu_samples": cpu_samples, "rounds": rounds,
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
