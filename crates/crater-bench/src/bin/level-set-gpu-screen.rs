//! Development screen, not certified competitor-matrix evidence.
//!
//! `level-set-gpu-screen SCALE COPIES SAMPLES` with SCALE = small (33³
//! samples) | medium (65³) | huge (129³) | giant (256³, the default
//! `LevelSetLimits` maximum). Each member is an offset-sphere field over
//! [-1,1]³ (the LEVEL_SET_DENSE_PREFLIGHT sphere, its center shifted per
//! member), rounded to f32 so every library meshes identical samples.
//!
//! - `cpu-only`: `PreparedLevelSet::extract` per member (result on the CPU);
//! - `gpu-only`: every member in one submission, waiting for the counts
//!   (mesh resident on the GPU);
//! - `gpu-cpu`: `GpuPreparedLevelSet::extract_download_group`, ending with
//!   every `LevelSetMesh` (mesh and topology report) on the CPU: the
//!   resident extraction plus `download_all`, or, for fields up to
//!   `LEVEL_SET_HOST_ROUTE_CELLS_PER_THREAD` cells per CPU thread, the CPU
//!   extraction (the
//!   output's `gpu_cpu_route` names the strategy; set
//!   `CRATER_LEVEL_SET_HOST_EMIT_MAX_CELLS=0` to force the GPU one).
//!
//! Warmup of at least 3 calls and 500 ms, two lane orders; the CPU lane
//! takes at most ~8 s of samples. The last call of each GPU lane must equal
//! the CPU result exactly.
//!
//! `level-set-gpu-screen profile SCALE COPIES SAMPLES` times only the two
//! GPU lanes, alternating (same-lock A/B comparisons of builds).
//!
//! `level-set-gpu-screen cpuprofile SCALE SAMPLES` prints, without a GPU
//! device, the median wall time of every phase of the CPU extraction of
//! member 0: the frozen reference (`extract_reference`) and the current one.
//!
//! `LEVEL_SET_LANES=cpu-only,...` runs a subset of the lanes. Every run
//! checks that `extract` equals `extract_reference` on every member.
//!
//! `level-set-gpu-screen export SCALE COPIES DIR` writes the members as
//! little-endian f32 volumes for `meshlib_level_set_bench`.
use std::{error::Error, hint::black_box, time::Duration, time::Instant};

use crater::gpu_asset::GpuMeshDevice;
use crater::gpu_level_set::{GpuPreparedLevelSet, GpuResidentLevelSet};
use crater::level_set::{LevelSetGrid, LevelSetMesh, LevelSetOptions, PreparedLevelSet};
use crater::{Bounds, Vec3};
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const WARMUPS: usize = 3;
const WARMUP_TIME: Duration = Duration::from_millis(500);
const CPU_BUDGET: Duration = Duration::from_secs(8);

fn distribution(samples: &[f64]) -> Value {
    let mut ordered = samples.to_vec();
    ordered.sort_by(f64::total_cmp);
    let quantile = |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    json!({"samples": ordered.len(), "median_ms": quantile(0.5), "p95_ms": quantile(0.95),
        "p99_ms": quantile(0.99)})
}

fn dimension(scale: &str) -> Result<u32> {
    Ok(match scale {
        "small" => 33,
        "medium" => 65,
        "huge" => 129,
        "giant" => 256,
        _ => return Err("scale must be small|medium|huge|giant".into()),
    })
}

fn field_values(dimension: u32, member: usize) -> Result<(LevelSetGrid, Vec<f32>)> {
    let grid = LevelSetGrid::from_dimensions(
        Bounds::new(Vec3::splat(-1.0), Vec3::splat(1.0)),
        [dimension; 3],
    )?;
    let shift = member as f64 / 64.0;
    let center = [1.0 / 16.0 + shift, -1.0 / 32.0, 3.0 / 64.0 - shift];
    let samples = (0..grid.sample_count())
        .map(|index| {
            let p = grid.sample_position(index).expect("index in range");
            let d = [p[0] - center[0], p[1] - center[1], p[2] - center[2]];
            (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] - 25.0 / 64.0) as f32
        })
        .collect();
    Ok((grid, samples))
}

fn same(cpu: &LevelSetMesh, gpu: &LevelSetMesh) -> bool {
    let bits = |mesh: &LevelSetMesh| -> Vec<[u32; 3]> {
        mesh.mesh.vertices().iter().map(|v| v.map(f32::to_bits)).collect()
    };
    bits(cpu) == bits(gpu)
        && cpu.mesh.triangles() == gpu.mesh.triangles()
        && cpu.topology == gpu.topology
        && cpu.topology.signed_volume.to_bits() == gpu.topology.signed_volume.to_bits()
        && cpu.metrics.counts == gpu.metrics.counts
}

fn export(scale: &str, copies: usize, directory: &str) -> Result<()> {
    let dimension = dimension(scale)?;
    std::fs::create_dir_all(directory)?;
    for member in 0..copies {
        let (_, samples) = field_values(dimension, member)?;
        let path = format!("{directory}/{scale}-{member}.f32");
        let bytes: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(&path, bytes)?;
        println!("{path}");
    }
    Ok(())
}

/// `profile SCALE COPIES SAMPLES`: GPU lanes only, alternating, for
/// same-lock A/B comparisons of two builds.
fn profile(scale: &str, copies: usize, samples: usize) -> Result<()> {
    let dimension = dimension(scale)?;
    let options = LevelSetOptions::default();
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let kernels = device.level_set_kernels()?;
    let mut prepared: Vec<GpuPreparedLevelSet> = Vec::with_capacity(copies);
    for member in 0..copies {
        let (grid, values) = field_values(dimension, member)?;
        let values: Vec<f64> = values.into_iter().map(f64::from).collect();
        let cpu = PreparedLevelSet::from_dense_samples(grid, &values, options.limits)?;
        prepared.push(kernels.prepare(cpu)?);
    }
    let reference = prepared[0].cpu().extract(options)?;
    let (mut resident_times, mut emit_times) = (Vec::new(), Vec::new());
    for iteration in 0..samples + 5 {
        let start = Instant::now();
        let mut residents = GpuPreparedLevelSet::extract_resident_group(prepared.iter_mut(), options)?;
        for resident in residents.iter_mut() {
            black_box(pollster::block_on(resident.wait_retain())?);
        }
        let resident = start.elapsed().as_secs_f64() * 1000.0;
        drop(residents);
        let start = Instant::now();
        let residents = GpuPreparedLevelSet::extract_resident_group(prepared.iter_mut(), options)?;
        let finals = pollster::block_on(GpuResidentLevelSet::download_all(residents))?;
        let emit = start.elapsed().as_secs_f64() * 1000.0;
        if iteration >= 5 {
            resident_times.push(resident);
            emit_times.push(emit);
        }
        if iteration == samples + 4 && !same(&reference, &finals[0]) {
            return Err("profile: GPU result differs from the CPU".into());
        }
    }
    println!(
        "{}",
        json!({"scale": scale, "copies": copies, "gpu-only": distribution(&resident_times),
            "gpu-cpu": distribution(&emit_times)})
    );
    Ok(())
}

/// `cpuprofile SCALE SAMPLES`: CPU phase medians, reference and current.
fn cpu_profile(scale: &str, samples: usize) -> Result<()> {
    let dimension = dimension(scale)?;
    let options = LevelSetOptions::default();
    let (grid, values) = field_values(dimension, 0)?;
    let values: Vec<f64> = values.into_iter().map(f64::from).collect();
    let prepared = PreparedLevelSet::from_dense_samples(grid, &values, options.limits)?;
    let median = |mut values: Vec<f64>| {
        values.sort_by(f64::total_cmp);
        values[values.len() / 2]
    };
    let mut report = serde_json::Map::new();
    for (name, reference) in [("reference", true), ("current", false)] {
        let mut runs = Vec::new();
        for call in 0..samples + 3 {
            let phases = prepared.extract_phase_times(options, reference)?;
            if call >= 3 {
                runs.push(phases);
            }
        }
        let phases: Vec<Value> = (0..runs[0].len())
            .map(|index| json!({"phase": runs[0][index].0,
                "median_ms": median(runs.iter().map(|run| run[index].1).collect())}))
            .collect();
        let total = median(runs.iter().map(|run| run.iter().map(|phase| phase.1).sum::<f64>()).collect());
        report.insert(name.into(), json!({"phases": phases, "median_total_ms": total}));
    }
    println!("{}", serde_json::to_string_pretty(&json!({
        "kind": "development-screen-not-certified", "op": "level-set-cpu-phase-profile",
        "scale": scale, "samples": samples, "threads": rayon::current_num_threads(),
        "profile": report,
    }))?);
    Ok(())
}

/// FNV-1a over a mesh's vertex bits, triangles, topology report (volume
/// bits) and counts.
fn output_hash(mesh: &LevelSetMesh) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut eat = |value: u64| {
        for byte in value.to_le_bytes() {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    };
    for vertex in mesh.mesh.vertices() {
        vertex.iter().for_each(|value| eat(u64::from(value.to_bits())));
    }
    for triangle in mesh.mesh.triangles() {
        triangle.iter().for_each(|&index| eat(u64::from(index)));
    }
    let t = &mesh.topology;
    for value in [t.vertex_count, t.triangle_count, t.degenerate_triangles, t.boundary_edges,
        t.non_manifold_edges, t.orientation_conflicts, t.unreferenced_vertices]
    {
        eat(value as u64);
    }
    eat(t.signed_volume.to_bits());
    let c = &mesh.metrics.counts;
    for value in [c.visited_cells, c.intersected_cells, c.polygonized_tetrahedra, c.output_vertices, c.output_triangles] {
        eat(value as u64);
    }
    hash
}

/// `hash SCALE COPIES`: per member, the output hash of `extract`,
/// `extract_reference` and (without `LEVEL_SET_NO_GPU`) the GPU download.
fn hash_probe(scale: &str, copies: usize) -> Result<()> {
    let dimension = dimension(scale)?;
    let options = LevelSetOptions::default();
    let mut members = Vec::new();
    for member in 0..copies {
        let (grid, values) = field_values(dimension, member)?;
        let values: Vec<f64> = values.into_iter().map(f64::from).collect();
        members.push(PreparedLevelSet::from_dense_samples(grid, &values, options.limits)?);
    }
    let mut rows = Vec::new();
    let gpu = if std::env::var("LEVEL_SET_NO_GPU").is_ok() {
        None
    } else {
        let device = pollster::block_on(GpuMeshDevice::request())?;
        let kernels = device.level_set_kernels()?;
        let mut prepared: Vec<GpuPreparedLevelSet> =
            members.iter().map(|member| kernels.prepare(member.clone())).collect::<std::result::Result<_, _>>()?;
        let residents = GpuPreparedLevelSet::extract_resident_group(prepared.iter_mut(), options)?;
        Some(pollster::block_on(GpuResidentLevelSet::download_all(residents))?)
    };
    for (index, member) in members.iter().enumerate() {
        let cpu = output_hash(&member.extract(options)?);
        let reference = output_hash(&member.extract_reference(options)?);
        let gpu = gpu.as_ref().map(|meshes| format!("{:016x}", output_hash(&meshes[index])));
        rows.push(json!({"member": index, "cpu": format!("{cpu:016x}"),
            "reference": format!("{reference:016x}"), "gpu": gpu}));
    }
    println!("{}", json!({"scale": scale, "copies": copies, "threads": rayon::current_num_threads(), "members": rows}));
    Ok(())
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if let [mode, scale, copies] = args.as_slice()
        && mode == "hash"
    {
        return hash_probe(scale, copies.parse()?);
    }
    if let [mode, scale, samples] = args.as_slice()
        && mode == "cpuprofile"
    {
        return cpu_profile(scale, samples.parse()?);
    }
    if let [mode, scale, copies, directory] = args.as_slice()
        && mode == "export"
    {
        return export(scale, copies.parse()?, directory);
    }
    if let [mode, scale, copies, samples] = args.as_slice()
        && mode == "profile"
    {
        return profile(scale, copies.parse()?, samples.parse()?);
    }
    let [scale, copies, samples] = args.as_slice() else {
        return Err("usage: level-set-gpu-screen SCALE COPIES SAMPLES | export SCALE COPIES DIR".into());
    };
    let (copies, samples): (usize, usize) = (copies.parse()?, samples.parse()?);
    let dimension = dimension(scale)?;
    let options = LevelSetOptions::default();
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let kernels = device.level_set_kernels()?;
    let mut prepared: Vec<GpuPreparedLevelSet> = Vec::with_capacity(copies);
    for member in 0..copies {
        let (grid, values) = field_values(dimension, member)?;
        let values: Vec<f64> = values.into_iter().map(f64::from).collect();
        let cpu = PreparedLevelSet::from_dense_samples(grid, &values, options.limits)?;
        prepared.push(kernels.prepare(cpu)?);
    }
    let references: Vec<LevelSetMesh> = prepared
        .iter()
        .map(|member| member.cpu().extract(options))
        .collect::<std::result::Result<_, _>>()?;
    for (member, reference) in prepared.iter().zip(&references) {
        if !same(reference, &member.cpu().extract_reference(options)?) {
            return Err("extract differs from the frozen reference extraction".into());
        }
    }
    // The gpu-cpu strategy `extract_download_group` takes for this group.
    let gpu_cpu_route = if GpuPreparedLevelSet::host_emit_route_group(&prepared) { "cpu" } else { "gpu" };
    let selected = std::env::var("LEVEL_SET_LANES").unwrap_or_default();
    let lanes = ["cpu-only", "gpu-only", "gpu-cpu"];
    let mut rounds = Vec::new();
    for (round, order) in [lanes, [lanes[2], lanes[1], lanes[0]]].into_iter().enumerate() {
        for lane in order {
            if !selected.is_empty() && !selected.split(',').any(|chosen| chosen == lane) {
                continue;
            }
            let mut times = Vec::new();
            let warm_start = Instant::now();
            let mut warmups = 0usize;
            let mut first = None;
            loop {
                let warming = warmups < WARMUPS || warm_start.elapsed() < WARMUP_TIME;
                let lane_samples = if lane == "cpu-only" {
                    let per_call = first.unwrap_or(1.0f64).max(1.0e-3);
                    samples.min(((CPU_BUDGET.as_secs_f64() * 1e3 / per_call) as usize).max(5))
                } else {
                    samples
                };
                let last = !warming && times.len() + 1 == lane_samples;
                let start = Instant::now();
                let mut finals = Vec::new();
                let stop = match lane {
                    "cpu-only" => {
                        let results: Vec<LevelSetMesh> = prepared
                            .iter()
                            .map(|member| member.cpu().extract(options))
                            .collect::<std::result::Result<_, _>>()?;
                        black_box(&results);
                        start.elapsed()
                    }
                    "gpu-only" => {
                        let mut residents =
                            GpuPreparedLevelSet::extract_resident_group(prepared.iter_mut(), options)?;
                        for resident in residents.iter_mut() {
                            black_box(pollster::block_on(resident.wait_retain())?);
                        }
                        let stop = start.elapsed();
                        // Timing ends before the last call's verification download.
                        if last {
                            finals = pollster::block_on(GpuResidentLevelSet::download_all(residents))?;
                        }
                        stop
                    }
                    _ => {
                        finals = pollster::block_on(GpuPreparedLevelSet::extract_download_group(
                            prepared.iter_mut(),
                            options,
                        ))?;
                        black_box(&finals);
                        start.elapsed()
                    }
                };
                let elapsed = stop.as_secs_f64() * 1000.0;
                first.get_or_insert(elapsed);
                if warming {
                    warmups += 1;
                } else {
                    times.push(elapsed);
                }
                if last {
                    if lane != "cpu-only"
                        && (finals.len() != copies
                            || !finals.iter().zip(&references).all(|(gpu, cpu)| same(cpu, gpu)))
                    {
                        return Err(format!("{lane} differs from the CPU extraction").into());
                    }
                    break;
                }
            }
            eprintln!("level-set {scale} x{copies} round {round} {lane} done");
            rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                "distribution": distribution(&times)}));
        }
    }
    let reference = &references[0];
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "level-set-extract",
            "scale": scale, "copies": copies, "dimension": dimension,
            "cells": reference.metrics.counts.visited_cells,
            "active_cells": reference.metrics.counts.intersected_cells,
            "vertices": reference.mesh.vertex_count(), "triangles": reference.mesh.triangle_count(),
            "adapter": device.adapter_name(), "warmups": WARMUPS, "samples": samples,
            "gpu_cpu_route": gpu_cpu_route,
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
