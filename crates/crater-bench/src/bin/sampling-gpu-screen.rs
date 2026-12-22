//! Development screen, not certified competitor-matrix evidence.
//!
//! `sampling-gpu-screen SCALE COPIES SAMPLES COUNT [OP]` with SCALE = small |
//! medium | huge | giant (deformed spheres), COUNT = samples per request
//! (`tris` = one per source triangle) and OP = prepared (default) | oneshot.
//! Seed-zero stratified surface samples of COPIES independently prepared
//! samplers per call:
//!
//! - `cpu-only`: `PreparedSurfaceSampler::sample` (Auto: parallel from
//!   4,096 samples, 16 threads) per member, host `SurfaceSampleSet`s;
//! - `gpu-cpu` (GPU->CPU emit): one GPU submission for every member, then
//!   `download_group` (the same host `SurfaceSampleSet`s), back to back;
//! - `gpu-cpu-reuse`: `gpu-cpu` through `download_group_into`, emitting
//!   into the previous call's host sets (a frame stream: no fresh
//!   allocation to fault in per call);
//! - `gpu-cpu-compact`: one GPU submission for every member, then
//!   `download_group_compact_into` (flat position, triangle and
//!   barycentric arrays, reused call after call; bitwise the CPU's
//!   `position` and `provenance`, no attributes);
//! - `gpu-cpu-positions`: one GPU submission for every member, then
//!   `download_group_positions_into` (the sample positions alone, reused
//!   call after call; bitwise the CPU's `position`: the output contract of a
//!   competitor that returns a point cloud);
//! - `cpu-upload`: `cpu-only`, then its samples written to the members'
//!   resident GPU channels, then a fence;
//! - `gpu-only` (GPU preview): one GPU submission for every member, then a
//!   fence; the samples stay resident.
//!
//! `sustained_ms` is the mean per-call time of the back-to-back measured
//! calls.
//!
//! OP = oneshot times `sample_surface` (CPU preparation included) against
//! `GpuSurfaceSamplingKernel::sample_surface` per member. Output disposal is
//! inside the clock. Warmup of at least 20 calls and 500 ms (2 calls and
//! 1.5 s for slow lanes), two lane orders. The last call of each lane is
//! compared bit for bit with the CPU result, outside the clock.
use std::{error::Error, hint::black_box, time::Duration, time::Instant};

use crater::gpu_asset::GpuMeshDevice;
use crater::gpu_sampling::{
    GpuPreparedSurfaceSampler, GpuResidentSurfaceSamples, GpuSampleArrays,
    GpuSurfaceSamplingKernel,
};
use crater::primitives;
use crater::sampling::{
    PreparedSurfaceSampler, SurfaceSample, SurfaceSampleSet, SurfaceSamplingOptions,
    sample_surface,
};
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const WARMUPS: usize = 20;
const WARMUP_TIME: Duration = Duration::from_millis(500);
const SLOW_WARMUPS: usize = 2;
const SLOW_WARMUP_TIME: Duration = Duration::from_millis(1_500);

fn distribution(samples: Vec<f64>) -> Value {
    let mut ordered = samples.clone();
    ordered.sort_by(f64::total_cmp);
    let quantile = |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    json!({"median_ms": quantile(0.5), "p95_ms": quantile(0.95), "p99_ms": quantile(0.99)})
}

fn sample_bits(sample: &SurfaceSample) -> [u64; 11] {
    let p = sample.position.map(|value| u64::from(value.to_bits()));
    let n = sample.geometric_normal.map(|value| u64::from(value.to_bits()));
    let b = sample.provenance.barycentric.map(f64::to_bits);
    let v = sample.provenance.vertices.map(u64::from);
    [
        p[0] | (p[1] << 32),
        p[2] | (n[0] << 32),
        n[1] | (n[2] << 32),
        u64::from(sample.provenance.triangle),
        v[0],
        v[1],
        v[2],
        b[0],
        b[1],
        b[2],
        u64::from(sample.normal.is_some() || sample.material.is_some()),
    ]
}

fn check(sets: &[SurfaceSampleSet], reference: &SurfaceSampleSet) -> Result<()> {
    for (member, set) in sets.iter().enumerate() {
        if set.samples.len() != reference.samples.len() {
            return Err(format!("member {member}: sample count differs").into());
        }
        if let Some(index) = set
            .samples
            .iter()
            .zip(&reference.samples)
            .position(|(got, expected)| sample_bits(got) != sample_bits(expected))
        {
            return Err(format!(
                "member {member} sample {index}: {:?} vs CPU {:?}",
                set.samples[index], reference.samples[index]
            )
            .into());
        }
    }
    Ok(())
}

fn check_compact(arrays: &[GpuSampleArrays], reference: &SurfaceSampleSet) -> Result<()> {
    for (member, got) in arrays.iter().enumerate() {
        if got.len() != reference.samples.len()
            || got.triangles.len() != got.len()
            || got.barycentric.len() != got.len()
        {
            return Err(format!("member {member}: compact sample count differs").into());
        }
        if let Some(index) = reference.samples.iter().enumerate().position(|(index, expected)| {
            got.positions[index].map(f32::to_bits) != expected.position.map(f32::to_bits)
                || got.triangles[index] != expected.provenance.triangle
                || got.barycentric[index].map(f64::to_bits)
                    != expected.provenance.barycentric.map(f64::to_bits)
        }) {
            return Err(format!("member {member} compact sample {index} differs from the CPU").into());
        }
    }
    Ok(())
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (scale, copies, samples, count, op) = match args.as_slice() {
        [scale, copies, samples, count] => (scale, copies, samples, count, "prepared"),
        [scale, copies, samples, count, op] => (scale, copies, samples, count, op.as_str()),
        _ => return Err("usage: sampling-gpu-screen SCALE COPIES SAMPLES COUNT [OP]".into()),
    };
    let (copies, samples): (usize, usize) = (copies.parse()?, samples.parse()?);
    let (segments, rings) = match scale.as_str() {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        _ => return Err("scale must be small|medium|huge|giant".into()),
    };
    if op != "prepared" && op != "oneshot" {
        return Err("OP must be prepared|oneshot".into());
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build_global()?;
    let mesh = primitives::deformed_sphere(1.0, segments, rings)?;
    let count = if count == "tris" {
        mesh.triangle_count()
    } else {
        count.parse()?
    };
    let options = SurfaceSamplingOptions {
        count,
        ..Default::default()
    };
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let kernel: GpuSurfaceSamplingKernel = device.surface_sampling_kernel()?;
    let prepare_start = Instant::now();
    let cpu: Vec<PreparedSurfaceSampler> = (0..copies)
        .map(|_| PreparedSurfaceSampler::new(&mesh, Default::default()))
        .collect::<std::result::Result<_, _>>()?;
    let cpu_prepare_ms = prepare_start.elapsed().as_secs_f64() * 1000.0;
    let upload_start = Instant::now();
    let mut gpu: Vec<GpuPreparedSurfaceSampler> = cpu
        .iter()
        .map(|sampler| kernel.prepare(sampler.clone()))
        .collect::<std::result::Result<_, _>>()?;
    let gpu_upload_ms = upload_start.elapsed().as_secs_f64() * 1000.0;
    let reference = cpu[0].sample(options)?;
    let lanes: [&str; 2] = if op == "oneshot" {
        ["cpu-oneshot", "gpu-oneshot"]
    } else {
        ["cpu-only", "gpu-cpu"]
    };
    let resident_lanes = ["cpu-upload", "gpu-only"];
    let pairs: Vec<[&str; 2]> = if op == "oneshot" {
        vec![lanes]
    } else {
        vec![
            lanes,
            ["gpu-cpu-reuse", "gpu-cpu"],
            ["gpu-cpu-compact", "gpu-cpu-reuse"],
            ["gpu-cpu-positions", "gpu-cpu-compact"],
            resident_lanes,
        ]
    };
    // `SAMPLING_SCREEN_LANES=a,b` runs only those lanes.
    let wanted = std::env::var("SAMPLING_SCREEN_LANES").ok();
    let mut rounds = Vec::new();
    // The host sets that the reusing GPU->CPU lane emits into, call after
    // call (a frame stream).
    let mut stream: Vec<SurfaceSampleSet> = Vec::new();
    let mut compact: Vec<GpuSampleArrays> = Vec::new();
    let mut positions: Vec<Vec<[f32; 3]>> = Vec::new();
    for pair in pairs {
        for (round, order) in [pair, [pair[1], pair[0]]].into_iter().enumerate() {
            for lane in order {
                if wanted
                    .as_ref()
                    .is_some_and(|wanted| !wanted.split(',').any(|name| name == lane))
                {
                    continue;
                }
                let mut times = Vec::with_capacity(samples);
                let warm_start = Instant::now();
                let mut warmups = 0usize;
                let mut first = None;
                loop {
                    let warming = (warmups < WARMUPS || warm_start.elapsed() < WARMUP_TIME)
                        && (warmups < SLOW_WARMUPS || warm_start.elapsed() < SLOW_WARMUP_TIME);
                    let last = !warming && times.len() + 1 == samples;
                    let start = Instant::now();
                    let mut finals: Vec<SurfaceSampleSet> = Vec::new();
                    match lane {
                        "cpu-only" | "cpu-oneshot" => {
                            let sets: Vec<_> = if lane == "cpu-only" {
                                cpu.iter()
                                    .map(|sampler| sampler.sample(options))
                                    .collect::<std::result::Result<_, _>>()?
                            } else {
                                (0..copies)
                                    .map(|_| sample_surface(&mesh, Default::default(), options))
                                    .collect::<std::result::Result<_, _>>()?
                            };
                            black_box(&sets);
                            if last {
                                finals = sets;
                            }
                        }
                        "gpu-oneshot" => {
                            let mut sets = Vec::with_capacity(copies);
                            for _ in 0..copies {
                                sets.push(pollster::block_on(kernel.sample_surface(
                                    &mesh,
                                    Default::default(),
                                    options,
                                ))?);
                            }
                            black_box(&sets);
                            if last {
                                finals = sets;
                            }
                        }
                        "gpu-cpu" => {
                            let residents = GpuPreparedSurfaceSampler::sample_resident_group(
                                gpu.iter_mut(),
                                options,
                            )?;
                            let sets = pollster::block_on(
                                GpuResidentSurfaceSamples::download_group(residents),
                            )?;
                            black_box(&sets);
                            if last {
                                finals = sets;
                            }
                        }
                        "gpu-cpu-reuse" => {
                            let residents = GpuPreparedSurfaceSampler::sample_resident_group(
                                gpu.iter_mut(),
                                options,
                            )?;
                            pollster::block_on(GpuResidentSurfaceSamples::download_group_into(
                                residents,
                                &mut stream,
                            ))?;
                            black_box(&stream);
                            if last {
                                finals = std::mem::take(&mut stream);
                            }
                        }
                        "gpu-cpu-compact" => {
                            let residents = GpuPreparedSurfaceSampler::sample_resident_group(
                                gpu.iter_mut(),
                                options,
                            )?;
                            pollster::block_on(
                                GpuResidentSurfaceSamples::download_group_compact_into(
                                    residents,
                                    &mut compact,
                                ),
                            )?;
                            black_box(&compact);
                        }
                        "gpu-cpu-positions" => {
                            let residents = GpuPreparedSurfaceSampler::sample_resident_group(
                                gpu.iter_mut(),
                                options,
                            )?;
                            pollster::block_on(
                                GpuResidentSurfaceSamples::download_group_positions_into(
                                    residents,
                                    &mut positions,
                                ),
                            )?;
                            black_box(&positions);
                        }
                        "cpu-upload" => {
                            let sets: Vec<_> = cpu
                                .iter()
                                .map(|sampler| sampler.sample(options))
                                .collect::<std::result::Result<_, _>>()?;
                            let mut residents = Vec::with_capacity(copies);
                            for (member, set) in gpu.iter_mut().zip(&sets) {
                                residents.push(member.upload_cpu_samples_resident(set)?);
                            }
                            for resident in residents.iter_mut() {
                                pollster::block_on(resident.wait_retain())?;
                            }
                            black_box(&residents);
                            drop(residents);
                            if last {
                                finals = sets;
                            }
                        }
                        _ => {
                            let mut residents = GpuPreparedSurfaceSampler::sample_resident_group(
                                gpu.iter_mut(),
                                options,
                            )?;
                            for resident in residents.iter_mut() {
                                pollster::block_on(resident.wait_retain())?;
                            }
                            black_box(&residents);
                        }
                    }
                    // Disposal of the kept outputs is not timed on the last call.
                    let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                    first.get_or_insert(elapsed);
                    if warming {
                        warmups += 1;
                    } else {
                        times.push(elapsed);
                    }
                    if last {
                        if lane == "gpu-only" {
                            let residents = GpuPreparedSurfaceSampler::sample_resident_group(
                                gpu.iter_mut(),
                                options,
                            )?;
                            for resident in residents {
                                finals.push(pollster::block_on(resident.download_resident())?);
                            }
                        } else if lane == "cpu-upload" {
                            finals.clear();
                            for member in gpu.iter_mut() {
                                let set = cpu[0].sample(options)?;
                                let resident = member.upload_cpu_samples_resident(&set)?;
                                finals.push(pollster::block_on(resident.download_resident())?);
                            }
                        }
                        if lane == "gpu-cpu-compact" {
                            check_compact(&compact, &reference)?;
                        } else if lane == "gpu-cpu-positions" {
                            if positions.len() != copies {
                                return Err("emitted position sets differ in number".into());
                            }
                            for (member, got) in positions.iter().enumerate() {
                                let equal = got.len() == reference.samples.len()
                                    && got.iter().zip(&reference.samples).all(|(got, expected)| {
                                        got.map(f32::to_bits) == expected.position.map(f32::to_bits)
                                    });
                                if !equal {
                                    return Err(format!(
                                        "member {member}: emitted positions differ from the CPU"
                                    )
                                    .into());
                                }
                            }
                        } else {
                            check(&finals, &reference)?;
                        }
                        break;
                    }
                }
                eprintln!("sampling {op} {scale} x{copies} count {count} round {round} {lane} done");
                let sustained = times.iter().sum::<f64>() / times.len().max(1) as f64;
                rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                    "warmups": warmups, "sustained_ms": sustained,
                    "distribution": distribution(times)}));
            }
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": format!("surface-sampling-{op}"),
            "scale": scale, "copies": copies, "triangles": mesh.triangle_count(),
            "sample_count": count, "pattern": "stratified", "seed": 0,
            "adapter": device.adapter_name(),
            "gpu_limits": std::env::var("CRATER_GPU_LIMITS").unwrap_or_else(|_| "adapter".into()),
            "cpu_prepare_ms_all_copies": cpu_prepare_ms, "gpu_upload_ms_all_copies": gpu_upload_ms,
            "chunk_capacity": gpu[0].chunk_capacity(),
            "samples": samples, "rounds": rounds,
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
