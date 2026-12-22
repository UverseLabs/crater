//! Development screen, not certified competitor-matrix evidence.
//!
//! `point-filters-gpu-screen OP SCALE COPIES SAMPLES`: OP = voxel |
//! duplicates on the SCALE = small | medium | huge | giant deformed sphere's
//! vertex cloud, for COPIES clouds:
//!
//! - voxel: `voxel_downsample`, voxel 3 average spacings, centroids (or
//!   POLICY = first | nearest);
//! - duplicates: the cloud plus every fourth sample again (20 % exact
//!   duplicates), `consolidate_exact_duplicates` ignoring normals.
//!
//! Lanes: `cpu-only` (the CPU function per member), `gpu-only` (every
//! member's run submitted, then each waited: outputs resident, the clock
//! stops at the fence), `gpu-cpu` (each run then emitted to host memory as
//! the flat groups: CSR rows, source map, positions, representatives) and
//! `gpu-cpu-struct` (emitted as the CPU function's result struct). The voxel
//! emit lanes run `downsample_emit` (the rows' readback copy recorded in the
//! run's own submission); the duplicate struct lane runs `consolidate_remap`.
//! Duplicates add `gpu-cpu-remap`: `consolidate_remap` records the packed
//! source map's readback copy in the run's own submission, and
//! `download_remap_into` emits the source map, representatives and
//! positions (Trueform's `tf::cleaned` output) into per-member buffers
//! reused across samples; its last sample must equal the CPU result. Members
//! are submitted before the first emit, so emits overlap later runs. Warmup
//! of at least 3 calls and 300 ms, two lane orders. Every `gpu-cpu-struct`
//! output of the last sample must equal the CPU result.
//!
//! `point-filters-gpu-screen export SCALE OUT.pts` writes the duplicates
//! cloud (PTS1) for `trueform_point_clean_bench`;
//! `point-filters-gpu-screen check-trueform SCALE MAP` checks that
//! Trueform's index map is the CPU partition.
use std::{error::Error, hint::black_box, time::Instant};

use crater::gpu_asset::GpuMeshDevice;
use crater::gpu_point_filters::GpuDuplicateRemap;
use crater::pointcloud_filters::{
    DuplicateConsolidationOptions, VoxelDownsampleOptions, VoxelRepresentativePolicy,
    consolidate_exact_duplicates,
    voxel_downsample,
};
use crater::{Vec3, primitives};
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

// The competitor-matrix runner's allocator, for every lane.
#[global_allocator]
static GLOBAL_ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

const WARMUPS: usize = 3;
const WARMUP_TIME: std::time::Duration = std::time::Duration::from_millis(300);

fn distribution(samples: Vec<f64>) -> Value {
    let mut ordered = samples.clone();
    ordered.sort_by(f64::total_cmp);
    let quantile = |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    json!({"median_ms": quantile(0.5), "p95_ms": quantile(0.95), "p99_ms": quantile(0.99)})
}

fn sphere(scale: &str) -> Result<Vec<Vec3>> {
    let (segments, rings) = match scale {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        _ => return Err("scale must be small|medium|huge|giant".into()),
    };
    let mesh = primitives::deformed_sphere(1.0, segments, rings)?;
    Ok(mesh.vertices().iter().map(|&p| Vec3::from(p)).collect())
}

fn duplicate_cloud(scale: &str) -> Result<Vec<Vec3>> {
    let mut points = sphere(scale)?;
    let copies: Vec<Vec3> = points.iter().step_by(4).copied().collect();
    points.extend(copies);
    Ok(points)
}

fn export(scale: &str, path: &str) -> Result<()> {
    let points = duplicate_cloud(scale)?;
    let mut bytes = b"PTS1".to_vec();
    bytes.extend((points.len() as u32).to_le_bytes());
    for point in &points {
        for value in point.to_array() {
            bytes.extend(value.to_le_bytes());
        }
    }
    std::fs::write(path, bytes)?;
    Ok(())
}

fn check_trueform(scale: &str, path: &str) -> Result<()> {
    let points = duplicate_cloud(scale)?;
    let bytes = std::fs::read(path)?;
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    let cpu = consolidate_exact_duplicates(&points, None, Default::default())?;
    let (unique, map) = (words[0] as usize, &words[1..]);
    if unique != cpu.points.len() || map.len() != points.len() {
        return Err(format!("trueform {unique} outputs, cpu {}", cpu.points.len()).into());
    }
    // Same partition: a bijection between Trueform ids and CPU outputs.
    let mut to_cpu = vec![u32::MAX; unique];
    for (source, &id) in map.iter().enumerate() {
        let expected = cpu.source_to_output[source];
        let slot = &mut to_cpu[id as usize];
        if *slot == u32::MAX {
            *slot = expected;
        } else if *slot != expected {
            return Err(format!("source {source}: trueform and cpu groups differ").into());
        }
    }
    println!("trueform partition equals the cpu partition: {unique} outputs");
    Ok(())
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [mode, scale, path] if mode == "export" => return export(scale, path),
        [mode, scale, path] if mode == "check-trueform" => return check_trueform(scale, path),
        _ => {}
    }
    let (op, scale, copies, samples, policy) = match args.as_slice() {
        [op, scale, copies, samples] => (op, scale, copies, samples, "centroid"),
        [op, scale, copies, samples, policy] => (op, scale, copies, samples, policy.as_str()),
        _ => {
            return Err(
                "usage: point-filters-gpu-screen voxel|duplicates SCALE COPIES SAMPLES [POLICY]"
                    .into(),
            );
        }
    };
    let (copies, samples): (usize, usize) = (copies.parse()?, samples.parse()?);
    rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build_global()?;
    let voxels = match op.as_str() {
        "voxel" => true,
        "duplicates" => false,
        _ => return Err("op must be voxel|duplicates".into()),
    };
    let points = if voxels {
        sphere(scale)?
    } else {
        duplicate_cloud(scale)?
    };
    let spacing = (4.0 * std::f64::consts::PI / points.len() as f64).sqrt();
    let mut voxel_options = VoxelDownsampleOptions::new(3.0 * spacing);
    voxel_options.representative = match policy {
        "centroid" => VoxelRepresentativePolicy::Centroid,
        "first" => VoxelRepresentativePolicy::FirstSource,
        "nearest" => VoxelRepresentativePolicy::NearestToCentroid,
        _ => return Err("policy must be centroid|first|nearest".into()),
    };
    let duplicate_options = DuplicateConsolidationOptions::default();
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let clouds: Vec<Vec<Vec3>> = (0..copies).map(|_| points.clone()).collect();
    let mut voxel_prepared = Vec::new();
    let mut duplicate_prepared = Vec::new();
    for cloud in &clouds {
        if voxels {
            voxel_prepared.push(device.prepare_voxel_downsample(cloud)?);
        } else {
            duplicate_prepared.push(device.prepare_duplicate_consolidation(cloud, None)?);
        }
    }
    let (reference_voxels, reference_duplicates) = if voxels {
        (Some(voxel_downsample(&points, voxel_options)?), None)
    } else {
        (
            None,
            Some(consolidate_exact_duplicates(&points, None, duplicate_options)?),
        )
    };
    let outputs = reference_voxels
        .as_ref()
        .map(|result| result.points.len())
        .or(reference_duplicates.as_ref().map(|result| result.points.len()))
        .unwrap_or(0);
    let lanes: Vec<&str> = if voxels {
        vec!["cpu-only", "gpu-only", "gpu-cpu", "gpu-cpu-struct"]
    } else {
        vec!["cpu-only", "gpu-only", "gpu-cpu", "gpu-cpu-struct", "gpu-cpu-remap"]
    };
    let mut remaps: Vec<GpuDuplicateRemap> = vec![GpuDuplicateRemap::default(); copies];
    let mut rounds = Vec::new();
    let mut reversed = lanes.clone();
    reversed.reverse();
    // Optional lane subset for A/B screens (comma list).
    let selected = std::env::var("POINT_FILTERS_SCREEN_LANES").ok();
    // `CRATER_SCREEN_LEGACY_EMIT=1`: the earlier emits (resident run,
    // then downloads after it), for A/B.
    let legacy_emit = std::env::var("CRATER_SCREEN_LEGACY_EMIT").is_ok_and(|v| v == "1");
    for (round, order) in [lanes, reversed].into_iter().enumerate() {
        for lane in order {
            let lane: &str = lane;
            if let Some(selected) = &selected
                && !selected.split(',').any(|name| name == lane)
            {
                continue;
            }
            let mut times = Vec::with_capacity(samples);
            let warm_start = Instant::now();
            let mut warmups = 0usize;
            let mut first = None;
            loop {
                let warming = warmups < WARMUPS || warm_start.elapsed() < WARMUP_TIME;
                let last = !warming && times.len() + 1 == samples;
                let start = Instant::now();
                let mut matches = true;
                match (lane, voxels) {
                    ("cpu-only", true) => {
                        for cloud in &clouds {
                            let result = voxel_downsample(cloud, voxel_options)?;
                            matches &= !last || Some(&result) == reference_voxels.as_ref();
                            black_box(result);
                        }
                    }
                    ("cpu-only", false) => {
                        for cloud in &clouds {
                            let result =
                                consolidate_exact_duplicates(cloud, None, duplicate_options)?;
                            matches &= !last || Some(&result) == reference_duplicates.as_ref();
                            black_box(result);
                        }
                    }
                    (_, true) => {
                        let mut residents = Vec::with_capacity(copies);
                        for prepared in voxel_prepared.iter_mut() {
                            residents.push(if lane == "gpu-only" || legacy_emit {
                                prepared.downsample_resident(voxel_options)?
                            } else {
                                prepared.downsample_emit(voxel_options)?
                            });
                        }
                        for mut resident in residents {
                            match lane {
                                "gpu-only" => {
                                    black_box(pollster::block_on(resident.wait_retain())?);
                                }
                                "gpu-cpu" => {
                                    black_box(pollster::block_on(resident.download())?);
                                }
                                _ => {
                                    let result = pollster::block_on(resident.download_voxels())?;
                                    matches &=
                                        !last || Some(&result) == reference_voxels.as_ref();
                                    black_box(result);
                                }
                            }
                        }
                    }
                    ("gpu-cpu-remap", false) => {
                        let mut residents = Vec::with_capacity(copies);
                        for prepared in duplicate_prepared.iter_mut() {
                            residents.push(prepared.consolidate_remap(duplicate_options)?);
                        }
                        for (resident, remap) in residents.into_iter().zip(remaps.iter_mut()) {
                            pollster::block_on(resident.download_remap_into(remap))?;
                            if last {
                                let reference = reference_duplicates.as_ref().unwrap();
                                matches &= remap.source_to_output == reference.source_to_output
                                    && remap.points == reference.points
                                    && remap.representatives.len() == reference.samples.len()
                                    && remap.representatives.iter().zip(&reference.samples).all(
                                        |(&source, sample)| source == sample.representative_source,
                                    );
                            }
                            black_box(&*remap);
                        }
                    }
                    (_, false) => {
                        let mut residents = Vec::with_capacity(copies);
                        for prepared in duplicate_prepared.iter_mut() {
                            residents.push(if lane == "gpu-cpu-struct" && !legacy_emit {
                                prepared.consolidate_remap(duplicate_options)?
                            } else {
                                prepared.consolidate_resident(duplicate_options)?
                            });
                        }
                        for mut resident in residents {
                            match lane {
                                "gpu-only" => {
                                    black_box(pollster::block_on(resident.wait_retain())?);
                                }
                                "gpu-cpu" => {
                                    black_box(pollster::block_on(resident.download())?);
                                }
                                _ => {
                                    let result =
                                        pollster::block_on(resident.download_duplicates())?;
                                    matches &=
                                        !last || Some(&result) == reference_duplicates.as_ref();
                                    black_box(result);
                                }
                            }
                        }
                    }
                }
                let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                if !matches {
                    return Err(format!("{lane} result differs from the CPU result").into());
                }
                first.get_or_insert(elapsed);
                if warming {
                    warmups += 1;
                } else {
                    times.push(elapsed);
                }
                if last {
                    break;
                }
            }
            eprintln!("{op} {scale} x{copies} round {round} {lane} done");
            rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                "distribution": distribution(times)}));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": op,
            "scale": scale, "copies": copies, "points": points.len(), "outputs": outputs,
            "voxel_size": if voxels { Some(voxel_options.voxel_size) } else { None },
            "policy": if voxels { Some(policy) } else { None },
            "warmups": WARMUPS, "samples": samples, "rounds": rounds,
            "legacy_emit": legacy_emit,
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
