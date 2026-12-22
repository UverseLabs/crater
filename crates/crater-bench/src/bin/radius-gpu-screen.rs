//! Development screen, not certified competitor-matrix evidence.
//!
//! `radius-gpu-screen SCALE COPIES SAMPLES`: radius-outlier neighbor counts
//! of every sample of the SCALE = small | medium | huge | giant deformed
//! sphere's vertex cloud, radius 2.5 average spacings (about 20 neighbors),
//! for COPIES clouds. Lanes:
//!
//! - `cpu-only`: `PreparedRadiusOutlierQuery::classify` (grid prepared once
//!   per member, the fastest repeated CPU path), counts in host memory;
//! - `cpu-upload`: the same, then the counts uploaded and waited (resident);
//! - `gpu-only`: every member's count pass submitted, then each waited
//!   (counts resident; the clock stops at the fence);
//! - `gpu-cpu`: every member's count pass submitted (`count_emit`, which
//!   records the counts' readback copy in the same submission), then each downloaded
//!   (counts in host memory).
//!
//! Warmup of at least 20 calls and 500 ms, two lane orders; timing ends
//! before the verification: every count must equal the CPU's. The JSON
//! reports the pairs the GPU rechecked in binary64 (one call).
use std::{error::Error, hint::black_box, time::Instant};

use crater::gpu_asset::GpuMeshDevice;
use crater::pointcloud::PointCloud;
use crater::pointcloud_filters::{PointCloudFilterLimits, PreparedPointCloudFilters};
use crater::{GpuPreparedRadiusCounts, Vec3, primitives};
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const WARMUPS: usize = 20;
const WARMUP_TIME: std::time::Duration = std::time::Duration::from_millis(500);

fn distribution(samples: Vec<f64>) -> Value {
    let mut ordered = samples.clone();
    ordered.sort_by(f64::total_cmp);
    let quantile = |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    json!({"median_ms": quantile(0.5), "p95_ms": quantile(0.95), "p99_ms": quantile(0.99)})
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [scale, copies, samples] = args.as_slice() else {
        return Err("usage: radius-gpu-screen SCALE COPIES SAMPLES".into());
    };
    let (copies, samples): (usize, usize) = (copies.parse()?, samples.parse()?);
    let (segments, rings) = match scale.as_str() {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        _ => return Err("scale must be small|medium|huge|giant".into()),
    };
    rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build_global()?;
    let mesh = primitives::deformed_sphere(1.0, segments, rings)?;
    let points: Vec<Vec3> = mesh.vertices().iter().map(|&p| Vec3::from(p)).collect();
    let radius = 2.5 * (4.0 * std::f64::consts::PI / points.len() as f64).sqrt();
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let clouds: Vec<_> = (0..copies)
        .map(|_| PointCloud::new(points.clone()))
        .collect::<std::result::Result<_, _>>()?;
    let cpu: Vec<_> = clouds
        .iter()
        .map(|cloud| {
            PreparedPointCloudFilters::new(cloud)
                .prepare_radius(radius, PointCloudFilterLimits::default())
        })
        .collect::<std::result::Result<_, _>>()?;
    let mut batches: Vec<GpuPreparedRadiusCounts> = clouds
        .iter()
        .map(|cloud| -> Result<_> {
            Ok(device
                .prepare_point_cloud_query(cloud)?
                .prepare_radius_counts()?)
        })
        .collect::<Result<_>>()?;
    let reference = cpu[0].classify(4)?.neighbor_counts;
    let check = |counts: &[u32]| -> Result<()> {
        if counts != reference.as_slice() {
            return Err("radius counts differ from the CPU".into());
        }
        Ok(())
    };
    let lanes = ["cpu-only", "cpu-upload", "gpu-only", "gpu-cpu"];
    let legacy_emit = std::env::var("CRATER_SCREEN_LEGACY_EMIT").is_ok_and(|v| v == "1");
    let mut reversed = lanes;
    reversed.reverse();
    let mut rounds = Vec::new();
    for (round, order) in [lanes, reversed].into_iter().enumerate() {
        for lane in order {
            // `CRATER_SCREEN_LANES=a,b` runs only those lanes (to split
            // long cells into separate lock holds).
            if std::env::var("CRATER_SCREEN_LANES")
                .is_ok_and(|wanted| !wanted.split(',').any(|name| name == lane))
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
                let stop;
                let mut finals = Vec::new();
                if lane == "cpu-only" {
                    let results: Vec<Vec<u32>> = cpu
                        .iter()
                        .map(|prepared| -> Result<_> { Ok(prepared.classify(4)?.neighbor_counts) })
                        .collect::<Result<_>>()?;
                    black_box(&results);
                    stop = start.elapsed();
                    if last {
                        finals = results;
                    }
                } else if lane == "gpu-cpu" {
                    let mut outputs = Vec::with_capacity(copies);
                    for batch in batches.iter_mut() {
                        // `CRATER_SCREEN_LEGACY_EMIT=1`: the earlier
                        // emit (a copy submitted at download), for A/B.
                        outputs.push(if legacy_emit {
                            batch.count_resident(radius)?
                        } else {
                            batch.count_emit(radius)?
                        });
                    }
                    for output in outputs {
                        finals.push(pollster::block_on(output.download())?);
                    }
                    black_box(&finals);
                    stop = start.elapsed();
                } else if lane == "cpu-upload" {
                    let results: Vec<Vec<u32>> = cpu
                        .iter()
                        .map(|prepared| -> Result<_> { Ok(prepared.classify(4)?.neighbor_counts) })
                        .collect::<Result<_>>()?;
                    let mut outputs = Vec::with_capacity(copies);
                    for (batch, counts) in batches.iter_mut().zip(&results) {
                        outputs.push(batch.upload_cpu_counts_resident(counts)?);
                    }
                    for output in outputs.iter_mut() {
                        pollster::block_on(output.wait_retain())?;
                    }
                    black_box(&outputs);
                    stop = start.elapsed();
                    if last {
                        for output in outputs {
                            finals.push(pollster::block_on(output.download())?);
                        }
                    }
                } else {
                    let mut outputs = Vec::with_capacity(copies);
                    for batch in batches.iter_mut() {
                        outputs.push(batch.count_resident(radius)?);
                    }
                    for output in outputs.iter_mut() {
                        pollster::block_on(output.wait_retain())?;
                    }
                    black_box(&outputs);
                    stop = start.elapsed();
                    if last {
                        for output in outputs {
                            finals.push(pollster::block_on(output.download())?);
                        }
                    }
                }
                let elapsed = stop.as_secs_f64() * 1000.0;
                first.get_or_insert(elapsed);
                if warming {
                    warmups += 1;
                } else {
                    times.push(elapsed);
                }
                if last {
                    for counts in &finals {
                        check(counts)?;
                    }
                    break;
                }
            }
            eprintln!("radius {scale} x{copies} round {round} {lane} done");
            rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                "distribution": distribution(times)}));
        }
    }
    let [rechecked_pairs, rechecked_samples] = {
        let mut resident = batches[0].count_resident(radius)?;
        pollster::block_on(resident.wait_retain())?;
        pollster::block_on(resident.recheck_stats())?
    };
    let neighbor_pairs: u64 = reference.iter().map(|&count| u64::from(count)).sum();
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "radius-outlier-counts",
            "scale": scale, "copies": copies, "radius": radius, "points": points.len(),
            "warmups": WARMUPS, "samples": samples, "rounds": rounds,
            "rechecked_pairs": rechecked_pairs, "rechecked_samples": rechecked_samples,
            "neighbor_pairs": neighbor_pairs, "legacy_emit": legacy_emit,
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
