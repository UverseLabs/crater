//! Development screen, not certified competitor-matrix evidence.
//!
//! `statistical-gpu-screen SCALE COPIES SAMPLES`: statistical-outlier
//! classification (k = 8 nearest others, multiplier 1.0) of the SCALE =
//! small | medium | huge | giant deformed sphere's vertex cloud, for COPIES
//! clouds. Lanes:
//!
//! - `cpu-only`: `PreparedPointCloudFilters::classify_statistical_outliers`;
//! - `gpu-only`: every member's score pass submitted, then each waited
//!   (scores and totals resident; the clock stops at the fence);
//! - `gpu-cpu`: every member's score pass submitted, then each downloaded and
//!   classified (the classification in host memory).
//!
//! Warmup of at least 20 calls and 500 ms, two lane orders; the last call
//! must equal the CPU: every score is the CPU mean rounded to f32 and the
//! outliers are the CPU's. The JSON reports the samples whose neighbors
//! were searched again in binary64 and the near-threshold rechecks.
use std::{error::Error, hint::black_box, time::Instant};

use crater::gpu_asset::GpuMeshDevice;
use crater::pointcloud::PointCloud;
use crater::pointcloud_filters::{PreparedPointCloudFilters, StatisticalOutlierOptions};
use crater::{GpuPreparedStatisticalOutliers, GpuStatisticalOutliers, Vec3, primitives};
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
        return Err("usage: statistical-gpu-screen SCALE COPIES SAMPLES".into());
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
    let options = StatisticalOutlierOptions::new(8, 1.0);
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let clouds: Vec<_> = (0..copies)
        .map(|_| PointCloud::new(points.clone()))
        .collect::<std::result::Result<_, _>>()?;
    let cpu: Vec<_> = clouds.iter().map(PreparedPointCloudFilters::new).collect();
    let mut batches: Vec<GpuPreparedStatisticalOutliers> = clouds
        .iter()
        .map(|cloud| -> Result<_> {
            Ok(device
                .prepare_point_cloud_query(cloud)?
                .prepare_statistical_outliers(cloud, 8)?)
        })
        .collect::<Result<_>>()?;
    let reference = cpu[0].classify_statistical_outliers(options)?;
    let rechecks = std::cell::Cell::new((0u32, 0usize, false));
    let check = |result: &GpuStatisticalOutliers| -> Result<()> {
        let scores_equal = result
            .mean_neighbor_distances
            .iter()
            .zip(&reference.mean_neighbor_distances)
            .all(|(&g, &c)| g.to_bits() == (c as f32).to_bits());
        if !scores_equal
            || result.outlier_indices != reference.outlier_indices
            || result.inlier_indices != reference.inlier_indices
        {
            return Err("statistical outliers differ from the CPU".into());
        }
        rechecks.set((
            result.rechecked_samples,
            result.threshold_rechecks,
            result.exact_threshold,
        ));
        Ok(())
    };
    let lanes = ["cpu-only", "gpu-only", "gpu-cpu"];
    let mut rounds = Vec::new();
    let mut reversed = lanes;
    reversed.reverse();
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
                    let results: Vec<_> = cpu
                        .iter()
                        .map(|prepared| prepared.classify_statistical_outliers(options))
                        .collect::<std::result::Result<_, _>>()?;
                    black_box(&results);
                    stop = start.elapsed();
                } else {
                    let mut outputs = Vec::with_capacity(copies);
                    for batch in batches.iter_mut() {
                        outputs.push(batch.score_resident()?);
                    }
                    let mut results = Vec::with_capacity(copies);
                    if lane == "gpu-only" {
                        for output in &mut outputs {
                            pollster::block_on(output.wait_retain())?;
                        }
                        stop = start.elapsed();
                        if last {
                            for output in outputs {
                                results.push(pollster::block_on(output.download(1.0))?);
                            }
                        }
                    } else {
                        for output in outputs {
                            results.push(pollster::block_on(output.download(1.0))?);
                        }
                        black_box(&results);
                        stop = start.elapsed();
                    }
                    if last {
                        finals = results;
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
                    for result in &finals {
                        check(result)?;
                    }
                    break;
                }
            }
            eprintln!("statistical {scale} x{copies} round {round} {lane} done");
            rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                "distribution": distribution(times)}));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "statistical-outliers",
            "scale": scale, "copies": copies, "neighbors": 8, "points": points.len(),
            "warmups": WARMUPS, "samples": samples, "rounds": rounds,
            "rechecked_samples": rechecks.get().0, "threshold_rechecks": rechecks.get().1,
            "exact_threshold": rechecks.get().2,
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
