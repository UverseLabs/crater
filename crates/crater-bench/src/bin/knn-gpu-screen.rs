//! Development screen, not certified competitor-matrix evidence.
//!
//! `knn-gpu-screen SCALE COPIES SAMPLES K`: the K nearest samples of 4096
//! queries in a point cloud of the SCALE = small | medium | huge | giant
//! deformed sphere's vertices, for COPIES independent clouds. Lanes (rows
//! resident on the GPU unless stated):
//!
//! - `cpu-only`: `PointCloud::knn_batch` per member, rows in host memory;
//! - `gpu`: every member's batch submitted, then each waited;
//! - `gpu-group`: every member's batch in one submission
//!   (`knn_resident_group`), one wait;
//! - `gpu-cpu`: every member's rows emitted to host memory inside the clock
//!   (x1: `knn_resident` + `download_rows`; x10: the group +
//!   `download_all_rows`, one flat allocation per member).
//!
//! Warmup of at least 20 calls and 500 ms, two lane orders; timing ends
//! before the verification, which requires every rank's distance within
//! 1e-5 (relative) of the CPU.
use std::{error::Error, hint::black_box, time::Instant};

use crater::gpu_asset::GpuMeshDevice;
use crater::pointcloud::{PointCloud, PointProjection};
use crater::{GpuPreparedPointCloudKnnBatch, Vec3, primitives};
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
    let [scale, copies, samples, k] = args.as_slice() else {
        return Err("usage: knn-gpu-screen SCALE COPIES SAMPLES K".into());
    };
    let (copies, samples, k): (usize, usize, usize) =
        (copies.parse()?, samples.parse()?, k.parse()?);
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
    let mut seed = 0x9e37_79b9u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    };
    let queries: Vec<Vec3> = (0..4096)
        .map(|_| Vec3::new(next(), next(), next()) * 2.4)
        .collect();
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let clouds: Vec<_> = (0..copies)
        .map(|_| PointCloud::new(points.clone()))
        .collect::<std::result::Result<_, _>>()?;
    let mut batches: Vec<GpuPreparedPointCloudKnnBatch> = clouds
        .iter()
        .map(|cloud| -> Result<_> {
            Ok(device
                .prepare_point_cloud_query(cloud)?
                .prepare_knn(&queries, k)?)
        })
        .collect::<Result<_>>()?;
    let reference = clouds[0].knn_batch(&queries, k)?;
    if let Ok(path) = std::env::var("CRATER_KNN_DUMP") {
        // Competitor input (`trueform_knn_bench`): "KNN1", u32 points,
        // queries and k, f32 xyz points and queries, then k (u32 index, f32
        // squared distance) reference entries per query.
        let mut bytes = b"KNN1".to_vec();
        for count in [points.len(), queries.len(), k] {
            bytes.extend((count as u32).to_le_bytes());
        }
        for p in points.iter().chain(&queries) {
            for c in p.to_array() {
                bytes.extend(c.to_le_bytes());
            }
        }
        for row in &reference {
            for rank in 0..k {
                let (index, distance) = row
                    .get(rank)
                    .map_or((u32::MAX, f32::INFINITY), |n| {
                        (n.index, n.distance_squared as f32)
                    });
                bytes.extend(index.to_le_bytes());
                bytes.extend(distance.to_le_bytes());
            }
        }
        std::fs::write(path, bytes)?;
        return Ok(());
    }
    let check = |rows: &[Vec<PointProjection>]| -> Result<()> {
        for (e, a) in reference.iter().zip(rows) {
            if e.len() != a.len()
                || e.iter().zip(a).any(|(en, an)| {
                    (en.distance_squared - f64::from(an.distance_squared)).abs()
                        > 1.0e-5 * en.distance_squared.max(1.0e-6)
                })
            {
                return Err("kNN distances differ from the CPU".into());
            }
        }
        Ok(())
    };
    let lanes = ["cpu-only", "gpu", "gpu-group", "gpu-cpu"];
    let mut rounds = Vec::new();
    // `CRATER_KNN_GPU_ONLY=1` skips the CPU lane (kernel screens).
    let gpu_only = std::env::var("CRATER_KNN_GPU_ONLY").is_ok_and(|v| v == "1");
    for (round, order) in [lanes, [lanes[3], lanes[2], lanes[1], lanes[0]]].into_iter().enumerate() {
        for lane in order {
            if gpu_only && lane == "cpu-only" {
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
                    // The CPU fallback's rows in host memory (no upload).
                    let results: Vec<_> = clouds
                        .iter()
                        .map(|cloud| cloud.knn_batch(&queries, k))
                        .collect::<std::result::Result<_, _>>()?;
                    black_box(&results);
                    stop = start.elapsed();
                    if last {
                        for rows in results {
                            finals.push(
                                rows.into_iter()
                                    .map(|row| {
                                        row.into_iter()
                                            .map(|n| PointProjection {
                                                index: n.index,
                                                distance_squared: n.distance_squared as f32,
                                            })
                                            .collect()
                                    })
                                    .collect(),
                            );
                        }
                    }
                } else if lane == "gpu-cpu" {
                    // Every member's rows emitted to host memory inside the
                    // clock: one batch and its download (x1), or one group
                    // submission and `download_all`.
                    let outputs = if copies == 1 {
                        vec![pollster::block_on(batches[0].knn_resident()?.download_rows())?]
                    } else {
                        let group =
                            GpuPreparedPointCloudKnnBatch::knn_resident_group(batches.iter_mut())?;
                        pollster::block_on(group.download_all_rows())?
                    };
                    black_box(&outputs);
                    stop = start.elapsed();
                    if last {
                        finals = outputs
                            .iter()
                            .map(|rows| (0..rows.len()).map(|q| rows.row(q).to_vec()).collect())
                            .collect();
                    }
                } else if lane == "gpu-group" {
                    let mut group =
                        GpuPreparedPointCloudKnnBatch::knn_resident_group(batches.iter_mut())?;
                    pollster::block_on(group.wait_retain())?;
                    black_box(&group);
                    stop = start.elapsed();
                    if last {
                        finals = pollster::block_on(group.download_all())?;
                    }
                } else {
                    let mut outputs = Vec::with_capacity(copies);
                    for batch in batches.iter_mut() {
                        outputs.push(batch.knn_resident()?);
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
                    for rows in &finals {
                        check(rows)?;
                    }
                    break;
                }
            }
            eprintln!("knn {scale} x{copies} round {round} {lane} done");
            rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                "distribution": distribution(times)}));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "pointcloud-knn",
            "scale": scale, "copies": copies, "k": k, "points": points.len(),
            "queries": queries.len(), "warmups": WARMUPS, "samples": samples, "rounds": rounds,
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
