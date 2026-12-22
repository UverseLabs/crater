//! Development screen, not certified competitor-matrix evidence.
//!
//! `normals-gpu-screen SCALE COPIES SAMPLES K`: PCA point normals (K nearest
//! others, canonical orientation) of the SCALE = small | medium | huge |
//! giant deformed sphere's vertex cloud, for COPIES clouds. Lanes:
//!
//! - `cpu-only`: `PointCloud::estimate_normals`, normals in host memory;
//! - `gpu-only`: every member's `estimate_on_gpu` submitted, then each
//!   fence waited; the normals stay on the GPU (downloaded after the clock
//!   for the check);
//! - `gpu-cpu`: every member's estimation submitted, then each downloaded
//!   to host memory inside the clock.
//!
//! Warmup of at least 20 calls and 500 ms, two lane orders; the last call
//! must agree with the CPU: at most 1 sample in 1000 may differ in quality or
//! direction (k-th-distance ties, orientation ties).
// The competitors' runners allocate with mimalloc (Trueform's own, MeshLib's
// packaged one). With the Windows system heap every large fresh output is
// mapped and faulted in again per call, which the lanes that return an owned
// result would pay and the competitors would not.
#[cfg(windows)]
#[global_allocator]
static GLOBAL_ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::{error::Error, hint::black_box, time::Instant};

use crater::gpu_asset::GpuMeshDevice;
use crater::pointcloud::PointCloud;
use crater::pointcloud::{NormalEstimationOptions, NormalOrientation, NormalQuality};
use crater::{GpuEstimatedNormal, GpuPreparedNormalEstimation, Vec3, primitives};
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
        return Err("usage: normals-gpu-screen SCALE COPIES SAMPLES K".into());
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
    let options = NormalEstimationOptions {
        neighbor_count: k,
        orientation: NormalOrientation::Canonical,
    };
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let clouds: Vec<_> = (0..copies)
        .map(|_| PointCloud::new(points.clone()))
        .collect::<std::result::Result<_, _>>()?;
    let mut batches: Vec<GpuPreparedNormalEstimation> = clouds
        .iter()
        .map(|cloud| -> Result<_> {
            Ok(device
                .prepare_point_cloud_query(cloud)?
                .prepare_normal_estimation(cloud, k)?)
        })
        .collect::<Result<_>>()?;
    let reference = clouds[0].estimate_normals(options)?;
    let check = |normals: &Vec<GpuEstimatedNormal>| -> Result<()> {
        // Ties at the k-th neighbor distance (f32 here, f64 on the CPU) and
        // canonical-orientation ties in near-degenerate neighborhoods may
        // differ: at most one sample in 1000.
        let differing = reference
            .samples
            .iter()
            .zip(normals)
            .filter(|(e, a)| {
                e.quality != a.quality
                    || (e.quality == NormalQuality::Valid && e.normal.dot(a.normal) <= 1.0 - 1.0e-4)
            })
            .count();
        if differing * 1000 > normals.len() {
            return Err(format!("{differing} normals differ from the CPU").into());
        }
        Ok(())
    };
    let lanes = ["cpu-only", "gpu-only", "gpu-cpu"];
    let mut rounds = Vec::new();
    for (round, order) in [lanes, [lanes[2], lanes[1], lanes[0]]].into_iter().enumerate() {
        for lane in order {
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
                if lane == "gpu-only" {
                    let mut outputs = Vec::with_capacity(copies);
                    for batch in batches.iter_mut() {
                        outputs.push(batch.estimate_on_gpu(NormalOrientation::Canonical)?);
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
                } else if lane == "cpu-only" {
                    let results: Vec<_> = clouds
                        .iter()
                        .map(|cloud| cloud.estimate_normals(options))
                        .collect::<std::result::Result<_, _>>()?;
                    black_box(&results);
                    stop = start.elapsed();
                } else {
                    let mut outputs = Vec::with_capacity(copies);
                    for batch in batches.iter_mut() {
                        outputs.push(batch.estimate_resident(NormalOrientation::Canonical)?);
                    }
                    let mut results = Vec::with_capacity(copies);
                    for output in outputs {
                        results.push(pollster::block_on(output.download())?);
                    }
                    black_box(&results);
                    stop = start.elapsed();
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
            eprintln!("normals {scale} x{copies} round {round} {lane} done");
            rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                "distribution": distribution(times)}));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "pointcloud-normals",
            "scale": scale, "copies": copies, "neighbors": k, "points": points.len(),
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
