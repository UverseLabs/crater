//! Development screen, not certified competitor-matrix evidence.
//!
//! `reconstruction-screen SCALE COPIES SAMPLES [WARMUPS]`: prepared oriented
//! point-cloud reconstruction (`PreparedOrientedPointCloud::reconstruct`) of
//! the vertices of a deformed sphere with radial normals (SCALE = small |
//! medium | huge | giant; grid 32³ / 64³ / 96³ / 128³), for COPIES
//! independent prepared clouds per call. CPU only: reconstruction has no GPU
//! lane, so gpu-only and gpu-cpu are N/A. The output fingerprint and the
//! topology report identify the result for before/after comparisons.
use std::{error::Error, hint::black_box, time::Instant};

use crater::Vec3;
use crater::pointcloud_reconstruction::{
    OrientedPoint, PointCloudReconstructionOptions, PreparedOrientedPointCloud,
};
use crater::primitives;
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const WARMUP_TIME: std::time::Duration = std::time::Duration::from_millis(500);

fn distribution(samples: Vec<f64>) -> Value {
    let mut ordered = samples.clone();
    ordered.sort_by(f64::total_cmp);
    let quantile = |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    json!({"median_ms": quantile(0.5), "p95_ms": quantile(0.95), "p99_ms": quantile(0.99)})
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (scale, copies, samples, warmup_calls) = match args.as_slice() {
        [scale, copies, samples] => (scale, copies.parse()?, samples.parse()?, 3),
        [scale, copies, samples, warmups] => {
            (scale, copies.parse()?, samples.parse()?, warmups.parse()?)
        }
        _ => return Err("usage: reconstruction-screen SCALE COPIES SAMPLES [WARMUPS]".into()),
    };
    let (copies, samples, warmup_calls): (usize, usize, usize) = (copies, samples, warmup_calls);
    let (segments, rings, resolution) = match scale.as_str() {
        "small" => (32, 16, 32),
        "medium" => (160, 96, 64),
        "huge" => (512, 512, 96),
        "giant" => (1152, 1152, 128),
        _ => return Err("scale must be small|medium|huge|giant".into()),
    };
    rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build_global()?;
    let mesh = primitives::deformed_sphere(1.0, segments, rings)?;
    let points: Vec<OrientedPoint> = mesh
        .vertices()
        .iter()
        .map(|&p| {
            let position = Vec3::from(p);
            OrientedPoint::new(position, position.normalize_or_zero())
        })
        .collect();
    let options = PointCloudReconstructionOptions {
        resolution: [resolution; 3],
        ..PointCloudReconstructionOptions::default()
    };
    let prepared: Vec<_> = (0..copies)
        .map(|_| PreparedOrientedPointCloud::new(&points, options))
        .collect::<std::result::Result<_, _>>()?;
    let reference = prepared[0].reconstruct(options)?;
    let fingerprint = format!("{:?}", reference.mesh.fingerprint());
    let mut times = Vec::with_capacity(samples);
    let warm_start = Instant::now();
    let mut warmups = 0usize;
    let mut first = None;
    loop {
        let warming = warmups < warmup_calls || warm_start.elapsed() < WARMUP_TIME;
        let start = Instant::now();
        let mut results = Vec::with_capacity(copies);
        for cloud in &prepared {
            results.push(cloud.reconstruct(options)?);
        }
        black_box(&results);
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        first.get_or_insert(elapsed);
        if warming {
            warmups += 1;
        } else {
            times.push(elapsed);
        }
        if times.len() == samples {
            if results
                .iter()
                .any(|r| format!("{:?}", r.mesh.fingerprint()) != fingerprint)
            {
                return Err("result differs between calls".into());
            }
            break;
        }
    }
    let topology = &reference.topology;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "pointcloud-reconstruction",
            "lane": "cpu-only", "gpu_only": "N/A", "gpu_cpu": "N/A",
            "scale": scale, "copies": copies, "points": points.len(),
            "resolution": resolution,
            "output_vertices": reference.mesh.vertex_count(),
            "output_triangles": reference.mesh.triangle_count(),
            "fingerprint": fingerprint,
            "topology": format!("{topology:?}"),
            "warmups": warmups, "samples": samples, "first_ms": first,
            "distribution": distribution(times),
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
