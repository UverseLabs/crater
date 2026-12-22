//! Development screen: COPIES smoothing members in one GPU submission
//! (`GpuPreparedUniformSmoothing::smooth_resident_group`) against the CPU
//! fallback smoothing every member and uploading it to the same resident
//! format. Both lanes end with all results resident on the GPU. Lanes run in
//! both orders; each warms up for at least 20 calls and 500 ms. Not a
//! certified matrix producer.
//!
//! `gpu-smoothing-group-screen INPUT.obj PASSES COPIES SAMPLES`
use crater::gpu_asset::GpuMeshDevice;
use crater::{
    GpuPreparedUniformSmoothing, MeshSmoothingOptions, PreparedMeshSmoothing, SmoothingConstraint,
};
use crater_bench::feature_validation_io;
use serde_json::json;
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const WARMUPS: usize = 20;
const WARMUP_TIME: Duration = Duration::from_millis(500);

fn main() {
    if let Err(error) = pollster::block_on(run()) {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

fn quantiles(mut samples: Vec<f64>) -> [f64; 3] {
    samples.sort_by(f64::total_cmp);
    let at = |q: f64| samples[((samples.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    [at(0.5), at(0.95), at(0.99)]
}

async fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [input, passes, copies, samples] = args.as_slice() else {
        return Err("usage: gpu-smoothing-group-screen INPUT.obj PASSES COPIES SAMPLES".into());
    };
    let (passes, copies, samples): (u32, usize, usize) =
        (passes.parse()?, copies.parse()?, samples.parse()?);
    rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build_global()?;
    let mesh = feature_validation_io::topology_fixture_obj(&std::fs::read(input)?)?;
    let options = MeshSmoothingOptions {
        iterations: passes,
        boundary: SmoothingConstraint::Free,
        non_manifold: SmoothingConstraint::Free,
        orientation_conflict: SmoothingConstraint::Free,
        degenerate: SmoothingConstraint::Free,
        ..Default::default()
    };
    let device = GpuMeshDevice::request().await?;
    let cpu: Vec<_> = (0..copies)
        .map(|_| PreparedMeshSmoothing::new(&mesh))
        .collect();
    let mut gpu = Vec::with_capacity(copies);
    for _ in 0..copies {
        gpu.push(device.prepare_uniform_smoothing(&mesh).await?);
    }
    // Reference: one member smoothed alone on the GPU.
    let single = gpu[0].smooth_resident(passes)?.download().await?;
    let mut rounds = Vec::new();
    let mut first_calls = serde_json::Map::new();
    for (round, order) in [["cpu-upload", "gpu-group"], ["gpu-group", "cpu-upload"]]
        .into_iter()
        .enumerate()
    {
        for lane in order {
            let mut times = Vec::with_capacity(samples);
            let warm_start = Instant::now();
            let mut warmups = 0usize;
            let mut first = None;
            loop {
                let warming = warmups < WARMUPS || warm_start.elapsed() < WARMUP_TIME;
                let start = Instant::now();
                if lane == "cpu-upload" {
                    let results: Vec<_> = cpu
                        .iter()
                        .map(|prepared| prepared.smooth_positions(options))
                        .collect::<std::result::Result<_, _>>()?;
                    let mut residents = Vec::with_capacity(copies);
                    for (member, result) in gpu.iter_mut().zip(&results) {
                        residents.push(member.upload_positions_resident(result)?);
                    }
                    for resident in residents.iter_mut() {
                        resident.wait_retain().await?;
                    }
                } else {
                    let mut group =
                        GpuPreparedUniformSmoothing::smooth_resident_group(gpu.iter_mut(), passes)?;
                    group.wait_retain().await?;
                }
                let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                first.get_or_insert(elapsed);
                if warming {
                    warmups += 1;
                } else {
                    times.push(elapsed);
                    if times.len() == samples {
                        break;
                    }
                }
            }
            if round == 0 {
                first_calls.insert(lane.into(), json!(first));
            }
            let [median, p95, p99] = quantiles(times);
            rounds.push(json!({"round": round, "lane": lane,
                "median_ms": median, "p95_ms": p95, "p99_ms": p99}));
        }
    }
    // Validation: every group member equals the single-member GPU result
    // bit for bit.
    let outputs = GpuPreparedUniformSmoothing::smooth_resident_group(gpu.iter_mut(), passes)?
        .download_all()
        .await?;
    for (member, output) in outputs.iter().enumerate() {
        if output.len() != single.len()
            || output
                .iter()
                .flatten()
                .zip(single.iter().flatten())
                .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            return Err(format!("group member {member} differs from the single result").into());
        }
    }
    println!(
        "{}",
        serde_json::to_string(&json!({"vertices": mesh.vertex_count(), "passes": passes,
            "copies": copies, "samples": samples, "first_call_ms": first_calls,
            "rounds": rounds, "validation": "group-equals-single-bitwise"}))?
    );
    Ok(())
}
