//! Development screen, not certified competitor-matrix evidence.
//!
//! `angle-defect-gpu-screen SCALE COPIES SAMPLES`: interior Gaussian angle
//! defects of every vertex of COPIES deformed spheres (SCALE = small | medium
//! | huge | giant). Three lanes (the user's three-lane protocol, 2026-11-07):
//!
//! - `cpu-only`: `PreparedInteriorAngleDefects::sample` (f64, prepared once
//!   per member, the MeshLib comparison contract) per member, on the host;
//! - `gpu-cpu`: every member's pass submitted, then each downloaded (f32 per
//!   vertex) into host memory, back-to-back calls;
//! - `gpu-only`: every member's pass submitted, then each waited (resident;
//!   the clock stops at the fence).
//!
//! `first_ms` is the first call of round 0 (one hit); `sustained_ms` is the
//! wall time of the measured back-to-back stream divided by its calls.
//! Warmup of at least 20 calls and 500 ms, two lane orders; resident timing
//! ends before the verification download. Verification requires every
//! defect within 1e-6 + 5e-8 per incident corner of the CPU.
// The competitors' runners allocate with mimalloc (Trueform's own, MeshLib's
// packaged one). With the Windows system heap every large fresh output is
// mapped and faulted in again per call, which the lanes that return an owned
// result would pay and the competitors would not.
#[cfg(windows)]
#[global_allocator]
static GLOBAL_ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::{error::Error, hint::black_box, time::Instant};

use crater::curvature::PreparedInteriorAngleDefects;
use crater::gpu_asset::GpuMeshDevice;
use crater::gpu_curvature::GpuPreparedAngleDefects;
use crater::primitives;
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const WARMUPS: usize = 20;
const WARMUP_TIME: std::time::Duration = std::time::Duration::from_millis(500);

fn distribution(samples: Vec<f64>) -> Value {
    let mut ordered = samples.clone();
    ordered.sort_by(f64::total_cmp);
    let quantile = |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    let mean = ordered.iter().sum::<f64>() / ordered.len() as f64;
    json!({"median_ms": quantile(0.5), "p95_ms": quantile(0.95), "p99_ms": quantile(0.99),
        "mean_ms": mean})
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [scale, copies, samples] = args.as_slice() else {
        return Err("usage: angle-defect-gpu-screen SCALE COPIES SAMPLES".into());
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
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let assets: Vec<_> = (0..copies)
        .map(|_| device.prepare_mesh(&mesh))
        .collect::<std::result::Result<_, _>>()?;
    let mut gpu: Vec<GpuPreparedAngleDefects> = assets
        .iter()
        .map(|asset| device.prepare_angle_defects(asset))
        .collect::<std::result::Result<_, _>>()?;
    let meshes: Vec<_> = (0..copies).map(|_| mesh.clone()).collect();
    let cpu: Vec<_> = meshes
        .iter()
        .map(PreparedInteriorAngleDefects::new)
        .collect::<std::result::Result<_, _>>()?;
    let reference = cpu[0].sample();
    let mut corners = vec![0usize; mesh.vertex_count()];
    for triangle in mesh.triangles() {
        for &v in triangle {
            corners[v as usize] += 1;
        }
    }
    let check = |defects: &[f32]| -> Result<()> {
        for (vertex, (&c, &g)) in reference.iter().zip(defects).enumerate() {
            if (c - f64::from(g)).abs() > 1.0e-6 + 5.0e-8 * corners[vertex] as f64 {
                return Err(format!("vertex {vertex}: CPU {c}, GPU {g}").into());
            }
        }
        Ok(())
    };
    let lanes = ["cpu-only", "gpu-cpu", "gpu-only"];
    let reversed = ["gpu-only", "gpu-cpu", "cpu-only"];
    let mut rounds = Vec::new();
    for (round, order) in [lanes, reversed].into_iter().enumerate() {
        for lane in order {
            let mut times = Vec::with_capacity(samples);
            let warm_start = Instant::now();
            let mut warmups = 0usize;
            let mut first = None;
            let mut stream_start = None;
            let mut stream_wall = 0.0;
            loop {
                let warming = warmups < WARMUPS || warm_start.elapsed() < WARMUP_TIME;
                let last = !warming && times.len() + 1 == samples;
                let start = Instant::now();
                let stop;
                let mut finals = Vec::new();
                if lane == "cpu-only" {
                    let results: Vec<_> = cpu.iter().map(|prepared| prepared.sample()).collect();
                    black_box(&results);
                    stop = start.elapsed();
                } else if lane == "gpu-cpu" {
                    let mut outputs = Vec::with_capacity(copies);
                    for batch in gpu.iter_mut() {
                        outputs.push(batch.compute_resident()?);
                    }
                    for output in outputs {
                        finals.push(pollster::block_on(output.download())?);
                    }
                    black_box(&finals);
                    stop = start.elapsed();
                    if !last {
                        finals.clear();
                    }
                } else {
                    let mut outputs = Vec::with_capacity(copies);
                    for batch in gpu.iter_mut() {
                        outputs.push(batch.compute_resident()?);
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
                    let stream = *stream_start.get_or_insert(start);
                    stream_wall = (start + stop - stream).as_secs_f64() * 1000.0;
                    times.push(elapsed);
                }
                if last {
                    for defects in &finals {
                        check(defects)?;
                    }
                    break;
                }
            }
            eprintln!("angle defects {scale} x{copies} round {round} {lane} done");
            let calls = times.len();
            rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                "samples": calls, "sustained_ms": stream_wall / calls as f64,
                "distribution": distribution(times)}));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "interior-angle-defects",
            "scale": scale, "copies": copies, "vertices": mesh.vertex_count(),
            "warmups": WARMUPS, "samples": samples,
            "adapter": format!("{} ({:?})", device.adapter_name(), device.adapter_backend()),
            "protocol": "three-lanes-2026-11-07", "rounds": rounds,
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
