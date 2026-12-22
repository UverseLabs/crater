//! Development screen, not certified competitor-matrix evidence.
//!
//! `point-to-plane-icp-gpu-screen SCALE COPIES SAMPLES MAX_SAMPLES [WARMUPS]`:
//! point-to-plane ICP of a deformed sphere stretched to an ellipsoid (SCALE =
//! small | medium | huge | giant, with analytic ellipsoid vertex normals),
//! moved by a 6° rotation and a translation, back onto the target, for
//! COPIES independent registrations, with MAX_SAMPLES evenly sampled source
//! points (`all` for every vertex) and otherwise default options (up to 50
//! iterations, trim 0.9, Huber 0.05, vertex normals preferred). Lanes:
//!
//! - `cpu` (cpu-only): `register_points_point_to_plane_prepared`
//!   (certified f64 closest points, 16 threads) per registration;
//! - `gpu` (gpu-cpu): `GpuPreparedPointToPlaneIcp::submit` for every registration,
//!   then each finished: every iteration in one submission and one
//!   readback, result on the host;
//! - `gpu-resident` (gpu-only): `submit_resident` for every registration,
//!   clock stopped at the completion fences (downloaded after the clock);
//! - ×N only, `gpu-batch` (gpu-cpu) and `gpu-batch-resident` (gpu-only):
//!   one batch of the N registrations against one prepared mesh, every
//!   iteration's dispatches serving all of them.
//!
//! Warmup of at least WARMUPS (default 5) calls and 500 ms, two lane orders;
//! the last call of each lane must agree with the CPU transform within 1e-4
//! with the same termination and iteration count.
//! `CRATER_ICP_EXPORT=PATH` writes the fixture for the Trueform screen
//! (`TICP`: vertex and source counts, target vertices, target normals,
//! source points, f32) and exits. `CRATER_ICP_MAX_ITERATIONS` caps the
//! iterations (default 50); `CRATER_SCREEN_THREADS` sets the pool size
//! (default 16).
use std::{error::Error, hint::black_box, time::Instant};

use crater::gpu_asset::GpuMeshDevice;
use crater::registration::{
    PointToPlaneIcpOptions, PreparedRegistrationSurface, RigidIcpOptions,
    register_points_point_to_plane_prepared,
};
use crater::{Mat4, Mesh, MeshAttributes, Quat, Vec3, primitives};
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const WARMUPS: usize = 5;
const WARMUP_TIME: std::time::Duration = std::time::Duration::from_millis(500);

fn distribution(samples: Vec<f64>) -> Value {
    let mut ordered = samples.clone();
    ordered.sort_by(f64::total_cmp);
    let quantile = |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    json!({"median_ms": quantile(0.5), "p95_ms": quantile(0.95), "p99_ms": quantile(0.99)})
}

fn ellipsoid(segments: u32, rings: u32) -> Result<Mesh> {
    let mesh = primitives::deformed_sphere(1.0, segments, rings)?;
    let axes = Vec3::new(1.4, 0.75, 1.1);
    let vertices: Vec<[f32; 3]> = mesh
        .vertices()
        .iter()
        .map(|&p| (Vec3::from(p) * axes).to_array())
        .collect();
    let normals = vertices
        .iter()
        .map(|&p| (Vec3::from(p) / (axes * axes)).normalize().to_array())
        .collect();
    Ok(Mesh::new_with_attributes(
        vertices,
        mesh.triangles().to_vec(),
        MeshAttributes {
            normals: Some(normals),
            ..MeshAttributes::default()
        },
        None,
    )?)
}

fn export(path: &str, target: &Mesh, normals: &[[f32; 3]], source: &[Vec3]) -> Result<()> {
    let mut bytes = b"TICP".to_vec();
    bytes.extend((target.vertex_count() as u32).to_le_bytes());
    bytes.extend((source.len() as u32).to_le_bytes());
    let mut floats = |values: &mut dyn Iterator<Item = f32>| {
        for value in values {
            bytes.extend(value.to_le_bytes());
        }
    };
    floats(&mut target.vertices().iter().flatten().copied());
    floats(&mut normals.iter().flatten().copied());
    floats(&mut source.iter().flat_map(|p| p.to_array()));
    std::fs::write(path, bytes)?;
    Ok(())
}

/// Pool threads: `CRATER_SCREEN_THREADS` (default 16; MeshLib's TBB arena
/// uses all 32 logical processors of the host).
fn screen_threads() -> usize {
    std::env::var("CRATER_SCREEN_THREADS").map_or(16, |value| value.parse().expect("thread count"))
}

/// `CRATER_ICP_MAX_ITERATIONS` (default 50): the iteration cap, e.g. 3 to
/// match the iterations MeshLib's native ICP ran on these fixtures.
fn maximum_iterations() -> usize {
    std::env::var("CRATER_ICP_MAX_ITERATIONS").map_or(50, |value| value.parse().expect("iterations"))
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (scale, copies, samples, maximum, warmup_calls) = match args.as_slice() {
        [scale, copies, samples, maximum] => {
            (scale, copies.parse()?, samples.parse()?, maximum, WARMUPS)
        }
        [scale, copies, samples, maximum, warmups] => (
            scale,
            copies.parse()?,
            samples.parse()?,
            maximum,
            warmups.parse()?,
        ),
        _ => {
            return Err(
                "usage: point-to-plane-icp-gpu-screen SCALE COPIES SAMPLES MAX_SAMPLES [WARMUPS]"
                    .into(),
            );
        }
    };
    let (copies, samples): (usize, usize) = (copies, samples);
    let maximum_samples = if maximum == "all" {
        None
    } else {
        Some(maximum.parse()?)
    };
    let (segments, rings) = match scale.as_str() {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        _ => return Err("scale must be small|medium|huge|giant".into()),
    };
    rayon::ThreadPoolBuilder::new()
        .num_threads(screen_threads())
        .build_global()?;
    let target = ellipsoid(segments, rings)?;
    let moved = Mat4::from_rotation_translation(
        Quat::from_axis_angle(Vec3::new(0.3, 1.0, 0.2).normalize(), 6f32.to_radians()),
        Vec3::new(0.04, -0.03, 0.02),
    );
    let source: Vec<Vec3> = target
        .vertices()
        .iter()
        .map(|&p| moved.transform_point3(Vec3::from(p)))
        .collect();
    if let Ok(path) = std::env::var("CRATER_ICP_EXPORT") {
        let normals = target.attributes().normals.clone().unwrap_or_default();
        return export(&path, &target, &normals, &source);
    }
    let options = PointToPlaneIcpOptions {
        rigid: RigidIcpOptions {
            maximum_samples,
            maximum_iterations: maximum_iterations(),
            ..Default::default()
        },
        ..Default::default()
    };
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let cpu: Vec<_> = (0..copies)
        .map(|_| PreparedRegistrationSurface::new(&target))
        .collect::<std::result::Result<_, _>>()?;
    let mut gpu = (0..copies)
        .map(|_| -> Result<_> {
            Ok(device
                .prepare_mesh_query(&target)?
                .prepare_point_to_plane_icp(
                    target.attributes().normals.as_deref(),
                    &source,
                    options,
                )?)
        })
        .collect::<Result<Vec<_>>>()?;
    let reference = register_points_point_to_plane_prepared(&source, &cpu[0], options)?;
    let check = |transform: Mat4, termination, iterations: usize| -> Result<()> {
        let angle = Quat::from_mat4(&transform)
            .normalize()
            .angle_between(Quat::from_mat4(&reference.transform).normalize());
        let offset = (transform.w_axis - reference.transform.w_axis).length();
        if angle > 1.0e-4
            || offset > 1.0e-4
            || termination != reference.termination
            || iterations != reference.iterations.len()
        {
            return Err(format!(
                "result differs: angle {angle} offset {offset} {termination:?} {iterations}"
            )
            .into());
        }
        Ok(())
    };
    // ×N: also one batch of every registration in one submission.
    let batch_query = device.prepare_mesh_query(&target)?;
    let sources = vec![source.as_slice(); copies];
    let mut batch = batch_query.prepare_point_to_plane_icp_batch(
            target.attributes().normals.as_deref(),
            &sources,
            options,
        )?;
    let lanes: Vec<&str> = if copies > 1 {
        vec!["cpu", "gpu", "gpu-resident", "gpu-batch", "gpu-batch-resident"]
    } else {
        vec!["cpu", "gpu", "gpu-resident"]
    };
    let lanes: Vec<&str> = match std::env::var("CRATER_SCREEN_LANES") {
        Ok(only) => lanes.into_iter().filter(|lane| only.split(',').any(|o| o == *lane)).collect(),
        Err(_) => lanes,
    };
    let reversed: Vec<&str> = lanes.iter().rev().copied().collect();
    let mut rounds = Vec::new();
    // `CRATER_SCREEN_RESULTS=1`: every lane's last results, printed
    // with `{:?}` (shortest round-trip floats), so two builds can be
    // compared bit for bit.
    let dump = std::env::var("CRATER_SCREEN_RESULTS").is_ok_and(|value| value == "1");
    let mut dumped = Vec::new();
    for (round, order) in [lanes.clone(), reversed].into_iter().enumerate() {
        for lane in order {
            let mut times = Vec::with_capacity(samples);
            let warm_start = Instant::now();
            let mut warmups = 0usize;
            let mut first = None;
            loop {
                let warming = warmups < warmup_calls || warm_start.elapsed() < WARMUP_TIME;
                let last = !warming && times.len() + 1 == samples;
                let start = Instant::now();
                let mut results = Vec::with_capacity(copies);
                // GPU-only lanes stop the clock at the completion fence and
                // download afterwards (for the check).
                let mut fence = None;
                if lane == "gpu-resident" {
                    let mut runs = gpu
                        .iter_mut()
                        .map(|prepared| prepared.submit_resident())
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    for run in &mut runs {
                        pollster::block_on(run.wait())?;
                    }
                    fence = Some(start.elapsed());
                    for run in runs {
                        let result = pollster::block_on(run.download())?;
                        if dump && last {
                            dumped.push(format!("{lane} {round}: {result:?}"));
                        }
                        results.push((result.transform, result.termination, result.iterations.len()));
                    }
                } else if lane == "gpu-batch-resident" {
                    let mut run = batch.submit_resident()?;
                    pollster::block_on(run.wait())?;
                    fence = Some(start.elapsed());
                    for result in pollster::block_on(run.download_point_to_plane())? {
                        let result = result?;
                        results.push((result.transform, result.termination, result.iterations.len()));
                    }
                } else if lane == "cpu" {
                    for surface in &cpu {
                        let result =
                            register_points_point_to_plane_prepared(&source, surface, options)?;
                        results.push((
                            result.transform,
                            result.termination,
                            result.iterations.len(),
                        ));
                    }
                } else if lane == "gpu-batch" {
                    for result in pollster::block_on(batch.run())? {
                        let result = result?;
                        results.push((
                            result.transform,
                            result.termination,
                            result.iterations.len(),
                        ));
                    }
                } else {
                    // Every registration in flight, then each finished.
                    let runs = gpu
                        .iter_mut()
                        .map(|prepared| prepared.submit())
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    for run in runs {
                        let result = pollster::block_on(run.finish())?;
                        if dump && last {
                            dumped.push(format!("{lane} {round}: {result:?}"));
                        }
                        results.push((
                            result.transform,
                            result.termination,
                            result.iterations.len(),
                        ));
                    }
                }
                black_box(&results);
                let elapsed = fence.unwrap_or_else(|| start.elapsed()).as_secs_f64() * 1000.0;
                first.get_or_insert(elapsed);
                if warming {
                    warmups += 1;
                } else {
                    times.push(elapsed);
                }
                if last {
                    for &(transform, termination, iterations) in &results {
                        check(transform, termination, iterations)?;
                    }
                    break;
                }
            }
            eprintln!("point-to-plane {scale} {maximum} x{copies} round {round} {lane} done");
            rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                "distribution": distribution(times)}));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "point-to-plane-icp",
            "scale": scale, "copies": copies, "maximum_samples": maximum,
            "sampled_points": reference.sampled_point_count,
            "triangles": target.triangle_count(),
            "iterations": reference.iterations.len(),
            "termination": format!("{:?}", reference.termination),
            "warmups": warmup_calls, "samples": samples, "rounds": rounds,
            "maximum_iterations": options.rigid.maximum_iterations,
            "threads": rayon::current_num_threads(),
            "results": dumped,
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
