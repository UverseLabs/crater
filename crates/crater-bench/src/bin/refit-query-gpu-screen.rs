//! Development screen, not certified competitor-matrix evidence.
//!
//! `refit-query-gpu-screen OP SCALE COPIES SAMPLES` with OP = closest |
//! signed-even-odd | raycast and SCALE = small | medium | huge | giant
//! (deformed spheres). A moving-mesh frame: every call takes the next of 8
//! precomputed deformations, updates every position, then runs 4096 queries
//! per member; results end resident on the GPU.
//!
//! - `cpu-upload`: `RefittableMeshQuery::update_all_positions` (its sparse
//!   refit or rebuild policy), the CPU batch, upload, then wait;
//! - `gpu-group`: `GpuRefittableMeshQuery::update_positions` (upload plus
//!   GPU refit) per member, then one query submission for all members.
//!
//! Warmup of at least 20 calls and 500 ms, two lane orders. The last call of
//! each lane is checked against a fresh CPU `MeshQuery` of that frame.
use std::{error::Error, hint::black_box, time::Instant};

use crater::{
    FillRule, GpuPreparedClosestPointBatch, GpuPreparedFirstHitRayBatch, GpuRefittableMeshQuery,
    Mesh, MeshQuery, Ray, RefittableMeshQuery, Vec3, gpu_asset::GpuMeshDevice, primitives,
};
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const WARMUPS: usize = 20;
const WARMUP_TIME: std::time::Duration = std::time::Duration::from_millis(500);
const FRAMES: usize = 8;
const QUERIES: usize = 4096;

fn distribution(samples: Vec<f64>) -> Value {
    let mut ordered = samples.clone();
    ordered.sort_by(f64::total_cmp);
    let quantile = |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    json!({"median_ms": quantile(0.5), "p95_ms": quantile(0.95), "p99_ms": quantile(0.99)})
}

fn frame_positions(mesh: &Mesh, frame: usize) -> Vec<[f32; 3]> {
    let phase = frame as f32 * 0.7;
    mesh.vertices()
        .iter()
        .map(|&[x, y, z]| {
            let s = 1.0 + 0.15 * (3.0 * x + phase).sin() * (2.0 * z - phase).cos();
            [x * s, y * (1.0 + 0.1 * phase.sin()), z * s]
        })
        .collect()
}

enum Output {
    Distances(Vec<f32>),
    Hits(Vec<Option<f32>>),
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [op, scale, copies, samples] = args.as_slice() else {
        return Err("usage: refit-query-gpu-screen OP SCALE COPIES SAMPLES".into());
    };
    let (copies, samples): (usize, usize) = (copies.parse()?, samples.parse()?);
    let (segments, rings) = match scale.as_str() {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        _ => return Err("scale must be small|medium|huge|giant".into()),
    };
    if !["closest", "signed-even-odd", "raycast"].contains(&op.as_str()) {
        return Err("op must be closest|signed-even-odd|raycast".into());
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build_global()?;
    let mesh = primitives::deformed_sphere(1.0, segments, rings)?;
    let frames: Vec<_> = (0..FRAMES).map(|f| frame_positions(&mesh, f)).collect();
    let mut seed = 0x9e37_79b9u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    };
    let points: Vec<Vec3> = (0..QUERIES)
        .map(|_| Vec3::new(next(), next(), next()) * 3.0)
        .collect();
    let rays: Vec<(Ray, f32)> = points
        .iter()
        .map(|&p| (Ray::new(p, -p.normalize_or(Vec3::Z)).expect("finite"), 10.0))
        .collect();
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let mut cpu: Vec<_> = (0..copies)
        .map(|_| RefittableMeshQuery::new(&mesh))
        .collect::<std::result::Result<_, _>>()?;
    let mut gpu: Vec<GpuRefittableMeshQuery> = (0..copies)
        .map(|_| device.prepare_refittable_mesh_query(&mesh))
        .collect::<std::result::Result<_, _>>()?;
    let signed = op == "signed-even-odd";
    let mut closest: Vec<GpuPreparedClosestPointBatch> = Vec::new();
    let mut ray_batches: Vec<GpuPreparedFirstHitRayBatch> = Vec::new();
    for query in &gpu {
        if op == "raycast" {
            ray_batches.push(query.query().prepare_first_hit_rays(&rays)?);
        } else if signed {
            closest.push(
                query
                    .query()
                    .prepare_signed_distances(&points, FillRule::EvenOdd)?,
            );
        } else {
            closest.push(query.query().prepare_closest_points(&points)?);
        }
    }
    let mut frame = 0usize;
    let mut rounds = Vec::new();
    let lanes = ["cpu-upload", "gpu-group"];
    for (round, order) in [lanes, [lanes[1], lanes[0]]].into_iter().enumerate() {
        for lane in order {
            let mut times = Vec::with_capacity(samples);
            let warm_start = Instant::now();
            let mut warmups = 0usize;
            let mut first = None;
            loop {
                let warming = warmups < WARMUPS || warm_start.elapsed() < WARMUP_TIME;
                let last = !warming && times.len() + 1 == samples;
                frame = (frame + 1) % FRAMES;
                let positions = &frames[frame];
                let start = Instant::now();
                // Timing ends before the last call's verification download.
                let mut stop = None;
                let mut finals: Vec<Output> = Vec::new();
                if lane == "cpu-upload" {
                    for query in cpu.iter_mut() {
                        query.update_all_positions(positions)?;
                    }
                    if op == "raycast" {
                        let results: Vec<_> =
                            cpu.iter().map(|q| q.raycast_max_batch(&rays)).collect();
                        let mut outputs = Vec::new();
                        for (batch, result) in ray_batches.iter_mut().zip(&results) {
                            outputs.push(batch.upload_cpu_hits_resident(result)?);
                        }
                        for output in outputs.iter_mut() {
                            pollster::block_on(output.wait_retain())?;
                        }
                        black_box(&outputs);
                        stop.get_or_insert(start.elapsed());
                        if last {
                            for output in outputs {
                                let hits = pollster::block_on(output.download())?;
                                finals.push(Output::Hits(
                                    hits.iter().map(|h| h.map(|h| h.distance)).collect(),
                                ));
                            }
                        }
                    } else {
                        let results: Vec<Vec<f32>> = cpu
                            .iter()
                            .map(|q| {
                                if signed {
                                    q.signed_distances(&points, FillRule::EvenOdd)
                                } else {
                                    q.closest_points(&points)
                                        .iter()
                                        .map(|c| c.distance_squared.sqrt())
                                        .collect()
                                }
                            })
                            .collect();
                        let mut outputs = Vec::new();
                        for (batch, result) in closest.iter_mut().zip(&results) {
                            outputs.push(batch.upload_cpu_signed_distances_resident(result)?);
                        }
                        for output in outputs.iter_mut() {
                            pollster::block_on(output.wait_retain())?;
                        }
                        black_box(&outputs);
                        stop.get_or_insert(start.elapsed());
                        if last {
                            for output in outputs {
                                finals.push(Output::Distances(pollster::block_on(
                                    output.download_signed_distances(),
                                )?));
                            }
                        }
                    }
                } else {
                    for query in gpu.iter_mut() {
                        query.update_positions(positions)?;
                    }
                    if op == "raycast" {
                        let mut group = GpuPreparedFirstHitRayBatch::raycast_first_resident_group(
                            ray_batches.iter_mut(),
                        )?;
                        pollster::block_on(group.wait_retain())?;
                        black_box(&group);
                        stop.get_or_insert(start.elapsed());
                        if last {
                            for hits in pollster::block_on(group.download_all())? {
                                finals.push(Output::Hits(
                                    hits.iter().map(|h| h.map(|h| h.distance)).collect(),
                                ));
                            }
                        }
                    } else {
                        let mut group = GpuPreparedClosestPointBatch::project_resident_group(
                            closest.iter_mut(),
                        )?;
                        pollster::block_on(group.wait_retain())?;
                        black_box(&group);
                        stop.get_or_insert(start.elapsed());
                        if last {
                            for output in pollster::block_on(group.download_all())? {
                                finals.push(Output::Distances(
                                    crater::gpu_mesh_query::signed_distances(&output),
                                ));
                            }
                        }
                    }
                }
                let elapsed = stop.unwrap_or_else(|| start.elapsed()).as_secs_f64() * 1000.0;
                first.get_or_insert(elapsed);
                if warming {
                    warmups += 1;
                } else {
                    times.push(elapsed);
                }
                if last {
                    let reference =
                        MeshQuery::new(&Mesh::new(positions.clone(), mesh.triangles().to_vec())?);
                    check(&reference, op, &points, &rays, &finals)?;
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
            "kind": "development-screen-not-certified", "op": format!("refit-{op}"),
            "scale": scale, "copies": copies, "queries_per_member": QUERIES,
            "vertices": mesh.vertex_count(), "triangles": mesh.triangle_count(),
            "warmups": WARMUPS, "samples": samples, "rounds": rounds,
        }))?
    );
    Ok(())
}

fn check(
    reference: &MeshQuery,
    op: &str,
    points: &[Vec3],
    rays: &[(Ray, f32)],
    finals: &[Output],
) -> Result<()> {
    let close = |a: f32, b: f32| (a - b).abs() <= 1.0e-4 * a.abs().max(b.abs()).max(1.0);
    for output in finals {
        match output {
            Output::Hits(hits) => {
                for (expected, actual) in reference.raycast_max_batch(rays).iter().zip(hits) {
                    match (expected, actual) {
                        (None, None) => {}
                        (Some(e), Some(a)) if close(e.distance, *a) => {}
                        _ => {
                            return Err(
                                format!("ray hit differs: {expected:?} vs {actual:?}").into()
                            );
                        }
                    }
                }
            }
            Output::Distances(distances) => {
                let expected: Vec<f32> = if op == "signed-even-odd" {
                    reference.signed_distances(points, FillRule::EvenOdd)
                } else {
                    reference
                        .closest_projections(points)
                        .iter()
                        .map(|c| c.distance_squared.sqrt())
                        .collect()
                };
                let mut sign_differences = 0;
                for (&e, &a) in expected.iter().zip(distances) {
                    if !close(e.abs(), a.abs()) {
                        return Err(format!("distance differs: {e} vs {a}").into());
                    }
                    if e.abs().max(a.abs()) > 1.0e-6 && e.is_sign_negative() != a.is_sign_negative()
                    {
                        sign_differences += 1;
                    }
                }
                // f32 parity can split on a ray within f32 error of an edge
                // (GPU_SIGNED_DISTANCE_SCREEN.md); more than one per batch is
                // a defect.
                if sign_differences > 1 {
                    return Err(format!("{sign_differences} sign differences").into());
                }
            }
        }
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}
