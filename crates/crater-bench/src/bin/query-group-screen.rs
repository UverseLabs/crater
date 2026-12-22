//! Development screen, not certified competitor-matrix evidence.
//!
//! `query-group-screen OP SCALE COPIES SAMPLES` with OP = pointcloud | closest
//! | signed (OrientedSheet signed distance) | signed-even-odd | raycast and SCALE = small | medium | huge | giant (deformed spheres, as in
//! the neighborhood screen). Each of COPIES members has an independently
//! prepared source and 4096 deterministic queries. Lanes, all ending with the
//! results resident on the GPU:
//!
//! - `cpu-upload`: public CPU batch per member, upload every member, then wait;
//! - `gpu-separate`: one GPU submission and wait per member;
//! - `gpu-group`: one GPU submission for all members.
//!
//! 20 warmups per lane, two lane orders. The final timed output of every member
//! in every lane is downloaded and checked against the CPU result.
use std::{error::Error, hint::black_box, time::Instant};

use crater::{
    FillRule, GpuPreparedClosestPointBatch, GpuPreparedFirstHitRayBatch,
    GpuPreparedPointCloudClosestBatch, Mesh, MeshQuery, Ray, Vec3, gpu_asset::GpuMeshDevice,
    pointcloud::PointCloud, primitives,
};
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Queries per member: 4096 by default, `QUERY_GROUP_SCREEN_QUERIES` overrides.
fn queries_per_member() -> usize {
    std::env::var("QUERY_GROUP_SCREEN_QUERIES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(4096)
}
const WARMUPS: usize = 20;
const WARMUP_TIME: std::time::Duration = std::time::Duration::from_millis(500);

fn milliseconds(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn distribution(samples: Vec<f64>) -> Value {
    let mut ordered = samples.clone();
    ordered.sort_by(f64::total_cmp);
    let quantile = |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    json!({"median_ms": quantile(0.5), "p95_ms": quantile(0.95), "p99_ms": quantile(0.99),
        "samples_ms": samples})
}

/// Deterministic queries spread over (and slightly beyond) the source bounds.
fn query_points(mesh: &Mesh, member: usize) -> Vec<Vec3> {
    let (mut low, mut high) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for &p in mesh.vertices() {
        low = low.min(Vec3::from(p));
        high = high.max(Vec3::from(p));
    }
    let span = (high - low) * 1.2;
    let center = (high + low) * 0.5;
    let mut seed = 0x9e37_79b9u32 ^ member as u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    };
    (0..queries_per_member())
        .map(|_| center + Vec3::new(next(), next(), next()) * span)
        .collect()
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() <= 1.0e-4 * a.abs().max(b.abs()).max(1.0)
}

/// Brute-force f64 even-odd parity along the CPU ray (inside the bounds).
fn f64_parity_inside(mesh: &Mesh, point: Vec3) -> bool {
    let direction = [0.770_154_06f32, 0.449_256_54, 0.451_771_05].map(f64::from);
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let origin = [0, 1, 2].map(|k| f64::from(point[k]) + direction[k] * 1.0e-6);
    let mut count = 0u32;
    for triangle in mesh.triangles() {
        let [a, b, c] = triangle.map(|v| mesh.vertices()[v as usize].map(f64::from));
        let (edge1, edge2) = (sub(b, a), sub(c, a));
        let p = cross(direction, edge2);
        let determinant = dot(edge1, p);
        if determinant == 0.0 {
            continue;
        }
        let t = sub(origin, a);
        let u = dot(t, p) / determinant;
        let q = cross(t, edge1);
        let v = dot(direction, q) / determinant;
        if u >= 0.0 && v >= 0.0 && u + v <= 1.0 && dot(edge2, q) / determinant > 0.0 {
            count += 1;
        }
    }
    count % 2 == 1
}

fn record(times: &mut Vec<f64>, warming: bool, warmups: &mut usize, elapsed: f64) {
    if warming {
        *warmups += 1;
    } else {
        times.push(elapsed);
    }
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let op = args.first().map(String::as_str).unwrap_or("pointcloud");
    let scale = args.get(1).map(String::as_str).unwrap_or("medium");
    let copies: usize = args.get(2).map(|s| s.parse()).transpose()?.unwrap_or(1);
    let samples: usize = args.get(3).map(|s| s.parse()).transpose()?.unwrap_or(101);
    let (segments, rings) = match scale {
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
    let queries: Vec<_> = (0..copies).map(|m| query_points(&mesh, m)).collect();
    let lanes = ["cpu-upload", "gpu-separate", "gpu-group"];
    let mut rounds = Vec::new();

    macro_rules! screen {
        ($batches:expr, $cpu:expr, $upload:ident, $compute:ident, $group:path, $check:expr) => {{
            let mut batches = $batches;
            let expected: Vec<_> = (0..copies).map(|m| $cpu(m)).collect();
            for (round, order) in [lanes, [lanes[2], lanes[1], lanes[0]]]
                .into_iter()
                .enumerate()
            {
                for lane in order {
                    let mut times = Vec::with_capacity(samples);
                    // Warm up for at least WARMUPS calls and WARMUP_TIME: the
                    // previous lane may have left the GPU at idle clocks.
                    let warm_start = Instant::now();
                    let mut warmups = 0usize;
                    loop {
                        let warming = warmups < WARMUPS || warm_start.elapsed() < WARMUP_TIME;
                        let last = !warming && times.len() + 1 == samples;
                        let start = Instant::now();
                        match lane {
                            "cpu-upload" => {
                                let results: Vec<_> = (0..copies).map(|m| $cpu(m)).collect();
                                let mut outputs = Vec::with_capacity(copies);
                                for (batch, result) in batches.iter_mut().zip(&results) {
                                    outputs.push(batch.$upload(result)?);
                                }
                                for output in outputs.iter_mut() {
                                    pollster::block_on(output.wait_retain())?;
                                }
                                black_box(&outputs);
                                record(&mut times, warming, &mut warmups, milliseconds(start));
                                if last {
                                    for (m, output) in outputs.into_iter().enumerate() {
                                        $check(m, &expected[m], &pollster::block_on(output.download())?)?;
                                    }
                                }
                            }
                            "gpu-separate" => {
                                let mut outputs = Vec::with_capacity(copies);
                                for batch in batches.iter_mut() {
                                    let mut output = batch.$compute()?;
                                    pollster::block_on(output.wait_retain())?;
                                    outputs.push(output);
                                }
                                black_box(&outputs);
                                record(&mut times, warming, &mut warmups, milliseconds(start));
                                if last {
                                    for (m, output) in outputs.into_iter().enumerate() {
                                        $check(m, &expected[m], &pollster::block_on(output.download())?)?;
                                    }
                                }
                            }
                            _ => {
                                let mut group = $group(batches.iter_mut())?;
                                pollster::block_on(group.wait_retain())?;
                                black_box(&group);
                                record(&mut times, warming, &mut warmups, milliseconds(start));
                                if last {
                                    let outputs = pollster::block_on(group.download_all())?;
                                    for (m, output) in outputs.iter().enumerate() {
                                        $check(m, &expected[m], output)?;
                                    }
                                }
                            }
                        }
                        if last {
                            break;
                        }
                    }
                    eprintln!("{op} {scale} x{copies} round {round} {lane} done");
                    rounds.push(json!({"round":round,"lane":lane,"distribution":distribution(times)}));
                }
            }
        }};
    }

    match op {
        "pointcloud" => {
            let cloud = PointCloud::new(mesh.vertices().iter().map(|&p| Vec3::from(p)).collect())?;
            let mut batches = Vec::new();
            for points in &queries {
                batches.push(
                    device
                        .prepare_point_cloud_query(&cloud)?
                        .prepare_nearest_points(points)?,
                );
            }
            let cpu = |m: usize| {
                cloud
                    .nearest_projection_batch(&queries[m])
                    .expect("valid queries")
            };
            screen!(
                batches,
                cpu,
                upload_cpu_projections_resident,
                project_resident,
                GpuPreparedPointCloudClosestBatch::project_resident_group,
                |_m: usize,
                 expected: &Vec<crater::pointcloud::PointProjection>,
                 actual: &Vec<crater::pointcloud::PointProjection>|
                 -> Result<()> {
                    for (e, a) in expected.iter().zip(actual) {
                        if !close(e.distance_squared, a.distance_squared) {
                            return Err("point-cloud projection differs".into());
                        }
                    }
                    Ok(())
                }
            );
        }
        "closest" => {
            let query = MeshQuery::new(&mesh);
            let mut batches = Vec::new();
            for points in &queries {
                batches.push(
                    device
                        .prepare_mesh_query(&mesh)?
                        .prepare_closest_points(points)?,
                );
            }
            let cpu = |m: usize| query.closest_projections(&queries[m]);
            screen!(
                batches,
                cpu,
                upload_cpu_projections_resident,
                project_resident,
                GpuPreparedClosestPointBatch::project_resident_group,
                |_m: usize,
                 expected: &Vec<crater::ClosestProjection>,
                 actual: &Vec<crater::ClosestProjection>|
                 -> Result<()> {
                    for (e, a) in expected.iter().zip(actual) {
                        if !close(e.distance_squared, a.distance_squared) {
                            return Err("closest projection differs".into());
                        }
                    }
                    Ok(())
                }
            );
        }
        "signed" | "signed-even-odd" => {
            let rule = if op == "signed" {
                FillRule::OrientedSheet
            } else {
                FillRule::EvenOdd
            };
            let query = MeshQuery::new(&mesh);
            let mut batches = Vec::new();
            for points in &queries {
                batches.push(
                    device
                        .prepare_mesh_query(&mesh)?
                        .prepare_signed_distances(points, rule)?,
                );
            }
            let cpu = |m: usize| query.signed_distances(&queries[m], rule);
            screen!(
                batches,
                cpu,
                upload_cpu_signed_distances_resident,
                project_resident,
                GpuPreparedClosestPointBatch::project_resident_group,
                |m: usize,
                 expected: &Vec<f32>,
                 actual: &Vec<crater::ClosestProjection>|
                 -> Result<()> {
                    let actual = crater::gpu_mesh_query::signed_distances(actual);
                    for (index, (&e, &a)) in expected.iter().zip(&actual).enumerate() {
                        let sided = e.abs().max(a.abs()) > 1.0e-6;
                        let mut differs = !close(e.abs(), a.abs())
                            || (sided && e.is_sign_negative() != a.is_sign_negative());
                        // The CPU's f32 parity ray can misjudge a crossing
                        // within f32 error of an edge; accept the GPU side
                        // only when an f64 parity count confirms it.
                        if differs
                            && rule == FillRule::EvenOdd
                            && close(e.abs(), a.abs())
                            && f64_parity_inside(&mesh, queries[m][index]) == a.is_sign_negative()
                        {
                            eprintln!("member {m} query {index}: CPU f32 parity overruled by f64");
                            differs = false;
                        }
                        if differs {
                            return Err(
                                format!("signed distance {index} differs: {e} vs {a}").into()
                            );
                        }
                    }
                    Ok(())
                }
            );
        }
        "raycast" => {
            let query = MeshQuery::new(&mesh);
            let rays: Vec<Vec<(Ray, f32)>> = queries
                .iter()
                .map(|points| {
                    points
                        .iter()
                        .map(|&p| (Ray::new(p, -p.normalize_or(Vec3::Z)).expect("finite"), 10.0))
                        .collect()
                })
                .collect();
            let mut batches = Vec::new();
            for rays in &rays {
                batches.push(
                    device
                        .prepare_mesh_query(&mesh)?
                        .prepare_first_hit_rays(rays)?,
                );
            }
            let cpu = |m: usize| query.raycast_max_batch(&rays[m]);
            screen!(
                batches,
                cpu,
                upload_cpu_hits_resident,
                raycast_first_resident,
                GpuPreparedFirstHitRayBatch::raycast_first_resident_group,
                |_m: usize,
                 expected: &Vec<Option<crater::RayHit>>,
                 actual: &Vec<Option<crater::GpuRayHitProjection>>|
                 -> Result<()> {
                    for (e, a) in expected.iter().zip(actual) {
                        match (e, a) {
                            (None, None) => {}
                            (Some(e), Some(a)) if close(e.distance, a.distance) => {}
                            _ => return Err("first-hit projection differs".into()),
                        }
                    }
                    Ok(())
                }
            );
        }
        _ => return Err("op must be pointcloud|closest|signed|signed-even-odd|raycast".into()),
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind":"development-screen-not-certified", "op":op, "scale":scale, "copies":copies,
            "queries_per_member":queries_per_member(), "vertices":mesh.vertex_count(),
            "triangles":mesh.triangle_count(), "warmups":WARMUPS, "samples":samples,
            "rounds":rounds,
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
