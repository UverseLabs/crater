//! Development screen, not certified competitor-matrix evidence.
//!
//! `distance-map-gpu-screen SCALE COPIES SAMPLES DIM SIGN` with SCALE =
//! small | medium | huge | giant (deformed spheres), a DIM³ grid over the
//! mesh bounds padded by 10% of the diagonal, and SIGN = unsigned | even-odd
//! | non-zero | oriented. Every member has its own prepared source. Three
//! lanes (the user's three-lane protocol, 2026-11-07):
//!
//! - `gpu-only`: one GPU submission for all members; the clock stops at the
//!   completion fence with every map resident on the GPU;
//! - `gpu-cpu`: the same submission plus `download_all_signed_distances`, so
//!   every call ends with every map in host memory (back-to-back calls);
//! - `cpu-only`: `PreparedDistanceMesh::distance_map` (f64 exact) per member,
//!   result in host memory, no upload.
//!
//! Warmup of at least 3 calls and 500 ms, two lane orders; the first call of
//! each lane in round 0 is reported as `first_ms` (one hit), and
//! `sustained_ms` is the wall time of the measured back-to-back stream divided
//! by its calls. CPU_SAMPLES (default SAMPLES) bounds the slow CPU lane. The
//! last output of every lane is checked against the CPU map: |GPU| within
//! 1e-5 of the diagonal of |CPU|, and the same sign wherever |CPU| exceeds
//! that bound. `CRATER_SCREEN_LANES` (comma list) runs only those lanes;
//! `CRATER_SCREEN_THREADS` sets the pool size (default 16).
use std::{error::Error, hint::black_box, time::Instant};

use crater::distance_map::{
    DistanceMapDomain, DistanceMapLimits, DistanceMapRequest, DistanceMapSign, PreparedDistanceMesh,
};
use crater::{FillRule, GpuPreparedClosestPointBatch, gpu_asset::GpuMeshDevice, primitives};
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

// The CPU map takes up to seconds per call; the 500 ms floor still lifts
// GPU clocks after it.
const WARMUPS: usize = 3;
const WARMUP_TIME: std::time::Duration = std::time::Duration::from_millis(500);

fn distribution(samples: Vec<f64>) -> Value {
    let mut ordered = samples.clone();
    ordered.sort_by(f64::total_cmp);
    let quantile = |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    let mean = ordered.iter().sum::<f64>() / ordered.len() as f64;
    json!({"median_ms": quantile(0.5), "p95_ms": quantile(0.95), "p99_ms": quantile(0.99),
        "mean_ms": mean})
}

/// Brute-force f64 even-odd parity along the CPU ray direction.
fn f64_parity_inside(mesh: &crater::Mesh, point: [f32; 3]) -> bool {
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

/// Brute-force f64 non-zero winding: the CPU `raycast_all` test (projected on
/// the dominant axis, edges inclusive, distance >= 0) along the winding ray.
fn f64_winding_inside(mesh: &crater::Mesh, point: [f32; 3]) -> bool {
    let direction = [0.770_154_06f32, 0.449_256_54, 0.451_771_05].map(f64::from);
    let (z, x, y) = (0, 1, 2);
    let origin = point.map(f64::from);
    let mut winding = 0i64;
    for triangle in mesh.triangles() {
        let relative = triangle.map(|v| {
            let p = mesh.vertices()[v as usize].map(f64::from);
            [p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]]
        });
        let projected = relative.map(|r| {
            [
                direction[z] * r[x] - direction[x] * r[z],
                direction[z] * r[y] - direction[y] * r[z],
            ]
        });
        let [pa, pb, pc] = projected;
        let wa = pb[0] * pc[1] - pb[1] * pc[0];
        let wb = pc[0] * pa[1] - pc[1] * pa[0];
        let wc = pa[0] * pb[1] - pa[1] * pb[0];
        if (wa < 0.0 || wb < 0.0 || wc < 0.0) && (wa > 0.0 || wb > 0.0 || wc > 0.0) {
            continue;
        }
        let determinant = wa + wb + wc;
        if determinant == 0.0 {
            continue;
        }
        let distance = (wa * relative[0][z] + wb * relative[1][z] + wc * relative[2][z])
            / (determinant * direction[z]);
        if !(0.0..=f64::from(f32::MAX)).contains(&distance) {
            continue;
        }
        winding += if (determinant > 0.0) != (direction[z] > 0.0) { 1 } else { -1 };
    }
    winding != 0
}

/// Pool threads: `CRATER_SCREEN_THREADS` (default 16; MeshLib's TBB arena
/// uses all 32 logical processors of the host).
fn screen_threads() -> usize {
    std::env::var("CRATER_SCREEN_THREADS").map_or(16, |value| value.parse().expect("thread count"))
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (scale, copies, samples, dim, sign, cpu_samples) = match args.as_slice() {
        [scale, copies, samples, dim, sign] => (scale, copies, samples, dim, sign, samples),
        [scale, copies, samples, dim, sign, cpu] => (scale, copies, samples, dim, sign, cpu),
        _ => {
            return Err(
                "usage: distance-map-gpu-screen SCALE COPIES SAMPLES DIM SIGN [CPU_SAMPLES]".into(),
            );
        }
    };
    let (copies, samples, dim, cpu_samples): (usize, usize, u32, usize) = (
        copies.parse()?,
        samples.parse()?,
        dim.parse()?,
        cpu_samples.parse()?,
    );
    let (segments, rings) = match scale.as_str() {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        _ => return Err("scale must be small|medium|huge|giant".into()),
    };
    let sign = match sign.as_str() {
        "unsigned" => DistanceMapSign::Unsigned,
        "even-odd" => DistanceMapSign::EvenOdd,
        "non-zero" => DistanceMapSign::NonZero,
        "oriented" => DistanceMapSign::OrientedSheet,
        _ => return Err("sign must be unsigned|even-odd|non-zero|oriented".into()),
    };
    rayon::ThreadPoolBuilder::new()
        .num_threads(screen_threads())
        .build_global()?;
    let mesh = primitives::deformed_sphere(1.0, segments, rings)?;
    let diagonal = {
        let (mut low, mut high) = ([f32::MAX; 3], [f32::MIN; 3]);
        for p in mesh.vertices() {
            for axis in 0..3 {
                low[axis] = low[axis].min(p[axis]);
                high[axis] = high[axis].max(p[axis]);
            }
        }
        (0..3)
            .map(|axis| f64::from(high[axis] - low[axis]).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let request = DistanceMapRequest {
        domain: DistanceMapDomain::MeshBounds {
            padding: 0.1 * diagonal,
        },
        dimensions: [dim; 3],
        sign,
        // The conservative samples x triangles work bound would refuse the
        // larger meshes; the actual BVH work is far smaller. NonZero's
        // per-worker all-hit scratch bound (2 hits per triangle) likewise
        // exceeds the default workspace on Giant.
        limits: DistanceMapLimits {
            max_work: u64::MAX,
            max_workspace_bytes: u64::MAX,
            ..Default::default()
        },
        ..Default::default()
    };
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let cpu: Vec<_> = (0..copies)
        .map(|_| PreparedDistanceMesh::new(&mesh))
        .collect::<std::result::Result<_, _>>()?;
    let expected = cpu[0].distance_map(request)?;
    let mut batches = Vec::with_capacity(copies);
    for _ in 0..copies {
        batches.push(
            device
                .prepare_mesh_query(&mesh)?
                .prepare_distance_map(expected.grid, sign)?,
        );
    }
    let tolerance = 1.0e-5 * diagonal as f32;
    let overruled = std::cell::Cell::new(0usize);
    let reference = crater::MeshQuery::new(&mesh);
    let check = |actual: &[f32]| -> Result<()> {
        for (index, (&e, &a)) in expected.values.iter().zip(actual).enumerate() {
            if (e.abs() - a.abs()).abs() > tolerance {
                return Err(format!("sample {index}: CPU {e}, GPU {a}").into());
            }
            if e.abs() > tolerance && e.is_sign_negative() != a.is_sign_negative() {
                // f32 parity rays can misjudge a crossing within f32 error of
                // an edge: the CPU map's in normalized coordinates, the GPU's
                // (= `MeshQuery::contains`) in source coordinates. Accept the
                // GPU only if f64 parity or `MeshQuery::contains` agrees.
                let [x, y, z] = expected.grid.coordinates(index as u32).expect("in grid");
                let point = expected
                    .grid
                    .point(x, y, z)
                    .expect("in grid")
                    .map(|v| v as f32);
                let inside = a.is_sign_negative();
                let confirmed = match sign {
                    DistanceMapSign::EvenOdd => {
                        f64_parity_inside(&mesh, point) == inside
                            || reference.contains(point.into(), FillRule::EvenOdd) == inside
                    }
                    DistanceMapSign::NonZero => {
                        let ray = crater::Ray::new(
                            point.into(),
                            crater::Vec3::new(0.770_154_06, 0.449_256_54, 0.451_771_05),
                        )
                        .expect("finite grid point");
                        let winding = reference
                            .raycast_all(ray, f32::INFINITY)
                            .iter()
                            .fold(0i64, |sum, hit| sum + if hit.front_face { 1 } else { -1 });
                        f64_winding_inside(&mesh, point) == inside || (winding != 0) == inside
                    }
                    _ => false,
                };
                if !confirmed {
                    return Err(format!("sample {index}: CPU {e}, GPU {a} (sign)").into());
                }
                overruled.set(overruled.get() + 1);
            }
        }
        Ok(())
    };
    let lanes: Vec<&str> = match std::env::var("CRATER_SCREEN_LANES") {
        Ok(only) => ["cpu-only", "gpu-only", "gpu-cpu"]
            .into_iter()
            .filter(|lane| only.split(',').any(|o| o == *lane))
            .collect(),
        Err(_) => vec!["cpu-only", "gpu-only", "gpu-cpu"],
    };
    let reversed: Vec<&str> = lanes.iter().rev().copied().collect();
    let mut rounds = Vec::new();
    for (round, order) in [lanes.clone(), reversed].into_iter().enumerate() {
        for lane in order {
            let samples = if lane == "cpu-only" {
                cpu_samples
            } else {
                samples
            };
            let mut times = Vec::with_capacity(samples);
            let mut stream_start = None;
            let mut stream_wall = 0.0;
            let warm_start = Instant::now();
            let mut warmups = 0usize;
            let mut first = None;
            loop {
                let warming = warmups < WARMUPS || warm_start.elapsed() < WARMUP_TIME;
                let last = !warming && times.len() + 1 == samples;
                let start = Instant::now();
                // Timing ends before the last call's verification download.
                let mut stop = None;
                let mut finals = Vec::new();
                match lane {
                    "cpu-only" => {
                        let maps: Vec<_> = cpu
                            .iter()
                            .map(|prepared| prepared.distance_map(request))
                            .collect::<std::result::Result<_, _>>()?;
                        black_box(&maps);
                        stop.get_or_insert(start.elapsed());
                        if last {
                            finals = maps.into_iter().map(|map| map.values).collect();
                        }
                    }
                    "gpu-cpu" => {
                        // One submission projects every member, one packs
                        // and reads back every map.
                        let mut group = GpuPreparedClosestPointBatch::project_resident_group(
                            batches.iter_mut(),
                        )?;
                        pollster::block_on(group.wait_retain())?;
                        let maps = pollster::block_on(group.download_all_signed_distances())?;
                        black_box(&maps);
                        stop.get_or_insert(start.elapsed());
                        if last {
                            finals = maps;
                        }
                    }
                    _ => {
                        let mut group = GpuPreparedClosestPointBatch::project_resident_group(
                            batches.iter_mut(),
                        )?;
                        pollster::block_on(group.wait_retain())?;
                        black_box(&group);
                        stop.get_or_insert(start.elapsed());
                        if last {
                            for output in pollster::block_on(group.download_all())? {
                                finals.push(crater::gpu_mesh_query::signed_distances(&output));
                            }
                        }
                    }
                }
                let stop = stop.unwrap_or_else(|| start.elapsed());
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
                    for output in &finals {
                        check(output)?;
                    }
                    break;
                }
            }
            eprintln!("{scale} x{copies} round {round} {lane} done");
            let calls = times.len();
            rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                "samples": calls, "sustained_ms": stream_wall / calls as f64,
                "distribution": distribution(times)}));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "distance-map", "scale": scale,
            "copies": copies, "samples_per_map": expected.values.len(),
            "triangles": mesh.triangle_count(), "sign": format!("{sign:?}"),
            "warmups": WARMUPS, "samples": samples, "cpu_samples": cpu_samples,
            "threads": rayon::current_num_threads(),
            "adapter": format!("{} ({:?})", device.adapter_name(), device.adapter_backend()),
            "protocol": "three-lanes-2026-11-07", "rounds": rounds,
            "sign_differences_confirmed_by_f64_or_mesh_query": overruled.get(),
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
