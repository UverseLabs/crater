//! First-hit rays, gpu-cpu lane A/B screen (wave 15).
//!
//! `rays-gpu-cpu-ab SCALE SAMPLES [DUMP]` on the deformed-sphere fixtures of
//! the scoreboard (Small 32x16, Medium 160x96, Huge 512x512, Giant
//! 1152x1152) with the feature-matrix ray set (4,096 rays, 3,072 hits).
//!
//! Lanes (`RAYS_AB_LANES` selects a comma-separated subset):
//! - `gpu-only`: `raycast_first_resident` + completion fence;
//! - `gpu-cpu`: `raycast_first_resident` + `download` (two submissions);
//! - `gpu-cpu-fused`: `raycast_first_download` (one submission, owned rows);
//! - `gpu-cpu-into`: `raycast_first_download_into` (one submission, rows in a
//!   reused vector);
//! - `gpu-cpu-fused-copy`: `raycast_first_download` on a second batch with the
//!   host-visible output disabled (`CRATER_RAY_HOST_OUTPUT=0`): dispatch
//!   and readback copy in one submission;
//! - `gpu-cpu-stream`: `GpuFirstHitRayStream` on a third batch with
//!   `RAYS_STREAM_DEPTH` (default 4) calls in flight: each call submits and
//!   emits the oldest call in flight into a reused vector (the first call of
//!   a lane run waits for itself: its one-hit is the latency). The samples
//!   are the sustained time per emitted call.
//! The fused lanes exist only in the head build (lines between the HEAD-ONLY
//! markers are removed for the base build).
//!
//! Every lane: first call = one-hit, then at least 20 warm calls and 500 ms,
//! then SAMPLES timed calls; two rounds, the second in reverse lane order.
//! Every lane's last output and the fused lanes' first outputs are compared
//! bit for bit with the two-submission path's rows; the rows are also
//! checked against the CPU `raycast_projections` hit/miss pattern. DUMP
//! writes the two-submission rows (f32 bits) for a cross-build comparison.
use std::{
    error::Error,
    hint::black_box,
    io::Write,
    time::{Duration, Instant},
};

use crater::gpu_asset::GpuMeshDevice;
use crater::{GpuRayHitProjection, Mesh, MeshQuery, Ray, Vec3, primitives};
use serde_json::{Value, json};

#[cfg(windows)]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const QUERIES: usize = 4096;

fn milliseconds(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn deterministic_unit_vector(index: u32, salt: u32) -> Result<Vec3> {
    let component = |axis: u32| {
        let mut mixed =
            index.wrapping_mul(0x9e37_79b9).wrapping_add(salt ^ axis.wrapping_mul(0x85eb_ca6b));
        mixed ^= mixed >> 16;
        mixed = mixed.wrapping_mul(0x7feb_352d);
        mixed ^= mixed >> 15;
        mixed = mixed.wrapping_mul(0x846c_a68b);
        mixed ^= mixed >> 16;
        ((mixed & 0x00ff_ffff) as f32 / 8_388_607.5) - 1.0
    };
    Ok(Ray::new(Vec3::ZERO, Vec3::new(component(0), component(1), component(2)))?.direction())
}

/// The feature-matrix ray set (`generate_ray_query_sidecar`).
fn certified_rays(mesh: &Mesh) -> Result<Vec<(Ray, f32)>> {
    let first = mesh.vertices()[0];
    let (mut minimum, mut maximum) = (first, first);
    for vertex in &mesh.vertices()[1..] {
        for axis in 0..3 {
            minimum[axis] = minimum[axis].min(vertex[axis]);
            maximum[axis] = maximum[axis].max(vertex[axis]);
        }
    }
    let center = Vec3::from_array([
        (minimum[0] + maximum[0]) * 0.5,
        (minimum[1] + maximum[1]) * 0.5,
        (minimum[2] + maximum[2]) * 0.5,
    ]);
    let diagonal = Vec3::from_array(maximum).distance(Vec3::from_array(minimum));
    let mut rays = Vec::with_capacity(QUERIES);
    for index in 0..QUERIES {
        let radial = deterministic_unit_vector(index as u32, 0x9e37_79b9)?;
        let origin = center + radial * (diagonal * 0.8);
        let direction = if index % 4 == 0 {
            radial
        } else {
            let jitter = deterministic_unit_vector(index as u32, 0x243f_6a88)?;
            center + jitter * (diagonal * 0.08) - origin
        };
        rays.push((Ray::new(origin, direction)?, diagonal * 2.0));
    }
    Ok(rays)
}

/// Rows as raw bits (miss = all ones), for exact comparisons.
fn bits(rows: &[Option<GpuRayHitProjection>]) -> Vec<[u32; 4]> {
    rows.iter()
        .map(|row| match row {
            Some(hit) => [
                hit.position.x.to_bits(),
                hit.position.y.to_bits(),
                hit.position.z.to_bits(),
                hit.distance.to_bits(),
            ],
            None => [u32::MAX; 4],
        })
        .collect()
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        return Err("usage: SCALE SAMPLES [DUMP]".into());
    }
    let scale = args[0].as_str();
    let samples: usize = args[1].parse()?;
    let (segments, rings) = match scale {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        _ => return Err("scale must be small|medium|huge|giant".into()),
    };
    rayon::ThreadPoolBuilder::new().num_threads(16).build_global()?;
    let mesh = primitives::deformed_sphere(1.0, segments, rings)?;
    let set = certified_rays(&mesh)?;
    let expected: Vec<bool> =
        MeshQuery::new(&mesh).raycast_projections(&set).iter().map(Option::is_some).collect();
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let prepared = device.prepare_mesh_query(&mesh)?;
    let mut batch = prepared.prepare_first_hit_rays(&set)?;
    // HEAD-ONLY-BEGIN
    // A second batch on the same prepared mesh with the host-visible output
    // disabled: the single-submission copy path.
    // SAFETY: single-threaded here; no other thread reads the environment.
    unsafe { std::env::set_var("CRATER_RAY_HOST_OUTPUT", "0") };
    let mut copy_batch = prepared.prepare_first_hit_rays(&set)?;
    unsafe { std::env::remove_var("CRATER_RAY_HOST_OUTPUT") };
    let host_visible = batch.owned_rows_host_visible();
    let depth: usize = std::env::var("RAYS_STREAM_DEPTH").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let mut stream_batch = prepared.prepare_first_hit_rays(&set)?;
    let mut stream = stream_batch.first_hit_stream(depth);
    let mut stream_rows: Vec<Option<GpuRayHitProjection>> = Vec::new();
    // False at the start of every lane run (the stream is drained at its end).
    let mut stream_running = false;
    if copy_batch.owned_rows_host_visible() {
        return Err("the copy batch must not use the host-visible output".into());
    }
    // HEAD-ONLY-END
    let mut lanes: Vec<String> = match std::env::var("RAYS_AB_LANES") {
        Ok(text) => text.split(',').map(str::to_owned).collect(),
        Err(_) => ["gpu-only", "gpu-cpu", "gpu-cpu-fused", "gpu-cpu-into", "gpu-cpu-fused-copy", "gpu-cpu-stream"]
            .map(str::to_owned)
            .to_vec(),
    };
    #[allow(unused_mut)]
    let mut head_build = false;
    // HEAD-ONLY-BEGIN
    head_build = true;
    // HEAD-ONLY-END
    if !head_build {
        lanes.retain(|lane| lane == "gpu-only" || lane == "gpu-cpu");
    }

    // Reference rows: the two-submission path.
    let reference = bits(&pollster::block_on(batch.raycast_first_resident()?.download())?);
    let hits = reference.iter().filter(|row| row[3] != u32::MAX).count();
    let pattern_mismatches = reference
        .iter()
        .zip(&expected)
        .filter(|(row, hit)| (row[3] != u32::MAX) != **hit)
        .count();
    if let Some(path) = args.get(2) {
        let flat: Vec<u8> = reference.iter().flatten().flat_map(|word| word.to_le_bytes()).collect();
        std::fs::File::create(path)?.write_all(&flat)?;
    }
    #[allow(unused_mut)]
    let mut checks = serde_json::Map::new();
    #[allow(unused_mut)]
    let mut reused: Vec<Option<GpuRayHitProjection>> = Vec::new();
    // HEAD-ONLY-BEGIN
    for _ in 0..5 {
        let fused = bits(&pollster::block_on(batch.raycast_first_download())?);
        pollster::block_on(batch.raycast_first_download_into(&mut reused))?;
        let into = bits(&reused);
        let resident = bits(&pollster::block_on(batch.raycast_first_resident()?.download())?);
        let copy = bits(&pollster::block_on(copy_batch.raycast_first_download())?);
        if fused != reference || into != reference || resident != reference || copy != reference {
            return Err("fused rows differ from the two-submission rows".into());
        }
    }
    checks.insert("fused_into_copy_and_two_submission_bit_identical_5_rounds".into(), json!(true));
    checks.insert("owned_rows_host_visible".into(), json!(host_visible));
    checks.insert("stream_depth".into(), json!(depth));
    for _ in 0..depth {
        stream.submit()?;
    }
    while pollster::block_on(stream.receive_into(&mut stream_rows))? {
        if bits(&stream_rows) != reference {
            return Err("stream rows differ from the two-submission rows".into());
        }
    }
    // HEAD-ONLY-END

    let mut rounds = Vec::new();
    let mut reverse = lanes.clone();
    reverse.reverse();
    let mut call = |lane: &str, keep: bool| -> Result<(f64, Option<Vec<[u32; 4]>>)> {
        let start = Instant::now();
        let rows: Option<Vec<Option<GpuRayHitProjection>>> = match lane {
            "gpu-only" => {
                let mut resident = batch.raycast_first_resident()?;
                pollster::block_on(resident.wait_retain())?;
                let elapsed = milliseconds(start);
                return Ok((
                    elapsed,
                    keep.then(|| pollster::block_on(resident.download()).map(|r| bits(&r))).transpose()?,
                ));
            }
            "gpu-cpu" => Some(pollster::block_on(batch.raycast_first_resident()?.download())?),
            // HEAD-ONLY-BEGIN
            "gpu-cpu-fused" => Some(pollster::block_on(batch.raycast_first_download())?),
            "gpu-cpu-fused-copy" => Some(pollster::block_on(copy_batch.raycast_first_download())?),
            "gpu-cpu-stream" => {
                let first = !stream_running;
                stream_running = true;
                stream.submit()?;
                if first || stream.in_flight() == depth {
                    pollster::block_on(stream.receive_into(&mut stream_rows))?;
                }
                let elapsed = milliseconds(start);
                black_box(&stream_rows);
                if keep {
                    while pollster::block_on(stream.receive_into(&mut stream_rows))? {}
                    stream_running = false;
                }
                return Ok((elapsed, keep.then(|| bits(&stream_rows))));
            }
            "gpu-cpu-into" => {
                pollster::block_on(batch.raycast_first_download_into(&mut reused))?;
                let elapsed = milliseconds(start);
                black_box(&reused);
                return Ok((elapsed, keep.then(|| bits(&reused))));
            }
            // HEAD-ONLY-END
            _ => return Err(format!("unknown lane {lane}").into()),
        };
        let elapsed = milliseconds(start);
        black_box(&rows);
        Ok((elapsed, if keep { rows.map(|r| bits(&r)) } else { None }))
    };
    for (round, order) in [lanes.clone(), reverse].into_iter().enumerate() {
        for lane in order {
            let (one_hit, _) = call(&lane, false)?;
            let warm = Instant::now();
            let mut warmups = 0;
            while warmups < 20 || warm.elapsed() < Duration::from_millis(500) {
                call(&lane, false)?;
                warmups += 1;
            }
            let mut times = Vec::with_capacity(samples);
            let mut last = None;
            for index in 0..samples {
                let (ms, rows) = call(&lane, index + 1 == samples)?;
                times.push(ms);
                if rows.is_some() {
                    last = rows;
                }
            }
            let identical = last.as_ref().is_some_and(|rows| *rows == reference);
            if !identical {
                return Err(format!("{lane}: last rows differ from the two-submission rows").into());
            }
            eprintln!("{scale} round {round} {lane} done");
            rounds.push(json!({"round": round, "lane": lane, "one_hit_ms": one_hit,
                "warmups": warmups, "samples_ms": times, "last_rows_bit_identical": identical}));
        }
    }
    checks.insert("every_lane_last_rows_bit_identical".into(), json!(true));
    let report = json!({
        "kind": "w15-rays-gpu-cpu-ab",
        "build": if head_build { "head" } else { "base" },
        "scale": scale,
        "triangles": mesh.triangle_count(),
        "rays": QUERIES,
        "hits": hits,
        "cpu_hit_miss_mismatches": pattern_mismatches,
        "adapter": format!("{} ({:?})", device.adapter_name(), device.adapter_backend()),
        "checks": Value::Object(checks),
        "rounds": rounds,
    });
    println!("{report}");
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}
