//! Development screen, not certified competitor-matrix evidence.
//!
//! `collision-gpu-screen SCALE COPIES SAMPLES`: every colliding source
//! triangle pair between a deformed sphere of SCALE = small | medium | huge |
//! giant and a rotated, shifted instance of a second deformed sphere, for
//! COPIES independent pairs. Results are CPU pair lists in both lanes:
//!
//! - `cpu`: `MeshColliderInstance::colliding_pairs` (BVH broad phase and the
//!   exact f64 narrow phase) per pair;
//! - `gpu`: GPU conservative candidates (BVH walk and margin SAT) and one
//!   readback per pair, every pair submitted before the first is waited,
//!   then the same exact f64 narrow phase on the candidates only.
//!
//! Warmup of at least WARMUPS (default 20) calls and 500 ms, two lane orders; the last call of
//! each lane must equal the CPU pairs exactly.
use std::{error::Error, hint::black_box, time::Instant};

use crater::gpu_asset::GpuMeshDevice;
use crater::{CollisionOptions, MeshCollider, MeshColliderInstance};
use crater::{Mat4, Mesh, Quat, Vec3, primitives};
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

fn instances(
    (a, b): &(MeshCollider, MeshCollider),
    (a_transform, transform): (Mat4, Mat4),
) -> Result<(MeshColliderInstance<'_>, MeshColliderInstance<'_>)> {
    let a = if a_transform == Mat4::IDENTITY {
        a.identity()
    } else {
        a.instance(a_transform)?
    };
    Ok((a, b.instance(transform)?))
}

/// The mesh with its local vertices moved by `offset` (rounded to f32).
fn moved(mesh: &Mesh, offset: Vec3) -> Result<Mesh> {
    Ok(Mesh::new(
        mesh.vertices()
            .iter()
            .map(|&v| (Vec3::from(v) + offset).to_array())
            .collect(),
        mesh.triangles().to_vec(),
    )?)
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (scale, copies, samples, warmup_calls) = match args.as_slice() {
        [scale, copies, samples] => (scale, copies.parse()?, samples.parse()?, WARMUPS),
        [scale, copies, samples, warmups] => {
            (scale, copies.parse()?, samples.parse()?, warmups.parse()?)
        }
        _ => return Err("usage: collision-gpu-screen SCALE COPIES SAMPLES [WARMUPS]".into()),
    };
    let (copies, samples): (usize, usize) = (copies, samples);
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
    let a_mesh = primitives::deformed_sphere(1.0, segments, rings)?;
    let b_mesh = Mesh::new(
        a_mesh
            .vertices()
            .iter()
            .map(|&[x, y, z]| [x * 0.9, y * 1.1, z])
            .collect(),
        a_mesh.triangles().to_vec(),
    )?;
    let transform = Mat4::from_rotation_translation(
        Quat::from_rotation_z(0.4) * Quat::from_rotation_x(0.2),
        Vec3::new(0.8, 0.15, 0.05),
    );
    // SCREEN_FAR=D: UTM-style data. Both meshes' local vertices sit near
    // (D, -0.6 D, 0.3 D) and (-0.7 D, 0.5 D, 0.4 D); their instance
    // transforms bring them back, so the world configuration is the same up
    // to the f32 rounding of the moved vertices.
    let far: f32 = std::env::var("SCREEN_FAR")
        .ok()
        .map(|value| value.parse())
        .transpose()?
        .unwrap_or(0.0);
    let (a_mesh, b_mesh, transforms) = if far > 0.0 {
        let fa = Vec3::new(far, -0.6 * far, 0.3 * far);
        let fb = Vec3::new(-0.7 * far, 0.5 * far, 0.4 * far);
        (
            moved(&a_mesh, fa)?,
            moved(&b_mesh, fb)?,
            (Mat4::from_translation(-fa), transform * Mat4::from_translation(-fb)),
        )
    } else {
        (a_mesh, b_mesh, (Mat4::IDENTITY, transform))
    };
    let transform = transforms;
    let options = CollisionOptions::default();
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let colliders: Vec<_> = (0..copies)
        .map(|_| (MeshCollider::new(&a_mesh), MeshCollider::new(&b_mesh)))
        .collect();
    let mut gpu = colliders
        .iter()
        .map(|(a, b)| device.prepare_collision(a, b))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let (a0, b0) = instances(&colliders[0], transform)?;
    let reference = a0.colliding_pairs(b0, options);
    let (candidates, certified) = pollster::block_on(
        gpu[0].submit(a0, b0, options)?.candidate_census(),
    )?;
    // COLLISION_EXPORT=DIR writes the transform (16 column-major f32) and the
    // reference pairs (u64 count, then u32 pairs) for competitor adapters.
    if let Ok(dir) = std::env::var("COLLISION_EXPORT") {
        let dir = std::path::Path::new(&dir);
        let matrix: Vec<String> = transform
            .1
            .to_cols_array()
            .iter()
            .map(|value| format!("{value:?}"))
            .collect();
        std::fs::write(dir.join("transform.txt"), matrix.join(" "))?;
        let mut bytes = (reference.len() as u64).to_le_bytes().to_vec();
        for pair in &reference {
            bytes.extend_from_slice(&pair.triangle_a.to_le_bytes());
            bytes.extend_from_slice(&pair.triangle_b.to_le_bytes());
        }
        std::fs::write(dir.join(format!("{scale}.pairs")), bytes)?;
    }
    // SCREEN_LANES=a,b,... picks lanes (default cpu,gpu); `gpu` alone is
    // an A/B screen of the GPU path. `cand` is a phase-trace lane: GPU
    // candidates and their readback only, without the exact narrow phase
    // (its result is not the pair list and is not checked).
    let lanes: Vec<String> = std::env::var("SCREEN_LANES")
        .unwrap_or_else(|_| "cpu,gpu".into())
        .split(',')
        .map(str::to_owned)
        .collect();
    let mut rounds = Vec::new();
    let reversed: Vec<String> = lanes.iter().rev().cloned().collect();
    for (round, order) in [lanes.clone(), reversed].into_iter().enumerate() {
        for lane in order {
            let lane = lane.as_str();
            let mut times = Vec::with_capacity(samples);
            let warm_start = Instant::now();
            let mut warmups = 0usize;
            let mut first = None;
            let mut host_fallbacks = 0usize;
            loop {
                let warming = warmups < warmup_calls || warm_start.elapsed() < WARMUP_TIME;
                let last = !warming && times.len() + 1 == samples;
                let start = Instant::now();
                let mut results = Vec::with_capacity(copies);
                let mut resident = Vec::new();
                if lane == "resident" {
                    use crater::gpu_collision::CollisionPairOutput;
                    for (pair, prepared) in colliders.iter().zip(&mut gpu) {
                        let (a, b) = instances(pair, transform)?;
                        match pollster::block_on(prepared.colliding_pairs_resident(a, b, options))? {
                            CollisionPairOutput::Resident(pairs) => resident.push(pairs),
                            CollisionPairOutput::Cpu(pairs) => {
                                host_fallbacks += 1;
                                results.push(pairs);
                            }
                        }
                    }
                } else if lane == "cpu" {
                    for pair in &colliders {
                        let (a, b) = instances(pair, transform)?;
                        results.push(a.colliding_pairs(b, options));
                    }
                } else if lane == "cand" {
                    let mut queries = Vec::with_capacity(copies);
                    for (pair, prepared) in colliders.iter().zip(gpu.iter_mut()) {
                        let (a, b) = instances(pair, transform)?;
                        queries.push(prepared.submit(a, b, options)?);
                    }
                    for query in queries {
                        black_box(pollster::block_on(query.candidates())?);
                    }
                } else {
                    // Every pair's search in flight, then each finished.
                    let mut queries = Vec::with_capacity(copies);
                    for (pair, prepared) in colliders.iter().zip(gpu.iter_mut()) {
                        let (a, b) = instances(pair, transform)?;
                        queries.push(prepared.submit(a, b, options)?);
                    }
                    for query in queries {
                        results.push(pollster::block_on(query.colliding_pairs())?);
                    }
                }
                black_box(&results);
                let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                first.get_or_insert(elapsed);
                if warming {
                    warmups += 1;
                } else {
                    times.push(elapsed);
                }
                if last {
                    for (member, device_result) in resident.into_iter().enumerate() {
                        let pairs = pollster::block_on(device_result.download())?;
                        if pairs != reference {
                            return Err("resident pair words differ from the CPU".into());
                        }
                        if let Ok(dir) = std::env::var("COLLISION_EXPORT") {
                            let path = std::path::Path::new(&dir)
                                .join(format!("{scale}-x{copies}-r{round}-m{member}-resident.pairs"));
                            let mut bytes = (pairs.len() as u64).to_le_bytes().to_vec();
                            for pair in pairs {
                                bytes.extend_from_slice(&pair.triangle_a.to_le_bytes());
                                bytes.extend_from_slice(&pair.triangle_b.to_le_bytes());
                            }
                            std::fs::write(path, bytes)?;
                        }
                    }
                    if lane != "cand" && results.iter().any(|r| *r != reference) {
                        return Err(format!("{lane} pairs differ from the CPU").into());
                    }
                    break;
                }
            }
            eprintln!("collision {scale} x{copies} round {round} {lane} done");
            rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                "host_fallbacks": host_fallbacks, "samples_ms": times, "distribution": distribution(times.clone())}));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "adapter": device.adapter_name(), "backend": format!("{:?}", device.adapter_backend()), "kind": "development-screen-not-certified", "op": "colliding-pairs",
            "scale": scale, "copies": copies, "far": far, "triangles": a_mesh.triangle_count(),
            "pairs": reference.len(), "gpu_candidates": candidates,
            "gpu_certified": certified,
            "warmups": warmup_calls, "samples": samples, "rounds": rounds,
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
