//! Prepared exact-minimum mesh proximity screen. The independent bound/witness
//! oracle must certify PDM1 before timings may enter the competitor matrix.
use crater::proximity::{PreparedProximityMesh, ProximityOptions, UnsignedSurfaceRelation};
use crater::{Mat4, Mesh, Vec3};
use serde_json::json;
use std::error::Error;
use std::hint::black_box;
use std::io::{Read, Write};
use std::time::Instant;

fn read_u32(bytes: &[u8], offset: &mut usize) -> Result<u32, &'static str> {
    let end = offset.checked_add(4).ok_or("SFP1 offset overflow")?;
    let value = u32::from_le_bytes(
        bytes
            .get(*offset..end)
            .ok_or("truncated SFP1 input")?
            .try_into()
            .unwrap(),
    );
    *offset = end;
    Ok(value)
}

fn read_mesh(path: &str) -> Result<Mesh, Box<dyn Error>> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(20 + 12 * (1_000_000 + 2_000_000) + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() < 20 || &bytes[..4] != b"SFP1" {
        return Err("invalid SFP1 header".into());
    }
    let mut offset = 4;
    let vertices = read_u32(&bytes, &mut offset)? as usize;
    let faces = read_u32(&bytes, &mut offset)? as usize;
    let _target = read_u32(&bytes, &mut offset)?;
    let _policy = read_u32(&bytes, &mut offset)?;
    if !(3..=1_000_000).contains(&vertices)
        || !(1..=2_000_000).contains(&faces)
        || bytes.len() != 20 + 12 * (vertices + faces)
    {
        return Err("SFP1 indexed mesh outside bounds".into());
    }
    let mut points = Vec::with_capacity(vertices);
    for _ in 0..vertices {
        let point = std::array::from_fn(|_| f32::from_bits(read_u32(&bytes, &mut offset).unwrap()));
        if point.iter().any(|value| !value.is_finite()) {
            return Err("nonfinite SFP1 coordinate".into());
        }
        points.push(point);
    }
    let mut triangles = Vec::with_capacity(faces);
    for _ in 0..faces {
        let face = std::array::from_fn(|_| read_u32(&bytes, &mut offset).unwrap());
        if face.iter().any(|&index| index as usize >= vertices)
            || face[0] == face[1]
            || face[1] == face[2]
            || face[2] == face[0]
        {
            return Err("invalid SFP1 triangle indices".into());
        }
        triangles.push(face);
    }
    Ok(Mesh::new(points, triangles)?)
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if !(3..=4).contains(&args.len()) {
        return Err("usage: proximity-screen A.sfp B.sfp OUTPUT.pdm [SAMPLES]".into());
    }
    let samples: usize = args
        .get(3)
        .map(|value| value.parse())
        .transpose()?
        .unwrap_or(0);
    if samples > 10_000 || (args.len() == 4 && samples == 0) {
        return Err("samples outside 1..10000".into());
    }
    let a = read_mesh(&args[0])?;
    let b = read_mesh(&args[1])?;
    let prepared_a = PreparedProximityMesh::new(&a)?;
    let prepared_b = PreparedProximityMesh::new(&b)?;
    let instance_a = prepared_a.identity();
    let instance_b = prepared_b.instance(Mat4::from_translation(Vec3::new(3.0, 0.0, 0.0)))?;
    let produce = || {
        black_box(instance_a).minimum_distance(black_box(instance_b), ProximityOptions::default())
    };
    let start = Instant::now();
    // Materialize every public witness/report field before stopping the clock,
    // not merely the scalar distance eventually written to PDM1.
    let result = black_box(produce()?);
    let one_shot_ms = start.elapsed().as_secs_f64() * 1_000.0;
    if result.relation != UnsignedSurfaceRelation::Separated
        || !result.distance.is_finite()
        || result.distance <= 0.0
    {
        return Err("expected finite positive separated minimum".into());
    }
    let mut warm_ms = Vec::with_capacity(samples);
    if samples > 0 {
        for index in 0..20 + samples {
            let start = Instant::now();
            let next = black_box(produce()?);
            let elapsed = start.elapsed().as_secs_f64() * 1_000.0;
            if next != result {
                return Err("nondeterministic minimum proximity result".into());
            }
            if index >= 20 {
                warm_ms.push(elapsed);
            }
        }
    }
    let mut output = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[2])?;
    output.write_all(b"PDM1")?;
    output.write_all(&result.distance.to_le_bytes())?;
    // Telemetry comes after ALL timed calls: do not prewarm the global pool
    // to hide first-query startup. This is its budget, not active worker use;
    // low-work queries retain the scalar path even when this budget is large.
    let thread_policy = json!({
        "mode": "scalar-prefix-then-default-rayon",
        "driver_threads": 1,
        "worker_pool_budget": rayon::current_num_threads(),
        "count_kind": "reported-pool-budget",
    });
    println!(
        "{}",
        json!({
            "schema": "photonmesh-proximity-screen-1", "library": "photonmesh",
            "rich_output_observed": true,
            "timed_scope": "prepared-fresh-full-rich-minimum-proximity-query",
            "binary_source_state": env!("CRATER_BINARY_SOURCE_STATE"),
            "build_profile": env!("CRATER_BUILD_PROFILE"),
            "build_flags": env!("CRATER_BUILD_FLAGS"),
            "a_vertices": a.vertex_count(), "a_triangles": a.triangle_count(),
            "b_vertices": b.vertex_count(), "b_triangles": b.triangle_count(),
            "translation_x": 3.0, "samples": samples,
            "warmups": if samples == 0 { 0 } else { 20 },
            "one_shot_ms": one_shot_ms, "warm_ms": warm_ms,
            "distance": result.distance, "node_pair_tests": result.node_pair_tests,
            "triangle_pair_tests": result.triangle_pair_tests,
            "thread_policy": thread_policy,
        })
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
