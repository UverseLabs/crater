//! Development screen, not certified competitor-matrix evidence.
//!
//! `cleanup-gpu-screen SCALE COPIES SAMPLES WORKLOAD` with SCALE = small |
//! medium | huge | giant (the feature-matrix deformed spheres) and WORKLOAD
//! = clean (the `clean_exact` matrix input, already clean) | soup (every
//! triangle with its own three vertices plus duplicated and repeated-index
//! faces, so the exact weld, degenerate and duplicate removal all act).
//! Options are the `clean_exact` contract (exact weld, zero-area removal,
//! same-winding duplicates, compaction). Lanes, COPIES meshes per call:
//!
//! - `cpu`: `cleanup_mesh_geometry` per copy;
//! - `gpu-resident`: every copy submitted, then each waited (output counts
//!   read, cleaned mesh resident on the GPU);
//! - `gpu-download`: the same, then each cleaned `Mesh` downloaded.
//!
//! Warmup of at least WARMUPS calls and 500 ms, two lane orders; the last
//! call of every GPU lane is compared bitwise with the CPU mesh outside the
//! timer. `CRATER_SCREEN_LANES=gpu-resident,gpu-download` runs only the
//! listed lanes (GPU A/B of cells whose CPU lane takes seconds).
use std::{error::Error, hint::black_box, time::Instant};

use crater::gpu_asset::GpuMeshDevice;
use crater::gpu_cleanup::GpuPreparedMeshCleanup;
use crater::{
    DegenerateFacePolicy, DuplicateFacePolicy, Mesh, MeshCleanupOptions, VertexWeld,
    WeldAttributePolicy, cleanup_mesh_geometry, primitives,
};
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const WARMUP_TIME: std::time::Duration = std::time::Duration::from_millis(500);

fn distribution(samples: Vec<f64>) -> Value {
    let mut ordered = samples.clone();
    ordered.sort_by(f64::total_cmp);
    let quantile = |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    json!({"median_ms": quantile(0.5), "p95_ms": quantile(0.95), "p99_ms": quantile(0.99)})
}

fn soup(base: &Mesh) -> Result<Mesh> {
    let mut vertices = Vec::with_capacity(base.triangle_count() * 3);
    let mut triangles = Vec::with_capacity(base.triangle_count() + base.triangle_count() / 4);
    for triangle in base.triangles() {
        let first = vertices.len() as u32;
        vertices.extend(triangle.map(|vertex| base.vertices()[vertex as usize]));
        triangles.push([first, first + 1, first + 2]);
    }
    for source in (0..base.triangle_count()).step_by(8) {
        let [a, b, c] = triangles[source];
        triangles.push([b, c, a]);
        triangles.push([a, a, c]);
    }
    Ok(Mesh::new(vertices, triangles)?)
}

fn same(gpu: &Mesh, cpu: &Mesh) -> bool {
    let bits = |mesh: &Mesh| -> Vec<[u32; 3]> {
        mesh.vertices().iter().map(|v| v.map(f32::to_bits)).collect()
    };
    bits(gpu) == bits(cpu) && gpu.triangles() == cpu.triangles()
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [scale, copies, samples, workload] = args.as_slice() else {
        return Err("usage: cleanup-gpu-screen SCALE COPIES SAMPLES clean|soup".into());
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
    let base = primitives::deformed_sphere(1.0, segments, rings)?;
    let mesh = match workload.as_str() {
        "clean" => base,
        "soup" => soup(&base)?,
        _ => return Err("workload must be clean|soup".into()),
    };
    let options = MeshCleanupOptions {
        weld: VertexWeld::Exact,
        weld_attributes: WeldAttributePolicy::KeepRepresentative,
        degenerate_faces: DegenerateFacePolicy::Remove { minimum_area: 0.0 },
        duplicate_faces: DuplicateFacePolicy::SameWinding,
        compact_unreferenced_vertices: true,
    };
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let prepare_start = Instant::now();
    let mut prepared: Vec<GpuPreparedMeshCleanup> = (0..copies)
        .map(|_| device.prepare_mesh_cleanup(&mesh))
        .collect::<std::result::Result<_, _>>()?;
    let prepare_ms = prepare_start.elapsed().as_secs_f64() * 1000.0;
    let meshes: Vec<_> = (0..copies).map(|_| mesh.clone()).collect();
    let reference = cleanup_mesh_geometry(&mesh, options)?;
    let warmups = if mesh.triangle_count() > 1_000_000 { 1 } else { 20 };
    let lanes = ["cpu", "gpu-resident", "gpu-download"];
    let only = std::env::var("CRATER_SCREEN_LANES").ok();
    let mut rounds = Vec::new();
    let mut cpu_decisions = 0;
    for (round, order) in [lanes, [lanes[2], lanes[1], lanes[0]]].into_iter().enumerate() {
        for lane in order {
            if only
                .as_deref()
                .is_some_and(|only| !only.split(',').any(|l| l == lane))
            {
                continue;
            }
            let mut times = Vec::with_capacity(samples);
            let warm_start = Instant::now();
            let mut warmed = 0usize;
            let mut first = None;
            loop {
                let warming = warmed < warmups || warm_start.elapsed() < WARMUP_TIME;
                let last = !warming && times.len() + 1 == samples;
                let start = Instant::now();
                let (stop, finals) = match lane {
                    "cpu" => {
                        let results: Vec<_> = meshes
                            .iter()
                            .map(|mesh| cleanup_mesh_geometry(mesh, options))
                            .collect::<std::result::Result<_, _>>()?;
                        black_box(&results);
                        (start.elapsed(), results)
                    }
                    "gpu-resident" => {
                        let mut outputs = Vec::with_capacity(copies);
                        for batch in prepared.iter_mut() {
                            outputs.push(batch.cleanup_resident(options)?);
                        }
                        for output in outputs.iter_mut() {
                            let counts = pollster::block_on(output.wait_retain())?;
                            cpu_decisions = counts.cpu_area_decisions;
                        }
                        black_box(&outputs);
                        let stop = start.elapsed();
                        let mut finals = Vec::new();
                        if last {
                            for output in outputs {
                                finals.push(pollster::block_on(output.download())?);
                            }
                        }
                        (stop, finals)
                    }
                    _ => {
                        let mut outputs = Vec::with_capacity(copies);
                        for batch in prepared.iter_mut() {
                            outputs.push(batch.cleanup_resident(options)?);
                        }
                        let results: Vec<_> = outputs
                            .into_iter()
                            .map(|output| pollster::block_on(output.download()))
                            .collect::<std::result::Result<_, _>>()?;
                        black_box(&results);
                        (start.elapsed(), results)
                    }
                };
                let elapsed = stop.as_secs_f64() * 1000.0;
                first.get_or_insert(elapsed);
                if warming {
                    warmed += 1;
                } else {
                    times.push(elapsed);
                }
                if last {
                    for result in &finals {
                        if !same(result, &reference) {
                            return Err(format!("{lane} differs from the CPU").into());
                        }
                    }
                    break;
                }
            }
            eprintln!("cleanup {workload} {scale} x{copies} round {round} {lane} done");
            rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                "distribution": distribution(times)}));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "mesh-cleanup-exact",
            "workload": workload, "scale": scale, "copies": copies,
            "input_vertices": mesh.vertex_count(), "input_triangles": mesh.triangle_count(),
            "output_vertices": reference.vertex_count(),
            "output_triangles": reference.triangle_count(),
            "cpu_area_decisions": cpu_decisions, "prepare_ms": prepare_ms,
            "warmups": warmups, "samples": samples, "rounds": rounds,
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
