//! Development screen, not certified competitor-matrix evidence.
//!
//! `mesh-normals-gpu-screen SCALE COPIES SAMPLES KIND` with SCALE = small |
//! medium | huge | giant (deformed spheres) and KIND = face | area | uniform
//! | angle: face normals or weighted vertex normals of COPIES prepared
//! assets, in the three lanes of the benchmark brief plus two host variants:
//!
//! - `cpu-only`: `face_normals` / `vertex_normals` per copy, result in host
//!   memory, no upload;
//! - `cpu-prepared`: the same bits from prepared host state. Vertex normals:
//!   `PreparedVertexNormals::normals` (incidence rows built once before the
//!   clock, a fresh output per call). Face normals have no topology to
//!   prepare; the lane is `face_normals_into` writing into an output kept
//!   between calls, which isolates the cost of a fresh output;
//! - `cpu-f32` (area only): `vertex_normals_area_f32`, the library's f32
//!   area-weighted variant (f32 crosses and sums, the precision class of the
//!   f32 competitors; not the bits of `vertex_normals`);
//! - `gpu-only`: every copy's normals computed into its resident buffer in
//!   one group submission; the clock stops at the completion fence;
//! - `gpu-cpu`: every copy's normals both resident and in host memory with
//!   the same bits. Face, area and uniform:
//!   `compute_*_resident_and_host` (the GPU computes the resident field, the
//!   CPU's bits in exact software binary64, while the CPU writes the host
//!   copy from the asset's mirrors), then the completion wait; nothing but
//!   the completion word crosses the bus. Angle: as `gpu-cpu-download`;
//! - `gpu-cpu-download`: every copy's normals computed resident, then each
//!   emitted to host memory (`download`, 12 bytes per element over the bus)
//!   inside the clock, calls back to back;
//!
//! Warmup of at least 20 calls and 500 ms, two lane orders. The last call of
//! the CPU-visible lanes is compared with the CPU normals (componentwise
//! within 1e-4; the resident contracts are certified by the crate tests).
//! `cpu-prepared` must equal `cpu-only` bit for bit, and so must every lane
//! of face, area and uniform normals (the GPU kernels carry the CPU's bits).
// The competitors' runners allocate with mimalloc (Trueform's own, MeshLib's
// packaged one). With the Windows system heap every large fresh output is
// mapped and faulted in again per call, which the lanes that return an owned
// result would pay and the competitors would not.
#[cfg(windows)]
#[global_allocator]
static GLOBAL_ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::{error::Error, hint::black_box, time::Instant};

use crater::gpu_asset::{GpuMeshAsset, GpuMeshDevice};
use crater::{
    Mesh, PreparedVertexNormals, VertexNormalWeighting, face_normals, face_normals_into,
    prepare_vertex_normals_area, primitives, vertex_normals, vertex_normals_area_f32,
};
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

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Face,
    Vertex(VertexNormalWeighting),
}

fn cpu(mesh: &Mesh, kind: Kind) -> Vec<[f32; 3]> {
    match kind {
        Kind::Face => face_normals(mesh),
        Kind::Vertex(weighting) => vertex_normals(mesh, weighting),
    }
}

fn gpu_download(asset: &mut GpuMeshAsset, kind: Kind) -> Result<Vec<[f32; 3]>> {
    Ok(match kind {
        Kind::Face => pollster::block_on(asset.compute_face_normals_resident()?.download())?,
        Kind::Vertex(VertexNormalWeighting::Area) => {
            pollster::block_on(asset.compute_vertex_normals_resident()?.download())?
        }
        Kind::Vertex(VertexNormalWeighting::Uniform) => {
            pollster::block_on(asset.compute_uniform_vertex_normals_resident()?.download())?
        }
        Kind::Vertex(VertexNormalWeighting::Angle) => pollster::block_on(
            asset
                .compute_angle_weighted_vertex_normals_resident()?
                .download(),
        )?,
    })
}

fn same_bits(left: &[[f32; 3]], right: &[[f32; 3]]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(a, b)| a.map(f32::to_bits) == b.map(f32::to_bits))
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [scale, copies, samples, kind] = args.as_slice() else {
        return Err(
            "usage: mesh-normals-gpu-screen SCALE COPIES SAMPLES face|area|uniform|angle".into(),
        );
    };
    let (copies, samples): (usize, usize) = (copies.parse()?, samples.parse()?);
    let kind = match kind.as_str() {
        "face" => Kind::Face,
        "area" => Kind::Vertex(VertexNormalWeighting::Area),
        "uniform" => Kind::Vertex(VertexNormalWeighting::Uniform),
        "angle" => Kind::Vertex(VertexNormalWeighting::Angle),
        _ => return Err("kind must be face|area|uniform|angle".into()),
    };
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
    // The exact normal pipelines are built on first use; build them with the
    // device (competitor kernels are compiled ahead of time too).
    let pipelines_start = Instant::now();
    device.prepare_normal_pipelines();
    let pipelines_ms = pipelines_start.elapsed().as_secs_f64() * 1000.0;
    let mut assets: Vec<GpuMeshAsset> = (0..copies)
        .map(|_| device.prepare_mesh(&mesh))
        .collect::<std::result::Result<_, _>>()?;
    let meshes: Vec<_> = (0..copies).map(|_| mesh.clone()).collect();
    let prepare_start = Instant::now();
    let prepared: Vec<_> = meshes.iter().map(PreparedVertexNormals::new).collect();
    let prepare_ms = prepare_start.elapsed().as_secs_f64() * 1000.0 / copies as f64;
    let reference = cpu(&mesh, kind);
    let mut kept: Vec<Vec<[f32; 3]>> = vec![Vec::new(); copies];
    let mut lanes = vec![
        "cpu-only",
        "cpu-prepared",
        "gpu-only",
        "gpu-cpu",
        "gpu-cpu-download",
    ];
    if kind == Kind::Vertex(VertexNormalWeighting::Area) {
        lanes.insert(2, "cpu-f32");
        for mesh in &meshes {
            prepare_vertex_normals_area(mesh);
        }
    }
    let reversed: Vec<_> = lanes.iter().rev().copied().collect();
    let mut rounds = Vec::new();
    for (round, order) in [lanes, reversed].into_iter().enumerate() {
        for lane in order {
            let mut times = Vec::with_capacity(samples);
            let warm_start = Instant::now();
            let mut warmups = 0usize;
            let mut first = None;
            loop {
                let warming = warmups < WARMUPS || warm_start.elapsed() < WARMUP_TIME;
                let last = !warming && times.len() + 1 == samples;
                let start = Instant::now();
                let mut finals: Vec<Vec<[f32; 3]>> = Vec::new();
                match lane {
                    "cpu-only" => {
                        finals = meshes.iter().map(|mesh| cpu(mesh, kind)).collect();
                        black_box(&finals);
                    }
                    "cpu-prepared" => match kind {
                        Kind::Face => {
                            for (mesh, output) in meshes.iter().zip(kept.iter_mut()) {
                                face_normals_into(mesh, output);
                            }
                            black_box(&kept);
                        }
                        Kind::Vertex(weighting) => {
                            finals = prepared
                                .iter()
                                .map(|rows| rows.normals(weighting))
                                .collect();
                            black_box(&finals);
                        }
                    },
                    "cpu-f32" => {
                        finals = meshes.iter().map(vertex_normals_area_f32).collect();
                        black_box(&finals);
                    }
                    "gpu-only" => {
                        match kind {
                            Kind::Face => pollster::block_on(
                                GpuMeshAsset::compute_face_normals_resident_group(
                                    assets.iter_mut(),
                                )?
                                .wait(),
                            )?,
                            Kind::Vertex(weighting) => pollster::block_on(
                                GpuMeshAsset::compute_vertex_normals_resident_group(
                                    assets.iter_mut(),
                                    weighting,
                                )?
                                .wait(),
                            )?,
                        }
                        finals.clear();
                    }
                    "gpu-cpu" if kind != Kind::Vertex(VertexNormalWeighting::Angle) => {
                        for asset in assets.iter_mut() {
                            let mut host = Vec::new();
                            match kind {
                                Kind::Face => pollster::block_on(
                                    asset
                                        .compute_face_normals_resident_and_host(&mut host)?
                                        .wait(),
                                )?,
                                Kind::Vertex(weighting) => pollster::block_on(
                                    asset
                                        .compute_vertex_normals_resident_and_host(
                                            weighting, &mut host,
                                        )?
                                        .wait(),
                                )?,
                            }
                            finals.push(host);
                        }
                        black_box(&finals);
                    }
                    _ => {
                        for asset in assets.iter_mut() {
                            finals.push(gpu_download(asset, kind)?);
                        }
                        black_box(&finals);
                    }
                }
                let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                first.get_or_insert(elapsed);
                if warming {
                    warmups += 1;
                } else {
                    times.push(elapsed);
                }
                if last {
                    if lane == "gpu-only" {
                        // Exactness check outside the clock.
                        finals = assets
                            .iter_mut()
                            .map(|asset| gpu_download(asset, kind))
                            .collect::<Result<_>>()?;
                    }
                    if lane == "cpu-prepared" && kind == Kind::Face {
                        finals = kept.clone();
                    }
                    for normals in &finals {
                        let worst = normals
                            .iter()
                            .zip(&reference)
                            .flat_map(|(a, b)| (0..3).map(move |k| (a[k] - b[k]).abs()))
                            .fold(0.0f32, f32::max);
                        if normals.len() != reference.len() || worst > 1.0e-4 {
                            return Err(format!("{lane}: normals differ by {worst}").into());
                        }
                        // The host lanes are the CPU definition itself.
                        // Every lane but cpu-f32 (its own f32 definition) and
                        // the angle GPU kernel carries them too.
                        let exact_gpu = kind != Kind::Vertex(VertexNormalWeighting::Angle);
                        if (matches!(lane, "cpu-only" | "cpu-prepared") || exact_gpu)
                            && lane != "cpu-f32"
                            && !same_bits(normals, &reference)
                        {
                            return Err(format!("{lane}: not the CPU bits").into());
                        }
                    }
                    break;
                }
            }
            eprintln!("mesh normals {scale} x{copies} round {round} {lane} done");
            rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                "distribution": distribution(times)}));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "mesh-normals",
            "normals": args[3], "scale": scale, "copies": copies,
            "triangles": mesh.triangle_count(), "vertices": mesh.vertex_count(),
            "warmups": WARMUPS, "samples": samples, "prepare_rows_ms": prepare_ms,
            "normal_pipelines_ms": pipelines_ms,
            "adapter": format!("{} ({:?})", device.adapter_name(), device.adapter_backend()),
            "rounds": rounds,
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
