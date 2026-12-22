//! Development screen, not certified competitor-matrix evidence.
//!
//! `split-gpu-screen SCALE COPIES SAMPLES [Z]` with SCALE = small | medium |
//! huge | giant (the screens' deformed spheres), split by the plane `z = Z`
//! (default 0.125, the plane-slice screen's level):
//!
//! Lanes (`SPLIT_LANES`, default `cpu-only,gpu-cpu,gpu-cpu-stream,gpu-only`):
//!
//! - `cpu-only`: `split_mesh_by_plane` per member, result in host memory;
//! - `gpu-cpu` (GPU->CPU emit): every member's GPU split submitted, then all
//!   emitted to host memory as exact `PlaneSplit`s (`download_all`:
//!   readbacks in order, the CPU finishes in parallel; same contract as
//!   `cpu-only`); calls run back to back;
//! - `gpu-cpu-stream`: the same with two frames in flight per member (two
//!   prepared splitters per asset, both frames' readbacks queued before the
//!   finishes); one sample is two frames, reported per frame (sustained
//!   per-call time);
//! - `gpu-each`: each member split and emitted in turn (`download`);
//! - `gpu-only` (GPU preview): every member's split submitted, then each
//!   fence waited; the vertex ranks, triangle classes and active list stay
//!   resident (the exact meshes need the CPU finish of `gpu-cpu`).
//!
//! Warmup of at least 20 calls and 500 ms (`SPLIT_WARMUPS`, `SPLIT_WARMUP_MS`),
//! two lane orders. Timing ends
//! before the last call's verification, which requires the downloaded
//! results to equal `split_mesh_by_plane` exactly.
use std::{error::Error, hint::black_box, time::Instant};

use crater::gpu_asset::GpuMeshDevice;
use crater::gpu_split::{GpuPreparedPlaneSplitter, GpuResidentPlaneSplit};
use crater::{PlaneSplit, PlaneSplitOptions, SlicePlane, primitives, split_mesh_by_plane};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

// The same allocator as the feature matrix and the Trueform adapters.
#[cfg(windows)]
#[global_allocator]
static GLOBAL_ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const WARMUPS: usize = 20;
const WARMUP_MS: u64 = 500;

fn distribution(samples: Vec<f64>) -> Value {
    let mut ordered = samples.clone();
    ordered.sort_by(f64::total_cmp);
    let quantile = |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    json!({"median_ms": quantile(0.5), "p95_ms": quantile(0.95), "p99_ms": quantile(0.99)})
}

fn same(left: &PlaneSplit, right: &PlaneSplit) -> bool {
    left.negative.mesh == right.negative.mesh
        && left.negative.triangle_provenance == right.negative.triangle_provenance
        && left.positive.mesh == right.positive.mesh
        && left.positive.triangle_provenance == right.positive.triangle_provenance
        && left.contour == right.contour
        && left.capped == right.capped
}

// The audit below first compares every individual field. These digests retain
// a portable identity of the matching buffers without archiving entire meshes.
fn side_digest(vertices: &[[f32; 4]], triangles: &[[u32; 4]]) -> String {
    let mut digest = Sha256::new();
    digest.update((vertices.len() as u64).to_le_bytes());
    for p in vertices {
        for x in p {
            digest.update(x.to_bits().to_le_bytes());
        }
    }
    digest.update((triangles.len() as u64).to_le_bytes());
    for face in triangles {
        for index in face {
            digest.update(index.to_le_bytes());
        }
    }
    format!("{:x}", digest.finalize())
}

fn contour_digest(g: &crater::SliceResult) -> String {
    let mut digest = Sha256::new();
    for n in [
        g.diagnostics.positive_triangles,
        g.diagnostics.negative_triangles,
        g.diagnostics.crossing_triangles,
        g.diagnostics.coplanar_triangles,
        g.diagnostics.tangent_triangles,
        g.points.len(),
        g.segments.len(),
        g.polylines.len(),
        g.junctions.len(),
        g.tangents.len(),
        g.on_contour_edges.len(),
        g.coplanar_triangles.len(),
    ] {
        digest.update((n as u64).to_le_bytes());
    }
    for p in &g.points {
        let crater::SlicePointSource::Edge { vertices } = p.source else {
            unreachable!()
        };
        for key in vertices {
            digest.update(key.to_le_bytes());
        }
        for coordinate in p.position {
            digest.update(coordinate.to_bits().to_le_bytes());
        }
    }
    for s in &g.segments {
        assert_eq!(s.kind, crater::SliceSegmentKind::Crossing);
        for id in s.points {
            digest.update(id.to_le_bytes());
        }
        for &id in &s.source_triangles {
            digest.update(id.to_le_bytes());
        }
    }
    for path in &g.polylines {
        digest.update([u8::from(path.closed)]);
        digest.update((path.points.len() as u64).to_le_bytes());
        for &id in path.points.iter().chain(&path.segments) {
            digest.update(id.to_le_bytes());
        }
    }
    format!("{:x}", digest.finalize())
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (scale, copies, samples, z) = match args.as_slice() {
        [scale, copies, samples] => (scale, copies, samples, 0.125),
        [scale, copies, samples, z] => (scale, copies, samples, z.parse()?),
        _ => return Err("usage: split-gpu-screen SCALE COPIES SAMPLES [Z]".into()),
    };
    let (copies, samples): (usize, usize) = (copies.parse()?, samples.parse()?);
    let (segments, rings) = match scale.as_str() {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        _ => return Err("scale must be small|medium|huge|giant".into()),
    };
    let lanes: Vec<String> = std::env::var("SPLIT_LANES")
        .unwrap_or_else(|_| "cpu-only,gpu-cpu,gpu-cpu-stream,gpu-only".into())
        .split(',')
        .map(str::to_owned)
        .collect();
    rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build_global()?;
    let mesh = primitives::deformed_sphere(1.0, segments, rings)?;
    let plane = SlicePlane::from_point_normal([0.0, 0.0, z], [0.0, 0.0, 1.0])?;
    let options = PlaneSplitOptions::default();
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let assets: Vec<_> = (0..copies)
        .map(|_| device.prepare_mesh(&mesh))
        .collect::<std::result::Result<_, _>>()?;
    let classified = lanes.iter().any(|lane| {
        matches!(
            lane.as_str(),
            "gpu-only" | "gpu-cpu" | "gpu-each" | "gpu-cpu-stream"
        )
    });
    let mut side_meshes = assets
        .iter()
        .filter(|_| {
            lanes
                .iter()
                .any(|s| matches!(s.as_str(), "gpu-full" | "gpu-full-emit"))
        })
        .map(|a| device.prepare_split_meshes(a))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let mut splitters: Vec<GpuPreparedPlaneSplitter> = assets
        .iter()
        .filter(|_| classified)
        .map(|asset| device.prepare_plane_splitter(asset))
        .collect::<std::result::Result<_, _>>()?;
    let mut second_splitters: Vec<GpuPreparedPlaneSplitter> = assets
        .iter()
        .filter(|_| lanes.iter().any(|s| s == "gpu-cpu-stream"))
        .map(|asset| device.prepare_plane_splitter(asset))
        .collect::<std::result::Result<_, _>>()?;
    let meshes: Vec<_> = (0..copies).map(|_| mesh.clone()).collect();
    // Fewer warmups keep the slow CPU lane of Giant x10 near a minute.
    let warmup_calls: usize = std::env::var("SPLIT_WARMUPS").map_or(Ok(WARMUPS), |v| v.parse())?;
    let warmup_time = std::time::Duration::from_millis(
        std::env::var("SPLIT_WARMUP_MS").map_or(Ok(WARMUP_MS), |v| v.parse())?,
    );
    let reference = split_mesh_by_plane(&mesh, plane, options)?;
    let mut active_triangles = 0;
    let mut rounds = Vec::new();
    let reversed: Vec<String> = lanes.iter().rev().cloned().collect();
    for (round, order) in [lanes.clone(), reversed].into_iter().enumerate() {
        for lane in &order {
            let mut times = Vec::with_capacity(samples);
            let mut verified = Vec::new();
            let warm_start = Instant::now();
            let mut warmups = 0usize;
            let mut first = None;
            loop {
                let warming = warmups < warmup_calls || warm_start.elapsed() < warmup_time;
                let last = !warming && times.len() + 1 == samples;
                let start = Instant::now();
                let stop;
                let mut finals = Vec::new();
                match lane.as_str() {
                    "cpu-only" => {
                        let results: Vec<_> = meshes
                            .iter()
                            .map(|mesh| split_mesh_by_plane(mesh, plane, options))
                            .collect::<std::result::Result<_, _>>()?;
                        stop = start.elapsed();
                        black_box(&results);
                        if last {
                            finals = results;
                        }
                    }
                    "gpu-cpu-stream" => {
                        let mut outputs = Vec::with_capacity(2 * copies);
                        for ((splitter, second), asset) in splitters
                            .iter_mut()
                            .zip(second_splitters.iter_mut())
                            .zip(&assets)
                        {
                            outputs.push(splitter.split_resident(asset, plane, options)?);
                            outputs.push(second.split_resident(asset, plane, options)?);
                        }
                        let results =
                            pollster::block_on(GpuResidentPlaneSplit::download_all(outputs))?;
                        // Two frames per sample: report the per-frame time.
                        stop = start.elapsed() / 2;
                        black_box(&results);
                        if last {
                            finals = results.into_iter().step_by(2).collect();
                        }
                    }
                    "gpu-cpu" => {
                        let mut outputs = Vec::with_capacity(copies);
                        for (splitter, asset) in splitters.iter_mut().zip(&assets) {
                            outputs.push(splitter.split_resident(asset, plane, options)?);
                        }
                        let results =
                            pollster::block_on(GpuResidentPlaneSplit::download_all(outputs))?;
                        stop = start.elapsed();
                        black_box(&results);
                        if last {
                            finals = results;
                        }
                    }
                    "gpu-each" => {
                        let mut results = Vec::with_capacity(copies);
                        for (splitter, asset) in splitters.iter_mut().zip(&assets) {
                            let output = splitter.split_resident(asset, plane, options)?;
                            results.push(pollster::block_on(output.download())?);
                        }
                        stop = start.elapsed();
                        black_box(&results);
                        if last {
                            finals = results;
                        }
                    }
                    "gpu-full-emit" => {
                        let mut outputs = Vec::with_capacity(copies);
                        for (splitter, asset) in side_meshes.iter_mut().zip(&assets) {
                            outputs.push(
                                splitter
                                    .split(asset, plane, options)?
                                    .ok_or("unsupported split options")?,
                            );
                        }
                        let mut results = Vec::with_capacity(copies);
                        for output in outputs {
                            results.push(pollster::block_on(
                                crater::gpu_split::GpuPlaneSplitOutput::Resident(output).download(),
                            )?);
                        }
                        stop = start.elapsed();
                        black_box(&results);
                        if last {
                            finals = results;
                        }
                    }
                    "gpu-full" => {
                        let mut outputs = Vec::with_capacity(copies);
                        for (splitter, asset) in side_meshes.iter_mut().zip(&assets) {
                            outputs.push(
                                splitter
                                    .split(asset, plane, options)?
                                    .ok_or("unsupported split channels or caps")?,
                            );
                        }
                        for output in &mut outputs {
                            black_box(
                                pollster::block_on(output.wait_retain())?
                                    .ok_or("uncertified full split contour")?,
                            );
                        }
                        stop = start.elapsed();
                        if last {
                            for mut output in outputs {
                                let contour = pollster::block_on(output.readback_contour())?
                                    .ok_or("uncertified contour readback")?;
                                assert_eq!(contour, reference.contour);
                                for (actual, expected) in
                                    contour.points.iter().zip(&reference.contour.points)
                                {
                                    assert_eq!(
                                        actual.position.map(f64::to_bits),
                                        expected.position.map(f64::to_bits)
                                    );
                                }
                                assert!(!reference.capped);
                                let sides = pollster::block_on(output.readback())?
                                    .ok_or("uncertified sides readback")?;
                                verified.push(json!({"side_words_sha256":sides.each_ref().map(|(v,t)|side_digest(v,t)),
                                    "contour_sha256":contour_digest(&contour),"contour_points":contour.points.len(),
                                    "contour_segments":contour.segments.len(),"contour_polylines":contour.polylines.len()}));
                                for ((vertices, faces), expected) in sides
                                    .into_iter()
                                    .zip([&reference.negative, &reference.positive])
                                {
                                    let Some(mesh) = expected.mesh.as_ref() else {
                                        assert!(vertices.is_empty() && faces.is_empty());
                                        continue;
                                    };
                                    assert_eq!(vertices.len(), mesh.vertex_count());
                                    assert_eq!(faces.len(), mesh.triangle_count());
                                    for (v, p) in vertices.iter().zip(mesh.vertices()) {
                                        assert_eq!(
                                            [v[0].to_bits(), v[1].to_bits(), v[2].to_bits()],
                                            p.map(f32::to_bits)
                                        );
                                    }
                                    for ((f, t), source) in faces
                                        .iter()
                                        .zip(mesh.triangles())
                                        .zip(&expected.triangle_provenance)
                                    {
                                        assert_eq!(&f[..3], t);
                                        assert_eq!(
                                            crater::SplitTriangleSource::Source { triangle: f[3] },
                                            *source
                                        );
                                    }
                                }
                            }
                        }
                    }
                    "gpu-only" => {
                        let mut outputs = Vec::with_capacity(copies);
                        for (splitter, asset) in splitters.iter_mut().zip(&assets) {
                            outputs.push(splitter.split_resident(asset, plane, options)?);
                        }
                        for output in outputs.iter_mut() {
                            active_triangles =
                                pollster::block_on(output.wait_retain())?.active_triangles;
                        }
                        black_box(&outputs);
                        stop = start.elapsed();
                        if last {
                            for output in outputs {
                                finals.push(pollster::block_on(output.download())?);
                            }
                        }
                    }
                    other => return Err(format!("unknown lane {other}").into()),
                }
                let elapsed = stop.as_secs_f64() * 1000.0;
                first.get_or_insert(elapsed);
                if warming {
                    warmups += 1;
                } else {
                    times.push(elapsed);
                }
                if last {
                    if lane != "gpu-full"
                        && (finals.len() != copies
                            || finals.iter().any(|result| !same(result, &reference)))
                    {
                        return Err(
                            format!("{lane} result differs from split_mesh_by_plane").into()
                        );
                    }
                    break;
                }
            }
            eprintln!("split {scale} x{copies} round {round} {lane} done");
            rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                "verified_full_readbacks":verified,"samples_ms":times,"distribution": distribution(times)}));
        }
    }
    let side = |side: &crater::SplitMeshSide| {
        side.mesh
            .as_ref()
            .map_or((0, 0), |mesh| (mesh.vertex_count(), mesh.triangle_count()))
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "plane-split",
            "adapter":device.adapter_name(),"backend":format!("{:?}",device.adapter_backend()),"scale": scale, "copies": copies, "z": z,
            "triangles": mesh.triangle_count(), "vertices": mesh.vertex_count(),
            "negative_vertices_triangles": side(&reference.negative),
            "positive_vertices_triangles": side(&reference.positive),
            "segments": reference.contour.segments.len(),
            "active_triangles": active_triangles,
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
