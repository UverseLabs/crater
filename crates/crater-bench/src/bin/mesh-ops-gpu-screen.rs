//! Development screen, not certified competitor-matrix evidence.
//!
//! `mesh-ops-gpu-screen SCALE COPIES SAMPLES CPU_SAMPLES OPS [ROUNDS]`: resident
//! GPU mesh operations (`GpuMeshCopyEngine::copy_instances_resident`) on COPIES
//! attributed deformed spheres (SCALE = small | medium | huge | giant; positions,
//! normals, tangents, UVs, colors and per-triangle materials). OPS is a
//! comma list of:
//!
//! - `copy`: one instance, every triangle, dyadic non-uniform scale;
//! - `subset`: ordered preserve-vertex subset of every fourth triangle in
//!   descending order, identity transform;
//! - `concat`: two instances of the asset with two dyadic transforms (one
//!   reflected), the certified `mesh_copy_affine2_resident` workload;
//! - `compact`: the `subset` selection with compact vertex indexing (the
//!   unused vertices dropped, both reindex maps): the contract of the
//!   competitors' subsets. `cpu-only` lane only; the GPU engine keeps every
//!   vertex.
//! - `unique`: the `compact` subset through `extract_unique_mesh_triangles`
//!   (distinct IDs, direct u32 maps: Trueform's `reindexed_by_ids`
//!   contract). The GPU lanes copy the subset with compact vertex indexing
//!   (`GpuMeshCopyOptions::vertex_indexing = Compact`): the same mesh and
//!   provenance.
//!
//! Every call processes every member. Three lanes (the user's three-lane
//! protocol, 2026-11-07):
//!
//! - `gpu-only`: every member dispatched, then each waited through its
//!   four-byte completion fence; outputs stay resident;
//! - `gpu-cpu`: `copy_instances_host` per member: the GPU builds the
//!   resident copy while the CPU kernel computes the host `Mesh` and
//!   provenance maps from the asset's host arrays; the call returns when
//!   both are complete (wave 15: the host link is slower than host memory,
//!   so nothing is read back);
//! - `gpu-cpu-readback`: every member dispatched, then each
//!   `download_derived()`ed: the transformed vertex channels cross PCIe and
//!   indices/materials/provenance are derived on the host (the `gpu-cpu`
//!   lane before wave 15, kept as the A/B control);
//! - `gpu-cpu-full`: the same with `download()`, which also reads indices,
//!   materials and both provenance maps back;
//! - `cpu-only`: `concatenate_mesh_instances` / `extract_mesh_triangles`
//!   (preserve indexing) per member, result in host memory.
//!
//! Host results are held until the clock stops and dropped outside it, as
//! the competitor runners do (before wave 15 each member's result was
//! dropped inside the clock). The allocator is mimalloc on Windows, the
//! competitor-matrix runner's, for every lane; `--cfg
//! screen_system_allocator` keeps the system allocator. Warmup of at least 3 calls and 500 ms;
//! ROUNDS (default 2) alternates the lane order. `first_ms` is the first call
//! of round 0 (one hit); `sustained_ms` is the wall time of the measured
//! back-to-back stream divided by its calls. The last call of every lane is
//! compared with the CPU result: positions, indices, UVs, colors and
//! materials bit-exact, normals and tangents within 2e-5, and the
//! provenance maps equal.
#![allow(unexpected_cfgs)]
use std::{error::Error, hint::black_box, time::Instant};

use crater::gpu_asset::{GpuMeshAsset, GpuMeshDevice};
use crater::{
    GpuDownloadedMeshCopy, GpuMeshCopyEngine, GpuMeshCopyInstance, GpuMeshCopyOptions, Mat4, Mesh, MeshAttributes,
    MeshConcatenation, MeshInstance, MeshSubset, MeshSubsetOptions, UniqueMeshSubset, Vec3,
    VertexIndexingPolicy, extract_unique_mesh_triangles,
    concatenate_mesh_instances, extract_mesh_triangles, primitives,
};
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[cfg(all(windows, not(screen_system_allocator)))]
#[global_allocator]
static GLOBAL_ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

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

/// The feature matrix's attributed copy source: axis normals/tangents and
/// dyadic UVs/colors, so every transformed channel is exact in f32.
fn attributed(mesh: &Mesh) -> Result<Mesh> {
    let count = mesh.vertex_count();
    let (mut normals, mut tangents) = (Vec::with_capacity(count), Vec::with_capacity(count));
    let (mut uvs, mut colors) = (Vec::with_capacity(count), Vec::with_capacity(count));
    for index in 0..count {
        let (normal, tangent) = match index % 3 {
            0 => ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 1.0]),
            1 => ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0, -1.0]),
            _ => ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]),
        };
        normals.push(normal);
        tangents.push(tangent);
        uvs.push([
            ((index.wrapping_mul(17) & 255) as f32) / 256.0,
            ((index.wrapping_mul(29) & 255) as f32) / 256.0,
        ]);
        colors.push([
            ((index.wrapping_mul(7) & 255) as f32) / 256.0,
            ((index.wrapping_mul(11) & 255) as f32) / 256.0,
            ((index.wrapping_mul(13) & 255) as f32) / 256.0,
            1.0,
        ]);
    }
    let materials = (0..mesh.triangle_count())
        .map(|index| (index % 17) as u32)
        .collect();
    Ok(Mesh::new_with_attributes(
        mesh.vertices().to_vec(),
        mesh.triangles().to_vec(),
        MeshAttributes {
            normals: Some(normals),
            tangents: Some(tangents),
            tex_coords_0: Some(uvs),
            colors_0: Some(colors),
        },
        Some(materials),
    )?)
}

fn transforms() -> [Mat4; 2] {
    [
        Mat4::from_scale(Vec3::new(2.0, 0.5, 1.0)),
        Mat4::from_scale(Vec3::new(-0.5, 2.0, 1.0)),
    ]
}

/// Host result of one member: mesh plus flattened (input, element) maps.
struct HostResult {
    mesh: Mesh,
    vertex_sources: Vec<(u32, u32)>,
    triangle_sources: Vec<(u32, u32)>,
}

fn from_gpu(copy: GpuDownloadedMeshCopy) -> HostResult {
    HostResult {
        vertex_sources: copy
            .maps
            .output_vertex_sources
            .iter()
            .map(|s| (s.input, s.element))
            .collect(),
        triangle_sources: copy
            .maps
            .output_triangle_sources
            .iter()
            .map(|s| (s.input, s.element))
            .collect(),
        mesh: copy.mesh,
    }
}

/// The CPU function's own result: what the `cpu-only` clock covers. The
/// comparable [`HostResult`] is built outside the clock, for the checked
/// last call only (wave 15; the conversion used to be timed in every lane).
enum CpuResult {
    Subset(MeshSubset),
    Unique(UniqueMeshSubset),
    Concatenation(MeshConcatenation),
}

fn cpu_raw(op: &str, mesh: &Mesh, ids: &[u32]) -> Result<CpuResult> {
    let [t0, t1] = transforms();
    Ok(match op {
        "subset" => CpuResult::Subset(extract_mesh_triangles(
            mesh,
            ids,
            MeshSubsetOptions {
                vertex_indexing: VertexIndexingPolicy::Preserve,
                ..Default::default()
            },
        )?),
        "unique" => CpuResult::Unique(extract_unique_mesh_triangles(
            mesh,
            ids,
            MeshSubsetOptions {
                vertex_indexing: VertexIndexingPolicy::Compact,
                ..Default::default()
            },
        )?),
        "compact" => CpuResult::Subset(extract_mesh_triangles(
            mesh,
            ids,
            MeshSubsetOptions {
                vertex_indexing: VertexIndexingPolicy::Compact,
                ..Default::default()
            },
        )?),
        _ => {
            let instances = if op == "copy" {
                vec![MeshInstance::with_transform(mesh, t0)]
            } else {
                vec![
                    MeshInstance::with_transform(mesh, t0),
                    MeshInstance::with_transform(mesh, t1),
                ]
            };
            CpuResult::Concatenation(concatenate_mesh_instances(&instances, Default::default())?)
        }
    })
}

fn cpu_op(op: &str, mesh: &Mesh, ids: &[u32]) -> Result<HostResult> {
    Ok(from_cpu(cpu_raw(op, mesh, ids)?))
}

fn from_cpu(result: CpuResult) -> HostResult {
    match result {
        CpuResult::Subset(subset) => {
            HostResult {
                vertex_sources: subset
                    .maps
                    .vertices
                    .output_to_source
                    .iter()
                    .map(|&v| (0, v))
                    .collect(),
                triangle_sources: subset
                    .maps
                    .triangles
                    .output_to_source
                    .iter()
                    .map(|&t| (0, t))
                    .collect(),
                mesh: subset.mesh,
            }
        }
        CpuResult::Unique(subset) => HostResult {
            vertex_sources: subset
                .maps
                .vertices
                .output_to_source()
                .iter()
                .map(|&v| (0, v))
                .collect(),
            triangle_sources: subset
                .maps
                .triangles
                .output_to_source()
                .iter()
                .map(|&t| (0, t))
                .collect(),
            mesh: subset.mesh,
        },
        CpuResult::Concatenation(result) => {
            HostResult {
                vertex_sources: result
                    .maps
                    .output_vertex_sources
                    .iter()
                    .map(|s| (s.input, s.element))
                    .collect(),
                triangle_sources: result
                    .maps
                    .output_triangle_sources
                    .iter()
                    .map(|s| (s.input, s.element))
                    .collect(),
                mesh: result.mesh,
            }
        }
    }
}

/// Compact vertex indexing for `unique`, the defaults otherwise.
fn gpu_options(op: &str) -> GpuMeshCopyOptions {
    GpuMeshCopyOptions {
        vertex_indexing: if op == "unique" {
            VertexIndexingPolicy::Compact
        } else {
            VertexIndexingPolicy::Preserve
        },
        ..Default::default()
    }
}

fn gpu_inputs<'a>(
    op: &str,
    asset: &'a GpuMeshAsset,
    ids: &'a [u32],
) -> Vec<GpuMeshCopyInstance<'a>> {
    let [t0, t1] = transforms();
    match op {
        "copy" => vec![GpuMeshCopyInstance::all(asset, t0)],
        "subset" | "unique" => vec![GpuMeshCopyInstance::subset(asset, Mat4::IDENTITY, ids)],
        _ => vec![
            GpuMeshCopyInstance::all(asset, t0),
            GpuMeshCopyInstance::all(asset, t1),
        ],
    }
}

/// FNV-1a over every array of a host result (bit patterns, in order):
/// positions, triangles, normals, tangents, UVs, colors, materials and both
/// provenance maps. Equal hashes from two library builds mean equal bits.
fn result_hash(result: &HostResult) -> String {
    fn feed(hash: &mut u64, words: impl Iterator<Item = u32>) {
        for word in words {
            for byte in word.to_le_bytes() {
                *hash = (*hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
            }
        }
        // Channel separator.
        *hash = (*hash ^ 0xff).wrapping_mul(0x100000001b3);
    }
    let mut hash = 0xcbf29ce484222325_u64;
    let mesh = &result.mesh;
    let attributes = mesh.attributes();
    feed(&mut hash, mesh.vertices().iter().flatten().map(|v| v.to_bits()));
    feed(&mut hash, mesh.triangles().iter().flatten().copied());
    feed(
        &mut hash,
        attributes.normals.iter().flatten().flatten().map(|v| v.to_bits()),
    );
    feed(
        &mut hash,
        attributes.tangents.iter().flatten().flatten().map(|v| v.to_bits()),
    );
    feed(
        &mut hash,
        attributes.tex_coords_0.iter().flatten().flatten().map(|v| v.to_bits()),
    );
    feed(
        &mut hash,
        attributes.colors_0.iter().flatten().flatten().map(|v| v.to_bits()),
    );
    feed(&mut hash, mesh.triangle_materials().into_iter().flatten().copied());
    feed(
        &mut hash,
        result.vertex_sources.iter().flat_map(|&(input, element)| [input, element]),
    );
    feed(
        &mut hash,
        result.triangle_sources.iter().flat_map(|&(input, element)| [input, element]),
    );
    format!("{hash:016x}")
}

fn check(actual: &HostResult, expected: &HostResult) -> Result<()> {
    let (a, e) = (&actual.mesh, &expected.mesh);
    if a.vertices() != e.vertices() {
        return Err("positions differ".into());
    }
    if a.triangles() != e.triangles() {
        return Err("triangles differ".into());
    }
    if a.triangle_materials() != e.triangle_materials() {
        return Err("materials differ".into());
    }
    let (aa, ea) = (a.attributes(), e.attributes());
    if aa.tex_coords_0 != ea.tex_coords_0 || aa.colors_0 != ea.colors_0 {
        return Err("UVs or colors differ".into());
    }
    let close = |x: &[f32], y: &[f32]| x.iter().zip(y).all(|(p, q)| (p - q).abs() <= 2.0e-5);
    // Absent on both sides for the positions-only source.
    if aa.normals.is_some() || ea.normals.is_some() {
        let normals = aa.normals.as_ref().zip(ea.normals.as_ref());
        if !normals.is_some_and(|(x, y)| {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| close(p, q))
        }) {
            return Err("normals differ".into());
        }
    }
    if aa.tangents.is_some() || ea.tangents.is_some() {
        let tangents = aa.tangents.as_ref().zip(ea.tangents.as_ref());
        if !tangents.is_some_and(|(x, y)| {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| close(p, q))
        }) {
            return Err("tangents differ".into());
        }
    }
    if actual.vertex_sources != expected.vertex_sources
        || actual.triangle_sources != expected.triangle_sources
    {
        return Err("provenance differs".into());
    }
    Ok(())
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (scale, copies, samples, cpu_samples, ops, round_count) = match args.as_slice() {
        [scale, copies, samples, cpu, ops] => (scale, copies, samples, cpu, ops, "2"),
        [scale, copies, samples, cpu, ops, rounds] => {
            (scale, copies, samples, cpu, ops, rounds.as_str())
        }
        _ => {
            return Err(
                "usage: mesh-ops-gpu-screen SCALE COPIES SAMPLES CPU_SAMPLES OPS [ROUNDS]".into(),
            );
        }
    };
    let (copies, samples, cpu_samples, round_count): (usize, usize, usize, usize) = (
        copies.parse()?,
        samples.parse()?,
        cpu_samples.parse()?,
        round_count.parse()?,
    );
    let (segments, rings) = match scale.as_str() {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        _ => return Err("scale must be small|medium|huge|giant".into()),
    };
    // 16 threads (the competitors' TBB pools); `RAYON_NUM_THREADS` overrides
    // it for the thread-count differential probe.
    let threads = std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(16);
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()?;
    // `MESH_OPS_SCREEN_CHANNELS=positions` (wave 15 competitor coverage): the
    // source carries positions and triangles only, the contract of the
    // competitor merges; the default keeps every channel.
    let channels = std::env::var("MESH_OPS_SCREEN_CHANNELS").unwrap_or_else(|_| "all".into());
    let base = primitives::deformed_sphere(1.0, segments, rings)?;
    let mesh = match channels.as_str() {
        "all" => attributed(&base)?,
        "positions" => base,
        _ => return Err("MESH_OPS_SCREEN_CHANNELS must be all|positions".into()),
    };
    let ids: Vec<u32> = (0..mesh.triangle_count() as u32).rev().step_by(4).collect();
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let meshes: Vec<Mesh> = (0..copies).map(|_| mesh.clone()).collect();
    let assets: Vec<GpuMeshAsset> = meshes
        .iter()
        .map(|member| device.prepare_mesh(member))
        .collect::<std::result::Result<_, _>>()?;
    let engine = pollster::block_on(GpuMeshCopyEngine::new(device.clone()))?;
    let mut cases = Vec::new();
    for op in ops.split(',') {
        if !matches!(op, "copy" | "subset" | "concat" | "compact" | "unique") {
            return Err(format!("unknown op {op}").into());
        }
        let expected = cpu_op(op, &mesh, &ids)?;
        let lanes = [
            "cpu-only",
            "gpu-only",
            "gpu-cpu",
            "gpu-cpu-readback",
            "gpu-cpu-full",
        ];
        let reversed = [
            "gpu-cpu-full",
            "gpu-cpu-readback",
            "gpu-cpu",
            "gpu-only",
            "cpu-only",
        ];
        let mut rounds = Vec::new();
        for (round, order) in [lanes, reversed].into_iter().take(round_count).enumerate() {
            for lane in order {
                if op == "compact" && lane != "cpu-only" {
                    continue;
                }
                // `MESH_OPS_SCREEN_LANES=a,b` runs only those lanes.
                if std::env::var("MESH_OPS_SCREEN_LANES")
                    .is_ok_and(|wanted| !wanted.split(',').any(|name| name == lane))
                {
                    continue;
                }
                let samples = if lane == "cpu-only" {
                    cpu_samples
                } else {
                    samples
                };
                let mut times = Vec::with_capacity(samples);
                let warm_start = Instant::now();
                let mut warmups = 0usize;
                let mut first = None;
                let mut stream_start = None;
                let mut stream_wall = 0.0;
                let mut output_bytes = 0u64;
                // gpu-only: the time until every member is dispatched.
                let mut dispatch_times = Vec::new();
                let last_hash;
                loop {
                    let warming = warmups < WARMUPS || warm_start.elapsed() < WARMUP_TIME;
                    let last = !warming && times.len() + 1 == samples;
                    let start = Instant::now();
                    let stop;
                    let mut dispatched = None;
                    let mut finals = Vec::new();
                    match lane {
                        "cpu-only" => {
                            let mut held = Vec::with_capacity(copies);
                            for member in &meshes {
                                held.push(cpu_raw(op, member, &ids)?);
                            }
                            black_box(&held);
                            stop = start.elapsed();
                            if last {
                                finals.extend(held.pop().map(from_cpu));
                            }
                        }
                        "gpu-cpu" => {
                            let mut held = Vec::with_capacity(copies);
                            for asset in &assets {
                                let inputs = gpu_inputs(op, asset, &ids);
                                held.push(pollster::block_on(
                                    engine.copy_instances_host(&inputs, gpu_options(op)),
                                )?);
                            }
                            black_box(&held);
                            stop = start.elapsed();
                            if last {
                                finals.extend(held.pop().map(|copy| from_gpu(copy.host)));
                            }
                        }
                        "gpu-cpu-readback" | "gpu-cpu-full" => {
                            let mut outputs = Vec::with_capacity(copies);
                            for asset in &assets {
                                let inputs = gpu_inputs(op, asset, &ids);
                                let output =
                                    engine.copy_instances_resident(&inputs, gpu_options(op))?;
                                outputs.push((output, inputs));
                            }
                            let mut held = Vec::with_capacity(copies);
                            for (output, inputs) in outputs {
                                held.push(if lane == "gpu-cpu-readback" {
                                    pollster::block_on(output.download_derived(&inputs))?
                                } else {
                                    pollster::block_on(output.download())?
                                });
                            }
                            black_box(&held);
                            stop = start.elapsed();
                            if last {
                                finals.extend(held.pop().map(from_gpu));
                            }
                        }
                        _ => {
                            let mut outputs = Vec::with_capacity(copies);
                            for asset in &assets {
                                outputs.push(engine.copy_instances_resident(
                                    &gpu_inputs(op, asset, &ids),
                                    gpu_options(op),
                                )?);
                            }
                            dispatched = Some(start.elapsed());
                            for output in outputs.iter_mut() {
                                pollster::block_on(output.wait())?;
                            }
                            black_box(&outputs);
                            stop = start.elapsed();
                            output_bytes = outputs.iter().map(|o| o.resident_bytes()).sum();
                            if last {
                                let output = outputs.pop().expect("one member");
                                finals.push(from_gpu(pollster::block_on(output.download())?));
                            }
                        }
                    }
                    let elapsed = stop.as_secs_f64() * 1000.0;
                    first.get_or_insert(elapsed);
                    if warming {
                        warmups += 1;
                    } else {
                        let stream = *stream_start.get_or_insert(start);
                        stream_wall = (start + stop - stream).as_secs_f64() * 1000.0;
                        times.push(elapsed);
                        dispatch_times.extend(dispatched.map(|d| d.as_secs_f64() * 1000.0));
                    }
                    if last {
                        for result in &finals {
                            check(result, &expected)?;
                        }
                        last_hash = finals.first().map(result_hash);
                        break;
                    }
                }
                eprintln!("mesh-ops {op} {scale} x{copies} round {round} {lane} done");
                let calls = times.len();
                dispatch_times.sort_by(f64::total_cmp);
                let dispatch_median = dispatch_times.get(dispatch_times.len() / 2).copied();
                rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                    "dispatch_median_ms": dispatch_median,
                    "samples": calls, "sustained_ms": stream_wall / calls as f64,
                    "resident_output_bytes": output_bytes,
                    "result_fnv1a": last_hash,
                    "distribution": distribution(times)}));
            }
        }
        cases.push(json!({"op": op, "output_vertices": expected.mesh.vertex_count(),
            "output_triangles": expected.mesh.triangle_count(),
            "cpu_result_fnv1a": result_hash(&expected), "rounds": rounds}));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "mesh-ops",
            "adapter": format!("{} ({:?})", device.adapter_name(), device.adapter_backend()),
            "protocol": "three-lanes-2026-11-07", "scale": scale, "copies": copies,
            "channels": channels,
            "allocator": if cfg!(all(windows, not(screen_system_allocator))) {
                "mimalloc"
            } else {
                "system"
            },
            "vertices": mesh.vertex_count(), "triangles": mesh.triangle_count(),
            "warmups": WARMUPS, "samples": samples, "cpu_samples": cpu_samples,
            "cases": cases,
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
