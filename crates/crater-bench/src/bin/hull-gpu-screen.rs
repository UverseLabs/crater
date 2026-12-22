//! Development screen, not certified competitor-matrix evidence.
//!
//! `hull-gpu-screen SCALE COPIES SAMPLES [WARMUPS]`: exact 3D convex hull of
//! the shared deformed-sphere fixture's vertices (SCALE = small | medium |
//! huge | giant, `primitives::deformed_sphere(1.0, segments, rings)` as in
//! `feature-workload-manifest-hull-v1.json`), COPIES hulls per sample. Lanes:
//!
//! - `cpu-full`: `convex_hull_3d` (provenance, facets, dispositions);
//! - `cpu-geometry`: `convex_hull_geometry_3d` (the competitor-matrix lane);
//! - `gpu-full`: `GpuConvexHull::hull_3d` (points uploaded per call);
//! - `gpu-geometry`: `GpuConvexHull::hull_geometry_3d` (uploaded per call);
//! - `gpu-asset-geometry`: `GpuConvexHull::asset_hull_geometry_3d` on a
//!   resident `GpuMeshAsset` (no upload).
//!
//! Explicit `CRATER_SCREEN_LANES=gpu-complete-resident,gpu-complete-host`
//! selects the device-built solid (with the complete host download for the
//! second lane). These lanes reject a host fallback before reporting clocks.
//!
//! The last call of every lane is checked: GPU results must equal
//! `convex_hull_3d` (full struct or its geometry) exactly, and the CPU
//! geometry lane must have the same vertex set. Warmup of at least WARMUPS
//! (default 2) calls and 300 ms, then two lane orders. `first_ms` is the
//! first call of a lane in that round (one-hit; round 0 includes buffer
//! allocation). `CRATER_SCREEN_LANES=a,b` selects lanes;
//! `CRATER_HULL_DIRECTIONS=512,1024` adds GPU lanes per direction count
//! (suffix `@N`; the default count has no suffix).
//! `CRATER_HULL_REF_AB=1` runs `cpu-full` as a paired A/B: each sample
//! calls `convex_hull_3d` and the sorted reference construction
//! `convex_hull_3d_reference` (lane `cpu-full@ref`). The arm that goes first
//! alternates per sample and
//! starts differently in the two rounds, so neither arm always makes the
//! cold first call. Every result is checked against the sorted reference.
//! `CRATER_HULL_GPU_AB=BITS` pairs every GPU lane the same way with a
//! hull whose host construction switches are BITS
//! (`GpuConvexHull::set_construction_switches`; lane `@swBITS`).
//! `CRATER_SCREEN_EXPORT_OBJ=PATH` writes the fixture as OBJ (for the
//! competitor adapters) and exits. `CRATER_HULL_SQUASH=F` scales every z
//! by F (a thin input). `CRATER_HULL_CLASSIFY_AB=A,B` runs the GPU
//! lanes with classification kernel A (`CLASSIFY_VARIANTS`, 1-based; 0 is
//! the default) and pairs every sample with one through kernel B (lane suffix
//! `@kB`, the arm that goes first alternating per sample).
use std::{error::Error, hint::black_box, time::Instant};

use crater::convex::{
    ConvexHull3dGeometry, ConvexHullOptions, convex_hull_3d, convex_hull_3d_reference,
    convex_hull_geometry_3d,
};
use crater::gpu_asset::GpuMeshDevice;
use crater::gpu_convex::{GpuConvexHull, GpuHullOutput, GpuResidentHullBuilder};
use crater::mesh_io::{MeshExportOptions, MeshFileFormat, export_mesh};
use crater::primitives;
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

// The competitor-matrix runner's allocator, for every lane.
#[global_allocator]
static GLOBAL_ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

const WARMUPS: usize = 2;
const WARMUP_TIME: std::time::Duration = std::time::Duration::from_millis(300);
const LANES: [&str; 5] = [
    "cpu-full",
    "cpu-geometry",
    "gpu-full",
    "gpu-geometry",
    "gpu-asset-geometry",
];

fn distribution(samples: &[f64]) -> Value {
    let mut ordered = samples.to_vec();
    ordered.sort_by(f64::total_cmp);
    let quantile = |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    json!({"median_ms": quantile(0.5), "p95_ms": quantile(0.95), "p99_ms": quantile(0.99)})
}

fn vertex_keys(geometry: &ConvexHull3dGeometry) -> Vec<[u32; 3]> {
    let mut keys = match geometry {
        ConvexHull3dGeometry::Solid(mesh) => mesh
            .vertices()
            .iter()
            .map(|p| p.map(f32::to_bits))
            .collect::<Vec<_>>(),
        _ => Vec::new(),
    };
    keys.sort_unstable();
    keys
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (scale, copies, samples, warmup_calls) = match args.as_slice() {
        [scale, copies, samples] => (scale, copies.parse()?, samples.parse()?, WARMUPS),
        [scale, copies, samples, warmups] => {
            (scale, copies.parse()?, samples.parse()?, warmups.parse()?)
        }
        _ => return Err("usage: hull-gpu-screen SCALE COPIES SAMPLES [WARMUPS]".into()),
    };
    let (copies, samples): (usize, usize) = (copies, samples);
    let (segments, rings) = match scale.as_str() {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        _ => return Err("scale must be small|medium|huge|giant".into()),
    };
    let mesh = primitives::deformed_sphere(1.0, segments, rings)?;
    if let Ok(path) = std::env::var("CRATER_SCREEN_EXPORT_OBJ") {
        let export = export_mesh(&mesh, MeshFileFormat::Obj, MeshExportOptions::default())?;
        std::fs::write(path, export.bytes)?;
        return Ok(());
    }
    let mut points = mesh.vertices().to_vec();
    // A thin variant: z scaled by CRATER_HULL_SQUASH (the GPU lanes then
    // score box-normalized directions).
    if let Ok(squash) = std::env::var("CRATER_HULL_SQUASH") {
        let squash: f32 = squash.parse()?;
        for point in &mut points {
            point[2] *= squash;
        }
    }
    let options = ConvexHullOptions::default();
    // `CRATER_SCREEN_BACKEND=dx12` runs on D3D12 (FXC) instead of the
    // default adapter choice.
    let device = match std::env::var("CRATER_SCREEN_BACKEND").as_deref() {
        Ok("dx12") => pollster::block_on(GpuMeshDevice::request_with_backends(
            wgpu::Backends::DX12,
        ))?,
        _ => pollster::block_on(GpuMeshDevice::request())?,
    };
    let direction_counts = std::env::var("CRATER_HULL_DIRECTIONS")
        .ok()
        .map(|list| {
            list.split(',')
                .map(|n| n.trim().parse::<usize>())
                .collect::<std::result::Result<Vec<_>, _>>()
        })
        .transpose()?
        .unwrap_or_default();
    let classify_ab = std::env::var("CRATER_HULL_CLASSIFY_AB")
        .ok()
        .map(|list| -> Result<(usize, usize)> {
            let (a, b) = list.split_once(',').ok_or("CLASSIFY_AB is A,B")?;
            Ok((a.trim().parse()?, b.trim().parse()?))
        })
        .transpose()?;
    let tile_ab = classify_ab.is_some();
    let (arm_a, arm_b) = classify_ab.unwrap_or((0, 0));
    // Kernel compilation (FXC on D3D12) is part of constructing the hull.
    let construct_start = Instant::now();
    let default_hull = if tile_ab {
        GpuConvexHull::with_tile_classify(&device, crater::gpu_convex::DIRECTIONS)?
    } else {
        GpuConvexHull::new(&device)?
    };
    let construct_ms = construct_start.elapsed().as_secs_f64() * 1000.0;
    let mut hulls = vec![(String::new(), default_hull)];
    let switch_bits = std::env::var("CRATER_HULL_GPU_AB")
        .ok()
        .map(|bits| bits.parse::<u8>())
        .transpose()?;
    if tile_ab && switch_bits.is_some() {
        return Err(
            "CRATER_HULL_CLASSIFY_AB and CRATER_HULL_GPU_AB are exclusive".into(),
        );
    }
    let switched_hull = match switch_bits {
        Some(bits) => {
            let switched = GpuConvexHull::new(&device)?;
            switched.set_construction_switches(bits);
            Some(switched)
        }
        None => None,
    };
    for &count in &direction_counts {
        hulls.push((format!("@{count}"), GpuConvexHull::with_directions(&device, count)?));
    }
    let mut lanes = LANES[..2].iter().map(|lane| lane.to_string()).collect::<Vec<_>>();
    for (suffix, _) in &hulls {
        if suffix.is_empty() && !direction_counts.is_empty() {
            continue;
        }
        lanes.extend(LANES[2..].iter().map(|lane| format!("{lane}{suffix}")));
    }
    let mesh = crater::Mesh::new(points.clone(), mesh.triangles().to_vec())?;
    let asset = device.prepare_mesh(&mesh)?;
    let start = Instant::now();
    let reference = convex_hull_3d_reference(&points, options)?;
    let reference_ab = std::env::var_os("CRATER_HULL_REF_AB").is_some();
    let reference_ms = start.elapsed().as_secs_f64() * 1000.0;
    let reference_keys = vertex_keys(&reference.geometry);
    let only = std::env::var("CRATER_SCREEN_LANES").ok();
    let resident_names = ["gpu-complete-resident", "gpu-complete-host"];
    let mut resident_builder = None;
    let mut resident_construct_ms = None;
    if only.as_deref().is_some_and(|list| list.split(',').any(|name| resident_names.contains(&name))) {
        let start = Instant::now();
        resident_builder = Some(GpuResidentHullBuilder::new(&device)?);
        resident_construct_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
        lanes.extend(resident_names.map(str::to_owned));
    }
    let mut rounds = Vec::new();
    let mut used_gpu = json!({});
    let reversed: Vec<_> = lanes.iter().rev().cloned().collect();
    for (round, order) in [lanes.clone(), reversed].into_iter().enumerate() {
        for lane in order {
            let (kind, suffix) = match lane.find('@') {
                Some(at) => (&lane[..at], &lane[at..]),
                None => (lane.as_str(), ""),
            };
            if only
                .as_deref()
                .is_some_and(|only| !only.split(',').any(|l| l == kind || l == lane))
            {
                continue;
            }
            let hull = &hulls
                .iter()
                .find(|(s, _)| s == suffix)
                .expect("lane suffix has a hull")
                .1;
            let lane = lane.as_str();
            // The paired second arm: the sorted reference construction of
            // `cpu-full`, the same default GPU hull through classification
            // kernel B (`CRATER_HULL_CLASSIFY_AB`), or the switched hull
            // of a GPU lane.
            let (cap_lane, cap) = if resident_names.contains(&kind) {
                (String::new(), None)
            } else if tile_ab && kind.starts_with("gpu") {
                (
                    format!("{lane}@k{arm_b}"),
                    suffix.is_empty().then_some(hull),
                )
            } else if kind.starts_with("gpu") {
                (
                    format!("{lane}@sw{}", switch_bits.unwrap_or_default()),
                    switched_hull.as_ref(),
                )
            } else {
                (
                    format!("{lane}@ref"),
                    (reference_ab && kind == "cpu-full").then_some(hull),
                )
            };
            let mut times = Vec::with_capacity(samples);
            let mut cap_times = Vec::with_capacity(samples);
            let warm_start = Instant::now();
            let mut warmups = 0usize;
            let mut first = None;
            let mut cap_first = None;
            let mut iteration = 0usize;
            loop {
                let warming = warmups < warmup_calls || warm_start.elapsed() < WARMUP_TIME;
                let last = !warming && times.len() + 1 == samples;
                let arms = match cap {
                    Some(cap) if (iteration + round) % 2 == 0 => vec![(hull, false), (cap, true)],
                    Some(cap) => vec![(cap, true), (hull, false)],
                    None => vec![(hull, false)],
                };
                iteration += 1;
                for (hull, is_cap) in arms {
                    let lane = if is_cap { cap_lane.as_str() } else { lane };
                    if tile_ab {
                        hull.set_classify_variant(if is_cap { arm_b } else { arm_a });
                    }
                    let start = Instant::now();
                    let mut resident = Vec::new();
                    let mut full = Vec::new();
                    let mut geometries = Vec::new();
                    for _ in 0..copies {
                        match kind {
                            "cpu-full" if is_cap => {
                                full.push(convex_hull_3d_reference(&points, options)?)
                            }
                            "cpu-full" => full.push(convex_hull_3d(&points, options)?),
                            "cpu-geometry" => {
                                geometries.push(convex_hull_geometry_3d(&points, options)?)
                            }
                            "gpu-complete-resident" | "gpu-complete-host" => {
                                let builder = resident_builder.as_ref().expect("explicit resident lane");
                                let GpuHullOutput::Resident(result) = pollster::block_on(builder.hull_3d(&points, options))? else {
                                    return Err(format!("{lane}: input completed on host").into());
                                };
                                if kind == "gpu-complete-host" {
                                    full.push(pollster::block_on(result.materialize())?);
                                } else {
                                    resident.push(result);
                                }
                            }
                            "gpu-full" => {
                                full.push(pollster::block_on(hull.hull_3d(&points, options))?)
                            }
                            "gpu-geometry" => geometries
                                .push(pollster::block_on(hull.hull_geometry_3d(&points, options))?),
                            _ => geometries.push(pollster::block_on(
                                hull.asset_hull_geometry_3d(&asset, options),
                            )?),
                        }
                    }
                    black_box((&full, &geometries, &resident));
                    let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                    let (first, times) = if is_cap {
                        (&mut cap_first, &mut cap_times)
                    } else {
                        (&mut first, &mut times)
                    };
                    first.get_or_insert(elapsed);
                    if !warming {
                        times.push(elapsed);
                    }
                    if last {
                        for result in &resident {
                            full.push(pollster::block_on(result.materialize())?);
                        }
                        if resident_names.contains(&kind) {
                            used_gpu[lane] = json!(true);
                        } else if lane.starts_with("gpu") {
                            used_gpu[lane] = json!(hull.last_call_used_gpu());
                        }
                        for result in &full {
                            if *result != reference {
                                return Err(
                                    format!("{lane}: hull differs from convex_hull_3d").into()
                                );
                            }
                        }
                        for geometry in &geometries {
                            let equal = if kind == "cpu-geometry" {
                                vertex_keys(geometry) == reference_keys
                            } else {
                                *geometry == reference.geometry
                            };
                            if !equal {
                                return Err(format!("{lane}: geometry differs").into());
                            }
                        }
                    }
                }
                if warming {
                    warmups += 1;
                }
                if last {
                    break;
                }
            }
            eprintln!("hull {scale} x{copies} round {round} {lane} done");
            rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                "samples_ms": times, "distribution": distribution(&times)}));
            if cap.is_some() {
                rounds.push(json!({"round": round, "lane": cap_lane, "first_ms": cap_first,
                    "samples_ms": cap_times, "distribution": distribution(&cap_times),
                    "paired_with": lane}));
            }
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "convex-hull-3d",
            "scale": scale, "copies": copies, "points": points.len(),
            "hull_vertices": reference.vertex_sources.len(),
            "adapter": device.adapter_name(),
            "gpu_limits": std::env::var("CRATER_GPU_LIMITS").unwrap_or_default(),
            "rayon_threads": rayon::current_num_threads(),
            "construction_switches": hulls[0].1.construction_switches(),
            "classify_ab": [arm_a, arm_b], "construct_ms": construct_ms, "resident_construct_ms": resident_construct_ms,
            "backend": format!("{:?}", device.adapter_backend()),
            "reference_ms": reference_ms, "used_gpu": used_gpu,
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
