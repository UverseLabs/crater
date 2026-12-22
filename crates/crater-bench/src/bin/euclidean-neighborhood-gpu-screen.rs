//! Development screen, not certified competitor-matrix evidence.
//!
//! `euclidean-neighborhood-gpu-screen SCALE COPIES SAMPLES [WARMUPS]`:
//! all-vertex Euclidean radius neighborhoods of a deformed sphere (SCALE =
//! small | medium | huge | giant), radius 1.75 × 2π / segments (about 60
//! neighbors per vertex), center excluded, for COPIES prepared indices:
//!
//! - `cpu`: `VertexNeighborhoodIndex::all_euclidean_neighborhoods` (the
//!   serial x-slab scan);
//! - `gpu`: `all_euclidean_neighborhoods_gpu` (GPU candidate rows, exact CPU
//!   finish), the same `EuclideanNeighborhoods`;
//! - `gpu-ids`: `all_euclidean_neighbor_ids_gpu`, the same rows without
//!   distances or diagnostics (Trueform's output), emitted into host memory
//!   (the three-lane `gpu-cpu` lane; below 4096 vertices it runs the CPU
//!   scan);
//! - `gpu-ids-into`: `all_euclidean_neighbor_ids_gpu_into`, the same rows
//!   written into one host output per copy that every call reuses (a
//!   stream of frames; the `gpu-cpu` lane without fresh output pages);
//! - `gpu-ids-resident`: `all_euclidean_neighbor_ids_gpu_resident`, the
//!   same rows left resident on the GPU, the clock stops at the layout fence
//!   (the three-lane `gpu-only` lane; GPU at every size). The last call's
//!   rows are downloaded after the clock and compared.
//!
//! In the three-lane tables `cpu` is the `cpu-only` lane.
//!
//! Warmup of at least WARMUPS (default 3) calls and 500 ms, two lane orders;
//! the last result of each lane must equal the CPU result. Each copy's call
//! is timed; checking and dropping results are not.
//! `CRATER_SCREEN_LANES=gpu` skips the CPU lane where one call takes
//! many seconds; `reference_ms` times the one-hit CPU call.
use std::{error::Error, hint::black_box, time::Instant};

use crater::gpu_asset::GpuMeshDevice;
use crater::gpu_euclidean_neighborhood::EuclideanNeighborIds;
use crater::neighborhood::{NeighborhoodLimits, NeighborhoodOptions, VertexNeighborhoodIndex};
use crater::primitives;
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const WARMUPS: usize = 3;
const WARMUP_TIME: std::time::Duration = std::time::Duration::from_millis(500);

fn distribution(samples: Vec<f64>) -> Value {
    let mut ordered = samples.clone();
    ordered.sort_by(f64::total_cmp);
    let quantile = |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    let mean = samples.iter().sum::<f64>() / samples.len().max(1) as f64;
    json!({"median_ms": quantile(0.5), "p95_ms": quantile(0.95), "p99_ms": quantile(0.99),
        "mean_ms": mean})
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (scale, copies, samples, warmup_calls) = match args.as_slice() {
        [scale, copies, samples] => (scale, copies.parse()?, samples.parse()?, WARMUPS),
        [scale, copies, samples, warmups] => {
            (scale, copies.parse()?, samples.parse()?, warmups.parse()?)
        }
        _ => {
            return Err(
                "usage: euclidean-neighborhood-gpu-screen SCALE COPIES SAMPLES [WARMUPS]".into(),
            );
        }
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
    let radius = 1.75 * std::f64::consts::TAU / f64::from(segments);
    let options = NeighborhoodOptions::default();
    let limits = NeighborhoodLimits::default();
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let indices = (0..copies)
        .map(|_| VertexNeighborhoodIndex::new(&mesh, limits))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let start = Instant::now();
    let mut gpus = indices
        .iter()
        .map(|index| index.prepare_gpu_euclidean(&device))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let prepare_ms = start.elapsed().as_secs_f64() * 1000.0 / copies as f64;
    let only = std::env::var("CRATER_SCREEN_LANES").ok();
    // CRATER_SCREEN_REFERENCE_DIR: the CPU reference ids (offsets and
    // neighbor ids) of this scale are loaded from there when the selected
    // lanes need only ids (gpu-ids, gpu-ids-resident), else computed and
    // stored, so the GPU lock is not held through a 2-33 s CPU call.
    let ids_only = only
        .as_deref()
        .is_some_and(|only| only.split(',').all(|l| l.starts_with("gpu-ids")));
    let cache = std::env::var("CRATER_SCREEN_REFERENCE_DIR")
        .ok()
        .map(|dir| std::path::PathBuf::from(dir).join(format!("{scale}.ids")));
    let start = Instant::now();
    let (reference, reference_offsets, reference_ids) = match &cache {
        Some(path) if ids_only && path.exists() => {
            let bytes = std::fs::read(path)?;
            let words: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|chunk| u32::from_le_bytes(chunk.try_into().expect("four bytes")))
                .collect();
            let n = words[0] as usize;
            let offsets: Vec<usize> = words[1..n + 2].iter().map(|&w| w as usize).collect();
            (None, offsets, words[n + 2..].to_vec())
        }
        _ => {
            let reference = indices[0].all_euclidean_neighborhoods(radius, options, limits)?;
            let offsets = reference.packed_offsets().to_vec();
            let ids = reference.packed_neighbor_vertices().to_vec();
            if let Some(path) = &cache {
                let mut words = vec![(offsets.len() - 1) as u32];
                words.extend(offsets.iter().map(|&o| o as u32));
                words.extend_from_slice(&ids);
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                std::fs::write(path, bytes)?;
            }
            (Some(reference), offsets, ids)
        }
    };
    let reference_ms = start.elapsed().as_secs_f64() * 1000.0;
    let lanes = ["cpu", "gpu", "gpu-ids", "gpu-ids-into", "gpu-ids-resident"];
    // gpu-ids-into: one host output per copy, rewritten by every call.
    let mut outputs: Vec<EuclideanNeighborIds> = vec![Default::default(); copies];
    let mut reversed = lanes;
    reversed.reverse();
    let mut rounds = Vec::new();
    for (round, order) in [lanes, reversed].into_iter().enumerate() {
        for lane in order {
            if only
                .as_deref()
                .is_some_and(|only| !only.split(',').any(|l| l == lane))
            {
                continue;
            }
            let mut times = Vec::with_capacity(samples);
            let warm_start = Instant::now();
            let mut warmups = 0usize;
            let mut first = None;
            loop {
                let warming = warmups < warmup_calls || warm_start.elapsed() < WARMUP_TIME;
                let last = !warming && times.len() + 1 == samples;
                let mut elapsed = 0.0;
                let mut mismatch = false;
                for ((index, gpu), output) in indices.iter().zip(&mut gpus).zip(&mut outputs) {
                    let start = Instant::now();
                    if lane == "gpu-ids-into" {
                        pollster::block_on(index.all_euclidean_neighbor_ids_gpu_into(
                            gpu, radius, options, limits, output,
                        ))?;
                        elapsed += start.elapsed().as_secs_f64() * 1000.0;
                        if last
                            && (output.packed_offsets() != reference_offsets
                                || output.packed_neighbor_vertices() != reference_ids)
                        {
                            mismatch = true;
                        }
                        black_box(&*output);
                        continue;
                    }
                    if lane == "gpu-ids-resident" {
                        let rows = pollster::block_on(index.all_euclidean_neighbor_ids_gpu_resident(
                            gpu, radius, options, limits,
                        ))?;
                        black_box(rows.entry_count());
                        elapsed += start.elapsed().as_secs_f64() * 1000.0;
                        if last {
                            let ids = pollster::block_on(rows.download())?;
                            if ids.packed_offsets() != reference_offsets
                                || ids.packed_neighbor_vertices() != reference_ids
                            {
                                mismatch = true;
                            }
                        }
                        continue;
                    }
                    if lane == "gpu-ids" {
                        let ids = pollster::block_on(
                            index.all_euclidean_neighbor_ids_gpu(gpu, radius, options, limits),
                        )?;
                        elapsed += start.elapsed().as_secs_f64() * 1000.0;
                        if last
                            && (ids.packed_offsets() != reference_offsets
                                || ids.packed_neighbor_vertices() != reference_ids)
                        {
                            mismatch = true;
                        }
                        black_box(&ids);
                        continue;
                    }
                    let result = if lane == "cpu" {
                        index.all_euclidean_neighborhoods(radius, options, limits)?
                    } else {
                        pollster::block_on(
                            index.all_euclidean_neighborhoods_gpu(gpu, radius, options, limits),
                        )?
                    };
                    elapsed += start.elapsed().as_secs_f64() * 1000.0;
                    // Results are large: each is checked (last sample) and
                    // dropped before the next copy, outside the timing.
                    if last && Some(&result) != reference.as_ref() {
                        mismatch = true;
                    }
                    black_box(&result);
                }
                first.get_or_insert(elapsed);
                if warming {
                    warmups += 1;
                } else {
                    times.push(elapsed);
                }
                if last {
                    if mismatch {
                        return Err(format!("{lane} result differs from the CPU").into());
                    }
                    break;
                }
            }
            eprintln!("euclidean neighborhoods {scale} x{copies} round {round} {lane} done");
            rounds.push(json!({"round": round, "lane": lane, "first_ms": first,
                "distribution": distribution(times)}));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified",
            "op": "all-vertex-euclidean-neighborhoods",
            "scale": scale, "copies": copies, "vertices": mesh.vertex_count(),
            "radius": radius, "entries": reference_ids.len(),
            "candidate_tests": reference.as_ref().map(|r| r.diagnostics.candidate_tests),
            "reference_cached": reference.is_none(),
            "prepare_ms": prepare_ms, "reference_ms": reference_ms,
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
