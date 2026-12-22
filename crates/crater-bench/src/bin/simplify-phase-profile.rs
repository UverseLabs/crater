//! Development profile, not certified competitor-matrix evidence.
//!
//! `simplify-phase-profile SCALE FIXTURE RATIO SAMPLES` with SCALE = small |
//! medium | huge | giant and FIXTURE = sphere (the screens' deformed spheres,
//! closed) | grid (a wavy open grid with the sphere's vertex count, whose
//! preserved boundary takes the general, non-fast-path code). Runs
//! `simplify_mesh_profiled` SAMPLES times after one warmup and prints the
//! median of every phase and of the whole call as JSON.
use std::{error::Error, hint::black_box, time::Instant};

use crater::{Mesh, MeshSimplifyOptions, primitives, simplify_mesh_profiled};
use serde_json::json;

#[cfg(windows)]
#[global_allocator]
static GLOBAL_ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// The screens' fixture: a deformed sphere, or a wavy open grid of the same
/// vertex budget.
fn fixture(scale: &str, kind: &str) -> Result<Mesh> {
    let (segments, rings) = match scale {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        _ => return Err("scale must be small|medium|huge|giant".into()),
    };
    match kind {
        "sphere" => Ok(primitives::deformed_sphere(1.0, segments, rings)?),
        "grid" => {
            let (w, h) = (segments, rings + 1);
            let vertices = (0..h)
                .flat_map(|y| {
                    (0..w).map(move |x| {
                        let (u, v) = (x as f32 / w as f32, y as f32 / h as f32);
                        let z = 0.08 * (u * 9.0).sin() * (v * 7.0).cos() + 0.04 * (u * v * 13.0).sin();
                        [u, v, z]
                    })
                })
                .collect();
            let mut triangles = Vec::new();
            for y in 0..h - 1 {
                for x in 0..w - 1 {
                    let a = y * w + x;
                    triangles.push([a, a + 1, a + w]);
                    triangles.push([a + 1, a + w + 1, a + w]);
                }
            }
            Ok(Mesh::new(vertices, triangles)?)
        }
        _ => Err("fixture must be sphere|grid".into()),
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [scale, kind, ratio, samples] = args.as_slice() else {
        return Err("usage: simplify-phase-profile SCALE FIXTURE RATIO SAMPLES".into());
    };
    let ratio: f32 = ratio.parse()?;
    let samples: usize = samples.parse()?;
    let mesh = fixture(scale, kind)?;
    let options = MeshSimplifyOptions::triangle_ratio(ratio);
    black_box(simplify_mesh_profiled(&mesh, options)?);
    let mut phases: [Vec<f64>; 10] = Default::default();
    let mut achieved = 0;
    let mut counters = json!(null);
    for _ in 0..samples {
        let start = Instant::now();
        let (result, times) = simplify_mesh_profiled(&mesh, options)?;
        let total = start.elapsed().as_secs_f64() * 1000.0;
        achieved = result.mesh.triangle_count();
        let report = &result.report;
        counters = json!({"accepted": report.accepted_collapses,
            "attempts": report.candidate_attempts,
            "stale": report.rejections.stale_candidates,
            "policy_or_link": report.rejections.policy_or_link_condition,
            "normal": report.rejections.normal_deviation,
            "area": report.rejections.triangle_area,
            "duplicate": report.rejections.duplicate_facet,
            "overshoot": report.rejections.target_overshoot});
        black_box(&result);
        for (slot, value) in phases.iter_mut().zip([
            times.setup_ms,
            times.seed_wait_ms,
            times.initial_queue_ms,
            times.collapse_loop_ms,
            times.output_ms,
            total,
            times.loop_pop_ms,
            times.loop_validate_ms,
            times.loop_apply_ms,
            times.loop_refresh_ms,
        ]) {
            slot.push(value);
        }
    }
    let [setup, quadrics, queue, collapse, output, total, pop, validate, apply, refresh] =
        phases.map(median);
    println!(
        "{}",
        json!({
            "kind": "development-profile-not-certified", "op": "simplify-phases",
            "scale": scale, "fixture": kind, "ratio": ratio,
            "triangles": mesh.triangle_count(), "vertices": mesh.vertex_count(),
            "achieved_triangles": achieved, "samples": samples,
            "median_ms": {"setup": setup, "seed_wait": quadrics, "initial_queue": queue,
                "collapse_loop": collapse, "output": output, "total": total,
                "loop_pop": pop, "loop_validate": validate, "loop_apply": apply,
                "loop_refresh": refresh},
            "counters": counters,
            "collapse_loop_fraction": collapse / total,
        })
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}
