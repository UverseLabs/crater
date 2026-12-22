//! Development screen, not certified evidence.
//!
//! `simplify-phase-ab SCALE SAMPLES [RATIO] [FIXTURE] [LABEL]`: the default
//! sequential greedy `simplify_mesh` (conservative default options, count
//! target RATIO of the triangles, default 0.5) on the screens' fixtures
//! (`sphere` = deformed sphere, `grid` = wavy open grid, `chain` = the flat
//! strip whose collapses chain into one high-valence survivor per row: small
//! 4 x 300, medium 6 x 1,000, huge 6 x 3,000, giant 4 x 6,000 vertices), called on the main
//! thread. One warm call, then SAMPLES timed calls of `simplify_mesh`, then
//! one `simplify_mesh_profiled` call for the phase split. Prints one JSON line:
//! timed samples, the phase profile, counters and a SHA-256 of the complete
//! `Debug` rendering of the result (mesh and full report), so two builds can
//! be compared bit for bit.
use std::{error::Error, fmt::Write as _, hint::black_box, time::Instant};

use crater::{
    Mesh, MeshSimplifyOptions, SimplifyTarget, primitives, simplify_mesh, simplify_mesh_profiled,
};
use sha2::{Digest, Sha256};

#[cfg(windows)]
#[global_allocator]
static GLOBAL_ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// Flat `rows` x `cols` strip whose column spacing shrinks to the right
/// (integer coordinates, exact in f32): the zero-cost interior collapses pop
/// shortest first, from the right, so each row's survivor absorbs the row
/// and its valence grows to the strip length.
fn chain_strip(rows: u32, cols: u32) -> Result<Mesh> {
    let mut xs = Vec::with_capacity(cols as usize);
    let mut x = 0_u32;
    for k in 0..cols {
        xs.push(x as f32);
        x += cols + 1 - k;
    }
    let mut vertices = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            vertices.push([xs[c as usize], (r * 10 * cols) as f32, 0.0]);
        }
    }
    let mut triangles = Vec::new();
    for r in 0..rows - 1 {
        for c in 0..cols - 1 {
            let a = r * cols + c;
            triangles.push([a, a + 1, a + cols]);
            triangles.push([a + 1, a + cols + 1, a + cols]);
        }
    }
    Ok(Mesh::new(vertices, triangles)?)
}

fn fixture(scale: &str, kind: &str) -> Result<Mesh> {
    if kind == "chain" {
        let (rows, cols) = match scale {
            "small" => (4, 300),
            "medium" => (6, 1_000),
            "huge" => (6, 3_000),
            "giant" => (4, 6_000),
            _ => return Err("scale must be small|medium|huge|giant".into()),
        };
        return chain_strip(rows, cols);
    }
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
                        let z = 0.08 * (u * 9.0).sin() * (v * 7.0).cos()
                            + 0.04 * (u * v * 13.0).sin();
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
        _ => Err("fixture must be sphere|grid|chain".into()),
    }
}

/// Streams `Debug` output into SHA-256 without materializing the string.
struct HashWriter(Sha256);

impl std::fmt::Write for HashWriter {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.0.update(s.as_bytes());
        Ok(())
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let scale = args.first().map(String::as_str).unwrap_or("small");
    let samples: usize = args.get(1).map_or(Ok(5), |v| v.parse())?;
    let ratio: f32 = args.get(2).map_or(Ok(0.5), |v| v.parse())?;
    let kind = args.get(3).map(String::as_str).unwrap_or("sphere");
    let label = args.get(4).map(String::as_str).unwrap_or("");
    let mesh = fixture(scale, kind)?;
    let options = MeshSimplifyOptions {
        target: SimplifyTarget::TriangleRatio(ratio),
        ..MeshSimplifyOptions::default()
    };
    let warm = Instant::now();
    let first = simplify_mesh(&mesh, options)?;
    let one_hit_ms = warm.elapsed().as_secs_f64() * 1e3;
    let mut hasher = HashWriter(Sha256::new());
    write!(hasher, "{first:?}")?;
    let hash = format!("{:x}", hasher.0.finalize());
    let triangles_out = first.mesh.triangle_count();
    let report = &first.report;
    let counters = serde_json::json!({
        "accepted": report.accepted_collapses,
        "attempts": report.candidate_attempts,
        "stale": report.rejections.stale_candidates,
        "max_error": report.maximum_accepted_quadric_error,
        "accumulated_error": report.accumulated_quadric_error,
        "area_before": report.surface_area_before, "area_after": report.surface_area_after,
        "volume_before": report.signed_volume_before, "volume_after": report.signed_volume_after,
        "max_displacement": report.maximum_source_vertex_displacement,
        "rms_displacement": report.rms_source_vertex_displacement,
    });
    drop(first);
    let mut times = Vec::with_capacity(samples);
    for _ in 0..samples {
        let start = Instant::now();
        let result = simplify_mesh(black_box(&mesh), options)?;
        times.push(start.elapsed().as_secs_f64() * 1e3);
        drop(black_box(result));
    }
    let (profiled, phases) = simplify_mesh_profiled(&mesh, options)?;
    let mut check = HashWriter(Sha256::new());
    write!(check, "{profiled:?}")?;
    let profiled_same = format!("{:x}", check.0.finalize()) == hash;
    drop(profiled);
    let mut sorted = times.clone();
    sorted.sort_by(f64::total_cmp);
    let median = if sorted.is_empty() { f64::NAN } else { sorted[(sorted.len() - 1) / 2] };
    println!(
        "{}",
        serde_json::json!({
            "label": label, "scale": scale, "fixture": kind, "ratio": ratio,
            "input_triangles": mesh.triangle_count(), "output_triangles": triangles_out,
            "one_hit_ms": one_hit_ms, "samples_ms": times, "median_ms": median,
            "max_ms": sorted.last().copied().unwrap_or(f64::NAN),
            "phases_ms": {
                "setup": phases.setup_ms, "initial_queue": phases.initial_queue_ms,
                "pop": phases.loop_pop_ms, "validate": phases.loop_validate_ms,
                "apply": phases.loop_apply_ms, "refresh": phases.loop_refresh_ms,
                "output": phases.output_ms,
            },
            "counters": counters, "result_sha256": hash, "profiled_same": profiled_same,
        })
    );
    Ok(())
}
