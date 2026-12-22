//! Robust surface Boolean, three-lane screen (Crater side of
//! `benchmarks/reports/BOOLEAN_THREE_LANE.md`).
//!
//! Measures only `BooleanAlgorithm::Surface` (the robust f64-contact surface
//! Boolean). The Field/SDF Boolean is approximate and is refused here.
//!
//! Subcommands:
//!
//! Every subcommand takes `--cutter fixed|scaled` (default `fixed`):
//! `fixed` is a 30,400-triangle `uv_sphere(0.82, 160, 96)` cutter at every
//! size (only operand A grows), `scaled` is `uv_sphere(0.82, segs, rings)`
//! on A's own grid, so both operands grow with the size.
//!
//! - `export --scale S --out DIR`: writes the fixture pair as OBJ (`a.obj`,
//!   `b.obj` with the cutter baked at the base translation) plus
//!   `fixture.json`, for the external Open Boolean Benchmark runners.
//! - `request --scale S --copies C --op OP --iterations N --warmups W
//!   --fixtures DIR --out FILE`: writes the OBB runner request for the same
//!   call schedule (`rhs_translation_delta` per Boolean, relative to the
//!   baked cutter), so every engine computes the same poses.
//! - `run --scale S --copies C --op OP --lane L --iterations N --warmups W
//!   --out FILE [--independent] [--audits K] [--min-warmup-ms M]`: times one
//!   Crater lane. The optional minimum rejects insufficient fixed warmups;
//!   it does not change the pose schedule. Engine initialization and summed
//!   timed warmup durations are reported separately from measured samples.
//!
//! Lanes:
//!
//! 1. `cpu-only`: `Engine::boolean_instances` (`Backend::Cpu`), result mesh in
//!    host memory.
//! 2. `gpu-cpu`: `GpuEngine::boolean_instances_blocking` (`Backend::Gpu`):
//!    GPU candidate stage, full result mesh in host memory; calls back to back.
//! 3. `gpu-only`: `GpuEngine::prepare_surface_preview_instances_blocking`:
//!    render buffers stay resident; the clock stops after `device.poll(Wait)`
//!    (the fence). The resident triangle count of every pose is recorded
//!    after the clock (for `worst_triangle_delta_vs_cpu`); topology and
//!    volume are checked after the clock by materializing the audited calls.
//!    With `--verify-draw`, those calls read back the actual draw buffers and
//!    compare their oriented triangle positions to a separate CPU Boolean.
//!    These correctness runs are distinct from performance measurements.
//!
//! Schedule: call 0 is the one-hit (first Boolean after the separately
//! reported input preparation, cold for the process), calls 1..=W are
//! unrecorded warmups, then N measured calls. A call evaluates COPIES
//! duplicated pairs; copy j of call k uses pose index `i = 1 + k*COPIES + j`,
//! i.e. `crater_bench::workload::resident_translation(base,
//! 1 + ((i-1)*8) % 4095, 4095)`: a fixed cycle, so pose i is the same for
//! every engine and iteration count (volumes compare pose by pose), no two
//! Booleans of a run share a pose, and no exact result can be reused (the
//! harness refuses any result-cache hit).
//! `--independent` defeats temporal classification reuse: calls alternate
//! between two fingerprint-distinct copies of the cutter (same geometry,
//! rotated triangle corners), which empties the CPU engine's single motion
//! slot, and GPU lanes must run with
//! `CRATER_SURFACE_INCREMENTAL_CLASSIFICATION=0` (checked).
use std::error::Error;
use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crater::primitives::{deformed_sphere, uv_sphere};
use crater::{
    Backend, BooleanAlgorithm, BooleanOperation, BooleanRequest, BooleanResult, Engine, GpuEngine,
    Mesh, MeshAttributes, MeshInstance, Vec3,
};
use crater_bench::workload::{resident_translation, resident_translation_delta};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

// The same allocator as crater-bench and the feature matrix.
#[cfg(windows)]
#[global_allocator]
static GLOBAL_ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// The Boolean benchmark's base cutter pose (as `crater-bench`).
const CUTTER_TRANSLATION: Vec3 = Vec3::new(0.55, 0.08, 0.0);
const CUTTER_RADIUS: f32 = 0.82;
const CUTTER_SEGMENTS: u32 = 160;
const POSE_CYCLE: usize = 4_095;
const POSE_STRIDE: usize = 8;
const CUTTER_RINGS: u32 = 96;

fn scale_grid(scale: &str) -> Result<(u32, u32)> {
    Ok(match scale {
        "small" => (32, 16),
        "medium" => (160, 96),
        // 60,480 triangles: with the fixed cutter, between Medium and the
        // bound where the GPU lanes return to the GPU pair pass.
        "mid" => (224, 136),
        "huge" => (512, 512),
        "giant" => (1_152, 1_152),
        _ => return Err(format!("scale must be small|medium|mid|huge|giant, got {scale}").into()),
    })
}

fn cutter_grid(scale: &str, cutter: &str) -> Result<(u32, u32)> {
    match cutter {
        "fixed" => Ok((CUTTER_SEGMENTS, CUTTER_RINGS)),
        "scaled" => scale_grid(scale),
        _ => Err(format!("cutter must be fixed|scaled, got {cutter}").into()),
    }
}

fn fixture(scale: &str, cutter: &str) -> Result<(Mesh, Mesh)> {
    let (segments, rings) = scale_grid(scale)?;
    let (cutter_segments, cutter_rings) = cutter_grid(scale, cutter)?;
    Ok((
        deformed_sphere(1.0, segments, rings)?,
        uv_sphere(CUTTER_RADIUS, cutter_segments, cutter_rings)?,
    ))
}

fn operation(name: &str) -> Result<BooleanOperation> {
    Ok(match name {
        "difference" => BooleanOperation::Difference,
        "union" => BooleanOperation::Union,
        "intersection" => BooleanOperation::Intersection,
        _ => return Err(format!("op must be difference|union|intersection, got {name}").into()),
    })
}

/// Same geometry and winding, different fingerprint: every triangle's
/// corners rotated by one.
fn rotated_corners(mesh: &Mesh) -> Result<Mesh> {
    let triangles = mesh
        .triangles()
        .iter()
        .map(|t| [t[1], t[2], t[0]])
        .collect();
    Ok(Mesh::new(mesh.vertices().to_vec(), triangles)?)
}

struct Args {
    values: Vec<(String, String)>,
    flags: Vec<String>,
}

impl Args {
    fn parse(raw: &[String]) -> Result<Self> {
        let mut values = Vec::new();
        let mut flags = Vec::new();
        let mut index = 0;
        while index < raw.len() {
            let key = raw[index].trim_start_matches("--").to_owned();
            if matches!(key.as_str(), "independent" | "verify-draw") {
                flags.push(key);
                index += 1;
            } else {
                let value = raw
                    .get(index + 1)
                    .ok_or_else(|| format!("--{key} requires a value"))?;
                values.push((key, value.clone()));
                index += 2;
            }
        }
        Ok(Self { values, flags })
    }

    fn get(&self, key: &str) -> Result<&str> {
        self.values
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
            .ok_or_else(|| format!("missing --{key}").into())
    }

    fn get_or<'a>(&'a self, key: &str, default: &'a str) -> &'a str {
        self.get(key).unwrap_or(default)
    }

    fn usize(&self, key: &str) -> Result<usize> {
        Ok(self.get(key)?.parse()?)
    }

    fn flag(&self, key: &str) -> bool {
        self.flags.iter().any(|f| f == key)
    }
}

struct Schedule {
    copies: usize,
    warmups: usize,
    iterations: usize,
}

impl Schedule {
    fn from(args: &Args) -> Result<Self> {
        let schedule = Self {
            copies: args.usize("copies")?,
            warmups: args.usize("warmups")?,
            iterations: args.usize("iterations")?,
        };
        if schedule.copies == 0 || schedule.iterations == 0 {
            return Err("copies and iterations must be positive".into());
        }
        if schedule.pose_count() > POSE_CYCLE {
            return Err(format!("at most {POSE_CYCLE} Booleans per run (unique poses)").into());
        }
        Ok(schedule)
    }

    fn calls(&self) -> usize {
        1 + self.warmups + self.iterations
    }

    fn pose_count(&self) -> usize {
        self.calls() * self.copies
    }

    /// Phase parameter of sequential pose `index` (1-based). The cycle is
    /// fixed (independent of the iteration count) so every engine and every
    /// schedule computes the same pose for the same index, and a stride of 8
    /// steps 1/512 of the cycle per Boolean (a translation step of about
    /// 1e-3, a moving-cutter stream). 8 is coprime to the cycle, so no pose
    /// repeats within `POSE_CYCLE` Booleans.
    fn pose_param(index: usize) -> usize {
        1 + ((index - 1) * POSE_STRIDE) % POSE_CYCLE
    }

    fn pose_index(&self, call: usize, copy: usize) -> usize {
        1 + call * self.copies + copy
    }

    fn json(&self) -> Value {
        json!({
            "copies": self.copies,
            "warmups": self.warmups,
            "iterations": self.iterations,
            "calls": self.calls(),
            "pose_count": self.pose_count(),
            "pose_index": "1 + call*copies + copy",
            "pose_formula": "boolcompute_bench::workload::resident_translation(base, 1 + ((pose_index-1)*8) % 4095, 4095)",
            "call_0": "one-hit (first Boolean after input preparation, cold for the process)",
            "calls_1_to_warmups": "unrecorded warmups",
        })
    }
}

fn command_output(command: &str, arguments: &[&str]) -> String {
    std::process::Command::new(command)
        .args(arguments)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .unwrap_or_else(|| "unavailable".to_owned())
}

fn provenance() -> Value {
    let exe = std::env::current_exe().ok();
    let sha = exe
        .as_ref()
        .and_then(|path| fs::read(path).ok())
        .map(|bytes| format!("{:x}", Sha256::digest(&bytes)))
        .unwrap_or_else(|| "unavailable".to_owned());
    // Only the code that builds this binary decides whether it is clean.
    let dirty = command_output(
        "git",
        &["status", "--porcelain", "--untracked-files=no", "--", "crates", "Cargo.toml", "Cargo.lock"],
    );
    json!({
        "git_commit": command_output("git", &["rev-parse", "HEAD"]),
        "git_tracked_changes": if dirty.is_empty() { Value::Bool(false) } else { Value::String(dirty) },
        "binary": exe.map(|p| p.display().to_string()),
        "binary_sha256": sha,
        "rustc": command_output("rustc", &["--version"]),
        "incremental_classification_env": std::env::var("CRATER_SURFACE_INCREMENTAL_CLASSIFICATION").ok(),
    })
}

fn write_json(path: &Path, value: &Value) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, format!("{}\n", serde_json::to_string_pretty(value)?))?;
    Ok(())
}

fn write_obj(path: &Path, mesh: &Mesh, translation: Vec3) -> Result<()> {
    let mut writer = BufWriter::new(fs::File::create(path)?);
    writeln!(writer, "# Crater robust surface Boolean benchmark fixture")?;
    for vertex in mesh.vertices() {
        let p = Vec3::from(*vertex) + translation;
        writeln!(writer, "v {} {} {}", p.x, p.y, p.z)?;
    }
    for t in mesh.triangles() {
        writeln!(writer, "f {} {} {}", t[0] + 1, t[1] + 1, t[2] + 1)?;
    }
    writer.flush()?;
    Ok(())
}

fn topology_json(mesh: &Mesh) -> Value {
    let report = mesh.topology_report();
    json!({
        "vertices": report.vertex_count,
        "triangles": report.triangle_count,
        "closed_manifold": report.is_closed_manifold(),
        "boundary_edges": report.boundary_edges,
        "non_manifold_edges": report.non_manifold_edges,
        "orientation_conflicts": report.orientation_conflicts,
        "degenerate_triangles": report.degenerate_triangles,
        "signed_volume": report.signed_volume,
        "absolute_volume": report.absolute_volume(),
    })
}

fn export(args: &Args) -> Result<()> {
    let scale = args.get("scale")?;
    let cutter = args.get_or("cutter", "fixed");
    let out = PathBuf::from(args.get("out")?);
    fs::create_dir_all(&out)?;
    let (a, b) = fixture(scale, cutter)?;
    let (cutter_segments, cutter_rings) = cutter_grid(scale, cutter)?;
    write_obj(&out.join("a.obj"), &a, Vec3::ZERO)?;
    write_obj(&out.join("b.obj"), &b, CUTTER_TRANSLATION)?;
    write_json(
        &out.join("fixture.json"),
        &json!({
            "schema": "crater-boolean-three-lane-fixture-1",
            "scale": scale,
            "cutter": cutter,
            "a": {"generator": format!("deformed_sphere(1.0, {:?})", scale_grid(scale)?), "fingerprint": a.fingerprint().to_string(), "topology": topology_json(&a)},
            "b": {"generator": format!("uv_sphere({CUTTER_RADIUS}, {cutter_segments}, {cutter_rings})"), "fingerprint": b.fingerprint().to_string(), "topology": topology_json(&b)},
            "b_baked_translation": CUTTER_TRANSLATION.to_array(),
            "input_triangles": a.triangle_count() + b.triangle_count(),
            "provenance": provenance(),
        }),
    )?;
    eprintln!("exported {scale} to {}", out.display());
    Ok(())
}

fn request(args: &Args) -> Result<()> {
    let scale = args.get("scale")?;
    let cutter = args.get_or("cutter", "fixed");
    cutter_grid(scale, cutter)?;
    let op = args.get("op")?;
    operation(op)?;
    let schedule = Schedule::from(args)?;
    let fixtures = PathBuf::from(args.get("fixtures")?);
    let out = PathBuf::from(args.get("out")?);
    let mut operations = vec![
        json!({"op": "load-mesh", "path": fixtures.join("a.obj"), "name": "a.obj"}),
        json!({"op": "load-mesh", "path": fixtures.join("b.obj"), "name": "b.obj"}),
    ];
    for call in 0..schedule.calls() {
        for copy in 0..schedule.copies {
            let pose = schedule.pose_index(call, copy);
            let delta = resident_translation_delta(
                CUTTER_TRANSLATION,
                Schedule::pose_param(pose),
                POSE_CYCLE,
            );
            operations.push(json!({
                "op": format!("boolean-{op}"),
                "args": [0, 1],
                "name": format!("call{call}-copy{copy}-pose{pose}"),
                "rhs_translation_delta": [delta.x as f64, delta.y as f64, delta.z as f64],
            }));
        }
    }
    let request = json!({
        "kind": "boolean-benchmark",
        "version": 1,
        "id": format!("crater-boolean-three-lane-{scale}-{cutter}-x{}-{op}", schedule.copies),
        "runs": [{
            "case_id": format!("{scale}-{cutter}-x{}-{op}", schedule.copies),
            "request_semantics": {
                "cutter": cutter,
                "workload": "crater-boolean-three-lane-moving-pose",
                "purpose": "timing",
                "operation": op,
                "copies": schedule.copies,
                "warmups": schedule.warmups,
                "iterations": schedule.iterations,
                "rhs_transform": "rhs_translation_delta-relative-to-loaded-rhs",
                "fixture_rhs_pose": "vertices-baked-at-base-cutter-translation",
                "pose_formula": "resident_translation_delta(base, 1 + ((pose_index-1)*8) % 4095, 4095), pose_index = 1 + call*copies + copy",
                "operation_ms": "native-boolean-operation",
                "export_ms": "native-output-conversion-only",
                "untimed_geometry": "computed-after-operation-ms-and-export-ms",
                "result_cache_policy": "no-final-output-cache",
            },
            "operations": operations,
        }],
    });
    write_json(&out, &request)?;
    eprintln!(
        "wrote {} ({} Booleans)",
        out.display(),
        schedule.pose_count()
    );
    Ok(())
}

fn distribution(samples: &[f64]) -> Value {
    let mut ordered = samples.to_vec();
    ordered.sort_by(f64::total_cmp);
    // Nearest-rank upper percentile, as the other screens.
    let quantile =
        |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    let mean = ordered.iter().sum::<f64>() / ordered.len() as f64;
    json!({
        "n": ordered.len(),
        "median_ms": quantile(0.5),
        "p95_ms": quantile(0.95),
        "p99_ms": quantile(0.99),
        "reported_tail": if ordered.len() >= 500 { "p99" } else { "max" },
        "reported_tail_ms": if ordered.len() >= 500 { quantile(0.99) } else { ordered[ordered.len() - 1] },
        "mean_ms": mean,
        "min_ms": ordered[0],
        "max_ms": ordered[ordered.len() - 1],
    })
}

fn check_surface(result: &BooleanResult, what: &str) -> Result<()> {
    if result.diagnostics.algorithm != BooleanAlgorithm::Surface || result.diagnostics.approximate
    {
        return Err(format!("{what}: not the surface Boolean (approximate result)").into());
    }
    let cache = &result.stats.cache;
    if cache.surface_materialized_hits != 0 || cache.surface_preview_plan_hits != 0 {
        return Err(format!(
            "{what}: exact result reused (materialized hits {}, plan hits {})",
            cache.surface_materialized_hits, cache.surface_preview_plan_hits
        )
        .into());
    }
    Ok(())
}

fn audited(call: usize, schedule: &Schedule, audits: usize) -> bool {
    if call == 0 || call + 1 == schedule.calls() {
        return true;
    }
    let first = 1 + schedule.warmups;
    if call < first {
        return false;
    }
    let every = (schedule.iterations / audits.max(1)).max(1);
    (call - first) % every == 0
}

#[derive(Default)]
struct Lane {
    samples: Vec<f64>,
    one_hit: f64,
    warmup_elapsed_ms: f64,
    minimum_warmup_ms: f64,
    volumes: Vec<Value>,
    audits: Vec<Value>,
    backends: Vec<String>,
    output_triangles: Vec<usize>,
    /// `[pose, triangles]` for every Boolean of the run (all lanes).
    pose_triangles: Vec<Value>,
    /// gpu-only audits whose CPU materialization differs from the resident
    /// triangle count.
    materialize_mismatches: Vec<Value>,
    /// Outputs that are not closed manifolds (recorded, not fatal, so the
    /// cell still reports its timing and the failure rate).
    invalid_outputs: Vec<Value>,
    /// `[pose, hash]` of every output mesh (positions and indices), only
    /// with `CRATER_SCREEN_HASH=1` (computed after the clock).
    pose_hashes: Vec<Value>,
    /// Per measured call, the library's own `ExecutionStats` summed over the
    /// call's copies: prepare, kernel (`field_time`), bake
    /// (`extraction_time`), validation and total, in ms.
    call_stats: Vec<[f64; 5]>,
}

fn stats_ms(stats: &crater::ExecutionStats) -> [f64; 5] {
    [
        stats.prepare_time,
        stats.field_time,
        stats.extraction_time,
        stats.validation_time,
        stats.total_time,
    ]
    .map(|duration| duration.as_secs_f64() * 1e3)
}

/// Median of every `ExecutionStats` column over the measured calls.
fn call_stats_json(calls: &[[f64; 5]]) -> Value {
    if calls.is_empty() {
        return Value::Null;
    }
    let median = |column: usize| {
        let mut values: Vec<f64> = calls.iter().map(|call| call[column]).collect();
        values.sort_by(f64::total_cmp);
        values[(values.len() + 1) / 2 - 1]
    };
    json!({
        "note": "medians over the measured calls of the library's ExecutionStats, summed over a call's copies; the clocked call also contains what the stats do not cover",
        "prepare_ms": median(0),
        "kernel_field_time_ms": median(1),
        "bake_extraction_time_ms": median(2),
        "validation_ms": median(3),
        "total_ms": median(4),
    })
}

fn screen_hash_enabled() -> bool {
    std::env::var_os("CRATER_SCREEN_HASH").is_some()
}

fn mesh_hash(mesh: &Mesh) -> String {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    mesh.vertex_count().hash(&mut hasher);
    for vertex in 0..mesh.vertex_count() as u32 {
        mesh.vertex(vertex).to_array().map(f32::to_bits).hash(&mut hasher);
    }
    mesh.triangles().hash(&mut hasher);
    format!("{:016x}", hasher.finish())
}

// Renderer-visible geometry: preserve every corner's f32 bits, winding and
// triangle multiplicity, independent of vertex numbering and triangle order.
fn draw_triangles(mesh: &Mesh) -> Vec<[[u32; 3]; 3]> {
    let mut triangles = Vec::with_capacity(mesh.triangle_count());
    for triangle in mesh.triangles() {
        let [a, b, c] = triangle.map(|v| mesh.vertices()[v as usize].map(f32::to_bits));
        triangles.push([a, b, c].min([b, c, a]).min([c, a, b]));
    }
    triangles.sort_unstable();
    triangles
}

fn draw_digest(triangles: &[[[u32; 3]; 3]]) -> String {
    let mut digest = Sha256::new();
    for triangle in triangles {
        for word in triangle.iter().flatten() {
            digest.update(word.to_le_bytes());
        }
    }
    format!("{:x}", digest.finalize())
}

fn invalid_json(call: usize, copy: usize, pose: usize, output: &crater::TopologyReport) -> Value {
    json!({
        "call": call,
        "copy": copy,
        "pose": pose,
        "triangles": output.triangle_count,
        "boundary_edges": output.boundary_edges,
        "non_manifold_edges": output.non_manifold_edges,
        "orientation_conflicts": output.orientation_conflicts,
        "degenerate_triangles": output.degenerate_triangles,
        "signed_volume": output.signed_volume,
    })
}

impl Lane {
    fn record(&mut self, call: usize, schedule: &Schedule, ms: f64) -> Result<()> {
        if call == 0 {
            self.one_hit = ms;
        } else if call > schedule.warmups {
            self.samples.push(ms);
        } else {
            self.warmup_elapsed_ms += ms;
        }
        if call == schedule.warmups && self.warmup_elapsed_ms < self.minimum_warmup_ms {
            return Err(format!("warmups took {:.3} ms, below required {:.3} ms; increase --warmups for every engine in this cell",
                self.warmup_elapsed_ms, self.minimum_warmup_ms).into());
        }
        Ok(())
    }
}

fn run(args: &Args) -> Result<()> {
    let scale = args.get("scale")?.to_owned();
    let cutter_name = args.get_or("cutter", "fixed").to_owned();
    let op_name = args.get("op")?.to_owned();
    let op = operation(&op_name)?;
    let lane_name = args.get("lane")?.to_owned();
    let verify_draw = args.flag("verify-draw");
    if verify_draw && lane_name != "gpu-only" {
        return Err("--verify-draw requires --lane gpu-only".into());
    }
    let schedule = Schedule::from(args)?;
    let audits: usize = args.get_or("audits", "10").parse()?;
    let minimum_warmup_ms: f64 = args.get_or("min-warmup-ms", "0").parse()?;
    if !minimum_warmup_ms.is_finite() || minimum_warmup_ms < 0.0 {
        return Err("min-warmup-ms must be finite and nonnegative".into());
    }
    let independent = args.flag("independent");
    let out = PathBuf::from(args.get("out")?);
    let incremental_off = std::env::var("CRATER_SURFACE_INCREMENTAL_CLASSIFICATION")
        .is_ok_and(|v| matches!(v.as_str(), "0" | "false" | "disabled"));
    if independent && lane_name != "cpu-only" && !incremental_off {
        return Err("--independent GPU lanes need CRATER_SURFACE_INCREMENTAL_CLASSIFICATION=0".into());
    }

    let started = Instant::now();
    // `CRATER_SCREEN_MODEL_SCALE=S` scales every coordinate of both
    // meshes and of the cutter's poses (the scale-sweep rows: the same
    // Boolean authored in other units; 1 when unset).
    let model_scale = std::env::var("CRATER_SCREEN_MODEL_SCALE")
        .ok()
        .and_then(|value| value.parse::<f32>().ok())
        .filter(|scale| scale.is_finite() && *scale > 0.0)
        .unwrap_or(1.0);
    let rescaled = |mesh: Mesh| -> Result<Mesh> {
        if model_scale == 1.0 {
            return Ok(mesh);
        }
        let vertices = mesh
            .vertices()
            .iter()
            .map(|&vertex| (Vec3::from(vertex) * model_scale).to_array())
            .collect();
        Ok(Mesh::new(vertices, mesh.triangles().to_vec())?)
    };
    let (a, b) = fixture(&scale, &cutter_name)?;
    let (a, b) = (rescaled(a)?, rescaled(b)?);
    let b_alt = rotated_corners(&b)?;
    if b_alt.fingerprint() == b.fingerprint() {
        return Err("rotated cutter has the same fingerprint".into());
    }
    // `CRATER_SCREEN_VERTEX_NORMALS=1` gives every vertex of both meshes
    // a normal: the lanes then take the vertex-channel path (the exact plan
    // with exact barycentric channel interpolation; both GPU lanes compute
    // that plan and its materialization on the CPU, and gpu-only uploads it).
    let vertex_normals = std::env::var_os("CRATER_SCREEN_VERTEX_NORMALS").is_some();
    let with_normals = |mesh: Mesh| -> Result<Mesh> {
        if !vertex_normals {
            return Ok(mesh);
        }
        let normals = mesh
            .vertices()
            .iter()
            .map(|&vertex| Vec3::from(vertex).normalize_or_zero().to_array())
            .collect();
        Ok(Mesh::new_with_attributes(
            mesh.vertices().to_vec(),
            mesh.triangles().to_vec(),
            MeshAttributes {
                normals: Some(normals),
                ..MeshAttributes::default()
            },
            None,
        )?)
    };
    let (a, b, b_alt) = (with_normals(a)?, with_normals(b)?, with_normals(b_alt)?);
    // Duplicated pairs: one owned copy of each operand per member.
    let a_copies: Vec<Mesh> = (0..schedule.copies).map(|_| a.clone()).collect();
    let b_copies: Vec<Mesh> = (0..schedule.copies).map(|_| b.clone()).collect();
    let b_alt_copies: Vec<Mesh> = (0..schedule.copies).map(|_| b_alt.clone()).collect();
    let fixture_ms = started.elapsed().as_secs_f64() * 1e3;
    let cutter = |call: usize, copy: usize| -> &Mesh {
        if independent && call % 2 == 1 {
            &b_alt_copies[copy]
        } else {
            &b_copies[copy]
        }
    };
    // Exactness screens only (not timed): `CRATER_SCREEN_POSE_STRIDE`
    // replaces the pose stride (large jumps), `CRATER_SCREEN_POSE_ESCAPE=K`
    // moves every K-th pose 10 units away (the cutter leaves the body and
    // re-enters at the next pose).
    let env_usize = |name: &str| std::env::var(name).ok().and_then(|value| value.parse::<usize>().ok());
    let pose_stride = env_usize("CRATER_SCREEN_POSE_STRIDE");
    let pose_escape = env_usize("CRATER_SCREEN_POSE_ESCAPE").filter(|&every| every > 0);
    let translation = |call: usize, copy: usize| {
        let index = schedule.pose_index(call, copy);
        let param = match pose_stride {
            Some(stride) => 1 + ((index - 1) * stride) % POSE_CYCLE,
            None => Schedule::pose_param(index),
        };
        let away = pose_escape.is_some_and(|every| index % every == 0);
        (resident_translation(CUTTER_TRANSLATION, param, POSE_CYCLE)
            + if away { Vec3::new(10.0, 0.0, 0.0) } else { Vec3::ZERO })
            * model_scale
    };
    // `CRATER_SCREEN_FRESH_ENGINE=1` (cpu-only, exactness screens): a new
    // engine per call, so no state carries over between calls.
    let fresh_engine = std::env::var_os("CRATER_SCREEN_FRESH_ENGINE").is_some();
    let request = BooleanRequest {
        algorithm: BooleanAlgorithm::Surface,
        operation: op,
        backend: if lane_name == "cpu-only" { Backend::Cpu } else { Backend::Gpu },
        ..BooleanRequest::default()
    };

    let mut lane = Lane {
        minimum_warmup_ms,
        ..Lane::default()
    };
    let preparation_ms;
    let engine_init_ms;
    let mut adapter = Value::Null;
    let mut draw_checks = Vec::new();
    let mut draw_mismatches = 0;
    let label;
    match lane_name.as_str() {
        "cpu-only" => {
            label = "1 cpu-only (Engine::boolean_instances, Backend::Cpu; mesh in host memory)";
            let init = Instant::now();
            let engine = Engine::default();
            engine_init_ms = init.elapsed().as_secs_f64() * 1e3;
            let prep = Instant::now();
            engine.prepare_meshes(&a, &b);
            if independent {
                engine.prepare_mesh(&b_alt);
            }
            preparation_ms = prep.elapsed().as_secs_f64() * 1e3;
            for call in 0..schedule.calls() {
                let mut results = Vec::with_capacity(schedule.copies);
                let clock = Instant::now();
                for copy in 0..schedule.copies {
                    let fresh = fresh_engine.then(Engine::default);
                    let engine = fresh.as_ref().unwrap_or(&engine);
                    results.push(engine.boolean_instances(
                        MeshInstance::new(&a_copies[copy]),
                        MeshInstance::translated(cutter(call, copy), translation(call, copy)),
                        request,
                    )?);
                }
                let ms = clock.elapsed().as_secs_f64() * 1e3;
                lane.record(call, &schedule, ms)?;
                finish_host_call(&mut lane, call, &schedule, audits, &results)?;
            }
        }
        "gpu-cpu" => {
            label = "2 gpu-cpu, bake variant (GpuEngine::boolean_instances_blocking, Backend::Gpu: GPU candidate pairs + CPU plan bake; validated mesh in host memory)";
            let init = Instant::now();
            let engine = GpuEngine::builder().build_blocking()?;
            engine_init_ms = init.elapsed().as_secs_f64() * 1e3;
            adapter = adapter_json(&engine);
            let prep = Instant::now();
            engine.prepare_surface_inputs(&a, &b)?;
            if independent {
                engine.prepare_surface_inputs(&a, &b_alt)?;
            }
            preparation_ms = prep.elapsed().as_secs_f64() * 1e3;
            for call in 0..schedule.calls() {
                let mut results = Vec::with_capacity(schedule.copies);
                let clock = Instant::now();
                for copy in 0..schedule.copies {
                    results.push(engine.boolean_instances_blocking(
                        MeshInstance::new(&a_copies[copy]),
                        MeshInstance::translated(cutter(call, copy), translation(call, copy)),
                        request,
                    )?);
                }
                let ms = clock.elapsed().as_secs_f64() * 1e3;
                lane.record(call, &schedule, ms)?;
                finish_host_call(&mut lane, call, &schedule, audits, &results)?;
            }
        }
        "gpu-only" => {
            let reference_engine = verify_draw.then(Engine::default);
            label = "3 gpu-only (GpuEngine::prepare_surface_preview_instances_blocking; render buffers resident, clock stops at the fence)";
            let init = Instant::now();
            let engine = GpuEngine::builder().build_blocking()?;
            engine_init_ms = init.elapsed().as_secs_f64() * 1e3;
            adapter = adapter_json(&engine);
            let prep = Instant::now();
            engine.prepare_surface_inputs(&a, &b)?;
            if independent {
                engine.prepare_surface_inputs(&a, &b_alt)?;
            }
            preparation_ms = prep.elapsed().as_secs_f64() * 1e3;
            for call in 0..schedule.calls() {
                let mut previews = Vec::with_capacity(schedule.copies);
                let clock = Instant::now();
                for copy in 0..schedule.copies {
                    previews.push(engine.prepare_surface_preview_instances_blocking(
                        MeshInstance::new(&a_copies[copy]),
                        MeshInstance::translated(cutter(call, copy), translation(call, copy)),
                        request,
                    )?);
                }
                engine
                    .device()
                    .poll(wgpu::PollType::Wait {
                        submission_index: None,
                        timeout: None,
                    })
                    .map_err(|e| format!("fence wait failed: {e}"))?;
                let ms = clock.elapsed().as_secs_f64() * 1e3;
                lane.record(call, &schedule, ms)?;
                if call > schedule.warmups {
                    let mut sum = [0.0; 5];
                    for preview in &previews {
                        for (total, value) in sum.iter_mut().zip(stats_ms(preview.stats())) {
                            *total += value;
                        }
                    }
                    lane.call_stats.push(sum);
                }
                let audit = audited(call, &schedule, audits);
                for (copy, preview) in previews.into_iter().enumerate() {
                    let what = format!("gpu-only call {call} copy {copy}");
                    let cache = &preview.stats().cache;
                    if cache.surface_materialized_hits != 0 || cache.surface_preview_plan_hits != 0 {
                        return Err(format!("{what}: exact preview plan reused").into());
                    }
                    if preview.diagnostics().approximate {
                        return Err(format!("{what}: approximate result").into());
                    }
                    let pose = schedule.pose_index(call, copy);
                    let preview_triangles = preview.triangle_count();
                    lane.output_triangles.push(preview_triangles);
                    lane.pose_triangles.push(json!([pose, preview_triangles]));
                    if audit {
                        let result = if let Some(cpu) = &reference_engine {
                            let drawn = engine.readback_surface_preview_blocking(preview)?;
                            let reference = cpu.boolean_instances(
                                MeshInstance::new(&a_copies[copy]),
                                MeshInstance::translated(cutter(call, copy), translation(call, copy)),
                                BooleanRequest { backend: Backend::Cpu, ..request },
                            )?;
                            let drawn = draw_triangles(&drawn);
                            let expected = draw_triangles(&reference.mesh);
                            let equal = drawn == expected;
                            draw_mismatches += usize::from(!equal);
                            let mut comparison = json!({
                                "pose": pose,
                                "equal": equal,
                                "drawn_sha256": draw_digest(&drawn),
                                "reference_sha256": draw_digest(&expected),
                                "drawn_triangles": drawn.len(),
                                "reference_triangles": expected.len(),
                            });
                            if !equal {
                                let index = drawn.iter().zip(&expected).position(|(a, b)| a != b)
                                    .unwrap_or(drawn.len().min(expected.len()));
                                comparison["first_difference"] = json!({
                                    "sorted_triangle_index": index,
                                    "drawn_xyz_bits": drawn.get(index),
                                    "cpu_xyz_bits": expected.get(index),
                                });
                            }
                            draw_checks.push(comparison);
                            reference
                        } else {
                            engine.materialize_surface_preview_blocking(preview)?
                        };
                        check_surface(&result, &what)?;
                        let output = &result.diagnostics.output;
                        if !output.is_closed_manifold() {
                            eprintln!("{what}: materialized output not closed: {output:?}");
                            lane.invalid_outputs.push(invalid_json(call, copy, pose, output));
                        }
                        if result.mesh.triangle_count() != preview_triangles {
                            lane.materialize_mismatches.push(json!({
                                "pose": pose,
                                "resident_triangles": preview_triangles,
                                "materialized_triangles": result.mesh.triangle_count(),
                            }));
                        }
                        lane.volumes.push(json!([pose, output.absolute_volume(), output.triangle_count]));
                        if screen_hash_enabled() {
                            lane.pose_hashes.push(json!([pose, mesh_hash(&result.mesh)]));
                        }
                        push_audit(&mut lane, call, copy, &schedule, &result);
                    }
                }
            }
        }
        _ => return Err("lane must be cpu-only|gpu-cpu|gpu-only".into()),
    }

    let report = json!({
        "schema": "crater-boolean-three-lane-run-1",
        "path": "robust surface Boolean (BooleanAlgorithm::Surface); never Field/SDF",
        "scale": scale,
        "model_scale": model_scale,
        "vertex_normals": vertex_normals,
        "cutter": cutter_name,
        "cutter_label": if cutter_name == "fixed" { "fixed 30,400-triangle cutter" } else { "scaled cutter (both operands grow)" },
        "op": op_name,
        "lane": lane_name,
        "lane_label": label,
        "independent": independent,
        "schedule": schedule.json(),
        "input_triangles": a.triangle_count() + b.triangle_count(),
        "pose_hashes": lane.pose_hashes,
        "audited_mesh_source": match (lane_name.as_str(), verify_draw) {
            ("gpu-only", true) => "independent CPU Boolean",
            ("gpu-only", false) => "materialized preview",
            _ => "host output",
        },
        "draw_checks": draw_checks,
        "input_a_fingerprint": a.fingerprint().to_string(),
        "input_b_fingerprint": b.fingerprint().to_string(),
        "fixture_generation_ms": fixture_ms,
        "input_preparation_ms": preparation_ms,
        "engine_init_ms": engine_init_ms,
        "warmup_elapsed_ms": lane.warmup_elapsed_ms,
        "minimum_warmup_ms": lane.minimum_warmup_ms,
        "one_hit_ms": lane.one_hit,
        "samples_ms": lane.samples,
        "stats": distribution(&lane.samples),
        "library_stats_median": call_stats_json(&lane.call_stats),
        "backends": lane.backends,
        "output_triangles_min": lane.output_triangles.iter().min(),
        "output_triangles_max": lane.output_triangles.iter().max(),
        "volumes": lane.volumes,
        "pose_triangles": lane.pose_triangles,
        "materialize_mismatches": lane.materialize_mismatches,
        "invalid_outputs": lane.invalid_outputs,
        "audits": lane.audits,
        "adapter": adapter,
        "process_wall_ms": started.elapsed().as_secs_f64() * 1e3,
        "provenance": provenance(),
    });
    write_json(&out, &report)?;
    if draw_mismatches > 0 {
        return Err(format!("{draw_mismatches} audited draw buffers differ from CPU geometry; see {}", out.display()).into());
    }
    let stats = distribution(&lane.samples);
    eprintln!(
        "{scale} {cutter_name} x{} {op_name} {lane_name}{}: one-hit {:.3} median {:.3} p95 {:.3} {} {:.3} ms (n={}, wall {:.1} s)",
        schedule.copies,
        if independent { " independent" } else { "" },
        lane.one_hit,
        stats["median_ms"].as_f64().unwrap_or(0.0),
        stats["p95_ms"].as_f64().unwrap_or(0.0),
        stats["reported_tail"].as_str().unwrap(),
        stats["reported_tail_ms"].as_f64().unwrap_or(0.0),
        lane.samples.len(),
        started.elapsed().as_secs_f64(),
    );
    Ok(())
}

fn adapter_json(engine: &GpuEngine) -> Value {
    let info = engine.adapter_info();
    json!({
        "name": info.name,
        "backend": info.backend,
        "device_type": info.device_type,
        "driver": info.driver,
        "driver_info": info.driver_info,
    })
}

fn push_audit(lane: &mut Lane, call: usize, copy: usize, schedule: &Schedule, result: &BooleanResult) {
    let mut audit = topology_json(&result.mesh);
    audit["call"] = json!(call);
    audit["copy"] = json!(copy);
    audit["pose"] = json!(schedule.pose_index(call, copy));
    lane.audits.push(audit);
}

fn finish_host_call(
    lane: &mut Lane,
    call: usize,
    schedule: &Schedule,
    audits: usize,
    results: &[BooleanResult],
) -> Result<()> {
    let audit = audited(call, schedule, audits);
    if call > schedule.warmups {
        let mut sum = [0.0; 5];
        for result in results {
            for (total, value) in sum.iter_mut().zip(stats_ms(&result.stats)) {
                *total += value;
            }
        }
        lane.call_stats.push(sum);
    }
    for (copy, result) in results.iter().enumerate() {
        check_surface(result, &format!("call {call} copy {copy}"))?;
        let output = &result.diagnostics.output;
        if !output.is_closed_manifold() {
            eprintln!("call {call} copy {copy}: output not closed: {output:?}");
            lane.invalid_outputs.push(invalid_json(call, copy, schedule.pose_index(call, copy), output));
        }
        lane.volumes.push(json!([
            schedule.pose_index(call, copy),
            output.absolute_volume(),
            output.triangle_count
        ]));
        lane.output_triangles.push(output.triangle_count);
        lane.pose_triangles.push(json!([schedule.pose_index(call, copy), output.triangle_count]));
        let backend = format!("{:?}", result.stats.backend);
        if !lane.backends.contains(&backend) {
            lane.backends.push(backend);
        }
        if audit {
            push_audit(lane, call, copy, schedule, result);
        }
        if screen_hash_enabled() {
            lane.pose_hashes.push(json!([schedule.pose_index(call, copy), mesh_hash(&result.mesh)]));
        }
    }
    Ok(())
}

fn main() {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let outcome = match raw.split_first() {
        Some((command, rest)) => Args::parse(rest).and_then(|args| match command.as_str() {
            "export" => export(&args),
            "request" => request(&args),
            "run" => run(&args),
            _ => Err(format!("unknown subcommand {command}").into()),
        }),
        None => Err("usage: boolean-three-lane-screen export|request|run ...".into()),
    };
    if let Err(error) = outcome {
        eprintln!("boolean-three-lane-screen: {error}");
        std::process::exit(1);
    }
}
