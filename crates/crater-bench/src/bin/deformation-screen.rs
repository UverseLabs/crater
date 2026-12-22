//! Fresh full-ownership deformation timing screen. Not certified matrix rows.
#[path = "deformation-probe.rs"]
mod probe;
use crater::TopologyReport;
use serde_json::{Value, json};
use std::{fs::OpenOptions, hint::black_box, io::Write, path::Path, time::Instant};

fn topology(report: &TopologyReport) -> Value {
    json!({"vertex_count": report.vertex_count, "triangle_count": report.triangle_count,
        "degenerate_triangles": report.degenerate_triangles, "boundary_edges": report.boundary_edges,
        "non_manifold_edges": report.non_manifold_edges, "orientation_conflicts": report.orientation_conflicts,
        "unreferenced_vertices": report.unreferenced_vertices, "signed_volume": report.signed_volume})
}
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        return Err("usage: deformation-screen INPUT.hdf SAMPLES NEW_TRACE.jsonl".into());
    }
    let samples: usize = args[1].parse()?;
    if !(1..=10_000).contains(&samples) || Path::new(&args[2]).exists() {
        return Err("sample limit or existing trace".into());
    }
    let fixture = probe::read_fixture(&args[0])?;
    let mut trace = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[2])?;
    let mut reference: Option<Value> = None;
    let mut measure = || -> Result<f64, Box<dyn std::error::Error>> {
        let start = Instant::now();
        // Fresh arrays, public mesh validation/ownership, structural preparation,
        // solve, complete output and public reports all finish inside the clock.
        let result = probe::compute_fixture(black_box(&fixture))?;
        black_box(&result);
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        // Serialization and independent auditing never contribute to compute time.
        let mut value = probe::result_json(&result);
        // Preserve every public solver/report field in the repeated witness;
        // these implementation-specific CG fields are not a native parity claim.
        value["solver"]["initial_residual"] = json!(result.report.initial_residual_norm);
        value["solver"]["requested_maximum_iterations"] =
            json!(result.report.requested_maximum_iterations);
        value["solver"]["weighting"] = json!(format!("{:?}", result.report.weighting));
        value["solver"]["handle_count"] = json!(result.report.handle_count);
        value["solver"]["solved_free_vertices"] = json!(result.report.solved_free_vertices);
        value["common_report"] = json!({"before": topology(&result.report.topology_before),
            "after": topology(&result.report.topology_after), "moved_vertices": result.report.moved_vertices,
            "maximum_displacement": result.report.maximum_displacement,
            "maximum_handle_error": result.report.maximum_handle_error,
            "requested_free_vertices": result.report.requested_free_vertices,
            "unchanged_unanchored_vertices": result.report.unchanged_unanchored_vertices});
        if let Some(expected) = &reference {
            if &value != expected {
                return Err("complete repeated result/report differs from cold output".into());
            }
            // Full result comparison is outside timing, including all f32 bits.
            trace.write_all(b"{\"reference_exact\":true}\n")?;
        } else {
            serde_json::to_writer(&mut trace, &value)?;
            trace.write_all(b"\n")?;
            reference = Some(value);
        }
        Ok(elapsed)
    };
    let one_shot = measure()?;
    for _ in 0..20 {
        measure()?;
    }
    let mut warm = Vec::with_capacity(samples);
    for _ in 0..samples {
        warm.push(measure()?);
    }
    trace.flush()?;
    println!(
        "{}",
        json!({"schema":"photonmesh-harmonic-screen-1","evidence_status":"development-not-certified",
        "library":"photonmesh","lane":"fresh-owned-cpu-mesh-with-reports","result_cache_hits":0,
        "driver_processes":1,"scheduler":"serial-deterministic-solve","samples":samples,
        "warmups":20,"trace_encoding":"cold-full-plus-per-call-exact-comparison",
        "full_result_checks":samples+21,"one_shot_ms":one_shot,"warm_ms":warm})
    );
    Ok(())
}
fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
