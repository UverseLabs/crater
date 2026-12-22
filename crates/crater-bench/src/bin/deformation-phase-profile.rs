//! Internal phase diagnostic, not a competitor timing lane or additive profile.
#[path = "deformation-probe.rs"]
mod probe;
use crater::{
    Mesh,
    deformation::{DeformationConstraints, MeshDeformationOptions, PreparedMeshDeformation},
};
use serde_json::json;
use std::{hint::black_box, time::Instant};

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        return Err("usage: deformation-phase-profile INPUT.hdf REPETITIONS".into());
    }
    let repetitions: usize = args[1].parse()?;
    if !(1..=10000).contains(&repetitions) {
        return Err("repetitions outside 1..10000".into());
    }
    let fixture = probe::read_fixture(&args[0])?;
    // Source ownership is deliberately outside this internal phase diagnostic.
    // It is included in deformation-screen, so these times are not its partition.
    let mesh = Mesh::new_with_attributes(
        fixture.vertices,
        fixture.triangles,
        fixture.attributes,
        fixture.materials,
    )?;
    let options = MeshDeformationOptions {
        maximum_iterations: 4096,
        relative_tolerance: 1e-12,
        absolute_tolerance: 1e-14,
        ..MeshDeformationOptions::default()
    };
    let mut preparation = Vec::new();
    let mut solve_assemble = Vec::new();
    let mut reference = None;
    for _ in 0..repetitions {
        let start = Instant::now();
        let prepared = PreparedMeshDeformation::new(black_box(&mesh), options)?;
        black_box(&prepared);
        preparation.push(start.elapsed().as_secs_f64() * 1000.0);
        let start = Instant::now();
        let result = prepared.deform(DeformationConstraints {
            handles: &fixture.handles,
            free_vertices: fixture.free_vertices.as_deref(),
        })?;
        black_box(&result);
        solve_assemble.push(start.elapsed().as_secs_f64() * 1000.0);
        if !result.report.converged {
            return Err("diagnostic solve did not converge".into());
        }
        let value = probe::result_json(&result);
        if let Some(expected) = &reference {
            if &value != expected {
                return Err("diagnostic repeated output changed".into());
            }
        } else {
            reference = Some(value);
        }
    }
    println!(
        "{}",
        json!({"schema":"photonmesh-harmonic-phase-diagnostic-1","evidence_status":"internal-diagnostic-only",
        "competitor_rows_publishable":false,"source_ownership_timed":false,"phases_are_additive":false,
        "repetitions":repetitions,"prepare_ms":preparation,"deform_and_assemble_ms":solve_assemble,"witness":reference})
    );
    Ok(())
}
fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
