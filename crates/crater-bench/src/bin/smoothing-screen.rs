//! Development screen only: prepared immutable source to fresh owned positions.
use crater::{MeshSmoothingOptions, PreparedMeshSmoothing, SmoothingConstraint};
use serde::Serialize;
use std::{error::Error, hint::black_box, time::Instant};

#[derive(Serialize)]
struct Report {
    schema: &'static str,
    library: &'static str,
    boolcompute_source_state: &'static str,
    vertices: usize,
    triangles: usize,
    passes: u32,
    samples: usize,
    threads: usize,
    warmup: usize,
    outputs_checked: usize,
    validation: &'static str,
    input_exact_sha256: String,
    output_exact_sha256: String,
    output_sidecar_sha256: String,
    output_kind: &'static str,
    preparation_ms: f64,
    one_shot_ms: f64,
    warm_ms: Vec<f64>,
    positions: Vec<[f32; 3]>,
}

fn validate_output(
    output: &[[f32; 3]],
    expected: Option<&[[f32; 3]]>,
    vertices: usize,
) -> Result<(), Box<dyn Error>> {
    if output.len() != vertices || expected.is_some_and(|expected| expected.len() != vertices) {
        return Err("smoothing output changed vertex count".into());
    }
    for (vertex, point) in output.iter().enumerate() {
        for (axis, value) in point.iter().enumerate() {
            if !value.is_finite() {
                return Err("nonfinite smoothing output".into());
            }
            if expected.is_some_and(|expected| value.to_bits() != expected[vertex][axis].to_bits())
            {
                return Err("smoothing output changed between calls".into());
            }
        }
    }
    Ok(())
}

fn run() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !(3..=6).contains(&args.len()) {
        return Err(
            "usage: smoothing-screen INPUT.obj PASSES SAMPLES [THREADS] [OUTPUT.bcv] [WARMUP]"
                .into(),
        );
    }
    let passes: u32 = args[1].parse()?;
    let samples: usize = args[2].parse()?;
    if passes > 50 || !(1..=10000).contains(&samples) {
        return Err("passes must be 0..50 and samples 1..10000".into());
    }
    let threads: usize = args.get(3).map_or(Ok(16), |value| value.parse())?;
    if !(1..=64).contains(&threads) {
        return Err("threads must be 1..64".into());
    }
    let warmup: usize = args.get(5).map_or(Ok(20), |value| value.parse())?;
    if !(1..=100_000).contains(&warmup) {
        return Err("warmup must be 1..100000".into());
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()?;
    let mesh =
        crater_bench::feature_validation_io::topology_fixture_obj(&std::fs::read(&args[0])?)?;
    let start = Instant::now();
    let prepared = PreparedMeshSmoothing::new(&mesh);
    let preparation_ms = start.elapsed().as_secs_f64() * 1000.0;
    let options = MeshSmoothingOptions {
        iterations: passes,
        boundary: SmoothingConstraint::Free,
        non_manifold: SmoothingConstraint::Free,
        orientation_conflict: SmoothingConstraint::Free,
        degenerate: SmoothingConstraint::Free,
        ..MeshSmoothingOptions::default()
    };
    let mut expected = None::<Vec<[f32; 3]>>;
    let mut outputs_checked = 0;
    let mut measure = || -> Result<_, Box<dyn Error>> {
        let start = Instant::now();
        let output = prepared.smooth_positions(black_box(options))?;
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        black_box(&output);
        validate_output(&output, expected.as_deref(), mesh.vertex_count())?;
        if expected.is_none() {
            expected = Some(output.clone());
        }
        outputs_checked += 1;
        Ok((elapsed, output))
    };
    let (one_shot_ms, first) = measure()?;
    drop(first);
    for _ in 0..warmup {
        drop(measure()?);
    }
    let mut warm_ms = Vec::with_capacity(samples);
    let mut positions = Vec::new();
    for _ in 0..samples {
        let (elapsed, output) = measure()?;
        warm_ms.push(elapsed);
        positions = output; // Previous result destruction is outside timing.
    }
    let evidence = crater_bench::feature_validation_io::certify_validation_payload(
        args.get(4).map(std::path::Path::new),
        crater_bench::feature_validation_io::ValidationPayload::OrderedPositions(
            positions.clone(),
        ),
    )?;
    let report = Report {
        boolcompute_source_state: env!("CRATER_BINARY_SOURCE_STATE"),
        input_exact_sha256: crater_bench::feature_validation_io::exact_input_sha256(&mesh),
        output_exact_sha256: evidence.exact_output_sha256,
        output_sidecar_sha256: evidence.sidecar_sha256,
        output_kind: evidence.kind.name(),
        threads,
        schema: "photonmesh-smoothing-screen-2",
        outputs_checked,
        validation: "all-call-bitwise-stability-v1",
        library: "photonmesh",
        vertices: mesh.vertex_count(),
        triangles: mesh.triangle_count(),
        passes,
        samples,
        warmup,
        preparation_ms,
        one_shot_ms,
        warm_ms,
        positions,
    };
    serde_json::to_writer(std::io::stdout().lock(), &report)?;
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::validate_output;

    #[test]
    fn all_call_validator_rejects_corruption_and_nonfinite_output() {
        let reference = [[0.0, 1.0, 2.0]];
        assert!(validate_output(&reference, None, 1).is_ok());
        assert!(validate_output(&reference, Some(&reference), 1).is_ok());
        for invalid in [
            [-0.0, 1.0, 2.0],
            [0.0, 1.0, 3.0],
            [f32::NAN, 1.0, 2.0],
            [0.0, f32::INFINITY, 2.0],
        ] {
            assert!(validate_output(&[invalid], Some(&reference), 1).is_err());
        }
        assert!(validate_output(&[], Some(&reference), 1).is_err());
        assert!(validate_output(&reference, Some(&[]), 1).is_err());
    }
}
