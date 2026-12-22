//! Development timing producer for proper-similarity fitting.
use crater::{
    Vec3,
    registration::ReflectionHandling,
    similarity_registration::{SimilarityFitOptions, fit_similarity_transform_correspondences},
};
use crater_bench::{feature_validation_io, similarity_fit_sidecar};
use std::{
    error::Error,
    hint::black_box,
    io::{Read, Write},
    path::Path,
    time::Instant,
};

fn validate_output(matrix: &[f32; 16], expected: Option<&[f32; 16]>) -> Result<(), &'static str> {
    if !matrix.iter().all(|value| value.is_finite()) {
        return Err("nonfinite similarity-fit output");
    }
    if expected.is_some_and(|expected| {
        matrix
            .iter()
            .zip(expected)
            .any(|(actual, expected)| actual.to_bits() != expected.to_bits())
    }) {
        return Err("similarity-fit output changed between calls");
    }
    Ok(())
}

fn run() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !(3..=4).contains(&args.len()) {
        return Err("usage: similarity-fit-screen INPUT.sfp SAMPLES OUTPUT.bcv [TRACE.rft]".into());
    }
    if args[1].is_empty() || !args[1].bytes().all(|byte| byte.is_ascii_digit()) {
        return Err("samples must be 1..10000".into());
    }
    let samples: usize = args[1].parse()?;
    if !(1..=10_000).contains(&samples) {
        return Err("samples must be 1..10000".into());
    }
    if Path::new(&args[2]).try_exists()? {
        return Err("output already exists".into());
    }
    if let Some(trace) = args.get(3)
        && (Path::new(trace).try_exists()? || trace == &args[2])
    {
        return Err("trace already exists or equals output".into());
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build_global()?;
    let mut bytes = Vec::new();
    std::fs::File::open(&args[0])?
        .take(similarity_fit_sidecar::MAX_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    let start = Instant::now();
    let input = similarity_fit_sidecar::decode(&bytes)?;
    let source: Vec<_> = input.source.iter().copied().map(Vec3::from).collect();
    let target: Vec<_> = input.target.iter().copied().map(Vec3::from).collect();
    let preparation_ms = start.elapsed().as_secs_f64() * 1_000.0;
    let options = SimilarityFitOptions {
        reflection_handling: ReflectionHandling::ClosestProperRotation,
        capture_correspondence_provenance: false,
        ..SimilarityFitOptions::default()
    };
    let mut expected = None;
    let mut outputs_checked = 0;
    let trace_mode = args.len() == 4;
    let mut trace = Vec::with_capacity(if trace_mode { samples + 21 } else { 0 });
    let mut measure = || -> Result<_, Box<dyn Error>> {
        let start = Instant::now();
        let transform = fit_similarity_transform_correspondences(
            black_box(&source),
            black_box(&target),
            None,
            options,
        )?;
        let columns = transform.to_cols_array_2d();
        let matrix: [f32; 16] = std::array::from_fn(|index| columns[index % 4][index / 4]);
        black_box(&transform);
        black_box(&matrix);
        let elapsed = start.elapsed().as_secs_f64() * 1_000.0;
        validate_output(&matrix, if trace_mode { None } else { expected.as_ref() })?;
        if trace_mode {
            trace.push(matrix);
        }
        expected.get_or_insert(matrix);
        outputs_checked += 1;
        Ok((elapsed, matrix))
    };
    let (one_shot_ms, _) = measure()?;
    for _ in 0..20 {
        measure()?;
    }
    let mut warm_ms = Vec::with_capacity(samples);
    let mut matrix = [0.0; 16];
    for _ in 0..samples {
        let (elapsed, output) = measure()?;
        warm_ms.push(elapsed);
        matrix = output;
    }
    let evidence = feature_validation_io::create_validation_sidecar(
        Path::new(&args[2]),
        feature_validation_io::ValidationPayload::OrderedRigidTransform(matrix),
    )?;
    let mut trace_sha256 = None;
    if let Some(path) = args.get(3) {
        let trace_bytes = similarity_fit_sidecar::encode_trace(&trace)?;
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)?;
        file.write_all(&trace_bytes)?;
        file.flush()?;
        trace_sha256 = Some(similarity_fit_sidecar::sha256(&trace_bytes));
    }
    serde_json::to_writer(
        std::io::stdout().lock(),
        &serde_json::json!({
            "schema":"photonmesh-similarity-fit-screen-1", "library":"photonmesh",
            "evidence_status":"development-not-certified",
            "input_format":similarity_fit_sidecar::FORMAT, "matrix_layout":"row-major-f32",
            "boolcompute_source_state":env!("CRATER_BINARY_SOURCE_STATE"),
            "count":source.len(), "samples":samples, "threads":16, "warmup":20,
            "outputs_checked":outputs_checked,
            "validation":if trace_mode {"all-call-finite-trace-v1"} else {"all-call-bitwise-stability-v1"},
            "trace_sha256":trace_sha256, "trace_count":trace.len(),
            "input_sha256":similarity_fit_sidecar::sha256(&bytes),
            "output_exact_sha256":evidence.exact_output_sha256,
            "output_sidecar_sha256":evidence.sidecar_sha256,
            "output_kind":evidence.kind.name(), "preparation_ms":preparation_ms,
            "one_shot_ms":one_shot_ms, "warm_ms":warm_ms, "matrix":matrix
        }),
    )?;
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
    use super::*;

    #[test]
    fn rejects_nonfinite_and_changed_bits() {
        let mut matrix = [0.0; 16];
        matrix[0] = 1.7;
        matrix[5] = 1.7;
        matrix[10] = 1.7;
        matrix[15] = 1.0;
        assert!(validate_output(&matrix, None).is_ok());
        assert!(validate_output(&matrix, Some(&matrix)).is_ok());
        for value in [-0.0, 1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut changed = matrix;
            changed[3] = value;
            assert!(validate_output(&changed, Some(&matrix)).is_err());
        }
    }
}
