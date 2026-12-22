//! Independent, hash-bound validator for the known-pairs similarity campaign.
use crater_bench::{feature_validation_io, similarity_fit_reference, similarity_fit_sidecar};
use std::{error::Error, io::Read};

fn read_bounded(path: &str, limit: usize) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(limit as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err("sidecar exceeds resource limit".into());
    }
    Ok(bytes)
}

fn lowercase_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 5 || !matches!(args[0].as_str(), "--sidecars" | "--trace") {
        return Err(
            "usage: similarity-fit-validate (--sidecars|--trace) INPUT OUTPUT INPUT_SHA256 OUTPUT_SHA256"
                .into(),
        );
    }
    let trace_mode = args[0] == "--trace";
    if !lowercase_sha256(&args[3]) || !lowercase_sha256(&args[4]) {
        return Err("expected lowercase SHA-256 hashes".into());
    }
    let input_bytes = read_bounded(&args[1], similarity_fit_sidecar::MAX_BYTES)?;
    let output_bytes = read_bounded(
        &args[2],
        if trace_mode {
            similarity_fit_sidecar::MAX_TRACE_BYTES
        } else {
            80
        },
    )?;
    let input_sha256 = similarity_fit_sidecar::sha256(&input_bytes);
    let output_sha256 = similarity_fit_sidecar::sha256(&output_bytes);
    if input_sha256 != args[3] || output_sha256 != args[4] {
        return Err("sidecar SHA-256 mismatch".into());
    }
    let input = similarity_fit_sidecar::decode(&input_bytes)?;
    if trace_mode {
        let matrices = similarity_fit_sidecar::decode_trace(&output_bytes)?;
        let mut unique = std::collections::HashSet::new();
        let mut maximum_position_error = 0.0_f64;
        let mut maximum_residual = 0.0_f64;
        let mut maximum_scale_spread = 0.0_f64;
        for matrix in &matrices {
            if unique.insert(matrix.map(f32::to_bits)) {
                let comparison = similarity_fit_reference::compare_known_fit(
                    &input.source,
                    &input.target,
                    &input.expected,
                    matrix,
                )?;
                maximum_position_error =
                    maximum_position_error.max(comparison.maximum_position_error);
                maximum_residual = maximum_residual.max(comparison.maximum_residual);
                maximum_scale_spread = maximum_scale_spread.max(comparison.scale_spread);
            }
        }
        matrices.last().ok_or("empty similarity trace")?;
        println!(
            "{}",
            serde_json::json!({
                "schema":"photonmesh-similarity-fit-trace-validation-1",
                "input_sha256":input_sha256,
                "trace_sha256":output_sha256,
                "contract":similarity_fit_reference::CONTRACT,
                "transforms_checked":matrices.len(),
                "unique_transforms_checked":unique.len(),
                "pairs_per_transform":input.source.len(),
                "maximum_position_error":maximum_position_error,
                "maximum_residual":maximum_residual,
                "maximum_scale_spread":maximum_scale_spread,
                "validator_source_state":env!("CRATER_BINARY_SOURCE_STATE")
            })
        );
        return Ok(());
    }
    let matrix = feature_validation_io::read_ordered_rigid_transform(&output_bytes)?;
    let comparison = similarity_fit_reference::compare_known_fit(
        &input.source,
        &input.target,
        &input.expected,
        &matrix,
    )?;
    println!(
        "{}",
        serde_json::json!({
            "schema":"photonmesh-similarity-fit-bound-validation-1",
            "input_format":similarity_fit_sidecar::FORMAT,
            "input_sha256":input_sha256,
            "output_format":feature_validation_io::VALIDATION_FORMAT,
            "output_kind":"ordered-rigid-transform",
            "output_sha256":output_sha256,
            "validator_source_state":env!("CRATER_BINARY_SOURCE_STATE"),
            "comparison":comparison
        })
    );
    Ok(())
}
