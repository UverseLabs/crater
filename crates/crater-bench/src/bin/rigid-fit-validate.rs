//! Development validator; not yet a hash-bound feature-matrix certificate.
use crater_bench::{feature_validation_io, rigid_fit_sidecar};
use serde::Deserialize;
use std::{
    error::Error,
    io::{self, Read},
};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    source: Vec<[f32; 3]>,
    target: Vec<[f32; 3]>,
    expected: [f64; 16],
    matrix: [f32; 16],
}
fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() == 5 && matches!(args[0].as_str(), "--sidecars" | "--trace") {
        let trace = args[0] == "--trace";
        for hash in [&args[3], &args[4]] {
            if hash.len() != 64
                || !hash
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            {
                return Err("expected lowercase SHA-256 hashes".into());
            }
        }
        let read = |path: &str, limit: usize| -> Result<Vec<u8>, Box<dyn Error>> {
            let mut bytes = Vec::new();
            std::fs::File::open(path)?
                .take(limit as u64 + 1)
                .read_to_end(&mut bytes)?;
            if bytes.len() > limit {
                return Err("sidecar exceeds resource limit".into());
            }
            Ok(bytes)
        };
        let input_bytes = read(&args[1], rigid_fit_sidecar::MAX_BYTES)?;
        let output_bytes = read(
            &args[2],
            if trace {
                rigid_fit_sidecar::MAX_TRACE_BYTES
            } else {
                80
            },
        )?;
        let input_sha256 = rigid_fit_sidecar::sha256(&input_bytes);
        let output_sha256 = rigid_fit_sidecar::sha256(&output_bytes);
        if input_sha256 != args[3] || output_sha256 != args[4] {
            return Err("sidecar SHA-256 mismatch".into());
        }
        let input = rigid_fit_sidecar::decode(&input_bytes)?;
        if trace {
            let matrices = rigid_fit_sidecar::decode_trace(&output_bytes)?;
            let mut unique = std::collections::HashSet::new();
            let mut maximum_position_error = 0.0_f64;
            let mut maximum_residual = 0.0_f64;
            for matrix in &matrices {
                // Identical bits need only one independent geometric check.
                if !unique.insert(matrix.map(f32::to_bits)) {
                    continue;
                }
                let comparison = crater_bench::rigid_fit_reference::compare_known_fit(
                    &input.source,
                    &input.target,
                    &input.expected,
                    matrix,
                )?;
                maximum_position_error =
                    maximum_position_error.max(comparison.maximum_position_error);
                maximum_residual = maximum_residual.max(comparison.maximum_residual);
            }
            println!(
                "{}",
                serde_json::json!({"schema":"photonmesh-rigid-fit-trace-validation-1",
                "input_sha256":input_sha256,"trace_sha256":output_sha256,
                "contract":crater_bench::rigid_fit_reference::CONTRACT,
                "transforms_checked":matrices.len(),"unique_transforms_checked":unique.len(),
                "pairs_per_transform":input.source.len(),"maximum_position_error":maximum_position_error,
                "maximum_residual":maximum_residual,"validator_source_state":env!("CRATER_BINARY_SOURCE_STATE")})
            );
            return Ok(());
        }
        let matrix = feature_validation_io::read_ordered_rigid_transform(&output_bytes)?;
        let comparison = crater_bench::rigid_fit_reference::compare_known_fit(
            &input.source,
            &input.target,
            &input.expected,
            &matrix,
        )?;
        println!(
            "{}",
            serde_json::json!({"schema":"photonmesh-rigid-fit-bound-validation-1",
            "input_format":rigid_fit_sidecar::FORMAT,"input_sha256":input_sha256,
            "output_format":feature_validation_io::VALIDATION_FORMAT,"output_kind":"ordered-rigid-transform",
            "output_sha256":output_sha256,"validator_source_state":env!("CRATER_BINARY_SOURCE_STATE"),"comparison":comparison})
        );
        return Ok(());
    }
    if !args.is_empty() {
        return Err("use stdin JSON or --sidecars INPUT OUTPUT INPUT_SHA256 OUTPUT_SHA256".into());
    }
    let mut bytes = Vec::new();
    io::stdin().take(16_000_001).read_to_end(&mut bytes)?;
    if bytes.len() > 16_000_000 {
        return Err("input too large".into());
    }
    let input: Input = serde_json::from_slice(&bytes)?;
    let comparison = crater_bench::rigid_fit_reference::compare_known_fit(
        &input.source,
        &input.target,
        &input.expected,
        &input.matrix,
    )?;
    println!("{}", serde_json::to_string(&comparison)?);
    Ok(())
}
