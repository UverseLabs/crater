//! Full native PCA-box construction producer; independent validation is required.
use crater::oriented_bounds::{BoundsMethod, oriented_bounds, pca_box_geometry};
use sha2::{Digest, Sha256};
use std::{
    error::Error,
    hint::black_box,
    io::{Read, Write},
    path::Path,
    time::Instant,
};

const MAX_POINTS: usize = 1_000_000;
const MAX_BYTES: usize = 12 + MAX_POINTS * 12;

fn decode(bytes: &[u8]) -> Result<Vec<[f32; 3]>, &'static str> {
    if bytes.len() < 12 || &bytes[..4] != b"OBP1" {
        return Err("invalid OBP1 header");
    }
    let count = u64::from_le_bytes(bytes[4..12].try_into().unwrap());
    if !(4..=MAX_POINTS as u64).contains(&count) || bytes.len() != 12 + count as usize * 12 {
        return Err("invalid OBP1 point count or byte length");
    }
    let points: Vec<[f32; 3]> = bytes[12..]
        .chunks_exact(12)
        .map(|point| {
            std::array::from_fn(|axis| {
                f32::from_le_bytes(point[axis * 4..axis * 4 + 4].try_into().unwrap())
            })
        })
        .collect();
    if points.iter().flatten().any(|value| !value.is_finite()) {
        return Err("nonfinite input coordinate");
    }
    Ok(points)
}

fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn run() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 3 && !(args.len() == 4 && args[3] == "--geometry-only") {
        return Err(
            "usage: oriented-bounds-screen INPUT.obp SAMPLES OUTPUT.obt [--geometry-only]".into(),
        );
    }
    let geometry_only = args.len() == 4;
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
    rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build_global()?;
    let mut input = Vec::new();
    std::fs::File::open(&args[0])?
        .take(MAX_BYTES as u64 + 1)
        .read_to_end(&mut input)?;
    let prepare = Instant::now();
    let points = decode(&input)?;
    let preparation_ms = prepare.elapsed().as_secs_f64() * 1000.0;
    let mut trace = Vec::with_capacity(12 + (samples + 21) * 120);
    trace.extend_from_slice(b"OBT1");
    trace.extend_from_slice(&((samples + 21) as u64).to_le_bytes());
    let mut measure = || -> Result<f64, Box<dyn Error>> {
        let start = Instant::now();
        let (center, axes, half_extents) = if geometry_only {
            let bounds = pca_box_geometry(black_box(&points))?;
            (bounds.center, bounds.axes, bounds.half_extents)
        } else {
            // Observe the complete public result before selecting geometry so
            // ThinLTO must materialize witnesses and metrics inside the timer.
            let bounds = black_box(oriented_bounds(
                black_box(&points),
                BoundsMethod::PrincipalAxes,
            )?);
            (bounds.center, bounds.axes, bounds.half_extents)
        };
        let values: [f64; 15] = std::array::from_fn(|index| match index {
            0..=2 => center[index],
            3..=11 => axes[(index - 3) / 3][(index - 3) % 3],
            _ => half_extents[index - 12],
        });
        black_box(&values);
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        if values.iter().any(|value| !value.is_finite()) {
            return Err("nonfinite box output".into());
        }
        if values[12..].iter().any(|value| *value < 0.0) {
            return Err("negative half extent".into());
        }
        for value in values {
            trace.extend_from_slice(&value.to_le_bytes());
        }
        Ok(elapsed)
    };
    let one_shot_ms = measure()?;
    for _ in 0..20 {
        measure()?;
    }
    let mut warm_ms = Vec::with_capacity(samples);
    for _ in 0..samples {
        warm_ms.push(measure()?);
    }
    let mut output = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[2])?;
    output.write_all(&trace)?;
    output.flush()?;
    serde_json::to_writer(
        std::io::stdout().lock(),
        &serde_json::json!({
            "schema":"photonmesh-oriented-bounds-screen-1", "library":"photonmesh",
            "evidence_status":"development-not-certified",
            "scope":"full-dimensional-point-pca-box-geometry-only",
            "timed_scope":if geometry_only {
                "fresh-geometry-only-point-pca-build-and-constant-size-output-conversion"
            } else {
                "full-rich-point-pca-build-and-constant-size-output-conversion"
            },
            "rich_output_observed":!geometry_only,
            "geometry_only":geometry_only,
            "input_format":"OBP1-count-u64-points-f32le-v1",
            "output_format":"OBT1-count-u64-boxes-15-f64le-v1",
            "output_layout":"center-xyz-axes-axis-major-xyz-half-extents-xyz",
            "validation":"all-call-finite-nonnegative-extents-trace-v1",
            "boolcompute_source_state":env!("CRATER_BINARY_SOURCE_STATE"),
            "count":points.len(), "samples":samples, "warmup":20, "threads":16,
            "one_shot_ms":one_shot_ms, "warm_ms":warm_ms, "preparation_ms":preparation_ms,
            "trace_count":samples+21, "outputs_checked":samples+21,
            "input_sha256":hash(&input), "trace_sha256":hash(&trace)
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
    fn valid() -> Vec<u8> {
        let mut bytes = b"OBP1".to_vec();
        bytes.extend_from_slice(&4_u64.to_le_bytes());
        for point in [
            [0.0_f32; 3],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ] {
            for value in point {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        bytes
    }
    #[test]
    fn preserves_exact_f32_inputs() {
        let points = decode(&valid()).unwrap();
        assert_eq!(points.len(), 4);
        assert_eq!(points[3], [0.0, 0.0, 1.0]);
    }
    #[test]
    fn malformed_or_nonfinite_input_is_rejected() {
        let bytes = valid();
        for length in 0..bytes.len() {
            assert!(decode(&bytes[..length]).is_err());
        }
        let mut extended = bytes.clone();
        extended.push(0);
        assert!(decode(&extended).is_err());
        let mut oversized = bytes.clone();
        oversized[4..12].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(decode(&oversized).is_err());
        for nonfinite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut bad = bytes.clone();
            bad[12..16].copy_from_slice(&nonfinite.to_le_bytes());
            assert!(decode(&bad).is_err());
        }
    }
}
