//! Dedicated CPU correctness/timing producer; not a cross-library equivalence report.
use std::{env, fs, hint::black_box, path::PathBuf, time::Instant};

use crater::sampling::{
    PreparedSurfaceSampler, SurfaceSampleSet, SurfaceSamplerPreparationOptions,
    SurfaceSamplingExecution, SurfaceSamplingOptions, SurfaceSamplingPattern, sample_surface,
};
use crater::{Mesh, primitives};
use crater_bench::feature_validation_io::{
    canonical_face_soup_sha256, exact_input_sha256, topology_fixture_obj,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

#[cfg(windows)]
#[global_allocator]
static GLOBAL_ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

type AnyResult<T> = Result<T, Box<dyn std::error::Error>>;
const CONTRACT: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/surface-sampling-position-only-v1.json"
));
const REGISTRY: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/custom-fixtures.json"
));
const PREPARED: &str = "surface_sample_prepared_stratified_4096";
const CONVENIENCE: &str = "surface_sample_convenience_stratified_4096";
const COUNT: usize = 4096;
const WARMUPS: usize = 20;

struct Cli {
    input: PathBuf,
    output_dir: PathBuf,
    operation: String,
    scale: String,
    custom_fixture_id: Option<String>,
    samples: usize,
}

fn parse_cli(arguments: impl IntoIterator<Item = String>) -> AnyResult<Cli> {
    let mut arguments = arguments.into_iter();
    let (mut input, mut output_dir, mut operation, mut scale, mut custom_fixture_id) =
        (None, None, None, None, None);
    let mut samples = None;
    while let Some(key) = arguments.next() {
        let value = arguments
            .next()
            .ok_or_else(|| format!("missing value for {key}"))?;
        match key.as_str() {
            "--input" if input.is_none() => input = Some(PathBuf::from(value)),
            "--output-dir" if output_dir.is_none() => output_dir = Some(PathBuf::from(value)),
            "--operation" if operation.is_none() => operation = Some(value),
            "--scale" if scale.is_none() => scale = Some(value),
            "--custom-fixture-id" if custom_fixture_id.is_none() => custom_fixture_id = Some(value),
            "--samples" if samples.is_none() => samples = Some(value.parse::<usize>()?),
            _ => return Err(format!("unknown or repeated argument {key}").into()),
        }
    }
    let operation = operation.ok_or("--operation required")?;
    if operation != PREPARED && operation != CONVENIENCE {
        return Err("unsupported surface sampling operation".into());
    }
    let scale = scale.ok_or("--scale required")?;
    if !matches!(
        scale.as_str(),
        "small" | "medium" | "huge" | "giant" | "custom"
    ) {
        return Err("unsupported scale".into());
    }
    match (scale.as_str(), custom_fixture_id.as_deref()) {
        ("custom", Some(id)) if valid_id(id) => {}
        ("custom", _) => return Err("custom requires safe --custom-fixture-id".into()),
        (_, Some(_)) => return Err("custom fixture ID is forbidden on standard scales".into()),
        _ => {}
    }
    let samples = samples.unwrap_or(10_000);
    if !(1..=10_000).contains(&samples) {
        return Err("--samples must be 1..=10000 (smaller runs are screening only)".into());
    }
    Ok(Cli {
        input: input.ok_or("--input required; no synthetic fallback")?,
        output_dir: output_dir.ok_or("--output-dir required (must not exist)")?,
        operation,
        scale,
        custom_fixture_id,
        samples,
    })
}

fn valid_id(id: &str) -> bool {
    let bytes = id.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= 64
        && (bytes[0].is_ascii_lowercase() || bytes[0].is_ascii_digit())
        && bytes
            .iter()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'_' | b'-'))
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn source_bytes(mesh: &Mesh) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(mesh.vertex_count() as u64).to_le_bytes());
    bytes.extend_from_slice(&(mesh.triangle_count() as u64).to_le_bytes());
    for point in mesh.vertices() {
        for value in point {
            bytes.extend_from_slice(&value.to_bits().to_le_bytes());
        }
    }
    for face in mesh.triangles() {
        for value in face {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    bytes
}

fn output_bytes(output: &SurfaceSampleSet) -> AnyResult<Vec<u8>> {
    if output.samples.len() != COUNT
        || output.requested_count != COUNT
        || output.candidate_count != COUNT
        || output.rejected_by_minimum_distance != 0
        || !output.exact_count
        || output.guaranteed_minimum_distance.is_some()
        || output.used_parallel_execution
    {
        return Err("surface sampler request flags/counts violate fixed workload".into());
    }
    let mut bytes = Vec::with_capacity(12 + COUNT * 64);
    bytes.extend_from_slice(b"PSS1");
    bytes.extend_from_slice(&(COUNT as u64).to_le_bytes());
    for sample in &output.samples {
        if sample.normal.is_some()
            || sample.tangent.is_some()
            || sample.tex_coords_0.is_some()
            || sample.color_0.is_some()
            || sample.material.is_some()
        {
            return Err("position-only workload unexpectedly produced attributes".into());
        }
        bytes.extend_from_slice(&sample.provenance.triangle.to_le_bytes());
        for value in sample.provenance.vertices {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for value in sample.provenance.barycentric {
            if !value.is_finite() {
                return Err("nonfinite barycentric".into());
            }
            bytes.extend_from_slice(&value.to_bits().to_le_bytes());
        }
        for value in sample.position.into_iter().chain(sample.geometric_normal) {
            if !value.is_finite() {
                return Err("nonfinite sample position/normal".into());
            }
            bytes.extend_from_slice(&value.to_bits().to_le_bytes());
        }
    }
    Ok(bytes)
}

fn input_scale(mesh: &Mesh) -> f64 {
    let bounds = mesh.bounds();
    let lo = bounds.min.to_array().map(f64::from);
    let hi = bounds.max.to_array().map(f64::from);
    ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2)).sqrt()
}

fn validate_fixture(
    cli: &Cli,
    mesh: &Mesh,
    obj: &[u8],
    exact: &str,
    canonical: &str,
    scale: f64,
) -> AnyResult<()> {
    if mesh.vertex_count() == 0 || mesh.triangle_count() == 0 || !scale.is_finite() || scale <= 0.0
    {
        return Err("nonempty finite positive-scale triangle input required".into());
    }
    // The strict loader rejects payload records; retain this guard if the loader changes.
    let attrs = mesh.attributes();
    if attrs.normals.is_some()
        || attrs.tangents.is_some()
        || attrs.tex_coords_0.is_some()
        || attrs.colors_0.is_some()
        || mesh.triangle_materials().is_some()
    {
        return Err("attributes are outside position-only contract; no stripping allowed".into());
    }
    if let Some(id) = cli.custom_fixture_id.as_deref() {
        let registry: Value = serde_json::from_slice(REGISTRY)?;
        let entry = registry["fixtures"]
            .as_array()
            .ok_or("bad custom registry")?
            .iter()
            .find(|entry| entry["id"].as_str() == Some(id))
            .ok_or("unregistered custom fixture ID")?;
        if entry["obj_sha256"].as_str() != Some(sha256(obj).as_str())
            || entry["input_exact_hash"].as_str() != Some(exact)
            || entry["input_canonical_exact_hash"].as_str() != Some(canonical)
            || entry["input_vertices"].as_u64() != Some(mesh.vertex_count() as u64)
            || entry["input_triangles"].as_u64() != Some(mesh.triangle_count() as u64)
            || entry["input_scale_bits"].as_str()
                != Some(format!("{:016x}", scale.to_bits()).as_str())
        {
            return Err("custom source does not match exact registered fixture identity".into());
        }
    } else {
        let contract: Value = serde_json::from_slice(CONTRACT)?;
        let dims = &contract["standard_fixtures"][&cli.scale];
        let expected = primitives::deformed_sphere(
            1.0,
            dims[0].as_u64().ok_or("bad segments")? as u32,
            dims[1].as_u64().ok_or("bad rings")? as u32,
        )?;
        if exact_input_sha256(&expected) != exact {
            return Err("standard scale OBJ does not match frozen deformed-sphere source".into());
        }
    }
    Ok(())
}

fn quantile(values: &[f64], numerator: usize, denominator: usize) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[(sorted.len() * numerator)
        .div_ceil(denominator)
        .saturating_sub(1)]
}

fn main() -> AnyResult<()> {
    let cli = parse_cli(env::args().skip(1))?;
    if cli.output_dir.exists() {
        return Err("--output-dir already exists; refusing overwrite".into());
    }
    let obj = fs::read(&cli.input)?;
    let mesh = topology_fixture_obj(&obj)?;
    let exact = exact_input_sha256(&mesh);
    let canonical = canonical_face_soup_sha256(&mesh)?;
    let scale = input_scale(&mesh);
    validate_fixture(&cli, &mesh, &obj, &exact, &canonical, scale)?;
    let preparation = SurfaceSamplerPreparationOptions::default();
    let options = SurfaceSamplingOptions {
        count: COUNT,
        seed: 0,
        pattern: SurfaceSamplingPattern::Stratified,
        execution: SurfaceSamplingExecution::Sequential,
        minimum_distance: None,
    };
    let (prepared, preparation_ms) = if cli.operation == PREPARED {
        let started = Instant::now();
        let sampler = PreparedSurfaceSampler::new(&mesh, preparation)?;
        (
            Some(sampler),
            Some(started.elapsed().as_secs_f64() * 1000.0),
        )
    } else {
        (None, None)
    };

    let mut previous = None;
    let mut reference = None;
    let mut final_bytes = Vec::new();
    let mut first_ms = 0.0;
    let mut warmup_ms = Vec::with_capacity(WARMUPS);
    let mut measured_ms = Vec::with_capacity(cli.samples);
    let invocation_count = cli
        .samples
        .checked_add(WARMUPS)
        .and_then(|count| count.checked_add(1))
        .ok_or("invocation count overflow")?;
    let mut actual_output_hashes = Vec::with_capacity(invocation_count);
    for invocation in 0..invocation_count {
        let started = Instant::now();
        drop(previous.take()); // Disposal belongs to the measured operation.
        let output = if let Some(sampler) = prepared.as_ref() {
            sampler.sample(black_box(options))?
        } else {
            sample_surface(black_box(&mesh), preparation, black_box(options))?
        };
        black_box(&output);
        let elapsed = started.elapsed().as_secs_f64() * 1000.0;
        // Every actual result is inspected before it can be overwritten; no validation in clocks.
        let bytes = output_bytes(&output)?;
        if let Some(expected) = reference.as_ref() {
            if &bytes != expected {
                return Err(format!("determinism mismatch at invocation {invocation}").into());
            }
        } else {
            reference = Some(bytes.clone());
        }
        actual_output_hashes.push(sha256(&bytes));
        if invocation == 0 {
            first_ms = elapsed;
        } else if invocation <= WARMUPS {
            warmup_ms.push(elapsed);
        } else {
            measured_ms.push(elapsed);
        }
        final_bytes = bytes;
        previous = Some(output);
    }
    let statistics = match prepared.as_ref() {
        Some(sampler) => sampler.statistics(),
        None => PreparedSurfaceSampler::new(&mesh, preparation)?.statistics(),
    };
    let source_data = source_bytes(&mesh);
    let source_sidecar_sha256 = sha256(&source_data);
    if source_sidecar_sha256 != exact {
        return Err("source serialization/hash disagreement".into());
    }
    let contract: Value = serde_json::from_slice(CONTRACT)?;
    let source_state = env!("CRATER_BINARY_SOURCE_STATE");
    let run_group_id = env::var("CRATER_MATRIX_RUN_GROUP_ID").unwrap_or_default();
    let mut publication_blockers = Vec::new();
    if cli.samples != 10_000 {
        publication_blockers.push("not the 10000-sample distribution protocol");
    }
    if !source_state.ends_with("-clean") {
        publication_blockers.push("dirty producer source state");
    }
    if run_group_id.is_empty() {
        publication_blockers.push("missing explicit run group ID");
    }
    let case_id = match cli.custom_fixture_id.as_deref() {
        Some(id) => format!("{}/custom/{id}", cli.operation),
        None => format!("{}/{}", cli.operation, cli.scale),
    };
    let report = json!({
        "schema": "photonmesh-surface-sampling-raw-1", "feature_id": "sampling.surface",
        "role": "boolcompute-cpu", "operation_id": cli.operation, "case_id": case_id,
        "scale": cli.scale, "custom_fixture_id": cli.custom_fixture_id,
        "source_state": source_state, "executable_sha256": sha256(&fs::read(env::current_exe()?)?),
        "build_profile": env!("CRATER_BUILD_PROFILE"),
        "build_flags": env!("CRATER_BUILD_FLAGS"), "run_group_id": run_group_id,
        "input": { "obj_path": fs::canonicalize(&cli.input)?.to_string_lossy(),
            "obj_sha256": sha256(&obj), "vertices": mesh.vertex_count(), "triangles": mesh.triangle_count(),
            "exact_hash": exact, "canonical_exact_hash": canonical,
            "scale": scale, "scale_bits": format!("{:016x}", scale.to_bits()),
            "source_sidecar": "source.bin", "source_sidecar_sha256": source_sidecar_sha256 },
        "contract": {"path": "contract.json", "sha256": sha256(CONTRACT)},
        "custom_registry": {"path": "custom-fixtures.json", "sha256": sha256(REGISTRY)},
        "request": contract["sampling"], "timed_scope": contract["operations"][&cli.operation]["timed_scope"],
        "timing": { "preparation_ms": preparation_ms, "first_invocation_ms": first_ms,
            "first_invocation_kind": if prepared.is_some() {"prepared-first"} else {"preparation-inclusive-convenience"},
            "warmup_ms": warmup_ms, "retained_ms": measured_ms,
            "median_ms": quantile(&measured_ms, 1, 2), "p95_ms": quantile(&measured_ms, 95, 100),
            "p99_ms": quantile(&measured_ms, 99, 100), "quantile_algorithm": "nearest-rank", "outlier_removal": "none" },
        "statistics": { "source_triangle_count": statistics.source_triangle_count,
            "sampleable_triangle_count": statistics.sampleable_triangle_count,
            "zero_area_triangle_count": statistics.zero_area_triangle_count,
            "duplicate_triangle_count": statistics.duplicate_triangle_count, "total_area": statistics.total_area,
            "acceleration_bytes": statistics.acceleration_bytes },
        "output": {"first_sidecar": "first.pss", "final_sidecar": "final.pss", "count": COUNT,
            "sha256": sha256(&final_bytes), "request_flags": {"requested_count": COUNT,
            "candidate_count": COUNT, "rejected_by_minimum_distance": 0, "exact_count": true,
            "guaranteed_minimum_distance": null, "used_parallel_execution": false},
            "actual_invocations_checked": actual_output_hashes.len(), "actual_output_hashes": actual_output_hashes,
            "repeat_check": "full ordered byte comparison of every actual invocation outside clocks" },
        "quality_scope": contract["quality_scope"], "correctness_certificate": "pending-independent-replay",
        "comparators": contract["comparators"], "publication_blockers": publication_blockers
    });
    fs::create_dir(&cli.output_dir)?;
    fs::write(cli.output_dir.join("source.bin"), source_data)?;
    fs::write(
        cli.output_dir.join("first.pss"),
        reference.ok_or("no first output")?,
    )?;
    fs::write(cli.output_dir.join("final.pss"), final_bytes)?;
    fs::write(cli.output_dir.join("contract.json"), CONTRACT)?;
    fs::write(cli.output_dir.join("custom-fixtures.json"), REGISTRY)?;
    fs::write(
        cli.output_dir.join("report.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    println!("{}", cli.output_dir.join("report.json").display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn args(scale: &str) -> Vec<String> {
        [
            "--input",
            "source.obj",
            "--output-dir",
            "new-result",
            "--operation",
            PREPARED,
            "--scale",
            scale,
        ]
        .into_iter()
        .map(str::to_owned)
        .collect()
    }
    #[test]
    fn custom_requires_explicit_safe_identity_and_input() {
        assert!(parse_cli(args("custom")).is_err());
        for id in ["", "../lion", "Lion", "a b"] {
            let mut a = args("custom");
            a.extend(["--custom-fixture-id".into(), id.into()]);
            assert!(parse_cli(a).is_err());
        }
        let mut a = args("custom");
        a.extend(["--custom-fixture-id".into(), "lion-static".into()]);
        assert!(parse_cli(a.clone()).is_ok());
        a.drain(0..2);
        assert!(parse_cli(a).is_err());
    }
    #[test]
    fn standard_rejects_even_empty_custom_identity() {
        let mut a = args("small");
        a.extend(["--custom-fixture-id".into(), "".into()]);
        assert!(parse_cli(a).is_err());
    }
    #[test]
    fn samples_are_bounded_and_cannot_be_repeated() {
        assert_eq!(parse_cli(args("small")).unwrap().samples, 10_000);
        for value in ["0", "10001", "18446744073709551615"] {
            let mut a = args("small");
            a.extend(["--samples".into(), value.into()]);
            assert!(parse_cli(a).is_err());
        }
        let mut a = args("small");
        a.extend([
            "--samples".into(),
            "1".into(),
            "--samples".into(),
            "2".into(),
        ]);
        assert!(parse_cli(a).is_err());
    }
    #[test]
    fn strict_fixture_loader_does_not_strip_attributes_or_triangulate() {
        assert!(topology_fixture_obj(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 1\nf 1 2 3\n").is_err());
        assert!(topology_fixture_obj(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3 1\n").is_err());
    }
    #[test]
    fn actual_record_encoding_retains_float_bits_and_checks_request_flags() {
        let mesh = Mesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0, 1, 2]],
        )
        .unwrap();
        let mut output = sample_surface(
            &mesh,
            SurfaceSamplerPreparationOptions::default(),
            SurfaceSamplingOptions {
                count: COUNT,
                execution: SurfaceSamplingExecution::Sequential,
                ..SurfaceSamplingOptions::default()
            },
        )
        .unwrap();
        output.samples[0].position[0] = 0.0;
        let positive = output_bytes(&output).unwrap();
        output.samples[0].position[0] = -0.0;
        let negative = output_bytes(&output).unwrap();
        assert_eq!(positive.len(), 12 + COUNT * 64);
        assert_ne!(positive, negative);
        output.requested_count -= 1;
        assert!(output_bytes(&output).is_err());
    }
    #[test]
    fn quantiles_use_nearest_rank() {
        assert_eq!(quantile(&[4.0, 1.0, 3.0, 2.0], 1, 2), 2.0);
        assert_eq!(quantile(&[4.0, 1.0, 3.0, 2.0], 99, 100), 4.0);
    }
}
