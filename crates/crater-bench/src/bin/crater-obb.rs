use std::cmp::Ordering;
use std::collections::HashMap;
use std::env;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use crater::{Mesh, Vec3};
use crater_bench::workload::{resident_translation, resident_translation_delta};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use xxhash_rust::xxh3::Xxh3;

type AnyResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const MAX_REQUESTED_BOOLEAN_OPERATIONS: usize = 100_000;
const MAX_OBJ_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const MAX_OBJ_LINE_BYTES: usize = 4 * 1024 * 1024;
const MAX_OBJ_FACE_VERTICES: usize = 1_000_000;
const MAX_OBJ_VERTICES: usize = 50_000_000;
const MAX_OBJ_TRIANGLES: usize = 100_000_000;
const FIXED_CUTTER_VERTICES: usize = 15_202;
const FIXED_CUTTER_TRIANGLES: usize = 30_400;

#[derive(Debug)]
struct Cli {
    fixtures: PathBuf,
    runner: PathBuf,
    runner_id: Option<String>,
    runner_args: Vec<String>,
    quality_class: String,
    workload: Workload,
    scale: String,
    warmup: usize,
    iterations: usize,
    work_dir: PathBuf,
    output: Option<PathBuf>,
    record_failures: bool,
    reference_report: Option<PathBuf>,
    volume_relative_tolerance: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Workload {
    FixedPair,
    MovingPoses,
}

impl Workload {
    fn parse(value: &str) -> std::result::Result<Self, String> {
        match value {
            "fixed-pair" => Ok(Self::FixedPair),
            "moving-poses" => Ok(Self::MovingPoses),
            _ => Err(format!(
                "--workload must be 'fixed-pair' or 'moving-poses', got '{value}'"
            )),
        }
    }

    const fn report_name(self) -> &'static str {
        match self {
            Self::FixedPair => "fixed-pair-resident-difference",
            Self::MovingPoses => "deterministic-moving-pose-resident-difference",
        }
    }
}

#[derive(Deserialize)]
struct FixtureManifest {
    schema: u32,
    generator: String,
    operation: String,
    b_vertex_frame: String,
    cutter_translation: [f32; 3],
    cases: Vec<FixtureCase>,
}

#[derive(Clone, Deserialize, Serialize)]
struct FixtureCase {
    scale: String,
    a: String,
    b: String,
    a_fingerprint: String,
    b_local_fingerprint: String,
    b_baked_fingerprint: String,
    input_vertices: usize,
    input_triangles: usize,
    bounding_box: FixtureBounds,
}

#[derive(Clone, Deserialize, Serialize)]
struct FixtureBounds {
    min: [f32; 3],
    max: [f32; 3],
}

#[derive(Deserialize)]
struct RunnerEnvelope {
    kind: String,
    version: u32,
    id: String,
    runs: Vec<RunnerRun>,
}

#[derive(Deserialize)]
struct RunnerRun {
    case_id: String,
    status: String,
    ops: Vec<RunnerOp>,
    #[serde(default)]
    request_semantics: Option<Value>,
}

#[derive(Deserialize)]
struct RunnerOp {
    status: String,
    #[serde(default)]
    io_ms: Option<f64>,
    #[serde(default)]
    import_ms: Option<f64>,
    #[serde(default)]
    preprocessing_ms: Option<f64>,
    #[serde(default)]
    operation_ms: Option<f64>,
    #[serde(default)]
    export_ms: Option<f64>,
    #[serde(default)]
    file: Option<String>,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    rhs_translation_delta: Option<[f64; 3]>,
    #[serde(default)]
    transformation_mode: Option<String>,
    #[serde(default)]
    input_vertex_rewrite: Option<bool>,
    #[serde(default)]
    tree_rebuild: Option<bool>,
    #[serde(default)]
    untimed_geometry: Option<RunnerGeometryMetrics>,
    #[serde(default)]
    result_cache_hit: Option<bool>,
}

#[derive(Clone, Deserialize, Serialize)]
struct RunnerGeometryMetrics {
    vertices: u64,
    triangles: u64,
    boundary_edges: u64,
    non_manifold_edges: u64,
    orientation_conflicts: u64,
    degenerate_triangles: u64,
    signed_volume: f64,
    absolute_volume: f64,
    validation_ms: f64,
}

#[derive(Serialize)]
struct CompetitorReport {
    schema: u32,
    protocol: &'static str,
    workload: &'static str,
    pose_schedule: Option<PoseScheduleReport>,
    volume_reference: Option<VolumeReferenceProvenance>,
    volume_relative_tolerance: f64,
    publication_eligible: bool,
    publication_requirement: &'static str,
    generated_unix_seconds: u64,
    boolcompute_git_commit: String,
    boolcompute_binary_source_state: &'static str,
    harness_binary_path: String,
    harness_binary_sha256: String,
    os: String,
    architecture: String,
    runner_id: String,
    runner_path: String,
    runner_binary_sha256: String,
    runner_build_info_sha256: Option<String>,
    runner_args: Vec<String>,
    quality_class: String,
    runner_build_info: Option<Value>,
    fixture_manifest_sha256: String,
    fixture_schema: u32,
    fixture_generator: String,
    fixture_operation: String,
    cutter_translation: [f32; 3],
    warmup: usize,
    iterations: usize,
    cases: Vec<CompetitorCaseReport>,
}

#[derive(Serialize)]
struct PoseScheduleReport {
    generator: &'static str,
    fixture_rhs_pose: &'static str,
    request_transform: &'static str,
    measured_pose_indices: String,
    phase_denominator: usize,
    exact_result_cache_lane: bool,
}

#[derive(Serialize)]
#[serde(untagged)]
enum CompetitorCaseReport {
    Success(Box<CompetitorCase>),
    Failure(Box<CompetitorFailure>),
}

#[derive(Serialize)]
struct CompetitorCase {
    status: &'static str,
    publication_eligible: bool,
    volume_reference_validated: bool,
    reference_absolute_volume: Option<f64>,
    reference_relative_volume_error: Option<f64>,
    scale: String,
    input_vertices: usize,
    input_triangles: usize,
    a_fingerprint: String,
    b_local_fingerprint: String,
    b_baked_fingerprint: String,
    verified_a_fingerprint: String,
    verified_b_baked_fingerprint: String,
    one_time_io_ms: f64,
    one_time_import_ms: f64,
    one_time_preprocessing_ms: f64,
    cold_operation_ms: f64,
    cold_mesh_visible_ms: f64,
    cold_pose_index: usize,
    resident_core: TimingSummary,
    resident_mesh_visible: TimingSummary,
    projected_1000_tick_core_total_ms: f64,
    projected_1000_tick_mesh_visible_total_ms: f64,
    amortized_1000_tick_core_ms_per_tick: f64,
    amortized_1000_tick_mesh_visible_ms_per_tick: f64,
    validation: ValidationReport,
    validated_pose_index: usize,
    validated_cutter_translation: [f32; 3],
    validated_rhs_translation_delta: [f32; 3],
    moving_geometry: Option<MovingGeometrySummary>,
}

#[derive(Serialize)]
struct MovingGeometrySummary {
    validated_samples: usize,
    first_pose_index: usize,
    last_pose_index: usize,
    min_vertices: u64,
    max_vertices: u64,
    min_triangles: u64,
    max_triangles: u64,
    min_signed_volume: f64,
    max_signed_volume: f64,
    min_absolute_volume: f64,
    max_absolute_volume: f64,
    total_validation_ms: f64,
    metrics_digest_algorithm: &'static str,
    metrics_digest: String,
    volume_reference_validated: bool,
    publication_eligible: bool,
    max_absolute_volume_error: Option<f64>,
    max_relative_volume_error: Option<f64>,
    p95_relative_volume_error: Option<f64>,
}

#[derive(Clone, Serialize)]
struct VolumeReferenceProvenance {
    path: String,
    report_sha256: String,
    git_commit: String,
    binary_source_state: String,
    backend: &'static str,
    iterations: usize,
    workload: &'static str,
}

struct VolumeReferenceReport {
    provenance: VolumeReferenceProvenance,
    cases: HashMap<String, VolumeReferenceCase>,
}

struct VolumeReferenceCase {
    fixed_absolute_volume: f64,
    absolute_volumes: Vec<f64>,
}

struct FixtureInputVerification {
    a_fingerprint: String,
    b_baked_fingerprint: String,
    a_absolute_volume: f64,
}

#[derive(Serialize)]
struct CompetitorFailure {
    status: &'static str,
    scale: String,
    input_vertices: usize,
    input_triangles: usize,
    a_fingerprint: String,
    b_local_fingerprint: String,
    b_baked_fingerprint: String,
    failure_stage: &'static str,
    error: String,
    timing_protocol_result: Option<Value>,
    validation_protocol_result: Option<Value>,
    validation: Option<ValidationReport>,
}

#[derive(Serialize)]
struct TimingSummary {
    median_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    mad_ms: f64,
    samples_ms: Vec<f64>,
}

#[derive(Serialize)]
struct ValidationReport {
    output_file: String,
    output_fingerprint_algorithm: &'static str,
    output_fingerprint: String,
    output_vertices: usize,
    output_triangles: usize,
    output_volume: f64,
    output_signed_volume: f64,
    output_closed_manifold: bool,
    output_boundary_edges: usize,
    output_non_manifold_edges: usize,
    output_orientation_conflicts: usize,
    output_degenerate_triangles: usize,
}

struct ValidatedMesh {
    vertices: Vec<[f64; 3]>,
    triangles: Vec<[u32; 3]>,
}

#[derive(Default)]
struct ValidatedTopology {
    degenerate_triangles: usize,
    boundary_edges: usize,
    non_manifold_edges: usize,
    orientation_conflicts: usize,
    signed_volume: f64,
}

#[derive(Default)]
struct EdgeUse {
    count: u32,
    direction_balance: i32,
}

impl ValidatedMesh {
    fn fingerprint(&self) -> u128 {
        let mut hash = Xxh3::new();
        hash.update(&(self.vertices.len() as u64).to_le_bytes());
        hash.update(&(self.triangles.len() as u64).to_le_bytes());
        for vertex in &self.vertices {
            for component in vertex {
                hash.update(&component.to_bits().to_le_bytes());
            }
        }
        for triangle in &self.triangles {
            for index in triangle {
                hash.update(&index.to_le_bytes());
            }
        }
        hash.digest128()
    }

    fn topology(&self) -> AnyResult<ValidatedTopology> {
        let mut report = ValidatedTopology::default();
        let mut edges: HashMap<(u32, u32), EdgeUse> = HashMap::new();
        let maximum_edges = self
            .triangles
            .len()
            .checked_mul(3)
            .ok_or_else(|| invalid_data("OBJ topology edge capacity overflowed usize"))?;
        edges.try_reserve(maximum_edges).map_err(|error| {
            invalid_data(format!(
                "cannot allocate OBJ topology edge map for {maximum_edges} edge uses: {error}"
            ))
        })?;
        for &[a, b, c] in &self.triangles {
            let pa = self.vertices[a as usize];
            let pb = self.vertices[b as usize];
            let pc = self.vertices[c as usize];
            let ab = subtract(pb, pa);
            let ac = subtract(pc, pa);
            let normal = cross(ab, ac);
            if a == b || b == c || c == a || dot(normal, normal) == 0.0 {
                report.degenerate_triangles += 1;
            }
            report.signed_volume += dot(pa, cross(pb, pc)) / 6.0;

            for (from, to) in [(a, b), (b, c), (c, a)] {
                let key = if from < to { (from, to) } else { (to, from) };
                let direction = if from < to { 1 } else { -1 };
                let edge = edges.entry(key).or_default();
                edge.count += 1;
                edge.direction_balance += direction;
            }
        }
        for edge in edges.values() {
            match edge.count {
                1 => report.boundary_edges += 1,
                2 if edge.direction_balance != 0 => report.orientation_conflicts += 1,
                2 => {}
                _ => report.non_manifold_edges += 1,
            }
        }
        Ok(report)
    }
}

impl ValidatedTopology {
    fn is_closed_manifold(&self) -> bool {
        self.degenerate_triangles == 0
            && self.boundary_edges == 0
            && self.non_manifold_edges == 0
            && self.orientation_conflicts == 0
    }
}

fn subtract(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn main() {
    if let Err(error) = run() {
        eprintln!("crater-obb: {error}");
        std::process::exit(1);
    }
}

fn run() -> AnyResult<()> {
    let runtime_source_state = repository_source_state();
    let binary_source_state = env!("CRATER_BINARY_SOURCE_STATE");
    if runtime_source_state != binary_source_state {
        return Err(invalid_data(format!(
            "benchmark binary/source mismatch: binary={binary_source_state}, checkout={runtime_source_state}; rebuild crater-obb before producing evidence"
        ))
        .into());
    }
    let cli = parse_cli()?;
    let harness_binary = env::current_exe()?.canonicalize()?;
    let harness_binary_sha256 = sha256_file(&harness_binary)?;
    let fixture_dir = cli.fixtures.canonicalize()?;
    let runner = cli.runner.canonicalize()?;
    let runner_binary_sha256 = sha256_file(&runner)?;
    let (runner_build_info, runner_build_info_sha256) = read_build_info(&runner)?;
    let manifest_bytes = read_file_limited(
        &fixture_dir.join("fixtures.json"),
        16 * 1024 * 1024,
        "fixture manifest",
    )?;
    let fixture_manifest_sha256 = sha256_bytes(&manifest_bytes);
    let manifest: FixtureManifest = serde_json::from_slice(&manifest_bytes)?;
    if manifest.schema != 3 {
        return Err(invalid_data(format!(
            "unsupported fixture schema {}; expected canonical fixed-cutter schema 3 with separately verifiable local and baked B fingerprints",
            manifest.schema
        ))
        .into());
    }
    if manifest.generator != "crater-bench"
        || manifest.operation != "difference"
        || manifest.b_vertex_frame != "baked-world-at-cutter-translation"
    {
        return Err(invalid_data(
            "fixture manifest must use generator=crater-bench, operation=difference, and the explicit baked B vertex frame",
        )
        .into());
    }
    validate_fixture_manifest_geometry(&manifest)?;
    let canonical_b_fingerprint = manifest
        .cases
        .first()
        .map(|case| case.b_local_fingerprint.as_str())
        .ok_or_else(|| invalid_data("fixture manifest contains no cases"))?;
    let canonical_b_baked_fingerprint = manifest
        .cases
        .first()
        .map(|case| case.b_baked_fingerprint.as_str())
        .expect("nonempty checked above");
    if manifest.cases.iter().any(|case| {
        case.b_local_fingerprint != canonical_b_fingerprint
            || case.b_baked_fingerprint != canonical_b_baked_fingerprint
    }) {
        return Err(invalid_data(
            "fixture manifest does not keep the required fixed 160x96 cutter across scales",
        )
        .into());
    }
    for case in &manifest.cases {
        if sanitize_component(&case.scale) != case.scale || case.scale.is_empty() {
            return Err(invalid_data(format!(
                "fixture scale '{}' is not a safe path component",
                case.scale
            ))
            .into());
        }
    }

    let runner_id = cli.runner_id.clone().unwrap_or_else(|| {
        runner
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into()
    });
    let runner_work_dir = cli.work_dir.join(sanitize_component(&runner_id));
    fs::create_dir_all(&runner_work_dir)?;

    let selected_cases: Vec<_> = manifest
        .cases
        .iter()
        .filter(|case| cli.scale == "all" || case.scale == cli.scale)
        .cloned()
        .collect();
    if selected_cases.is_empty() {
        return Err(invalid_data(format!(
            "scale '{}' is not present in {}",
            cli.scale,
            fixture_dir.join("fixtures.json").display()
        ))
        .into());
    }

    let volume_reference = cli
        .reference_report
        .as_deref()
        .map(|path| {
            load_volume_reference(
                path,
                cli.workload,
                cli.iterations,
                manifest.cutter_translation,
                &selected_cases,
            )
        })
        .transpose()?;

    let mut cases = Vec::with_capacity(selected_cases.len());
    let mut failed = false;
    let mut publication_eligible = binary_source_state.ends_with("-clean");
    for case in selected_cases {
        eprintln!(
            "running {} / {}: {} warm-up + {} resident operations",
            runner_id, case.scale, cli.warmup, cli.iterations
        );
        let result = run_case(
            &runner,
            &cli.runner_args,
            &runner_id,
            &fixture_dir,
            &runner_work_dir,
            &case,
            cli.workload,
            Vec3::from_array(manifest.cutter_translation),
            volume_reference
                .as_ref()
                .and_then(|reference| reference.cases.get(&case.scale)),
            cli.volume_relative_tolerance,
            cli.warmup,
            cli.iterations,
        );
        match result {
            Ok(case) => {
                publication_eligible &= case.publication_eligible;
                cases.push(CompetitorCaseReport::Success(Box::new(case)));
            }
            Err(error) if cli.record_failures => {
                failed = true;
                publication_eligible = false;
                let case_dir = runner_work_dir.join(&case.scale);
                cases.push(CompetitorCaseReport::Failure(Box::new(capture_failure(
                    &case,
                    &case_dir,
                    error.to_string(),
                ))));
            }
            Err(error) => return Err(error),
        }
    }

    let phase_denominator = cli
        .iterations
        .checked_add(1)
        .ok_or_else(|| invalid_data("moving-pose phase denominator overflowed usize"))?;
    let report = CompetitorReport {
        schema: 5,
        protocol: "open-boolean-benchmark-v1",
        workload: cli.workload.report_name(),
        pose_schedule: (cli.workload == Workload::MovingPoses).then(|| PoseScheduleReport {
            generator: "boolcompute_bench::workload::resident_translation",
            fixture_rhs_pose: "vertices-baked-at-manifest-cutter-translation",
            request_transform: "rhs_translation_delta-lazy-relative-to-loaded-rhs",
            measured_pose_indices: format!("1..={}", cli.iterations),
            phase_denominator,
            exact_result_cache_lane: false,
        }),
        volume_reference: volume_reference
            .as_ref()
            .map(|reference| reference.provenance.clone()),
        volume_relative_tolerance: cli.volume_relative_tolerance,
        publication_eligible,
        publication_requirement: "all rows require a clean matching harness binary/source state, closed outward output, result-cache-miss certification, and matched BoolCompute Surface volumes; moving rows additionally require every measured pose to pass those gates against the same schedule",
        generated_unix_seconds: SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs(),
        boolcompute_git_commit: command_output("git", &["rev-parse", "HEAD"]),
        boolcompute_binary_source_state: binary_source_state,
        harness_binary_path: harness_binary.display().to_string(),
        harness_binary_sha256,
        os: os_description(),
        architecture: env::consts::ARCH.to_owned(),
        runner_id,
        runner_path: runner.display().to_string(),
        runner_binary_sha256,
        runner_build_info_sha256,
        runner_args: cli.runner_args,
        quality_class: cli.quality_class,
        runner_build_info,
        fixture_manifest_sha256,
        fixture_schema: manifest.schema,
        fixture_generator: manifest.generator,
        fixture_operation: manifest.operation,
        cutter_translation: manifest.cutter_translation,
        warmup: cli.warmup,
        iterations: cli.iterations,
        cases,
    };
    let encoded = format!("{}\n", serde_json::to_string_pretty(&report)?);
    if let Some(output) = cli.output {
        if let Some(parent) = output.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&output, encoded)?;
        eprintln!("wrote {}", output.display());
    } else {
        print!("{encoded}");
    }
    if failed {
        return Err(invalid_data(
            "one or more competitor cases failed; structured evidence was recorded",
        )
        .into());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_case(
    runner: &Path,
    runner_args: &[String],
    runner_id: &str,
    fixture_dir: &Path,
    work_dir: &Path,
    case: &FixtureCase,
    workload: Workload,
    base_translation: Vec3,
    volume_reference: Option<&VolumeReferenceCase>,
    volume_relative_tolerance: f64,
    warmup: usize,
    iterations: usize,
) -> AnyResult<CompetitorCase> {
    let case_dir = work_dir.join(&case.scale);
    fs::create_dir_all(&case_dir)?;
    remove_if_present(&case_dir.join("timing-result.json"))?;
    remove_if_present(&case_dir.join("validation-result.json"))?;
    let canonical_a = fixture_dir.join(&case.a).canonicalize()?;
    let canonical_b = fixture_dir.join(&case.b).canonicalize()?;
    if !canonical_a.starts_with(fixture_dir) || !canonical_b.starts_with(fixture_dir) {
        return Err(invalid_data("fixture operand path escapes the fixture directory").into());
    }
    let a = runner_compatible_path(&canonical_a);
    let b = runner_compatible_path(&canonical_b);
    let input_verification = verify_fixture_inputs(&a, &b, case)?;

    let timing_id = format!("boolcompute-{runner_id}-{}-timing", case.scale);
    let timing_case_id = format!("{}-timing", case.scale);
    let mut timing_ops = load_operations(&a, &b);
    let timing_pose_indices = timing_pose_indices(workload, warmup, iterations)?;
    timing_ops.extend(
        timing_pose_indices
            .iter()
            .enumerate()
            .map(|(index, &pose_index)| {
                boolean_operation(
                    &format!("resident_difference_{index:04}_pose_{pose_index:04}"),
                    requested_translation_delta(workload, base_translation, pose_index, iterations),
                )
            }),
    );
    let timing_semantics = request_semantics(workload, iterations, "timing");
    let timing_request = request(
        &timing_id,
        &timing_case_id,
        &case.bounding_box,
        timing_ops,
        None,
        &timing_semantics,
    );
    let timing = invoke_runner(
        runner,
        runner_args,
        &case_dir.join("timing-request.json"),
        &case_dir.join("timing-result.json"),
        &timing_request,
    )?;
    let timing_run = only_successful_run(&timing, &timing_id, &timing_case_id)?;
    verify_request_semantics(runner_id, timing_run, &timing_semantics)?;
    let expected_op_count = timing_pose_indices
        .len()
        .checked_add(2)
        .ok_or_else(|| invalid_data("runner operation count overflowed usize"))?;
    if timing_run.ops.len() != expected_op_count {
        return Err(invalid_data(format!(
            "runner returned {} operations; expected {}",
            timing_run.ops.len(),
            expected_op_count
        ))
        .into());
    }

    let one_time_io_ms = sum_metric(&timing_run.ops[..2], "io_ms", |op| op.io_ms)?;
    let one_time_import_ms = sum_metric(&timing_run.ops[..2], "import_ms", |op| op.import_ms)?;
    let one_time_preprocessing_ms = sum_metric(&timing_run.ops[..2], "preprocessing_ms", |op| {
        op.preprocessing_ms
    })?;
    let boolean_ops = &timing_run.ops[2..];
    verify_transforms(
        runner_id,
        boolean_ops,
        workload,
        base_translation,
        &timing_pose_indices,
        iterations,
    )?;
    let cold_operation_ms = required_metric(&boolean_ops[0], "operation_ms")?;
    let cold_mesh_visible_ms = cold_operation_ms + required_metric(&boolean_ops[0], "export_ms")?;
    let resident = &boolean_ops[warmup..];
    let resident_pose_indices = &timing_pose_indices[warmup..];
    let moving_geometry = match workload {
        Workload::FixedPair => None,
        Workload::MovingPoses => Some(validate_moving_geometry(
            runner_id,
            resident,
            resident_pose_indices,
            input_verification.a_absolute_volume,
            volume_reference.map(|reference| reference.absolute_volumes.as_slice()),
            volume_relative_tolerance,
        )?),
    };
    let core_samples: Vec<_> = resident
        .iter()
        .map(|op| required_metric(op, "operation_ms"))
        .collect::<AnyResult<_>>()?;
    let visible_samples: Vec<_> = resident
        .iter()
        .map(|op| Ok(required_metric(op, "operation_ms")? + required_metric(op, "export_ms")?))
        .collect::<AnyResult<_>>()?;
    let resident_core = summarize(core_samples);
    let resident_mesh_visible = summarize(visible_samples);

    let validation_dir = case_dir.join("validated-output");
    fs::create_dir_all(&validation_dir)?;
    let validation_id = format!("boolcompute-{runner_id}-{}-validation", case.scale);
    let validation_case_id = format!("{}-validation", case.scale);
    let validated_pose_index = match workload {
        Workload::FixedPair => 0,
        Workload::MovingPoses => iterations,
    };
    let validated_delta =
        requested_translation_delta(workload, base_translation, validated_pose_index, iterations);
    let mut validation_ops = load_operations(&a, &b);
    validation_ops.push(boolean_operation("validated_difference", validated_delta));
    let validation_semantics = request_semantics(workload, iterations, "validation");
    let validation_request = request(
        &validation_id,
        &validation_case_id,
        &case.bounding_box,
        validation_ops,
        Some(&validation_dir),
        &validation_semantics,
    );
    let validation_result = invoke_runner(
        runner,
        runner_args,
        &case_dir.join("validation-request.json"),
        &case_dir.join("validation-result.json"),
        &validation_request,
    )?;
    let validation_run =
        only_successful_run(&validation_result, &validation_id, &validation_case_id)?;
    verify_request_semantics(runner_id, validation_run, &validation_semantics)?;
    let validation_boolean_ops = validation_run
        .ops
        .get(2..)
        .ok_or_else(|| invalid_data("validation runner returned fewer than two load operations"))?;
    if validation_boolean_ops.len() != 1 {
        return Err(invalid_data(format!(
            "validation runner returned {} Boolean operations; expected exactly one",
            validation_boolean_ops.len()
        ))
        .into());
    }
    verify_transforms(
        runner_id,
        validation_boolean_ops,
        workload,
        base_translation,
        &[validated_pose_index],
        iterations,
    )?;
    let output_file = validation_run
        .ops
        .get(2)
        .and_then(|op| op.file.as_deref())
        .ok_or_else(|| invalid_data("validation result omitted op 2 output file"))?;
    let output_path = PathBuf::from(output_file).canonicalize()?;
    let canonical_validation_dir = validation_dir.canonicalize()?;
    if !output_path.starts_with(&canonical_validation_dir) {
        return Err(invalid_data(format!(
            "validation output {} escapes requested directory {}",
            output_path.display(),
            canonical_validation_dir.display()
        ))
        .into());
    }
    let validation = validate_output(&output_path)?;
    if !validation.output_closed_manifold
        || !validation.output_signed_volume.is_finite()
        || validation.output_signed_volume <= 0.0
    {
        return Err(invalid_data(format!(
            "{} {} output failed closed-manifold validation: {} boundary, {} non-manifold, {} orientation conflicts",
            runner_id,
            case.scale,
            validation.output_boundary_edges,
            validation.output_non_manifold_edges,
            validation.output_orientation_conflicts
        ))
        .into());
    }
    if workload == Workload::MovingPoses {
        crosscheck_final_geometry(
            runner_id,
            resident.last().and_then(|op| op.untimed_geometry.as_ref()),
            &validation,
        )?;
    }
    let reference_absolute_volume = volume_reference.map(|reference| match workload {
        Workload::FixedPair => reference.fixed_absolute_volume,
        Workload::MovingPoses => *reference
            .absolute_volumes
            .last()
            .expect("moving reference length was validated"),
    });
    let reference_relative_volume_error = reference_absolute_volume
        .map(|reference| {
            validate_volume_match(
                runner_id,
                &case.scale,
                validation.output_volume,
                reference,
                volume_relative_tolerance,
            )
        })
        .transpose()?;
    let volume_reference_validated = reference_absolute_volume.is_some();
    let case_publication_eligible = volume_reference_validated
        && moving_geometry
            .as_ref()
            .is_none_or(|summary| summary.publication_eligible);

    let setup_ms = one_time_import_ms + one_time_preprocessing_ms;
    let projected_1000_tick_core_total_ms = setup_ms + resident_core.median_ms * 1_000.0;
    let projected_1000_tick_mesh_visible_total_ms =
        setup_ms + resident_mesh_visible.median_ms * 1_000.0;
    Ok(CompetitorCase {
        status: "success",
        publication_eligible: case_publication_eligible,
        volume_reference_validated,
        reference_absolute_volume,
        reference_relative_volume_error,
        scale: case.scale.clone(),
        input_vertices: case.input_vertices,
        input_triangles: case.input_triangles,
        a_fingerprint: case.a_fingerprint.clone(),
        b_local_fingerprint: case.b_local_fingerprint.clone(),
        b_baked_fingerprint: case.b_baked_fingerprint.clone(),
        verified_a_fingerprint: input_verification.a_fingerprint,
        verified_b_baked_fingerprint: input_verification.b_baked_fingerprint,
        one_time_io_ms,
        one_time_import_ms,
        one_time_preprocessing_ms,
        cold_operation_ms,
        cold_mesh_visible_ms,
        cold_pose_index: timing_pose_indices[0],
        projected_1000_tick_core_total_ms,
        projected_1000_tick_mesh_visible_total_ms,
        amortized_1000_tick_core_ms_per_tick: projected_1000_tick_core_total_ms / 1_000.0,
        amortized_1000_tick_mesh_visible_ms_per_tick: projected_1000_tick_mesh_visible_total_ms
            / 1_000.0,
        resident_core,
        resident_mesh_visible,
        validation,
        validated_pose_index,
        validated_cutter_translation: resident_translation(
            base_translation,
            validated_pose_index,
            iterations,
        )
        .to_array(),
        validated_rhs_translation_delta: validated_delta.unwrap_or(Vec3::ZERO).to_array(),
        moving_geometry,
    })
}

fn validate_output(output_path: &Path) -> AnyResult<ValidationReport> {
    let output_mesh = load_obj(output_path)?;
    let topology = output_mesh.topology()?;
    Ok(ValidationReport {
        output_file: output_path.display().to_string(),
        output_fingerprint_algorithm: "xxh3-128-f64-indexed",
        output_fingerprint: format!("{:032x}", output_mesh.fingerprint()),
        output_vertices: output_mesh.vertices.len(),
        output_triangles: output_mesh.triangles.len(),
        output_volume: topology.signed_volume.abs(),
        output_signed_volume: topology.signed_volume,
        output_closed_manifold: topology.is_closed_manifold(),
        output_boundary_edges: topology.boundary_edges,
        output_non_manifold_edges: topology.non_manifold_edges,
        output_orientation_conflicts: topology.orientation_conflicts,
        output_degenerate_triangles: topology.degenerate_triangles,
    })
}

fn crosscheck_final_geometry(
    runner_id: &str,
    metrics: Option<&RunnerGeometryMetrics>,
    validation: &ValidationReport,
) -> AnyResult<()> {
    let metrics = metrics.ok_or_else(|| {
        invalid_data(format!(
            "{runner_id} final measured pose omitted untimed_geometry"
        ))
    })?;
    let volume_error = (metrics.signed_volume - validation.output_signed_volume).abs();
    let volume_tolerance = validation.output_volume.max(1.0) * 1.0e-8;
    if metrics.vertices != validation.output_vertices as u64
        || metrics.triangles != validation.output_triangles as u64
        || metrics.boundary_edges != validation.output_boundary_edges as u64
        || metrics.non_manifold_edges != validation.output_non_manifold_edges as u64
        || metrics.orientation_conflicts != validation.output_orientation_conflicts as u64
        || metrics.degenerate_triangles != validation.output_degenerate_triangles as u64
        || volume_error > volume_tolerance
    {
        return Err(invalid_data(format!(
            "{runner_id} final measured untimed_geometry does not match separately exported validation OBJ"
        ))
        .into());
    }
    Ok(())
}

fn validate_volume_match(
    runner_id: &str,
    label: &str,
    observed: f64,
    reference: f64,
    relative_tolerance: f64,
) -> AnyResult<f64> {
    let absolute_error = (observed - reference).abs();
    let relative_error = absolute_error / reference.max(1.0e-15);
    let allowed_error = (reference * relative_tolerance).max(1.0e-9);
    if !observed.is_finite() || absolute_error > allowed_error {
        return Err(invalid_data(format!(
            "{runner_id} {label} volume {observed} differs from reference {reference} by {:.6}% (allowed {:.6}%)",
            relative_error * 100.0,
            relative_tolerance * 100.0
        ))
        .into());
    }
    Ok(relative_error)
}

fn validate_fixture_manifest_geometry(manifest: &FixtureManifest) -> AnyResult<()> {
    if manifest
        .cutter_translation
        .iter()
        .any(|component| !component.is_finite())
    {
        return Err(invalid_data("fixture cutter_translation must be finite").into());
    }
    for case in &manifest.cases {
        for axis in 0..3 {
            let minimum = case.bounding_box.min[axis];
            let maximum = case.bounding_box.max[axis];
            if !minimum.is_finite() || !maximum.is_finite() || minimum > maximum {
                return Err(invalid_data(format!(
                    "fixture case {} has invalid bounding-box axis {axis}: {minimum}..{maximum}",
                    case.scale
                ))
                .into());
            }
        }
    }
    Ok(())
}

fn verify_fixture_inputs(
    a_path: &Path,
    b_path: &Path,
    case: &FixtureCase,
) -> AnyResult<FixtureInputVerification> {
    let a = load_obj(a_path)?;
    let b = load_obj(b_path)?;
    if a.vertices.len().checked_add(b.vertices.len()) != Some(case.input_vertices)
        || a.triangles.len().checked_add(b.triangles.len()) != Some(case.input_triangles)
    {
        return Err(invalid_data(format!(
            "{} fixture OBJ counts do not match manifest: actual {} vertices/{} triangles, manifest {} vertices/{} triangles",
            case.scale,
            a.vertices.len() + b.vertices.len(),
            a.triangles.len() + b.triangles.len(),
            case.input_vertices,
            case.input_triangles
        ))
        .into());
    }
    if b.vertices.len() != FIXED_CUTTER_VERTICES || b.triangles.len() != FIXED_CUTTER_TRIANGLES {
        return Err(invalid_data(format!(
            "{} fixture B is not the required fixed 160x96 cutter: {} vertices/{} triangles",
            case.scale,
            b.vertices.len(),
            b.triangles.len()
        ))
        .into());
    }
    let a_topology = a.topology()?;
    let b_topology = b.topology()?;
    if !a_topology.is_closed_manifold()
        || !b_topology.is_closed_manifold()
        || !a_topology.signed_volume.is_finite()
        || !b_topology.signed_volume.is_finite()
        || a_topology.signed_volume <= 0.0
        || b_topology.signed_volume <= 0.0
    {
        return Err(invalid_data(format!(
            "{} fixture inputs are not finite, closed, consistently outward-oriented meshes",
            case.scale
        ))
        .into());
    }

    let a_fingerprint = boolcompute_fingerprint(&a)?;
    let b_baked_fingerprint = boolcompute_fingerprint(&b)?;
    if a_fingerprint != case.a_fingerprint || b_baked_fingerprint != case.b_baked_fingerprint {
        return Err(invalid_data(format!(
            "{} fixture OBJ fingerprints do not match manifest: A actual {} expected {}, B-baked actual {} expected {}",
            case.scale,
            a_fingerprint,
            case.a_fingerprint,
            b_baked_fingerprint,
            case.b_baked_fingerprint
        ))
        .into());
    }
    Ok(FixtureInputVerification {
        a_fingerprint,
        b_baked_fingerprint,
        a_absolute_volume: a_topology.signed_volume,
    })
}

fn boolcompute_fingerprint(mesh: &ValidatedMesh) -> AnyResult<String> {
    let vertices = mesh
        .vertices
        .iter()
        .map(|vertex| Vec3::new(vertex[0] as f32, vertex[1] as f32, vertex[2] as f32).to_array())
        .collect();
    let mesh = Mesh::new(vertices, mesh.triangles.clone())?;
    Ok(mesh.fingerprint().to_string())
}

fn load_volume_reference(
    path: &Path,
    workload: Workload,
    iterations: usize,
    cutter_translation: [f32; 3],
    selected_cases: &[FixtureCase],
) -> AnyResult<VolumeReferenceReport> {
    let canonical_path = path.canonicalize()?;
    let report_bytes = read_file_limited(&canonical_path, 512 * 1024 * 1024, "reference report")?;
    let report_sha256 = sha256_bytes(&report_bytes);
    let value: Value = serde_json::from_slice(&report_bytes)?;
    let report_iterations = json_usize(&value, "iterations")?;
    let moving_pose_count = json_usize(&value, "moving_pose_count")?;
    if report_iterations == 0
        || moving_pose_count != report_iterations
        || (workload == Workload::MovingPoses && report_iterations != iterations)
        || value.get("moving_poses").and_then(Value::as_bool) != Some(true)
        || value.get("algorithm").and_then(Value::as_str) != Some("surface")
    {
        return Err(invalid_data(format!(
            "reference report must be a nonempty Surface moving-pose run{}",
            if workload == Workload::MovingPoses {
                format!(" with exactly {iterations} samples")
            } else {
                String::new()
            }
        ))
        .into());
    }
    let git_commit = value
        .get("git_commit")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty() && *value != "unknown")
        .ok_or_else(|| invalid_data("reference report omitted git_commit"))?
        .to_owned();
    let current_commit = command_output("git", &["rev-parse", "HEAD"]);
    if git_commit != current_commit {
        return Err(invalid_data(format!(
            "reference report commit {git_commit} does not match current commit {current_commit}"
        ))
        .into());
    }
    let binary_source_state = value
        .get("binary_source_state")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid_data("reference report omitted binary_source_state"))?
        .to_owned();
    let required_source_state = format!("{current_commit}-clean");
    if repository_source_state() != required_source_state
        || env!("CRATER_BINARY_SOURCE_STATE") != required_source_state
        || binary_source_state != required_source_state
    {
        return Err(invalid_data(format!(
            "publication reference must be generated from the current clean commit and consumed by a matching rebuilt OBB binary; required {required_source_state}, report {binary_source_state}, binary {}, checkout {}",
            env!("CRATER_BINARY_SOURCE_STATE"),
            repository_source_state()
        ))
        .into());
    }
    let reference_cases = value
        .get("cases")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid_data("reference report omitted cases"))?;
    let mut cases = HashMap::new();
    for selected in selected_cases {
        let reference = reference_cases
            .iter()
            .find(|case| case.get("scale").and_then(Value::as_str) == Some(&selected.scale))
            .ok_or_else(|| {
                invalid_data(format!(
                    "reference report omitted selected case {}",
                    selected.scale
                ))
            })?;
        if reference.get("operation").and_then(Value::as_str) != Some("difference") {
            return Err(invalid_data(format!(
                "reference case {} is not a difference workload",
                selected.scale
            ))
            .into());
        }
        validate_reference_case_context(reference, &selected.scale, cutter_translation)?;
        let a_fingerprint = reference
            .pointer("/input_a/fingerprint")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid_data("reference case omitted input_a fingerprint"))?;
        let b_fingerprint = reference
            .pointer("/input_b/fingerprint")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid_data("reference case omitted input_b fingerprint"))?;
        if a_fingerprint != selected.a_fingerprint || b_fingerprint != selected.b_local_fingerprint
        {
            return Err(invalid_data(format!(
                "reference case {} fixture fingerprints do not match the OBB manifest",
                selected.scale
            ))
            .into());
        }
        let fixed_absolute_volume = validated_reference_sample(
            reference
                .get("cold")
                .ok_or_else(|| invalid_data("reference case omitted cold sample"))?,
            &format!("{} cold", selected.scale),
        )?;
        let mut absolute_volumes = Vec::new();
        if workload == Workload::MovingPoses {
            let samples = reference
                .pointer("/warm/samples")
                .and_then(Value::as_array)
                .filter(|samples| samples.len() == iterations)
                .ok_or_else(|| {
                    invalid_data(format!(
                        "reference case {} must contain exactly {iterations} warm samples",
                        selected.scale
                    ))
                })?;
            absolute_volumes
                .try_reserve(samples.len())
                .map_err(|error| {
                    invalid_data(format!("cannot allocate reference volume series: {error}"))
                })?;
            for (sample_index, sample) in samples.iter().enumerate() {
                absolute_volumes.push(validated_reference_sample(
                    sample,
                    &format!("{} moving pose {}", selected.scale, sample_index + 1),
                )?);
            }
        }
        cases.insert(
            selected.scale.clone(),
            VolumeReferenceCase {
                fixed_absolute_volume,
                absolute_volumes,
            },
        );
    }
    Ok(VolumeReferenceReport {
        provenance: VolumeReferenceProvenance {
            path: canonical_path.display().to_string(),
            report_sha256,
            git_commit,
            binary_source_state,
            backend: "cpu",
            iterations: report_iterations,
            workload: "boolcompute-surface-moving-reference-with-cold-base",
        },
        cases,
    })
}

fn validate_reference_case_context(
    reference: &Value,
    scale: &str,
    cutter_translation: [f32; 3],
) -> AnyResult<()> {
    if reference.get("backend_requested").and_then(Value::as_str) != Some("cpu")
        || reference.get("backend_selected").and_then(Value::as_str) != Some("cpu")
    {
        return Err(invalid_data(format!(
            "reference case {scale} must be generated with the explicit CPU backend"
        ))
        .into());
    }
    let recorded = reference
        .get("cutter_translation")
        .and_then(Value::as_array)
        .filter(|values| values.len() == 3)
        .ok_or_else(|| {
            invalid_data(format!(
                "reference case {scale} omitted its three-component cutter_translation"
            ))
        })?;
    for (axis, (&expected, observed)) in cutter_translation.iter().zip(recorded).enumerate() {
        let observed = observed
            .as_f64()
            .filter(|value| value.is_finite())
            .ok_or_else(|| {
                invalid_data(format!(
                    "reference case {scale} cutter_translation axis {axis} is not finite"
                ))
            })? as f32;
        if observed.to_bits() != expected.to_bits() {
            return Err(invalid_data(format!(
                "reference case {scale} cutter_translation does not match the fixture manifest"
            ))
            .into());
        }
    }
    Ok(())
}

fn validated_reference_sample(sample: &Value, label: &str) -> AnyResult<f64> {
    let volume = sample
        .get("output_volume")
        .and_then(Value::as_f64)
        .filter(|volume| volume.is_finite() && *volume > 0.0)
        .ok_or_else(|| invalid_data(format!("reference sample {label} has invalid volume")))?;
    if sample
        .get("output_closed_manifold")
        .and_then(Value::as_bool)
        != Some(true)
        || json_u64(sample, "output_boundary_edges")? != 0
        || json_u64(sample, "output_non_manifold_edges")? != 0
        || json_u64(sample, "output_orientation_conflicts")? != 0
        || json_u64(sample, "output_degenerate_triangles")? != 0
    {
        return Err(
            invalid_data(format!("reference sample {label} is topologically invalid")).into(),
        );
    }
    Ok(volume)
}

fn json_u64(value: &Value, field: &str) -> AnyResult<u64> {
    value
        .get(field)
        .and_then(Value::as_u64)
        .ok_or_else(|| invalid_data(format!("JSON field {field} must be a nonnegative integer")))
        .map_err(Into::into)
}

fn json_usize(value: &Value, field: &str) -> AnyResult<usize> {
    usize::try_from(json_u64(value, field)?)
        .map_err(|_| invalid_data(format!("JSON field {field} exceeds usize")).into())
}

fn capture_failure(case: &FixtureCase, case_dir: &Path, error: String) -> CompetitorFailure {
    let timing_protocol_result = read_json(&case_dir.join("timing-result.json"));
    let validation_protocol_result = read_json(&case_dir.join("validation-result.json"));
    let validation_root = case_dir.join("validated-output").canonicalize().ok();
    let validation = validation_protocol_result
        .as_ref()
        .and_then(validation_output_path)
        .and_then(|path| path.canonicalize().ok())
        .filter(|path| {
            validation_root
                .as_ref()
                .is_some_and(|root| path.starts_with(root))
        })
        .and_then(|path| validate_output(&path).ok());
    CompetitorFailure {
        status: "failed",
        scale: case.scale.clone(),
        input_vertices: case.input_vertices,
        input_triangles: case.input_triangles,
        a_fingerprint: case.a_fingerprint.clone(),
        b_local_fingerprint: case.b_local_fingerprint.clone(),
        b_baked_fingerprint: case.b_baked_fingerprint.clone(),
        failure_stage: if validation_protocol_result.is_some() {
            "validation"
        } else {
            "timing"
        },
        error,
        timing_protocol_result,
        validation_protocol_result,
        validation,
    }
}

fn read_json(path: &Path) -> Option<Value> {
    serde_json::from_slice(&read_file_limited(path, 256 * 1024 * 1024, "runner JSON").ok()?).ok()
}

fn validation_output_path(result: &Value) -> Option<PathBuf> {
    result
        .get("runs")?
        .as_array()?
        .first()?
        .get("ops")?
        .as_array()?
        .iter()
        .rev()
        .find_map(|op| op.get("file")?.as_str())
        .map(PathBuf::from)
}

fn remove_if_present(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

fn runner_compatible_path(path: &Path) -> PathBuf {
    if let Ok(current_dir) = env::current_dir().and_then(|path| path.canonicalize())
        && let Ok(relative) = path.strip_prefix(current_dir)
    {
        // Prefer an ASCII relative fixture path when possible. Some Windows competitor adapters
        // still use narrow-character std::ifstream and cannot open a Unicode absolute workspace.
        return relative.to_owned();
    }
    #[cfg(target_os = "windows")]
    {
        // std::fs::canonicalize returns a verbatim `\\?\` path on Windows. Several vendor OBJ
        // loaders use std::ifstream/fopen implementations that reject that otherwise-valid form.
        let path = path.as_os_str().to_string_lossy();
        if let Some(rest) = path.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{rest}"));
        }
        if let Some(rest) = path.strip_prefix(r"\\?\") {
            return PathBuf::from(rest);
        }
    }
    path.to_owned()
}

fn load_operations(a: &Path, b: &Path) -> Vec<Value> {
    vec![
        json!({"op": "load-mesh", "path": a, "name": "operand-a.obj"}),
        json!({"op": "load-mesh", "path": b, "name": "operand-b.obj"}),
    ]
}

fn timing_pose_indices(
    workload: Workload,
    warmup: usize,
    iterations: usize,
) -> AnyResult<Vec<usize>> {
    let operation_count = warmup
        .checked_add(iterations)
        .filter(|&count| count <= MAX_REQUESTED_BOOLEAN_OPERATIONS)
        .ok_or_else(|| {
            invalid_data(format!(
                "warmup + iterations must not exceed {MAX_REQUESTED_BOOLEAN_OPERATIONS}"
            ))
        })?;
    Ok(match workload {
        Workload::FixedPair => vec![0; operation_count],
        Workload::MovingPoses => (0..operation_count)
            .map(|op_index| {
                if op_index >= warmup {
                    op_index - warmup + 1
                } else {
                    // Never seed a measured pose into a final-output cache during warmup.
                    0
                }
            })
            .collect(),
    })
}

fn requested_translation_delta(
    workload: Workload,
    base: Vec3,
    pose_index: usize,
    pose_count: usize,
) -> Option<Vec3> {
    (workload == Workload::MovingPoses)
        .then(|| resident_translation_delta(base, pose_index, pose_count))
}

fn boolean_operation(name: &str, rhs_translation_delta: Option<Vec3>) -> Value {
    let mut op = json!({
        "op": "boolean-difference",
        "args": [0, 1],
        "name": name,
    });
    if let Some(delta) = rhs_translation_delta {
        op["rhs_translation_delta"] = json!(delta.to_array());
    }
    op
}

fn verify_transforms(
    runner_id: &str,
    ops: &[RunnerOp],
    workload: Workload,
    base: Vec3,
    pose_indices: &[usize],
    pose_count: usize,
) -> AnyResult<()> {
    if workload == Workload::FixedPair {
        if let Some((op_index, _)) = ops
            .iter()
            .enumerate()
            .find(|(_, op)| op.result_cache_hit != Some(false))
        {
            return Err(invalid_data(format!(
                "{runner_id} fixed-pair operation {op_index} did not certify result_cache_hit=false"
            ))
            .into());
        }
        if ops.iter().any(|op| {
            op.rhs_translation_delta.is_some()
                || op.transformation_mode.is_some()
                || op.input_vertex_rewrite.is_some()
                || op.tree_rebuild.is_some()
        }) {
            return Err(invalid_data(format!(
                "{runner_id} returned transform metadata for an untransformed fixed-pair request"
            ))
            .into());
        }
        return Ok(());
    }
    if ops.len() != pose_indices.len() {
        return Err(invalid_data(format!(
            "{runner_id} returned {} transformed operations; expected {}",
            ops.len(),
            pose_indices.len()
        ))
        .into());
    }
    for (op_index, (op, &pose_index)) in ops.iter().zip(pose_indices).enumerate() {
        let expected = resident_translation_delta(base, pose_index, pose_count).to_array();
        let echoed = op.rhs_translation_delta.ok_or_else(|| {
            invalid_data(format!(
                "{runner_id} operation {op_index} did not echo rhs_translation_delta; refusing to label it moving-pose"
            ))
        })?;
        for axis in 0..3 {
            if !echoed[axis].is_finite()
                || (echoed[axis] - f64::from(expected[axis])).abs() > 1.0e-7
            {
                return Err(invalid_data(format!(
                    "{runner_id} operation {op_index} echoed transform {echoed:?}; expected {expected:?} for pose {pose_index}"
                ))
                .into());
            }
        }
        if op.transformation_mode.as_deref().is_none_or(str::is_empty) {
            return Err(invalid_data(format!(
                "{runner_id} operation {op_index} omitted transformation_mode"
            ))
            .into());
        }
        if op.input_vertex_rewrite != Some(false) {
            return Err(invalid_data(format!(
                "{runner_id} operation {op_index} did not certify input_vertex_rewrite=false"
            ))
            .into());
        }
        if op.tree_rebuild != Some(false) {
            return Err(invalid_data(format!(
                "{runner_id} operation {op_index} did not certify tree_rebuild=false"
            ))
            .into());
        }
        if op.result_cache_hit != Some(false) {
            return Err(invalid_data(format!(
                "{runner_id} operation {op_index} did not certify result_cache_hit=false"
            ))
            .into());
        }
    }
    Ok(())
}

fn validate_moving_geometry(
    runner_id: &str,
    ops: &[RunnerOp],
    pose_indices: &[usize],
    input_a_absolute_volume: f64,
    reference_volumes: Option<&[f64]>,
    volume_relative_tolerance: f64,
) -> AnyResult<MovingGeometrySummary> {
    if ops.len() != pose_indices.len() || ops.is_empty() {
        return Err(invalid_data(format!(
            "{runner_id} returned {} moving geometry samples for {} measured poses",
            ops.len(),
            pose_indices.len()
        ))
        .into());
    }
    if let Some(reference_volumes) = reference_volumes
        && reference_volumes.len() != ops.len()
    {
        return Err(invalid_data(format!(
            "{runner_id} received {} reference volumes for {} measured poses",
            reference_volumes.len(),
            ops.len()
        ))
        .into());
    }

    let mut digest = Xxh3::new();
    let mut min_vertices = u64::MAX;
    let mut max_vertices = 0;
    let mut min_triangles = u64::MAX;
    let mut max_triangles = 0;
    let mut min_signed_volume = f64::INFINITY;
    let mut max_signed_volume = f64::NEG_INFINITY;
    let mut min_absolute_volume = f64::INFINITY;
    let mut max_absolute_volume = f64::NEG_INFINITY;
    let mut total_validation_ms = 0.0;
    let mut absolute_volume_errors = Vec::with_capacity(ops.len());
    let mut relative_volume_errors = Vec::with_capacity(ops.len());
    let positive_volume_floor = (input_a_absolute_volume * 1.0e-12).max(1.0e-15);
    let maximum_plausible_volume = input_a_absolute_volume * 1.000_001;

    for (op_index, (op, &pose_index)) in ops.iter().zip(pose_indices).enumerate() {
        let metrics = op.untimed_geometry.as_ref().ok_or_else(|| {
            invalid_data(format!(
                "{runner_id} measured pose {pose_index} (operation {op_index}) omitted untimed_geometry"
            ))
        })?;
        if !metrics.signed_volume.is_finite()
            || !metrics.absolute_volume.is_finite()
            || metrics.absolute_volume < 0.0
            || !metrics.validation_ms.is_finite()
            || metrics.validation_ms < 0.0
        {
            return Err(invalid_data(format!(
                "{runner_id} measured pose {pose_index} reported non-finite or negative geometry metrics"
            ))
            .into());
        }
        if metrics.vertices == 0
            || metrics.triangles == 0
            || metrics.signed_volume <= positive_volume_floor
            || metrics.absolute_volume > maximum_plausible_volume
        {
            return Err(invalid_data(format!(
                "{runner_id} measured pose {pose_index} reported an empty, inward, or materially implausible difference volume: signed={}, absolute={}, input-A={input_a_absolute_volume}",
                metrics.signed_volume, metrics.absolute_volume
            ))
            .into());
        }
        let volume_error = (metrics.signed_volume.abs() - metrics.absolute_volume).abs();
        let volume_tolerance = metrics.absolute_volume.max(1.0) * 1.0e-8;
        if volume_error > volume_tolerance {
            return Err(invalid_data(format!(
                "{runner_id} measured pose {pose_index} reported inconsistent signed/absolute volumes: {} versus {}",
                metrics.signed_volume, metrics.absolute_volume
            ))
            .into());
        }
        if metrics.boundary_edges != 0
            || metrics.non_manifold_edges != 0
            || metrics.orientation_conflicts != 0
            || metrics.degenerate_triangles != 0
        {
            return Err(invalid_data(format!(
                "{runner_id} measured pose {pose_index} failed topology validation: {} boundary, {} non-manifold, {} orientation conflicts, {} degenerate triangles",
                metrics.boundary_edges,
                metrics.non_manifold_edges,
                metrics.orientation_conflicts,
                metrics.degenerate_triangles
            ))
            .into());
        }

        min_vertices = min_vertices.min(metrics.vertices);
        max_vertices = max_vertices.max(metrics.vertices);
        min_triangles = min_triangles.min(metrics.triangles);
        max_triangles = max_triangles.max(metrics.triangles);
        min_signed_volume = min_signed_volume.min(metrics.signed_volume);
        max_signed_volume = max_signed_volume.max(metrics.signed_volume);
        min_absolute_volume = min_absolute_volume.min(metrics.absolute_volume);
        max_absolute_volume = max_absolute_volume.max(metrics.absolute_volume);
        total_validation_ms += metrics.validation_ms;

        if let Some(reference) = reference_volumes.map(|volumes| volumes[op_index]) {
            let absolute_error = (metrics.absolute_volume - reference).abs();
            let relative_error = absolute_error / reference.max(1.0e-15);
            let allowed_error = (reference * volume_relative_tolerance).max(1.0e-9);
            if absolute_error > allowed_error {
                return Err(invalid_data(format!(
                    "{runner_id} measured pose {pose_index} volume {} differs from reference {} by {:.6}% (allowed {:.6}%)",
                    metrics.absolute_volume,
                    reference,
                    relative_error * 100.0,
                    volume_relative_tolerance * 100.0
                ))
                .into());
            }
            absolute_volume_errors.push(absolute_error);
            relative_volume_errors.push(relative_error);
        }

        digest.update(&(pose_index as u64).to_le_bytes());
        for count in [
            metrics.vertices,
            metrics.triangles,
            metrics.boundary_edges,
            metrics.non_manifold_edges,
            metrics.orientation_conflicts,
            metrics.degenerate_triangles,
        ] {
            digest.update(&count.to_le_bytes());
        }
        digest.update(&metrics.signed_volume.to_bits().to_le_bytes());
        digest.update(&metrics.absolute_volume.to_bits().to_le_bytes());
    }
    if !total_validation_ms.is_finite() {
        return Err(invalid_data(format!(
            "{runner_id} accumulated a non-finite moving validation duration"
        ))
        .into());
    }

    let max_absolute_volume_error = absolute_volume_errors.iter().copied().reduce(f64::max);
    let max_relative_volume_error = relative_volume_errors.iter().copied().reduce(f64::max);
    let p95_relative_volume_error =
        (!relative_volume_errors.is_empty()).then(|| percentile(&relative_volume_errors, 0.95));
    let volume_reference_validated = reference_volumes.is_some();
    Ok(MovingGeometrySummary {
        validated_samples: ops.len(),
        first_pose_index: pose_indices[0],
        last_pose_index: *pose_indices.last().expect("nonempty checked above"),
        min_vertices,
        max_vertices,
        min_triangles,
        max_triangles,
        min_signed_volume,
        max_signed_volume,
        min_absolute_volume,
        max_absolute_volume,
        total_validation_ms,
        metrics_digest_algorithm: "xxh3-128-pose-geometry-v1",
        metrics_digest: format!("{:032x}", digest.digest128()),
        volume_reference_validated,
        publication_eligible: volume_reference_validated,
        max_absolute_volume_error,
        max_relative_volume_error,
        p95_relative_volume_error,
    })
}

fn request(
    id: &str,
    case_id: &str,
    bounding_box: &FixtureBounds,
    operations: Vec<Value>,
    out_dir: Option<&Path>,
    request_semantics: &Value,
) -> Value {
    let mut run = json!({
        "case_id": case_id,
        "out_format": "obj",
        "bounding_box": bounding_box,
        "operations": operations,
        "request_semantics": request_semantics,
    });
    if let Some(out_dir) = out_dir {
        run["out_dir"] = json!(out_dir);
    }
    json!({
        "kind": "boolean-benchmark",
        "version": 1,
        "id": id,
        "system_snapshot": {
            "os": os_description(),
            "architecture": env::consts::ARCH
        },
        "runs": [run]
    })
}

fn request_semantics(workload: Workload, iterations: usize, purpose: &str) -> Value {
    json!({
        "workload": workload.report_name(),
        "purpose": purpose,
        "measured_pose_indices": match workload {
            Workload::FixedPair => "pose-0-repeated".to_owned(),
            Workload::MovingPoses => format!("1..={iterations}"),
        },
        "fixture_rhs_pose": "vertices-baked-at-manifest-cutter-translation",
        "rhs_transform": match workload {
            Workload::FixedPair => "none",
            Workload::MovingPoses => "rhs_translation_delta-relative-to-loaded-rhs",
        },
        "operation_ms": "transform-setup-plus-all-output-affecting-native-operation-work",
        "export_ms": "native-output-conversion-only",
        "untimed_geometry": "computed-after-operation-ms-and-export-ms",
        "result_cache_policy": "no-final-output-cache",
        "exact_result_cache_lane": false,
    })
}

fn verify_request_semantics(runner_id: &str, run: &RunnerRun, expected: &Value) -> AnyResult<()> {
    if run.request_semantics.as_ref() != Some(expected) {
        return Err(invalid_data(format!(
            "{runner_id} did not echo the exact request_semantics object"
        ))
        .into());
    }
    Ok(())
}

fn invoke_runner(
    runner: &Path,
    runner_args: &[String],
    request_path: &Path,
    result_path: &Path,
    request: &Value,
) -> AnyResult<RunnerEnvelope> {
    remove_if_present(result_path)?;
    fs::write(
        request_path,
        format!("{}\n", serde_json::to_string_pretty(request)?),
    )?;
    let status = Command::new(runner)
        .arg("--request")
        .arg(request_path)
        .arg("--result")
        .arg(result_path)
        .args(runner_args)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()?;
    let result_bytes = read_file_limited(result_path, 256 * 1024 * 1024, "runner result JSON").ok();
    if !status.success() {
        if let Some(result) = result_bytes
            .as_deref()
            .and_then(|body| serde_json::from_slice::<RunnerEnvelope>(body).ok())
        {
            return Err(invalid_data(format!(
                "{} exited with {}; {}",
                runner.display(),
                status,
                runner_failure_summary(&result)
            ))
            .into());
        }
        return Err(invalid_data(format!(
            "{} exited with {} without a bounded parseable result",
            runner.display(),
            status
        ))
        .into());
    }
    let result: RunnerEnvelope =
        serde_json::from_slice(result_bytes.as_deref().ok_or_else(|| {
            invalid_data(format!("runner did not write {}", result_path.display()))
        })?)?;
    Ok(result)
}

fn runner_failure_summary(result: &RunnerEnvelope) -> String {
    for run in &result.runs {
        for (index, op) in run.ops.iter().enumerate() {
            if op.status != "success" {
                return format!(
                    "case '{}' operation {index} returned '{}': {}",
                    run.case_id,
                    op.status,
                    op.error.as_deref().unwrap_or("no error supplied")
                );
            }
        }
        if run.status != "success" {
            return format!("case '{}' returned '{}'", run.case_id, run.status);
        }
    }
    "runner returned a nonzero exit code without a failed protocol operation".to_owned()
}

fn only_successful_run<'a>(
    result: &'a RunnerEnvelope,
    expected_id: &str,
    expected_case_id: &str,
) -> AnyResult<&'a RunnerRun> {
    if result.kind != "boolean-benchmark" || result.version != 1 {
        return Err(invalid_data(format!(
            "runner returned protocol kind/version '{}'/{}; expected 'boolean-benchmark'/1",
            result.kind, result.version
        ))
        .into());
    }
    if result.id != expected_id {
        return Err(invalid_data(format!(
            "runner echoed request id '{}'; expected '{}'",
            result.id, expected_id
        ))
        .into());
    }
    if result.runs.len() != 1 {
        return Err(invalid_data(format!(
            "runner returned {} runs; expected one",
            result.runs.len()
        ))
        .into());
    }
    let run = &result.runs[0];
    if run.case_id != expected_case_id {
        return Err(invalid_data(format!(
            "runner echoed case id '{}'; expected '{}'",
            run.case_id, expected_case_id
        ))
        .into());
    }
    if run.status != "success" {
        return Err(invalid_data(format!(
            "runner case '{}' returned status '{}'",
            run.case_id, run.status
        ))
        .into());
    }
    for (index, op) in run.ops.iter().enumerate() {
        if op.status != "success" {
            return Err(invalid_data(format!(
                "runner operation {index} returned '{}': {}",
                op.status,
                op.error.as_deref().unwrap_or("no error supplied")
            ))
            .into());
        }
    }
    Ok(run)
}

fn required_metric(op: &RunnerOp, name: &str) -> AnyResult<f64> {
    let value = match name {
        "operation_ms" => op.operation_ms,
        "export_ms" => op.export_ms,
        _ => None,
    };
    value
        .filter(|value| value.is_finite() && *value >= 0.0)
        .ok_or_else(|| {
            invalid_data(format!(
                "runner omitted or invalidated required metric {name}"
            ))
        })
        .map_err(Into::into)
}

fn sum_metric(
    ops: &[RunnerOp],
    name: &str,
    metric: impl Fn(&RunnerOp) -> Option<f64>,
) -> AnyResult<f64> {
    let mut total = 0.0;
    for (index, op) in ops.iter().enumerate() {
        let value = metric(op)
            .filter(|value| value.is_finite() && *value >= 0.0)
            .ok_or_else(|| {
                invalid_data(format!(
                    "runner load operation {index} omitted or invalidated {name}"
                ))
            })?;
        total += value;
    }
    if !total.is_finite() {
        return Err(invalid_data(format!("runner load metric {name} overflowed")).into());
    }
    Ok(total)
}

fn summarize(samples_ms: Vec<f64>) -> TimingSummary {
    let median_ms = percentile(&samples_ms, 0.5);
    let deviations: Vec<_> = samples_ms
        .iter()
        .map(|value| (value - median_ms).abs())
        .collect();
    TimingSummary {
        median_ms,
        p95_ms: percentile(&samples_ms, 0.95),
        p99_ms: percentile(&samples_ms, 0.99),
        mad_ms: percentile(&deviations, 0.5),
        samples_ms,
    }
}

fn percentile(values: &[f64], percentile: f64) -> f64 {
    let mut values = values.to_vec();
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let index = ((values.len() - 1) as f64 * percentile).ceil() as usize;
    values[index]
}

fn load_obj(path: &Path) -> AnyResult<ValidatedMesh> {
    let length = fs::metadata(path)?.len();
    if length > MAX_OBJ_BYTES {
        return Err(invalid_data(format!(
            "OBJ {} is {length} bytes; practical validation limit is {MAX_OBJ_BYTES}",
            path.display()
        ))
        .into());
    }
    parse_obj(BufReader::new(File::open(path)?))
}

fn parse_obj(mut reader: impl BufRead) -> AnyResult<ValidatedMesh> {
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    let mut line = Vec::new();
    let mut line_index = 0_usize;
    let mut total_bytes = 0_u64;
    while read_bounded_obj_line(&mut reader, &mut line, &mut total_bytes, line_index)? {
        let line = std::str::from_utf8(&line)
            .map_err(|_| obj_error(line_index, "line is not valid UTF-8"))?;
        let mut words = line.split_whitespace();
        match words.next() {
            Some("v") => {
                if vertices.len() >= MAX_OBJ_VERTICES {
                    return Err(obj_error(line_index, "vertex-count limit exceeded").into());
                }
                let mut vertex = [0.0_f64; 3];
                for component in &mut vertex {
                    *component = words
                        .next()
                        .ok_or_else(|| obj_error(line_index, "vertex has fewer than 3 values"))?
                        .parse()
                        .map_err(|_| obj_error(line_index, "invalid vertex value"))?;
                    if !component.is_finite() {
                        return Err(obj_error(line_index, "vertex value is not finite").into());
                    }
                }
                vertices.try_reserve(1).map_err(|error| {
                    obj_error(
                        line_index,
                        &format!("cannot reserve vertex storage: {error}"),
                    )
                })?;
                vertices.push(vertex);
            }
            Some("f") => {
                let mut face = Vec::new();
                for word in words {
                    if face.len() >= MAX_OBJ_FACE_VERTICES {
                        return Err(obj_error(line_index, "face-vertex limit exceeded").into());
                    }
                    face.try_reserve(1).map_err(|error| {
                        obj_error(
                            line_index,
                            &format!("cannot reserve face-index storage: {error}"),
                        )
                    })?;
                    face.push(parse_obj_index(word, vertices.len(), line_index)?);
                }
                if face.len() < 3 {
                    return Err(obj_error(line_index, "face has fewer than 3 vertices").into());
                }
                let new_triangles = face.len() - 2;
                let total_triangles = triangles
                    .len()
                    .checked_add(new_triangles)
                    .filter(|&count| count <= MAX_OBJ_TRIANGLES)
                    .ok_or_else(|| obj_error(line_index, "triangle-count limit exceeded"))?;
                triangles.try_reserve(new_triangles).map_err(|error| {
                    obj_error(
                        line_index,
                        &format!("cannot reserve triangle storage: {error}"),
                    )
                })?;
                for index in 1..face.len() - 1 {
                    triangles.push([face[0], face[index], face[index + 1]]);
                }
                debug_assert_eq!(triangles.len(), total_triangles);
            }
            _ => {}
        }
        line_index = line_index
            .checked_add(1)
            .ok_or_else(|| invalid_data("OBJ line count overflowed usize"))?;
    }
    if vertices.is_empty() || triangles.is_empty() {
        return Err(invalid_data("OBJ contains no indexed triangle mesh").into());
    }
    Ok(ValidatedMesh {
        vertices,
        triangles,
    })
}

fn read_bounded_obj_line(
    reader: &mut impl BufRead,
    line: &mut Vec<u8>,
    total_bytes: &mut u64,
    line_index: usize,
) -> io::Result<bool> {
    read_bounded_obj_line_with_limits(
        reader,
        line,
        total_bytes,
        line_index,
        MAX_OBJ_LINE_BYTES,
        MAX_OBJ_BYTES,
    )
}

fn read_bounded_obj_line_with_limits(
    reader: &mut impl BufRead,
    line: &mut Vec<u8>,
    total_bytes: &mut u64,
    line_index: usize,
    maximum_line_bytes: usize,
    maximum_total_bytes: u64,
) -> io::Result<bool> {
    line.clear();
    loop {
        let (consumed, ended) = {
            let available = reader.fill_buf()?;
            if available.is_empty() {
                return Ok(!line.is_empty());
            }
            let newline = available.iter().position(|&byte| byte == b'\n');
            let consumed = newline.map_or(available.len(), |index| index + 1);
            let new_line_length = line
                .len()
                .checked_add(consumed)
                .filter(|&length| length <= maximum_line_bytes)
                .ok_or_else(|| obj_error(line_index, "line-byte limit exceeded"))?;
            *total_bytes = total_bytes
                .checked_add(consumed as u64)
                .filter(|&length| length <= maximum_total_bytes)
                .ok_or_else(|| obj_error(line_index, "file-byte limit exceeded while reading"))?;
            line.try_reserve(new_line_length - line.len())
                .map_err(|error| {
                    obj_error(
                        line_index,
                        &format!("cannot reserve bounded line storage: {error}"),
                    )
                })?;
            line.extend_from_slice(&available[..consumed]);
            (consumed, newline.is_some())
        };
        reader.consume(consumed);
        if ended {
            return Ok(true);
        }
    }
}

fn parse_obj_index(word: &str, vertex_count: usize, line_index: usize) -> io::Result<u32> {
    let raw: i64 = word
        .split('/')
        .next()
        .unwrap_or_default()
        .parse()
        .map_err(|_| obj_error(line_index, "invalid face index"))?;
    let resolved = if raw > 0 {
        raw - 1
    } else if raw < 0 {
        vertex_count as i64 + raw
    } else {
        return Err(obj_error(line_index, "OBJ indices are one-based"));
    };
    if resolved < 0 || resolved >= vertex_count as i64 || resolved > i64::from(u32::MAX) {
        return Err(obj_error(line_index, "face index is out of bounds"));
    }
    Ok(resolved as u32)
}

fn obj_error(line_index: usize, message: &str) -> io::Error {
    invalid_data(format!("OBJ line {}: {message}", line_index + 1))
}

fn invalid_data(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn read_build_info(runner: &Path) -> AnyResult<(Option<Value>, Option<String>)> {
    let Some(parent) = runner.parent() else {
        return Ok((None, None));
    };
    let path = parent.join("build-info.json");
    if !path.exists() {
        return Ok((None, None));
    }
    let bytes = read_file_limited(&path, 16 * 1024 * 1024, "build info")?;
    let hash = sha256_bytes(&bytes);
    let value = serde_json::from_slice(&bytes).map_err(|error| {
        invalid_data(format!(
            "runner build info {} is invalid JSON: {error}",
            path.display()
        ))
    })?;
    Ok((Some(value), Some(hash)))
}

fn sha256_file(path: &Path) -> AnyResult<String> {
    let mut file = File::open(path)?;
    let mut digest = Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

fn sha256_bytes(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn repository_source_state() -> String {
    let commit = command_output("git", &["rev-parse", "HEAD"]);
    let dirty = !command_output(
        "git",
        &[
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--",
            "Cargo.toml",
            "Cargo.lock",
            "crates",
        ],
    )
    .is_empty();
    format!("{commit}{}", if dirty { "-dirty" } else { "-clean" })
}

fn sanitize_component(value: &str) -> String {
    let sanitized: String = value
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '-' | '_') {
                character
            } else {
                '-'
            }
        })
        .collect();
    if sanitized.is_empty() {
        "runner".to_owned()
    } else {
        sanitized
    }
}

fn read_file_limited(path: &Path, maximum_bytes: u64, label: &str) -> io::Result<Vec<u8>> {
    let length = fs::metadata(path)?.len();
    if length > maximum_bytes {
        return Err(invalid_data(format!(
            "{label} {} is {length} bytes; limit is {maximum_bytes}",
            path.display()
        )));
    }
    let capacity = usize::try_from(length.min(maximum_bytes).min(16 * 1024 * 1024)).unwrap_or(0);
    let mut bytes = Vec::with_capacity(capacity);
    File::open(path)?
        .take(maximum_bytes.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > maximum_bytes {
        return Err(invalid_data(format!(
            "{label} {} grew beyond the {maximum_bytes}-byte limit while reading",
            path.display()
        )));
    }
    Ok(bytes)
}

fn parse_cli() -> std::result::Result<Cli, String> {
    let mut fixtures = None;
    let mut runner = None;
    let mut runner_id = None;
    let mut runner_args = Vec::new();
    let mut quality_class = "runner-declared".to_owned();
    let mut workload = Workload::FixedPair;
    let mut scale = "small".to_owned();
    let mut warmup = 2;
    let mut iterations = 20;
    let mut work_dir = PathBuf::from("target/obb-work");
    let mut output = None;
    let mut record_failures = false;
    let mut reference_report = None;
    let mut volume_relative_tolerance = 0.001;
    let mut arguments = env::args().skip(1);
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--fixtures" => fixtures = Some(PathBuf::from(next(&mut arguments, "--fixtures")?)),
            "--runner" => runner = Some(PathBuf::from(next(&mut arguments, "--runner")?)),
            "--runner-id" => runner_id = Some(next(&mut arguments, "--runner-id")?),
            "--runner-arg" => runner_args.push(next(&mut arguments, "--runner-arg")?),
            "--quality-class" => quality_class = next(&mut arguments, "--quality-class")?,
            "--workload" => workload = Workload::parse(&next(&mut arguments, "--workload")?)?,
            "--scale" => scale = next(&mut arguments, "--scale")?,
            "--warmup" => {
                warmup = parse_count(
                    next(&mut arguments, "--warmup")?,
                    "--warmup",
                    0,
                    MAX_REQUESTED_BOOLEAN_OPERATIONS,
                )?
            }
            "--iterations" => {
                iterations = parse_count(
                    next(&mut arguments, "--iterations")?,
                    "--iterations",
                    1,
                    MAX_REQUESTED_BOOLEAN_OPERATIONS,
                )?
            }
            "--work-dir" => work_dir = PathBuf::from(next(&mut arguments, "--work-dir")?),
            "--output" => output = Some(PathBuf::from(next(&mut arguments, "--output")?)),
            "--record-failures" => record_failures = true,
            "--reference-report" => {
                reference_report = Some(PathBuf::from(next(&mut arguments, "--reference-report")?))
            }
            "--volume-relative-tolerance" => {
                volume_relative_tolerance = next(&mut arguments, "--volume-relative-tolerance")?
                    .parse::<f64>()
                    .map_err(|_| "--volume-relative-tolerance must be a number".to_owned())?;
                if !volume_relative_tolerance.is_finite()
                    || !(0.0..=1.0).contains(&volume_relative_tolerance)
                {
                    return Err(
                        "--volume-relative-tolerance must be finite and between 0 and 1".to_owned(),
                    );
                }
            }
            "--help" | "-h" => {
                println!(
                    "crater-obb --fixtures DIR --runner PATH [--runner-id ID] \
                     [--runner-arg ARG] [--quality-class CLASS] \
                     [--workload fixed-pair|moving-poses] [--scale NAME|all] \
                     [--warmup N] [--iterations N] [--work-dir DIR] \
                     [--reference-report boolcompute.json] \
                     [--volume-relative-tolerance FRACTION] \
                     [--output report.json] [--record-failures]"
                );
                std::process::exit(0);
            }
            _ => return Err(format!("unknown argument '{argument}'")),
        }
    }
    warmup
        .checked_add(iterations)
        .filter(|&count| count <= MAX_REQUESTED_BOOLEAN_OPERATIONS)
        .ok_or_else(|| {
            format!("--warmup + --iterations must not exceed {MAX_REQUESTED_BOOLEAN_OPERATIONS}")
        })?;
    Ok(Cli {
        fixtures: fixtures.ok_or("--fixtures is required")?,
        runner: runner.ok_or("--runner is required")?,
        runner_id,
        runner_args,
        quality_class,
        workload,
        scale,
        warmup,
        iterations,
        work_dir,
        output,
        record_failures,
        reference_report,
        volume_relative_tolerance,
    })
}

fn next(
    arguments: &mut impl Iterator<Item = String>,
    flag: &str,
) -> std::result::Result<String, String> {
    arguments
        .next()
        .ok_or_else(|| format!("{flag} requires a value"))
}

fn parse_count(
    value: String,
    flag: &str,
    minimum: usize,
    maximum: usize,
) -> std::result::Result<usize, String> {
    let value = value
        .parse::<usize>()
        .map_err(|_| format!("{flag} must be an integer"))?;
    if value < minimum {
        return Err(format!("{flag} must be at least {minimum}"));
    }
    if value > maximum {
        return Err(format!("{flag} must not exceed {maximum}"));
    }
    Ok(value)
}

fn command_output(command: &str, arguments: &[&str]) -> String {
    Command::new(command)
        .args(arguments)
        .output()
        .ok()
        .filter(|output| output.status.success())
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .map(|output| output.trim().to_owned())
        .unwrap_or_else(|| "unknown".to_owned())
}

fn os_description() -> String {
    #[cfg(target_os = "macos")]
    {
        let version = command_output("sw_vers", &["-productVersion"]);
        let build = command_output("sw_vers", &["-buildVersion"]);
        format!("macOS {version} ({build})")
    }
    #[cfg(not(target_os = "macos"))]
    {
        format!("{} {}", env::consts::OS, command_output("uname", &["-r"]))
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::{
        FixtureBounds, FixtureCase, FixtureManifest, RunnerEnvelope, RunnerOp, Workload,
        boolean_operation, only_successful_run, parse_obj, parse_obj_index, percentile,
        read_bounded_obj_line_with_limits, request_semantics, required_metric,
        runner_compatible_path, runner_failure_summary, sanitize_component, summarize,
        timing_pose_indices, validate_fixture_manifest_geometry, validate_moving_geometry,
        validate_reference_case_context, verify_request_semantics, verify_transforms,
    };
    use crater::Vec3;

    #[test]
    fn obj_parser_supports_slashes_negative_indices_and_polygons() {
        let mesh = parse_obj(Cursor::new(
            "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf -4/1 -3/2 -2/3 -1/4\n",
        ))
        .unwrap();
        assert_eq!(mesh.vertices.len(), 4);
        assert_eq!(mesh.triangles.len(), 2);
    }

    #[test]
    fn obj_parser_rejects_nonfinite_vertices_and_indices_above_u32() {
        assert!(parse_obj(Cursor::new("v NaN 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")).is_err());
        let vertex_count = usize::try_from(u64::from(u32::MAX) + 2).unwrap();
        assert!(parse_obj_index("4294967297", vertex_count, 0).is_err());
    }

    #[test]
    fn obj_line_reader_enforces_line_and_aggregate_byte_limits_before_growth() {
        let mut line = Vec::new();
        let mut total = 0;
        let mut oversized_line = Cursor::new(b"12345\n".as_slice());
        assert!(
            read_bounded_obj_line_with_limits(&mut oversized_line, &mut line, &mut total, 0, 4, 32)
                .is_err()
        );

        let mut aggregate = Cursor::new(b"123\n456\n".as_slice());
        let mut line = Vec::new();
        let mut total = 0;
        assert!(
            read_bounded_obj_line_with_limits(&mut aggregate, &mut line, &mut total, 0, 8, 6)
                .unwrap()
        );
        assert!(
            read_bounded_obj_line_with_limits(&mut aggregate, &mut line, &mut total, 1, 8, 6)
                .is_err()
        );
    }

    #[test]
    fn summaries_use_nearest_rank_upper_percentile() {
        assert_eq!(percentile(&[1.0, 2.0, 3.0, 4.0], 0.5), 3.0);
        assert_eq!(percentile(&[4.0, 1.0, 3.0, 2.0], 0.95), 4.0);
        let summary = summarize((1..=100).map(f64::from).collect());
        assert_eq!(summary.p95_ms, 96.0);
        assert_eq!(summary.p99_ms, 100.0);
    }

    #[test]
    fn runner_ids_are_safe_path_components() {
        assert_eq!(sanitize_component("Trueform 0.7/a"), "Trueform-0-7-a");
        assert_eq!(sanitize_component(".."), "--");
        assert_eq!(sanitize_component(""), "runner");
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn windows_runner_paths_drop_the_verbatim_prefix() {
        assert_eq!(
            runner_compatible_path(std::path::Path::new(r"\\?\C:\fixtures\small-a.obj")),
            std::path::PathBuf::from(r"C:\fixtures\small-a.obj")
        );
        assert_eq!(
            runner_compatible_path(std::path::Path::new(r"\\?\UNC\server\share\mesh.obj")),
            std::path::PathBuf::from(r"\\server\share\mesh.obj")
        );
    }

    #[test]
    fn fixed_and_moving_pose_lanes_have_distinct_schedules() {
        assert_eq!(
            timing_pose_indices(Workload::FixedPair, 3, 4).unwrap(),
            vec![0, 0, 0, 0, 0, 0, 0]
        );
        assert_eq!(
            timing_pose_indices(Workload::MovingPoses, 3, 4).unwrap(),
            vec![0, 0, 0, 1, 2, 3, 4]
        );
        assert_eq!(
            timing_pose_indices(Workload::MovingPoses, 0, 4).unwrap(),
            vec![1, 2, 3, 4]
        );
    }

    #[test]
    fn pose_schedule_rejects_overflow_and_unbounded_requests() {
        assert!(timing_pose_indices(Workload::MovingPoses, usize::MAX, 1).is_err());
        assert!(timing_pose_indices(Workload::MovingPoses, 99_999, 2).is_err());
        assert_eq!(
            timing_pose_indices(Workload::MovingPoses, 0, 10_000)
                .unwrap()
                .len(),
            10_000
        );
        assert!(timing_pose_indices(Workload::MovingPoses, 99_999, 1).is_ok());
        assert!(timing_pose_indices(Workload::MovingPoses, 100_000, 1).is_err());
    }

    #[test]
    fn transformed_boolean_request_uses_an_explicit_relative_rhs_delta() {
        let op = boolean_operation("moving", Some(Vec3::new(0.25, -0.5, 0.75)));
        assert_eq!(op["op"], "boolean-difference");
        assert_eq!(op["args"], serde_json::json!([0, 1]));
        assert_eq!(
            op["rhs_translation_delta"],
            serde_json::json!([0.25, -0.5, 0.75])
        );
        assert!(
            boolean_operation("fixed", None)
                .get("rhs_translation_delta")
                .is_none()
        );
    }

    fn runner_op(extra: serde_json::Value) -> RunnerOp {
        let mut value = serde_json::json!({
            "status": "success",
            "operation_ms": 1.0,
            "export_ms": 0.25,
            "rhs_translation_delta": [0.0, 0.0, 0.0],
            "transformation_mode": "test-lazy-transform",
            "input_vertex_rewrite": false,
            "tree_rebuild": false,
            "result_cache_hit": false,
            "untimed_geometry": {
                "vertices": 8,
                "triangles": 12,
                "boundary_edges": 0,
                "non_manifold_edges": 0,
                "orientation_conflicts": 0,
                "degenerate_triangles": 0,
                "signed_volume": 1.0,
                "absolute_volume": 1.0,
                "validation_ms": 0.1
            }
        });
        if let (Some(base), Some(extra)) = (value.as_object_mut(), extra.as_object()) {
            for (key, value) in extra {
                base.insert(key.clone(), value.clone());
            }
        }
        serde_json::from_value(value).unwrap()
    }

    #[test]
    fn moving_geometry_rejects_missing_defective_and_inward_metrics() {
        let mut missing = runner_op(serde_json::json!({}));
        missing.untimed_geometry = None;
        assert!(validate_moving_geometry("test", &[missing], &[1], 2.0, None, 0.001).is_err());

        let boundary = runner_op(serde_json::json!({"untimed_geometry": {
            "vertices": 8, "triangles": 12, "boundary_edges": 1,
            "non_manifold_edges": 0, "orientation_conflicts": 0,
            "degenerate_triangles": 0, "signed_volume": 1.0,
            "absolute_volume": 1.0, "validation_ms": 0.1
        }}));
        assert!(validate_moving_geometry("test", &[boundary], &[1], 2.0, None, 0.001).is_err());

        let inward = runner_op(serde_json::json!({"untimed_geometry": {
            "vertices": 8, "triangles": 12, "boundary_edges": 0,
            "non_manifold_edges": 0, "orientation_conflicts": 0,
            "degenerate_triangles": 0, "signed_volume": -1.0,
            "absolute_volume": 1.0, "validation_ms": 0.1
        }}));
        assert!(validate_moving_geometry("test", &[inward], &[1], 2.0, None, 0.001).is_err());
    }

    #[test]
    fn moving_geometry_requires_reference_tolerance_for_publication() {
        let op = runner_op(serde_json::json!({}));
        let topology_only =
            validate_moving_geometry("test", &[op], &[1], 2.0, None, 0.001).unwrap();
        assert!(!topology_only.volume_reference_validated);
        assert!(!topology_only.publication_eligible);

        let op = runner_op(serde_json::json!({}));
        let referenced =
            validate_moving_geometry("test", &[op], &[1], 2.0, Some(&[1.0005]), 0.001).unwrap();
        assert!(referenced.volume_reference_validated);
        assert!(referenced.publication_eligible);

        let op = runner_op(serde_json::json!({}));
        assert!(validate_moving_geometry("test", &[op], &[1], 2.0, Some(&[1.1]), 0.001).is_err());
    }

    #[test]
    fn moving_transform_requires_cache_miss_and_fixed_rejects_transform_metadata() {
        let mut moving = runner_op(serde_json::json!({}));
        moving.result_cache_hit = Some(true);
        assert!(
            verify_transforms(
                "test",
                &[moving],
                Workload::MovingPoses,
                Vec3::ZERO,
                &[0],
                1
            )
            .is_err()
        );
        let fixed = runner_op(serde_json::json!({}));
        assert!(
            verify_transforms("test", &[fixed], Workload::FixedPair, Vec3::ZERO, &[0], 1).is_err()
        );

        let mut fixed = runner_op(serde_json::json!({}));
        fixed.rhs_translation_delta = None;
        fixed.transformation_mode = None;
        fixed.input_vertex_rewrite = None;
        fixed.tree_rebuild = None;
        fixed.result_cache_hit = Some(true);
        assert!(
            verify_transforms("test", &[fixed], Workload::FixedPair, Vec3::ZERO, &[0], 1).is_err()
        );

        let mut fixed = runner_op(serde_json::json!({}));
        fixed.rhs_translation_delta = None;
        fixed.transformation_mode = None;
        fixed.input_vertex_rewrite = None;
        fixed.tree_rebuild = None;
        assert!(
            verify_transforms("test", &[fixed], Workload::FixedPair, Vec3::ZERO, &[0], 1).is_ok()
        );
    }

    #[test]
    fn semantics_echo_and_nonnegative_timings_are_mandatory() {
        let expected = request_semantics(Workload::MovingPoses, 3, "timing");
        assert_eq!(
            expected["operation_ms"],
            "transform-setup-plus-all-output-affecting-native-operation-work"
        );
        let result: RunnerEnvelope = serde_json::from_value(serde_json::json!({
            "kind":"boolean-benchmark", "version":1, "id":"x", "runs":[{
                "case_id":"small", "status":"success", "ops":[],
                "request_semantics": expected
            }]
        }))
        .unwrap();
        assert!(verify_request_semantics("test", &result.runs[0], &expected).is_ok());
        let missing: RunnerEnvelope = serde_json::from_value(serde_json::json!({
            "kind":"boolean-benchmark", "version":1, "id":"x",
            "runs":[{"case_id":"small", "status":"success", "ops":[]}]
        }))
        .unwrap();
        assert!(verify_request_semantics("test", &missing.runs[0], &expected).is_err());
        let negative = runner_op(serde_json::json!({"operation_ms": -1.0}));
        assert!(required_metric(&negative, "operation_ms").is_err());
    }

    #[test]
    fn response_envelope_kind_version_and_id_are_mandatory() {
        let envelope = |kind: &str, version: u32, id: &str| RunnerEnvelope {
            kind: kind.to_owned(),
            version,
            id: id.to_owned(),
            runs: vec![super::RunnerRun {
                case_id: "small".to_owned(),
                status: "success".to_owned(),
                ops: vec![],
                request_semantics: None,
            }],
        };
        assert!(only_successful_run(&envelope("boolean-benchmark", 1, "x"), "x", "small").is_ok());
        assert!(only_successful_run(&envelope("wrong", 1, "x"), "x", "small").is_err());
        assert!(only_successful_run(&envelope("boolean-benchmark", 2, "x"), "x", "small").is_err());
        assert!(
            only_successful_run(&envelope("boolean-benchmark", 1, "wrong"), "x", "small").is_err()
        );
        let mut wrong_case = envelope("boolean-benchmark", 1, "x");
        wrong_case.runs[0].case_id = "other".to_owned();
        assert!(only_successful_run(&wrong_case, "x", "small").is_err());
    }

    #[test]
    fn fixture_manifest_requires_finite_ordered_geometry_metadata() {
        let manifest = |translation: [f32; 3], min: [f32; 3], max: [f32; 3]| FixtureManifest {
            schema: 3,
            generator: "crater-bench".to_owned(),
            operation: "difference".to_owned(),
            b_vertex_frame: "baked-world-at-cutter-translation".to_owned(),
            cutter_translation: translation,
            cases: vec![FixtureCase {
                scale: "small".to_owned(),
                a: "a.obj".to_owned(),
                b: "b.obj".to_owned(),
                a_fingerprint: "a".to_owned(),
                b_local_fingerprint: "b-local".to_owned(),
                b_baked_fingerprint: "b-baked".to_owned(),
                input_vertices: 1,
                input_triangles: 1,
                bounding_box: FixtureBounds { min, max },
            }],
        };
        assert!(
            validate_fixture_manifest_geometry(&manifest(
                [0.0, 0.0, 0.0],
                [-1.0, -1.0, -1.0],
                [1.0, 1.0, 1.0]
            ))
            .is_ok()
        );
        assert!(
            validate_fixture_manifest_geometry(&manifest(
                [f32::NAN, 0.0, 0.0],
                [-1.0, -1.0, -1.0],
                [1.0, 1.0, 1.0]
            ))
            .is_err()
        );
        assert!(
            validate_fixture_manifest_geometry(&manifest(
                [0.0, 0.0, 0.0],
                [2.0, -1.0, -1.0],
                [1.0, 1.0, 1.0]
            ))
            .is_err()
        );
    }

    #[test]
    fn reference_case_requires_cpu_and_exact_base_translation() {
        let reference = serde_json::json!({
            "backend_requested": "cpu",
            "backend_selected": "cpu",
            "cutter_translation": [0.5, 0.125, -0.25]
        });
        assert!(validate_reference_case_context(&reference, "small", [0.5, 0.125, -0.25]).is_ok());

        let gpu = serde_json::json!({
            "backend_requested": "gpu",
            "backend_selected": "gpu",
            "cutter_translation": [0.5, 0.125, -0.25]
        });
        assert!(validate_reference_case_context(&gpu, "small", [0.5, 0.125, -0.25]).is_err());

        let wrong_pose = serde_json::json!({
            "backend_requested": "cpu",
            "backend_selected": "cpu",
            "cutter_translation": [0.5, 0.125, -0.249]
        });
        assert!(
            validate_reference_case_context(&wrong_pose, "small", [0.5, 0.125, -0.25]).is_err()
        );
    }

    #[test]
    fn protocol_failure_summary_preserves_runner_diagnostic() {
        let result: RunnerEnvelope = serde_json::from_str(
            r#"{
                "kind":"boolean-benchmark",
                "version":1,
                "id":"mcut-small",
                "runs":[{
                    "case_id":"small-timing",
                    "status":"crash",
                    "ops":[
                        {"status":"success"},
                        {"status":"success"},
                        {"status":"crash","error":"no fragment components found"}
                    ]
                }]
            }"#,
        )
        .unwrap();
        assert_eq!(
            runner_failure_summary(&result),
            "case 'small-timing' operation 2 returned 'crash': no fragment components found"
        );
    }
}
