use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use crater::mesh_io::{MeshFileFormat, MeshImportOptions, import_mesh};
use crater::{Mesh, MeshQuery, Vec3};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

type AnyResult<T> = Result<T, Box<dyn std::error::Error>>;

#[path = "feature_equivalence/sampling.rs"]
mod sampling;
use sampling::SamplingProtocol;

#[path = "feature_equivalence/neighborhood.rs"]
mod neighborhood;

#[path = "feature_equivalence/adjacency.rs"]
mod adjacency;

#[path = "feature_equivalence/smoothing.rs"]
mod smoothing;

#[path = "feature_equivalence/refit.rs"]
mod refit;

#[cfg(test)]
#[path = "feature_equivalence/sampling_tests.rs"]
mod sampling_tests;

const MANIFEST_BYTES: &[u8] =
    include_bytes!("../../../../benchmarks/feature-workload-manifest.json");
const SAMPLE_HASH_ALGORITHM: &str = "sha256-ordered-f64le-v1";
const QUERY_HASH_TAG: &[u8] = b"bc-query-grid-v1\0";
const RAY_QUERY_HASH_TAG: &[u8] = b"bc-ray-grid-v1\0";

#[derive(Default)]
struct Cli {
    cpu_report: Option<PathBuf>,
    candidate_report: Option<PathBuf>,
    cpu_sidecar: Option<PathBuf>,
    candidate_sidecar: Option<PathBuf>,
    input_obj: Option<PathBuf>,
    query_sidecar: Option<PathBuf>,
    refit_workload: Option<PathBuf>,
    workloads: Option<PathBuf>,
    output: Option<PathBuf>,
}

#[derive(Clone, Copy)]
struct NearestRecord {
    source: u32,
    distance2: f32,
    point: [f32; 3],
}

#[derive(Clone, Copy)]
struct RayRecord {
    hit: bool,
    distance: f32,
    point: [f32; 3],
}

#[derive(Clone, Copy)]
struct RayQueryRecord {
    origin: [f32; 3],
    direction: [f32; 3],
    max_distance: f32,
}

enum Sidecar {
    MeshNearest(Vec<NearestRecord>),
    PointCloudNearest(Vec<NearestRecord>),
    Normals(Vec<[f32; 3]>),
    OrderedPositions(Vec<[f32; 3]>),
    Scalars(Vec<f64>),
    RayFirst(Vec<RayRecord>),
    VertexNeighborhoods(neighborhood::Neighborhoods),
    EdgeFaceIncidence(adjacency::EdgeFaceIncidence),
    OrderedMeshSubsetDigest { count: usize, payload: Vec<u8> },
}

struct Report {
    document: Value,
    identity: Value,
    role: String,
}

struct InputAudit {
    exact_sha256: String,
    canonical_sha256: String,
    vertices: usize,
    triangles: usize,
    scale: f64,
    scale_bits: String,
}

struct MetricAccumulator {
    count: usize,
    sum_squares: f64,
    maximum: f64,
    worst_index: usize,
}

#[derive(Clone, Copy)]
struct PointKdNode {
    source: u32,
    axis: u8,
    left: Option<usize>,
    right: Option<usize>,
}

struct PointKdTree<'a> {
    points: &'a [[f32; 3]],
    nodes: Vec<PointKdNode>,
    root: Option<usize>,
}

impl<'a> PointKdTree<'a> {
    fn new(points: &'a [[f32; 3]]) -> AnyResult<Self> {
        let point_count = u32::try_from(points.len())?;
        let mut sources = (0..point_count).collect::<Vec<_>>();
        let mut nodes = Vec::with_capacity(sources.len());
        let root = Self::build(points, &mut sources, 0, &mut nodes);
        Ok(Self {
            points,
            nodes,
            root,
        })
    }

    fn build(
        points: &[[f32; 3]],
        sources: &mut [u32],
        depth: usize,
        nodes: &mut Vec<PointKdNode>,
    ) -> Option<usize> {
        if sources.is_empty() {
            return None;
        }
        let axis = depth % 3;
        let middle = sources.len() / 2;
        sources.select_nth_unstable_by(middle, |left, right| {
            points[*left as usize][axis]
                .total_cmp(&points[*right as usize][axis])
                .then_with(|| left.cmp(right))
        });
        let (left_sources, pivot_and_right) = sources.split_at_mut(middle);
        let (pivot, right_sources) = pivot_and_right.split_first_mut()?;
        let node_index = nodes.len();
        nodes.push(PointKdNode {
            source: *pivot,
            axis: axis as u8,
            left: None,
            right: None,
        });
        let left = Self::build(points, left_sources, depth + 1, nodes);
        let right = Self::build(points, right_sources, depth + 1, nodes);
        nodes[node_index].left = left;
        nodes[node_index].right = right;
        Some(node_index)
    }

    fn nearest(&self, query: [f64; 3]) -> AnyResult<(u32, f64)> {
        let root = self.root.ok_or("point-cloud oracle has no source points")?;
        let mut best = (u32::MAX, f64::INFINITY);
        self.search(root, query, &mut best);
        Ok(best)
    }

    fn search(&self, node_index: usize, query: [f64; 3], best: &mut (u32, f64)) {
        let node = self.nodes[node_index];
        let point = self.points[node.source as usize].map(f64::from);
        let distance2 = squared_norm(sub3(query, point));
        if distance2 < best.1 || (distance2 == best.1 && node.source < best.0) {
            *best = (node.source, distance2);
        }

        let axis = usize::from(node.axis);
        let delta = query[axis] - point[axis];
        let (near, far) = if delta <= 0.0 {
            (node.left, node.right)
        } else {
            (node.right, node.left)
        };
        if let Some(near) = near {
            self.search(near, query, best);
        }
        if delta * delta <= best.1
            && let Some(far) = far
        {
            self.search(far, query, best);
        }
    }
}

fn exact_pointcloud_source(record: NearestRecord, points: &[[f32; 3]]) -> Option<[f32; 3]> {
    let source = *points.get(record.source as usize)?;
    (0..3)
        .all(|axis| record.point[axis].to_bits() == source[axis].to_bits())
        .then_some(source)
}

impl MetricAccumulator {
    fn new() -> Self {
        Self {
            count: 0,
            sum_squares: 0.0,
            maximum: 0.0,
            worst_index: 0,
        }
    }

    fn add(&mut self, index: usize, value: f64) {
        self.count += 1;
        self.sum_squares += value * value;
        if value > self.maximum {
            self.maximum = value;
            self.worst_index = index;
        }
    }

    fn rms(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            (self.sum_squares / self.count as f64).sqrt()
        }
    }
}

#[derive(Clone, Copy)]
struct Neumaier {
    sum: f64,
    correction: f64,
}

impl Neumaier {
    const fn new() -> Self {
        Self {
            sum: 0.0,
            correction: 0.0,
        }
    }

    fn add(&mut self, value: f64) {
        let total = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.correction += (self.sum - total) + value;
        } else {
            self.correction += (value - total) + self.sum;
        }
        self.sum = total;
    }

    fn total(self) -> f64 {
        self.sum + self.correction
    }
}

fn main() -> AnyResult<()> {
    let cli = parse_cli()?;
    let cpu = read_report(required(&cli.cpu_report, "--cpu-report")?)?;
    let candidate = read_report(required(&cli.candidate_report, "--candidate-report")?)?;
    validate_common_identity(&cpu.identity, &candidate.identity)?;
    if cpu.role != "boolcompute-cpu" {
        return Err("CPU report role must be boolcompute-cpu".into());
    }
    if candidate.role == "boolcompute-cpu" {
        return Err("candidate report must not use the boolcompute-cpu role".into());
    }

    let manifest_bytes = match cli.workloads.as_deref() {
        Some(path) => fs::read(path)?,
        None => MANIFEST_BYTES.to_vec(),
    };
    let manifest: Value = serde_json::from_slice(&manifest_bytes)?;
    let sampling = SamplingProtocol::from_manifest(&manifest)?;
    sampling.validate_report(&cpu)?;
    sampling.validate_report(&candidate)?;
    let manifest_sha256 = workload_manifest_sha256(&manifest_bytes);
    if require_string(&cpu.identity, "workload_manifest_sha256")? != manifest_sha256 {
        return Err("CPU report was not produced from the compiled workload manifest".into());
    }
    let operation_id = require_string(&cpu.identity, "operation_id")?;
    let operation = manifest
        .get("operations")
        .and_then(|value| value.get(operation_id))
        .ok_or("operation is absent from the compiled workload manifest")?;
    let validation_contract = operation
        .get("output_validation")
        .ok_or("operation lacks output_validation")?;
    let validation_mode = require_string(validation_contract, "mode")?;

    if validation_mode == "refit-ray-first-hit-certificate" {
        let certificate = refit::certificate(
            &cpu,
            &candidate,
            refit::CertificateContext {
                cpu_output: required(&cli.cpu_sidecar, "--cpu-sidecar")?,
                candidate_output: required(&cli.candidate_sidecar, "--candidate-sidecar")?,
                workload_path: required(&cli.refit_workload, "--refit-workload")?,
                manifest: &manifest,
                operation,
                validation_contract,
            },
            sampling,
        )?;
        return write_certificate(&certificate, cli.output.as_deref());
    }

    let input_bytes = fs::read(required(&cli.input_obj, "--input-obj")?)?;
    let mut import_options = MeshImportOptions::default();
    // Match the feature runner's bounded trusted-fixture allowance. Although
    // the frozen Giant OBJ uses aligned indices, exact certification retains
    // the parser's conservative adversarial split-index workspace accounting.
    import_options.limits.max_working_bytes =
        usize::try_from(8_u64 * 1024 * 1024 * 1024).unwrap_or(usize::MAX);
    let mesh = if matches!(
        validation_mode,
        "vertex-neighborhood-certificate"
            | "edge-face-incidence-certificate"
            | "uniform-laplacian-positions-certificate"
    ) {
        crater_bench::feature_validation_io::topology_fixture_obj(&input_bytes)?
    } else {
        import_mesh(&input_bytes, Some(MeshFileFormat::Obj), import_options)?.mesh
    };
    if mesh.vertex_count() == 0 || mesh.triangle_count() == 0 {
        return Err("shared OBJ must contain a non-empty triangle mesh".into());
    }
    if mesh
        .vertices()
        .iter()
        .flatten()
        .any(|coordinate| !coordinate.is_finite())
    {
        return Err("shared OBJ contains a non-finite coordinate".into());
    }
    let input = audit_input(&mesh);
    validate_input_identity(&cpu, &input)?;
    validate_input_identity(&candidate, &input)?;

    let point_queries = match cli.query_sidecar.as_deref() {
        Some(path) if validation_mode != "ray-first-hit-certificate" => {
            Some(read_queries(path, &cpu.identity, &candidate.identity)?)
        }
        _ => None,
    };
    let ray_queries = match cli.query_sidecar.as_deref() {
        Some(path) if validation_mode == "ray-first-hit-certificate" => {
            Some(read_ray_queries(path, &cpu.identity, &candidate.identity)?)
        }
        None => {
            if cpu
                .identity
                .get("query_hash")
                .is_some_and(|value| !value.is_null())
            {
                return Err("query workload requires --queries".into());
            }
            None
        }
        Some(_) => None,
    };

    let cpu_sidecar = read_bcv1(required(&cli.cpu_sidecar, "--cpu-sidecar")?)?;
    let candidate_sidecar = read_bcv1(required(&cli.candidate_sidecar, "--candidate-sidecar")?)?;

    let certificate = match validation_mode {
        "uniform-laplacian-positions-certificate" => smoothing::certificate(
            &cpu,
            &candidate,
            &cpu_sidecar,
            &candidate_sidecar,
            &mesh,
            validation_contract,
        )?,
        "edge-face-incidence-certificate" => adjacency::certificate(
            &cpu,
            &candidate,
            &cpu_sidecar,
            &candidate_sidecar,
            &mesh,
            validation_contract,
        )?,
        "vertex-neighborhood-certificate" => neighborhood::certificate(
            &cpu,
            &candidate,
            &cpu_sidecar,
            &candidate_sidecar,
            &mesh,
            validation_contract,
        )?,
        "nearest-point-certificate" => nearest_certificate(
            &cpu,
            &candidate,
            &cpu_sidecar,
            &candidate_sidecar,
            &mesh,
            point_queries
                .as_deref()
                .ok_or("nearest workload requires query sidecar")?,
            validation_contract,
        )?,
        "pointcloud-nearest-certificate" => pointcloud_nearest_certificate(
            &cpu,
            &candidate,
            &cpu_sidecar,
            &candidate_sidecar,
            &mesh,
            point_queries
                .as_deref()
                .ok_or("point-cloud nearest workload requires query sidecar")?,
            validation_contract,
        )?,
        "ray-first-hit-certificate" => ray_certificate(
            &cpu,
            &candidate,
            &cpu_sidecar,
            &candidate_sidecar,
            &mesh,
            ray_queries
                .as_deref()
                .ok_or("raycast workload requires ray query sidecar")?,
            validation_contract,
        )?,
        "normal-vector-certificate" => normal_certificate(
            &cpu,
            &candidate,
            &cpu_sidecar,
            &candidate_sidecar,
            validation_contract,
        )?,
        "scalar-neumaier-oracle" => scalar_certificate(
            &cpu,
            &candidate,
            &cpu_sidecar,
            &candidate_sidecar,
            &mesh,
            &input,
            validation_contract,
            sampling,
        )?,
        "scalar-vector-neumaier-oracle" => scalar_vector_certificate(
            &cpu,
            &candidate,
            &cpu_sidecar,
            &candidate_sidecar,
            &mesh,
            &input,
            validation_contract,
            sampling,
        )?,
        "exact-output-sha256" => exact_output_digest_certificate(
            &cpu,
            &candidate,
            &cpu_sidecar,
            &candidate_sidecar,
            &mesh,
        )?,
        other => return Err(format!("unsupported certificate mode {other}").into()),
    };

    write_certificate(&certificate, cli.output.as_deref())
}

fn write_certificate(certificate: &Value, output: Option<&Path>) -> AnyResult<()> {
    let encoded = serde_json::to_string_pretty(certificate)?;
    if let Some(path) = output {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, format!("{encoded}\n"))?;
    } else {
        println!("{encoded}");
    }
    Ok(())
}

fn parse_cli() -> AnyResult<Cli> {
    let mut cli = Cli::default();
    let mut arguments = env::args().skip(1);
    while let Some(argument) = arguments.next() {
        if argument == "--help" || argument == "-h" {
            eprintln!(concat!(
                "feature-equivalence-certificate --cpu-report FILE --candidate-report FILE \\\n",
                "  --cpu-sidecar FILE --candidate-sidecar FILE --input-obj FILE \\\n",
                "  [--queries FILE] [--workloads FILE] [--output FILE]\n",
                "  Moving refit mode uses --refit-workload FILE instead of --input-obj/--queries."
            ));
            std::process::exit(0);
        }
        let value = PathBuf::from(
            arguments
                .next()
                .ok_or_else(|| format!("{argument} requires a path"))?,
        );
        match argument.as_str() {
            "--cpu-report" => cli.cpu_report = Some(value),
            "--candidate-report" => cli.candidate_report = Some(value),
            "--cpu-sidecar" => cli.cpu_sidecar = Some(value),
            "--candidate-sidecar" => cli.candidate_sidecar = Some(value),
            "--input-obj" => cli.input_obj = Some(value),
            "--queries" => cli.query_sidecar = Some(value),
            "--refit-workload" => cli.refit_workload = Some(value),
            "--workloads" => cli.workloads = Some(value),
            "--output" => cli.output = Some(value),
            _ => return Err(format!("unknown option {argument}").into()),
        }
    }
    Ok(cli)
}

fn required<'a>(value: &'a Option<PathBuf>, name: &str) -> AnyResult<&'a Path> {
    value
        .as_deref()
        .ok_or_else(|| format!("{name} is required").into())
}

fn read_report(path: &Path) -> AnyResult<Report> {
    let document: Value = serde_json::from_slice(&fs::read(path)?)?;
    let identity = document
        .get("matrix_identity")
        .cloned()
        .ok_or("report lacks matrix_identity")?;
    let role = document
        .get("lane")
        .and_then(Value::as_str)
        .or_else(|| {
            document
                .get("matrix_lane")
                .and_then(|lane| lane.get("role"))
                .and_then(Value::as_str)
        })
        .ok_or("report lacks a lane role")?
        .to_owned();
    Ok(Report {
        document,
        identity,
        role,
    })
}

fn lane_validation(report: &Report) -> AnyResult<&Value> {
    if report.document.get("matrix_lane").is_some() {
        report
            .document
            .get("matrix_lane")
            .and_then(|lane| lane.get("validation"))
            .ok_or_else(|| "matrix_lane lacks validation".into())
    } else {
        report
            .document
            .get("validation")
            .ok_or_else(|| "report lacks validation".into())
    }
}

fn validate_common_identity(cpu: &Value, candidate: &Value) -> AnyResult<()> {
    validate_custom_fixture_identity(cpu)?;
    validate_custom_fixture_identity(candidate)?;
    const FIELDS: &[&str] = &[
        "protocol",
        "run_group_id",
        "feature_id",
        "case_id",
        "custom_fixture_id",
        "operation_id",
        "input_exact_hash_algorithm",
        "input_exact_hash",
        "input_canonical_exact_hash_algorithm",
        "input_canonical_exact_hash",
        "input_hash_algorithm",
        "input_hash",
        "input_scale_algorithm",
        "input_scale_bits",
        "input_vertices",
        "input_triangles",
        "query_hash_algorithm",
        "query_hash",
        "equivalence_contract",
        "exactness_class",
        "output_residency",
        "residency_contract",
        "output_hash_algorithm",
        "output_exact_hash_algorithm",
        "output_count",
        "output_order",
        "workload_manifest_sha256",
        "seed",
        "operations",
        "unique_operations",
        "exact_result_cache_allowed",
    ];
    for field in FIELDS {
        if cpu.get(*field) != candidate.get(*field) {
            return Err(format!("matrix identity mismatch in {field}").into());
        }
    }
    Ok(())
}

fn validate_custom_fixture_identity(identity: &Value) -> AnyResult<()> {
    let case_id = require_string(identity, "case_id")?;
    match identity.get("custom_fixture_id") {
        Some(value) => {
            let id = value.as_str().ok_or("custom_fixture_id must be a string")?;
            let bytes = id.as_bytes();
            if !(1..=64).contains(&bytes.len())
                || !(bytes[0].is_ascii_lowercase() || bytes[0].is_ascii_digit())
                || !bytes.iter().all(|byte| {
                    byte.is_ascii_lowercase()
                        || byte.is_ascii_digit()
                        || matches!(byte, b'_' | b'-')
                })
            {
                return Err("custom_fixture_id must match ^[a-z0-9][a-z0-9_-]{0,63}$".into());
            }
            let (operation, fixture) = case_id
                .split_once("/custom/")
                .ok_or("custom fixture case_id must use operation/custom/<id>")?;
            if operation.is_empty() || fixture != id {
                return Err("custom fixture case_id differs from custom_fixture_id".into());
            }
        }
        None if case_id.contains("/custom/") || case_id.ends_with("/custom") => {
            return Err("custom fixture case_id requires custom_fixture_id".into());
        }
        None => {}
    }
    Ok(())
}

fn validate_input_identity(report: &Report, audit: &InputAudit) -> AnyResult<()> {
    let identity = &report.identity;
    if require_string(identity, "input_exact_hash")? != audit.exact_sha256 {
        return Err("exact ordered input SHA-256 differs from the shared OBJ".into());
    }
    if require_string(identity, "input_canonical_exact_hash")? != audit.canonical_sha256 {
        return Err("canonical exact input SHA-256 differs from the shared OBJ".into());
    }
    if require_u64(identity, "input_vertices")? != audit.vertices as u64 {
        return Err("input vertex count differs from the shared OBJ".into());
    }
    if require_u64(identity, "input_triangles")? != audit.triangles as u64 {
        return Err("input triangle count differs from the shared OBJ".into());
    }
    let binding = report
        .document
        .get("input_validation")
        .ok_or("report lacks independent input_validation")?;
    if require_string(binding, "exact_hash")? != audit.exact_sha256
        || require_string(binding, "canonical_exact_hash")? != audit.canonical_sha256
    {
        return Err("independent input validation hashes differ from the shared OBJ".into());
    }
    if require_string(binding, "scale_bits")? != audit.scale_bits {
        return Err("input scale bits differ from the shared OBJ".into());
    }
    let scale = require_f64(identity, "input_scale")?;
    let scale_tolerance = f64::EPSILON * 4.0 * audit.scale.abs().max(1.0);
    if (scale - audit.scale).abs() > scale_tolerance {
        return Err(format!(
            "input scale differs from the shared OBJ: identity={scale:.17}, audited={:.17} ({})",
            audit.scale, audit.scale_bits
        )
        .into());
    }
    Ok(())
}

fn audit_input(mesh: &Mesh) -> InputAudit {
    let mut exact = Sha256::new();
    exact.update((mesh.vertex_count() as u64).to_le_bytes());
    exact.update((mesh.triangle_count() as u64).to_le_bytes());
    for vertex in mesh.vertices() {
        for component in vertex {
            exact.update(component.to_bits().to_le_bytes());
        }
    }
    for triangle in mesh.triangles() {
        for index in triangle {
            exact.update(index.to_le_bytes());
        }
    }

    let mut faces = Vec::<[u32; 9]>::with_capacity(mesh.triangle_count());
    for triangle in mesh.triangles() {
        let points = triangle.map(|index| mesh.vertices()[index as usize].map(f32::to_bits));
        let rotations = [
            [
                points[0][0],
                points[0][1],
                points[0][2],
                points[1][0],
                points[1][1],
                points[1][2],
                points[2][0],
                points[2][1],
                points[2][2],
            ],
            [
                points[1][0],
                points[1][1],
                points[1][2],
                points[2][0],
                points[2][1],
                points[2][2],
                points[0][0],
                points[0][1],
                points[0][2],
            ],
            [
                points[2][0],
                points[2][1],
                points[2][2],
                points[0][0],
                points[0][1],
                points[0][2],
                points[1][0],
                points[1][1],
                points[1][2],
            ],
        ];
        faces.push(*rotations.iter().min().expect("three rotations"));
    }
    faces.sort_unstable();
    let mut canonical = Sha256::new();
    canonical.update((faces.len() as u64).to_le_bytes());
    for face in faces {
        for bits in face {
            canonical.update(bits.to_le_bytes());
        }
    }

    let first = mesh.vertices()[0];
    let mut minimum = first;
    let mut maximum = first;
    for vertex in &mesh.vertices()[1..] {
        for axis in 0..3 {
            minimum[axis] = minimum[axis].min(vertex[axis]);
            maximum[axis] = maximum[axis].max(vertex[axis]);
        }
    }
    let delta = [
        f64::from(maximum[0]) - f64::from(minimum[0]),
        f64::from(maximum[1]) - f64::from(minimum[1]),
        f64::from(maximum[2]) - f64::from(minimum[2]),
    ];
    let scale = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
    InputAudit {
        exact_sha256: format!("{:x}", exact.finalize()),
        canonical_sha256: format!("{:x}", canonical.finalize()),
        vertices: mesh.vertex_count(),
        triangles: mesh.triangle_count(),
        scale,
        scale_bits: f64_bits_hex(scale),
    }
}

fn read_queries(path: &Path, cpu: &Value, candidate: &Value) -> AnyResult<Vec<[f32; 3]>> {
    let bytes = fs::read(path)?;
    if bytes.len() % 12 != 0 {
        return Err("query sidecar length is not a whole number of xyz-f32le records".into());
    }
    let count = bytes.len() / 12;
    let mut digest = Sha256::new();
    digest.update(QUERY_HASH_TAG);
    digest.update((count as u32).to_le_bytes());
    digest.update(&bytes);
    let hash = format!("{:x}", digest.finalize());
    for identity in [cpu, candidate] {
        if require_string(identity, "query_hash")? != hash {
            return Err("query sidecar SHA-256 differs from matrix identity".into());
        }
    }
    let mut queries = Vec::with_capacity(count);
    for record in bytes.chunks_exact(12) {
        let point = [
            f32::from_bits(u32::from_le_bytes(record[0..4].try_into()?)),
            f32::from_bits(u32::from_le_bytes(record[4..8].try_into()?)),
            f32::from_bits(u32::from_le_bytes(record[8..12].try_into()?)),
        ];
        if !point.iter().all(|value| value.is_finite()) {
            return Err("query sidecar contains a non-finite coordinate".into());
        }
        queries.push(point);
    }
    Ok(queries)
}

fn read_ray_queries(path: &Path, cpu: &Value, candidate: &Value) -> AnyResult<Vec<RayQueryRecord>> {
    const RECORD_BYTES: usize = 7 * size_of::<f32>();
    let bytes = fs::read(path)?;
    if bytes.len() % RECORD_BYTES != 0 {
        return Err(
            "ray query sidecar length is not a whole number of origin/direction/max-f32le records"
                .into(),
        );
    }
    let count = bytes.len() / RECORD_BYTES;
    let mut digest = Sha256::new();
    digest.update(RAY_QUERY_HASH_TAG);
    digest.update(u32::try_from(count)?.to_le_bytes());
    digest.update(&bytes);
    let hash = format!("{:x}", digest.finalize());
    for identity in [cpu, candidate] {
        if require_string(identity, "query_hash")? != hash {
            return Err("ray query sidecar SHA-256 differs from matrix identity".into());
        }
    }
    let mut queries = Vec::with_capacity(count);
    for record in bytes.chunks_exact(RECORD_BYTES) {
        let values = std::array::from_fn::<f32, 7, _>(|index| {
            let offset = index * 4;
            f32::from_bits(u32::from_le_bytes(
                record[offset..offset + 4]
                    .try_into()
                    .expect("four-byte f32 record field"),
            ))
        });
        let query = RayQueryRecord {
            origin: [values[0], values[1], values[2]],
            direction: [values[3], values[4], values[5]],
            max_distance: values[6],
        };
        if !query.origin.iter().all(|value| value.is_finite())
            || !query.direction.iter().all(|value| value.is_finite())
            || !query.max_distance.is_finite()
            || query.max_distance <= 0.0
        {
            return Err("ray query sidecar contains a non-finite or invalid ray".into());
        }
        let length_squared = query
            .direction
            .iter()
            .map(|value| f64::from(*value) * f64::from(*value))
            .sum::<f64>();
        if (length_squared - 1.0).abs() > 8.0 * f64::from(f32::EPSILON) {
            return Err("ray query sidecar direction is not normalized".into());
        }
        queries.push(query);
    }
    Ok(queries)
}

fn read_bcv1(path: &Path) -> AnyResult<Sidecar> {
    let bytes = fs::read(path)?;
    parse_bcv1(&bytes)
}

fn parse_bcv1(bytes: &[u8]) -> AnyResult<Sidecar> {
    if bytes.len() < 16 || &bytes[0..4] != b"BCV1" {
        return Err("invalid BCV1 header".into());
    }
    let kind = u32::from_le_bytes(bytes[4..8].try_into()?);
    let count = usize::try_from(u64::from_le_bytes(bytes[8..16].try_into()?))?;
    let payload = &bytes[16..];
    if kind == 13 {
        return Ok(Sidecar::OrderedPositions(
            crater_bench::feature_validation_io::read_ordered_positions(bytes)?,
        ));
    }
    if kind == 12 {
        return Ok(Sidecar::EdgeFaceIncidence(adjacency::parse(
            count, payload,
        )?));
    }
    if kind == 11 {
        return Ok(Sidecar::VertexNeighborhoods(neighborhood::parse(
            count, payload,
        )?));
    }
    if kind == 15 {
        if payload.len() != 72 {
            return Err("mesh-subset BCV1 digest payload must be 72 bytes".into());
        }
        let read_u64 = |start: usize| -> AnyResult<u64> {
            Ok(u64::from_le_bytes(payload[start..start + 8].try_into()?))
        };
        let source_vertices = read_u64(0)?;
        let source_triangles = read_u64(8)?;
        let output_vertices = read_u64(16)?;
        let output_triangles = read_u64(24)?;
        let compact_policy = u32::from_le_bytes(payload[32..36].try_into()?);
        let channel_layout = u32::from_le_bytes(payload[36..40].try_into()?);
        if source_vertices == 0
            || source_triangles == 0
            || output_vertices == 0
            || output_triangles == 0
            || compact_policy != 0
            || channel_layout != 0
            || output_vertices
                .checked_add(output_triangles)
                .and_then(|total| usize::try_from(total).ok())
                != Some(count)
        {
            return Err("mesh-subset BCV1 digest metadata is invalid".into());
        }
        return Ok(Sidecar::OrderedMeshSubsetDigest {
            count,
            payload: payload.to_vec(),
        });
    }
    let expected = match kind {
        1 | 8 => count.checked_mul(20),
        2 => count.checked_mul(4),
        3 => count.checked_mul(12),
        4 => count.checked_mul(8),
        5 => count.checked_mul(36),
        7 => count.checked_mul(20),
        _ => None,
    }
    .ok_or("invalid or overflowing BCV1 kind/count")?;
    if payload.len() != expected {
        return Err("BCV1 payload length differs from its header".into());
    }
    Ok(match kind {
        1 | 8 => {
            let records = payload
                .chunks_exact(20)
                .map(|record| {
                    Ok(NearestRecord {
                        source: u32::from_le_bytes(record[0..4].try_into()?),
                        distance2: f32::from_bits(u32::from_le_bytes(record[4..8].try_into()?)),
                        point: [
                            f32::from_bits(u32::from_le_bytes(record[8..12].try_into()?)),
                            f32::from_bits(u32::from_le_bytes(record[12..16].try_into()?)),
                            f32::from_bits(u32::from_le_bytes(record[16..20].try_into()?)),
                        ],
                    })
                })
                .collect::<AnyResult<Vec<_>>>()?;
            if kind == 1 {
                Sidecar::MeshNearest(records)
            } else {
                Sidecar::PointCloudNearest(records)
            }
        }
        2 => {
            return Err(
                "component outputs use direct exact-hash validation, not a certificate".into(),
            );
        }
        3 => Sidecar::Normals(
            payload
                .chunks_exact(12)
                .map(|record| {
                    Ok([
                        f32::from_bits(u32::from_le_bytes(record[0..4].try_into()?)),
                        f32::from_bits(u32::from_le_bytes(record[4..8].try_into()?)),
                        f32::from_bits(u32::from_le_bytes(record[8..12].try_into()?)),
                    ])
                })
                .collect::<AnyResult<Vec<_>>>()?,
        ),
        4 => Sidecar::Scalars(
            payload
                .chunks_exact(8)
                .map(|record| Ok(f64::from_bits(u64::from_le_bytes(record.try_into()?))))
                .collect::<AnyResult<Vec<_>>>()?,
        ),
        5 => {
            return Err(
                "face-soup outputs use direct exact-hash validation, not a certificate".into(),
            );
        }
        7 => Sidecar::RayFirst(
            payload
                .chunks_exact(20)
                .map(|record| {
                    let hit = u32::from_le_bytes(record[0..4].try_into()?);
                    if hit > 1 {
                        return Err("ray BCV1 hit flag must be zero or one".into());
                    }
                    let result = RayRecord {
                        hit: hit == 1,
                        distance: f32::from_bits(u32::from_le_bytes(record[4..8].try_into()?)),
                        point: [
                            f32::from_bits(u32::from_le_bytes(record[8..12].try_into()?)),
                            f32::from_bits(u32::from_le_bytes(record[12..16].try_into()?)),
                            f32::from_bits(u32::from_le_bytes(record[16..20].try_into()?)),
                        ],
                    };
                    if !result.hit
                        && (result.distance.to_bits() != 0
                            || result.point.iter().any(|value| value.to_bits() != 0))
                    {
                        return Err(
                            "ray BCV1 miss record must use exact positive-zero payload".into()
                        );
                    }
                    Ok(result)
                })
                .collect::<AnyResult<Vec<_>>>()?,
        ),
        _ => unreachable!(),
    })
}

fn exact_output_digest_certificate(
    cpu: &Report,
    candidate: &Report,
    cpu_sidecar: &Sidecar,
    candidate_sidecar: &Sidecar,
    mesh: &Mesh,
) -> AnyResult<Value> {
    let Sidecar::OrderedMeshSubsetDigest {
        count: left_count,
        payload: left,
    } = cpu_sidecar
    else {
        return Err("CPU sidecar is not an ordered mesh-subset digest".into());
    };
    let Sidecar::OrderedMeshSubsetDigest {
        count: right_count,
        payload: right,
    } = candidate_sidecar
    else {
        return Err("candidate sidecar is not an ordered mesh-subset digest".into());
    };
    if left_count != right_count || left != right {
        return Err("ordered mesh-subset digest sidecars differ".into());
    }
    let source_vertices = u64::from_le_bytes(left[0..8].try_into()?);
    let source_triangles = u64::from_le_bytes(left[8..16].try_into()?);
    if source_vertices != mesh.vertex_count() as u64
        || source_triangles != mesh.triangle_count() as u64
    {
        return Err("ordered mesh-subset digest is not bound to the shared input".into());
    }
    let exact_hash = counted_digest_hash(*left_count, left);
    validate_exact_output_hash(cpu, exact_hash.clone())?;
    validate_exact_output_hash(candidate, exact_hash)?;
    if require_u64(&cpu.identity, "output_count")? != *left_count as u64
        || require_u64(&candidate.identity, "output_count")? != *right_count as u64
    {
        return Err("ordered mesh-subset report count differs from BCV1".into());
    }
    base_certificate(
        cpu,
        candidate,
        [0, 0],
        json!({
            "mode": "exact-output-sha256",
            "validation_kind": "ordered-mesh-subset-digest",
            "records_checked": left_count,
            "sidecars_byte_identical": true,
            "violation_count": 0,
            "passed": true,
        }),
        None,
        Some("ordered-mesh-subset-digest"),
    )
}

fn counted_digest_hash(count: usize, payload: &[u8]) -> String {
    let mut digest = Sha256::new();
    digest.update((count as u64).to_le_bytes());
    digest.update(payload);
    format!("{:x}", digest.finalize())
}

fn nearest_certificate(
    cpu: &Report,
    candidate: &Report,
    cpu_sidecar: &Sidecar,
    candidate_sidecar: &Sidecar,
    mesh: &Mesh,
    queries: &[[f32; 3]],
    contract: &Value,
) -> AnyResult<Value> {
    let Sidecar::MeshNearest(left) = cpu_sidecar else {
        return Err("CPU sidecar is not nearest-point kind".into());
    };
    let Sidecar::MeshNearest(right) = candidate_sidecar else {
        return Err("candidate sidecar is not nearest-point kind".into());
    };
    let expected = usize::try_from(require_u64(&cpu.identity, "output_count")?)?;
    if left.len() != expected || right.len() != expected || queries.len() != expected {
        return Err("nearest sidecars or queries do not completely cover output_count".into());
    }
    validate_exact_output_hash(cpu, nearest_exact_hash(left))?;
    validate_exact_output_hash(candidate, nearest_exact_hash(right))?;

    let scale = require_f64(&cpu.identity, "input_scale")?;
    let position_limit = require_f64(contract, "position_linf_diagonal_factor")? * scale;
    let distance_absolute =
        require_f64(contract, "distance2_absolute_diagonal2_factor")? * scale * scale;
    let distance_relative = require_f64(contract, "distance2_relative_factor")?;
    let surface_limit = require_f64(contract, "surface_residual_diagonal_factor")? * scale;
    let mut position = MetricAccumulator::new();
    let mut unique_position = MetricAccumulator::new();
    let mut distance = MetricAccumulator::new();
    let mut distance_normalized = MetricAccumulator::new();
    let mut residual_errors = [MetricAccumulator::new(), MetricAccumulator::new()];
    let mut residual_normalized = [MetricAccumulator::new(), MetricAccumulator::new()];
    let mut surfaces = [MetricAccumulator::new(), MetricAccumulator::new()];
    let mut invalid = [0_u64; 2];
    let mut alternate_minimizers = 0_u64;
    let mut violations = 0_u64;
    let mut worst_score = 0.0;
    let mut worst_index = 0;
    let surface_query = MeshQuery::new(mesh);

    for index in 0..expected {
        let pair = [left[index], right[index]];
        let mut lane_certified = [false; 2];
        for lane in 0..2 {
            let record = pair[lane];
            let finite = record.distance2.is_finite()
                && record.distance2 >= 0.0
                && record.point.iter().all(|value| value.is_finite());
            if !finite {
                invalid[lane] += 1;
                violations += 1;
                continue;
            }
            let query = queries[index].map(f64::from);
            let point = record.point.map(f64::from);
            let actual_distance2 = squared_norm(sub3(query, point));
            let denominator = distance_absolute
                + distance_relative
                    * f64::from(record.distance2)
                        .abs()
                        .max(actual_distance2.abs());
            let residual_error = (f64::from(record.distance2) - actual_distance2).abs();
            let normalized = residual_error / denominator;
            residual_errors[lane].add(index, residual_error);
            residual_normalized[lane].add(index, normalized);
            let surface_distance = f64::from(
                surface_query
                    .closest_point(Vec3::from_array(record.point))
                    .distance_squared,
            )
            .sqrt();
            surfaces[lane].add(index, surface_distance);
            if normalized > 1.0 || surface_distance > surface_limit {
                violations += 1;
            } else {
                lane_certified[lane] = true;
            }
            let score = normalized.max(surface_distance / surface_limit);
            if score > worst_score {
                worst_score = score;
                worst_index = index;
            }
        }
        if !lane_certified[0] || !lane_certified[1] {
            continue;
        }
        let point_error = (0..3)
            .map(|axis| {
                (f64::from(left[index].point[axis]) - f64::from(right[index].point[axis])).abs()
            })
            .fold(0.0_f64, f64::max);
        position.add(index, point_error);
        let distance_error =
            (f64::from(left[index].distance2) - f64::from(right[index].distance2)).abs();
        distance.add(index, distance_error);
        let denominator = distance_absolute
            + distance_relative
                * f64::from(left[index].distance2)
                    .abs()
                    .max(f64::from(right[index].distance2).abs());
        let normalized = distance_error / denominator;
        distance_normalized.add(index, normalized);
        if normalized > 1.0 {
            violations += 1;
        }
        if point_error <= position_limit {
            unique_position.add(index, point_error);
        } else if normalized <= 1.0 {
            alternate_minimizers += 1;
        }
        let score = (point_error / position_limit).max(normalized);
        if score > worst_score {
            worst_score = score;
            worst_index = index;
        }
    }
    if invalid != [0, 0] || violations != 0 {
        return Err(format!(
            "nearest validation failed with {violations} violation(s): invalid={invalid:?}, position_linf={:.9e}/{position_limit:.9e}, cross_distance_normalized={:.9e}, lane_distance_normalized=[{:.9e},{:.9e}], surface=[{:.9e},{:.9e}]/{surface_limit:.9e}",
            position.maximum,
            distance_normalized.maximum,
            residual_normalized[0].maximum,
            residual_normalized[1].maximum,
            surfaces[0].maximum,
            surfaces[1].maximum,
        )
        .into());
    }

    let roles = [&cpu.role, &candidate.role];
    let mut lane_residuals = Map::new();
    for lane in 0..2 {
        lane_residuals.insert(
            roles[lane].clone(),
            json!({
                "maximum_distance2_normalized_error": residual_normalized[lane].maximum,
                "maximum_point_surface_distance": surfaces[lane].maximum,
                "rms_distance2_error": residual_errors[lane].rms(),
                "rms_point_surface_distance": surfaces[lane].rms(),
            }),
        );
    }
    base_certificate(
        cpu,
        candidate,
        [invalid[0], invalid[1]],
        json!({
            "mode": "nearest-point-v1",
            "results_checked": expected,
            "violation_count": 0,
            "maximum_position_linf": position.maximum,
            "rms_position_linf": position.rms(),
            "maximum_unique_position_linf": unique_position.maximum,
            "alternate_minimizer_count": alternate_minimizers,
            "maximum_squared_distance_error": distance.maximum,
            "rms_squared_distance_error": distance.rms(),
            "maximum_squared_distance_normalized_error": distance_normalized.maximum,
            "lane_residuals": lane_residuals,
            "worst_index": worst_index,
            "passed": true,
        }),
        None,
        None,
    )
}

fn pointcloud_nearest_certificate(
    cpu: &Report,
    candidate: &Report,
    cpu_sidecar: &Sidecar,
    candidate_sidecar: &Sidecar,
    mesh: &Mesh,
    queries: &[[f32; 3]],
    contract: &Value,
) -> AnyResult<Value> {
    let Sidecar::PointCloudNearest(left) = cpu_sidecar else {
        return Err("CPU sidecar is not point-cloud-nearest kind".into());
    };
    let Sidecar::PointCloudNearest(right) = candidate_sidecar else {
        return Err("candidate sidecar is not point-cloud-nearest kind".into());
    };
    let expected = usize::try_from(require_u64(&cpu.identity, "output_count")?)?;
    if left.len() != expected || right.len() != expected || queries.len() != expected {
        return Err(
            "point-cloud nearest sidecars or queries do not completely cover output_count".into(),
        );
    }
    validate_exact_output_hash(cpu, nearest_exact_hash(left))?;
    validate_exact_output_hash(candidate, nearest_exact_hash(right))?;

    let scale = require_f64(&cpu.identity, "input_scale")?;
    let distance_absolute =
        require_f64(contract, "distance2_absolute_diagonal2_factor")? * scale * scale;
    let distance_relative = require_f64(contract, "distance2_relative_factor")?;
    if distance_absolute <= 0.0 || distance_relative < 0.0 {
        return Err(
            "point-cloud distance tolerance must be positive (relative may be zero)".into(),
        );
    }

    let oracle = PointKdTree::new(mesh.vertices())?;
    let mut position = MetricAccumulator::new();
    let mut unique_position = MetricAccumulator::new();
    let mut distance = MetricAccumulator::new();
    let mut distance_normalized = MetricAccumulator::new();
    let mut recorded_residuals = [MetricAccumulator::new(), MetricAccumulator::new()];
    let mut recorded_normalized = [MetricAccumulator::new(), MetricAccumulator::new()];
    let mut oracle_errors = [MetricAccumulator::new(), MetricAccumulator::new()];
    let mut oracle_normalized = [MetricAccumulator::new(), MetricAccumulator::new()];
    let mut source_positions = [MetricAccumulator::new(), MetricAccumulator::new()];
    let mut invalid = [0_u64; 2];
    let mut alternate_minimizers = 0_u64;
    let mut source_position_bit_mismatches = [0_u64; 2];
    let mut violations = 0_u64;
    let mut worst_score = 0.0;
    let mut worst_index = 0;

    for index in 0..expected {
        let query = queries[index].map(f64::from);
        let (_, oracle_distance2) = oracle.nearest(query)?;
        let pair = [left[index], right[index]];
        let mut lane_certified = [false; 2];
        for lane in 0..2 {
            let record = pair[lane];
            let finite = record.distance2.is_finite()
                && record.distance2 >= 0.0
                && record.point.iter().all(|value| value.is_finite());
            if !finite {
                invalid[lane] += 1;
                violations += 1;
                continue;
            }

            let exact_source = exact_pointcloud_source(record, mesh.vertices());
            let source = match exact_source {
                Some(source) => source,
                None if record.source as usize >= mesh.vertex_count() => {
                    invalid[lane] += 1;
                    violations += 1;
                    source_position_bit_mismatches[lane] += 1;
                    continue;
                }
                None => {
                    source_position_bit_mismatches[lane] += 1;
                    violations += 1;
                    mesh.vertices()[record.source as usize]
                }
            };
            let source_error = (0..3)
                .map(|axis| (f64::from(record.point[axis]) - f64::from(source[axis])).abs())
                .fold(0.0_f64, f64::max);
            source_positions[lane].add(index, source_error);
            let exact_source = exact_source.is_some();

            let actual_distance2 = squared_norm(sub3(query, source.map(f64::from)));
            let recorded_error = (f64::from(record.distance2) - actual_distance2).abs();
            let recorded_denominator = distance_absolute
                + distance_relative
                    * f64::from(record.distance2)
                        .abs()
                        .max(actual_distance2.abs());
            let recorded_score = recorded_error / recorded_denominator;
            recorded_residuals[lane].add(index, recorded_error);
            recorded_normalized[lane].add(index, recorded_score);

            let oracle_error = (actual_distance2 - oracle_distance2).abs();
            let oracle_denominator = distance_absolute
                + distance_relative * actual_distance2.abs().max(oracle_distance2.abs());
            let oracle_score = oracle_error / oracle_denominator;
            oracle_errors[lane].add(index, oracle_error);
            oracle_normalized[lane].add(index, oracle_score);
            if recorded_score > 1.0 || oracle_score > 1.0 {
                violations += 1;
            } else if exact_source {
                lane_certified[lane] = true;
            }
            let score = recorded_score
                .max(oracle_score)
                .max(if exact_source { 0.0 } else { 2.0 });
            if score > worst_score {
                worst_score = score;
                worst_index = index;
            }
        }
        if !lane_certified[0] || !lane_certified[1] {
            continue;
        }

        let point_error = (0..3)
            .map(|axis| {
                (f64::from(left[index].point[axis]) - f64::from(right[index].point[axis])).abs()
            })
            .fold(0.0_f64, f64::max);
        position.add(index, point_error);
        let distance_error =
            (f64::from(left[index].distance2) - f64::from(right[index].distance2)).abs();
        distance.add(index, distance_error);
        let denominator = distance_absolute
            + distance_relative
                * f64::from(left[index].distance2)
                    .abs()
                    .max(f64::from(right[index].distance2).abs());
        let normalized = distance_error / denominator;
        distance_normalized.add(index, normalized);
        if normalized > 1.0 {
            violations += 1;
        }
        if left[index].source == right[index].source {
            unique_position.add(index, point_error);
        } else {
            alternate_minimizers += 1;
        }
        let score = normalized;
        if score > worst_score {
            worst_score = score;
            worst_index = index;
        }
    }

    if invalid != [0, 0] || violations != 0 {
        return Err(format!(
            "point-cloud nearest validation failed with {violations} violation(s): invalid={invalid:?}, source_bit_mismatches={source_position_bit_mismatches:?}, recorded_normalized=[{:.9e},{:.9e}], oracle_normalized=[{:.9e},{:.9e}], cross_distance_normalized={:.9e}",
            recorded_normalized[0].maximum,
            recorded_normalized[1].maximum,
            oracle_normalized[0].maximum,
            oracle_normalized[1].maximum,
            distance_normalized.maximum,
        )
        .into());
    }

    let roles = [&cpu.role, &candidate.role];
    let mut lane_residuals = Map::new();
    for lane in 0..2 {
        lane_residuals.insert(
            roles[lane].clone(),
            json!({
                "maximum_distance2_normalized_error": recorded_normalized[lane].maximum,
                "maximum_oracle_distance2_normalized_error": oracle_normalized[lane].maximum,
                "maximum_source_position_linf": source_positions[lane].maximum,
                "rms_distance2_error": recorded_residuals[lane].rms(),
                "rms_oracle_distance2_error": oracle_errors[lane].rms(),
                "rms_source_position_linf": source_positions[lane].rms(),
            }),
        );
    }
    base_certificate(
        cpu,
        candidate,
        [invalid[0], invalid[1]],
        json!({
            "mode": "pointcloud-nearest-v1",
            "oracle_algorithm": "independent-balanced-kd-f64-v1",
            "results_checked": expected,
            "source_points_checked": expected * 2,
            "source_position_bit_mismatch_count": 0,
            "violation_count": 0,
            "maximum_position_linf": position.maximum,
            "rms_position_linf": position.rms(),
            "maximum_unique_position_linf": unique_position.maximum,
            "alternate_minimizer_count": alternate_minimizers,
            "maximum_squared_distance_error": distance.maximum,
            "rms_squared_distance_error": distance.rms(),
            "maximum_squared_distance_normalized_error": distance_normalized.maximum,
            "lane_residuals": lane_residuals,
            "worst_index": worst_index,
            "passed": true,
        }),
        None,
        Some("pointcloud-nearest"),
    )
}

fn ray_certificate(
    cpu: &Report,
    candidate: &Report,
    cpu_sidecar: &Sidecar,
    candidate_sidecar: &Sidecar,
    mesh: &Mesh,
    queries: &[RayQueryRecord],
    contract: &Value,
) -> AnyResult<Value> {
    let Sidecar::RayFirst(left) = cpu_sidecar else {
        return Err("CPU sidecar is not first-ray-hit kind".into());
    };
    let Sidecar::RayFirst(right) = candidate_sidecar else {
        return Err("candidate sidecar is not first-ray-hit kind".into());
    };
    let expected = usize::try_from(require_u64(&cpu.identity, "output_count")?)?;
    if left.len() != expected || right.len() != expected || queries.len() != expected {
        return Err("ray sidecars or queries do not completely cover output_count".into());
    }
    validate_exact_output_hash(cpu, ray_exact_hash(left))?;
    validate_exact_output_hash(candidate, ray_exact_hash(right))?;

    let scale = require_f64(&cpu.identity, "input_scale")?;
    let position_limit = require_f64(contract, "position_linf_diagonal_factor")? * scale;
    let distance_absolute = require_f64(contract, "distance_absolute_diagonal_factor")? * scale;
    let distance_relative = require_f64(contract, "distance_relative_factor")?;
    let ray_residual_limit = require_f64(contract, "ray_residual_diagonal_factor")? * scale;
    let surface_limit = require_f64(contract, "surface_residual_diagonal_factor")? * scale;
    if position_limit <= 0.0
        || distance_absolute <= 0.0
        || distance_relative < 0.0
        || ray_residual_limit <= 0.0
        || surface_limit <= 0.0
    {
        return Err("ray validation tolerances must be positive (relative may be zero)".into());
    }

    let surface_query = MeshQuery::new(mesh);
    let mut position = MetricAccumulator::new();
    let mut distance = MetricAccumulator::new();
    let mut distance_normalized = MetricAccumulator::new();
    let mut ray_residuals = [MetricAccumulator::new(), MetricAccumulator::new()];
    let mut surfaces = [MetricAccumulator::new(), MetricAccumulator::new()];
    let mut invalid = [0_u64; 2];
    let mut hit_miss_disagreements = 0_u64;
    let mut hit_count = 0_u64;
    let mut miss_count = 0_u64;
    let mut violations = 0_u64;
    let mut worst_score = 0.0_f64;
    let mut worst_index = 0_usize;

    for index in 0..expected {
        if left[index].hit != right[index].hit {
            hit_miss_disagreements += 1;
            violations += 1;
            worst_score = f64::INFINITY;
            worst_index = index;
            continue;
        }
        if !left[index].hit {
            miss_count += 1;
            continue;
        }
        hit_count += 1;
        let records = [left[index], right[index]];
        let query = queries[index];
        for lane in 0..2 {
            let record = records[lane];
            if !record.distance.is_finite()
                || record.distance < 0.0
                || !record.point.iter().all(|value| value.is_finite())
                || f64::from(record.distance) > f64::from(query.max_distance) + distance_absolute
            {
                invalid[lane] += 1;
                violations += 1;
                continue;
            }
            let predicted: [f64; 3] = std::array::from_fn(|axis| {
                f64::from(query.origin[axis])
                    + f64::from(query.direction[axis]) * f64::from(record.distance)
            });
            let point = record.point.map(f64::from);
            let ray_residual = (0..3)
                .map(|axis| (point[axis] - predicted[axis]).abs())
                .fold(0.0_f64, f64::max);
            let surface_distance = f64::from(
                surface_query
                    .closest_point(Vec3::from_array(record.point))
                    .distance_squared,
            )
            .sqrt();
            ray_residuals[lane].add(index, ray_residual);
            surfaces[lane].add(index, surface_distance);
            if ray_residual > ray_residual_limit || surface_distance > surface_limit {
                violations += 1;
            }
            let score = (ray_residual / ray_residual_limit).max(surface_distance / surface_limit);
            if score > worst_score {
                worst_score = score;
                worst_index = index;
            }
        }

        let point_error = (0..3)
            .map(|axis| {
                (f64::from(left[index].point[axis]) - f64::from(right[index].point[axis])).abs()
            })
            .fold(0.0_f64, f64::max);
        let distance_error =
            (f64::from(left[index].distance) - f64::from(right[index].distance)).abs();
        let denominator = distance_absolute
            + distance_relative
                * f64::from(left[index].distance)
                    .abs()
                    .max(f64::from(right[index].distance).abs());
        let normalized_distance = distance_error / denominator;
        position.add(index, point_error);
        distance.add(index, distance_error);
        distance_normalized.add(index, normalized_distance);
        if point_error > position_limit || normalized_distance > 1.0 {
            violations += 1;
        }
        let score = (point_error / position_limit).max(normalized_distance);
        if score > worst_score {
            worst_score = score;
            worst_index = index;
        }
    }

    if invalid != [0, 0] || hit_miss_disagreements != 0 || violations != 0 {
        return Err(format!(
            "ray validation failed with {violations} violation(s): invalid={invalid:?}, hit_miss_disagreements={hit_miss_disagreements}, position_linf={:.9e}/{position_limit:.9e}, distance_normalized={:.9e}, ray_residual=[{:.9e},{:.9e}]/{ray_residual_limit:.9e}, surface=[{:.9e},{:.9e}]/{surface_limit:.9e}",
            position.maximum,
            distance_normalized.maximum,
            ray_residuals[0].maximum,
            ray_residuals[1].maximum,
            surfaces[0].maximum,
            surfaces[1].maximum,
        )
        .into());
    }

    let roles = [&cpu.role, &candidate.role];
    let mut lane_residuals = Map::new();
    for lane in 0..2 {
        lane_residuals.insert(
            roles[lane].clone(),
            json!({
                "maximum_ray_linf_residual": ray_residuals[lane].maximum,
                "rms_ray_linf_residual": ray_residuals[lane].rms(),
                "maximum_point_surface_distance": surfaces[lane].maximum,
                "rms_point_surface_distance": surfaces[lane].rms(),
            }),
        );
    }
    base_certificate(
        cpu,
        candidate,
        [0, 0],
        json!({
            "mode": "ray-first-hit-v1",
            "results_checked": expected,
            "hit_count": hit_count,
            "miss_count": miss_count,
            "hit_miss_disagreements": 0,
            "violation_count": 0,
            "maximum_position_linf": position.maximum,
            "rms_position_linf": position.rms(),
            "maximum_distance_error": distance.maximum,
            "rms_distance_error": distance.rms(),
            "maximum_distance_normalized_error": distance_normalized.maximum,
            "lane_residuals": lane_residuals,
            "worst_index": worst_index,
            "passed": true,
        }),
        None,
        None,
    )
}

fn normal_certificate(
    cpu: &Report,
    candidate: &Report,
    cpu_sidecar: &Sidecar,
    candidate_sidecar: &Sidecar,
    contract: &Value,
) -> AnyResult<Value> {
    let Sidecar::Normals(left) = cpu_sidecar else {
        return Err("CPU sidecar is not normal-vector kind".into());
    };
    let Sidecar::Normals(right) = candidate_sidecar else {
        return Err("candidate sidecar is not normal-vector kind".into());
    };
    let expected = usize::try_from(require_u64(&cpu.identity, "output_count")?)?;
    if left.len() != expected || right.len() != expected {
        return Err("normal sidecars do not completely cover output_count".into());
    }
    validate_exact_output_hash(cpu, normals_exact_hash(left))?;
    validate_exact_output_hash(candidate, normals_exact_hash(right))?;
    let angle_limit = require_f64(contract, "maximum_angle_radians")?;
    let unit_limit = require_f64(contract, "maximum_unit_residual")?;
    let mut angles = MetricAccumulator::new();
    let mut units = [MetricAccumulator::new(), MetricAccumulator::new()];
    let mut invalid = [0_u64; 2];
    let mut violations = 0_u64;
    let mut worst_score = 0.0;
    let mut worst_index = 0;
    for index in 0..expected {
        let vectors = [left[index].map(f64::from), right[index].map(f64::from)];
        let lengths = [norm3(vectors[0]), norm3(vectors[1])];
        let mut local_unit_residuals = [0.0_f64; 2];
        for lane in 0..2 {
            if !vectors[lane].iter().all(|value| value.is_finite())
                || !lengths[lane].is_finite()
                || lengths[lane] == 0.0
            {
                invalid[lane] += 1;
                violations += 1;
                continue;
            }
            let residual = (lengths[lane] - 1.0).abs();
            local_unit_residuals[lane] = residual;
            units[lane].add(index, residual);
            if residual > unit_limit {
                violations += 1;
            }
        }
        if lengths[0] == 0.0 || lengths[1] == 0.0 || !lengths.iter().all(|value| value.is_finite())
        {
            continue;
        }
        let normalized = [
            mul3(vectors[0], 1.0 / lengths[0]),
            mul3(vectors[1], 1.0 / lengths[1]),
        ];
        let angle =
            norm3(cross3(normalized[0], normalized[1])).atan2(dot3(normalized[0], normalized[1]));
        angles.add(index, angle);
        if angle > angle_limit {
            violations += 1;
        }
        let score = (angle / angle_limit)
            .max(local_unit_residuals[0] / unit_limit)
            .max(local_unit_residuals[1] / unit_limit);
        if score > worst_score {
            worst_score = score;
            worst_index = index;
        }
    }
    if invalid != [0, 0] || violations != 0 {
        return Err(format!("normal validation failed with {violations} violation(s)").into());
    }
    let mut lane_units = Map::new();
    for (role, metric) in [(&cpu.role, &units[0]), (&candidate.role, &units[1])] {
        lane_units.insert(
            role.clone(),
            json!({"maximum": metric.maximum, "rms": metric.rms()}),
        );
    }
    base_certificate(
        cpu,
        candidate,
        [0, 0],
        json!({
            "mode": "normal-vector-v1",
            "vectors_checked": expected,
            "violation_count": 0,
            "maximum_angle_radians": angles.maximum,
            "rms_angle_radians": angles.rms(),
            "lane_unit_residuals": lane_units,
            "worst_index": worst_index,
            "passed": true,
        }),
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)] // Explicit hashed sampling contract alongside geometry/oracle context.
fn scalar_certificate(
    cpu: &Report,
    candidate: &Report,
    cpu_sidecar: &Sidecar,
    candidate_sidecar: &Sidecar,
    mesh: &Mesh,
    input: &InputAudit,
    contract: &Value,
    sampling: SamplingProtocol,
) -> AnyResult<Value> {
    let Sidecar::Scalars(left) = cpu_sidecar else {
        return Err("CPU sidecar is not scalar kind".into());
    };
    let Sidecar::Scalars(right) = candidate_sidecar else {
        return Err("candidate sidecar is not scalar kind".into());
    };
    if left.len() != 1 || right.len() != 1 {
        return Err("scalar sidecars must contain the captured operation output".into());
    }
    validate_scalar_output_binding(cpu, left)?;
    validate_scalar_output_binding(candidate, right)?;
    let left_samples = report_numeric_samples(cpu, 1, sampling.retained_samples())?;
    let right_samples = report_numeric_samples(candidate, 1, sampling.retained_samples())?;
    let oracle_id = require_string(contract, "oracle")?;
    let oracle = oracle_value(mesh, oracle_id)?;
    let tolerance = scalar_tolerance(input.scale, oracle, contract)?;
    let mut errors = MetricAccumulator::new();
    let mut normalized = MetricAccumulator::new();
    let mut violations = 0;
    for (index, value) in left_samples.iter().chain(&right_samples).enumerate() {
        if !value.is_finite() {
            return Err("scalar sidecar contains a non-finite value".into());
        }
        let error = (value - oracle).abs();
        errors.add(index % sampling.retained_samples(), error);
        normalized.add(index % sampling.retained_samples(), error / tolerance);
        violations += u64::from(error > tolerance);
    }
    if violations != 0 {
        return Err(format!("scalar validation failed with {violations} violation(s)").into());
    }
    base_certificate(
        cpu,
        candidate,
        [0, 0],
        json!({
            "mode": "scalar-neumaier-oracle-v1",
            "oracle_id": oracle_id,
            "oracle_value": oracle,
            "oracle_value_bits": f64_bits_hex(oracle),
            "samples_checked": sampling.retained_samples(),
            "violation_count": 0,
            "maximum_normalized_error": normalized.maximum,
            "rms_error": errors.rms(),
            "worst_index": normalized.worst_index,
            "passed": true,
        }),
        Some((&left_samples, &right_samples)),
        None,
    )
}

#[allow(clippy::too_many_arguments)] // Same inputs as the scalar certificate.
fn scalar_vector_certificate(
    cpu: &Report,
    candidate: &Report,
    cpu_sidecar: &Sidecar,
    candidate_sidecar: &Sidecar,
    mesh: &Mesh,
    input: &InputAudit,
    contract: &Value,
    sampling: SamplingProtocol,
) -> AnyResult<Value> {
    let Sidecar::Scalars(left) = cpu_sidecar else {
        return Err("CPU sidecar is not scalar kind".into());
    };
    let Sidecar::Scalars(right) = candidate_sidecar else {
        return Err("candidate sidecar is not scalar kind".into());
    };
    let oracle_contracts = contract
        .get("oracles")
        .and_then(Value::as_array)
        .ok_or("scalar-vector contract lacks oracles")?;
    let arity = oracle_contracts.len();
    if arity == 0 || left.len() != arity || right.len() != arity {
        return Err("scalar-vector sidecars do not contain the captured operation output".into());
    }
    validate_scalar_output_binding(cpu, left)?;
    validate_scalar_output_binding(candidate, right)?;
    let left_samples = report_numeric_samples(cpu, arity, sampling.retained_samples())?;
    let right_samples = report_numeric_samples(candidate, arity, sampling.retained_samples())?;
    let mut oracles = Vec::with_capacity(arity);
    let mut tolerances = Vec::with_capacity(arity);
    let mut oracle_json = Vec::with_capacity(arity);
    for oracle_contract in oracle_contracts {
        let id = require_string(oracle_contract, "id")?;
        let value = oracle_value(mesh, id)?;
        oracles.push(value);
        tolerances.push(scalar_tolerance(input.scale, value, oracle_contract)?);
        oracle_json.push(json!({"id": id, "value": value, "bits": f64_bits_hex(value)}));
    }
    let mut errors = MetricAccumulator::new();
    let mut normalized = MetricAccumulator::new();
    let mut violations = 0;
    let mut worst_value_index = 0;
    let mut worst_score = 0.0;
    for (flat_index, value) in left_samples.iter().chain(&right_samples).enumerate() {
        if !value.is_finite() {
            return Err("scalar-vector sidecar contains a non-finite value".into());
        }
        let value_index = flat_index % arity;
        let sample_index = (flat_index / arity) % sampling.retained_samples();
        let error = (value - oracles[value_index]).abs();
        let score = error / tolerances[value_index];
        errors.add(sample_index, error);
        normalized.add(sample_index, score);
        if score > worst_score {
            worst_score = score;
            worst_value_index = value_index;
        }
        violations += u64::from(score > 1.0);
    }
    if violations != 0 {
        return Err(
            format!("scalar-vector validation failed with {violations} violation(s)").into(),
        );
    }
    base_certificate(
        cpu,
        candidate,
        [0, 0],
        json!({
            "mode": "scalar-vector-neumaier-oracle-v1",
            "oracles": oracle_json,
            "samples_checked": sampling.retained_samples(),
            "violation_count": 0,
            "maximum_normalized_error": normalized.maximum,
            "rms_error": errors.rms(),
            "worst_index": normalized.worst_index,
            "worst_value_index": worst_value_index,
            "passed": true,
        }),
        Some((&left_samples, &right_samples)),
        None,
    )
}

fn base_certificate(
    cpu: &Report,
    candidate: &Report,
    invalid: [u64; 2],
    validation: Value,
    scalar_samples: Option<(&[f64], &[f64])>,
    validation_output_kind: Option<&str>,
) -> AnyResult<Value> {
    let mut outputs = Map::new();
    for (index, report) in [cpu, candidate].into_iter().enumerate() {
        let identity = &report.identity;
        let mut binding = Map::new();
        binding.insert(
            "output_hash_algorithm".into(),
            Value::String(require_string(identity, "output_hash_algorithm")?.to_owned()),
        );
        binding.insert(
            "output_hash".into(),
            Value::String(require_string(identity, "output_hash")?.to_owned()),
        );
        binding.insert(
            "output_exact_hash_algorithm".into(),
            Value::String(require_string(identity, "output_exact_hash_algorithm")?.to_owned()),
        );
        binding.insert(
            "output_exact_hash".into(),
            Value::String(require_string(identity, "output_exact_hash")?.to_owned()),
        );
        binding.insert(
            "output_count".into(),
            json!(require_u64(identity, "output_count")?),
        );
        binding.insert(
            "output_order".into(),
            Value::String(require_string(identity, "output_order")?.to_owned()),
        );
        binding.insert("invalid_count".into(), json!(invalid[index]));
        if let Some(kind) = validation_output_kind {
            binding.insert(
                "validation_output_kind".into(),
                Value::String(kind.to_owned()),
            );
        }
        if let Some(samples) = scalar_samples {
            let values = if index == 0 { samples.0 } else { samples.1 };
            binding.insert(
                "numeric_output_samples_hash_algorithm".into(),
                Value::String(SAMPLE_HASH_ALGORITHM.into()),
            );
            binding.insert(
                "numeric_output_samples_sha256".into(),
                Value::String(sample_hash(values)),
            );
        }
        outputs.insert(report.role.clone(), Value::Object(binding));
    }
    Ok(json!({
        "schema": "boolcompute-cross-library-validation-1",
        "validator_commit": validator_commit()?,
        "matrix_identity": cpu.identity.clone(),
        "roles": [cpu.role.clone(), candidate.role.clone()],
        "outputs": outputs,
        "validation": validation,
    }))
}

fn validate_exact_output_hash(report: &Report, calculated: String) -> AnyResult<()> {
    if require_string(&report.identity, "output_exact_hash")? != calculated {
        return Err(format!("{} exact output SHA-256 differs from BCV1", report.role).into());
    }
    Ok(())
}

fn validate_scalar_output_binding(report: &Report, values: &[f64]) -> AnyResult<()> {
    validate_exact_output_hash(report, ordered_f64_hash(values))
}

fn report_numeric_samples(
    report: &Report,
    arity: usize,
    sample_count: usize,
) -> AnyResult<Vec<f64>> {
    if arity == 0 || sample_count == 0 || sample_count > 1_000_001 {
        return Err("numeric sample shape is outside protocol bounds".into());
    }
    let values = lane_validation(report)?
        .get("numeric_output_samples")
        .and_then(Value::as_array)
        .ok_or("report lacks numeric_output_samples")?;
    if values.len() != sample_count {
        return Err(format!(
            "{} report must contain exactly {sample_count} numeric operation samples",
            report.role
        )
        .into());
    }
    let capacity = values
        .len()
        .checked_mul(arity)
        .ok_or("numeric sample shape overflow")?;
    let mut flattened = Vec::new();
    flattened.try_reserve_exact(capacity)?;
    if arity == 1 {
        for value in values {
            let value = value
                .as_f64()
                .ok_or("numeric sample is not a JSON number")?;
            if !value.is_finite() {
                return Err("numeric sample is not finite".into());
            }
            flattened.push(value);
        }
    } else {
        for sample in values {
            let sample = sample
                .as_array()
                .ok_or("scalar-vector sample is not an array")?;
            if sample.len() != arity {
                return Err("scalar-vector report sample has wrong arity".into());
            }
            for value in sample {
                let value = value
                    .as_f64()
                    .ok_or("numeric sample is not a JSON number")?;
                if !value.is_finite() {
                    return Err("numeric sample is not finite".into());
                }
                flattened.push(value);
            }
        }
    }
    Ok(flattened)
}

fn nearest_exact_hash(values: &[NearestRecord]) -> String {
    let mut digest = Sha256::new();
    digest.update((values.len() as u64).to_le_bytes());
    for value in values {
        digest.update(value.distance2.to_bits().to_le_bytes());
        for coordinate in value.point {
            digest.update(coordinate.to_bits().to_le_bytes());
        }
    }
    format!("{:x}", digest.finalize())
}

fn ray_exact_hash(values: &[RayRecord]) -> String {
    let mut digest = Sha256::new();
    digest.update((values.len() as u64).to_le_bytes());
    for value in values {
        digest.update(u32::from(value.hit).to_le_bytes());
        digest.update(value.distance.to_bits().to_le_bytes());
        for coordinate in value.point {
            digest.update(coordinate.to_bits().to_le_bytes());
        }
    }
    format!("{:x}", digest.finalize())
}

fn normals_exact_hash(values: &[[f32; 3]]) -> String {
    let mut digest = Sha256::new();
    digest.update((values.len() as u64).to_le_bytes());
    for value in values {
        for coordinate in value {
            digest.update(coordinate.to_bits().to_le_bytes());
        }
    }
    format!("{:x}", digest.finalize())
}

fn ordered_f64_hash(values: &[f64]) -> String {
    let mut digest = Sha256::new();
    digest.update((values.len() as u64).to_le_bytes());
    for value in values {
        digest.update(value.to_bits().to_le_bytes());
    }
    format!("{:x}", digest.finalize())
}

fn sample_hash(values: &[f64]) -> String {
    ordered_f64_hash(values)
}

fn scalar_tolerance(scale: f64, oracle: f64, contract: &Value) -> AnyResult<f64> {
    let power = require_u64(contract, "absolute_diagonal_power")?;
    let scaled = match power {
        2 => scale * scale,
        3 => scale * scale * scale,
        _ => return Err("unsupported scalar diagonal power".into()),
    };
    Ok(require_f64(contract, "absolute_diagonal_factor")? * scaled
        + require_f64(contract, "relative_factor")? * oracle.abs())
}

fn oracle_value(mesh: &Mesh, id: &str) -> AnyResult<f64> {
    match id {
        "triangle-area-f64-neumaier-source-order-v1" => Ok(oracle_area(mesh)),
        "oriented-volume-f64-neumaier-first-source-vertex-v1" => Ok(oracle_volume(mesh)),
        _ => Err(format!("unsupported oracle {id}").into()),
    }
}

fn oracle_area(mesh: &Mesh) -> f64 {
    let mut sum = Neumaier::new();
    for triangle in mesh.triangles() {
        let [a, b, c] = triangle.map(|index| mesh.vertices()[index as usize].map(f64::from));
        sum.add(0.5 * norm3(cross3(sub3(b, a), sub3(c, a))));
    }
    sum.total()
}

fn oracle_volume(mesh: &Mesh) -> f64 {
    let reference = mesh.vertices()[0].map(f64::from);
    let mut sum = Neumaier::new();
    for triangle in mesh.triangles() {
        let [a, b, c] = triangle.map(|index| mesh.vertices()[index as usize].map(f64::from));
        sum.add(
            dot3(
                sub3(a, reference),
                cross3(sub3(b, reference), sub3(c, reference)),
            ) / 6.0,
        );
    }
    sum.total()
}

fn validator_commit() -> AnyResult<String> {
    let state = env!("CRATER_BINARY_SOURCE_STATE");
    if !state.ends_with("-clean") {
        return Err("validator binary was built from a dirty source tree".into());
    }
    let candidate = state
        .get(..40)
        .ok_or("build source state lacks a full commit")?;
    if !is_lower_hex_commit(candidate) {
        return Err("build source state lacks a full lowercase commit".into());
    }
    Ok(candidate.to_owned())
}

fn is_lower_hex_commit(value: &str) -> bool {
    value.len() == 40
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn require_string<'a>(value: &'a Value, key: &str) -> AnyResult<&'a str> {
    value
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{key} must be a string").into())
}

fn require_u64(value: &Value, key: &str) -> AnyResult<u64> {
    value
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("{key} must be a non-negative integer").into())
}

fn require_f64(value: &Value, key: &str) -> AnyResult<f64> {
    let result = value
        .get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| format!("{key} must be a number"))?;
    if !result.is_finite() {
        return Err(format!("{key} must be finite").into());
    }
    Ok(result)
}

fn workload_manifest_sha256(bytes: &[u8]) -> String {
    let mut digest = Sha256::new();
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'\r' && bytes.get(index + 1) == Some(&b'\n') {
            digest.update([b'\n']);
            index += 2;
        } else {
            digest.update([bytes[index]]);
            index += 1;
        }
    }
    format!("{:x}", digest.finalize())
}

fn f64_bits_hex(value: f64) -> String {
    format!("{:016x}", value.to_bits())
}

fn sub3(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [left[0] - right[0], left[1] - right[1], left[2] - right[2]]
}

fn mul3(value: [f64; 3], scalar: f64) -> [f64; 3] {
    [value[0] * scalar, value[1] * scalar, value[2] * scalar]
}

fn dot3(left: [f64; 3], right: [f64; 3]) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

fn cross3(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

fn squared_norm(value: [f64; 3]) -> f64 {
    dot3(value, value)
}

fn norm3(value: [f64; 3]) -> f64 {
    squared_norm(value).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn common_identity_binds_custom_fixture_id_and_case() {
        let cpu = json!({
            "case_id": "face_normals/custom/lion-static",
            "custom_fixture_id": "lion-static"
        });
        assert!(validate_common_identity(&cpu, &cpu).is_ok());
        let candidate = json!({
            "case_id": "face_normals/custom/trex-static",
            "custom_fixture_id": "trex-static"
        });
        assert!(validate_common_identity(&cpu, &candidate).is_err());
        let mut candidate = cpu.clone();
        candidate["custom_fixture_id"] = json!("trex-static");
        assert!(validate_common_identity(&cpu, &candidate).is_err());
        candidate["case_id"] = json!("face_normals/small");
        assert!(validate_common_identity(&candidate, &candidate).is_err());
    }

    #[test]
    fn custom_case_requires_a_valid_explicit_fixture_id() {
        for identity in [
            json!({"case_id": "face_normals/custom"}),
            json!({"case_id": "face_normals/custom/lion-static"}),
            json!({"case_id": "face_normals/custom/lion-static", "custom_fixture_id": null}),
            json!({"case_id": "face_normals/custom/Lion", "custom_fixture_id": "Lion"}),
            json!({"case_id": "face_normals/custom/lion/other", "custom_fixture_id": "lion/other"}),
            json!({"case_id": "face_normals/custom/", "custom_fixture_id": ""}),
        ] {
            assert!(validate_common_identity(&identity, &identity).is_err());
        }
    }

    #[test]
    fn legacy_standard_cases_do_not_require_custom_fixture_identity() {
        for scale in ["small", "medium", "huge", "giant"] {
            let identity = json!({"case_id": format!("face_normals/{scale}")});
            assert!(validate_common_identity(&identity, &identity).is_ok());
        }
    }

    #[test]
    fn mesh_subset_digest_sidecar_binds_fixed_metadata_shape() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"BCV1");
        bytes.extend_from_slice(&15_u32.to_le_bytes());
        bytes.extend_from_slice(&7_u64.to_le_bytes());
        for count in [8_u64, 12, 4, 3] {
            bytes.extend_from_slice(&count.to_le_bytes());
        }
        bytes.extend_from_slice(&0_u32.to_le_bytes());
        bytes.extend_from_slice(&0_u32.to_le_bytes());
        bytes.extend_from_slice(&[0x5a; 32]);
        let Sidecar::OrderedMeshSubsetDigest { count, payload } = parse_bcv1(&bytes).unwrap()
        else {
            panic!("wrong sidecar kind");
        };
        assert_eq!(count, 7);
        assert_eq!(payload.len(), 72);

        let mut bad_policy = bytes.clone();
        bad_policy[48] = 1;
        assert!(parse_bcv1(&bad_policy).is_err());
        assert!(parse_bcv1(&bytes[..bytes.len() - 1]).is_err());
    }

    #[test]
    fn workload_manifest_hash_is_checkout_line_ending_independent() {
        assert_eq!(
            workload_manifest_sha256(MANIFEST_BYTES),
            "011a32d853f43028ce736e7ff7274749b32ed8a4cbcd1717b404340b1d456575"
        );
    }

    #[test]
    fn pointcloud_source_binding_is_id_range_and_bit_exact() {
        let points = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        let exact = NearestRecord {
            source: 1,
            distance2: 1.0,
            point: points[1],
        };
        assert_eq!(exact_pointcloud_source(exact, &points), Some(points[1]));
        assert!(
            exact_pointcloud_source(
                NearestRecord {
                    point: [1.0, 0.0, 0.0],
                    ..exact
                },
                &points
            )
            .is_none()
        );
        assert!(exact_pointcloud_source(NearestRecord { source: 2, ..exact }, &points).is_none());
        assert!(
            exact_pointcloud_source(
                NearestRecord {
                    source: 0,
                    point: [-0.0, 0.0, 0.0],
                    ..exact
                },
                &points
            )
            .is_none()
        );
    }

    #[test]
    fn independent_pointcloud_oracle_rejects_non_nearest_and_accepts_ties() {
        let points = [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [4.0, 0.0, 0.0]];
        let tree = PointKdTree::new(&points).unwrap();
        let query = [0.0, 0.0, 0.0];
        let (source, distance2) = tree.nearest(query).unwrap();
        assert_eq!((source, distance2), (0, 1.0));
        assert_eq!(
            squared_norm(sub3(query, points[1].map(f64::from))),
            distance2,
            "the alternate equidistant source must remain certifiable"
        );
        assert!(
            squared_norm(sub3(query, points[2].map(f64::from))) > distance2,
            "a valid source ID is insufficient when it is not globally nearest"
        );
    }
}
