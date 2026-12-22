use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use crater::{Mesh, MeshQuery, Vec3};
use crater_bench::refit_workload::{HitReader, RecordedHit, WorkloadReader};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use super::{
    AnyResult, Report, SamplingProtocol, audit_input, base_certificate, require_f64,
    require_string, require_u64, validate_input_identity,
};

#[derive(Default)]
struct Metric {
    count: u64,
    squares: f64,
    maximum: f64,
}

impl Metric {
    fn add(&mut self, value: f64) {
        self.count += 1;
        self.squares += value * value;
        self.maximum = self.maximum.max(value);
    }

    fn rms(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            (self.squares / self.count as f64).sqrt()
        }
    }
}

struct OutputDigest {
    exact: Sha256,
    diagnostic: u64,
}

impl OutputDigest {
    fn new(count: u64) -> Self {
        let mut exact = Sha256::new();
        exact.update(count.to_le_bytes());
        Self {
            exact,
            diagnostic: 0xcbf2_9ce4_8422_2325,
        }
    }

    fn fnv_bytes(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.diagnostic ^= u64::from(byte);
            self.diagnostic = self.diagnostic.wrapping_mul(0x100_0000_01b3);
        }
    }

    fn record(&mut self, value: RecordedHit) -> AnyResult<()> {
        let flag = u32::from(value.hit);
        self.exact.update(flag.to_le_bytes());
        self.exact.update(value.distance.to_bits().to_le_bytes());
        for coordinate in value.position {
            self.exact.update(coordinate.to_bits().to_le_bytes());
        }
        self.fnv_bytes(&flag.to_le_bytes());
        if value.hit {
            for number in std::iter::once(value.distance).chain(value.position) {
                let scaled = f64::from(number) / 1.0e-6;
                if !scaled.is_finite() || scaled.abs() > i64::MAX as f64 {
                    return Err("moving ray output cannot be safely quantized".into());
                }
                self.fnv_bytes(&(scaled.round() as i64).to_le_bytes());
            }
        }
        Ok(())
    }

    fn finish(self) -> (String, String) {
        (
            format!("{:016x}", self.diagnostic),
            format!("{:x}", self.exact.finalize()),
        )
    }
}

struct LaneMetrics {
    replay_disagreements: u64,
    ray: Metric,
    surface: Metric,
}

pub(super) struct CertificateContext<'a> {
    pub cpu_output: &'a Path,
    pub candidate_output: &'a Path,
    pub workload_path: &'a Path,
    pub manifest: &'a Value,
    pub operation: &'a Value,
    pub validation_contract: &'a Value,
}

impl LaneMetrics {
    fn new() -> Self {
        Self {
            replay_disagreements: 0,
            ray: Metric::default(),
            surface: Metric::default(),
        }
    }
}

pub(super) fn certificate(
    cpu: &Report,
    candidate: &Report,
    context: CertificateContext<'_>,
    sampling: SamplingProtocol,
) -> AnyResult<Value> {
    let mut workload = WorkloadReader::new(BufReader::new(File::open(context.workload_path)?))?;
    let input = audit_input(&workload.mesh);
    validate_input_identity(cpu, &input)?;
    validate_input_identity(candidate, &input)?;
    let sidecar = context
        .manifest
        .get("refit_workload_sidecar")
        .ok_or("manifest lacks refit_workload_sidecar")?;
    if require_string(sidecar, "format")? != "BCREFIT1"
        || require_string(sidecar, "deformation_recipe")?
            != "absolute-vertex-dependent-mod65536-phase4051-diagonal-0.001-v1"
    {
        return Err("unsupported moving refit workload contract".into());
    }
    let dirty_basis_points = require_u64(sidecar, "dirty_basis_points")?;
    if !(1..=10_000).contains(&dirty_basis_points) {
        return Err("moving refit dirty basis points must be 1..10000".into());
    }
    let case_id = require_string(&cpu.identity, "case_id")?;
    let prefix = format!("{}/", require_string(context.operation, "case_prefix")?);
    let fixture_name = case_id
        .strip_prefix(&prefix)
        .ok_or("moving refit case does not use the declared prefix")?;
    let fixture = context
        .manifest
        .get("fixture_family")
        .and_then(|value| value.get("scales"))
        .and_then(|value| value.get(fixture_name))
        .ok_or("moving refit fixture is absent from the manifest")?;
    if require_u64(fixture, "vertices")? != u64::try_from(input.vertices)?
        || require_u64(fixture, "triangles")? != u64::try_from(input.triangles)?
        || require_string(fixture, "input_exact_hash")? != input.exact_sha256
        || require_string(fixture, "input_canonical_exact_hash")? != input.canonical_sha256
        || require_string(fixture, "input_scale_bits")? != input.scale_bits
    {
        return Err("moving refit source differs from the declared fixture".into());
    }
    let mut ray_payload = Sha256::new();
    let mut ray_query = Sha256::new();
    ray_query.update(b"bc-ray-grid-v1\0");
    ray_query.update(u32::try_from(workload.rays.len())?.to_le_bytes());
    for &(ray, maximum) in &workload.rays {
        for value in ray
            .origin()
            .to_array()
            .into_iter()
            .chain(ray.direction().to_array())
            .chain(std::iter::once(maximum))
        {
            let bytes = value.to_bits().to_le_bytes();
            ray_payload.update(bytes);
            ray_query.update(bytes);
        }
    }
    if require_string(fixture, "ray_query_hash")? != format!("{:x}", ray_query.finalize())
        || require_string(fixture, "ray_payload_sha256")? != format!("{:x}", ray_payload.finalize())
    {
        return Err("moving refit rays differ from the declared fixture".into());
    }

    let warmup = sampling
        .warmup
        .ok_or("moving refit certificate requires sampling protocol v2")?;
    let expected_frames = 1 + warmup + sampling.measured;
    if workload.frame_count as usize != expected_frames {
        return Err("moving workload frame count differs from sampling protocol".into());
    }
    let rays = workload.rays.len();
    if require_u64(sidecar, "frames")? != u64::from(workload.frame_count)
        || require_u64(sidecar, "rays_per_frame")? != u64::try_from(rays)?
    {
        return Err("moving refit dimensions differ from the sidecar contract".into());
    }
    let output_count = u64::from(workload.frame_count)
        .checked_mul(u64::try_from(rays)?)
        .ok_or("moving output count overflow")?;
    for report in [cpu, candidate] {
        if require_u64(&report.identity, "output_count")? != output_count {
            return Err(
                format!("{} output count differs from moving workload", report.role).into(),
            );
        }
    }

    let mut readers = [
        HitReader::new(BufReader::new(File::open(context.cpu_output)?))?,
        HitReader::new(BufReader::new(File::open(context.candidate_output)?))?,
    ];
    if readers
        .iter()
        .any(|reader| reader.frames != workload.frame_count || reader.rays as usize != rays)
    {
        return Err("moving output dimensions differ from workload".into());
    }

    let contract = context.validation_contract;
    let position_factor = require_f64(contract, "position_linf_diagonal_factor")?;
    let distance_absolute_factor = require_f64(contract, "distance_absolute_diagonal_factor")?;
    let distance_relative_factor = require_f64(contract, "distance_relative_factor")?;
    let ray_factor = require_f64(contract, "ray_residual_diagonal_factor")?;
    let surface_factor = require_f64(contract, "surface_residual_diagonal_factor")?;
    if [
        position_factor,
        distance_absolute_factor,
        ray_factor,
        surface_factor,
    ]
    .into_iter()
    .any(|value| !value.is_finite() || value <= 0.0)
        || !distance_relative_factor.is_finite()
        || distance_relative_factor < 0.0
    {
        return Err("moving ray tolerances are invalid".into());
    }

    let base_positions = workload.mesh.vertices().to_vec();
    let mut incident = vec![false; base_positions.len()];
    for triangle in workload.mesh.triangles() {
        for &vertex in triangle {
            incident[vertex as usize] = true;
        }
    }
    let eligible = incident
        .into_iter()
        .enumerate()
        .filter_map(|(vertex, used)| used.then_some(vertex as u32))
        .collect::<Vec<_>>();
    let dirty_count = (eligible.len() * usize::try_from(dirty_basis_points)?)
        .div_ceil(10_000)
        .max(1);
    let selected = (0..dirty_count)
        .map(|index| eligible[index * eligible.len() / dirty_count])
        .collect::<Vec<_>>();
    let base_diagonal = diagonal(&base_positions);
    let mut positions = base_positions.clone();
    let triangles = workload.mesh.triangles().to_vec();
    let mut updates = Vec::new();
    let mut observed = [Vec::with_capacity(rays), Vec::with_capacity(rays)];
    let mut expected = Vec::with_capacity(rays);
    let mut digests = [
        OutputDigest::new(output_count),
        OutputDigest::new(output_count),
    ];
    let mut lanes = [LaneMetrics::new(), LaneMetrics::new()];
    let mut position_error = Metric::default();
    let mut distance_error = Metric::default();
    let mut hit_count = 0_u64;
    let mut miss_count = 0_u64;
    let mut hit_miss_disagreements = 0_u64;
    let mut violations = 0_u64;
    let mut worst_index = 0_u64;
    let mut worst_score = 0.0_f64;
    let mut frame = 0_u32;

    while workload.next_updates(&mut updates)? {
        if updates.len() != selected.len() {
            return Err("moving refit dirty density differs from the manifest".into());
        }
        for (update, &expected_vertex) in updates.iter().zip(&selected) {
            if update.0 != expected_vertex {
                return Err("moving refit dirty vertex schedule differs from the manifest".into());
            }
            for (axis, &base_coordinate) in
                base_positions[expected_vertex as usize].iter().enumerate()
            {
                let phase = (frame + 1)
                    .wrapping_mul(4051)
                    .wrapping_add(expected_vertex.wrapping_mul(0x9e37))
                    .wrapping_add((axis as u32).wrapping_mul(0x61c9))
                    & 0xffff;
                let expected = (f64::from(base_coordinate)
                    + (f64::from(phase) - 32768.0) / 32768.0 * base_diagonal * 0.001)
                    as f32;
                if update.1[axis].to_bits() != expected.to_bits() {
                    return Err("moving refit deformation differs from the manifest".into());
                }
            }
        }
        for &(vertex, position) in &updates {
            positions[vertex as usize] = position;
        }
        let diagonal = diagonal(&positions);
        if !diagonal.is_finite() || diagonal <= 0.0 {
            return Err("moving frame has invalid spatial extent".into());
        }
        let mesh = Mesh::new(positions.clone(), triangles.clone())?;
        let oracle = MeshQuery::new(&mesh);
        oracle.raycast_max_batch_into(&workload.rays, &mut expected);
        for lane in 0..2 {
            if !readers[lane].frame(&mut observed[lane])? {
                return Err("moving output ended before its declared frame count".into());
            }
        }

        for ray_index in 0..rays {
            let flat = u64::from(frame) * u64::try_from(rays)? + u64::try_from(ray_index)?;
            let records = [observed[0][ray_index], observed[1][ray_index]];
            for lane in 0..2 {
                digests[lane].record(records[lane])?;
            }
            if records[0].hit != records[1].hit {
                hit_miss_disagreements += 1;
                violations += 1;
            }
            if records[0].hit && records[1].hit {
                let position_normalized = (0..3)
                    .map(|axis| {
                        (f64::from(records[0].position[axis])
                            - f64::from(records[1].position[axis]))
                        .abs()
                    })
                    .fold(0.0_f64, f64::max)
                    / (position_factor * diagonal);
                let distance_limit = distance_absolute_factor * diagonal
                    + distance_relative_factor
                        * f64::from(records[0].distance.abs().max(records[1].distance.abs()));
                let distance_normalized =
                    f64::from((records[0].distance - records[1].distance).abs()) / distance_limit;
                position_error.add(position_normalized);
                distance_error.add(distance_normalized);
                let score = position_normalized.max(distance_normalized);
                if score > worst_score {
                    worst_score = score;
                    worst_index = flat;
                }
                if position_normalized > 1.0 || distance_normalized > 1.0 {
                    violations += 1;
                }
            }
            if expected[ray_index].is_some() {
                hit_count += 1;
            } else {
                miss_count += 1;
            }
            for lane in 0..2 {
                let actual = records[lane];
                let Some(reference) = expected[ray_index] else {
                    if actual.hit {
                        lanes[lane].replay_disagreements += 1;
                        violations += 1;
                    }
                    continue;
                };
                if !actual.hit {
                    lanes[lane].replay_disagreements += 1;
                    violations += 1;
                    continue;
                }
                let position_limit = position_factor * diagonal;
                let position_linf = (0..3)
                    .map(|axis| {
                        (f64::from(actual.position[axis]) - f64::from(reference.position[axis]))
                            .abs()
                    })
                    .fold(0.0_f64, f64::max);
                let position_normalized = position_linf / position_limit;
                position_error.add(position_normalized);
                let distance_limit = distance_absolute_factor * diagonal
                    + distance_relative_factor
                        * f64::from(actual.distance.abs().max(reference.distance.abs()));
                let distance_normalized =
                    f64::from((actual.distance - reference.distance).abs()) / distance_limit;
                distance_error.add(distance_normalized);

                let (ray, maximum) = workload.rays[ray_index];
                let predicted = ray.origin().as_dvec3()
                    + ray.direction().as_dvec3() * f64::from(actual.distance);
                let ray_linf = (0..3)
                    .map(|axis| (f64::from(actual.position[axis]) - predicted[axis]).abs())
                    .fold(0.0_f64, f64::max);
                let ray_normalized = ray_linf / (ray_factor * diagonal);
                lanes[lane].ray.add(ray_normalized);
                let surface_distance = f64::from(
                    oracle
                        .closest_point(Vec3::from(actual.position))
                        .distance_squared,
                )
                .sqrt();
                let surface_normalized = surface_distance / (surface_factor * diagonal);
                lanes[lane].surface.add(surface_normalized);
                let score = position_normalized
                    .max(distance_normalized)
                    .max(ray_normalized)
                    .max(surface_normalized);
                if score > worst_score {
                    worst_score = score;
                    worst_index = flat;
                }
                if actual.distance > maximum
                    || position_normalized > 1.0
                    || distance_normalized > 1.0
                    || ray_normalized > 1.0
                    || surface_normalized > 1.0
                {
                    lanes[lane].replay_disagreements += 1;
                    violations += 1;
                }
            }
        }
        frame += 1;
    }

    let workload_hash = workload.finish()?;
    if require_string(&cpu.identity, "query_hash")? != workload_hash
        || require_string(&candidate.identity, "query_hash")? != workload_hash
    {
        return Err("moving workload SHA-256 differs from matrix identity".into());
    }
    for reader in readers {
        reader.finish()?;
    }
    let mut calculated = Vec::new();
    for (lane, digest) in digests.into_iter().enumerate() {
        let (diagnostic, exact) = digest.finish();
        let report = if lane == 0 { cpu } else { candidate };
        if require_string(&report.identity, "output_hash")? != diagnostic
            || require_string(&report.identity, "output_exact_hash")? != exact
        {
            return Err(format!(
                "{} moving output digest differs from matrix identity",
                report.role
            )
            .into());
        }
        calculated.push((diagnostic, exact));
    }
    if violations != 0 {
        return Err(format!(
            "moving refit validation failed: violations={violations}, cross_hit_miss={hit_miss_disagreements}, fresh_replay=[{},{}], worst={worst_index}:{worst_score:.9e}",
            lanes[0].replay_disagreements, lanes[1].replay_disagreements
        )
        .into());
    }

    let mut replay = Map::new();
    let mut residuals = Map::new();
    for (index, report) in [cpu, candidate].into_iter().enumerate() {
        replay.insert(
            report.role.clone(),
            json!(lanes[index].replay_disagreements),
        );
        residuals.insert(
            report.role.clone(),
            json!({
                "maximum_ray_normalized_residual": lanes[index].ray.maximum,
                "rms_ray_normalized_residual": lanes[index].ray.rms(),
                "maximum_surface_normalized_residual": lanes[index].surface.maximum,
                "rms_surface_normalized_residual": lanes[index].surface.rms(),
            }),
        );
    }
    base_certificate(
        cpu,
        candidate,
        [0, 0],
        json!({
            "mode": "moving-ray-first-hit-v1",
            "oracle_algorithm": "fresh-immutable-mesh-query-replay-v1",
            "frames_checked": frame,
            "one_shot_frames_checked": 1,
            "warmup_frames_checked": warmup,
            "measured_frames_checked": sampling.measured,
            "rays_per_frame": rays,
            "results_checked": output_count,
            "hit_count": hit_count,
            "miss_count": miss_count,
            "hit_miss_disagreements": hit_miss_disagreements,
            "fresh_replay_disagreements": replay,
            "maximum_position_normalized_error": position_error.maximum,
            "rms_position_normalized_error": position_error.rms(),
            "maximum_distance_normalized_error": distance_error.maximum,
            "rms_distance_normalized_error": distance_error.rms(),
            "lane_residuals": residuals,
            "worst_flattened_result_index": worst_index,
            "worst_index": worst_index,
            "violation_count": 0,
            "passed": true,
        }),
        None,
        Some("moving-first-hit-stream"),
    )
}

fn diagonal(vertices: &[[f32; 3]]) -> f64 {
    let mut low = [f64::INFINITY; 3];
    let mut high = [f64::NEG_INFINITY; 3];
    for point in vertices {
        for axis in 0..3 {
            low[axis] = low[axis].min(f64::from(point[axis]));
            high[axis] = high[axis].max(f64::from(point[axis]));
        }
    }
    (0..3)
        .map(|axis| (high[axis] - low[axis]).powi(2))
        .sum::<f64>()
        .sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moving_output_digest_matches_the_javascript_bridge() {
        let mut digest = OutputDigest::new(2);
        digest
            .record(RecordedHit {
                hit: true,
                distance: 1.25,
                position: [2.0, -3.0, 4.0],
            })
            .unwrap();
        digest
            .record(RecordedHit {
                hit: false,
                distance: 0.0,
                position: [0.0; 3],
            })
            .unwrap();
        let (diagnostic, exact) = digest.finish();
        assert_eq!(diagnostic, "8d86d582a58453b1");
        assert_eq!(
            exact,
            "fdb90f7df3252298c61a65c3522f1776df53bd16d8900dcf1fc8b92e155d4238"
        );
    }
}
