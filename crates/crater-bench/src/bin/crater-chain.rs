use std::time::Instant;

use crater::{
    Backend, BooleanAlgorithm, BooleanOperation, BooleanRequest, BooleanResult, BooleanStage,
    Engine, GpuEngine, Mesh, MeshInstance, Result, TopologyReport, Vec3, primitives,
};

const CHAIN_LENGTHS: [usize; 4] = [1, 3, 10, 50];

struct BenchmarkOptions {
    samples: usize,
    sample: Option<usize>,
    stages: Option<usize>,
    trace_stages: bool,
}

struct ChainFixture {
    base: Mesh,
    cutter: Mesh,
    container: Mesh,
}

impl ChainFixture {
    fn new() -> Result<Self> {
        Ok(Self {
            base: primitives::uv_sphere(1.0, 16, 8)?,
            cutter: primitives::uv_sphere(0.28, 12, 6)?,
            container: primitives::cube(3.5)?,
        })
    }

    fn stages(&self, count: usize, sample: usize) -> Vec<BooleanStage<'_>> {
        (0..count)
            .map(|stage| {
                let direction = stage_direction(stage, sample);
                match stage % 3 {
                    0 => BooleanStage::translated(
                        &self.cutter,
                        direction * 0.42,
                        BooleanOperation::Difference,
                    ),
                    1 => BooleanStage::translated(
                        &self.cutter,
                        direction * 0.91,
                        BooleanOperation::Union,
                    ),
                    _ => BooleanStage::new(&self.container, BooleanOperation::Intersection),
                }
            })
            .collect()
    }
}

#[derive(Default)]
struct LaneDistribution {
    one_shot_ms: f64,
    samples_ms: Vec<f64>,
    output_triangles: usize,
    output_volume: f64,
}

impl LaneDistribution {
    fn record(
        &mut self,
        sample: usize,
        one_shot: bool,
        elapsed_ms: f64,
        result: &BooleanResult,
    ) -> Result<()> {
        let output = result.mesh.topology_report();
        if !output.is_closed_manifold() {
            return Err(crater::Error::InvalidOutput(format!(
                "chain sample {sample} is not closed: {:#?}",
                output
            )));
        }
        if result.stats.cache.surface_materialized_hits != 0 {
            return Err(crater::Error::InvalidOutput(format!(
                "chain sample {sample} unexpectedly hit the exact-result cache"
            )));
        }
        if one_shot {
            self.one_shot_ms = elapsed_ms;
        } else {
            self.samples_ms.push(elapsed_ms);
        }
        self.output_triangles = result.mesh.triangle_count();
        self.output_volume = output.absolute_volume();
        Ok(())
    }

    fn summary(&self) -> DistributionSummary {
        DistributionSummary::new(&self.samples_ms)
    }
}

struct DistributionSummary {
    median: f64,
    p95: f64,
    p99: f64,
    mad: f64,
}

impl DistributionSummary {
    fn new(samples: &[f64]) -> Self {
        let mut ordered = samples.to_vec();
        ordered.sort_by(f64::total_cmp);
        let median = percentile(&ordered, 0.5);
        let p95 = percentile(&ordered, 0.95);
        let p99 = percentile(&ordered, 0.99);
        let mut deviations = ordered
            .iter()
            .map(|sample| (sample - median).abs())
            .collect::<Vec<_>>();
        deviations.sort_by(f64::total_cmp);
        Self {
            median,
            p95,
            p99,
            mad: percentile(&deviations, 0.5),
        }
    }
}

fn percentile(ordered: &[f64], percentile: f64) -> f64 {
    let index = ((ordered.len() as f64 * percentile).ceil() as usize)
        .saturating_sub(1)
        .min(ordered.len().saturating_sub(1));
    ordered[index]
}

fn stage_direction(stage: usize, sample: usize) -> Vec3 {
    let phase = stage as f32 * 2.399_963_1 + sample as f32 * 0.017_453_3;
    let y_seed = (stage * 37 + sample * 13) % 101;
    let y = 1.0 - 2.0 * (y_seed as f32 + 0.5) / 101.0;
    let radius = (1.0 - y * y).sqrt();
    Vec3::new(radius * phase.cos(), y, radius * phase.sin()).normalize()
}

fn request(backend: Backend) -> BooleanRequest {
    BooleanRequest {
        algorithm: BooleanAlgorithm::Surface,
        backend,
        ..BooleanRequest::default()
    }
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let options = parse_options()?;
    let fixture = ChainFixture::new()?;
    let cpu = Engine::default();
    cpu.prepare_mesh(&fixture.base);
    cpu.prepare_mesh(&fixture.cutter);
    cpu.prepare_mesh(&fixture.container);

    if options.trace_stages {
        let sample = options.sample.ok_or("--trace-stages requires --sample N")?;
        let stages = options.stages.ok_or("--trace-stages requires --stages N")?;
        return trace_cpu_stages(&cpu, &fixture, stages, sample);
    }

    let samples = options.samples;
    let gpu_materialized = GpuEngine::new_blocking()?;
    let gpu_visual = GpuEngine::new_blocking()?;
    for engine in [&gpu_materialized, &gpu_visual] {
        engine.prepare_mesh(&fixture.base);
        engine.prepare_mesh(&fixture.cutter);
        engine.prepare_mesh(&fixture.container);
    }
    let adapter = gpu_visual.adapter_info();
    println!(
        "BoolCompute exact chain benchmark · {} · {} · {samples} unique moving samples",
        adapter.name, adapter.backend
    );
    println!(
        "stages | lane          | one-shot | median | p95 | p99 | MAD | final triangles | volume"
    );

    let chain_lengths = options
        .stages
        .map_or(CHAIN_LENGTHS.to_vec(), |stages| vec![stages]);
    for count in chain_lengths {
        gpu_materialized.clear_result_cache();
        gpu_visual.clear_result_cache();
        let mut cpu_lane = LaneDistribution::default();
        let mut gpu_mesh_lane = LaneDistribution::default();
        let mut gpu_visual_lane = LaneDistribution::default();
        let sample_range = options
            .sample
            .map_or_else(|| (0..=samples).collect(), |sample| vec![sample]);
        for sample in sample_range {
            let stages = fixture.stages(count, sample);
            let one_shot = sample == 0 || options.sample.is_some();

            let started = Instant::now();
            let cpu_result = cpu.boolean_chain(&fixture.base, &stages, request(Backend::Cpu))?;
            cpu_lane.record(
                sample,
                one_shot,
                started.elapsed().as_secs_f64() * 1_000.0,
                &cpu_result,
            )?;

            let started = Instant::now();
            let gpu_resident = gpu_materialized.prepare_surface_preview_chain_instances_blocking(
                MeshInstance::new(&fixture.base),
                &stages,
                request(Backend::Auto),
            )?;
            let gpu_result = gpu_materialized.materialize_surface_preview_blocking(gpu_resident)?;
            gpu_mesh_lane.record(
                sample,
                one_shot,
                started.elapsed().as_secs_f64() * 1_000.0,
                &gpu_result,
            )?;
            validate_volume(count, sample, "GPU→CPU", &cpu_result, &gpu_result)?;

            let started = Instant::now();
            let resident = gpu_visual.prepare_surface_preview_chain_instances_blocking(
                MeshInstance::new(&fixture.base),
                &stages,
                request(Backend::Auto),
            )?;
            let elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;
            let visual_result = gpu_visual.materialize_surface_preview_blocking(resident)?;
            gpu_visual_lane.record(sample, one_shot, elapsed_ms, &visual_result)?;
            validate_volume(count, sample, "GPU Mesh", &cpu_result, &visual_result)?;
        }
        if options.sample.is_some() {
            print_exact_lane(count, "CPU Mesh", &cpu_lane);
            print_exact_lane(count, "GPU→CPU", &gpu_mesh_lane);
            print_exact_lane(count, "GPU Mesh", &gpu_visual_lane);
        } else {
            print_lane(count, "CPU Mesh", &cpu_lane);
            print_lane(count, "GPU→CPU", &gpu_mesh_lane);
            print_lane(count, "GPU Mesh", &gpu_visual_lane);
        }
    }
    Ok(())
}

fn trace_cpu_stages(
    engine: &Engine,
    fixture: &ChainFixture,
    count: usize,
    sample: usize,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let stages = fixture.stages(count, sample);
    let mut current = fixture.base.clone();
    println!(
        "BoolCompute CPU chain trace · sample {sample} · {count} stages · initial triangles {}",
        current.triangle_count()
    );
    println!(
        "stage | operation    | input triangles | output triangles | degenerate | boundary | non-manifold | orientation | volume"
    );
    let mut first_invalid = None;
    let mut previous_degenerate_triangles = 0;
    for (index, stage) in stages.iter().enumerate() {
        let input_triangles = current.triangle_count();
        let result = engine.boolean_instances(
            MeshInstance::new(&current),
            stage.operand,
            BooleanRequest {
                operation: stage.operation,
                fill_rule_b: stage.fill_rule,
                ..request(Backend::Cpu)
            },
        )?;
        let topology = result.mesh.topology_report();
        println!(
            "{:>5} | {:<12?} | {:>15} | {:>16} | {:>10} | {:>8} | {:>12} | {:>11} | {:.12}",
            index + 1,
            stage.operation,
            input_triangles,
            result.mesh.triangle_count(),
            topology.degenerate_triangles,
            topology.boundary_edges,
            topology.non_manifold_edges,
            topology.orientation_conflicts,
            topology.absolute_volume(),
        );
        if !topology_certification_matches(&result.diagnostics.output, &topology) {
            println!(
                "      certificate mismatch: certified={:#?}, audited={topology:#?}",
                result.diagnostics.output
            );
        }
        if topology.degenerate_triangles > previous_degenerate_triangles {
            print_degenerate_triangles(&result, &current);
        }
        previous_degenerate_triangles = topology.degenerate_triangles;
        if !topology.is_closed_manifold() && first_invalid.is_none() {
            first_invalid = Some((index + 1, stage.operation, topology.clone()));
        }
        current = result.mesh;
    }
    if let Some((stage, operation, topology)) = first_invalid {
        return Err(crater::Error::InvalidOutput(format!(
            "chain sample {sample} first becomes invalid at stage {stage} ({operation:?}): {topology:#?}"
        ))
        .into());
    }
    Ok(())
}

fn topology_certification_matches(certified: &TopologyReport, audited: &TopologyReport) -> bool {
    certified.vertex_count == audited.vertex_count
        && certified.triangle_count == audited.triangle_count
        && certified.degenerate_triangles == audited.degenerate_triangles
        && certified.boundary_edges == audited.boundary_edges
        && certified.non_manifold_edges == audited.non_manifold_edges
        && certified.orientation_conflicts == audited.orientation_conflicts
        && certified.unreferenced_vertices == audited.unreferenced_vertices
        && (certified.signed_volume - audited.signed_volume).abs()
            <= audited.signed_volume.abs().max(1.0) * 1.0e-12
}

fn print_degenerate_triangles(result: &BooleanResult, input_a: &Mesh) {
    for (triangle_index, &triangle) in result.mesh.triangles().iter().enumerate() {
        let [a, b, c] = triangle.map(|vertex| result.mesh.vertices()[vertex as usize]);
        let edges = [subtract(b, a), subtract(c, a), subtract(c, b)];
        let normal = cross(edges[0], edges[1]);
        let normal_squared = dot(normal, normal);
        let longest_squared = edges
            .iter()
            .map(|&edge| dot(edge, edge))
            .fold(0.0, f64::max);
        if normal_squared > longest_squared * longest_squared * 1.0e-12 {
            continue;
        }
        let provenance = result
            .triangle_provenance
            .as_ref()
            .and_then(|entries| entries.get(triangle_index));
        println!(
            "      degenerate triangle {triangle_index}: indices={triangle:?}, vertices={:?}, relative_area={:.3e}, provenance={provenance:?}",
            [a, b, c],
            normal_squared / (longest_squared * longest_squared)
        );
        if let Some(provenance) = provenance
            && provenance.operand == crater::BooleanOperand::A
            && let Some(&source_triangle) =
                input_a.triangles().get(provenance.source_triangle as usize)
        {
            let source_vertices = source_triangle.map(|vertex| input_a.vertices()[vertex as usize]);
            println!(
                "      source A triangle {}: indices={source_triangle:?}, vertices={source_vertices:?}, relative_area={:.3e}",
                provenance.source_triangle,
                relative_triangle_area(source_vertices)
            );
        }
    }
}

fn relative_triangle_area([a, b, c]: [[f32; 3]; 3]) -> f64 {
    let edges = [subtract(b, a), subtract(c, a), subtract(c, b)];
    let normal = cross(edges[0], edges[1]);
    let longest_squared = edges
        .iter()
        .map(|&edge| dot(edge, edge))
        .fold(0.0, f64::max);
    dot(normal, normal) / (longest_squared * longest_squared)
}

fn subtract(a: [f32; 3], b: [f32; 3]) -> [f64; 3] {
    [
        f64::from(a[0]) - f64::from(b[0]),
        f64::from(a[1]) - f64::from(b[1]),
        f64::from(a[2]) - f64::from(b[2]),
    ]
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

fn validate_volume(
    stages: usize,
    sample: usize,
    lane: &str,
    cpu: &BooleanResult,
    candidate: &BooleanResult,
) -> Result<()> {
    let expected = cpu.mesh.topology_report().absolute_volume();
    let actual = candidate.mesh.topology_report().absolute_volume();
    let tolerance = expected.abs().max(1.0) * 1.0e-9;
    if (actual - expected).abs() > tolerance {
        return Err(crater::Error::InvalidOutput(format!(
            "{lane} {stages}-stage sample {sample} volume {actual} differs from CPU {expected}"
        )));
    }
    Ok(())
}

fn print_lane(stages: usize, name: &str, lane: &LaneDistribution) {
    let summary = lane.summary();
    println!(
        "{stages:>6} | {name:<13} | {:>7.2} | {:>6.2} | {:>5.2} | {:>5.2} | {:>4.2} | {:>15} | {:.6}",
        lane.one_shot_ms,
        summary.median,
        summary.p95,
        summary.p99,
        summary.mad,
        lane.output_triangles,
        lane.output_volume,
    );
}

fn print_exact_lane(stages: usize, name: &str, lane: &LaneDistribution) {
    println!(
        "{stages:>6} | {name:<13} | {:>7.2} |      - |     - |     - |    - | {:>15} | {:.6}",
        lane.one_shot_ms, lane.output_triangles, lane.output_volume,
    );
}

fn parse_options() -> std::result::Result<BenchmarkOptions, Box<dyn std::error::Error>> {
    let mut arguments = std::env::args().skip(1);
    let mut samples = 11;
    let mut sample = None;
    let mut stages = None;
    let mut trace_stages = false;
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--samples" => {
                samples = arguments
                    .next()
                    .ok_or("--samples requires a value")?
                    .parse::<usize>()?;
                if samples == 0 {
                    return Err("--samples must be positive".into());
                }
            }
            "--sample" => {
                sample = Some(
                    arguments
                        .next()
                        .ok_or("--sample requires a value")?
                        .parse::<usize>()?,
                );
            }
            "--stages" => {
                let value = arguments
                    .next()
                    .ok_or("--stages requires a value")?
                    .parse::<usize>()?;
                if value == 0 {
                    return Err("--stages must be positive".into());
                }
                stages = Some(value);
            }
            "--trace-stages" => trace_stages = true,
            "--help" | "-h" => {
                println!(
                    "Usage: crater-chain [--samples N] [--sample N] [--stages N] [--trace-stages]"
                );
                std::process::exit(0);
            }
            _ => return Err(format!("unknown argument: {argument}").into()),
        }
    }
    Ok(BenchmarkOptions {
        samples,
        sample,
        stages,
        trace_stages,
    })
}
