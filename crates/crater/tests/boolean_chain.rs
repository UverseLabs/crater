#[cfg(feature = "gpu-core")]
use approx::assert_relative_eq;
#[cfg(feature = "gpu-core")]
use crater::GpuEngine;
use crater::{
    Backend, BooleanAlgorithm, BooleanOperation, BooleanRequest, BooleanStage, Engine, Mesh,
    MeshInstance, Result, Vec3, primitives,
};

const CHAIN_LENGTHS: [usize; 4] = [1, 3, 10, 50];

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

    fn stages(&self, count: usize) -> Vec<BooleanStage<'_>> {
        self.stages_for_sample(count, 0)
    }

    fn stages_for_sample(&self, count: usize, sample: usize) -> Vec<BooleanStage<'_>> {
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

fn stage_direction(stage: usize, sample: usize) -> Vec3 {
    let phase = stage as f32 * 2.399_963_1 + sample as f32 * 0.017_453_3;
    let y_seed = (stage * 37 + sample * 13) % 101;
    let y = 1.0 - 2.0 * (y_seed as f32 + 0.5) / 101.0;
    let radius = (1.0 - y * y).sqrt();
    Vec3::new(radius * phase.cos(), y, radius * phase.sin()).normalize()
}

#[test]
fn fifty_stage_moving_sample_26_remains_watertight_at_every_stage() -> Result<()> {
    let fixture = ChainFixture::new()?;
    let engine = Engine::default();
    let stages = fixture.stages_for_sample(50, 26);
    let mut current = fixture.base.clone();

    for (stage_index, stage) in stages.iter().enumerate() {
        let result = engine.boolean_instances(
            MeshInstance::new(&current),
            stage.operand,
            BooleanRequest {
                operation: stage.operation,
                fill_rule_b: stage.fill_rule,
                ..request(Backend::Cpu)
            },
        )?;
        let audited = result.mesh.topology_report();
        assert!(
            audited.is_closed_manifold(),
            "stage {} ({:?}): {audited:#?}",
            stage_index + 1,
            stage.operation
        );
        assert_eq!(
            (
                result.diagnostics.output.vertex_count,
                result.diagnostics.output.triangle_count,
                result.diagnostics.output.degenerate_triangles,
                result.diagnostics.output.boundary_edges,
                result.diagnostics.output.non_manifold_edges,
                result.diagnostics.output.orientation_conflicts,
                result.diagnostics.output.unreferenced_vertices,
            ),
            (
                audited.vertex_count,
                audited.triangle_count,
                audited.degenerate_triangles,
                audited.boundary_edges,
                audited.non_manifold_edges,
                audited.orientation_conflicts,
                audited.unreferenced_vertices,
            ),
            "stage {} ({:?}) returned an invalid topology certificate",
            stage_index + 1,
            stage.operation
        );
        current = result.mesh;
    }
    Ok(())
}

fn request(backend: Backend) -> BooleanRequest {
    BooleanRequest {
        algorithm: BooleanAlgorithm::Surface,
        backend,
        ..BooleanRequest::default()
    }
}

fn sequential_cpu(
    engine: &Engine,
    fixture: &ChainFixture,
    stages: &[BooleanStage<'_>],
) -> Result<Mesh> {
    let mut current = fixture.base.clone();
    for stage in stages {
        current = engine
            .boolean_instances(
                MeshInstance::new(&current),
                stage.operand,
                BooleanRequest {
                    operation: stage.operation,
                    fill_rule_b: stage.fill_rule,
                    ..request(Backend::Cpu)
                },
            )?
            .mesh;
    }
    Ok(current)
}

#[test]
fn one_stage_chain_supports_union_difference_and_intersection() -> Result<()> {
    let base = primitives::cube(2.0)?;
    let operand = primitives::cube(1.5)?;
    for operation in [
        BooleanOperation::Union,
        BooleanOperation::Difference,
        BooleanOperation::Intersection,
    ] {
        let stages = [BooleanStage::translated(
            &operand,
            Vec3::new(0.55, 0.15, -0.2),
            operation,
        )];
        let result = Engine::default().boolean_chain(&base, &stages, request(Backend::Cpu))?;
        assert!(
            result.diagnostics.output.is_closed_manifold(),
            "{operation:?}: {:#?}",
            result.diagnostics.output
        );
        assert!(result.mesh.triangle_count() > 0, "{operation:?}");
    }
    Ok(())
}

#[test]
fn exact_cpu_chain_matches_explicit_staging_for_1_3_10_and_50_operations() -> Result<()> {
    let fixture = ChainFixture::new()?;
    for count in CHAIN_LENGTHS {
        let stages = fixture.stages(count);
        let explicit = sequential_cpu(&Engine::default(), &fixture, &stages)?;
        let fused =
            Engine::default().boolean_chain(&fixture.base, &stages, request(Backend::Cpu))?;
        assert_eq!(fused.mesh.vertices(), explicit.vertices(), "{count} stages");
        assert_eq!(
            fused.mesh.triangles(),
            explicit.triangles(),
            "{count} stages"
        );
        assert!(
            fused.diagnostics.output.is_closed_manifold(),
            "{count} stages: {:#?}",
            fused.diagnostics.output
        );
        assert_eq!(
            fused.stats.input_triangles,
            fixture.base.triangle_count()
                + stages
                    .iter()
                    .map(|stage| stage.operand.mesh.triangle_count())
                    .sum::<usize>()
        );
    }
    Ok(())
}

#[test]
fn boolean_chain_rejects_an_empty_stage_list() -> Result<()> {
    let base = primitives::cube(1.0)?;
    let error = Engine::default()
        .boolean_chain(&base, &[], request(Backend::Cpu))
        .expect_err("empty chain must be rejected");
    assert!(error.to_string().contains("at least one stage"));
    Ok(())
}

#[test]
#[cfg(feature = "gpu-core")]
#[ignore = "manual WebGPU exact-chain regression"]
fn gpu_materialized_and_gpu_resident_chains_match_cpu_at_all_depths() -> Result<()> {
    let fixture = ChainFixture::new()?;
    let gpu = GpuEngine::new_blocking()?;
    for count in CHAIN_LENGTHS {
        let stages = fixture.stages(count);
        let cpu = Engine::default().boolean_chain(&fixture.base, &stages, request(Backend::Cpu))?;
        let forced_gpu =
            gpu.boolean_chain_blocking(&fixture.base, &stages, request(Backend::Gpu))?;
        assert!(forced_gpu.diagnostics.output.is_closed_manifold());
        assert_relative_eq!(
            forced_gpu.diagnostics.output.absolute_volume(),
            cpu.diagnostics.output.absolute_volume(),
            epsilon = 1.0e-9,
            max_relative = 1.0e-9
        );

        let adaptive =
            gpu.boolean_chain_blocking(&fixture.base, &stages, request(Backend::Auto))?;
        assert!(adaptive.diagnostics.output.is_closed_manifold());
        assert_relative_eq!(
            adaptive.diagnostics.output.absolute_volume(),
            cpu.diagnostics.output.absolute_volume(),
            epsilon = 1.0e-9,
            max_relative = 1.0e-9
        );

        gpu.clear_result_cache();
        let resident = gpu.prepare_surface_preview_chain_instances_blocking(
            MeshInstance::new(&fixture.base),
            &stages,
            request(Backend::Auto),
        )?;
        assert_eq!(resident.triangle_count(), cpu.mesh.triangle_count());
        let resident = gpu.materialize_surface_preview_blocking(resident)?;
        assert!(resident.diagnostics.output.is_closed_manifold());
        assert_relative_eq!(
            resident.diagnostics.output.absolute_volume(),
            cpu.diagnostics.output.absolute_volume(),
            epsilon = 1.0e-9,
            max_relative = 1.0e-9
        );
    }
    Ok(())
}
