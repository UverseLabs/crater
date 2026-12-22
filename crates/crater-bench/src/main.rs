use std::cmp::Ordering;
use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use crater::primitives::{deformed_sphere, uv_sphere};
use crater::{
    Backend, BooleanAlgorithm, BooleanOperation, BooleanRequest, BooleanResult, Engine, GpuEngine,
    GpuMeshPatchSession, GpuReadbackPath, Mat4, Mesh, MeshInstance, Result, Vec3,
};
use crater_bench::workload::resident_translation;
use serde::Serialize;

mod gltf_mesh;

const DEFAULT_CUTTER_SEGMENTS: u32 = 160;
const DEFAULT_CUTTER_RINGS: u32 = 96;

#[derive(Clone, Copy, Debug)]
enum Scale {
    Small,
    Medium,
    Huge,
    Giant,
}

impl Scale {
    fn parse(value: &str) -> Option<Self> {
        match value {
            "small" => Some(Self::Small),
            "medium" => Some(Self::Medium),
            "huge" => Some(Self::Huge),
            "giant" => Some(Self::Giant),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Small => "small",
            Self::Medium => "medium",
            Self::Huge => "huge",
            Self::Giant => "giant",
        }
    }

    fn fixture(self) -> ScaleFixture {
        match self {
            Self::Small => ScaleFixture {
                segments: 32,
                rings: 16,
                resolution: 32,
            },
            Self::Medium => ScaleFixture {
                segments: 160,
                rings: 96,
                resolution: 64,
            },
            Self::Huge => ScaleFixture {
                segments: 512,
                rings: 512,
                resolution: 128,
            },
            Self::Giant => ScaleFixture {
                segments: 1_152,
                rings: 1_152,
                resolution: 192,
            },
        }
    }
}

#[derive(Clone, Copy)]
struct ScaleFixture {
    segments: u32,
    rings: u32,
    resolution: u32,
}

#[derive(Debug)]
struct Cli {
    scales: Vec<Scale>,
    mesh_a: Option<PathBuf>,
    fixture_label: Option<String>,
    fixture_resolution: Option<u32>,
    fixture_cutter_radius: Option<f32>,
    cutter_translation: Option<Vec3>,
    exact_position_weld: bool,
    backends: Vec<Backend>,
    algorithm: BooleanAlgorithm,
    iterations: usize,
    moving_poses: bool,
    moving_pose_index: Option<usize>,
    output: Option<PathBuf>,
    export_fixtures: Option<PathBuf>,
    resident_ticks: usize,
    gpu_difference_region_dispatch: bool,
    gpu_surface_cell_mask: bool,
    gpu_compact_surface_readback: bool,
    gpu_compact_surface_ab: bool,
    gpu_partial_update_ab: bool,
    gpu_render_mesh_ab: bool,
    gpu_surface_preview_moving: bool,
    gpu_preview_fast_ab: bool,
    gpu_preview_triangle_soup_ab: bool,
    bvh_build_ab: bool,
    gpu_bvh_leaf_triangle_packing: bool,
    gpu_surface_pair_adaptive_capacity: bool,
    gpu_bvh_leaf_triangle_ab: bool,
    gpu_direct_mapped_extraction: bool,
    parallel_extraction: bool,
    parallel_validation: bool,
    surface_region_classification: bool,
}

#[derive(Serialize)]
struct FixtureManifest {
    schema: u32,
    generator: &'static str,
    operation: &'static str,
    b_vertex_frame: &'static str,
    cutter_translation: [f32; 3],
    cases: Vec<FixtureCase>,
}

#[derive(Serialize)]
struct FixtureCase {
    scale: String,
    fixture_kind: String,
    resolution: u32,
    a: String,
    b: String,
    a_fingerprint: String,
    b_local_fingerprint: String,
    b_baked_fingerprint: String,
    input_vertices: usize,
    input_triangles: usize,
    a_closed_manifold: bool,
    b_closed_manifold: bool,
    bounding_box: FixtureBounds,
}

#[derive(Serialize)]
struct FixtureBounds {
    min: [f32; 3],
    max: [f32; 3],
}

#[derive(Serialize)]
struct BenchmarkReport {
    schema: u32,
    git_commit: String,
    binary_source_state: String,
    rustc: String,
    os: String,
    architecture: String,
    adapter: AdapterReport,
    iterations: usize,
    moving_poses: bool,
    moving_pose_index: Option<usize>,
    moving_pose_count: usize,
    algorithm: &'static str,
    resident_ticks: usize,
    gpu_difference_region_dispatch: bool,
    gpu_surface_cell_mask: bool,
    gpu_compact_surface_readback: bool,
    gpu_surface_pair_adaptive_capacity: bool,
    gpu_direct_mapped_extraction: bool,
    parallel_extraction: bool,
    parallel_validation: bool,
    surface_region_classification: bool,
    cases: Vec<CaseReport>,
}

#[derive(Serialize)]
struct SurfacePreviewMovingReport {
    schema: u32,
    protocol: &'static str,
    git_commit: String,
    binary_source_state: String,
    rustc: String,
    os: String,
    architecture: String,
    adapter: AdapterReport,
    iterations: usize,
    moving_pose_index: Option<usize>,
    moving_pose_count: usize,
    surface_region_classification: bool,
    gpu_surface_pair_adaptive_capacity: bool,
    cases: Vec<SurfacePreviewMovingCase>,
}

#[derive(Serialize)]
struct SurfacePreviewMovingCase {
    scale: String,
    fixture_kind: String,
    operation: &'static str,
    resolution: u32,
    input_vertices: usize,
    input_triangles: usize,
    input_a: InputMeshReport,
    input_b: InputMeshReport,
    input_preparation: InputPreparationReport,
    one_shot: RunSample,
    moving: RunSummary,
    moving_pose_result_hits: u64,
}

#[derive(Serialize)]
struct CompactSurfaceAbReport {
    schema: u32,
    protocol: &'static str,
    git_commit: String,
    binary_source_state: String,
    rustc: String,
    os: String,
    architecture: String,
    adapter: AdapterReport,
    warmups: usize,
    iterations: usize,
    cases: Vec<CompactSurfaceAbCase>,
}

#[derive(Serialize)]
struct CompactSurfaceAbCase {
    scale: String,
    fixture_kind: String,
    resolution: u32,
    input_triangles: usize,
    input_a: InputMeshReport,
    input_b: InputMeshReport,
    control: ResidentMaterializationSummary,
    candidate: ResidentMaterializationSummary,
    candidate_speedup: f64,
    median_delta_ms: f64,
    median_delta_percent: f64,
    combined_mad_ms: f64,
    clears_combined_mad: bool,
    copied_byte_reduction_percent: f64,
    output_triangles: usize,
    output_volume: f64,
    exact_positions_and_indices: bool,
    closed_manifold: bool,
}

#[derive(Serialize)]
struct PartialUpdateAbReport {
    schema: u32,
    protocol: &'static str,
    git_commit: String,
    binary_source_state: String,
    rustc: String,
    os: String,
    architecture: String,
    adapter: AdapterReport,
    warmups: usize,
    iterations: usize,
    cases: Vec<PartialUpdateAbCase>,
}

#[derive(Serialize)]
struct PartialUpdateAbCase {
    scale: String,
    fixture_kind: String,
    resolution: u32,
    input_triangles: usize,
    full_materialization: ResidentMaterializationSummary,
    incremental_patch: PartialUpdateSummary,
    candidate_speedup: f64,
    median_delta_ms: f64,
    median_delta_percent: f64,
    combined_mad_ms: f64,
    clears_combined_mad: bool,
    median_copied_byte_reduction_percent: f64,
    output_triangles: usize,
    output_volume: f64,
    exact_reconstructed_mesh: bool,
    closed_manifold: bool,
}

#[derive(Clone, Serialize)]
struct PartialUpdateSample {
    total_ms: f64,
    transfer_ms: f64,
    patch_ms: f64,
    copied_bytes: usize,
    full_field_bytes: usize,
    updated_cells: usize,
    removed_cells: usize,
    active_cells: usize,
}

#[derive(Serialize)]
struct PartialUpdateSummary {
    median_total_ms: f64,
    p95_total_ms: f64,
    mad_total_ms: f64,
    median_transfer_ms: f64,
    median_patch_ms: f64,
    median_copied_bytes: usize,
    full_field_bytes: usize,
    median_updated_cells: usize,
    median_removed_cells: usize,
    active_cells: usize,
    samples: Vec<PartialUpdateSample>,
}

#[derive(Serialize)]
struct RenderMeshAbReport {
    schema: u32,
    protocol: &'static str,
    git_commit: String,
    binary_source_state: String,
    rustc: String,
    os: String,
    architecture: String,
    adapter: AdapterReport,
    warmups: usize,
    iterations: usize,
    cases: Vec<RenderMeshAbCase>,
}

#[derive(Serialize)]
struct RenderMeshAbCase {
    scale: String,
    fixture_kind: String,
    resolution: u32,
    input_triangles: usize,
    input_a: InputMeshReport,
    input_b: InputMeshReport,
    materialized_cpu: RenderTimingSummary,
    resident_gpu_render: RenderTimingSummary,
    render_ready_speedup: f64,
    median_delta_ms: f64,
    median_delta_percent: f64,
    combined_mad_ms: f64,
    clears_combined_mad: bool,
    exact_vertex_count: bool,
    exact_triangle_count: bool,
    quality_gate_closed_manifold: bool,
    quality_gate_relative_volume_error: f64,
}

#[derive(Serialize)]
struct PreviewFastAbReport {
    schema: u32,
    protocol: &'static str,
    git_commit: String,
    binary_source_state: String,
    rustc: String,
    os: String,
    architecture: String,
    adapter: AdapterReport,
    warmups: usize,
    iterations: usize,
    cases: Vec<PreviewFastAbCase>,
}

#[derive(Serialize)]
struct PreviewFastAbCase {
    scale: String,
    fixture_kind: String,
    resolution: u32,
    input_triangles: usize,
    stable_order: RenderTimingSummary,
    fast_preview: RenderTimingSummary,
    fast_path_speedup: f64,
    median_delta_ms: f64,
    median_delta_percent: f64,
    combined_mad_ms: f64,
    clears_combined_mad: bool,
    exact_vertex_count: bool,
    exact_triangle_count: bool,
    quality_gate_closed_manifold: bool,
    quality_gate_relative_volume_error: f64,
}

#[derive(Serialize)]
struct PreviewTriangleSoupAbReport {
    schema: u32,
    protocol: &'static str,
    git_commit: String,
    binary_source_state: String,
    rustc: String,
    os: String,
    architecture: String,
    adapter: AdapterReport,
    warmups: usize,
    iterations: usize,
    ticks_per_sample: usize,
    cases: Vec<PreviewTriangleSoupAbCase>,
}

#[derive(Serialize)]
struct PreviewTriangleSoupAbCase {
    scale: String,
    fixture_kind: String,
    resolution: u32,
    input_triangles: usize,
    welded_preview: RenderTimingSummary,
    triangle_soup_preview: RenderTimingSummary,
    control_triangle_soup: bool,
    candidate_triangle_soup: bool,
    candidate_speedup: f64,
    median_delta_ms: f64,
    median_delta_percent: f64,
    combined_mad_ms: f64,
    clears_combined_mad: bool,
    exact_canonical_geometry: bool,
    exact_triangle_count: bool,
    quality_gate_closed_manifold: bool,
    quality_gate_relative_volume_error: f64,
}

#[derive(Serialize)]
struct BvhBuildAbReport {
    schema: u32,
    protocol: &'static str,
    git_commit: String,
    binary_source_state: String,
    rustc: String,
    os: String,
    architecture: String,
    warmups: usize,
    iterations: usize,
    cases: Vec<BvhBuildAbCase>,
}

#[derive(Serialize)]
struct BvhBuildAbCase {
    scale: String,
    fixture_kind: String,
    input_triangles: usize,
    input_a: InputMeshReport,
    input_b: InputMeshReport,
    recursive_full_sort: BvhBuildSummary,
    parallel_morton: BvhBuildSummary,
    candidate_speedup: f64,
    median_delta_ms: f64,
    median_delta_percent: f64,
    combined_mad_ms: f64,
    clears_combined_mad: bool,
    quality_gate_empty_disjoint_intersection: bool,
}

#[derive(Clone, Serialize)]
struct BvhBuildSample {
    prepare_ms: f64,
    total_ms: f64,
    bvh_misses: u64,
}

#[derive(Serialize)]
struct BvhBuildSummary {
    median_prepare_ms: f64,
    p95_prepare_ms: f64,
    mad_prepare_ms: f64,
    samples: Vec<BvhBuildSample>,
}

#[derive(Serialize)]
struct LeafTriangleAbReport {
    schema: u32,
    protocol: &'static str,
    git_commit: String,
    binary_source_state: String,
    rustc: String,
    os: String,
    architecture: String,
    adapter: AdapterReport,
    warmups: usize,
    iterations: usize,
    cases: Vec<LeafTriangleAbCase>,
}

#[derive(Serialize)]
struct LeafTriangleAbCase {
    scale: String,
    fixture_kind: String,
    resolution: u32,
    input_triangles: usize,
    indexed_scene: ColdFieldSummary,
    leaf_packed_scene: ColdFieldSummary,
    candidate_speedup: f64,
    median_delta_ms: f64,
    median_delta_percent: f64,
    combined_mad_ms: f64,
    clears_combined_mad: bool,
    scene_byte_reduction: usize,
    scene_byte_reduction_percent: f64,
    output_triangles: usize,
    output_volume: f64,
    exact_positions_and_indices: bool,
    closed_manifold: bool,
}

#[derive(Clone, Serialize)]
struct ColdFieldSample {
    total_ms: f64,
    dispatch_ms: f64,
    overhead_ms: f64,
    gpu_scene_bytes: usize,
    gpu_field_bytes: usize,
    output_triangles: usize,
    output_volume: f64,
}

#[derive(Serialize)]
struct ColdFieldSummary {
    median_total_ms: f64,
    p95_total_ms: f64,
    mad_total_ms: f64,
    median_dispatch_ms: f64,
    median_overhead_ms: f64,
    gpu_scene_bytes: usize,
    gpu_field_bytes: usize,
    samples: Vec<ColdFieldSample>,
}

#[derive(Clone, Serialize)]
struct RenderTimingSample {
    total_ms: f64,
    active_surface_cells: Option<usize>,
    vertices: usize,
    triangles: usize,
    capacity_overflow: bool,
}

#[derive(Serialize)]
struct RenderTimingSummary {
    median_total_ms: f64,
    p95_total_ms: f64,
    mad_total_ms: f64,
    samples: Vec<RenderTimingSample>,
}

#[derive(Serialize)]
struct AdapterReport {
    name: String,
    backend: String,
    device_type: String,
    driver: String,
    driver_info: String,
    timestamp_queries: bool,
}

#[derive(Serialize)]
struct CaseReport {
    scale: String,
    fixture_kind: String,
    operation: String,
    resolution: u32,
    cutter_translation: [f32; 3],
    input_vertices: usize,
    input_triangles: usize,
    input_a: InputMeshReport,
    input_b: InputMeshReport,
    backend_requested: String,
    backend_selected: String,
    input_preparation: InputPreparationReport,
    cold: RunSample,
    warm: RunSummary,
    resident_gpu: Option<ResidentGpuReport>,
}

#[derive(Serialize)]
struct InputPreparationReport {
    total_ms: f64,
    cpu_ms: f64,
    cache_hits: u64,
    cache_misses: u64,
    resident_bytes: usize,
    entry_count: usize,
    gpu_scene_hit: Option<bool>,
    gpu_resident_bytes: usize,
    gpu_entry_count: usize,
}

#[derive(Serialize)]
struct InputMeshReport {
    vertices: usize,
    triangles: usize,
    fingerprint: String,
    closed_manifold: bool,
    boundary_edges: usize,
    non_manifold_edges: usize,
    orientation_conflicts: usize,
    degenerate_triangles: usize,
}

enum FixtureSpec {
    Procedural(Scale),
    RealGltf {
        path: PathBuf,
        label: String,
        resolution: u32,
        cutter_radius: f32,
        exact_position_weld: bool,
    },
}

struct PreparedFixture {
    label: String,
    kind: &'static str,
    resolution: u32,
    a: Mesh,
    b: Mesh,
    cutter_translation: Vec3,
}

#[derive(Serialize)]
struct ResidentGpuReport {
    warm_ticks: usize,
    cold: ResidentTickSample,
    warm: ResidentTickSummary,
    final_cutter_translation: [f32; 3],
    final_materialization_incremental_ms: f64,
    final_output_triangles: usize,
    final_output_volume: f64,
    final_output_closed_manifold: bool,
    materialization: ResidentMaterializationSummary,
    projected_materialize_every_tick_total_ms: f64,
    deferred_session_total_ms: f64,
    deferred_amortized_ms_per_tick: f64,
    projected_speedup: f64,
}

#[derive(Clone, Serialize)]
struct ResidentMaterializationSample {
    incremental_total_ms: f64,
    incremental_transfer_ms: Option<f64>,
    extraction_ms: f64,
    validation_ms: f64,
    output_triangles: usize,
    output_volume: f64,
    output_closed_manifold: bool,
    readback_path: Option<&'static str>,
    active_surface_cells: Option<usize>,
    surface_capacity: Option<usize>,
    copied_bytes: Option<usize>,
}

#[derive(Serialize)]
struct ResidentMaterializationSummary {
    iterations: usize,
    median_total_ms: f64,
    p95_total_ms: f64,
    mad_total_ms: f64,
    median_transfer_ms: Option<f64>,
    median_extraction_ms: f64,
    median_validation_ms: f64,
    samples: Vec<ResidentMaterializationSample>,
}

#[derive(Clone, Serialize)]
struct ResidentTickSample {
    profiled: bool,
    total_ms: f64,
    prepare_ms: f64,
    dispatch_ms: f64,
    kernel_ms: Option<f64>,
    overhead_ms: f64,
    bvh_hits: u64,
    bvh_misses: u64,
    gpu_scene_hits: u64,
    gpu_scene_misses: u64,
    gpu_field_hits: u64,
    gpu_field_misses: u64,
    gpu_scratch_hits: u64,
    gpu_scratch_misses: u64,
    gpu_scratch_resident_bytes: usize,
    gpu_scratch_entry_count: usize,
}

#[derive(Serialize)]
struct ResidentTickSummary {
    median_total_ms: f64,
    p95_total_ms: f64,
    mad_total_ms: f64,
    median_prepare_ms: f64,
    median_dispatch_ms: f64,
    median_kernel_ms: Option<f64>,
    median_overhead_ms: f64,
    actual_total_ms: f64,
    samples: Vec<ResidentTickSample>,
}

#[derive(Clone, Serialize)]
struct RunSample {
    total_ms: f64,
    prepare_ms: f64,
    field_ms: f64,
    kernel_ms: Option<f64>,
    transfer_ms: Option<f64>,
    extraction_ms: f64,
    validation_ms: f64,
    output_triangles: usize,
    output_volume: f64,
    output_closed_manifold: bool,
    output_boundary_edges: usize,
    output_non_manifold_edges: usize,
    output_orientation_conflicts: usize,
    output_degenerate_triangles: usize,
    bvh_hits: u64,
    bvh_misses: u64,
    gpu_scene_hits: u64,
    gpu_scene_misses: u64,
    gpu_resident_bytes: usize,
    gpu_entry_count: usize,
    gpu_field_hits: u64,
    gpu_field_misses: u64,
    gpu_field_resident_bytes: usize,
    gpu_field_entry_count: usize,
    gpu_scratch_hits: u64,
    gpu_scratch_misses: u64,
    gpu_scratch_resident_bytes: usize,
    gpu_scratch_entry_count: usize,
    surface_preview_plan_hits: u64,
    surface_preview_plan_misses: u64,
    surface_preview_plan_resident_bytes: usize,
    surface_preview_plan_entry_count: usize,
    surface_materialized_hits: u64,
    surface_materialized_misses: u64,
}

#[derive(Serialize)]
struct RunSummary {
    median_total_ms: f64,
    p95_total_ms: f64,
    p99_total_ms: f64,
    mad_total_ms: f64,
    median_prepare_ms: f64,
    median_field_ms: f64,
    median_kernel_ms: Option<f64>,
    median_transfer_ms: Option<f64>,
    median_extraction_ms: f64,
    median_validation_ms: f64,
    output_triangles: usize,
    output_volume: f64,
    output_closed_manifold: bool,
    samples: Vec<RunSample>,
}

fn main() {
    if let Err(error) = run() {
        eprintln!("crater-bench: {error}");
        std::process::exit(1);
    }
}

fn run() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let runtime_source_state = repository_source_state();
    let binary_source_state = env!("CRATER_BINARY_SOURCE_STATE");
    if runtime_source_state != binary_source_state {
        return Err(format!(
            "benchmark binary/source mismatch: binary={binary_source_state}, checkout={runtime_source_state}; rebuild with `cargo run --release -p crater-bench -- ...`"
        )
        .into());
    }
    let cli = parse_cli()?;
    let fixture_specs = selected_fixture_specs(&cli);
    if let Some(directory) = cli.export_fixtures.as_deref() {
        export_fixtures(directory, &fixture_specs, &cli)?;
        return Ok(());
    }
    if cli.gpu_compact_surface_ab {
        return run_compact_surface_ab(&cli, &fixture_specs, binary_source_state);
    }
    if cli.gpu_partial_update_ab {
        return run_partial_update_ab(&cli, &fixture_specs, binary_source_state);
    }
    if cli.gpu_render_mesh_ab {
        return run_render_mesh_ab(&cli, &fixture_specs, binary_source_state);
    }
    if cli.gpu_surface_preview_moving {
        return run_surface_preview_moving(&cli, &fixture_specs, binary_source_state);
    }
    if cli.gpu_preview_fast_ab {
        return run_preview_fast_ab(&cli, &fixture_specs, binary_source_state);
    }
    if cli.gpu_preview_triangle_soup_ab {
        return run_preview_triangle_soup_ab(&cli, &fixture_specs, binary_source_state);
    }
    if cli.bvh_build_ab {
        return run_bvh_build_ab(&cli, &fixture_specs, binary_source_state);
    }
    if cli.gpu_bvh_leaf_triangle_ab {
        return run_leaf_triangle_ab(&cli, &fixture_specs, binary_source_state);
    }
    let engine = GpuEngine::builder()
        .gpu_difference_region_dispatch(cli.gpu_difference_region_dispatch)
        .gpu_surface_cell_mask(cli.gpu_surface_cell_mask)
        .gpu_compact_surface_readback(cli.gpu_compact_surface_readback)
        .gpu_direct_mapped_extraction(cli.gpu_direct_mapped_extraction)
        .gpu_bvh_leaf_triangle_packing(cli.gpu_bvh_leaf_triangle_packing)
        .gpu_surface_pair_adaptive_capacity(cli.gpu_surface_pair_adaptive_capacity)
        .parallel_extraction(cli.parallel_extraction)
        .parallel_validation(cli.parallel_validation)
        .surface_region_classification(cli.surface_region_classification)
        .build_blocking()?;
    let adapter = engine.adapter_info().clone();
    eprintln!(
        "BoolCompute A/B on {} ({}, timestamps={})",
        adapter.name, adapter.backend, adapter.timestamp_queries
    );

    let mut cases = Vec::new();
    for fixture_spec in &fixture_specs {
        let fixture = prepare_fixture(fixture_spec, &cli)?;
        for backend in cli.backends.iter().copied() {
            engine.clear_cache();
            let input_preparation =
                prepare_inputs(&engine, &fixture.a, &fixture.b, backend, cli.algorithm)?;
            let cold = run_sample(
                &engine,
                &fixture.a,
                &fixture.b,
                fixture.cutter_translation,
                fixture.resolution,
                backend,
                cli.algorithm,
            )?;
            let selected = cold.backend_selected;
            let pose_indices = cli.moving_pose_index.map_or_else(
                || (1..=cli.iterations).collect::<Vec<_>>(),
                |index| vec![index],
            );
            let mut warm_samples = Vec::with_capacity(pose_indices.len());
            for pose_index in pose_indices {
                let cutter_translation = if cli.moving_poses {
                    resident_translation(fixture.cutter_translation, pose_index, cli.iterations)
                } else {
                    fixture.cutter_translation
                };
                if cli.moving_pose_index.is_some() {
                    eprintln!(
                        "running moving pose {pose_index}/{} at [{:.9}, {:.9}, {:.9}]",
                        cli.iterations,
                        cutter_translation.x,
                        cutter_translation.y,
                        cutter_translation.z,
                    );
                }
                let measured = run_sample(
                    &engine,
                    &fixture.a,
                    &fixture.b,
                    cutter_translation,
                    fixture.resolution,
                    backend,
                    cli.algorithm,
                )
                .map_err(|error| {
                    std::io::Error::other(format!(
                        "{} backend {} measured pose {pose_index}/{} at [{:.9}, {:.9}, {:.9}] failed: {error}",
                        fixture.label,
                        backend_name(backend),
                        cli.iterations,
                        cutter_translation.x,
                        cutter_translation.y,
                        cutter_translation.z,
                    ))
                })?;
                warm_samples.push(measured.sample);
            }
            let summary = summarize(warm_samples);
            let resident_gpu = if backend == Backend::Gpu && cli.resident_ticks > 0 {
                Some(run_resident_suite(
                    &engine,
                    &fixture,
                    cli.resident_ticks,
                    cli.iterations,
                    &cold.sample,
                    &summary,
                )?)
            } else {
                None
            };
            let record = CaseReport {
                scale: fixture.label.clone(),
                fixture_kind: fixture.kind.to_owned(),
                operation: "difference".to_owned(),
                resolution: fixture.resolution,
                cutter_translation: fixture.cutter_translation.to_array(),
                input_vertices: fixture.a.vertex_count() + fixture.b.vertex_count(),
                input_triangles: fixture.a.triangle_count() + fixture.b.triangle_count(),
                input_a: input_mesh_report(&fixture.a),
                input_b: input_mesh_report(&fixture.b),
                backend_requested: backend_name(backend).to_owned(),
                backend_selected: backend_name(selected).to_owned(),
                input_preparation,
                cold: cold.sample,
                warm: summary,
                resident_gpu,
            };
            println!(
                "{:<7} {:<8}->{:<4} {:>9} tris  prepare {:>9.3} ms  one-shot {:>9.3} ms  warm {:>9.3} ms  kernel {:>9}",
                record.scale,
                record.backend_requested,
                record.backend_selected,
                record.input_triangles,
                record.input_preparation.total_ms,
                record.cold.total_ms,
                record.warm.median_total_ms,
                record
                    .warm
                    .median_kernel_ms
                    .map(|value| format!("{value:.3} ms"))
                    .unwrap_or_else(|| "—".to_owned()),
            );
            if let Some(resident) = &record.resident_gpu {
                println!(
                    "         resident {:>5} ticks  {:>9.3} ms/tick  materialize {:>9.3} ms  deferred session {:>10.3} ms  projected {:>6.2}×",
                    resident.warm_ticks,
                    resident.warm.median_total_ms,
                    resident.materialization.median_total_ms,
                    resident.deferred_session_total_ms,
                    resident.projected_speedup,
                );
            }
            cases.push(record);
        }
    }

    let report = BenchmarkReport {
        schema: 20,
        git_commit: command_output("git", &["rev-parse", "HEAD"]),
        binary_source_state: binary_source_state.to_owned(),
        rustc: command_output("rustc", &["--version"]),
        os: os_description(),
        architecture: env::consts::ARCH.to_owned(),
        adapter: AdapterReport {
            name: adapter.name,
            backend: adapter.backend,
            device_type: adapter.device_type,
            driver: adapter.driver,
            driver_info: adapter.driver_info,
            timestamp_queries: adapter.timestamp_queries,
        },
        iterations: if cli.moving_pose_index.is_some() {
            1
        } else {
            cli.iterations
        },
        moving_poses: cli.moving_poses,
        moving_pose_index: cli.moving_pose_index,
        moving_pose_count: cli.iterations,
        algorithm: match cli.algorithm {
            BooleanAlgorithm::Surface => "surface",
            BooleanAlgorithm::Field => "field",
        },
        resident_ticks: cli.resident_ticks,
        gpu_difference_region_dispatch: cli.gpu_difference_region_dispatch,
        gpu_surface_cell_mask: cli.gpu_surface_cell_mask,
        gpu_compact_surface_readback: cli.gpu_compact_surface_readback,
        gpu_surface_pair_adaptive_capacity: cli.gpu_surface_pair_adaptive_capacity,
        gpu_direct_mapped_extraction: cli.gpu_direct_mapped_extraction,
        parallel_extraction: cli.parallel_extraction,
        parallel_validation: cli.parallel_validation,
        surface_region_classification: cli.surface_region_classification,
        cases,
    };
    let json = serde_json::to_string_pretty(&report)?;
    if let Some(output) = cli.output {
        if let Some(parent) = output.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&output, format!("{json}\n"))?;
        eprintln!("wrote {}", output.display());
    } else {
        println!("{json}");
    }
    Ok(())
}

fn run_surface_preview_moving(
    cli: &Cli,
    fixture_specs: &[FixtureSpec],
    binary_source_state: &str,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    if cli.algorithm != BooleanAlgorithm::Surface {
        return Err("--gpu-surface-preview-moving requires --algorithm surface".into());
    }
    let engine = GpuEngine::builder()
        .gpu_bvh_leaf_triangle_packing(cli.gpu_bvh_leaf_triangle_packing)
        .gpu_surface_pair_adaptive_capacity(cli.gpu_surface_pair_adaptive_capacity)
        .surface_region_classification(cli.surface_region_classification)
        .build_blocking()?;
    let adapter = engine.adapter_info().clone();
    eprintln!(
        "BoolCompute moving Surface preview on {} ({})",
        adapter.name, adapter.backend
    );
    let request = BooleanRequest {
        algorithm: BooleanAlgorithm::Surface,
        operation: BooleanOperation::Difference,
        backend: Backend::Gpu,
        ..BooleanRequest::default()
    };
    let mut cases = Vec::with_capacity(fixture_specs.len());
    for fixture_spec in fixture_specs {
        let fixture = prepare_fixture(fixture_spec, cli)?;
        engine.clear_cache();
        let input_preparation = prepare_inputs(
            &engine,
            &fixture.a,
            &fixture.b,
            Backend::Gpu,
            BooleanAlgorithm::Surface,
        )?;
        let one_shot =
            run_surface_preview_sample(&engine, &fixture, fixture.cutter_translation, request)?;
        let pose_indices = cli.moving_pose_index.map_or_else(
            || (1..=cli.iterations).collect::<Vec<_>>(),
            |index| vec![index],
        );
        let mut moving_samples = Vec::with_capacity(pose_indices.len());
        for pose_index in pose_indices {
            let translation =
                resident_translation(fixture.cutter_translation, pose_index, cli.iterations);
            if cli.moving_pose_index.is_some() {
                eprintln!(
                    "running Surface preview pose {pose_index}/{} at [{:.9}, {:.9}, {:.9}]",
                    cli.iterations, translation.x, translation.y, translation.z,
                );
            }
            let sample = run_surface_preview_sample(&engine, &fixture, translation, request)
                .map_err(|error| -> Box<dyn std::error::Error> {
                    format!(
                        "{} moving Surface preview pose {pose_index}/{} at [{:.9}, {:.9}, {:.9}] failed: {error}",
                        fixture.label,
                        cli.iterations,
                        translation.x,
                        translation.y,
                        translation.z,
                    )
                    .into()
                })?;
            if sample.surface_preview_plan_hits != 0 || sample.surface_preview_plan_misses != 1 {
                return Err(format!(
                    "{} moving Surface preview pose {pose_index} reused an exact result: hits={} misses={}",
                    fixture.label,
                    sample.surface_preview_plan_hits,
                    sample.surface_preview_plan_misses,
                )
                .into());
            }
            moving_samples.push(sample);
        }
        let moving_pose_result_hits = moving_samples
            .iter()
            .map(|sample| sample.surface_preview_plan_hits)
            .sum();
        let moving = summarize(moving_samples);
        eprintln!(
            "{:<10} preview one-shot {:>9.3} ms  moving {:>9.3} ms  p95 {:>9.3} ms  hits {}",
            fixture.label,
            one_shot.total_ms,
            moving.median_total_ms,
            moving.p95_total_ms,
            moving_pose_result_hits,
        );
        cases.push(SurfacePreviewMovingCase {
            scale: fixture.label.clone(),
            fixture_kind: fixture.kind.to_owned(),
            operation: "difference",
            resolution: fixture.resolution,
            input_vertices: fixture.a.vertex_count() + fixture.b.vertex_count(),
            input_triangles: fixture.a.triangle_count() + fixture.b.triangle_count(),
            input_a: input_mesh_report(&fixture.a),
            input_b: input_mesh_report(&fixture.b),
            input_preparation,
            one_shot,
            moving,
            moving_pose_result_hits,
        });
    }

    let report = SurfacePreviewMovingReport {
        schema: 1,
        protocol: "boolcompute-surface-preview-moving-v1",
        git_commit: command_output("git", &["rev-parse", "HEAD"]),
        binary_source_state: binary_source_state.to_owned(),
        rustc: command_output("rustc", &["--version"]),
        os: os_description(),
        architecture: env::consts::ARCH.to_owned(),
        adapter: AdapterReport {
            name: adapter.name,
            backend: adapter.backend,
            device_type: adapter.device_type,
            driver: adapter.driver,
            driver_info: adapter.driver_info,
            timestamp_queries: adapter.timestamp_queries,
        },
        iterations: if cli.moving_pose_index.is_some() {
            1
        } else {
            cli.iterations
        },
        moving_pose_index: cli.moving_pose_index,
        moving_pose_count: cli.iterations,
        surface_region_classification: cli.surface_region_classification,
        gpu_surface_pair_adaptive_capacity: cli.gpu_surface_pair_adaptive_capacity,
        cases,
    };
    let json = serde_json::to_string_pretty(&report)?;
    if let Some(output) = cli.output.as_deref() {
        if let Some(parent) = output.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(output, format!("{json}\n"))?;
        eprintln!("wrote {}", output.display());
    } else {
        println!("{json}");
    }
    Ok(())
}

fn run_surface_preview_sample(
    engine: &GpuEngine,
    fixture: &PreparedFixture,
    cutter_translation: Vec3,
    request: BooleanRequest,
) -> Result<RunSample> {
    let preview = engine.prepare_surface_preview_instances_blocking(
        MeshInstance::new(&fixture.a),
        MeshInstance::translated(&fixture.b, cutter_translation),
        request,
    )?;
    let preview_stats = preview.stats().clone();
    let preview_triangles = preview.triangle_count();
    let result = engine.materialize_surface_preview_blocking(preview)?;
    let topology = &result.diagnostics.output;
    if preview_triangles != result.mesh.triangle_count()
        || !topology.is_closed_manifold()
        || topology.degenerate_triangles != 0
    {
        return Err(crater::Error::InvalidOutput(format!(
            "{} Surface preview quality gate failed: preview triangles={}, materialized triangles={}, topology={topology:#?}",
            fixture.label,
            preview_triangles,
            result.mesh.triangle_count(),
        )));
    }
    Ok(RunSample {
        total_ms: milliseconds(preview_stats.total_time),
        prepare_ms: milliseconds(preview_stats.prepare_time),
        field_ms: milliseconds(preview_stats.field_time),
        kernel_ms: preview_stats.gpu_kernel_time.map(milliseconds),
        transfer_ms: preview_stats.gpu_transfer_time.map(milliseconds),
        extraction_ms: milliseconds(preview_stats.extraction_time),
        validation_ms: 0.0,
        output_triangles: result.mesh.triangle_count(),
        output_volume: topology.absolute_volume(),
        output_closed_manifold: topology.is_closed_manifold(),
        output_boundary_edges: topology.boundary_edges,
        output_non_manifold_edges: topology.non_manifold_edges,
        output_orientation_conflicts: topology.orientation_conflicts,
        output_degenerate_triangles: topology.degenerate_triangles,
        bvh_hits: preview_stats.cache.bvh_hits,
        bvh_misses: preview_stats.cache.bvh_misses,
        gpu_scene_hits: preview_stats.cache.gpu_scene_hits,
        gpu_scene_misses: preview_stats.cache.gpu_scene_misses,
        gpu_resident_bytes: preview_stats.cache.gpu_resident_bytes,
        gpu_entry_count: preview_stats.cache.gpu_entry_count,
        gpu_field_hits: preview_stats.cache.gpu_field_hits,
        gpu_field_misses: preview_stats.cache.gpu_field_misses,
        gpu_field_resident_bytes: preview_stats.cache.gpu_field_resident_bytes,
        gpu_field_entry_count: preview_stats.cache.gpu_field_entry_count,
        gpu_scratch_hits: preview_stats.cache.gpu_scratch_hits,
        gpu_scratch_misses: preview_stats.cache.gpu_scratch_misses,
        gpu_scratch_resident_bytes: preview_stats.cache.gpu_scratch_resident_bytes,
        gpu_scratch_entry_count: preview_stats.cache.gpu_scratch_entry_count,
        surface_preview_plan_hits: preview_stats.cache.surface_preview_plan_hits,
        surface_preview_plan_misses: preview_stats.cache.surface_preview_plan_misses,
        surface_preview_plan_resident_bytes: preview_stats
            .cache
            .surface_preview_plan_resident_bytes,
        surface_preview_plan_entry_count: preview_stats.cache.surface_preview_plan_entry_count,
        surface_materialized_hits: preview_stats.cache.surface_materialized_hits,
        surface_materialized_misses: preview_stats.cache.surface_materialized_misses,
    })
}

const BVH_BUILD_AB_WARMUPS: usize = 3;

fn run_bvh_build_ab(
    cli: &Cli,
    fixture_specs: &[FixtureSpec],
    binary_source_state: &str,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let control = Engine::builder().bvh_median_partition(false).build();
    let candidate = Engine::builder().bvh_median_partition(true).build();
    let mut cases = Vec::with_capacity(fixture_specs.len());

    for fixture_spec in fixture_specs {
        let fixture = prepare_fixture(fixture_spec, cli)?;
        for warmup in 0..BVH_BUILD_AB_WARMUPS {
            let _ = bvh_build_ab_pair(&control, &candidate, &fixture, warmup % 2 == 0)?;
        }

        let mut control_samples = Vec::with_capacity(cli.iterations);
        let mut candidate_samples = Vec::with_capacity(cli.iterations);
        for iteration in 0..cli.iterations {
            let (control_sample, candidate_sample) =
                bvh_build_ab_pair(&control, &candidate, &fixture, iteration % 2 == 0)?;
            control_samples.push(control_sample);
            candidate_samples.push(candidate_sample);
        }

        let control_summary = summarize_bvh_build(control_samples);
        let candidate_summary = summarize_bvh_build(candidate_samples);
        let median_delta_ms =
            control_summary.median_prepare_ms - candidate_summary.median_prepare_ms;
        let combined_mad_ms = control_summary.mad_prepare_ms + candidate_summary.mad_prepare_ms;
        let candidate_speedup = control_summary.median_prepare_ms
            / candidate_summary.median_prepare_ms.max(f64::EPSILON);
        let median_delta_percent =
            median_delta_ms / control_summary.median_prepare_ms.max(f64::EPSILON) * 100.0;
        eprintln!(
            "{:<7} BVH full sort {:>9.3} ms  parallel Morton {:>9.3} ms  {:>5.2}×",
            fixture.label,
            control_summary.median_prepare_ms,
            candidate_summary.median_prepare_ms,
            candidate_speedup,
        );
        cases.push(BvhBuildAbCase {
            scale: fixture.label.clone(),
            fixture_kind: fixture.kind.to_owned(),
            input_triangles: fixture.a.triangle_count() + fixture.b.triangle_count(),
            input_a: input_mesh_report(&fixture.a),
            input_b: input_mesh_report(&fixture.b),
            recursive_full_sort: control_summary,
            parallel_morton: candidate_summary,
            candidate_speedup,
            median_delta_ms,
            median_delta_percent,
            combined_mad_ms,
            clears_combined_mad: median_delta_ms > combined_mad_ms,
            quality_gate_empty_disjoint_intersection: true,
        });
    }

    let report = BvhBuildAbReport {
        schema: 2,
        protocol: "same-process-alternating-disjoint-intersection-bvh-build",
        git_commit: command_output("git", &["rev-parse", "HEAD"]),
        binary_source_state: binary_source_state.to_owned(),
        rustc: command_output("rustc", &["--version"]),
        os: os_description(),
        architecture: env::consts::ARCH.to_owned(),
        warmups: BVH_BUILD_AB_WARMUPS,
        iterations: cli.iterations,
        cases,
    };
    let json = serde_json::to_string_pretty(&report)?;
    if let Some(output) = &cli.output {
        if let Some(parent) = output.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(output, format!("{json}\n"))?;
        eprintln!("wrote {}", output.display());
    } else {
        println!("{json}");
    }
    Ok(())
}

fn bvh_build_ab_pair(
    control: &Engine,
    candidate: &Engine,
    fixture: &PreparedFixture,
    candidate_first: bool,
) -> Result<(BvhBuildSample, BvhBuildSample)> {
    if candidate_first {
        let candidate_sample = bvh_build_sample(candidate, fixture)?;
        let control_sample = bvh_build_sample(control, fixture)?;
        Ok((control_sample, candidate_sample))
    } else {
        let control_sample = bvh_build_sample(control, fixture)?;
        let candidate_sample = bvh_build_sample(candidate, fixture)?;
        Ok((control_sample, candidate_sample))
    }
}

fn bvh_build_sample(engine: &Engine, fixture: &PreparedFixture) -> Result<BvhBuildSample> {
    engine.clear_cache();
    let result = engine.boolean_instances(
        MeshInstance::new(&fixture.a),
        MeshInstance::translated(&fixture.b, Vec3::splat(8.0)),
        BooleanRequest {
            algorithm: crater::BooleanAlgorithm::Field,
            operation: BooleanOperation::Intersection,
            backend: Backend::Cpu,
            resolution: 8,
            ..BooleanRequest::default()
        },
    )?;
    if result.mesh.triangle_count() != 0 || result.stats.cache.bvh_misses != 2 {
        return Err(crater::Error::InvalidOutput(
            "BVH build A/B did not produce the expected empty disjoint intersection".to_owned(),
        ));
    }
    Ok(BvhBuildSample {
        prepare_ms: milliseconds(result.stats.prepare_time),
        total_ms: milliseconds(result.stats.total_time),
        bvh_misses: result.stats.cache.bvh_misses,
    })
}

fn summarize_bvh_build(samples: Vec<BvhBuildSample>) -> BvhBuildSummary {
    let values = samples
        .iter()
        .map(|sample| sample.prepare_ms)
        .collect::<Vec<_>>();
    let median_prepare_ms = percentile(&values, 0.5);
    let deviations = values
        .iter()
        .map(|value| (value - median_prepare_ms).abs())
        .collect::<Vec<_>>();
    BvhBuildSummary {
        median_prepare_ms,
        p95_prepare_ms: percentile(&values, 0.95),
        mad_prepare_ms: percentile(&deviations, 0.5),
        samples,
    }
}

const LEAF_TRIANGLE_AB_WARMUPS: usize = 1;

struct ColdFieldRun {
    sample: ColdFieldSample,
    result: BooleanResult,
}

fn run_leaf_triangle_ab(
    cli: &Cli,
    fixture_specs: &[FixtureSpec],
    binary_source_state: &str,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let control = leaf_triangle_ab_engine(cli, false)?;
    let candidate = leaf_triangle_ab_engine(cli, true)?;
    let adapter = control.adapter_info().clone();
    if adapter.name != candidate.adapter_info().name
        || adapter.backend != candidate.adapter_info().backend
    {
        return Err("leaf-triangle A/B engines selected different adapters".into());
    }
    eprintln!(
        "BoolCompute alternating cold leaf-triangle A/B on {} ({})",
        adapter.name, adapter.backend
    );

    let mut cases = Vec::with_capacity(fixture_specs.len());
    for fixture_spec in fixture_specs {
        let fixture = prepare_fixture(fixture_spec, cli)?;
        let request = BooleanRequest {
            algorithm: crater::BooleanAlgorithm::Field,
            operation: BooleanOperation::Difference,
            backend: Backend::Gpu,
            resolution: fixture.resolution,
            ..BooleanRequest::default()
        };
        for warmup in 0..LEAF_TRIANGLE_AB_WARMUPS {
            let pair =
                leaf_triangle_ab_pair(&control, &candidate, &fixture, request, warmup % 2 == 0)?;
            validate_leaf_triangle_pair(&fixture.label, &pair)?;
        }

        let mut control_samples = Vec::with_capacity(cli.iterations);
        let mut candidate_samples = Vec::with_capacity(cli.iterations);
        let mut output_triangles = 0;
        let mut output_volume = 0.0;
        for iteration in 0..cli.iterations {
            let pair =
                leaf_triangle_ab_pair(&control, &candidate, &fixture, request, iteration % 2 == 0)?;
            validate_leaf_triangle_pair(&fixture.label, &pair)?;
            output_triangles = pair.0.result.mesh.triangle_count();
            output_volume = pair.0.result.diagnostics.output.absolute_volume();
            control_samples.push(pair.0.sample);
            candidate_samples.push(pair.1.sample);
        }

        let control_summary = summarize_cold_field(control_samples);
        let candidate_summary = summarize_cold_field(candidate_samples);
        let median_delta_ms = control_summary.median_total_ms - candidate_summary.median_total_ms;
        let combined_mad_ms = control_summary.mad_total_ms + candidate_summary.mad_total_ms;
        let candidate_speedup =
            control_summary.median_total_ms / candidate_summary.median_total_ms.max(f64::EPSILON);
        let scene_byte_reduction = control_summary
            .gpu_scene_bytes
            .saturating_sub(candidate_summary.gpu_scene_bytes);
        let scene_byte_reduction_percent =
            scene_byte_reduction as f64 / control_summary.gpu_scene_bytes.max(1) as f64 * 100.0;
        eprintln!(
            "{:<10} indexed {:>10.3} ms  leaf-packed {:>10.3} ms  {:>6.3}×  scene -{:.1}%",
            fixture.label,
            control_summary.median_total_ms,
            candidate_summary.median_total_ms,
            candidate_speedup,
            scene_byte_reduction_percent,
        );
        cases.push(LeafTriangleAbCase {
            scale: fixture.label.clone(),
            fixture_kind: fixture.kind.to_owned(),
            resolution: fixture.resolution,
            input_triangles: fixture.a.triangle_count() + fixture.b.triangle_count(),
            candidate_speedup,
            median_delta_ms,
            median_delta_percent: median_delta_ms
                / control_summary.median_total_ms.max(f64::EPSILON)
                * 100.0,
            combined_mad_ms,
            clears_combined_mad: median_delta_ms > combined_mad_ms,
            scene_byte_reduction,
            scene_byte_reduction_percent,
            output_triangles,
            output_volume,
            exact_positions_and_indices: true,
            closed_manifold: true,
            indexed_scene: control_summary,
            leaf_packed_scene: candidate_summary,
        });
    }

    let report = LeafTriangleAbReport {
        schema: 1,
        protocol: "boolcompute-cold-bvh-leaf-triangle-packing-ab-v1",
        git_commit: command_output("git", &["rev-parse", "HEAD"]),
        binary_source_state: binary_source_state.to_owned(),
        rustc: command_output("rustc", &["--version"]),
        os: os_description(),
        architecture: env::consts::ARCH.to_owned(),
        adapter: AdapterReport {
            name: adapter.name,
            backend: adapter.backend,
            device_type: adapter.device_type,
            driver: adapter.driver,
            driver_info: adapter.driver_info,
            timestamp_queries: adapter.timestamp_queries,
        },
        warmups: LEAF_TRIANGLE_AB_WARMUPS,
        iterations: cli.iterations,
        cases,
    };
    let json = serde_json::to_string_pretty(&report)?;
    if let Some(output) = cli.output.as_deref() {
        if let Some(parent) = output.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(output, format!("{json}\n"))?;
        eprintln!("wrote {}", output.display());
    } else {
        println!("{json}");
    }
    Ok(())
}

fn leaf_triangle_ab_engine(cli: &Cli, leaf_packed: bool) -> Result<GpuEngine> {
    GpuEngine::builder()
        .gpu_difference_region_dispatch(cli.gpu_difference_region_dispatch)
        .gpu_surface_cell_mask(cli.gpu_surface_cell_mask)
        .gpu_compact_surface_readback(false)
        .gpu_direct_mapped_extraction(false)
        .gpu_bvh_leaf_triangle_packing(leaf_packed)
        .parallel_extraction(cli.parallel_extraction)
        .parallel_validation(cli.parallel_validation)
        .build_blocking()
}

fn leaf_triangle_ab_pair(
    control: &GpuEngine,
    candidate: &GpuEngine,
    fixture: &PreparedFixture,
    request: BooleanRequest,
    candidate_first: bool,
) -> Result<(ColdFieldRun, ColdFieldRun)> {
    if candidate_first {
        let candidate_run = cold_field_run(candidate, fixture, request)?;
        let control_run = cold_field_run(control, fixture, request)?;
        Ok((control_run, candidate_run))
    } else {
        let control_run = cold_field_run(control, fixture, request)?;
        let candidate_run = cold_field_run(candidate, fixture, request)?;
        Ok((control_run, candidate_run))
    }
}

fn cold_field_run(
    engine: &GpuEngine,
    fixture: &PreparedFixture,
    request: BooleanRequest,
) -> Result<ColdFieldRun> {
    engine.clear_gpu_cache();
    let resident = engine.dispatch_resident_instances_blocking(
        MeshInstance::new(&fixture.a),
        MeshInstance::translated(&fixture.b, fixture.cutter_translation),
        request,
    )?;
    let stats = resident.stats();
    if stats.cache.bvh_hits + stats.cache.bvh_misses != 2
        || stats.cache.gpu_scene_misses != 1
        || stats.cache.gpu_field_misses != 2
    {
        return Err(crater::Error::InvalidOutput(format!(
            "cold leaf-triangle sample has unexpected cache state: {:#?}",
            stats.cache
        )));
    }
    let total_ms = milliseconds(stats.total_time);
    let dispatch_ms = milliseconds(stats.dispatch_time);
    let overhead_ms = milliseconds(stats.gpu_overhead_time);
    let gpu_scene_bytes = stats.cache.gpu_resident_bytes;
    let gpu_field_bytes = stats.cache.gpu_field_resident_bytes;
    let result = engine.materialize_resident_blocking(resident)?;
    let sample = ColdFieldSample {
        total_ms,
        dispatch_ms,
        overhead_ms,
        gpu_scene_bytes,
        gpu_field_bytes,
        output_triangles: result.mesh.triangle_count(),
        output_volume: result.diagnostics.output.absolute_volume(),
    };
    Ok(ColdFieldRun { sample, result })
}

fn validate_leaf_triangle_pair(label: &str, pair: &(ColdFieldRun, ColdFieldRun)) -> Result<()> {
    let control = &pair.0.result;
    let candidate = &pair.1.result;
    if candidate.mesh.vertices() != control.mesh.vertices()
        || candidate.mesh.triangles() != control.mesh.triangles()
        || candidate.diagnostics.output != control.diagnostics.output
        || !candidate.diagnostics.output.is_closed_manifold()
    {
        return Err(crater::Error::InvalidOutput(format!(
            "{label} leaf-triangle A/B produced different Boolean geometry"
        )));
    }
    Ok(())
}

fn summarize_cold_field(samples: Vec<ColdFieldSample>) -> ColdFieldSummary {
    let total = samples
        .iter()
        .map(|sample| sample.total_ms)
        .collect::<Vec<_>>();
    let median_total_ms = percentile(&total, 0.5);
    let deviations = total
        .iter()
        .map(|value| (value - median_total_ms).abs())
        .collect::<Vec<_>>();
    ColdFieldSummary {
        median_total_ms,
        p95_total_ms: percentile(&total, 0.95),
        mad_total_ms: percentile(&deviations, 0.5),
        median_dispatch_ms: percentile(
            &samples
                .iter()
                .map(|sample| sample.dispatch_ms)
                .collect::<Vec<_>>(),
            0.5,
        ),
        median_overhead_ms: percentile(
            &samples
                .iter()
                .map(|sample| sample.overhead_ms)
                .collect::<Vec<_>>(),
            0.5,
        ),
        gpu_scene_bytes: samples[0].gpu_scene_bytes,
        gpu_field_bytes: samples[0].gpu_field_bytes,
        samples,
    }
}

const COMPACT_AB_WARMUPS: usize = 3;

fn run_compact_surface_ab(
    cli: &Cli,
    fixture_specs: &[FixtureSpec],
    binary_source_state: &str,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let control = compact_ab_engine(cli, false)?;
    let candidate = compact_ab_engine(cli, true)?;
    let adapter = control.adapter_info();
    if adapter.name != candidate.adapter_info().name
        || adapter.backend != candidate.adapter_info().backend
    {
        return Err("compact A/B engines selected different adapters".into());
    }
    eprintln!(
        "BoolCompute alternating compact A/B on {} ({})",
        adapter.name, adapter.backend
    );

    let mut cases = Vec::with_capacity(fixture_specs.len());
    for fixture_spec in fixture_specs {
        let fixture = prepare_fixture(fixture_spec, cli)?;
        let request = BooleanRequest {
            algorithm: crater::BooleanAlgorithm::Field,
            operation: BooleanOperation::Difference,
            backend: Backend::Gpu,
            resolution: fixture.resolution,
            ..BooleanRequest::default()
        };
        for warmup in 0..COMPACT_AB_WARMUPS {
            let pair = compact_ab_pair(&control, &candidate, &fixture, request, warmup % 2 == 0)?;
            validate_compact_ab_pair(&fixture.label, &pair)?;
        }

        let mut control_samples = Vec::with_capacity(cli.iterations);
        let mut candidate_samples = Vec::with_capacity(cli.iterations);
        let mut output_triangles = 0;
        let mut output_volume = 0.0;
        for sample_index in 0..cli.iterations {
            let pair = compact_ab_pair(
                &control,
                &candidate,
                &fixture,
                request,
                sample_index % 2 == 0,
            )?;
            validate_compact_ab_pair(&fixture.label, &pair)?;
            output_triangles = pair.control.result.mesh.triangle_count();
            output_volume = pair.control.result.diagnostics.output.absolute_volume();
            control_samples.push(pair.control.sample);
            candidate_samples.push(pair.candidate.sample);
        }
        let control_summary = summarize_materialization(control_samples);
        let candidate_summary = summarize_materialization(candidate_samples);
        let median_delta_ms = control_summary.median_total_ms - candidate_summary.median_total_ms;
        let combined_mad_ms = control_summary.mad_total_ms + candidate_summary.mad_total_ms;
        let control_bytes = control_summary.samples[0]
            .copied_bytes
            .expect("GPU control must report copied bytes");
        let candidate_bytes = candidate_summary.samples[0]
            .copied_bytes
            .expect("GPU candidate must report copied bytes");
        eprintln!(
            "{:<10} full {:>9.3} ms  compact {:>9.3} ms  speedup {:>6.3}×  bytes {:>9} -> {:>9}",
            fixture.label,
            control_summary.median_total_ms,
            candidate_summary.median_total_ms,
            control_summary.median_total_ms / candidate_summary.median_total_ms.max(f64::EPSILON),
            control_bytes,
            candidate_bytes,
        );
        cases.push(CompactSurfaceAbCase {
            scale: fixture.label.clone(),
            fixture_kind: fixture.kind.to_owned(),
            resolution: fixture.resolution,
            input_triangles: fixture.a.triangle_count() + fixture.b.triangle_count(),
            input_a: input_mesh_report(&fixture.a),
            input_b: input_mesh_report(&fixture.b),
            candidate_speedup: control_summary.median_total_ms
                / candidate_summary.median_total_ms.max(f64::EPSILON),
            median_delta_ms,
            median_delta_percent: median_delta_ms
                / control_summary.median_total_ms.max(f64::EPSILON)
                * 100.0,
            combined_mad_ms,
            clears_combined_mad: median_delta_ms.abs() > combined_mad_ms,
            copied_byte_reduction_percent: (1.0 - candidate_bytes as f64 / control_bytes as f64)
                * 100.0,
            output_triangles,
            output_volume,
            exact_positions_and_indices: true,
            closed_manifold: true,
            control: control_summary,
            candidate: candidate_summary,
        });
    }

    let report = CompactSurfaceAbReport {
        schema: 1,
        protocol: "boolcompute-compact-surface-ab-v1",
        git_commit: command_output("git", &["rev-parse", "HEAD"]),
        binary_source_state: binary_source_state.to_owned(),
        rustc: command_output("rustc", &["--version"]),
        os: os_description(),
        architecture: env::consts::ARCH.to_owned(),
        adapter: AdapterReport {
            name: adapter.name.clone(),
            backend: adapter.backend.clone(),
            device_type: adapter.device_type.clone(),
            driver: adapter.driver.clone(),
            driver_info: adapter.driver_info.clone(),
            timestamp_queries: adapter.timestamp_queries,
        },
        warmups: COMPACT_AB_WARMUPS,
        iterations: cli.iterations,
        cases,
    };
    let json = serde_json::to_string_pretty(&report)?;
    if let Some(output) = cli.output.as_deref() {
        if let Some(parent) = output.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(output, format!("{json}\n"))?;
        eprintln!("wrote {}", output.display());
    } else {
        println!("{json}");
    }
    Ok(())
}

const PARTIAL_UPDATE_AB_WARMUPS: usize = 3;

fn run_partial_update_ab(
    cli: &Cli,
    fixture_specs: &[FixtureSpec],
    binary_source_state: &str,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let make_engine = || {
        GpuEngine::builder()
            .gpu_difference_region_dispatch(true)
            .gpu_difference_region_min_samples(0)
            .gpu_compact_surface_readback(false)
            .gpu_direct_mapped_extraction(false)
            .parallel_extraction(cli.parallel_extraction)
            .parallel_validation(cli.parallel_validation)
            .build_blocking()
    };
    let control = make_engine()?;
    let candidate = make_engine()?;
    let adapter = control.adapter_info();
    if adapter.name != candidate.adapter_info().name
        || adapter.backend != candidate.adapter_info().backend
    {
        return Err("partial-update A/B engines selected different adapters".into());
    }
    eprintln!(
        "BoolCompute alternating full-vs-partial update A/B on {} ({})",
        adapter.name, adapter.backend
    );

    let mut cases = Vec::with_capacity(fixture_specs.len());
    for fixture_spec in fixture_specs {
        let fixture = prepare_fixture(fixture_spec, cli)?;
        let request = BooleanRequest {
            algorithm: crater::BooleanAlgorithm::Field,
            operation: BooleanOperation::Difference,
            backend: Backend::Gpu,
            resolution: fixture.resolution,
            ..BooleanRequest::default()
        };
        let total_ticks = PARTIAL_UPDATE_AB_WARMUPS + cli.iterations;
        let mut session = GpuMeshPatchSession::new();
        for warmup in 0..PARTIAL_UPDATE_AB_WARMUPS {
            let position = resident_translation(fixture.cutter_translation, warmup, total_ticks);
            let pair = partial_update_pair(
                &control,
                &candidate,
                &mut session,
                &fixture,
                request,
                position,
                warmup % 2 == 0,
            )?;
            validate_partial_update_pair(&fixture.label, &pair)?;
        }

        let mut control_samples = Vec::with_capacity(cli.iterations);
        let mut candidate_samples = Vec::with_capacity(cli.iterations);
        let mut output_triangles = 0;
        let mut output_volume = 0.0;
        for iteration in 0..cli.iterations {
            let tick = PARTIAL_UPDATE_AB_WARMUPS + iteration;
            let position = resident_translation(fixture.cutter_translation, tick, total_ticks);
            let pair = partial_update_pair(
                &control,
                &candidate,
                &mut session,
                &fixture,
                request,
                position,
                iteration % 2 == 0,
            )?;
            validate_partial_update_pair(&fixture.label, &pair)?;
            output_triangles = pair.control.result.mesh.triangle_count();
            output_volume = pair.control.result.diagnostics.output.absolute_volume();
            control_samples.push(pair.control.sample);
            candidate_samples.push(pair.candidate);
        }
        let full_materialization = summarize_materialization(control_samples);
        let incremental_patch = summarize_partial_updates(candidate_samples);
        let median_delta_ms =
            full_materialization.median_total_ms - incremental_patch.median_total_ms;
        let combined_mad_ms = full_materialization.mad_total_ms + incremental_patch.mad_total_ms;
        let candidate_speedup = full_materialization.median_total_ms
            / incremental_patch.median_total_ms.max(f64::EPSILON);
        let median_delta_percent =
            median_delta_ms / full_materialization.median_total_ms.max(f64::EPSILON) * 100.0;
        let byte_reduction = 1.0
            - incremental_patch.median_copied_bytes as f64
                / incremental_patch.full_field_bytes.max(1) as f64;
        eprintln!(
            "{:<10} full {:>9.3} ms  patch {:>9.3} ms  {:>6.2}×  bytes {:>9} -> {:>9}",
            fixture.label,
            full_materialization.median_total_ms,
            incremental_patch.median_total_ms,
            candidate_speedup,
            incremental_patch.full_field_bytes,
            incremental_patch.median_copied_bytes,
        );
        cases.push(PartialUpdateAbCase {
            scale: fixture.label.clone(),
            fixture_kind: fixture.kind.to_owned(),
            resolution: fixture.resolution,
            input_triangles: fixture.a.triangle_count() + fixture.b.triangle_count(),
            full_materialization,
            incremental_patch,
            candidate_speedup,
            median_delta_ms,
            median_delta_percent,
            combined_mad_ms,
            clears_combined_mad: median_delta_ms > combined_mad_ms,
            median_copied_byte_reduction_percent: byte_reduction * 100.0,
            output_triangles,
            output_volume,
            exact_reconstructed_mesh: true,
            closed_manifold: true,
        });
    }

    let report = PartialUpdateAbReport {
        schema: 1,
        protocol: "boolcompute-stable-cell-partial-update-ab-v1",
        git_commit: command_output("git", &["rev-parse", "HEAD"]),
        binary_source_state: binary_source_state.to_owned(),
        rustc: command_output("rustc", &["--version"]),
        os: os_description(),
        architecture: env::consts::ARCH.to_owned(),
        adapter: AdapterReport {
            name: adapter.name.clone(),
            backend: adapter.backend.clone(),
            device_type: adapter.device_type.clone(),
            driver: adapter.driver.clone(),
            driver_info: adapter.driver_info.clone(),
            timestamp_queries: adapter.timestamp_queries,
        },
        warmups: PARTIAL_UPDATE_AB_WARMUPS,
        iterations: cli.iterations,
        cases,
    };
    let json = serde_json::to_string_pretty(&report)?;
    if let Some(output) = cli.output.as_deref() {
        if let Some(parent) = output.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(output, format!("{json}\n"))?;
        eprintln!("wrote {}", output.display());
    } else {
        println!("{json}");
    }
    Ok(())
}

struct PartialUpdateCandidate {
    sample: PartialUpdateSample,
    reconstructed: Mesh,
}

struct PartialUpdatePair {
    control: CompactAbMaterialized,
    candidate: PartialUpdateSample,
    reconstructed: Mesh,
}

fn partial_update_pair(
    control: &GpuEngine,
    candidate: &GpuEngine,
    session: &mut GpuMeshPatchSession,
    fixture: &PreparedFixture,
    request: BooleanRequest,
    position: Vec3,
    control_first: bool,
) -> Result<PartialUpdatePair> {
    let run_control = || {
        let resident = control.dispatch_resident_instances_blocking(
            MeshInstance::new(&fixture.a),
            MeshInstance::translated(&fixture.b, position),
            request,
        )?;
        let (result, sample) = materialize_sample(control, resident)?;
        Ok::<_, crater::Error>(CompactAbMaterialized { result, sample })
    };
    let run_candidate = |session: &mut GpuMeshPatchSession| {
        let resident = candidate.dispatch_resident_instances_blocking(
            MeshInstance::new(&fixture.a),
            MeshInstance::translated(&fixture.b, position),
            request,
        )?;
        let resident_total = resident.stats().total_time;
        let patch = candidate.materialize_resident_patch_blocking(resident, session)?;
        let sample = PartialUpdateSample {
            total_ms: milliseconds(patch.stats.total_time.saturating_sub(resident_total)),
            transfer_ms: milliseconds(patch.stats.transfer_time),
            patch_ms: milliseconds(patch.stats.patch_time),
            copied_bytes: patch.stats.copied_bytes,
            full_field_bytes: patch.stats.full_field_bytes,
            updated_cells: patch.stats.updated_cells,
            removed_cells: patch.stats.removed_cells,
            active_cells: patch.stats.active_cells,
        };
        Ok::<_, crater::Error>(PartialUpdateCandidate {
            sample,
            reconstructed: session.materialize_mesh()?,
        })
    };
    if control_first {
        let control = run_control()?;
        let candidate = run_candidate(session)?;
        Ok(PartialUpdatePair {
            control,
            candidate: candidate.sample,
            reconstructed: candidate.reconstructed,
        })
    } else {
        let candidate = run_candidate(session)?;
        let control = run_control()?;
        Ok(PartialUpdatePair {
            control,
            candidate: candidate.sample,
            reconstructed: candidate.reconstructed,
        })
    }
}

fn validate_partial_update_pair(label: &str, pair: &PartialUpdatePair) -> Result<()> {
    if pair.control.result.mesh.vertices() != pair.reconstructed.vertices()
        || pair.control.result.mesh.triangles() != pair.reconstructed.triangles()
    {
        return Err(crater::Error::InvalidOutput(format!(
            "{label} partial update did not reconstruct the exact control mesh"
        )));
    }
    let topology = pair.reconstructed.topology_report();
    if topology != pair.control.result.diagnostics.output || !topology.is_closed_manifold() {
        return Err(crater::Error::InvalidOutput(format!(
            "{label} partial update topology gate failed: {topology:#?}"
        )));
    }
    Ok(())
}

fn summarize_partial_updates(samples: Vec<PartialUpdateSample>) -> PartialUpdateSummary {
    let totals = samples
        .iter()
        .map(|sample| sample.total_ms)
        .collect::<Vec<_>>();
    let median_total_ms = percentile(&totals, 0.5);
    let deviations = totals
        .iter()
        .map(|value| (value - median_total_ms).abs())
        .collect::<Vec<_>>();
    let median_usize = |values: Vec<usize>| {
        percentile(
            &values
                .into_iter()
                .map(|value| value as f64)
                .collect::<Vec<_>>(),
            0.5,
        ) as usize
    };
    PartialUpdateSummary {
        median_total_ms,
        p95_total_ms: percentile(&totals, 0.95),
        mad_total_ms: percentile(&deviations, 0.5),
        median_transfer_ms: percentile(
            &samples
                .iter()
                .map(|sample| sample.transfer_ms)
                .collect::<Vec<_>>(),
            0.5,
        ),
        median_patch_ms: percentile(
            &samples
                .iter()
                .map(|sample| sample.patch_ms)
                .collect::<Vec<_>>(),
            0.5,
        ),
        median_copied_bytes: median_usize(
            samples.iter().map(|sample| sample.copied_bytes).collect(),
        ),
        full_field_bytes: samples[0].full_field_bytes,
        median_updated_cells: median_usize(
            samples.iter().map(|sample| sample.updated_cells).collect(),
        ),
        median_removed_cells: median_usize(
            samples.iter().map(|sample| sample.removed_cells).collect(),
        ),
        active_cells: samples.last().map_or(0, |sample| sample.active_cells),
        samples,
    }
}

const RENDER_MESH_AB_WARMUPS: usize = 3;

struct RenderAbPair {
    materialized: RenderTimingSample,
    resident_render: RenderTimingSample,
}

fn run_render_mesh_ab(
    cli: &Cli,
    fixture_specs: &[FixtureSpec],
    binary_source_state: &str,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let engine = GpuEngine::builder()
        .gpu_difference_region_dispatch(cli.gpu_difference_region_dispatch)
        .gpu_surface_cell_mask(cli.gpu_surface_cell_mask)
        .gpu_compact_surface_readback(false)
        .gpu_direct_mapped_extraction(cli.gpu_direct_mapped_extraction)
        .parallel_extraction(cli.parallel_extraction)
        .parallel_validation(cli.parallel_validation)
        .build_blocking()?;
    let adapter = engine.adapter_info();
    eprintln!(
        "BoolCompute alternating resident-render A/B on {} ({})",
        adapter.name, adapter.backend
    );
    let mut cases = Vec::with_capacity(fixture_specs.len());
    for fixture_spec in fixture_specs {
        let fixture = prepare_fixture(fixture_spec, cli)?;
        engine.clear_cache();
        let request = BooleanRequest {
            algorithm: crater::BooleanAlgorithm::Field,
            operation: BooleanOperation::Difference,
            backend: Backend::Gpu,
            resolution: fixture.resolution,
            ..BooleanRequest::default()
        };
        for warmup in 0..RENDER_MESH_AB_WARMUPS {
            let pair = render_ab_pair(&engine, &fixture, request, warmup % 2 == 0)?;
            validate_render_ab_pair(&fixture.label, &pair)?;
        }

        let mut materialized_samples = Vec::with_capacity(cli.iterations);
        let mut render_samples = Vec::with_capacity(cli.iterations);
        for sample_index in 0..cli.iterations {
            let pair = render_ab_pair(&engine, &fixture, request, sample_index % 2 == 0)?;
            validate_render_ab_pair(&fixture.label, &pair)?;
            materialized_samples.push(pair.materialized);
            render_samples.push(pair.resident_render);
        }
        let materialized_cpu = summarize_render_timing(materialized_samples);
        let resident_gpu_render = summarize_render_timing(render_samples);

        // One untimed full readback proves that the timed indirect-draw counts
        // describe a real closed mesh with the same geometry totals and volume.
        let control = engine
            .dispatch_resident_instances_blocking(
                MeshInstance::new(&fixture.a),
                MeshInstance::translated(&fixture.b, fixture.cutter_translation),
                request,
            )
            .and_then(|resident| engine.materialize_resident_blocking(resident))?;
        let render = engine
            .dispatch_resident_instances_blocking(
                MeshInstance::new(&fixture.a),
                MeshInstance::translated(&fixture.b, fixture.cutter_translation),
                request,
            )
            .and_then(|resident| engine.prepare_render_mesh(resident))?;
        let render_mesh = engine.readback_render_mesh_blocking(render)?;
        let render_topology = render_mesh.topology_report();
        let control_volume = control.diagnostics.output.absolute_volume();
        let render_volume = render_topology.absolute_volume();
        let relative_volume_error =
            (render_volume - control_volume).abs() / control_volume.max(f64::EPSILON);
        let exact_vertex_count = render_mesh.vertex_count() == control.mesh.vertex_count();
        let exact_triangle_count = render_mesh.triangle_count() == control.mesh.triangle_count();
        if !exact_vertex_count
            || !exact_triangle_count
            || !render_topology.is_closed_manifold()
            || relative_volume_error >= 1.0e-5
        {
            return Err(format!(
                "{} resident render quality gate failed: control={}/{} render={}/{} topology={render_topology:#?} relative volume error={relative_volume_error}",
                fixture.label,
                control.mesh.vertex_count(),
                control.mesh.triangle_count(),
                render_mesh.vertex_count(),
                render_mesh.triangle_count(),
            )
            .into());
        }

        let median_delta_ms =
            materialized_cpu.median_total_ms - resident_gpu_render.median_total_ms;
        let combined_mad_ms = materialized_cpu.mad_total_ms + resident_gpu_render.mad_total_ms;
        let speedup = materialized_cpu.median_total_ms
            / resident_gpu_render.median_total_ms.max(f64::EPSILON);
        eprintln!(
            "{:<10} materialized {:>9.3} ms  render-ready {:>9.3} ms  speedup {:>6.3}×  p95 {:>9.3} -> {:>9.3}",
            fixture.label,
            materialized_cpu.median_total_ms,
            resident_gpu_render.median_total_ms,
            speedup,
            materialized_cpu.p95_total_ms,
            resident_gpu_render.p95_total_ms,
        );
        cases.push(RenderMeshAbCase {
            scale: fixture.label.clone(),
            fixture_kind: fixture.kind.to_owned(),
            resolution: fixture.resolution,
            input_triangles: fixture.a.triangle_count() + fixture.b.triangle_count(),
            input_a: input_mesh_report(&fixture.a),
            input_b: input_mesh_report(&fixture.b),
            render_ready_speedup: speedup,
            median_delta_ms,
            median_delta_percent: median_delta_ms
                / materialized_cpu.median_total_ms.max(f64::EPSILON)
                * 100.0,
            combined_mad_ms,
            clears_combined_mad: median_delta_ms.abs() > combined_mad_ms,
            exact_vertex_count,
            exact_triangle_count,
            quality_gate_closed_manifold: render_topology.is_closed_manifold(),
            quality_gate_relative_volume_error: relative_volume_error,
            materialized_cpu,
            resident_gpu_render,
        });
    }

    let report = RenderMeshAbReport {
        schema: 1,
        protocol: "boolcompute-resident-render-ab-v1",
        git_commit: command_output("git", &["rev-parse", "HEAD"]),
        binary_source_state: binary_source_state.to_owned(),
        rustc: command_output("rustc", &["--version"]),
        os: os_description(),
        architecture: env::consts::ARCH.to_owned(),
        adapter: AdapterReport {
            name: adapter.name.clone(),
            backend: adapter.backend.clone(),
            device_type: adapter.device_type.clone(),
            driver: adapter.driver.clone(),
            driver_info: adapter.driver_info.clone(),
            timestamp_queries: adapter.timestamp_queries,
        },
        warmups: RENDER_MESH_AB_WARMUPS,
        iterations: cli.iterations,
        cases,
    };
    let json = serde_json::to_string_pretty(&report)?;
    if let Some(output) = cli.output.as_deref() {
        if let Some(parent) = output.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(output, format!("{json}\n"))?;
        eprintln!("wrote {}", output.display());
    } else {
        println!("{json}");
    }
    Ok(())
}

fn render_ab_pair(
    engine: &GpuEngine,
    fixture: &PreparedFixture,
    request: BooleanRequest,
    render_first: bool,
) -> Result<RenderAbPair> {
    let materialized = || {
        let started = Instant::now();
        let resident = engine.dispatch_resident_instances_blocking(
            MeshInstance::new(&fixture.a),
            MeshInstance::translated(&fixture.b, fixture.cutter_translation),
            request,
        )?;
        let result = engine.materialize_resident_blocking(resident)?;
        Ok(RenderTimingSample {
            total_ms: milliseconds(started.elapsed()),
            active_surface_cells: None,
            vertices: result.mesh.vertex_count(),
            triangles: result.mesh.triangle_count(),
            capacity_overflow: false,
        })
    };
    let resident_render = || {
        let started = Instant::now();
        let resident = engine.dispatch_resident_instances_blocking(
            MeshInstance::new(&fixture.a),
            MeshInstance::translated(&fixture.b, fixture.cutter_translation),
            request,
        )?;
        let render = engine.prepare_render_mesh(resident)?;
        let info = engine.inspect_render_mesh_blocking(&render)?;
        let sample = RenderTimingSample {
            total_ms: milliseconds(started.elapsed()),
            active_surface_cells: Some(info.active_surface_cells),
            vertices: info.vertices,
            triangles: info.indices / 3,
            capacity_overflow: info.capacity_overflow,
        };
        drop(render);
        Ok(sample)
    };
    let (materialized, resident_render) = if render_first {
        let resident_render = resident_render()?;
        (materialized()?, resident_render)
    } else {
        let materialized = materialized()?;
        (materialized, resident_render()?)
    };
    Ok(RenderAbPair {
        materialized,
        resident_render,
    })
}

fn validate_render_ab_pair(label: &str, pair: &RenderAbPair) -> Result<()> {
    if pair.resident_render.capacity_overflow {
        return Err(crater::Error::InvalidOutput(format!(
            "{label} resident render capacity overflowed"
        )));
    }
    if pair.materialized.triangles != pair.resident_render.triangles {
        return Err(crater::Error::InvalidOutput(format!(
            "{label} resident render counts differ: materialized={}/{} render={}/{}",
            pair.materialized.vertices,
            pair.materialized.triangles,
            pair.resident_render.vertices,
            pair.resident_render.triangles,
        )));
    }
    Ok(())
}

fn preview_ab_engine(cli: &Cli, fast_path: bool) -> Result<GpuEngine> {
    GpuEngine::builder()
        .gpu_difference_region_dispatch(cli.gpu_difference_region_dispatch)
        .gpu_surface_cell_mask(cli.gpu_surface_cell_mask)
        .gpu_compact_surface_readback(false)
        .gpu_direct_mapped_extraction(cli.gpu_direct_mapped_extraction)
        .gpu_preview_fast_path(fast_path)
        .parallel_extraction(cli.parallel_extraction)
        .parallel_validation(cli.parallel_validation)
        .build_blocking()
}

fn resident_render_timing(
    engine: &GpuEngine,
    fixture: &PreparedFixture,
    request: BooleanRequest,
) -> Result<RenderTimingSample> {
    let started = Instant::now();
    let resident = engine.dispatch_resident_instances_blocking(
        MeshInstance::new(&fixture.a),
        MeshInstance::translated(&fixture.b, fixture.cutter_translation),
        request,
    )?;
    let render = engine.prepare_render_mesh(resident)?;
    let info = engine.inspect_render_mesh_blocking(&render)?;
    let sample = RenderTimingSample {
        total_ms: milliseconds(started.elapsed()),
        active_surface_cells: Some(info.active_surface_cells),
        vertices: info.vertices,
        triangles: info.indices / 3,
        capacity_overflow: info.capacity_overflow,
    };
    drop(render);
    Ok(sample)
}

fn preview_fast_ab_pair(
    stable: &GpuEngine,
    fast: &GpuEngine,
    fixture: &PreparedFixture,
    request: BooleanRequest,
    stable_first: bool,
) -> Result<(RenderTimingSample, RenderTimingSample)> {
    if stable_first {
        Ok((
            resident_render_timing(stable, fixture, request)?,
            resident_render_timing(fast, fixture, request)?,
        ))
    } else {
        let fast_sample = resident_render_timing(fast, fixture, request)?;
        Ok((
            resident_render_timing(stable, fixture, request)?,
            fast_sample,
        ))
    }
}

fn validate_preview_fast_pair(
    label: &str,
    stable: &RenderTimingSample,
    fast: &RenderTimingSample,
) -> Result<()> {
    if stable.capacity_overflow || fast.capacity_overflow {
        return Err(crater::Error::InvalidOutput(format!(
            "{label} preview A/B capacity overflowed: stable={} fast={}",
            stable.capacity_overflow, fast.capacity_overflow
        )));
    }
    if stable.active_surface_cells != fast.active_surface_cells
        || stable.vertices != fast.vertices
        || stable.triangles != fast.triangles
    {
        return Err(crater::Error::InvalidOutput(format!(
            "{label} preview A/B counts differ: stable={:?}/{}/{} fast={:?}/{}/{}",
            stable.active_surface_cells,
            stable.vertices,
            stable.triangles,
            fast.active_surface_cells,
            fast.vertices,
            fast.triangles,
        )));
    }
    Ok(())
}

fn run_preview_fast_ab(
    cli: &Cli,
    fixture_specs: &[FixtureSpec],
    binary_source_state: &str,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let stable = preview_ab_engine(cli, false)?;
    let fast = preview_ab_engine(cli, true)?;
    let adapter = stable.adapter_info().clone();
    if adapter.name != fast.adapter_info().name || adapter.backend != fast.adapter_info().backend {
        return Err("preview A/B engines selected different adapters".into());
    }
    eprintln!(
        "BoolCompute alternating preview fast-path A/B on {} ({})",
        adapter.name, adapter.backend
    );

    let mut cases = Vec::with_capacity(fixture_specs.len());
    for fixture_spec in fixture_specs {
        let fixture = prepare_fixture(fixture_spec, cli)?;
        stable.clear_cache();
        fast.clear_cache();
        let request = BooleanRequest {
            algorithm: crater::BooleanAlgorithm::Field,
            operation: BooleanOperation::Difference,
            backend: Backend::Gpu,
            resolution: fixture.resolution,
            ..BooleanRequest::default()
        };
        for warmup in 0..RENDER_MESH_AB_WARMUPS {
            let (stable_sample, fast_sample) =
                preview_fast_ab_pair(&stable, &fast, &fixture, request, warmup % 2 == 0)?;
            validate_preview_fast_pair(&fixture.label, &stable_sample, &fast_sample)?;
        }

        let mut stable_samples = Vec::with_capacity(cli.iterations);
        let mut fast_samples = Vec::with_capacity(cli.iterations);
        for sample_index in 0..cli.iterations {
            let (stable_sample, fast_sample) =
                preview_fast_ab_pair(&stable, &fast, &fixture, request, sample_index % 2 == 0)?;
            validate_preview_fast_pair(&fixture.label, &stable_sample, &fast_sample)?;
            stable_samples.push(stable_sample);
            fast_samples.push(fast_sample);
        }
        let stable_order = summarize_render_timing(stable_samples);
        let fast_preview = summarize_render_timing(fast_samples);

        let control = stable
            .dispatch_resident_instances_blocking(
                MeshInstance::new(&fixture.a),
                MeshInstance::translated(&fixture.b, fixture.cutter_translation),
                request,
            )
            .and_then(|resident| stable.materialize_resident_blocking(resident))?;
        let render = fast
            .dispatch_resident_instances_blocking(
                MeshInstance::new(&fixture.a),
                MeshInstance::translated(&fixture.b, fixture.cutter_translation),
                request,
            )
            .and_then(|resident| fast.prepare_render_mesh(resident))?;
        let render_mesh = fast.readback_render_mesh_blocking(render)?;
        let render_topology = render_mesh.topology_report();
        let control_volume = control.diagnostics.output.absolute_volume();
        let relative_volume_error = (render_topology.absolute_volume() - control_volume).abs()
            / control_volume.max(f64::EPSILON);
        let exact_vertex_count = render_mesh.vertex_count() == control.mesh.vertex_count();
        let exact_triangle_count = render_mesh.triangle_count() == control.mesh.triangle_count();
        if !exact_vertex_count
            || !exact_triangle_count
            || !render_topology.is_closed_manifold()
            || relative_volume_error >= 1.0e-5
        {
            return Err(format!(
                "{} fast preview quality gate failed: control={}/{} render={}/{} topology={render_topology:#?} relative volume error={relative_volume_error}",
                fixture.label,
                control.mesh.vertex_count(),
                control.mesh.triangle_count(),
                render_mesh.vertex_count(),
                render_mesh.triangle_count(),
            )
            .into());
        }

        let median_delta_ms = stable_order.median_total_ms - fast_preview.median_total_ms;
        let combined_mad_ms = stable_order.mad_total_ms + fast_preview.mad_total_ms;
        let speedup = stable_order.median_total_ms / fast_preview.median_total_ms.max(f64::EPSILON);
        eprintln!(
            "{:<10} stable {:>9.3} ms  fast {:>9.3} ms  speedup {:>6.3}x  p95 {:>9.3} -> {:>9.3}",
            fixture.label,
            stable_order.median_total_ms,
            fast_preview.median_total_ms,
            speedup,
            stable_order.p95_total_ms,
            fast_preview.p95_total_ms,
        );
        cases.push(PreviewFastAbCase {
            scale: fixture.label.clone(),
            fixture_kind: fixture.kind.to_owned(),
            resolution: fixture.resolution,
            input_triangles: fixture.a.triangle_count() + fixture.b.triangle_count(),
            fast_path_speedup: speedup,
            median_delta_ms,
            median_delta_percent: median_delta_ms / stable_order.median_total_ms.max(f64::EPSILON)
                * 100.0,
            combined_mad_ms,
            clears_combined_mad: median_delta_ms.abs() > combined_mad_ms,
            exact_vertex_count,
            exact_triangle_count,
            quality_gate_closed_manifold: render_topology.is_closed_manifold(),
            quality_gate_relative_volume_error: relative_volume_error,
            stable_order,
            fast_preview,
        });
    }

    let report = PreviewFastAbReport {
        schema: 1,
        protocol: "boolcompute-preview-fast-ab-v1",
        git_commit: command_output("git", &["rev-parse", "HEAD"]),
        binary_source_state: binary_source_state.to_owned(),
        rustc: command_output("rustc", &["--version"]),
        os: os_description(),
        architecture: env::consts::ARCH.to_owned(),
        adapter: AdapterReport {
            name: adapter.name,
            backend: adapter.backend,
            device_type: adapter.device_type,
            driver: adapter.driver,
            driver_info: adapter.driver_info,
            timestamp_queries: adapter.timestamp_queries,
        },
        warmups: RENDER_MESH_AB_WARMUPS,
        iterations: cli.iterations,
        cases,
    };
    let json = serde_json::to_string_pretty(&report)?;
    if let Some(output) = cli.output.as_deref() {
        if let Some(parent) = output.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(output, format!("{json}\n"))?;
        eprintln!("wrote {}", output.display());
    } else {
        println!("{json}");
    }
    Ok(())
}

struct PreviewSessionRun {
    sample: RenderTimingSample,
    mesh: Mesh,
    triangle_soup: bool,
}

fn run_preview_triangle_soup_ab(
    cli: &Cli,
    fixture_specs: &[FixtureSpec],
    binary_source_state: &str,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let control = preview_triangle_soup_ab_engine(cli, false)?;
    let candidate = preview_triangle_soup_ab_engine(cli, true)?;
    let adapter = control.adapter_info().clone();
    if adapter.name != candidate.adapter_info().name
        || adapter.backend != candidate.adapter_info().backend
    {
        return Err("preview triangle-soup A/B engines selected different adapters".into());
    }
    let ticks_per_sample = cli.resident_ticks.max(1);
    eprintln!(
        "BoolCompute alternating {}-tick preview triangle-soup A/B on {} ({})",
        ticks_per_sample, adapter.name, adapter.backend
    );

    let mut cases = Vec::with_capacity(fixture_specs.len());
    for fixture_spec in fixture_specs {
        let fixture = prepare_fixture(fixture_spec, cli)?;
        control.clear_cache();
        candidate.clear_cache();
        let request = BooleanRequest {
            algorithm: crater::BooleanAlgorithm::Field,
            operation: BooleanOperation::Difference,
            backend: Backend::Gpu,
            resolution: fixture.resolution,
            ..BooleanRequest::default()
        };
        let warm_control = preview_session_run(&control, &fixture, request, ticks_per_sample)?;
        let warm_candidate = preview_session_run(&candidate, &fixture, request, ticks_per_sample)?;
        validate_preview_triangle_soup_pair(&fixture.label, &warm_control, &warm_candidate)?;

        let mut control_samples = Vec::with_capacity(cli.iterations);
        let mut candidate_samples = Vec::with_capacity(cli.iterations);
        let mut last_pair = None;
        for sample_index in 0..cli.iterations {
            let pair = if sample_index % 2 == 0 {
                (
                    preview_session_run(&control, &fixture, request, ticks_per_sample)?,
                    preview_session_run(&candidate, &fixture, request, ticks_per_sample)?,
                )
            } else {
                let candidate_run =
                    preview_session_run(&candidate, &fixture, request, ticks_per_sample)?;
                (
                    preview_session_run(&control, &fixture, request, ticks_per_sample)?,
                    candidate_run,
                )
            };
            validate_preview_triangle_soup_pair(&fixture.label, &pair.0, &pair.1)?;
            control_samples.push(pair.0.sample.clone());
            candidate_samples.push(pair.1.sample.clone());
            last_pair = Some(pair);
        }
        let last_pair = last_pair.ok_or("preview triangle-soup A/B produced no samples")?;
        let welded_preview = summarize_render_timing(control_samples);
        let triangle_soup_preview = summarize_render_timing(candidate_samples);
        let candidate_speedup = welded_preview.median_total_ms
            / triangle_soup_preview.median_total_ms.max(f64::EPSILON);
        let median_delta_ms =
            welded_preview.median_total_ms - triangle_soup_preview.median_total_ms;
        let median_delta_percent =
            median_delta_ms / welded_preview.median_total_ms.max(f64::EPSILON) * 100.0;
        let combined_mad_ms = welded_preview.mad_total_ms + triangle_soup_preview.mad_total_ms;
        let control_topology = last_pair.0.mesh.topology_report();
        let candidate_topology = last_pair.1.mesh.topology_report();
        let control_volume = control_topology.absolute_volume();
        let relative_volume_error = (candidate_topology.absolute_volume() - control_volume).abs()
            / control_volume.max(f64::EPSILON);
        eprintln!(
            "{:<10} welded {:>8.3} ms/tick  soup {:>8.3} ms/tick  speedup {:>6.3}x  p95 {:>8.3} -> {:>8.3}",
            fixture.label,
            welded_preview.median_total_ms,
            triangle_soup_preview.median_total_ms,
            candidate_speedup,
            welded_preview.p95_total_ms,
            triangle_soup_preview.p95_total_ms,
        );
        cases.push(PreviewTriangleSoupAbCase {
            scale: fixture.label.clone(),
            fixture_kind: fixture.kind.to_owned(),
            resolution: fixture.resolution,
            input_triangles: fixture.a.triangle_count() + fixture.b.triangle_count(),
            welded_preview,
            triangle_soup_preview,
            control_triangle_soup: last_pair.0.triangle_soup,
            candidate_triangle_soup: last_pair.1.triangle_soup,
            candidate_speedup,
            median_delta_ms,
            median_delta_percent,
            combined_mad_ms,
            clears_combined_mad: median_delta_ms > combined_mad_ms,
            exact_canonical_geometry: true,
            exact_triangle_count: last_pair.0.mesh.triangle_count()
                == last_pair.1.mesh.triangle_count(),
            quality_gate_closed_manifold: control_topology.is_closed_manifold()
                && candidate_topology.is_closed_manifold(),
            quality_gate_relative_volume_error: relative_volume_error,
        });
    }

    let report = PreviewTriangleSoupAbReport {
        schema: 1,
        protocol: "boolcompute-completed-preview-triangle-soup-session-ab-v1",
        git_commit: command_output("git", &["rev-parse", "HEAD"]),
        binary_source_state: binary_source_state.to_owned(),
        rustc: command_output("rustc", &["--version"]),
        os: os_description(),
        architecture: env::consts::ARCH.to_owned(),
        adapter: AdapterReport {
            name: adapter.name,
            backend: adapter.backend,
            device_type: adapter.device_type,
            driver: adapter.driver,
            driver_info: adapter.driver_info,
            timestamp_queries: adapter.timestamp_queries,
        },
        warmups: 1,
        iterations: cli.iterations,
        ticks_per_sample,
        cases,
    };
    let json = serde_json::to_string_pretty(&report)?;
    if let Some(output) = cli.output.as_deref() {
        if let Some(parent) = output.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(output, format!("{json}\n"))?;
        eprintln!("wrote {}", output.display());
    } else {
        println!("{json}");
    }
    Ok(())
}

fn preview_triangle_soup_ab_engine(cli: &Cli, triangle_soup: bool) -> Result<GpuEngine> {
    GpuEngine::builder()
        .gpu_difference_region_dispatch(cli.gpu_difference_region_dispatch)
        .gpu_surface_cell_mask(cli.gpu_surface_cell_mask)
        .gpu_preview_fast_path(true)
        .gpu_preview_triangle_soup(triangle_soup)
        .gpu_bvh_leaf_triangle_packing(cli.gpu_bvh_leaf_triangle_packing)
        .parallel_extraction(cli.parallel_extraction)
        .parallel_validation(cli.parallel_validation)
        .build_blocking()
}

fn preview_session_run(
    engine: &GpuEngine,
    fixture: &PreparedFixture,
    request: BooleanRequest,
    ticks: usize,
) -> Result<PreviewSessionRun> {
    let started = Instant::now();
    let mut latest = None;
    for tick in 1..=ticks {
        let resident = engine.dispatch_resident_instances_blocking(
            MeshInstance::new(&fixture.a),
            MeshInstance::translated(
                &fixture.b,
                resident_translation(fixture.cutter_translation, tick, ticks),
            ),
            request,
        )?;
        latest = Some(engine.prepare_render_mesh(resident)?);
    }
    let latest = latest.expect("preview session requires at least one tick");
    let triangle_soup = latest.stats().triangle_soup;
    let info = engine.inspect_render_mesh_blocking(&latest)?;
    let completed_ms_per_tick = milliseconds(started.elapsed()) / ticks as f64;
    let sample = RenderTimingSample {
        total_ms: completed_ms_per_tick,
        active_surface_cells: Some(info.active_surface_cells),
        vertices: info.vertices,
        triangles: info.indices / 3,
        capacity_overflow: info.capacity_overflow,
    };
    let mesh = engine.readback_render_mesh_blocking(latest)?;
    Ok(PreviewSessionRun {
        sample,
        mesh,
        triangle_soup,
    })
}

fn validate_preview_triangle_soup_pair(
    label: &str,
    control: &PreviewSessionRun,
    candidate: &PreviewSessionRun,
) -> Result<()> {
    let control_topology = control.mesh.topology_report();
    let candidate_topology = candidate.mesh.topology_report();
    if control.sample.capacity_overflow
        || candidate.sample.capacity_overflow
        || control.sample.active_surface_cells != candidate.sample.active_surface_cells
        || control.mesh.triangle_count() != candidate.mesh.triangle_count()
        || !control_topology.is_closed_manifold()
        || !candidate_topology.is_closed_manifold()
        || canonical_render_geometry(&control.mesh) != canonical_render_geometry(&candidate.mesh)
    {
        return Err(crater::Error::InvalidOutput(format!(
            "{label} preview triangle-soup A/B changed the validated Boolean geometry"
        )));
    }
    Ok(())
}

fn canonical_render_geometry(mesh: &Mesh) -> Vec<[[u32; 3]; 3]> {
    let vertices = mesh
        .vertices()
        .iter()
        .map(|vertex| vertex.map(f32::to_bits))
        .collect::<Vec<_>>();
    let mut triangles = mesh
        .triangles()
        .iter()
        .map(|triangle| {
            let positions = [
                vertices[triangle[0] as usize],
                vertices[triangle[1] as usize],
                vertices[triangle[2] as usize],
            ];
            [
                positions,
                [positions[1], positions[2], positions[0]],
                [positions[2], positions[0], positions[1]],
            ]
            .into_iter()
            .min()
            .expect("a triangle has three cyclic rotations")
        })
        .collect::<Vec<_>>();
    triangles.sort_unstable();
    triangles
}

fn summarize_render_timing(samples: Vec<RenderTimingSample>) -> RenderTimingSummary {
    let totals = samples
        .iter()
        .map(|sample| sample.total_ms)
        .collect::<Vec<_>>();
    let median_total_ms = percentile(&totals, 0.5);
    let deviations = totals
        .iter()
        .map(|value| (value - median_total_ms).abs())
        .collect::<Vec<_>>();
    RenderTimingSummary {
        median_total_ms,
        p95_total_ms: percentile(&totals, 0.95),
        mad_total_ms: percentile(&deviations, 0.5),
        samples,
    }
}

fn compact_ab_engine(cli: &Cli, compact: bool) -> Result<GpuEngine> {
    GpuEngine::builder()
        .gpu_difference_region_dispatch(cli.gpu_difference_region_dispatch)
        .gpu_surface_cell_mask(cli.gpu_surface_cell_mask)
        .gpu_compact_surface_readback(compact)
        .gpu_direct_mapped_extraction(false)
        .parallel_extraction(cli.parallel_extraction)
        .parallel_validation(cli.parallel_validation)
        .build_blocking()
}

struct CompactAbMaterialized {
    result: BooleanResult,
    sample: ResidentMaterializationSample,
}

struct CompactAbPair {
    control: CompactAbMaterialized,
    candidate: CompactAbMaterialized,
}

fn compact_ab_pair(
    control: &GpuEngine,
    candidate: &GpuEngine,
    fixture: &PreparedFixture,
    request: BooleanRequest,
    control_first: bool,
) -> Result<CompactAbPair> {
    let run = |engine: &GpuEngine| {
        let resident = engine.dispatch_resident_instances_blocking(
            MeshInstance::new(&fixture.a),
            MeshInstance::translated(&fixture.b, fixture.cutter_translation),
            request,
        )?;
        let (result, sample) = materialize_sample(engine, resident)?;
        Ok::<_, crater::Error>(CompactAbMaterialized { result, sample })
    };
    if control_first {
        Ok(CompactAbPair {
            control: run(control)?,
            candidate: run(candidate)?,
        })
    } else {
        let candidate = run(candidate)?;
        let control = run(control)?;
        Ok(CompactAbPair { control, candidate })
    }
}

fn validate_compact_ab_pair(label: &str, pair: &CompactAbPair) -> Result<()> {
    if pair.control.result.mesh.vertices() != pair.candidate.result.mesh.vertices()
        || pair.control.result.mesh.triangles() != pair.candidate.result.mesh.triangles()
        || pair.control.sample.output_triangles != pair.candidate.sample.output_triangles
        || pair.control.sample.output_volume != pair.candidate.sample.output_volume
    {
        return Err(crater::Error::InvalidOutput(format!(
            "{label} compact A/B changed positions, indices, triangle count, or volume"
        )));
    }
    if pair.control.sample.readback_path != Some("full-field") {
        return Err(crater::Error::InvalidOutput(format!(
            "{label} compact A/B control used {:?}",
            pair.control.sample.readback_path
        )));
    }
    if pair.candidate.sample.readback_path != Some("compact-surface") {
        return Err(crater::Error::InvalidOutput(format!(
            "{label} compact A/B candidate used {:?}",
            pair.candidate.sample.readback_path
        )));
    }
    let active = pair.candidate.sample.active_surface_cells.ok_or_else(|| {
        crater::Error::InvalidOutput(format!(
            "{label} compact A/B candidate omitted active-cell count"
        ))
    })?;
    let capacity = pair.candidate.sample.surface_capacity.ok_or_else(|| {
        crater::Error::InvalidOutput(format!(
            "{label} compact A/B candidate omitted surface capacity"
        ))
    })?;
    if active > capacity {
        return Err(crater::Error::InvalidOutput(format!(
            "{label} compact A/B overflowed {active} active cells into capacity {capacity}"
        )));
    }
    Ok(())
}

const CUTTER_TRANSLATION: Vec3 = Vec3::new(0.55, 0.08, 0.0);

fn selected_fixture_specs(cli: &Cli) -> Vec<FixtureSpec> {
    if let Some(path) = &cli.mesh_a {
        return vec![FixtureSpec::RealGltf {
            path: path.clone(),
            label: cli
                .fixture_label
                .clone()
                .expect("real fixture label is finalized by CLI parsing"),
            resolution: cli
                .fixture_resolution
                .expect("real fixture resolution is finalized by CLI parsing"),
            cutter_radius: cli.fixture_cutter_radius.unwrap_or(0.62),
            exact_position_weld: cli.exact_position_weld,
        }];
    }
    cli.scales
        .iter()
        .copied()
        .map(FixtureSpec::Procedural)
        .collect()
}

fn prepare_fixture(
    fixture_spec: &FixtureSpec,
    cli: &Cli,
) -> std::result::Result<PreparedFixture, Box<dyn std::error::Error>> {
    let mut fixture = fixture_spec.prepare()?;
    if let Some(translation) = cli.cutter_translation {
        fixture.cutter_translation = translation;
    }
    Ok(fixture)
}

impl FixtureSpec {
    fn prepare(&self) -> std::result::Result<PreparedFixture, Box<dyn std::error::Error>> {
        match self {
            Self::Procedural(scale) => {
                let spec = scale.fixture();
                eprintln!(
                    "generating {} fixture ({} × {} UV grid)",
                    scale.name(),
                    spec.segments,
                    spec.rings
                );
                let (a, b) = make_fixture(spec)?;
                Ok(PreparedFixture {
                    label: scale.name().to_owned(),
                    kind: "procedural",
                    resolution: spec.resolution,
                    a,
                    b,
                    cutter_translation: CUTTER_TRANSLATION,
                })
            }
            Self::RealGltf {
                path,
                label,
                resolution,
                cutter_radius,
                exact_position_weld,
            } => {
                eprintln!(
                    "loading real glTF fixture {} from {}",
                    label,
                    path.display()
                );
                let mut source = gltf_mesh::load(path)?;
                let source_topology = source.topology_report();
                eprintln!(
                    "source mesh: {} vertices, {} triangles, closed={}, boundary={}, non-manifold={}",
                    source.vertex_count(),
                    source.triangle_count(),
                    source_topology.is_closed_manifold(),
                    source_topology.boundary_edges,
                    source_topology.non_manifold_edges,
                );
                let kind = if *exact_position_weld {
                    source = gltf_mesh::weld_exact_positions(&source)?;
                    let topology = source.topology_report();
                    eprintln!(
                        "exact-position weld: {} vertices, {} triangles, closed={}, boundary={}, non-manifold={}, orientation-conflicts={}",
                        source.vertex_count(),
                        source.triangle_count(),
                        topology.is_closed_manifold(),
                        topology.boundary_edges,
                        topology.non_manifold_edges,
                        topology.orientation_conflicts,
                    );
                    "real-gltf-exact-welded"
                } else {
                    "real-gltf"
                };
                let a = gltf_mesh::normalize_longest_extent(&source, 2.0)?;
                let b = make_default_cutter(*cutter_radius)?;
                Ok(PreparedFixture {
                    label: label.clone(),
                    kind,
                    resolution: *resolution,
                    a,
                    b,
                    cutter_translation: CUTTER_TRANSLATION,
                })
            }
        }
    }
}

fn input_mesh_report(mesh: &Mesh) -> InputMeshReport {
    let topology = mesh.topology_report();
    InputMeshReport {
        vertices: mesh.vertex_count(),
        triangles: mesh.triangle_count(),
        fingerprint: mesh.fingerprint().to_string(),
        closed_manifold: topology.is_closed_manifold(),
        boundary_edges: topology.boundary_edges,
        non_manifold_edges: topology.non_manifold_edges,
        orientation_conflicts: topology.orientation_conflicts,
        degenerate_triangles: topology.degenerate_triangles,
    }
}

fn export_fixtures(
    directory: &Path,
    fixture_specs: &[FixtureSpec],
    cli: &Cli,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    fs::create_dir_all(directory)?;
    let mut cases = Vec::with_capacity(fixture_specs.len());
    let mut exported_cutter_translation = None;
    for fixture_spec in fixture_specs {
        let fixture = prepare_fixture(fixture_spec, cli)?;
        record_exported_cutter_translation(
            &mut exported_cutter_translation,
            fixture.cutter_translation,
        )?;
        let a_name = format!("{}-a.obj", fixture.label);
        let b_name = format!("{}-b.obj", fixture.label);
        write_obj(&directory.join(&a_name), &fixture.a, Vec3::ZERO)?;
        write_obj(
            &directory.join(&b_name),
            &fixture.b,
            fixture.cutter_translation,
        )?;

        let bounds = fixture.a.bounds().union(
            fixture
                .b
                .bounds()
                .transformed(Mat4::from_translation(fixture.cutter_translation)),
        );
        let baked_b = fixture
            .b
            .transformed(Mat4::from_translation(fixture.cutter_translation))?;
        cases.push(FixtureCase {
            scale: fixture.label.clone(),
            fixture_kind: fixture.kind.to_owned(),
            resolution: fixture.resolution,
            a: a_name,
            b: b_name,
            a_fingerprint: fixture.a.fingerprint().to_string(),
            b_local_fingerprint: fixture.b.fingerprint().to_string(),
            b_baked_fingerprint: baked_b.fingerprint().to_string(),
            input_vertices: fixture.a.vertex_count() + fixture.b.vertex_count(),
            input_triangles: fixture.a.triangle_count() + fixture.b.triangle_count(),
            a_closed_manifold: fixture.a.topology_report().is_closed_manifold(),
            b_closed_manifold: fixture.b.topology_report().is_closed_manifold(),
            bounding_box: FixtureBounds {
                min: bounds.min.to_array(),
                max: bounds.max.to_array(),
            },
        });
        eprintln!(
            "exported {:<18} {:>9} triangles to {}",
            fixture.label,
            fixture.a.triangle_count() + fixture.b.triangle_count(),
            directory.display()
        );
    }

    let manifest = FixtureManifest {
        schema: 3,
        generator: "crater-bench",
        operation: "difference",
        b_vertex_frame: "baked-world-at-cutter-translation",
        cutter_translation: exported_cutter_translation
            .ok_or("cannot export an empty fixture set")?
            .to_array(),
        cases,
    };
    fs::write(
        directory.join("fixtures.json"),
        format!("{}\n", serde_json::to_string_pretty(&manifest)?),
    )?;
    Ok(())
}

fn record_exported_cutter_translation(
    recorded: &mut Option<Vec3>,
    translation: Vec3,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    if let Some(previous) = *recorded
        && previous.to_array() != translation.to_array()
    {
        return Err(format!(
            "fixture export requires one common cutter translation; saw {previous:?} and {translation:?}"
        )
        .into());
    }
    *recorded = Some(translation);
    Ok(())
}

fn write_obj(path: &Path, mesh: &Mesh, translation: Vec3) -> std::io::Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    writeln!(writer, "# BoolCompute deterministic benchmark fixture")?;
    for vertex in mesh.vertices() {
        let position = Vec3::from(*vertex) + translation;
        writeln!(writer, "v {} {} {}", position.x, position.y, position.z)?;
    }
    for triangle in mesh.triangles() {
        writeln!(
            writer,
            "f {} {} {}",
            triangle[0] + 1,
            triangle[1] + 1,
            triangle[2] + 1
        )?;
    }
    writer.flush()
}

struct ExecutedSample {
    backend_selected: Backend,
    sample: RunSample,
}

fn run_sample(
    engine: &GpuEngine,
    a: &Mesh,
    b: &Mesh,
    cutter_translation: Vec3,
    resolution: u32,
    backend: Backend,
    algorithm: BooleanAlgorithm,
) -> Result<ExecutedSample> {
    let result = engine.boolean_instances_blocking(
        MeshInstance::new(a),
        MeshInstance::translated(b, cutter_translation),
        BooleanRequest {
            algorithm,
            operation: BooleanOperation::Difference,
            backend,
            resolution,
            ..BooleanRequest::default()
        },
    )?;
    let stats = &result.stats;
    let topology = &result.diagnostics.output;
    Ok(ExecutedSample {
        backend_selected: stats.backend,
        sample: RunSample {
            total_ms: milliseconds(stats.total_time),
            prepare_ms: milliseconds(stats.prepare_time),
            field_ms: milliseconds(stats.field_time),
            kernel_ms: stats.gpu_kernel_time.map(milliseconds),
            transfer_ms: stats.gpu_transfer_time.map(milliseconds),
            extraction_ms: milliseconds(stats.extraction_time),
            validation_ms: milliseconds(stats.validation_time),
            output_triangles: stats.output_triangles,
            output_volume: topology.absolute_volume(),
            output_closed_manifold: topology.is_closed_manifold(),
            output_boundary_edges: topology.boundary_edges,
            output_non_manifold_edges: topology.non_manifold_edges,
            output_orientation_conflicts: topology.orientation_conflicts,
            output_degenerate_triangles: topology.degenerate_triangles,
            bvh_hits: stats.cache.bvh_hits,
            bvh_misses: stats.cache.bvh_misses,
            gpu_scene_hits: stats.cache.gpu_scene_hits,
            gpu_scene_misses: stats.cache.gpu_scene_misses,
            gpu_resident_bytes: stats.cache.gpu_resident_bytes,
            gpu_entry_count: stats.cache.gpu_entry_count,
            gpu_field_hits: stats.cache.gpu_field_hits,
            gpu_field_misses: stats.cache.gpu_field_misses,
            gpu_field_resident_bytes: stats.cache.gpu_field_resident_bytes,
            gpu_field_entry_count: stats.cache.gpu_field_entry_count,
            gpu_scratch_hits: stats.cache.gpu_scratch_hits,
            gpu_scratch_misses: stats.cache.gpu_scratch_misses,
            gpu_scratch_resident_bytes: stats.cache.gpu_scratch_resident_bytes,
            gpu_scratch_entry_count: stats.cache.gpu_scratch_entry_count,
            surface_preview_plan_hits: stats.cache.surface_preview_plan_hits,
            surface_preview_plan_misses: stats.cache.surface_preview_plan_misses,
            surface_preview_plan_resident_bytes: stats.cache.surface_preview_plan_resident_bytes,
            surface_preview_plan_entry_count: stats.cache.surface_preview_plan_entry_count,
            surface_materialized_hits: stats.cache.surface_materialized_hits,
            surface_materialized_misses: stats.cache.surface_materialized_misses,
        },
    })
}

fn prepare_inputs(
    engine: &GpuEngine,
    a: &Mesh,
    b: &Mesh,
    backend: Backend,
    algorithm: BooleanAlgorithm,
) -> Result<InputPreparationReport> {
    if backend == Backend::Gpu && algorithm == BooleanAlgorithm::Surface {
        let preparation = engine.prepare_surface_inputs(a, b)?;
        return Ok(InputPreparationReport {
            total_ms: milliseconds(preparation.elapsed),
            cpu_ms: milliseconds(preparation.cpu.elapsed),
            cache_hits: preparation.cpu.cache_hits,
            cache_misses: preparation.cpu.cache_misses,
            resident_bytes: preparation.cpu.resident_bytes,
            entry_count: preparation.cpu.entry_count,
            gpu_scene_hit: Some(preparation.scene_cache_hit),
            gpu_resident_bytes: preparation.gpu_resident_bytes,
            gpu_entry_count: preparation.gpu_entry_count,
        });
    }
    let preparation = engine.prepare_meshes(a, b);
    Ok(InputPreparationReport {
        total_ms: milliseconds(preparation.elapsed),
        cpu_ms: milliseconds(preparation.elapsed),
        cache_hits: preparation.cache_hits,
        cache_misses: preparation.cache_misses,
        resident_bytes: preparation.resident_bytes,
        entry_count: preparation.entry_count,
        gpu_scene_hit: None,
        gpu_resident_bytes: 0,
        gpu_entry_count: 0,
    })
}

fn run_resident_suite(
    engine: &GpuEngine,
    fixture: &PreparedFixture,
    warm_ticks: usize,
    materialization_iterations: usize,
    full_cold: &RunSample,
    full_warm: &RunSummary,
) -> Result<ResidentGpuReport> {
    engine.clear_cache();
    let request = BooleanRequest {
        algorithm: crater::BooleanAlgorithm::Field,
        operation: BooleanOperation::Difference,
        backend: Backend::Gpu,
        resolution: fixture.resolution,
        ..BooleanRequest::default()
    };
    let cold_field = engine.dispatch_resident_instances_blocking(
        MeshInstance::new(&fixture.a),
        MeshInstance::translated(
            &fixture.b,
            resident_translation(fixture.cutter_translation, 0, warm_ticks),
        ),
        request,
    )?;
    let cold = resident_tick_sample(cold_field.stats());
    drop(cold_field);

    let mut warm_samples = Vec::with_capacity(warm_ticks);
    let mut latest = None;
    for tick in 1..=warm_ticks {
        let field = engine.dispatch_resident_instances_blocking(
            MeshInstance::new(&fixture.a),
            MeshInstance::translated(
                &fixture.b,
                resident_translation(fixture.cutter_translation, tick, warm_ticks),
            ),
            request,
        )?;
        warm_samples.push(resident_tick_sample(field.stats()));
        latest = Some(field);
    }
    let latest = latest.expect("resident suite requires at least one warm tick");
    let final_translation =
        resident_translation(fixture.cutter_translation, warm_ticks, warm_ticks);
    let (expected_fingerprint, first_materialization) = run_materialization_sample(engine, latest)?;
    let mut materialization_samples = Vec::with_capacity(materialization_iterations);
    materialization_samples.push(first_materialization.clone());
    for _ in 1..materialization_iterations {
        let field = engine.dispatch_resident_instances_blocking(
            MeshInstance::new(&fixture.a),
            MeshInstance::translated(&fixture.b, final_translation),
            request,
        )?;
        let (fingerprint, sample) = run_materialization_sample(engine, field)?;
        if fingerprint != expected_fingerprint
            || sample.output_triangles != first_materialization.output_triangles
            || sample.output_volume != first_materialization.output_volume
            || sample.readback_path != first_materialization.readback_path
            || sample.active_surface_cells != first_materialization.active_surface_cells
            || sample.surface_capacity != first_materialization.surface_capacity
            || sample.copied_bytes != first_materialization.copied_bytes
        {
            return Err(crater::Error::InvalidOutput(
                "repeated resident materialization changed the deterministic output".to_owned(),
            ));
        }
        materialization_samples.push(sample);
    }
    let final_materialization_incremental_ms = first_materialization.incremental_total_ms;
    let materialization = summarize_materialization(materialization_samples);
    let warm = summarize_resident(warm_samples);
    let projected_materialize_every_tick_total_ms =
        full_cold.total_ms + full_warm.median_total_ms * warm_ticks as f64;
    let deferred_session_total_ms =
        cold.total_ms + warm.actual_total_ms + final_materialization_incremental_ms;
    let tick_count = warm_ticks + 1;

    Ok(ResidentGpuReport {
        warm_ticks,
        cold,
        warm,
        final_cutter_translation: final_translation.to_array(),
        final_materialization_incremental_ms,
        final_output_triangles: first_materialization.output_triangles,
        final_output_volume: first_materialization.output_volume,
        final_output_closed_manifold: true,
        materialization,
        projected_materialize_every_tick_total_ms,
        deferred_session_total_ms,
        deferred_amortized_ms_per_tick: deferred_session_total_ms / tick_count as f64,
        projected_speedup: projected_materialize_every_tick_total_ms
            / deferred_session_total_ms.max(f64::EPSILON),
    })
}

fn run_materialization_sample(
    engine: &GpuEngine,
    resident: crater::GpuResidentField,
) -> Result<(String, ResidentMaterializationSample)> {
    let (materialized, sample) = materialize_sample(engine, resident)?;
    Ok((materialized.mesh.fingerprint().to_string(), sample))
}

fn materialize_sample(
    engine: &GpuEngine,
    resident: crater::GpuResidentField,
) -> Result<(BooleanResult, ResidentMaterializationSample)> {
    let resident_total = resident.stats().total_time;
    let resident_transfer = resident.stats().gpu_overhead_time;
    let materialized = engine.materialize_resident_blocking(resident)?;
    if !materialized.diagnostics.output.is_closed_manifold() {
        return Err(crater::Error::InvalidOutput(format!(
            "resident suite produced an open final mesh: {:#?}",
            materialized.diagnostics.output
        )));
    }
    let stats = &materialized.stats;
    let topology = &materialized.diagnostics.output;
    let readback = stats.gpu_readback;
    let sample = ResidentMaterializationSample {
        incremental_total_ms: milliseconds(stats.total_time.saturating_sub(resident_total)),
        incremental_transfer_ms: stats
            .gpu_transfer_time
            .map(|time| milliseconds(time.saturating_sub(resident_transfer))),
        extraction_ms: milliseconds(stats.extraction_time),
        validation_ms: milliseconds(stats.validation_time),
        output_triangles: materialized.mesh.triangle_count(),
        output_volume: topology.absolute_volume(),
        output_closed_manifold: true,
        readback_path: readback.map(|stats| gpu_readback_path(stats.path)),
        active_surface_cells: readback.and_then(|stats| stats.active_surface_cells),
        surface_capacity: readback.and_then(|stats| stats.surface_capacity),
        copied_bytes: readback.map(|stats| stats.copied_bytes),
    };
    Ok((materialized, sample))
}

fn gpu_readback_path(path: GpuReadbackPath) -> &'static str {
    match path {
        GpuReadbackPath::FullField => "full-field",
        GpuReadbackPath::DirectMappedField => "direct-mapped-field",
        GpuReadbackPath::CompactSurface => "compact-surface",
        GpuReadbackPath::CompactOverflowFallback => "compact-overflow-fallback",
        GpuReadbackPath::RenderMesh => "render-mesh",
        GpuReadbackPath::SurfaceMesh => "surface-mesh",
    }
}

fn summarize_materialization(
    samples: Vec<ResidentMaterializationSample>,
) -> ResidentMaterializationSummary {
    let total = samples
        .iter()
        .map(|sample| sample.incremental_total_ms)
        .collect::<Vec<_>>();
    let median_total_ms = percentile(&total, 0.5);
    let deviations = total
        .iter()
        .map(|value| (value - median_total_ms).abs())
        .collect::<Vec<_>>();
    ResidentMaterializationSummary {
        iterations: samples.len(),
        median_total_ms,
        p95_total_ms: percentile(&total, 0.95),
        mad_total_ms: percentile(&deviations, 0.5),
        median_transfer_ms: optional_median(
            samples
                .iter()
                .filter_map(|sample| sample.incremental_transfer_ms),
        ),
        median_extraction_ms: percentile(
            &samples
                .iter()
                .map(|sample| sample.extraction_ms)
                .collect::<Vec<_>>(),
            0.5,
        ),
        median_validation_ms: percentile(
            &samples
                .iter()
                .map(|sample| sample.validation_ms)
                .collect::<Vec<_>>(),
            0.5,
        ),
        samples,
    }
}

fn resident_tick_sample(stats: &crater::GpuResidentStats) -> ResidentTickSample {
    ResidentTickSample {
        profiled: stats.profiled,
        total_ms: milliseconds(stats.total_time),
        prepare_ms: milliseconds(stats.prepare_time),
        dispatch_ms: milliseconds(stats.dispatch_time),
        kernel_ms: stats.gpu_kernel_time.map(milliseconds),
        overhead_ms: milliseconds(stats.gpu_overhead_time),
        bvh_hits: stats.cache.bvh_hits,
        bvh_misses: stats.cache.bvh_misses,
        gpu_scene_hits: stats.cache.gpu_scene_hits,
        gpu_scene_misses: stats.cache.gpu_scene_misses,
        gpu_field_hits: stats.cache.gpu_field_hits,
        gpu_field_misses: stats.cache.gpu_field_misses,
        gpu_scratch_hits: stats.cache.gpu_scratch_hits,
        gpu_scratch_misses: stats.cache.gpu_scratch_misses,
        gpu_scratch_resident_bytes: stats.cache.gpu_scratch_resident_bytes,
        gpu_scratch_entry_count: stats.cache.gpu_scratch_entry_count,
    }
}

fn summarize_resident(samples: Vec<ResidentTickSample>) -> ResidentTickSummary {
    let total = samples
        .iter()
        .map(|sample| sample.total_ms)
        .collect::<Vec<_>>();
    let median_total_ms = percentile(&total, 0.5);
    let deviations = total
        .iter()
        .map(|value| (value - median_total_ms).abs())
        .collect::<Vec<_>>();
    ResidentTickSummary {
        median_total_ms,
        p95_total_ms: percentile(&total, 0.95),
        mad_total_ms: percentile(&deviations, 0.5),
        median_prepare_ms: percentile(
            &samples
                .iter()
                .map(|sample| sample.prepare_ms)
                .collect::<Vec<_>>(),
            0.5,
        ),
        median_dispatch_ms: percentile(
            &samples
                .iter()
                .map(|sample| sample.dispatch_ms)
                .collect::<Vec<_>>(),
            0.5,
        ),
        median_kernel_ms: optional_median(samples.iter().filter_map(|sample| sample.kernel_ms)),
        median_overhead_ms: percentile(
            &samples
                .iter()
                .map(|sample| sample.overhead_ms)
                .collect::<Vec<_>>(),
            0.5,
        ),
        actual_total_ms: total.iter().sum(),
        samples,
    }
}

fn make_fixture(fixture: ScaleFixture) -> Result<(Mesh, Mesh)> {
    Ok((
        deformed_sphere(1.0, fixture.segments, fixture.rings)?,
        make_default_cutter(0.82)?,
    ))
}

fn make_default_cutter(radius: f32) -> Result<Mesh> {
    uv_sphere(radius, DEFAULT_CUTTER_SEGMENTS, DEFAULT_CUTTER_RINGS)
}

fn summarize(samples: Vec<RunSample>) -> RunSummary {
    let total: Vec<_> = samples.iter().map(|sample| sample.total_ms).collect();
    let median_total_ms = percentile(&total, 0.5);
    let deviations: Vec<_> = total
        .iter()
        .map(|value| (value - median_total_ms).abs())
        .collect();
    RunSummary {
        median_total_ms,
        p95_total_ms: percentile(&total, 0.95),
        p99_total_ms: percentile(&total, 0.99),
        mad_total_ms: percentile(&deviations, 0.5),
        median_prepare_ms: percentile(
            &samples
                .iter()
                .map(|sample| sample.prepare_ms)
                .collect::<Vec<_>>(),
            0.5,
        ),
        median_field_ms: percentile(
            &samples
                .iter()
                .map(|sample| sample.field_ms)
                .collect::<Vec<_>>(),
            0.5,
        ),
        median_kernel_ms: optional_median(samples.iter().filter_map(|sample| sample.kernel_ms)),
        median_transfer_ms: optional_median(samples.iter().filter_map(|sample| sample.transfer_ms)),
        median_extraction_ms: percentile(
            &samples
                .iter()
                .map(|sample| sample.extraction_ms)
                .collect::<Vec<_>>(),
            0.5,
        ),
        median_validation_ms: percentile(
            &samples
                .iter()
                .map(|sample| sample.validation_ms)
                .collect::<Vec<_>>(),
            0.5,
        ),
        output_triangles: samples[0].output_triangles,
        output_volume: samples[0].output_volume,
        output_closed_manifold: samples[0].output_closed_manifold,
        samples,
    }
}

fn optional_median(values: impl Iterator<Item = f64>) -> Option<f64> {
    let values: Vec<_> = values.collect();
    (!values.is_empty()).then(|| percentile(&values, 0.5))
}

fn percentile(values: &[f64], percentile: f64) -> f64 {
    let mut values = values.to_vec();
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let index = ((values.len() - 1) as f64 * percentile).ceil() as usize;
    values[index]
}

fn milliseconds(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000.0
}

fn parse_cli() -> std::result::Result<Cli, String> {
    let mut scales = vec![Scale::Small];
    let mut scale_was_explicit = false;
    let mut mesh_a = None;
    let mut fixture_label = None;
    let mut fixture_resolution = None;
    let mut fixture_cutter_radius = None;
    let mut cutter_translation = None;
    let mut exact_position_weld = false;
    let mut backends = vec![Backend::Cpu, Backend::Gpu, Backend::Auto];
    let mut algorithm = BooleanAlgorithm::Surface;
    let mut iterations = 10;
    let mut moving_poses = false;
    let mut moving_pose_index = None;
    let mut output = None;
    let mut export_fixtures = None;
    let mut resident_ticks = 0;
    let mut gpu_difference_region_dispatch = true;
    let mut gpu_surface_cell_mask = true;
    let mut gpu_compact_surface_readback = false;
    let mut gpu_compact_surface_ab = false;
    let mut gpu_partial_update_ab = false;
    let mut gpu_render_mesh_ab = false;
    let mut gpu_surface_preview_moving = false;
    let mut gpu_preview_fast_ab = false;
    let mut gpu_preview_triangle_soup_ab = false;
    let mut bvh_build_ab = false;
    let mut gpu_bvh_leaf_triangle_packing = true;
    let mut gpu_surface_pair_adaptive_capacity = true;
    let mut gpu_bvh_leaf_triangle_ab = false;
    let mut gpu_direct_mapped_extraction = true;
    let mut parallel_extraction = true;
    let mut parallel_validation = true;
    let mut surface_region_classification = true;
    let mut arguments = env::args().skip(1);
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--scale" => {
                scale_was_explicit = true;
                let value = arguments.next().ok_or("--scale requires a value")?;
                scales = if value == "all" {
                    vec![Scale::Small, Scale::Medium, Scale::Huge, Scale::Giant]
                } else {
                    vec![Scale::parse(&value).ok_or_else(|| {
                        format!("unknown scale '{value}'; expected small|medium|huge|giant|all")
                    })?]
                };
            }
            "--mesh-a" => {
                mesh_a = Some(PathBuf::from(
                    arguments.next().ok_or("--mesh-a requires a path")?,
                ));
            }
            "--fixture-label" => {
                let value = arguments.next().ok_or("--fixture-label requires a value")?;
                fixture_label = Some(sanitize_fixture_label(&value)?);
            }
            "--resolution" => {
                let value = arguments.next().ok_or("--resolution requires a value")?;
                fixture_resolution = Some(
                    value
                        .parse::<u32>()
                        .map_err(|_| "--resolution must be an integer")?,
                );
            }
            "--exact-position-weld" => {
                exact_position_weld = true;
            }
            "--cutter-radius" => {
                let value = arguments.next().ok_or("--cutter-radius requires a value")?;
                let radius = value
                    .parse::<f32>()
                    .map_err(|_| "--cutter-radius must be a number")?;
                if !radius.is_finite() || radius <= 0.0 {
                    return Err("--cutter-radius must be finite and positive".to_owned());
                }
                fixture_cutter_radius = Some(radius);
            }
            "--cutter-translation" => {
                let mut components = [0.0_f32; 3];
                for (axis, component) in ["X", "Y", "Z"].into_iter().zip(&mut components) {
                    let value = arguments.next().ok_or_else(|| {
                        format!("--cutter-translation requires X Y Z; missing {axis}")
                    })?;
                    *component = value
                        .parse::<f32>()
                        .map_err(|_| format!("--cutter-translation {axis} must be a number"))?;
                    if !component.is_finite() {
                        return Err(format!("--cutter-translation {axis} must be finite"));
                    }
                }
                cutter_translation = Some(Vec3::from_array(components));
            }
            "--backend" => {
                let value = arguments.next().ok_or("--backend requires a value")?;
                backends = if value == "all" {
                    vec![Backend::Cpu, Backend::Gpu, Backend::Auto]
                } else {
                    vec![match value.as_str() {
                        "cpu" => Backend::Cpu,
                        "gpu" => Backend::Gpu,
                        "auto" => Backend::Auto,
                        _ => {
                            return Err(format!(
                                "unknown backend '{value}'; expected cpu|gpu|auto|all"
                            ));
                        }
                    }]
                };
            }
            "--algorithm" => {
                let value = arguments.next().ok_or("--algorithm requires a value")?;
                algorithm = match value.as_str() {
                    "surface" => BooleanAlgorithm::Surface,
                    "field" => BooleanAlgorithm::Field,
                    _ => {
                        return Err(format!(
                            "unknown algorithm '{value}'; expected surface|field"
                        ));
                    }
                };
            }
            "--iterations" => {
                let value = arguments.next().ok_or("--iterations requires a value")?;
                iterations = value
                    .parse::<usize>()
                    .map_err(|_| "--iterations must be an integer")?
                    .max(1);
            }
            "--moving-poses" => {
                moving_poses = true;
            }
            "--moving-pose-index" => {
                let value = arguments
                    .next()
                    .ok_or("--moving-pose-index requires a value")?;
                moving_pose_index = Some(
                    value
                        .parse::<usize>()
                        .map_err(|_| "--moving-pose-index must be an integer")?,
                );
                moving_poses = true;
            }
            "--output" => {
                output = Some(PathBuf::from(
                    arguments.next().ok_or("--output requires a path")?,
                ));
            }
            "--export-fixtures" => {
                export_fixtures = Some(PathBuf::from(
                    arguments
                        .next()
                        .ok_or("--export-fixtures requires a directory")?,
                ));
            }
            "--resident-ticks" => {
                let value = arguments
                    .next()
                    .ok_or("--resident-ticks requires a value")?;
                resident_ticks = value
                    .parse::<usize>()
                    .map_err(|_| "--resident-ticks must be an integer")?;
            }
            "--gpu-difference-region" => {
                let value = arguments
                    .next()
                    .ok_or("--gpu-difference-region requires a value")?;
                gpu_difference_region_dispatch = match value.as_str() {
                    "affected" => true,
                    "full" => false,
                    _ => {
                        return Err(format!(
                            "unknown GPU difference region '{value}'; expected affected|full"
                        ));
                    }
                };
            }
            "--gpu-surface-cell-mask" => {
                let value = arguments
                    .next()
                    .ok_or("--gpu-surface-cell-mask requires a value")?;
                gpu_surface_cell_mask = match value.as_str() {
                    "enabled" => true,
                    "disabled" => false,
                    _ => {
                        return Err(format!(
                            "unknown GPU surface-cell mask mode '{value}'; expected enabled|disabled"
                        ));
                    }
                };
            }
            "--gpu-direct-mapped-extraction" => {
                let value = arguments
                    .next()
                    .ok_or("--gpu-direct-mapped-extraction requires a value")?;
                gpu_direct_mapped_extraction = match value.as_str() {
                    "enabled" => true,
                    "disabled" => false,
                    _ => {
                        return Err(format!(
                            "unknown GPU direct-mapped extraction mode '{value}'; expected enabled|disabled"
                        ));
                    }
                };
            }
            "--gpu-compact-surface-readback" => {
                let value = arguments
                    .next()
                    .ok_or("--gpu-compact-surface-readback requires a value")?;
                gpu_compact_surface_readback = match value.as_str() {
                    "enabled" => true,
                    "disabled" => false,
                    _ => {
                        return Err(format!(
                            "unknown GPU compact surface readback mode '{value}'; expected enabled|disabled"
                        ));
                    }
                };
            }
            "--gpu-compact-surface-ab" => {
                gpu_compact_surface_ab = true;
            }
            "--gpu-partial-update-ab" => {
                gpu_partial_update_ab = true;
            }
            "--gpu-render-mesh-ab" => {
                gpu_render_mesh_ab = true;
            }
            "--gpu-surface-preview-moving" => {
                gpu_surface_preview_moving = true;
                moving_poses = true;
            }
            "--gpu-preview-fast-ab" => {
                gpu_preview_fast_ab = true;
            }
            "--gpu-preview-triangle-soup-ab" => {
                gpu_preview_triangle_soup_ab = true;
            }
            "--bvh-build-ab" => {
                bvh_build_ab = true;
            }
            "--gpu-bvh-leaf-triangle-packing" => {
                let value = arguments
                    .next()
                    .ok_or("--gpu-bvh-leaf-triangle-packing requires a value")?;
                gpu_bvh_leaf_triangle_packing = match value.as_str() {
                    "enabled" => true,
                    "disabled" => false,
                    _ => {
                        return Err(format!(
                            "unknown GPU BVH leaf-triangle packing mode '{value}'; expected enabled|disabled"
                        ));
                    }
                };
            }
            "--gpu-bvh-leaf-triangle-ab" => {
                gpu_bvh_leaf_triangle_ab = true;
            }
            "--gpu-surface-pair-adaptive-capacity" => {
                let value = arguments
                    .next()
                    .ok_or("--gpu-surface-pair-adaptive-capacity requires a value")?;
                gpu_surface_pair_adaptive_capacity = match value.as_str() {
                    "enabled" => true,
                    "disabled" => false,
                    _ => {
                        return Err(format!(
                            "unknown GPU Surface-pair adaptive-capacity mode '{value}'; expected enabled|disabled"
                        ));
                    }
                };
            }
            "--extraction" => {
                let value = arguments.next().ok_or("--extraction requires a value")?;
                parallel_extraction = match value.as_str() {
                    "parallel" => true,
                    "sequential" => false,
                    _ => {
                        return Err(format!(
                            "unknown extraction mode '{value}'; expected parallel|sequential"
                        ));
                    }
                };
            }
            "--validation" => {
                let value = arguments.next().ok_or("--validation requires a value")?;
                parallel_validation = match value.as_str() {
                    "parallel" => true,
                    "sequential" => false,
                    _ => {
                        return Err(format!(
                            "unknown validation mode '{value}'; expected parallel|sequential"
                        ));
                    }
                };
            }
            "--surface-region-classification" => {
                let value = arguments
                    .next()
                    .ok_or("--surface-region-classification requires a value")?;
                surface_region_classification = match value.as_str() {
                    "enabled" => true,
                    "disabled" => false,
                    _ => {
                        return Err(format!(
                            "unknown Surface region-classification mode '{value}'; expected enabled|disabled"
                        ));
                    }
                };
            }
            "--help" | "-h" => {
                println!(
                    "crater-bench [--scale small|medium|huge|giant|all] \
                     [--mesh-a model.gltf|model.glb --fixture-label LABEL --resolution N \
                      --cutter-radius R --exact-position-weld] \
                     [--cutter-translation X Y Z] \
                     [--backend cpu|gpu|auto|all] [--iterations N] [--moving-poses] \
                     [--moving-pose-index N] [--output report.json] \
                     [--algorithm surface|field] \
                     [--export-fixtures directory] [--resident-ticks N] \
                     [--gpu-difference-region affected|full] \
                     [--gpu-surface-cell-mask enabled|disabled] \
                     [--gpu-compact-surface-readback enabled|disabled] \
                     [--gpu-compact-surface-ab] \
                     [--gpu-partial-update-ab] \
                     [--gpu-render-mesh-ab] \
                     [--gpu-surface-preview-moving] \
                     [--gpu-preview-fast-ab] [--gpu-preview-triangle-soup-ab] [--bvh-build-ab] \
                     [--gpu-bvh-leaf-triangle-packing enabled|disabled] \
                     [--gpu-bvh-leaf-triangle-ab] \
                     [--gpu-surface-pair-adaptive-capacity enabled|disabled] \
                     [--gpu-direct-mapped-extraction enabled|disabled] \
                     [--extraction parallel|sequential] \
                     [--validation parallel|sequential] \
                     [--surface-region-classification enabled|disabled]"
                );
                std::process::exit(0);
            }
            _ => return Err(format!("unknown argument '{argument}'")),
        }
    }
    if let Some(path) = mesh_a.as_ref() {
        if scale_was_explicit {
            return Err("--mesh-a and --scale select different fixture modes".to_owned());
        }
        let extension = path
            .extension()
            .and_then(|extension| extension.to_str())
            .unwrap_or_default();
        if !extension.eq_ignore_ascii_case("gltf") && !extension.eq_ignore_ascii_case("glb") {
            return Err("--mesh-a currently accepts .gltf or .glb files".to_owned());
        }
        if fixture_label.is_none() {
            let stem = path
                .file_stem()
                .and_then(|stem| stem.to_str())
                .ok_or("--mesh-a path has no usable filename")?;
            fixture_label = Some(sanitize_fixture_label(&format!("real-{stem}"))?);
        }
        fixture_resolution.get_or_insert(96);
    } else if fixture_label.is_some()
        || fixture_resolution.is_some()
        || fixture_cutter_radius.is_some()
        || exact_position_weld
    {
        return Err(
            "--fixture-label, --resolution, --cutter-radius, and --exact-position-weld require --mesh-a"
                .to_owned(),
        );
    }
    if let Some(index) = moving_pose_index
        && !(1..=iterations).contains(&index)
    {
        return Err(format!(
            "--moving-pose-index must be between 1 and --iterations ({iterations})"
        ));
    }
    Ok(Cli {
        scales,
        mesh_a,
        fixture_label,
        fixture_resolution,
        fixture_cutter_radius,
        cutter_translation,
        exact_position_weld,
        backends,
        algorithm,
        iterations,
        moving_poses,
        moving_pose_index,
        output,
        export_fixtures,
        resident_ticks,
        gpu_difference_region_dispatch,
        gpu_surface_cell_mask,
        gpu_compact_surface_readback,
        gpu_compact_surface_ab,
        gpu_partial_update_ab,
        gpu_render_mesh_ab,
        gpu_surface_preview_moving,
        gpu_preview_fast_ab,
        gpu_preview_triangle_soup_ab,
        bvh_build_ab,
        gpu_bvh_leaf_triangle_packing,
        gpu_surface_pair_adaptive_capacity,
        gpu_bvh_leaf_triangle_ab,
        gpu_direct_mapped_extraction,
        parallel_extraction,
        parallel_validation,
        surface_region_classification,
    })
}

fn sanitize_fixture_label(value: &str) -> std::result::Result<String, String> {
    if value.is_empty()
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
    {
        return Err(
            "fixture labels must contain only ASCII letters, digits, '-' or '_'".to_owned(),
        );
    }
    Ok(value.to_owned())
}

fn backend_name(backend: Backend) -> &'static str {
    match backend {
        Backend::Auto => "auto",
        Backend::Cpu => "cpu",
        Backend::Gpu => "gpu",
    }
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
    use super::*;

    #[test]
    fn procedural_scales_keep_default_cutter_tessellation() {
        let expected_cutter_triangles =
            2 * DEFAULT_CUTTER_SEGMENTS as usize * (DEFAULT_CUTTER_RINGS as usize - 1);
        let cutter = make_default_cutter(0.82).unwrap();
        assert_eq!(cutter.triangle_count(), expected_cutter_triangles);
    }

    #[test]
    fn fixture_manifest_records_the_actual_overridden_cutter_translation() {
        let overridden = Vec3::new(-0.25, 0.75, 1.5);
        let mut recorded = None;
        record_exported_cutter_translation(&mut recorded, overridden).unwrap();
        assert_eq!(recorded.unwrap().to_array(), overridden.to_array());
        assert_ne!(overridden.to_array(), CUTTER_TRANSLATION.to_array());
    }
}
