#![cfg(feature = "gpu-core")]

use crater::primitives::{cube, deformed_sphere, sheet, uv_sphere};
use crater::{
    Backend, BooleanAlgorithm, BooleanOperand, BooleanOperation, BooleanRequest, FillRule,
    GpuEngine, GpuMeshPatchSession, Mat4, Mesh, MeshInstance, Quat, TriangleProvenance, Vec3,
};

fn report_field_mesh_mismatch(
    reference: (&str, &Mesh),
    candidates: &[(&str, &Mesh)],
    engines: &[(&str, &GpuEngine)],
) {
    let (reference_name, reference_mesh) = reference;
    let reference_fingerprint = reference_mesh.fingerprint();
    if candidates
        .iter()
        .all(|(_, mesh)| mesh.fingerprint() == reference_fingerprint)
    {
        return;
    }

    eprintln!("GPU Field exact-mesh mismatch diagnostics:");
    for (name, engine) in engines {
        eprintln!("  {name} adapter: {:?}", engine.adapter_info());
    }
    for (name, mesh) in std::iter::once(&reference).chain(candidates.iter()) {
        eprintln!(
            "  {name}: fingerprint={:?}, vertices={}, triangles={}",
            mesh.fingerprint(),
            mesh.vertices().len(),
            mesh.triangle_count(),
        );
    }
    for (name, mesh) in candidates {
        if mesh.fingerprint() == reference_fingerprint {
            continue;
        }
        let first_vertex_component = mesh
            .vertices()
            .iter()
            .zip(reference_mesh.vertices())
            .enumerate()
            .find_map(|(vertex, (actual, expected))| {
                (0..3).find_map(|component| {
                    (actual[component].to_bits() != expected[component].to_bits()).then_some((
                        vertex,
                        component,
                        actual[component],
                        expected[component],
                    ))
                })
            });
        if let Some((vertex, component, actual, expected)) = first_vertex_component {
            eprintln!(
                "  {name} vs {reference_name}: first vertex bit mismatch at [{vertex}][{component}]: \
                 actual={actual:?} (0x{:08x}), reference={expected:?} (0x{:08x})",
                actual.to_bits(),
                expected.to_bits(),
            );
        } else {
            eprintln!("  {name} vs {reference_name}: no vertex bit mismatch in shared prefix");
        }
        let first_triangle = mesh
            .triangles()
            .iter()
            .zip(reference_mesh.triangles())
            .enumerate()
            .find(|(_, (actual, expected))| actual != expected);
        if let Some((triangle, (actual, expected))) = first_triangle {
            eprintln!(
                "  {name} vs {reference_name}: first triangle mismatch at [{triangle}]: \
                 actual={actual:?}, reference={expected:?}"
            );
        } else {
            eprintln!("  {name} vs {reference_name}: no triangle mismatch in shared prefix");
        }
    }
}

#[test]
fn explicit_surface_input_residency_does_not_cache_a_boolean_result() {
    let engine = match GpuEngine::new_blocking() {
        Ok(engine) => engine,
        Err(error) => {
            eprintln!("skipping GPU input-residency test: {error}");
            return;
        }
    };
    let a = cube(2.0).unwrap();
    let b = uv_sphere(0.85, 20, 12).unwrap();
    let preparation = engine.prepare_surface_inputs(&a, &b).unwrap();
    assert_eq!(preparation.cpu.cache_hits, 0);
    assert_eq!(preparation.cpu.cache_misses, 2);
    assert!(!preparation.scene_cache_hit);
    assert_eq!(preparation.gpu_entry_count, 1);
    assert!(preparation.gpu_resident_bytes > 0);

    let result = engine
        .boolean_instances_blocking(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, Vec3::new(0.65, 0.07, 0.03)),
            BooleanRequest {
                algorithm: BooleanAlgorithm::Surface,
                operation: BooleanOperation::Difference,
                backend: Backend::Gpu,
                ..BooleanRequest::default()
            },
        )
        .unwrap();
    assert_eq!(result.stats.cache.bvh_hits, 2);
    assert_eq!(result.stats.cache.gpu_scene_hits, 1);
    assert_eq!(result.stats.cache.gpu_scene_misses, 0);
    assert_eq!(result.stats.cache.surface_preview_plan_hits, 0);
    assert_eq!(result.stats.cache.surface_materialized_hits, 0);
    assert!(result.diagnostics.output.is_closed_manifold());

    let cached = engine
        .boolean_instances_blocking(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, Vec3::new(0.65, 0.07, 0.03)),
            BooleanRequest {
                algorithm: BooleanAlgorithm::Surface,
                operation: BooleanOperation::Difference,
                backend: Backend::Gpu,
                ..BooleanRequest::default()
            },
        )
        .unwrap();
    assert_eq!(cached.stats.cache.surface_materialized_hits, 1);
    drop(cached);

    engine.clear_result_cache();
    let result_cold_over_resident_inputs = engine
        .boolean_instances_blocking(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, Vec3::new(0.65, 0.07, 0.03)),
            BooleanRequest {
                algorithm: BooleanAlgorithm::Surface,
                operation: BooleanOperation::Difference,
                backend: Backend::Gpu,
                ..BooleanRequest::default()
            },
        )
        .unwrap();
    assert_eq!(result_cold_over_resident_inputs.stats.cache.bvh_hits, 2);
    assert_eq!(
        result_cold_over_resident_inputs.stats.cache.gpu_scene_hits,
        1
    );
    assert_eq!(
        result_cold_over_resident_inputs
            .stats
            .cache
            .surface_preview_plan_hits,
        0
    );
    assert_eq!(
        result_cold_over_resident_inputs
            .stats
            .cache
            .surface_materialized_hits,
        0
    );
    assert!(
        result_cold_over_resident_inputs
            .diagnostics
            .output
            .is_closed_manifold()
    );
}

#[test]
fn gpu_surface_bvh_pairs_match_the_cpu_surface_mesh_and_reuse_scene() {
    let engine = match GpuEngine::new_blocking() {
        Ok(engine) => engine,
        Err(error) => {
            eprintln!("skipping GPU Surface differential test: {error}");
            return;
        }
    };
    let a = cube(2.0).unwrap();
    let b = uv_sphere(0.85, 20, 12).unwrap();
    let instance_b = MeshInstance::translated(&b, Vec3::new(0.65, 0.07, 0.03));
    let request = BooleanRequest {
        algorithm: BooleanAlgorithm::Surface,
        operation: BooleanOperation::Difference,
        ..BooleanRequest::default()
    };
    let cpu = engine
        .boolean_instances_blocking(
            MeshInstance::new(&a),
            instance_b,
            BooleanRequest {
                backend: Backend::Cpu,
                ..request
            },
        )
        .unwrap();
    let gpu = engine
        .boolean_instances_blocking(
            MeshInstance::new(&a),
            instance_b,
            BooleanRequest {
                backend: Backend::Gpu,
                ..request
            },
        )
        .unwrap();
    assert_eq!(gpu.stats.backend, Backend::Gpu);
    assert_eq!(gpu.stats.cache.surface_materialized_hits, 0);
    assert_eq!(gpu.stats.cache.surface_materialized_misses, 1);
    let gpu_provenance = gpu.triangle_provenance.as_ref().unwrap();
    assert_eq!(canonical_geometry(&gpu.mesh), canonical_geometry(&cpu.mesh));
    assert_eq!(
        canonical_provenance(gpu.triangle_provenance.as_deref().unwrap()),
        canonical_provenance(cpu.triangle_provenance.as_deref().unwrap())
    );
    assert!(gpu.diagnostics.output.is_closed_manifold());
    assert_eq!(gpu.stats.cache.gpu_scene_misses, 1);

    let warm = engine
        .boolean_instances_blocking(
            MeshInstance::new(&a),
            instance_b,
            BooleanRequest {
                backend: Backend::Gpu,
                ..request
            },
        )
        .unwrap();
    assert_eq!(
        canonical_geometry(&warm.mesh),
        canonical_geometry(&cpu.mesh)
    );
    assert_eq!(warm.stats.cache.gpu_scene_hits, 0);
    assert_eq!(warm.stats.cache.gpu_scene_misses, 0);
    assert_eq!(warm.stats.cache.surface_preview_plan_hits, 1);
    assert_eq!(warm.stats.cache.surface_materialized_hits, 1);
    assert_eq!(warm.stats.cache.surface_materialized_misses, 0);
    assert_eq!(warm.stats.extraction_time, std::time::Duration::ZERO);
    assert_eq!(warm.stats.validation_time, std::time::Duration::ZERO);
    assert_eq!(
        gpu_provenance.as_ptr(),
        warm.triangle_provenance.as_ref().unwrap().as_ptr(),
        "the exact-result cache should share immutable provenance storage"
    );

    let resident = engine
        .prepare_surface_preview_instances_blocking(MeshInstance::new(&a), instance_b, request)
        .unwrap();
    assert!(resident.vertex_count() >= cpu.mesh.vertex_count());
    assert_eq!(resident.triangle_count(), cpu.mesh.triangle_count());
    assert!(resident.vertex_buffer().is_some());
    assert!(resident.index_buffer().is_some());
    assert!(resident.indirect_buffer().is_some());
    let baked = engine
        .materialize_surface_preview_blocking(resident)
        .unwrap();
    assert_eq!(
        canonical_geometry(&baked.mesh),
        canonical_geometry(&cpu.mesh)
    );
    assert_topology_equivalent(&baked.diagnostics.output, &cpu.diagnostics.output);
    assert_eq!(
        canonical_provenance(baked.triangle_provenance.as_deref().unwrap()),
        canonical_provenance(cpu.triangle_provenance.as_deref().unwrap())
    );
    assert!(baked.stats.gpu_readback.is_none());

    let coplanar_b = cube(2.0).unwrap();
    let coplanar_instance = MeshInstance::translated(&coplanar_b, Vec3::new(0.75, 0.25, 0.0));
    let coplanar_request = BooleanRequest {
        algorithm: BooleanAlgorithm::Surface,
        operation: BooleanOperation::Union,
        ..BooleanRequest::default()
    };
    let coplanar_cpu = engine
        .boolean_instances_blocking(
            MeshInstance::new(&a),
            coplanar_instance,
            BooleanRequest {
                backend: Backend::Cpu,
                ..coplanar_request
            },
        )
        .unwrap();
    let coplanar_gpu = engine
        .boolean_instances_blocking(
            MeshInstance::new(&a),
            coplanar_instance,
            BooleanRequest {
                backend: Backend::Gpu,
                ..coplanar_request
            },
        )
        .unwrap();
    assert_eq!(
        canonical_geometry(&coplanar_gpu.mesh),
        canonical_geometry(&coplanar_cpu.mesh)
    );
    assert!(coplanar_gpu.diagnostics.output.is_closed_manifold());
}

#[test]
fn direct_source_surface_preview_materializes_the_exact_compact_mesh() {
    let engine = match GpuEngine::builder()
        .gpu_surface_preview_direct_source(true)
        .build_blocking()
    {
        Ok(engine) => engine,
        Err(error) => {
            eprintln!("skipping direct-source GPU Surface test: {error}");
            return;
        }
    };
    let a = deformed_sphere(1.0, 32, 16).unwrap();
    let b = uv_sphere(0.82, 32, 16).unwrap();
    let instance_b = MeshInstance::translated(&b, Vec3::new(0.55, 0.08, 0.0));
    let request = BooleanRequest {
        algorithm: BooleanAlgorithm::Surface,
        operation: BooleanOperation::Difference,
        backend: Backend::Gpu,
        ..BooleanRequest::default()
    };
    let expected = engine
        .boolean_instances_blocking(
            MeshInstance::new(&a),
            instance_b,
            BooleanRequest {
                backend: Backend::Cpu,
                ..request
            },
        )
        .unwrap();
    let resident = engine
        .prepare_surface_preview_instances_blocking(MeshInstance::new(&a), instance_b, request)
        .unwrap();
    assert!(resident.vertex_count() >= expected.mesh.vertex_count());
    assert_eq!(resident.triangle_count(), expected.mesh.triangle_count());
    let actual = engine
        .materialize_surface_preview_blocking(resident)
        .unwrap();
    assert_eq!(
        canonical_geometry(&actual.mesh),
        canonical_geometry(&expected.mesh)
    );
    assert_topology_equivalent(&actual.diagnostics.output, &expected.diagnostics.output);
    assert_eq!(
        canonical_provenance(actual.triangle_provenance.as_deref().unwrap()),
        canonical_provenance(expected.triangle_provenance.as_deref().unwrap())
    );
}

#[test]
fn exact_surface_preview_plan_cache_reuses_only_identical_poses() {
    let engine = GpuEngine::new_blocking().unwrap();
    let a = deformed_sphere(1.0, 32, 16).unwrap();
    let b = uv_sphere(0.82, 32, 16).unwrap();
    let request = BooleanRequest {
        algorithm: BooleanAlgorithm::Surface,
        operation: BooleanOperation::Difference,
        backend: Backend::Gpu,
        ..BooleanRequest::default()
    };
    let pose = MeshInstance::translated(&b, Vec3::new(0.55, 0.08, 0.0));
    let first = engine
        .prepare_surface_preview_instances_blocking(MeshInstance::new(&a), pose, request)
        .unwrap();
    assert_eq!(first.stats().cache.surface_preview_plan_hits, 0);
    assert_eq!(first.stats().cache.surface_preview_plan_misses, 1);
    assert!(first.stats().cache.surface_preview_plan_resident_bytes > 0);
    let first = engine.materialize_surface_preview_blocking(first).unwrap();

    let second = engine
        .prepare_surface_preview_instances_blocking(MeshInstance::new(&a), pose, request)
        .unwrap();
    assert_eq!(second.stats().cache.surface_preview_plan_hits, 1);
    assert_eq!(second.stats().cache.surface_preview_plan_misses, 0);
    assert_eq!(second.stats().extraction_time, std::time::Duration::ZERO);
    let second = engine.materialize_surface_preview_blocking(second).unwrap();
    assert_eq!(first.mesh, second.mesh);
    assert_eq!(first.triangle_provenance, second.triangle_provenance);

    let moved_pose = MeshInstance::translated(&b, Vec3::new(0.56, 0.08, 0.0));
    let moved = engine
        .prepare_surface_preview_instances_blocking(MeshInstance::new(&a), moved_pose, request)
        .unwrap();
    assert_eq!(moved.stats().cache.surface_preview_plan_hits, 0);
    assert_eq!(moved.stats().cache.surface_preview_plan_misses, 1);
    let moved = engine.materialize_surface_preview_blocking(moved).unwrap();
    let moved_reference = engine
        .boolean_instances_blocking(
            MeshInstance::new(&a),
            moved_pose,
            BooleanRequest {
                backend: Backend::Cpu,
                ..request
            },
        )
        .unwrap();
    assert_eq!(
        canonical_geometry(&moved.mesh),
        canonical_geometry(&moved_reference.mesh)
    );
    assert_topology_equivalent(
        &moved.diagnostics.output,
        &moved_reference.diagnostics.output,
    );

    // A genuinely moving pose keeps its exact preview plan but defers the
    // expensive full-mesh cache copy. The first exact repeat promotes that
    // materialized output, and the following repeat becomes a result hit.
    let moved_repeat = engine
        .boolean_instances_blocking(MeshInstance::new(&a), moved_pose, request)
        .unwrap();
    assert_eq!(moved_repeat.stats.cache.surface_preview_plan_hits, 1);
    assert_eq!(moved_repeat.stats.cache.surface_materialized_hits, 0);
    assert_eq!(moved_repeat.stats.cache.surface_materialized_misses, 1);
    assert_eq!(moved_repeat.mesh, moved.mesh);

    let moved_cached = engine
        .boolean_instances_blocking(MeshInstance::new(&a), moved_pose, request)
        .unwrap();
    assert_eq!(moved_cached.stats.cache.surface_preview_plan_hits, 1);
    assert_eq!(moved_cached.stats.cache.surface_materialized_hits, 1);
    assert_eq!(moved_cached.stats.cache.surface_materialized_misses, 0);
    assert_eq!(
        moved_cached.stats.extraction_time,
        std::time::Duration::ZERO
    );
    assert_eq!(moved_cached.mesh, moved.mesh);

    // A continuous motion stream keeps only its latest temporal plan. This
    // bounds retained plan memory without changing exact-repeat semantics for
    // the pose at which motion stops.
    let next_pose = MeshInstance::translated(&b, Vec3::new(0.57, 0.08, 0.0));
    let next = engine
        .prepare_surface_preview_instances_blocking(MeshInstance::new(&a), next_pose, request)
        .unwrap();
    assert_eq!(next.stats().cache.surface_preview_plan_hits, 0);
    assert_eq!(next.stats().cache.surface_preview_plan_misses, 1);
    assert!(next.stats().cache.surface_preview_plan_entry_count <= 2);
    let next = engine.materialize_surface_preview_blocking(next).unwrap();

    let next_repeat = engine
        .prepare_surface_preview_instances_blocking(MeshInstance::new(&a), next_pose, request)
        .unwrap();
    assert_eq!(next_repeat.stats().cache.surface_preview_plan_hits, 1);
    assert_eq!(next_repeat.stats().cache.surface_preview_plan_misses, 0);
    let next_repeat = engine
        .materialize_surface_preview_blocking(next_repeat)
        .unwrap();
    assert_eq!(next_repeat.mesh, next.mesh);
}

/// The GPU lanes take an exact plan's candidate pairs from the CPU broad
/// phase or from the GPU pair pass. Both hold every touching pair, so the
/// host result and the materialized preview are the same mesh, bit for bit,
/// for translated and rotated cutters and every operation.
#[test]
fn exact_surface_cpu_broad_phase_equals_the_gpu_pair_pass_bit_for_bit() {
    let Ok(with_cpu) = GpuEngine::builder()
        .gpu_surface_cpu_candidates(true)
        .build_blocking()
    else {
        return;
    };
    let Ok(with_gpu) = GpuEngine::builder()
        .gpu_surface_cpu_candidates(false)
        .build_blocking()
    else {
        return;
    };
    let body = deformed_sphere(1.0, 48, 24).unwrap();
    let cutter = uv_sphere(0.82, 64, 40).unwrap();
    let mut compared = 0;
    for operation in [
        BooleanOperation::Difference,
        BooleanOperation::Union,
        BooleanOperation::Intersection,
    ] {
        let request = BooleanRequest {
            algorithm: BooleanAlgorithm::Surface,
            operation,
            backend: Backend::Gpu,
            ..BooleanRequest::default()
        };
        for step in 0..12 {
            // A moving stream: small translations, every fourth pose rotated.
            let translation = Vec3::new(0.55 + 0.0011 * step as f32, 0.08, 0.003 * step as f32);
            let transform = if step % 4 == 3 {
                Mat4::from_translation(translation) * Mat4::from_rotation_y(0.01 * step as f32)
            } else {
                Mat4::from_translation(translation)
            };
            let a = MeshInstance::new(&body);
            let b = MeshInstance {
                mesh: &cutter,
                transform,
            };
            let host_cpu = with_cpu.boolean_instances_blocking(a, b, request).unwrap();
            let host_gpu = with_gpu.boolean_instances_blocking(a, b, request).unwrap();
            assert_eq!(host_cpu.mesh.vertices(), host_gpu.mesh.vertices());
            assert_eq!(host_cpu.mesh.triangles(), host_gpu.mesh.triangles());
            assert_eq!(
                format!("{:?}", host_cpu.diagnostics.output),
                format!("{:?}", host_gpu.diagnostics.output)
            );
            assert!(!host_cpu.diagnostics.approximate);
            let preview_cpu = with_cpu
                .prepare_surface_preview_instances_blocking(a, b, request)
                .unwrap();
            let preview_gpu = with_gpu
                .prepare_surface_preview_instances_blocking(a, b, request)
                .unwrap();
            assert_eq!(preview_cpu.triangle_count(), preview_gpu.triangle_count());
            let baked_cpu = with_cpu.materialize_surface_preview_blocking(preview_cpu).unwrap();
            let baked_gpu = with_gpu.materialize_surface_preview_blocking(preview_gpu).unwrap();
            assert_eq!(baked_cpu.mesh.vertices(), host_cpu.mesh.vertices());
            assert_eq!(baked_cpu.mesh.triangles(), host_cpu.mesh.triangles());
            assert_eq!(baked_gpu.mesh.vertices(), host_cpu.mesh.vertices());
            assert_eq!(baked_gpu.mesh.triangles(), host_cpu.mesh.triangles());
            compared += 1;
        }
    }
    assert_eq!(compared, 36);
}

#[test]
fn exact_surface_candidate_envelope_preserves_subpixel_motion_geometry() {
    let engine = match GpuEngine::new_blocking() {
        Ok(engine) => engine,
        Err(error) => {
            eprintln!("skipping GPU Surface candidate-envelope sweep: {error}");
            return;
        }
    };
    let a = deformed_sphere(1.0, 32, 16).unwrap();
    let b = uv_sphere(0.82, 32, 16).unwrap();
    let request = BooleanRequest {
        algorithm: BooleanAlgorithm::Surface,
        operation: BooleanOperation::Difference,
        backend: Backend::Gpu,
        ..BooleanRequest::default()
    };

    // The first moving pose builds a conservative candidate envelope and the
    // following one filters it at a distinct transform. Both remain genuine
    // cache misses and must match the independent exact CPU path.
    for offset in [0.0_f32, 1.0e-5, 2.0e-5] {
        let pose = MeshInstance::translated(&b, Vec3::new(0.55 + offset, 0.08, 0.0));
        let preview = engine
            .prepare_surface_preview_instances_blocking(MeshInstance::new(&a), pose, request)
            .unwrap();
        assert_eq!(preview.stats().cache.surface_preview_plan_hits, 0);
        assert_eq!(preview.stats().cache.surface_preview_plan_misses, 1);
        let preview = engine
            .materialize_surface_preview_blocking(preview)
            .unwrap();
        let reference = engine
            .boolean_instances_blocking(
                MeshInstance::new(&a),
                pose,
                BooleanRequest {
                    backend: Backend::Cpu,
                    ..request
                },
            )
            .unwrap();
        assert_eq!(
            canonical_geometry(&preview.mesh),
            canonical_geometry(&reference.mesh),
            "translation offset {offset}"
        );
        assert_eq!(
            canonical_provenance(preview.triangle_provenance.as_deref().unwrap()),
            canonical_provenance(reference.triangle_provenance.as_deref().unwrap()),
        );
        assert_topology_equivalent(&preview.diagnostics.output, &reference.diagnostics.output);
    }
}

#[test]
fn gpu_surface_narrow_phase_is_conservative_across_transforms_and_operations() {
    let engine = match GpuEngine::new_blocking() {
        Ok(engine) => engine,
        Err(error) => {
            eprintln!("skipping GPU Surface narrow-phase sweep: {error}");
            return;
        }
    };
    let a = cube(2.0).unwrap();
    let b = uv_sphere(0.82, 18, 10).unwrap();
    for step in 0..8 {
        let t = step as f32 / 7.0;
        let transform = Mat4::from_scale_rotation_translation(
            Vec3::splat(0.9 + 0.2 * t),
            Quat::from_rotation_y(0.17 + 0.91 * t) * Quat::from_rotation_x(0.09 + 0.43 * t),
            Vec3::new(-0.62 + 1.24 * t, 0.16 * (t * 9.0).sin(), 0.11 - 0.2 * t),
        );
        for operation in [
            BooleanOperation::Difference,
            BooleanOperation::Union,
            BooleanOperation::Intersection,
        ] {
            let request = BooleanRequest {
                algorithm: BooleanAlgorithm::Surface,
                operation,
                ..BooleanRequest::default()
            };
            let cpu = engine
                .boolean_instances_blocking(
                    MeshInstance::new(&a),
                    MeshInstance::with_transform(&b, transform),
                    BooleanRequest {
                        backend: Backend::Cpu,
                        ..request
                    },
                )
                .unwrap();
            let gpu = engine
                .boolean_instances_blocking(
                    MeshInstance::new(&a),
                    MeshInstance::with_transform(&b, transform),
                    BooleanRequest {
                        backend: Backend::Gpu,
                        ..request
                    },
                )
                .unwrap();
            assert_eq!(
                canonical_geometry(&gpu.mesh),
                canonical_geometry(&cpu.mesh),
                "step {step}, operation {operation:?}"
            );
            assert_eq!(
                canonical_provenance(gpu.triangle_provenance.as_deref().unwrap()),
                canonical_provenance(cpu.triangle_provenance.as_deref().unwrap())
            );
            assert_topology_equivalent(&gpu.diagnostics.output, &cpu.diagnostics.output);
        }
    }
}

#[test]
fn speculative_surface_pair_emit_matches_two_pass_control() {
    let control = match GpuEngine::builder()
        .gpu_surface_pair_speculative_emit(false)
        .build_blocking()
    {
        Ok(engine) => engine,
        Err(error) => {
            eprintln!("skipping GPU Surface pair-emission A/B: {error}");
            return;
        }
    };
    let candidate = GpuEngine::builder()
        .gpu_surface_pair_speculative_emit(true)
        .build_blocking()
        .unwrap();
    assert_eq!(control.adapter_info().name, candidate.adapter_info().name);
    assert_eq!(
        control.adapter_info().backend,
        candidate.adapter_info().backend
    );

    let a = cube(2.0).unwrap();
    let b = uv_sphere(0.85, 96, 56).unwrap();
    let transform = Mat4::from_translation(Vec3::new(0.65, 0.07, 0.03));
    let request = BooleanRequest {
        algorithm: BooleanAlgorithm::Surface,
        operation: BooleanOperation::Difference,
        backend: Backend::Gpu,
        ..BooleanRequest::default()
    };
    let reference = control
        .boolean_instances_blocking(
            MeshInstance::new(&a),
            MeshInstance::with_transform(&b, transform),
            request,
        )
        .unwrap();
    let speculative = candidate
        .boolean_instances_blocking(
            MeshInstance::new(&a),
            MeshInstance::with_transform(&b, transform),
            request,
        )
        .unwrap();
    // Local Surface repair uses randomly seeded integer maps. Equivalent
    // engines can therefore emit the same oriented facets in a different
    // vertex/triangle order, which is not a pair-generation difference.
    assert_eq!(
        canonical_exact_geometry(&speculative.mesh),
        canonical_exact_geometry(&reference.mesh)
    );
    assert_eq!(
        canonical_provenance(speculative.triangle_provenance.as_deref().unwrap()),
        canonical_provenance(reference.triangle_provenance.as_deref().unwrap())
    );
    assert_topology_equivalent(
        &speculative.diagnostics.output,
        &reference.diagnostics.output,
    );
    assert!(speculative.diagnostics.output.is_closed_manifold());
}

#[test]
#[ignore = "manual release-mode compact Surface contact-pair A/B"]
fn benchmark_compact_surface_pairs_against_two_pass_control() {
    let control = GpuEngine::builder()
        .gpu_surface_pair_speculative_emit(false)
        .surface_preview_plan_cache_capacity_bytes(0)
        .build_blocking()
        .unwrap();
    let candidate = GpuEngine::builder()
        .gpu_surface_pair_speculative_emit(true)
        .surface_preview_plan_cache_capacity_bytes(0)
        .build_blocking()
        .unwrap();
    let a = cube(2.0).unwrap();
    let b = uv_sphere(0.85, 96, 56).unwrap();
    let transform = Mat4::from_translation(Vec3::new(0.65, 0.07, 0.03));
    let request = BooleanRequest {
        algorithm: BooleanAlgorithm::Surface,
        operation: BooleanOperation::Difference,
        backend: Backend::Gpu,
        ..BooleanRequest::default()
    };
    for engine in [&control, &candidate] {
        engine
            .boolean_instances_blocking(
                MeshInstance::new(&a),
                MeshInstance::with_transform(&b, transform),
                request,
            )
            .unwrap();
    }
    let mut control_times = Vec::new();
    let mut speculative_times = Vec::new();
    for sample in 0..20 {
        let (first, second) = if sample % 2 == 0 {
            (&control, &candidate)
        } else {
            (&candidate, &control)
        };
        let first_result = first
            .boolean_instances_blocking(
                MeshInstance::new(&a),
                MeshInstance::with_transform(&b, transform),
                request,
            )
            .unwrap();
        let second_result = second
            .boolean_instances_blocking(
                MeshInstance::new(&a),
                MeshInstance::with_transform(&b, transform),
                request,
            )
            .unwrap();
        let first_time = first_result.stats.gpu_transfer_time.unwrap().as_secs_f64() * 1_000.0;
        let second_time = second_result.stats.gpu_transfer_time.unwrap().as_secs_f64() * 1_000.0;
        if sample % 2 == 0 {
            control_times.push(first_time);
            speculative_times.push(second_time);
        } else {
            speculative_times.push(first_time);
            control_times.push(second_time);
        }
    }
    control_times.sort_by(f64::total_cmp);
    speculative_times.sort_by(f64::total_cmp);
    eprintln!(
        "Surface pair A/B median: two-pass={:.3} ms compact={:.3} ms speedup={:.3}x; p95={:.3}->{:.3} ms",
        control_times[control_times.len() / 2],
        speculative_times[speculative_times.len() / 2],
        control_times[control_times.len() / 2] / speculative_times[speculative_times.len() / 2],
        control_times[control_times.len() - 1],
        speculative_times[speculative_times.len() - 1],
    );
}

#[test]
#[ignore = "manual release-mode adaptive Surface pair-capacity A/B"]
fn benchmark_adaptive_surface_pair_capacity_against_full_transfer_control() {
    let control = GpuEngine::builder()
        .gpu_surface_pair_adaptive_capacity(false)
        .surface_preview_plan_cache_capacity_bytes(0)
        .build_blocking()
        .unwrap();
    let candidate = GpuEngine::builder()
        .gpu_surface_pair_adaptive_capacity(true)
        .surface_preview_plan_cache_capacity_bytes(0)
        .build_blocking()
        .unwrap();
    let a = uv_sphere(1.0, 192, 112).unwrap();
    let b = uv_sphere(0.82, 192, 112).unwrap();
    let transform = Mat4::from_translation(Vec3::new(0.55, 0.08, 0.0));
    let request = BooleanRequest {
        algorithm: BooleanAlgorithm::Surface,
        operation: BooleanOperation::Difference,
        backend: Backend::Gpu,
        ..BooleanRequest::default()
    };
    for engine in [&control, &candidate] {
        engine
            .boolean_instances_blocking(
                MeshInstance::new(&a),
                MeshInstance::with_transform(&b, transform),
                request,
            )
            .unwrap();
    }

    let mut control_times = Vec::new();
    let mut adaptive_times = Vec::new();
    for sample in 0..30 {
        let run = |engine: &GpuEngine| {
            engine
                .boolean_instances_blocking(
                    MeshInstance::new(&a),
                    MeshInstance::with_transform(&b, transform),
                    request,
                )
                .unwrap()
        };
        let (control_result, adaptive_result) = if sample % 2 == 0 {
            (run(&control), run(&candidate))
        } else {
            let adaptive = run(&candidate);
            (run(&control), adaptive)
        };
        assert_eq!(
            canonical_exact_geometry(&control_result.mesh),
            canonical_exact_geometry(&adaptive_result.mesh)
        );
        assert_eq!(
            canonical_provenance(control_result.triangle_provenance.as_deref().unwrap()),
            canonical_provenance(adaptive_result.triangle_provenance.as_deref().unwrap())
        );
        assert_topology_equivalent(
            &control_result.diagnostics.output,
            &adaptive_result.diagnostics.output,
        );
        control_times.push(
            control_result
                .stats
                .gpu_transfer_time
                .unwrap()
                .as_secs_f64()
                * 1_000.0,
        );
        adaptive_times.push(
            adaptive_result
                .stats
                .gpu_transfer_time
                .unwrap()
                .as_secs_f64()
                * 1_000.0,
        );
    }
    control_times.sort_by(f64::total_cmp);
    adaptive_times.sort_by(f64::total_cmp);
    let median = control_times.len() / 2;
    let p95 = control_times.len() * 95 / 100;
    let p99 = control_times.len() - 1;
    eprintln!(
        "Surface pair-capacity A/B: median={:.3}->{:.3} ms ({:.3}x), p95={:.3}->{:.3} ms, p99={:.3}->{:.3} ms",
        control_times[median],
        adaptive_times[median],
        control_times[median] / adaptive_times[median],
        control_times[p95],
        adaptive_times[p95],
        control_times[p99],
        adaptive_times[p99],
    );
}

#[test]
#[ignore = "manual release-mode deferred Surface preview validation A/B"]
fn benchmark_surface_preview_deferred_validation_against_materialized_control() {
    let engine = GpuEngine::new_blocking().unwrap();
    let a = uv_sphere(1.0, 192, 112).unwrap();
    let b = uv_sphere(0.82, 192, 112).unwrap();
    let instance_b = MeshInstance::translated(&b, Vec3::new(0.55, 0.08, 0.0));
    let request = BooleanRequest {
        algorithm: BooleanAlgorithm::Surface,
        operation: BooleanOperation::Difference,
        backend: Backend::Gpu,
        ..BooleanRequest::default()
    };
    engine
        .boolean_instances_blocking(MeshInstance::new(&a), instance_b, request)
        .unwrap();
    engine
        .prepare_surface_preview_instances_blocking(MeshInstance::new(&a), instance_b, request)
        .unwrap();

    let mut materialized_times = Vec::new();
    let mut preview_times = Vec::new();
    for sample in 0..30 {
        let materialized = || {
            engine
                .boolean_instances_blocking(MeshInstance::new(&a), instance_b, request)
                .unwrap()
        };
        let preview = || {
            engine
                .prepare_surface_preview_instances_blocking(
                    MeshInstance::new(&a),
                    instance_b,
                    request,
                )
                .unwrap()
        };
        let (materialized, preview) = if sample % 2 == 0 {
            (materialized(), preview())
        } else {
            let preview = preview();
            (materialized(), preview)
        };
        assert!(materialized.diagnostics.output.is_closed_manifold());
        assert!(!preview.topology_validated());
        assert_eq!(materialized.mesh.triangle_count(), preview.triangle_count());
        materialized_times.push(materialized.stats.total_time.as_secs_f64() * 1_000.0);
        preview_times.push(preview.stats().total_time.as_secs_f64() * 1_000.0);
    }
    let control = engine
        .boolean_instances_blocking(MeshInstance::new(&a), instance_b, request)
        .unwrap();
    let baked = engine
        .prepare_surface_preview_instances_blocking(MeshInstance::new(&a), instance_b, request)
        .and_then(|preview| engine.materialize_surface_preview_blocking(preview))
        .unwrap();
    assert_eq!(
        canonical_geometry(&control.mesh),
        canonical_geometry(&baked.mesh)
    );
    assert_topology_equivalent(&control.diagnostics.output, &baked.diagnostics.output);

    materialized_times.sort_by(f64::total_cmp);
    preview_times.sort_by(f64::total_cmp);
    let median = materialized_times.len() / 2;
    let p95 = materialized_times.len() * 95 / 100;
    let p99 = materialized_times.len() - 1;
    eprintln!(
        "Surface preview validation A/B: median={:.3}->{:.3} ms ({:.3}x), p95={:.3}->{:.3} ms, p99={:.3}->{:.3} ms",
        materialized_times[median],
        preview_times[median],
        materialized_times[median] / preview_times[median],
        materialized_times[p95],
        preview_times[p95],
        materialized_times[p99],
        preview_times[p99],
    );
}

#[test]
#[ignore = "manual release-mode exact Surface preview scale benchmark"]
fn benchmark_surface_preview_gpu_assembly_scale() {
    let scale =
        std::env::var("CRATER_SURFACE_PREVIEW_SCALE").unwrap_or_else(|_| "huge".to_owned());
    let direct_source = std::env::var("CRATER_SURFACE_PREVIEW_DIRECT_SOURCE")
        .map(|value| value != "0" && !value.eq_ignore_ascii_case("false"))
        .unwrap_or(false);
    let (segments, rings, default_samples) = match scale.as_str() {
        "small" => (32, 16, 30),
        "medium" => (160, 96, 30),
        "huge" => (512, 512, 15),
        "giant" => (1_152, 1_152, 10),
        _ => panic!("expected small|medium|huge|giant"),
    };
    let samples = std::env::var("CRATER_SURFACE_PREVIEW_SAMPLES")
        .map(|value| {
            value
                .parse::<usize>()
                .expect("sample count must be an integer")
        })
        .unwrap_or(default_samples)
        .max(1);
    let engine = GpuEngine::builder()
        .gpu_surface_preview_direct_source(direct_source)
        .build_blocking()
        .unwrap();
    let a = deformed_sphere(1.0, segments, rings).unwrap();
    let b = uv_sphere(0.82, segments, rings).unwrap();
    let instance_b = MeshInstance::translated(&b, Vec3::new(0.55, 0.08, 0.0));
    let request = BooleanRequest {
        algorithm: BooleanAlgorithm::Surface,
        operation: BooleanOperation::Difference,
        backend: Backend::Gpu,
        ..BooleanRequest::default()
    };
    engine.clear_cache();
    let one_shot = engine
        .prepare_surface_preview_instances_blocking(MeshInstance::new(&a), instance_b, request)
        .unwrap();
    let one_shot_ms = one_shot.stats().total_time.as_secs_f64() * 1_000.0;
    drop(one_shot);

    let mut total = Vec::with_capacity(samples);
    let mut exact = Vec::with_capacity(samples);
    let mut transfer = Vec::with_capacity(samples);
    for _ in 0..samples {
        let preview = engine
            .prepare_surface_preview_instances_blocking(MeshInstance::new(&a), instance_b, request)
            .unwrap();
        total.push(preview.stats().total_time.as_secs_f64() * 1_000.0);
        exact.push(preview.stats().extraction_time.as_secs_f64() * 1_000.0);
        transfer.push(
            preview
                .stats()
                .gpu_transfer_time
                .unwrap_or_default()
                .as_secs_f64()
                * 1_000.0,
        );
    }
    total.sort_by(f64::total_cmp);
    exact.sort_by(f64::total_cmp);
    transfer.sort_by(f64::total_cmp);
    let percentile =
        |values: &[f64], percentile: usize| values[(values.len() - 1) * percentile / 100];

    let baked = engine
        .prepare_surface_preview_instances_blocking(MeshInstance::new(&a), instance_b, request)
        .and_then(|preview| engine.materialize_surface_preview_blocking(preview))
        .unwrap();
    let control = engine
        .boolean_instances_blocking(
            MeshInstance::new(&a),
            instance_b,
            BooleanRequest {
                backend: Backend::Cpu,
                ..request
            },
        )
        .unwrap();
    assert!(
        baked.diagnostics.output.is_closed_manifold(),
        "{:#?}",
        baked.diagnostics.output
    );
    assert_eq!(baked.diagnostics.output.unreferenced_vertices, 0);
    assert_eq!(baked.mesh.triangle_count(), control.mesh.triangle_count());
    assert!(
        (baked.diagnostics.output.signed_volume - control.diagnostics.output.signed_volume).abs()
            <= 1.0e-9
    );
    eprintln!(
        "Surface GPU assembly {scale} direct-source={direct_source}: one-shot={one_shot_ms:.3} ms, median={:.3} ms, p95={:.3} ms, p99={:.3} ms, exact-median={:.3} ms, GPU-transfer/submit-median={:.3} ms, output={} vertices/{} triangles, volume={:.12}",
        percentile(&total, 50),
        percentile(&total, 95),
        percentile(&total, 99),
        percentile(&exact, 50),
        percentile(&transfer, 50),
        baked.mesh.vertex_count(),
        baked.mesh.triangle_count(),
        baked.diagnostics.output.absolute_volume(),
    );
}

#[test]
fn wgpu_field_matches_cpu_reference_and_returns_real_mesh() {
    let engine = match GpuEngine::new_blocking() {
        Ok(engine) => engine,
        Err(error) => {
            eprintln!("skipping GPU differential test: {error}");
            return;
        }
    };
    eprintln!("adapter: {:#?}", engine.adapter_info());

    let a = cube(2.0).unwrap();
    let b = uv_sphere(0.9, 16, 10).unwrap();
    let instance_b = MeshInstance::translated(&b, Vec3::new(0.6, 0.1, 0.0));
    let base_request = BooleanRequest {
        algorithm: crater::BooleanAlgorithm::Field,
        operation: BooleanOperation::Difference,
        resolution: 36,
        ..BooleanRequest::default()
    };
    let cpu = engine
        .boolean_instances_blocking(
            MeshInstance::new(&a),
            instance_b,
            BooleanRequest {
                algorithm: crater::BooleanAlgorithm::Field,
                backend: Backend::Cpu,
                ..base_request
            },
        )
        .unwrap();
    let gpu = engine
        .boolean_instances_blocking(
            MeshInstance::new(&a),
            instance_b,
            BooleanRequest {
                algorithm: crater::BooleanAlgorithm::Field,
                backend: Backend::Gpu,
                ..base_request
            },
        )
        .unwrap();

    assert!(gpu.mesh.triangle_count() > 100, "{:#?}", gpu.stats);
    assert!(
        cpu.diagnostics.output.is_closed_manifold(),
        "CPU topology: {:#?}",
        cpu.diagnostics.output
    );
    assert!(
        gpu.diagnostics.output.is_closed_manifold(),
        "GPU topology: {:#?}",
        gpu.diagnostics.output
    );
    assert_eq!(gpu.stats.backend, Backend::Gpu);
    let cpu_volume = cpu.diagnostics.output.absolute_volume();
    let gpu_volume = gpu.diagnostics.output.absolute_volume();
    let relative_volume_error = (cpu_volume - gpu_volume).abs() / cpu_volume.max(1.0e-9);
    assert!(
        relative_volume_error < 0.02,
        "CPU volume={cpu_volume}, GPU volume={gpu_volume}, relative error={relative_volume_error}"
    );
    let triangle_delta = cpu
        .mesh
        .triangle_count()
        .abs_diff(gpu.mesh.triangle_count());
    let triangle_delta_ratio = triangle_delta as f64 / cpu.mesh.triangle_count() as f64;
    assert!(
        triangle_delta_ratio < 0.01,
        "CPU={:#?}\nGPU={:#?}\ntriangle delta ratio={triangle_delta_ratio}",
        cpu.stats,
        gpu.stats
    );
}

#[test]
fn gpu_surface_cell_mask_matches_direct_and_deferred_materialization() {
    let direct_engine = match GpuEngine::builder()
        .gpu_surface_cell_mask(false)
        .build_blocking()
    {
        Ok(engine) => engine,
        Err(error) => {
            eprintln!("skipping GPU surface-mask test: {error}");
            return;
        }
    };
    let masked_engine = GpuEngine::builder()
        .gpu_surface_cell_mask(true)
        .gpu_surface_cell_mask_min_samples(1)
        .build_blocking()
        .unwrap();
    let a = deformed_sphere(1.0, 32, 20).unwrap();
    let b = uv_sphere(0.72, 24, 16).unwrap();
    let transform = Vec3::new(0.55, 0.08, 0.0);
    let request = BooleanRequest {
        algorithm: crater::BooleanAlgorithm::Field,
        backend: Backend::Gpu,
        resolution: 40,
        ..BooleanRequest::default()
    };

    let direct = direct_engine
        .boolean_instances_blocking(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, transform),
            request,
        )
        .unwrap();
    let masked = masked_engine
        .boolean_instances_blocking(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, transform),
            request,
        )
        .unwrap();
    let resident = masked_engine
        .dispatch_resident_instances_blocking(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, transform),
            request,
        )
        .unwrap();
    let deferred = masked_engine
        .materialize_resident_blocking(resident)
        .unwrap();

    for result in [&direct, &masked, &deferred] {
        assert!(result.mesh.triangle_count() > 100, "{:#?}", result.stats);
        assert!(
            result.diagnostics.output.is_closed_manifold(),
            "{:#?}",
            result.diagnostics.output
        );
    }
    report_field_mesh_mismatch(
        ("direct", &direct.mesh),
        &[("masked", &masked.mesh), ("deferred", &deferred.mesh)],
        &[("direct", &direct_engine), ("masked", &masked_engine)],
    );
    assert_eq!(masked.mesh.fingerprint(), direct.mesh.fingerprint());
    assert_eq!(masked.mesh.vertices(), direct.mesh.vertices());
    assert_eq!(masked.mesh.triangles(), direct.mesh.triangles());
    assert_eq!(deferred.mesh.fingerprint(), direct.mesh.fingerprint());
    assert_eq!(deferred.mesh.vertices(), direct.mesh.vertices());
    assert_eq!(deferred.mesh.triangles(), direct.mesh.triangles());
    assert_eq!(
        deferred.diagnostics.output.signed_volume,
        direct.diagnostics.output.signed_volume
    );
}

#[test]
fn bvh_leaf_triangle_packing_preserves_exact_gpu_results_and_reduces_residency() {
    let control = match GpuEngine::builder()
        .gpu_bvh_leaf_triangle_packing(false)
        .build_blocking()
    {
        Ok(engine) => engine,
        Err(error) => {
            eprintln!("skipping GPU leaf-triangle packing test: {error}");
            return;
        }
    };
    let candidate = GpuEngine::builder()
        .gpu_bvh_leaf_triangle_packing(true)
        .build_blocking()
        .unwrap();
    let a = deformed_sphere(1.0, 32, 20).unwrap();
    let b = uv_sphere(0.72, 24, 16).unwrap();
    let transform = Vec3::new(0.55, 0.08, 0.0);
    let request = BooleanRequest {
        algorithm: crater::BooleanAlgorithm::Field,
        backend: Backend::Gpu,
        resolution: 40,
        ..BooleanRequest::default()
    };

    let control_result = control
        .boolean_instances_blocking(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, transform),
            request,
        )
        .unwrap();
    let candidate_result = candidate
        .boolean_instances_blocking(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, transform),
            request,
        )
        .unwrap();

    assert_eq!(candidate_result.mesh, control_result.mesh);
    assert_eq!(
        candidate_result.diagnostics.output,
        control_result.diagnostics.output
    );
    let input_triangles = a.triangle_count() + b.triangle_count();
    assert_eq!(
        control_result.stats.cache.gpu_resident_bytes
            - candidate_result.stats.cache.gpu_resident_bytes,
        (input_triangles - 1) * size_of::<u32>(),
    );
}

#[test]
fn direct_mapped_extraction_matches_owned_readback_for_immediate_and_deferred_results() {
    let copied_engine = match GpuEngine::builder()
        .gpu_surface_cell_mask_min_samples(1)
        .gpu_direct_mapped_extraction(false)
        .build_blocking()
    {
        Ok(engine) => engine,
        Err(error) => {
            eprintln!("skipping GPU mapped-readback test: {error}");
            return;
        }
    };
    let mapped_engine = GpuEngine::builder()
        .gpu_surface_cell_mask_min_samples(1)
        .gpu_direct_mapped_extraction(true)
        .build_blocking()
        .unwrap();
    let a = deformed_sphere(1.0, 32, 20).unwrap();
    let b = uv_sphere(0.72, 24, 16).unwrap();
    let transform = Vec3::new(0.55, 0.08, 0.0);
    let request = BooleanRequest {
        algorithm: crater::BooleanAlgorithm::Field,
        backend: Backend::Gpu,
        resolution: 40,
        ..BooleanRequest::default()
    };

    let immediate_copied = copied_engine
        .boolean_instances_blocking(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, transform),
            request,
        )
        .unwrap();
    let immediate_mapped = mapped_engine
        .boolean_instances_blocking(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, transform),
            request,
        )
        .unwrap();
    let deferred_copied = copied_engine
        .dispatch_resident_instances_blocking(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, transform),
            request,
        )
        .and_then(|resident| copied_engine.materialize_resident_blocking(resident))
        .unwrap();
    let deferred_mapped = mapped_engine
        .dispatch_resident_instances_blocking(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, transform),
            request,
        )
        .and_then(|resident| mapped_engine.materialize_resident_blocking(resident))
        .unwrap();

    for result in [
        &immediate_copied,
        &immediate_mapped,
        &deferred_copied,
        &deferred_mapped,
    ] {
        assert!(result.mesh.triangle_count() > 100, "{:#?}", result.stats);
        assert!(
            result.diagnostics.output.is_closed_manifold(),
            "{:#?}",
            result.diagnostics.output
        );
    }
    report_field_mesh_mismatch(
        ("immediate_copied", &immediate_copied.mesh),
        &[
            ("immediate_mapped", &immediate_mapped.mesh),
            ("deferred_copied", &deferred_copied.mesh),
            ("deferred_mapped", &deferred_mapped.mesh),
        ],
        &[("copied", &copied_engine), ("mapped", &mapped_engine)],
    );
    for candidate in [&immediate_mapped, &deferred_copied, &deferred_mapped] {
        assert_eq!(
            candidate.mesh.fingerprint(),
            immediate_copied.mesh.fingerprint()
        );
        assert_eq!(candidate.mesh.vertices(), immediate_copied.mesh.vertices());
        assert_eq!(
            candidate.mesh.triangles(),
            immediate_copied.mesh.triangles()
        );
        assert_eq!(
            candidate.diagnostics.output,
            immediate_copied.diagnostics.output
        );
    }
}

#[test]
fn compact_gpu_surface_cells_match_full_field_materialization_exactly() {
    let engine = match GpuEngine::builder()
        .gpu_surface_cell_mask_min_samples(1)
        .gpu_compact_surface_readback(true)
        .build_blocking()
    {
        Ok(engine) => engine,
        Err(error) => {
            eprintln!("skipping compact GPU surface test: {error}");
            return;
        }
    };
    let a = deformed_sphere(1.0, 32, 20).unwrap();
    let b = uv_sphere(0.72, 24, 16).unwrap();
    let transform = Vec3::new(0.55, 0.08, 0.0);
    let request = BooleanRequest {
        algorithm: crater::BooleanAlgorithm::Field,
        backend: Backend::Gpu,
        resolution: 40,
        ..BooleanRequest::default()
    };

    let expected = engine
        .boolean_instances_blocking(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, transform),
            request,
        )
        .unwrap();
    let compact = engine
        .dispatch_resident_instances_blocking(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, transform),
            request,
        )
        .and_then(|resident| engine.materialize_resident_blocking(resident))
        .unwrap();

    assert!(compact.mesh.triangle_count() > 100, "{:#?}", compact.stats);
    assert!(
        compact.diagnostics.output.is_closed_manifold(),
        "{:#?}",
        compact.diagnostics.output
    );
    assert_eq!(compact.mesh.triangles(), expected.mesh.triangles());
    assert_eq!(compact.mesh.vertices(), expected.mesh.vertices());
    assert_eq!(compact.mesh.fingerprint(), expected.mesh.fingerprint());
    assert_eq!(compact.diagnostics.output, expected.diagnostics.output);
}

#[test]
fn adaptive_scheduler_keeps_tiny_fields_on_cpu() {
    let engine = match GpuEngine::new_blocking() {
        Ok(engine) => engine,
        Err(_) => return,
    };
    let a = cube(2.0).unwrap();
    let b = cube(1.0).unwrap();
    let result = engine
        .boolean_blocking(
            &a,
            &b,
            BooleanRequest {
                algorithm: crater::BooleanAlgorithm::Field,
                backend: Backend::Auto,
                resolution: 20,
                ..BooleanRequest::default()
            },
        )
        .unwrap();
    assert_eq!(result.stats.backend, Backend::Cpu);
}

#[test]
fn adaptive_scheduler_uses_gpu_for_interactive_fields() {
    let engine = match GpuEngine::new_blocking() {
        Ok(engine) => engine,
        Err(_) => return,
    };
    let a = cube(2.0).unwrap();
    let b = uv_sphere(0.8, 16, 10).unwrap();
    let result = engine
        .boolean_blocking(
            &a,
            &b,
            BooleanRequest {
                algorithm: crater::BooleanAlgorithm::Field,
                backend: Backend::Auto,
                resolution: 32,
                ..BooleanRequest::default()
            },
        )
        .unwrap();
    assert_eq!(result.stats.backend, Backend::Gpu);
}

#[test]
fn immutable_scene_buffers_remain_resident_across_transform_ticks() {
    let engine = match GpuEngine::new_blocking() {
        Ok(engine) => engine,
        Err(_) => return,
    };
    let a = cube(2.0).unwrap();
    let b = uv_sphere(0.8, 16, 10).unwrap();
    let request = BooleanRequest {
        algorithm: crater::BooleanAlgorithm::Field,
        backend: Backend::Gpu,
        resolution: 28,
        ..BooleanRequest::default()
    };

    let cold = engine
        .boolean_instances_blocking(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, Vec3::new(0.35, 0.0, 0.0)),
            request,
        )
        .unwrap();
    assert_eq!(cold.stats.cache.gpu_scene_hits, 0);
    assert_eq!(cold.stats.cache.gpu_scene_misses, 1);
    assert_eq!(cold.stats.cache.gpu_entry_count, 1);
    assert!(cold.stats.cache.gpu_resident_bytes > 0);
    assert_eq!(cold.stats.cache.gpu_field_hits, 0);
    assert_eq!(cold.stats.cache.gpu_field_misses, 2);
    assert_eq!(cold.stats.cache.gpu_field_entry_count, 2);
    assert!(cold.stats.cache.gpu_field_resident_bytes > 0);
    assert_eq!(cold.stats.cache.gpu_scratch_hits, 0);
    assert_eq!(cold.stats.cache.gpu_scratch_misses, 1);
    assert_eq!(cold.stats.cache.gpu_scratch_entry_count, 1);
    assert!(cold.stats.cache.gpu_scratch_resident_bytes > 0);

    let warm = engine
        .boolean_instances_blocking(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, Vec3::new(0.55, 0.1, 0.0)),
            request,
        )
        .unwrap();
    assert_eq!(warm.stats.cache.gpu_scene_hits, 1);
    assert_eq!(warm.stats.cache.gpu_scene_misses, 0);
    assert_eq!(warm.stats.cache.gpu_entry_count, 1);
    assert_eq!(warm.stats.cache.gpu_field_hits, 2);
    assert_eq!(warm.stats.cache.gpu_field_misses, 0);
    assert_eq!(warm.stats.cache.gpu_field_entry_count, 2);
    assert_eq!(warm.stats.cache.gpu_scratch_hits, 1);
    assert_eq!(warm.stats.cache.gpu_scratch_misses, 0);
    assert_eq!(warm.stats.cache.gpu_scratch_entry_count, 1);
    assert!(
        warm.stats.cache.gpu_scratch_resident_bytes <= cold.stats.cache.gpu_scratch_resident_bytes
    );
    assert_eq!(
        warm.stats.cache.gpu_resident_bytes,
        cold.stats.cache.gpu_resident_bytes
    );
    assert!(warm.diagnostics.output.is_closed_manifold());
    assert!(
        (warm.diagnostics.output.absolute_volume() - cold.diagnostics.output.absolute_volume())
            .abs()
            > 1.0e-4,
        "moving Mesh B must change the real Boolean output"
    );

    let moved_a = engine
        .boolean_instances_blocking(
            MeshInstance::translated(&a, Vec3::new(0.1, 0.0, 0.0)),
            MeshInstance::translated(&b, Vec3::new(0.55, 0.1, 0.0)),
            request,
        )
        .unwrap();
    assert_eq!(moved_a.stats.cache.gpu_field_hits, 1);
    assert_eq!(moved_a.stats.cache.gpu_field_misses, 1);
    assert_eq!(moved_a.stats.cache.gpu_field_entry_count, 3);

    engine.clear_cache();
    let cleared = engine
        .boolean_instances_blocking(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, Vec3::new(0.65, 0.0, 0.0)),
            request,
        )
        .unwrap();
    assert_eq!(cleared.stats.cache.gpu_scene_hits, 0);
    assert_eq!(cleared.stats.cache.gpu_scene_misses, 1);
    assert_eq!(cleared.stats.cache.gpu_field_hits, 0);
    assert_eq!(cleared.stats.cache.gpu_field_misses, 2);
    assert_eq!(cleared.stats.cache.gpu_scratch_hits, 0);
    assert_eq!(cleared.stats.cache.gpu_scratch_misses, 1);
}

#[test]
fn resident_field_defers_readback_and_materializes_the_real_mesh() {
    let engine = match GpuEngine::new_blocking() {
        Ok(engine) => engine,
        Err(error) => {
            eprintln!("skipping GPU resident-field test: {error}");
            return;
        }
    };
    let a = cube(2.0).unwrap();
    let b = deformed_sphere(0.8, 20, 12).unwrap();
    let transform = Vec3::new(0.55, 0.08, 0.0);
    let request = BooleanRequest {
        algorithm: crater::BooleanAlgorithm::Field,
        backend: Backend::Gpu,
        resolution: 32,
        ..BooleanRequest::default()
    };

    let resident = engine
        .dispatch_resident_instances_blocking(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, transform),
            request,
        )
        .unwrap();
    assert!(!resident.is_empty());
    assert!(!resident.stats().profiled);
    assert!(resident.stats().gpu_kernel_time.is_none());
    assert_eq!(resident.stats().field_samples, 32_usize.pow(3));
    assert_eq!(resident.stats().cache.gpu_scene_misses, 1);
    assert_eq!(resident.stats().cache.gpu_field_misses, 2);
    assert_eq!(resident.stats().cache.gpu_scratch_misses, 1);
    let dispatch_total = resident.stats().total_time;

    let materialized = engine.materialize_resident_blocking(resident).unwrap();
    assert!(
        materialized.diagnostics.output.is_closed_manifold(),
        "{:#?}",
        materialized.diagnostics.output
    );
    assert!(materialized.mesh.triangle_count() > 100);
    assert!(materialized.stats.total_time > dispatch_total);
    assert!(materialized.stats.gpu_transfer_time.is_some());

    let direct = engine
        .boolean_instances_blocking(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, transform),
            request,
        )
        .unwrap();
    assert_eq!(materialized.mesh.fingerprint(), direct.mesh.fingerprint());
    assert_eq!(materialized.diagnostics.output, direct.diagnostics.output);

    let profiled = engine
        .dispatch_resident_instances_profiled_blocking(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, transform),
            request,
        )
        .unwrap();
    assert!(profiled.stats().profiled);
    if engine.adapter_info().timestamp_queries {
        assert!(profiled.stats().gpu_kernel_time.is_some());
    }
}

#[test]
fn incremental_field_regions_reconstruct_the_exact_mesh_across_motion() {
    let engine = match GpuEngine::builder()
        .gpu_difference_region_min_samples(0)
        .build_blocking()
    {
        Ok(engine) => engine,
        Err(error) => {
            eprintln!("skipping GPU incremental-patch test: {error}");
            return;
        }
    };
    let a = cube(2.0).unwrap();
    let b = deformed_sphere(0.72, 28, 16).unwrap();
    let request = BooleanRequest {
        algorithm: crater::BooleanAlgorithm::Field,
        backend: Backend::Gpu,
        resolution: 48,
        ..BooleanRequest::default()
    };
    let mut session = GpuMeshPatchSession::new();

    for (tick, position) in [
        Vec3::new(0.42, 0.02, 0.0),
        Vec3::new(0.48, 0.04, 0.0),
        Vec3::new(0.56, 0.07, 0.0),
    ]
    .into_iter()
    .enumerate()
    {
        let resident = engine
            .dispatch_resident_instances_blocking(
                MeshInstance::new(&a),
                MeshInstance::translated(&b, position),
                request,
            )
            .unwrap();
        let patch = engine
            .materialize_resident_patch_blocking(resident, &mut session)
            .unwrap();
        assert_eq!(patch.stats.full_snapshot, tick == 0);
        assert!(patch.stats.active_cells > 0);
        assert!(!patch.updates.is_empty());
        if tick > 0 {
            assert!(
                patch.stats.copied_bytes < patch.stats.full_field_bytes,
                "partial={} full={}",
                patch.stats.copied_bytes,
                patch.stats.full_field_bytes
            );
        }

        let reconstructed = session.materialize_mesh().unwrap();
        let expected = engine
            .boolean_instances_blocking(
                MeshInstance::new(&a),
                MeshInstance::translated(&b, position),
                request,
            )
            .unwrap();
        assert_eq!(reconstructed.fingerprint(), expected.mesh.fingerprint());
        assert_eq!(reconstructed.topology_report(), expected.diagnostics.output);
    }
}

#[test]
fn resident_gpu_mesh_emission_matches_cpu_extraction_geometry() {
    let engine = match GpuEngine::builder()
        .gpu_preview_fast_path(true)
        .gpu_preview_triangle_soup(false)
        .build_blocking()
    {
        Ok(engine) => engine,
        Err(error) => {
            eprintln!("skipping GPU resident-mesh test: {error}");
            return;
        }
    };
    let a = cube(2.0).unwrap();
    let b = deformed_sphere(0.8, 20, 12).unwrap();
    let transform = Vec3::new(0.55, 0.08, 0.0);
    let request = BooleanRequest {
        algorithm: crater::BooleanAlgorithm::Field,
        backend: Backend::Gpu,
        resolution: 32,
        ..BooleanRequest::default()
    };

    let cpu_resident = engine
        .dispatch_resident_instances_blocking(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, transform),
            request,
        )
        .unwrap();
    let cpu_mesh = engine
        .materialize_resident_blocking(cpu_resident)
        .unwrap()
        .mesh;

    let gpu_resident = engine
        .dispatch_resident_instances_blocking(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, transform),
            request,
        )
        .unwrap();
    let render_mesh = engine.prepare_render_mesh(gpu_resident).unwrap();
    assert!(!render_mesh.is_empty());
    assert!(render_mesh.vertex_buffer().is_some());
    assert!(render_mesh.index_buffer().is_some());
    assert!(render_mesh.indirect_buffer().is_some());
    assert!(
        render_mesh.stats().vertex_capacity > cpu_mesh.vertex_count(),
        "capacity={}, CPU vertices={}",
        render_mesh.stats().vertex_capacity,
        cpu_mesh.vertex_count()
    );
    assert!(
        render_mesh.stats().index_capacity > cpu_mesh.triangle_count() * 3,
        "capacity={}, CPU indices={}",
        render_mesh.stats().index_capacity,
        cpu_mesh.triangle_count() * 3
    );
    let render_info = engine.inspect_render_mesh_blocking(&render_mesh).unwrap();
    assert!(!render_info.capacity_overflow);
    assert!(render_info.active_surface_cells > 0);
    assert_eq!(render_info.vertices, cpu_mesh.vertex_count());
    assert_eq!(render_info.indices, cpu_mesh.triangle_count() * 3);
    let gpu_mesh = engine.readback_render_mesh_blocking(render_mesh).unwrap();

    let cpu_topology = cpu_mesh.topology_report();
    let gpu_topology = gpu_mesh.topology_report();
    assert!(cpu_topology.is_closed_manifold(), "{cpu_topology:#?}");
    assert!(gpu_topology.is_closed_manifold(), "{gpu_topology:#?}");
    assert_eq!(gpu_mesh.vertex_count(), cpu_mesh.vertex_count());
    assert_eq!(gpu_mesh.triangle_count(), cpu_mesh.triangle_count());
    let gpu_geometry = canonical_geometry(&gpu_mesh);
    let cpu_geometry = canonical_geometry(&cpu_mesh);
    assert_eq!(gpu_geometry.len(), cpu_geometry.len());
    if gpu_geometry != cpu_geometry {
        let mismatch = gpu_geometry
            .iter()
            .zip(&cpu_geometry)
            .position(|(gpu, cpu)| gpu != cpu)
            .unwrap();
        panic!(
            "canonical triangle mismatch at {mismatch}: GPU={:?}, CPU={:?}",
            gpu_geometry[mismatch], cpu_geometry[mismatch]
        );
    }
    let relative_volume_error = (gpu_topology.absolute_volume() - cpu_topology.absolute_volume())
        .abs()
        / cpu_topology.absolute_volume().max(1.0e-9);
    assert!(
        relative_volume_error < 1.0e-5,
        "CPU={cpu_topology:#?}\nGPU={gpu_topology:#?}"
    );
}

#[test]
fn preview_triangle_soup_renders_real_geometry_and_welds_on_readback() {
    let engine = match GpuEngine::builder()
        .gpu_preview_triangle_soup(true)
        .build_blocking()
    {
        Ok(engine) => engine,
        Err(error) => {
            eprintln!("skipping GPU preview triangle-soup test: {error}");
            return;
        }
    };
    let a = cube(2.0).unwrap();
    let b = deformed_sphere(0.8, 20, 12).unwrap();
    let transform = Vec3::new(0.55, 0.08, 0.0);
    let request = BooleanRequest {
        algorithm: crater::BooleanAlgorithm::Field,
        backend: Backend::Gpu,
        resolution: 32,
        ..BooleanRequest::default()
    };

    let expected = engine
        .dispatch_resident_instances_blocking(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, transform),
            request,
        )
        .and_then(|resident| engine.materialize_resident_blocking(resident))
        .unwrap()
        .mesh;
    let render = engine
        .dispatch_resident_instances_blocking(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, transform),
            request,
        )
        .and_then(|resident| engine.prepare_render_mesh(resident))
        .unwrap();
    let info = engine.inspect_render_mesh_blocking(&render).unwrap();
    assert!(!info.capacity_overflow);
    assert_eq!(info.vertices, info.indices);
    assert_eq!(info.indices, expected.triangle_count() * 3);

    let actual = engine.readback_render_mesh_blocking(render).unwrap();
    assert!(actual.topology_report().is_closed_manifold());
    assert_eq!(actual.vertex_count(), expected.vertex_count());
    assert_eq!(actual.triangle_count(), expected.triangle_count());
    assert_eq!(canonical_geometry(&actual), canonical_geometry(&expected));
}

fn canonical_geometry(mesh: &Mesh) -> Vec<[[i64; 3]; 3]> {
    let quantize = |vertex: [f32; 3]| {
        vertex.map(|coordinate| (f64::from(coordinate) * 1_000.0).round() as i64)
    };
    let vertices = mesh
        .vertices()
        .iter()
        .copied()
        .map(quantize)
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

fn canonical_exact_geometry(mesh: &Mesh) -> Vec<[[u32; 3]; 3]> {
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

fn canonical_provenance(provenance: &[TriangleProvenance]) -> Vec<(u8, u32, Option<u32>)> {
    let mut canonical = provenance
        .iter()
        .map(|entry| {
            (
                match entry.operand {
                    BooleanOperand::A => 0,
                    BooleanOperand::B => 1,
                },
                entry.source_triangle,
                entry.material_id,
            )
        })
        .collect::<Vec<_>>();
    canonical.sort_unstable();
    canonical
}

fn assert_topology_equivalent(
    actual: &crater::TopologyReport,
    expected: &crater::TopologyReport,
) {
    assert_eq!(actual.vertex_count, expected.vertex_count);
    assert_eq!(actual.triangle_count, expected.triangle_count);
    assert_eq!(actual.degenerate_triangles, expected.degenerate_triangles);
    assert_eq!(actual.boundary_edges, expected.boundary_edges);
    assert_eq!(actual.non_manifold_edges, expected.non_manifold_edges);
    assert_eq!(actual.orientation_conflicts, expected.orientation_conflicts);
    assert_eq!(actual.unreferenced_vertices, expected.unreferenced_vertices);
    assert!((actual.signed_volume - expected.signed_volume).abs() <= 1.0e-9);
}

#[test]
fn canonical_preview_geometry_preserves_triangle_winding() {
    let vertices = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let forward = Mesh::new(vertices.clone(), vec![[0, 1, 2]]).unwrap();
    let cyclic = Mesh::new(vertices.clone(), vec![[1, 2, 0]]).unwrap();
    let reversed = Mesh::new(vertices, vec![[0, 2, 1]]).unwrap();

    assert_eq!(canonical_geometry(&forward), canonical_geometry(&cyclic));
    assert_ne!(canonical_geometry(&forward), canonical_geometry(&reversed));
}

#[test]
fn dropping_old_resident_ticks_recycles_bounded_scratch_buffers() {
    let engine = match GpuEngine::new_blocking() {
        Ok(engine) => engine,
        Err(_) => return,
    };
    let a = cube(2.0).unwrap();
    let b = uv_sphere(0.8, 16, 10).unwrap();
    let request = BooleanRequest {
        algorithm: crater::BooleanAlgorithm::Field,
        backend: Backend::Gpu,
        resolution: 28,
        ..BooleanRequest::default()
    };

    let first = engine
        .dispatch_resident_instances_blocking(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, Vec3::new(0.35, 0.0, 0.0)),
            request,
        )
        .unwrap();
    let retained_bytes = first.stats().cache.gpu_scratch_resident_bytes;
    assert_eq!(first.stats().cache.gpu_scratch_misses, 1);
    drop(first);

    let latest = engine
        .dispatch_resident_instances_blocking(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, Vec3::new(0.65, 0.05, 0.0)),
            request,
        )
        .unwrap();
    assert_eq!(latest.stats().cache.gpu_scene_hits, 1);
    assert_eq!(latest.stats().cache.gpu_field_hits, 2);
    assert_eq!(latest.stats().cache.gpu_scratch_hits, 1);
    assert_eq!(latest.stats().cache.gpu_scratch_entry_count, 1);
    let latest_bytes = latest.stats().cache.gpu_scratch_resident_bytes;
    assert!(latest_bytes <= retained_bytes);
    let result = engine.materialize_resident_blocking(latest).unwrap();
    assert!(result.diagnostics.output.is_closed_manifold());
    assert_eq!(result.stats.cache.gpu_scratch_entry_count, 1);
    assert_eq!(result.stats.cache.gpu_scratch_resident_bytes, latest_bytes);
}

#[test]
fn moving_grid_operations_use_the_full_gpu_pipeline() {
    let engine = match GpuEngine::new_blocking() {
        Ok(engine) => engine,
        Err(_) => return,
    };
    let a = cube(2.0).unwrap();
    let b = uv_sphere(0.7, 12, 8).unwrap();
    let result = engine
        .boolean_instances_blocking(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, Vec3::new(1.1, 0.0, 0.0)),
            BooleanRequest {
                algorithm: crater::BooleanAlgorithm::Field,
                operation: BooleanOperation::Union,
                backend: Backend::Gpu,
                resolution: 24,
                ..BooleanRequest::default()
            },
        )
        .unwrap();
    assert_eq!(result.stats.cache.gpu_field_hits, 0);
    assert_eq!(result.stats.cache.gpu_field_misses, 0);
    assert!(
        result.diagnostics.output.is_closed_manifold(),
        "{:#?}",
        result.diagnostics.output
    );
}

#[test]
fn bounds_pruned_difference_matches_cpu_with_a_disjoint_cutter() {
    let engine = match GpuEngine::new_blocking() {
        Ok(engine) => engine,
        Err(_) => return,
    };
    let a = cube(2.0).unwrap();
    let b = uv_sphere(0.8, 16, 10).unwrap();
    let b = MeshInstance::translated(&b, Vec3::new(4.0, 0.0, 0.0));
    let request = BooleanRequest {
        algorithm: crater::BooleanAlgorithm::Field,
        operation: BooleanOperation::Difference,
        resolution: 32,
        ..BooleanRequest::default()
    };
    let cpu = engine
        .boolean_instances_blocking(
            MeshInstance::new(&a),
            b,
            BooleanRequest {
                algorithm: crater::BooleanAlgorithm::Field,
                backend: Backend::Cpu,
                ..request
            },
        )
        .unwrap();
    let gpu = engine
        .boolean_instances_blocking(
            MeshInstance::new(&a),
            b,
            BooleanRequest {
                algorithm: crater::BooleanAlgorithm::Field,
                backend: Backend::Gpu,
                ..request
            },
        )
        .unwrap();

    assert_eq!(gpu.mesh.triangle_count(), cpu.mesh.triangle_count());
    let volume_delta =
        (gpu.diagnostics.output.absolute_volume() - cpu.diagnostics.output.absolute_volume()).abs();
    assert!(volume_delta < 1.0e-5, "volume delta={volume_delta}");
    assert!(gpu.diagnostics.output.is_closed_manifold());
}

#[test]
fn affected_region_dispatch_matches_full_grid_across_transforms() {
    let region_engine = match GpuEngine::builder()
        .gpu_difference_region_min_samples(0)
        .build_blocking()
    {
        Ok(engine) => engine,
        Err(_) => return,
    };
    let full_engine = GpuEngine::builder()
        .gpu_difference_region_dispatch(false)
        .build_blocking()
        .unwrap();
    let a = deformed_sphere(1.2, 40, 24).unwrap();
    let b = uv_sphere(0.76, 28, 18).unwrap();
    let request = BooleanRequest {
        algorithm: crater::BooleanAlgorithm::Field,
        operation: BooleanOperation::Difference,
        backend: Backend::Gpu,
        resolution: 40,
        ..BooleanRequest::default()
    };
    let transforms = [
        Mat4::from_translation(Vec3::new(0.55, 0.08, 0.0)),
        Mat4::from_scale_rotation_translation(
            Vec3::splat(1.15),
            Quat::from_rotation_y(0.41),
            Vec3::new(0.72, -0.12, 0.09),
        ),
        Mat4::from_translation(Vec3::new(4.0, 0.0, 0.0)),
    ];

    for (index, transform) in transforms.into_iter().enumerate() {
        let region = region_engine
            .boolean_instances_blocking(
                MeshInstance::new(&a),
                MeshInstance::with_transform(&b, transform),
                request,
            )
            .unwrap();
        let full = full_engine
            .boolean_instances_blocking(
                MeshInstance::new(&a),
                MeshInstance::with_transform(&b, transform),
                request,
            )
            .unwrap();

        assert_eq!(
            region.mesh.triangle_count(),
            full.mesh.triangle_count(),
            "transform {index}"
        );
        assert!(
            region.diagnostics.output.is_closed_manifold(),
            "transform {index}: {:#?}",
            region.diagnostics.output
        );
        let full_volume = full.diagnostics.output.absolute_volume();
        let relative_volume_delta = (region.diagnostics.output.absolute_volume() - full_volume)
            .abs()
            / full_volume.max(1.0e-9);
        assert!(
            relative_volume_delta < 1.0e-5,
            "transform {index}: region volume={}, full volume={full_volume}, relative delta={relative_volume_delta}",
            region.diagnostics.output.absolute_volume()
        );
    }
}

#[test]
fn resident_local_cutter_field_matches_cpu_across_transforms() {
    let engine = match GpuEngine::new_blocking() {
        Ok(engine) => engine,
        Err(_) => return,
    };
    let a = cube(2.0).unwrap();
    let b = deformed_sphere(0.8, 32, 18).unwrap();
    let request = BooleanRequest {
        algorithm: crater::BooleanAlgorithm::Field,
        operation: BooleanOperation::Difference,
        resolution: 34,
        ..BooleanRequest::default()
    };
    let transforms = [
        Mat4::from_translation(Vec3::new(0.35, 0.05, 0.0)),
        Mat4::from_scale_rotation_translation(
            Vec3::splat(1.2),
            Quat::from_rotation_y(0.37),
            Vec3::new(0.68, -0.08, 0.1),
        ),
    ];

    for (index, transform) in transforms.into_iter().enumerate() {
        let cpu = engine
            .boolean_instances_blocking(
                MeshInstance::new(&a),
                MeshInstance::with_transform(&b, transform),
                BooleanRequest {
                    algorithm: crater::BooleanAlgorithm::Field,
                    backend: Backend::Cpu,
                    ..request
                },
            )
            .unwrap();
        let gpu = engine
            .boolean_instances_blocking(
                MeshInstance::new(&a),
                MeshInstance::with_transform(&b, transform),
                BooleanRequest {
                    algorithm: crater::BooleanAlgorithm::Field,
                    backend: Backend::Gpu,
                    ..request
                },
            )
            .unwrap();
        let cpu_volume = cpu.diagnostics.output.absolute_volume();
        let gpu_volume = gpu.diagnostics.output.absolute_volume();
        let relative_volume_error = (gpu_volume - cpu_volume).abs() / cpu_volume.max(1.0e-9);
        let triangle_delta_ratio = gpu
            .mesh
            .triangle_count()
            .abs_diff(cpu.mesh.triangle_count()) as f64
            / cpu.mesh.triangle_count() as f64;
        assert!(
            relative_volume_error < 0.01,
            "transform {index}: CPU volume={cpu_volume}, GPU volume={gpu_volume}"
        );
        assert!(
            triangle_delta_ratio < 0.01,
            "transform {index}: CPU triangles={}, GPU triangles={}",
            cpu.mesh.triangle_count(),
            gpu.mesh.triangle_count()
        );
        assert!(gpu.diagnostics.output.is_closed_manifold());
        if index == 0 {
            assert_eq!(gpu.stats.cache.gpu_field_misses, 2);
        } else {
            assert_eq!(gpu.stats.cache.gpu_field_hits, 2);
            assert_eq!(gpu.stats.cache.gpu_field_misses, 0);
        }
    }
}

#[test]
fn resident_oriented_sheet_field_matches_cpu() {
    let engine = match GpuEngine::new_blocking() {
        Ok(engine) => engine,
        Err(_) => return,
    };
    let a = cube(2.0).unwrap();
    let b = sheet(4.0).unwrap();
    let request = BooleanRequest {
        algorithm: crater::BooleanAlgorithm::Field,
        operation: BooleanOperation::Difference,
        fill_rule_b: FillRule::OrientedSheet,
        resolution: 30,
        ..BooleanRequest::default()
    };
    let cpu = engine
        .boolean_instances_blocking(
            MeshInstance::new(&a),
            MeshInstance::new(&b),
            BooleanRequest {
                algorithm: crater::BooleanAlgorithm::Field,
                backend: Backend::Cpu,
                ..request
            },
        )
        .unwrap();
    let gpu = engine
        .boolean_instances_blocking(
            MeshInstance::new(&a),
            MeshInstance::new(&b),
            BooleanRequest {
                algorithm: crater::BooleanAlgorithm::Field,
                backend: Backend::Gpu,
                ..request
            },
        )
        .unwrap();
    let volume_delta =
        (gpu.diagnostics.output.absolute_volume() - cpu.diagnostics.output.absolute_volume()).abs();
    assert!(volume_delta < 0.05, "volume delta={volume_delta}");
    assert!(gpu.diagnostics.output.is_closed_manifold());
}

#[test]
fn even_odd_non_manifold_cutter_returns_a_closed_gpu_result() {
    let engine = match GpuEngine::new_blocking() {
        Ok(engine) => engine,
        Err(_) => return,
    };
    let a = cube(2.0).unwrap();
    let b = Mesh::new(
        vec![
            [-0.6, -0.5, 0.0],
            [0.6, -0.5, 0.0],
            [0.0, 0.6, 0.0],
            [0.0, 0.0, 0.75],
            [0.0, 0.0, -0.75],
        ],
        vec![
            [0, 2, 1],
            [0, 1, 3],
            [1, 2, 3],
            [2, 0, 3],
            [0, 1, 2],
            [1, 0, 4],
            [2, 1, 4],
            [0, 2, 4],
        ],
    )
    .unwrap();
    assert!(b.topology_report().non_manifold_edges > 0);

    let gpu = engine
        .boolean_blocking(
            &a,
            &b,
            BooleanRequest {
                algorithm: crater::BooleanAlgorithm::Field,
                backend: Backend::Gpu,
                resolution: 34,
                ..BooleanRequest::default()
            },
        )
        .unwrap();
    assert!(gpu.mesh.triangle_count() > 100);
    assert!(
        gpu.diagnostics.output.is_closed_manifold(),
        "{:#?}",
        gpu.diagnostics.output
    );
}

/// Closed, consistently oriented two-manifold output of the exact surface
/// Boolean (as `assert_exact_closed` in surface_boolean.rs): facets below
/// the relative-area contract are allowed only as needles of the exact
/// arrangement, and every facet keeps a nonzero area.
fn assert_exact_closed_mesh(mesh: &Mesh, context: &str) {
    let report = mesh.topology_report();
    assert_eq!(report.boundary_edges, 0, "{context}: {report:#?}");
    assert_eq!(report.non_manifold_edges, 0, "{context}: {report:#?}");
    assert_eq!(report.orientation_conflicts, 0, "{context}: {report:#?}");
    let vertices = mesh.vertices();
    let mut slivers = 0;
    for triangle in mesh.triangles() {
        let p = triangle.map(|index| vertices[index as usize].map(f64::from));
        let edge = |a: [f64; 3], b: [f64; 3]| [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let squared = |d: [f64; 3]| d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        let (ab, ac, bc) = (edge(p[0], p[1]), edge(p[0], p[2]), edge(p[1], p[2]));
        let normal = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        let lengths = [squared(ab), squared(ac), squared(bc)];
        let longest = lengths.into_iter().fold(0.0, f64::max);
        let shortest = lengths.into_iter().fold(f64::INFINITY, f64::min);
        assert!(squared(normal) > 0.0, "{context}: zero-area facet {p:?}");
        if squared(normal) <= longest * longest * 1.0e-12 {
            slivers += 1;
            assert!(
                shortest < longest * 2.0_f64.powi(-40),
                "{context}: avoidable sliver {p:?}"
            );
        }
    }
    assert_eq!(slivers, report.degenerate_triangles, "{context}");
}

#[test]
fn surface_preview_readback_and_field_download_emit_gpu_results() {
    let engine = match GpuEngine::new_blocking() {
        Ok(engine) => engine,
        Err(error) => {
            eprintln!("skipping GPU emit test: {error}");
            return;
        }
    };
    let a = deformed_sphere(1.0, 48, 24).unwrap();
    let b = uv_sphere(0.82, 40, 24).unwrap();
    let instance_b = MeshInstance::translated(&b, Vec3::new(0.55, 0.08, 0.0));
    let request = BooleanRequest {
        algorithm: BooleanAlgorithm::Surface,
        operation: BooleanOperation::Difference,
        backend: Backend::Gpu,
        ..BooleanRequest::default()
    };
    let cpu = engine
        .boolean_instances_blocking(
            MeshInstance::new(&a),
            instance_b,
            BooleanRequest {
                backend: Backend::Cpu,
                ..request
            },
        )
        .unwrap();
    let preview = engine
        .prepare_surface_preview_instances_blocking(MeshInstance::new(&a), instance_b, request)
        .unwrap();
    let triangles = preview.triangle_count();
    let emitted = engine.readback_surface_preview_blocking(preview).unwrap();
    assert_eq!(emitted.triangle_count(), triangles);
    assert_eq!(canonical_geometry(&emitted), canonical_geometry(&cpu.mesh));
    // The exact surface Boolean keeps rounding needles here (uv_sphere's
    // theta = pi meridian; EXACT_BOOLEAN_DESIGN.md Section 2, item 4), so the
    // emitted mesh is held to the exact path's contract, not
    // `is_closed_manifold`.
    assert_exact_closed_mesh(&emitted, "emitted Surface preview");
    let topology = emitted.topology_report();
    let volume = cpu.mesh.topology_report().absolute_volume();
    assert!((topology.absolute_volume() - volume).abs() <= 1.0e-6 * volume);

    let field_request = BooleanRequest {
        algorithm: BooleanAlgorithm::Field,
        resolution: 32,
        ..request
    };
    let field = engine
        .dispatch_resident_instances_blocking(MeshInstance::new(&a), instance_b, field_request)
        .unwrap();
    let samples = engine.download_resident_field_blocking(field).unwrap();
    let count: usize = samples.dimensions.iter().map(|&d| d as usize).product();
    assert!(count > 0);
    assert_eq!(samples.values.len(), count);
    assert!(samples.values.iter().all(|value| value.is_finite()));
    let inside = samples.values.iter().filter(|v| v.is_sign_negative()).count();
    assert!(inside > 0 && inside < count);
    // The field's inside samples agree with the extracted mesh's volume.
    let cell = samples.step.x * samples.step.y * samples.step.z;
    let rendered = engine
        .dispatch_resident_instances_blocking(MeshInstance::new(&a), instance_b, field_request)
        .and_then(|field| engine.materialize_resident_blocking(field))
        .unwrap();
    let sampled_volume = inside as f64 * f64::from(cell);
    let mesh_volume = rendered.diagnostics.output.absolute_volume();
    assert!(
        (sampled_volume - mesh_volume).abs() <= 0.15 * mesh_volume,
        "sampled {sampled_volume}, mesh {mesh_volume}"
    );
}

fn read_gpu_buffer(engine: &GpuEngine, buffer: &wgpu::Buffer, bytes: u64) -> Vec<u8> {
    let device = engine.device();
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("preview identity readback"),
        size: bytes.max(4),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &readback, 0, bytes);
    engine.queue().submit([encoder.finish()]);
    readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let mapped = readback.slice(..).get_mapped_range().unwrap();
    let out = mapped[..bytes as usize].to_vec();
    drop(mapped);
    out
}

/// Bit-level canonical triangle soup; `-0.0` and `0.0` are one value.
fn canonical_bits(vertices: &[[f32; 3]], triangles: &[[u32; 3]]) -> Vec<[[u32; 3]; 3]> {
    let key = |vertex: [f32; 3]| vertex.map(|value| (value + 0.0).to_bits());
    let mut out = triangles
        .iter()
        .map(|triangle| {
            let p = triangle.map(|index| key(vertices[index as usize]));
            [p, [p[1], p[2], p[0]], [p[2], p[0], p[1]]]
                .into_iter()
                .min()
                .unwrap()
        })
        .collect::<Vec<_>>();
    out.sort_unstable();
    out
}

/// One GPU engine reused across a moving cutter (exact selection reuse, GPU
/// candidate envelope and motion state engaged) gives, on both GPU lanes,
/// exactly the result of a fresh CPU engine for every pose, including large
/// jumps, the cutter leaving and re-entering the body and a body change.
#[test]
fn reused_moving_cutter_gpu_lanes_equal_fresh_cpu_calls_bit_for_bit() {
    let engine = match GpuEngine::new_blocking() {
        Ok(engine) => engine,
        Err(error) => {
            eprintln!("skipping reuse identity test: {error}");
            return;
        }
    };
    // Above the cluster graph's 65,536 triangles.
    let body = deformed_sphere(1.0, 256, 160).unwrap();
    assert!(body.triangle_count() >= 65_536);
    let other_body = deformed_sphere(1.05, 224, 136).unwrap();
    let cutter = uv_sphere(0.35, 40, 20).unwrap();
    let start = Vec3::new(0.82, 0.05, 0.03);
    let mut poses: Vec<Option<Vec3>> = (0..8)
        .map(|step| Some(start + Vec3::new(-1.0e-3, 0.7e-3, 0.0) * step as f32))
        .collect();
    poses.extend([
        Some(Vec3::new(-0.8, 0.2, 0.25)),
        Some(Vec3::new(4.0, 0.0, 0.0)),
        Some(Vec3::new(0.0, 0.9, 0.1)),
        Some(Vec3::ZERO),
        None,
        Some(Vec3::new(0.0, 0.901, 0.1)),
        Some(Vec3::new(0.0, 0.902, 0.1)),
    ]);
    for operation in [BooleanOperation::Difference, BooleanOperation::Intersection] {
        for (index, pose) in poses.iter().enumerate() {
            let (a, b) = match pose {
                Some(translation) => (
                    MeshInstance::new(&body),
                    MeshInstance::translated(&cutter, *translation),
                ),
                None => (
                    MeshInstance::new(&other_body),
                    MeshInstance::translated(&cutter, Vec3::new(0.9, 0.0, 0.0)),
                ),
            };
            let context = format!("{operation:?} pose {index}");
            let request = BooleanRequest {
                algorithm: BooleanAlgorithm::Surface,
                operation,
                backend: Backend::Gpu,
                ..BooleanRequest::default()
            };
            let fresh = crater::Engine::default()
                .boolean_instances(
                    a,
                    b,
                    BooleanRequest {
                        backend: Backend::Cpu,
                        ..request
                    },
                )
                .unwrap_or_else(|error| panic!("{context}: fresh CPU: {error}"));
            let bits = |mesh: &Mesh| -> Vec<[u32; 3]> {
                mesh.vertices().iter().map(|vertex| vertex.map(f32::to_bits)).collect()
            };
            let host = engine
                .boolean_instances_blocking(a, b, request)
                .unwrap_or_else(|error| panic!("{context}: gpu-cpu: {error}"));
            assert!(
                bits(&host.mesh) == bits(&fresh.mesh) && host.mesh.triangles() == fresh.mesh.triangles(),
                "{context}: gpu-cpu result differs from a fresh CPU call"
            );
            let resident = engine
                .prepare_surface_preview_instances_blocking(a, b, request)
                .unwrap_or_else(|error| panic!("{context}: gpu-only: {error}"));
            let triangle_count = resident.triangle_count();
            assert_eq!(triangle_count, fresh.mesh.triangle_count(), "{context}");
            if triangle_count > 0 {
                let index_bytes = read_gpu_buffer(
                    &engine,
                    resident.index_buffer().unwrap(),
                    (triangle_count * 12) as u64,
                );
                let indices: Vec<u32> = bytemuck::pod_collect_to_vec(&index_bytes);
                let triangles: Vec<[u32; 3]> = indices
                    .chunks_exact(3)
                    .map(|chunk| [chunk[0], chunk[1], chunk[2]])
                    .collect();
                let vertex_count = indices.iter().copied().max().unwrap() as usize + 1;
                let vertex_bytes = read_gpu_buffer(
                    &engine,
                    resident.vertex_buffer().unwrap(),
                    (vertex_count * 16) as u64,
                );
                let raw: Vec<f32> = bytemuck::pod_collect_to_vec(&vertex_bytes);
                let vertices: Vec<[f32; 3]> = raw
                    .chunks_exact(4)
                    .map(|chunk| [chunk[0], chunk[1], chunk[2]])
                    .collect();
                assert!(
                    canonical_bits(&vertices, &triangles)
                        == canonical_bits(fresh.mesh.vertices(), fresh.mesh.triangles()),
                    "{context}: gpu-only resident geometry differs from a fresh CPU call"
                );
            }
            let baked = engine
                .materialize_surface_preview_blocking(resident)
                .unwrap_or_else(|error| panic!("{context}: bake: {error}"));
            assert!(
                bits(&baked.mesh) == bits(&fresh.mesh) && baked.mesh.triangles() == fresh.mesh.triangles(),
                "{context}: gpu-only bake differs from a fresh CPU call"
            );
        }
    }
}

/// The GPU-resident Surface preview must equal the CPU result exactly: same
/// triangles, same vertex bits, for transformed instances across poses and
/// all operations (no tolerated triangle delta).
#[test]
fn surface_preview_geometry_equals_the_cpu_result_bit_for_bit() {
    let engine = match GpuEngine::new_blocking() {
        Ok(engine) => engine,
        Err(error) => {
            eprintln!("skipping preview identity test: {error}");
            return;
        }
    };
    let a = deformed_sphere(1.0, 48, 24).unwrap();
    let b = uv_sphere(0.7, 40, 20).unwrap();
    let box_b = cube(0.9).unwrap();
    let far = Vec3::new(3.0e4, -2.0e4, 1.0e4);
    for (cutter, label, origin) in [
        (&b, "sphere", Vec3::ZERO),
        (&box_b, "cube", Vec3::ZERO),
        (&b, "far sphere", far),
    ] {
        let instance_a = MeshInstance::translated(&a, origin);
        for pose in 0..4 {
            let angle = 0.37 * pose as f32;
            let transform = Mat4::from_scale_rotation_translation(
                Vec3::splat(1.0 + 0.125 * pose as f32),
                Quat::from_rotation_y(angle) * Quat::from_rotation_x(0.5 * angle),
                origin + Vec3::new(0.45 - 0.1 * pose as f32, 0.07 * pose as f32, 0.2),
            );
            for operation in [
                BooleanOperation::Union,
                BooleanOperation::Intersection,
                BooleanOperation::Difference,
            ] {
                let request = BooleanRequest {
                    algorithm: BooleanAlgorithm::Surface,
                    operation,
                    backend: Backend::Gpu,
                    ..BooleanRequest::default()
                };
                let instance_b = MeshInstance::with_transform(cutter, transform);
                let context = format!("{label} pose {pose} {operation:?}");
                let expected = engine
                    .boolean_instances_blocking(
                        instance_a,
                        instance_b,
                        BooleanRequest {
                            backend: Backend::Cpu,
                            ..request
                        },
                    )
                    .unwrap_or_else(|error| panic!("{context}: CPU: {error}"));
                let resident = engine
                    .prepare_surface_preview_instances_blocking(instance_a, instance_b, request)
                    .unwrap_or_else(|error| panic!("{context}: {error}"));
                assert_eq!(
                    resident.triangle_count(),
                    expected.mesh.triangle_count(),
                    "{context}"
                );
                let triangle_count = resident.triangle_count();
                if triangle_count == 0 {
                    continue;
                }
                let index_bytes = read_gpu_buffer(
                    &engine,
                    resident.index_buffer().unwrap(),
                    (triangle_count * 12) as u64,
                );
                let indices: Vec<u32> = bytemuck::pod_collect_to_vec(&index_bytes);
                let triangles: Vec<[u32; 3]> = indices
                    .chunks_exact(3)
                    .map(|chunk| [chunk[0], chunk[1], chunk[2]])
                    .collect();
                let vertex_count = indices.iter().copied().max().unwrap() as usize + 1;
                let vertex_bytes = read_gpu_buffer(
                    &engine,
                    resident.vertex_buffer().unwrap(),
                    (vertex_count * 16) as u64,
                );
                let raw: Vec<f32> = bytemuck::pod_collect_to_vec(&vertex_bytes);
                let vertices: Vec<[f32; 3]> = raw
                    .chunks_exact(4)
                    .map(|chunk| [chunk[0], chunk[1], chunk[2]])
                    .collect();
                assert!(
                    canonical_bits(&vertices, &triangles)
                        == canonical_bits(expected.mesh.vertices(), expected.mesh.triangles()),
                    "{context}: GPU preview geometry differs from the CPU result"
                );
                // Combinatorially closed and oriented (exact output may keep
                // thin facets that the relative-area audit calls degenerate).
                let report = &expected.diagnostics.output;
                assert_eq!(report.boundary_edges, 0, "{context}");
                assert_eq!(report.non_manifold_edges, 0, "{context}");
                assert_eq!(report.orientation_conflicts, 0, "{context}");
            }
        }
    }
}

/// Two disjoint closed shells as one tool mesh (as the site hero sends).
fn two_shell_tool(first: Vec3, second: Vec3, sphere_rings: u32) -> Mesh {
    let sphere = uv_sphere(0.3, sphere_rings * 2, sphere_rings).unwrap();
    let block = cube(0.35).unwrap();
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for (mesh, offset) in [(&sphere, first), (&block, second)] {
        let base = vertices.len() as u32;
        vertices.extend(
            mesh.vertices()
                .iter()
                .map(|v| [v[0] + offset.x, v[1] + offset.y, v[2] + offset.z]),
        );
        triangles.extend(mesh.triangles().iter().map(|t| t.map(|i| i + base)));
    }
    Mesh::new(vertices, triangles).unwrap()
}

/// A plan made on the CPU and drawn by the GPU (the site hero's GPU lane:
/// planned in one worker, assembled where it is drawn) must give the CPU
/// result exactly, bit for bit, while the tool moves and changes shape, the
/// body changes, the result empties and the cut misses.
#[test]
fn surface_payload_preview_equals_the_cpu_result_bit_for_bit() {
    let engine = match GpuEngine::new_blocking() {
        Ok(engine) => engine,
        Err(error) => {
            eprintln!("skipping payload preview test: {error}");
            return;
        }
    };
    let planner = crater::Engine::default();
    let body = deformed_sphere(1.0, 96, 48).unwrap();
    let other_body = deformed_sphere(1.05, 80, 40).unwrap();
    let request = BooleanRequest {
        algorithm: BooleanAlgorithm::Surface,
        operation: BooleanOperation::Difference,
        backend: Backend::Gpu,
        ..BooleanRequest::default()
    };
    // (body, tool, tool transform): drifting poses with a re-made tool
    // every step, a tool shape change, a body change, a miss and a tool
    // that swallows the body.
    let mut cases: Vec<(&Mesh, Mesh, Mat4)> = Vec::new();
    for step in 0..6 {
        let drift = Vec3::new(-2.0e-3, 1.5e-3, 0.0) * step as f32;
        cases.push((
            &body,
            two_shell_tool(Vec3::new(0.85, 0.1, 0.0) + drift, Vec3::new(-0.2, 0.9, 0.2) - drift, 10),
            Mat4::IDENTITY,
        ));
    }
    cases.push((&body, two_shell_tool(Vec3::new(0.8, 0.2, 0.1), Vec3::new(0.1, -0.9, 0.3), 14), Mat4::IDENTITY));
    cases.push((
        &body,
        two_shell_tool(Vec3::new(0.8, 0.2, 0.1), Vec3::new(0.1, -0.9, 0.3), 14),
        Mat4::from_rotation_translation(Quat::from_rotation_y(0.4), Vec3::new(0.02, 0.0, -0.01)),
    ));
    cases.push((&other_body, two_shell_tool(Vec3::new(0.9, 0.0, 0.1), Vec3::new(0.0, 0.95, 0.0), 10), Mat4::IDENTITY));
    cases.push((&body, two_shell_tool(Vec3::new(5.0, 0.0, 0.0), Vec3::new(-5.0, 0.0, 0.0), 10), Mat4::IDENTITY));
    cases.push((&body, two_shell_tool(Vec3::new(0.85, 0.1, 0.0), Vec3::new(-0.2, 0.9, 0.2), 10), Mat4::IDENTITY));
    cases.push((&body, uv_sphere(3.0, 24, 12).unwrap(), Mat4::IDENTITY));
    cases.push((&body, two_shell_tool(Vec3::new(0.85, 0.1, 0.0), Vec3::new(-0.2, 0.9, 0.2), 10), Mat4::IDENTITY));
    for (index, (a_mesh, tool, transform)) in cases.iter().enumerate() {
        let context = format!("case {index}");
        let a = MeshInstance::new(a_mesh);
        let b = MeshInstance::with_transform(tool, *transform);
        let fresh = crater::Engine::default()
            .boolean_instances(a, b, BooleanRequest { backend: Backend::Cpu, ..request })
            .unwrap_or_else(|error| panic!("{context}: fresh CPU: {error}"));
        let payload = planner
            .surface_preview_payload_instances(a, b, request)
            .unwrap_or_else(|error| panic!("{context}: payload: {error}"));
        assert_eq!(payload.triangle_count(), fresh.mesh.triangle_count(), "{context}");
        // Through the worker boundary: words out, words in.
        let payload = crater::SurfacePreviewPayload::from_words(payload.into_words());
        let resident = engine
            .prepare_surface_preview_from_payload(a, b, request, &payload)
            .unwrap_or_else(|error| panic!("{context}: gpu assembly: {error}"));
        let triangle_count = resident.triangle_count();
        assert_eq!(triangle_count, fresh.mesh.triangle_count(), "{context}");
        if triangle_count > 0 {
            let index_bytes = read_gpu_buffer(
                &engine,
                resident.index_buffer().unwrap(),
                (triangle_count * 12) as u64,
            );
            let indices: Vec<u32> = bytemuck::pod_collect_to_vec(&index_bytes);
            let triangles: Vec<[u32; 3]> = indices
                .chunks_exact(3)
                .map(|chunk| [chunk[0], chunk[1], chunk[2]])
                .collect();
            let vertex_count = indices.iter().copied().max().unwrap() as usize + 1;
            let vertex_bytes = read_gpu_buffer(
                &engine,
                resident.vertex_buffer().unwrap(),
                (vertex_count * 16) as u64,
            );
            let raw: Vec<f32> = bytemuck::pod_collect_to_vec(&vertex_bytes);
            let vertices: Vec<[f32; 3]> = raw
                .chunks_exact(4)
                .map(|chunk| [chunk[0], chunk[1], chunk[2]])
                .collect();
            assert!(
                canonical_bits(&vertices, &triangles)
                    == canonical_bits(fresh.mesh.vertices(), fresh.mesh.triangles()),
                "{context}: payload geometry differs from a fresh CPU call"
            );
        }
        let bits = |mesh: &Mesh| -> Vec<[u32; 3]> {
            mesh.vertices().iter().map(|vertex| vertex.map(f32::to_bits)).collect()
        };
        let baked = engine
            .materialize_surface_preview_blocking(resident)
            .unwrap_or_else(|error| panic!("{context}: bake: {error}"));
        assert!(
            bits(&baked.mesh) == bits(&fresh.mesh) && baked.mesh.triangles() == fresh.mesh.triangles(),
            "{context}: payload bake differs from a fresh CPU call"
        );
        // A payload for other operands is refused, never drawn: another
        // body, the same tool moved (same counts), the same tool under
        // another transform, and the body under another transform.
        if index == 0 {
            assert!(engine
                .prepare_surface_preview_from_payload(MeshInstance::new(&other_body), b, request, &payload)
                .is_err());
            let moved = two_shell_tool(Vec3::new(0.86, 0.1, 0.0), Vec3::new(-0.2, 0.9, 0.2), 10);
            assert_eq!(moved.vertex_count(), tool.vertex_count());
            assert_eq!(moved.triangle_count(), tool.triangle_count());
            assert!(engine
                .prepare_surface_preview_from_payload(a, MeshInstance::new(&moved), request, &payload)
                .is_err());
            let shifted = Mat4::from_translation(Vec3::new(1.0e-3, 0.0, 0.0));
            assert!(engine
                .prepare_surface_preview_from_payload(a, MeshInstance::with_transform(tool, shifted), request, &payload)
                .is_err());
            assert!(engine
                .prepare_surface_preview_from_payload(MeshInstance::with_transform(a_mesh, shifted), b, request, &payload)
                .is_err());
        }
    }
}

/// Payload draws that overlap on one engine (two threads, each drawing its
/// own tool from its own plan) each give their own exact CPU result: the
/// engine's shared payload scene never lets one call assemble from the
/// other's tool. `&self` GPU objects allow overlapping calls.
#[test]
fn overlapping_surface_payload_draws_each_equal_their_cpu_result() {
    let engine = match GpuEngine::new_blocking() {
        Ok(engine) => engine,
        Err(error) => {
            eprintln!("skipping overlapping payload test: {error}");
            return;
        }
    };
    let body = deformed_sphere(1.0, 96, 48).unwrap();
    let request = BooleanRequest {
        algorithm: BooleanAlgorithm::Surface,
        operation: BooleanOperation::Difference,
        backend: Backend::Gpu,
        ..BooleanRequest::default()
    };
    let tools = [
        two_shell_tool(Vec3::new(0.85, 0.1, 0.0), Vec3::new(-0.2, 0.9, 0.2), 10),
        two_shell_tool(Vec3::new(-0.8, -0.2, 0.1), Vec3::new(0.1, -0.9, 0.3), 14),
    ];
    let draws = 300;
    let mismatches = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for tool in &tools {
            let (engine, body, mismatches) = (&engine, &body, &mismatches);
            scope.spawn(move || {
                let a = MeshInstance::new(body);
                let b = MeshInstance::new(tool);
                let fresh = crater::Engine::default()
                    .boolean_instances(a, b, BooleanRequest { backend: Backend::Cpu, ..request })
                    .unwrap();
                let expected = canonical_bits(fresh.mesh.vertices(), fresh.mesh.triangles());
                let payload = crater::Engine::default()
                    .surface_preview_payload_instances(a, b, request)
                    .unwrap();
                for _ in 0..draws {
                    let resident = engine
                        .prepare_surface_preview_from_payload(a, b, request, &payload)
                        .unwrap();
                    let triangle_count = resident.triangle_count();
                    assert_eq!(triangle_count, fresh.mesh.triangle_count());
                    let index_bytes = read_gpu_buffer(
                        engine,
                        resident.index_buffer().unwrap(),
                        (triangle_count * 12) as u64,
                    );
                    let indices: Vec<u32> = bytemuck::pod_collect_to_vec(&index_bytes);
                    let triangles: Vec<[u32; 3]> =
                        indices.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
                    let vertex_count = indices.iter().copied().max().unwrap() as usize + 1;
                    let vertex_bytes = read_gpu_buffer(
                        engine,
                        resident.vertex_buffer().unwrap(),
                        (vertex_count * 16) as u64,
                    );
                    let raw: Vec<f32> = bytemuck::pod_collect_to_vec(&vertex_bytes);
                    let vertices: Vec<[f32; 3]> =
                        raw.chunks_exact(4).map(|c| [c[0], c[1], c[2]]).collect();
                    if canonical_bits(&vertices, &triangles) != expected {
                        mismatches.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            });
        }
    });
    let mismatches = mismatches.into_inner();
    assert_eq!(
        mismatches,
        0,
        "{mismatches} of {} overlapping payload draws differ from their CPU result",
        draws * tools.len()
    );
}
