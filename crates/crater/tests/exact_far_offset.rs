//! Exact Boolean of models placed far from the origin (Section 26 of
//! `benchmarks/reports/EXACT_BOOLEAN_DESIGN.md`): the broad phase stays bounded and
//! the result is the exact Boolean of the world-space f32 positions, so it
//! equals the Boolean of the same meshes baked into world space.

use crater::primitives::{deformed_sphere, uv_sphere};
use crater::{
    Backend, BooleanOperation, BooleanRequest, BooleanResult, Engine, Mat4, Mesh, MeshInstance,
    Vec3,
};

fn baked(mesh: &Mesh, transform: Mat4) -> Mesh {
    Mesh::new(
        mesh.vertices()
            .iter()
            .map(|&vertex| transform.transform_point3(Vec3::from(vertex)).to_array())
            .collect(),
        mesh.triangles().to_vec(),
    )
    .unwrap()
}

fn run(engine: &Engine, a: MeshInstance<'_>, b: MeshInstance<'_>, operation: BooleanOperation) -> BooleanResult {
    engine
        .boolean_instances(
            a,
            b,
            BooleanRequest {
                operation,
                backend: Backend::Cpu,
                ..BooleanRequest::default()
            },
        )
        .unwrap_or_else(|error| panic!("{operation:?}: {error}"))
}

fn assert_same(left: &BooleanResult, right: &BooleanResult, label: &str) {
    assert_eq!(left.mesh.vertices(), right.mesh.vertices(), "{label}: vertices");
    assert_eq!(left.mesh.triangles(), right.mesh.triangles(), "{label}: triangles");
    assert_eq!(
        left.diagnostics.output, right.diagnostics.output,
        "{label}: reports"
    );
}

/// The instanced Boolean at `offset` equals the Boolean of the baked world
/// meshes, and each call returns within the time and memory of an ordinary
/// call (the broad phase gathers only pairs whose world bounds overlap).
fn check(body: &Mesh, cutter: &Mesh, offset: f32, max_seconds: f64) {
    let world = Mat4::from_translation(Vec3::new(1.0, -0.7, 0.31) * offset);
    let engine = Engine::default();
    for pose in 0..2 {
        let shift = Vec3::new(0.55, 0.08, 0.02) + Vec3::new(1.1e-3, -2.0e-4, 4.0e-4) * pose as f32;
        let ta = world;
        let tb = world * Mat4::from_translation(shift);
        let (baked_a, baked_b) = (baked(body, ta), baked(cutter, tb));
        for operation in [
            BooleanOperation::Difference,
            BooleanOperation::Union,
            BooleanOperation::Intersection,
        ] {
            let label = format!(
                "{} x {} triangles, offset {offset:e}, pose {pose}, {operation:?}",
                body.triangle_count(),
                cutter.triangle_count()
            );
            let started = std::time::Instant::now();
            let instanced = run(
                &engine,
                MeshInstance::with_transform(body, ta),
                MeshInstance::with_transform(cutter, tb),
                operation,
            );
            let elapsed = started.elapsed().as_secs_f64();
            assert!(
                elapsed < max_seconds,
                "{label}: {elapsed:.2} s (more than {max_seconds} s)"
            );
            assert!(!instanced.diagnostics.approximate, "{label}");
            let reference = run(
                &Engine::default(),
                MeshInstance::new(&baked_a),
                MeshInstance::new(&baked_b),
                operation,
            );
            assert_same(&instanced, &reference, &label);
        }
    }
}

#[test]
fn far_offset_boolean_equals_the_baked_boolean() {
    let body = deformed_sphere(1.0, 96, 64).unwrap();
    let cutter = uv_sphere(0.82, 64, 40).unwrap();
    for offset in [1.0e3, 1.0e5, 1.0e6] {
        check(&body, &cutter, offset, 20.0);
    }
}

/// The review probe's case (Section 25): 196,608 + 30,720 triangles at an
/// offset of 1e5 ran out of memory (an abort on a 16 GiB allocation).
#[test]
fn far_offset_large_boolean_stays_bounded() {
    let body = deformed_sphere(1.0, 384, 256).unwrap();
    let cutter = uv_sphere(0.82, 160, 96).unwrap();
    check(&body, &cutter, 1.0e5, 60.0);
}

/// Run explicitly in release mode. This is the Giant fixed-cutter fixture
/// of the three-lane Boolean screen, translated together to the OOM pose.
#[test]
#[ignore = "multi-million-triangle far-offset regression"]
fn far_offset_giant_difference_matches_world_space() {
    let body = deformed_sphere(1.0, 1_152, 1_152).unwrap();
    let cutter = uv_sphere(0.82, 160, 96).unwrap();
    let world = Mat4::from_translation(Vec3::new(1.0, -0.7, 0.31) * 1.0e5);
    let cutter_world = world * Mat4::from_translation(Vec3::new(0.55, 0.08, 0.02));
    let operation = BooleanOperation::Difference;
    let a = MeshInstance::with_transform(&body, world);
    let b = MeshInstance::with_transform(&cutter, cutter_world);
    let instanced = run(&Engine::default(), a, b, operation);
    let reference = run(
        &Engine::default(),
        MeshInstance::new(&baked(&body, world)),
        MeshInstance::new(&baked(&cutter, cutter_world)),
        operation,
    );
    assert!(!instanced.diagnostics.approximate);
    assert!(!instanced.mesh.triangles().is_empty());
    assert_same(&instanced, &reference, "Giant far-offset difference");
    drop(reference);
    #[cfg(feature = "gpu-core")]
    {
        let gpu = crater::GpuEngine::new_blocking().expect("Giant GPU regression requires an adapter");
        let request = BooleanRequest { backend: Backend::Gpu, operation, ..Default::default() };
        let skipped_before = crater::GpuEngine::surface_pair_pass_refusals()[2];
        let host = gpu.boolean_instances_blocking(a, b, request).unwrap();
        assert_same(&host, &instanced, "Giant far-offset gpu-cpu");
        assert!(crater::GpuEngine::surface_pair_pass_refusals()[2] > skipped_before);
        drop(host);
        let preview = gpu.prepare_surface_preview_instances_blocking(a, b, request).unwrap();
        let drawn = gpu.readback_surface_preview_blocking(preview).unwrap();
        // The renderer can use different vertex slots. Compare every
        // oriented triangle in position bits without relying on those slots.
        let triangles = |mesh: &Mesh| {
            let mut result: Vec<_> = mesh.triangles().iter().map(|tri| {
                let p = tri.map(|v| mesh.vertices()[v as usize].map(f32::to_bits));
                p.min([p[1], p[2], p[0]]).min([p[2], p[0], p[1]])
            }).collect();
            result.sort_unstable();
            result
        };
        assert!(triangles(&drawn) == triangles(&instanced.mesh), "Giant far-offset gpu-only");
    }
}

/// Exercise both bounds of the raw count-then-emit path. A forced GPU
/// pass may count a dense set, but cannot allocate beyond the pair budget
/// or dispatch a count that could wrap to zero.
#[cfg(feature = "gpu-core")]
#[test]
fn forced_two_pass_respects_count_and_allocation_bounds() {
    let Ok(gpu) = crater::GpuEngine::builder()
        .gpu_surface_cpu_candidates(false)
        .gpu_surface_pair_speculative_emit(false)
        .build_blocking()
    else {
        eprintln!("no GPU adapter; skipped");
        return;
    };
    let tiny = Mat4::from_scale(Vec3::splat(1.0e-8));
    let small_body = baked(&deformed_sphere(1.0, 32, 24).unwrap(), tiny);
    let small_cutter = baked(&uv_sphere(0.82, 32, 24).unwrap(), tiny);
    let large_body = deformed_sphere(1.0, 384, 256).unwrap();
    let large_cutter = uv_sphere(0.82, 160, 96).unwrap();
    let far = Vec3::splat(1.0e5);
    for (a, b) in [
        (MeshInstance::new(&small_body), MeshInstance::translated(&small_cutter, Vec3::X * 0.55e-8)),
        (MeshInstance::translated(&large_body, far), MeshInstance::translated(&large_cutter, far + Vec3::X * 0.55)),
    ] {
        let operation = BooleanOperation::Difference;
        let reference = run(&Engine::default(), a, b, operation);
        let request = BooleanRequest { backend: Backend::Gpu, operation, ..Default::default() };
        let before = crater::GpuEngine::surface_pair_pass_refusals()[1];
        let host = gpu.boolean_instances_blocking(a, b, request).unwrap();
        assert!(crater::GpuEngine::surface_pair_pass_refusals()[1] > before);
        assert_same(&host, &reference, "forced two-pass CPU fallback");
    }
}

/// Both GPU lanes far from the origin: the GPU pair pass's absolute bounds
/// tolerance is too loose there, so the plan takes the CPU broad phase (the
/// world-space traversal) and every lane returns the cpu-only mesh bit for
/// bit, within the same time bound.
#[cfg(feature = "gpu-core")]
#[test]
fn far_offset_gpu_lanes_equal_the_cpu_lane() {
    let Ok(gpu) = crater::GpuEngine::new_blocking() else {
        eprintln!("no GPU adapter; skipped");
        return;
    };
    let body = deformed_sphere(1.0, 384, 256).unwrap();
    let cutter = uv_sphere(0.82, 160, 96).unwrap();
    let engine = Engine::default();
    for offset in [1.0e3_f32, 1.0e5] {
        let world = Mat4::from_translation(Vec3::new(1.0, -0.7, 0.31) * offset);
        let a = MeshInstance::with_transform(&body, world);
        let b = MeshInstance::with_transform(
            &cutter,
            world * Mat4::from_translation(Vec3::new(0.55, 0.08, 0.02)),
        );
        for operation in [BooleanOperation::Difference, BooleanOperation::Union] {
            let label = format!("offset {offset:e} {operation:?}");
            let cpu = run(&engine, a, b, operation);
            let request = BooleanRequest {
                operation,
                backend: Backend::Gpu,
                ..BooleanRequest::default()
            };
            let started = std::time::Instant::now();
            let host = gpu.boolean_instances_blocking(a, b, request).unwrap();
            assert!(started.elapsed().as_secs_f64() < 60.0, "{label}: gpu-cpu time");
            assert_same(&host, &cpu, &format!("{label} gpu-cpu"));
            let preview = gpu
                .prepare_surface_preview_instances_blocking(a, b, request)
                .unwrap();
            let baked = gpu.materialize_surface_preview_blocking(preview).unwrap();
            assert!(started.elapsed().as_secs_f64() < 60.0, "{label}: gpu-only time");
            assert_eq!(baked.mesh.vertices(), cpu.mesh.vertices(), "{label} gpu-only");
            assert_eq!(baked.mesh.triangles(), cpu.mesh.triangles(), "{label} gpu-only");
        }
    }
}
