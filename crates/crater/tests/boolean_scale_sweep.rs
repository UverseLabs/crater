//! The exact surface Boolean at every model scale, in all three lanes.
//!
//! The same moving-cutter Boolean is run with every coordinate scaled from a
//! millionth to a million. For a power of two the scaling is exact in f32, so
//! the result must be the unit-scale result with every coordinate scaled, bit
//! for bit, and the candidate envelope must hold exactly the same pairs. For
//! a power of ten the inputs round, so the result is compared by size.
//!
//! This guards the broad phase against absolute thresholds: an envelope
//! radius with a floor of one unit made a model authored in millimetres
//! gather nearly every pair of triangles (hundreds of megabytes, seconds per
//! call) while the results stayed correct (`EXACT_BOOLEAN_DESIGN.md`,
//! Section 23).

use std::sync::Mutex;

use crater::primitives::{deformed_sphere, uv_sphere};
use crater::{
    Backend, BooleanAlgorithm, BooleanOperation, BooleanRequest, Engine, GpuEngine, Mat4, Mesh,
    MeshAttributes, MeshInstance, Vec3,
};

/// The GPU pair pass's peak is one counter per process.
static SERIAL: Mutex<()> = Mutex::new(());

const POWERS_OF_TWO: [i32; 5] = [-20, -10, 0, 10, 20];
const POWERS_OF_TEN: [f32; 4] = [1.0e-6, 1.0e-3, 1.0e3, 1.0e6];
const POSES: usize = 9;

fn scaled(mesh: &Mesh, scale: f32) -> Mesh {
    let vertices = mesh
        .vertices()
        .iter()
        .map(|&vertex| (Vec3::from(vertex) * scale).to_array())
        .collect();
    Mesh::new(vertices, mesh.triangles().to_vec()).unwrap()
}

/// Body and cutter large enough for the candidate envelope (16,384 triangles
/// and more) and for the GPU lanes' CPU broad phase.
fn fixture() -> (Mesh, Mesh) {
    (
        deformed_sphere(1.0, 96, 64).unwrap(),
        uv_sphere(0.82, 64, 40).unwrap(),
    )
}

/// A translating cutter: the envelope is gathered about every fourth pose.
fn pose(index: usize, scale: f32) -> Vec3 {
    (Vec3::new(0.55, 0.08, 0.02) + Vec3::new(1.1e-3, -2.0e-4, 4.0e-4) * index as f32) * scale
}

fn request(backend: Backend) -> BooleanRequest {
    BooleanRequest {
        algorithm: BooleanAlgorithm::Surface,
        operation: BooleanOperation::Difference,
        backend,
        ..BooleanRequest::default()
    }
}

/// What one lane produced at one scale.
struct Sweep {
    meshes: Vec<Mesh>,
    /// `(plain pairs, envelope pairs)` after every call.
    pairs: Vec<(usize, usize)>,
}

/// The envelope may hold eight times the plain pairs, with a floor of a
/// quarter pair per input triangle (`candidate_envelope_pair_budget`).
fn assert_pairs_within_budget(pairs: &[(usize, usize)], triangles: usize, label: &str) {
    for &(plain, envelope) in pairs {
        assert!(
            envelope <= (8 * plain).max(triangles / 4).max(4_096),
            "{label}: envelope {envelope} pairs against {plain} plain pairs"
        );
        assert!(
            plain <= 4 * triangles,
            "{label}: {plain} candidate pairs for {triangles} triangles"
        );
    }
}

fn cpu_sweep(body: &Mesh, cutter: &Mesh, scale: f32) -> Sweep {
    let engine = Engine::default();
    let mut sweep = Sweep {
        meshes: Vec::new(),
        pairs: Vec::new(),
    };
    for index in 0..POSES {
        let result = engine
            .boolean_instances(
                MeshInstance::new(body),
                MeshInstance::translated(cutter, pose(index, scale)),
                request(Backend::Cpu),
            )
            .unwrap();
        assert!(!result.diagnostics.approximate);
        sweep.meshes.push(result.mesh);
        sweep
            .pairs
            .push(engine.exact_candidate_envelope_pairs().unwrap_or_default());
    }
    sweep
}

fn assert_same_mesh(left: &Mesh, right: &Mesh, label: &str) {
    assert_eq!(left.triangles(), right.triangles(), "{label}: triangles");
    assert!(
        left.vertices()
            .iter()
            .zip(right.vertices())
            .all(|(l, r)| l.map(f32::to_bits) == r.map(f32::to_bits))
            && left.vertices().len() == right.vertices().len(),
        "{label}: vertices"
    );
}

#[test]
fn cpu_boolean_is_the_scaled_unit_result_at_every_power_of_two() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let (body, cutter) = fixture();
    let triangles = body.triangle_count() + cutter.triangle_count();
    let unit = cpu_sweep(&body, &cutter, 1.0);
    assert_pairs_within_budget(&unit.pairs, triangles, "unit scale");
    // The envelope is in use: gathered, then filtered by the next poses.
    assert!(unit.pairs.iter().filter(|pairs| pairs.1 > 0).count() >= POSES - 2);
    for power in POWERS_OF_TWO {
        let scale = 2.0_f32.powi(power);
        let sweep = cpu_sweep(&scaled(&body, scale), &scaled(&cutter, scale), scale);
        let label = format!("scale 2^{power}");
        // Exactly the same candidates and envelopes as at unit scale.
        assert_eq!(sweep.pairs, unit.pairs, "{label}: candidate pairs");
        for (index, (mesh, unit_mesh)) in sweep.meshes.iter().zip(&unit.meshes).enumerate() {
            assert_same_mesh(
                mesh,
                &scaled(unit_mesh, scale),
                &format!("{label} pose {index}"),
            );
        }
    }
}

#[test]
fn cpu_boolean_keeps_its_candidates_at_every_power_of_ten() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let (body, cutter) = fixture();
    let triangles = body.triangle_count() + cutter.triangle_count();
    let unit = cpu_sweep(&body, &cutter, 1.0);
    for scale in POWERS_OF_TEN {
        let sweep = cpu_sweep(&scaled(&body, scale), &scaled(&cutter, scale), scale);
        let label = format!("scale {scale:e}");
        assert_pairs_within_budget(&sweep.pairs, triangles, &label);
        for (index, (pairs, unit_pairs)) in sweep.pairs.iter().zip(&unit.pairs).enumerate() {
            // The inputs round differently, so a few pairs may differ.
            for (count, unit_count) in [(pairs.0, unit_pairs.0), (pairs.1, unit_pairs.1)] {
                assert!(
                    count.abs_diff(unit_count) * 20 <= unit_count.max(200),
                    "{label} pose {index}: {count} pairs against {unit_count} at unit scale"
                );
            }
        }
        for (index, (mesh, unit_mesh)) in sweep.meshes.iter().zip(&unit.meshes).enumerate() {
            assert!(
                mesh.triangle_count().abs_diff(unit_mesh.triangle_count()) * 50
                    <= unit_mesh.triangle_count(),
                "{label} pose {index}: {} triangles against {} at unit scale",
                mesh.triangle_count(),
                unit_mesh.triangle_count()
            );
        }
    }
}

#[test]
fn cpu_boolean_far_from_the_origin_keeps_no_useless_envelope() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let (body, cutter) = fixture();
    let triangles = body.triangle_count() + cutter.triangle_count();
    // Both operands 6,000 units from the origin: the rounding slack of the
    // f32 placement is wider than the envelope radius, so an envelope could
    // never be reused. The call takes the plain traversal and keeps none.
    let far = Vec3::new(3_000.0, -2_000.0, 5_000.0);
    let engine = Engine::default();
    let near = Engine::default();
    for index in 0..POSES {
        let result = engine
            .boolean_instances(
                MeshInstance::translated(&body, far),
                MeshInstance::translated(&cutter, far + pose(index, 1.0)),
                request(Backend::Cpu),
            )
            .unwrap();
        assert!(!result.diagnostics.approximate);
        let (plain, envelope) = engine.exact_candidate_envelope_pairs().unwrap_or_default();
        assert_eq!(
            envelope, 0,
            "pose {index}: an envelope that cannot be reused"
        );
        assert!(
            plain <= 16 * triangles,
            "pose {index}: {plain} candidate pairs"
        );
        // The placement rounds the cutter's pose, so compare by size only.
        let reference = near
            .boolean_instances(
                MeshInstance::new(&body),
                MeshInstance::translated(&cutter, pose(index, 1.0)),
                request(Backend::Cpu),
            )
            .unwrap();
        assert!(
            result
                .mesh
                .triangle_count()
                .abs_diff(reference.mesh.triangle_count())
                * 20
                <= reference.mesh.triangle_count()
        );
    }
}

/// One GPU engine's host result and materialized resident result for every
/// pose, compared with the CPU lane's meshes bit for bit.
fn assert_gpu_lanes_equal_cpu(
    engine: &GpuEngine,
    body: &Mesh,
    cutter: &Mesh,
    scale: f32,
    cpu: &Sweep,
    label: &str,
) {
    for index in 0..POSES {
        let a = MeshInstance::new(body);
        let b = MeshInstance::translated(cutter, pose(index, scale));
        let host = engine
            .boolean_instances_blocking(a, b, request(Backend::Gpu))
            .unwrap();
        assert!(!host.diagnostics.approximate);
        assert_same_mesh(
            &host.mesh,
            &cpu.meshes[index],
            &format!("{label} gpu-cpu pose {index}"),
        );
        let preview = engine
            .prepare_surface_preview_instances_blocking(a, b, request(Backend::Gpu))
            .unwrap();
        let baked = engine
            .materialize_surface_preview_blocking(preview)
            .unwrap();
        assert_same_mesh(
            &baked.mesh,
            &cpu.meshes[index],
            &format!("{label} gpu-only pose {index}"),
        );
    }
}

#[test]
fn gpu_lanes_equal_the_cpu_lane_at_every_scale() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let (body, cutter) = fixture();
    let triangles = body.triangle_count() + cutter.triangle_count();
    let scales = POWERS_OF_TWO
        .iter()
        .map(|&power| 2.0_f32.powi(power))
        .chain(POWERS_OF_TEN);
    for scale in scales {
        let label = format!("scale {scale:e}");
        let (body, cutter) = (scaled(&body, scale), scaled(&cutter, scale));
        let cpu = cpu_sweep(&body, &cutter, scale);
        // The default: the CPU broad phase with its candidate envelope.
        let Ok(engine) = GpuEngine::new_blocking() else {
            eprintln!("skipping the GPU lanes of the scale sweep: no adapter");
            return;
        };
        assert_gpu_lanes_equal_cpu(&engine, &body, &cutter, scale, &cpu, &label);
        let pairs = engine.exact_candidate_envelope_pairs().unwrap_or_default();
        assert_pairs_within_budget(&[pairs], triangles, &label);
        // The GPU pair pass, asked for explicitly. Its bounds tolerance is
        // absolute: where it exceeds 1/1024 of the scene (here 2^-20 and
        // 1e-6) the default skips the pass, but the explicit switch runs it,
        // and the pass reports nearly every pair of triangles. An exact plan
        // then takes the CPU broad phase, before the pass's buffers grow past
        // 16 pairs per input triangle.
        let forced = GpuEngine::builder()
            .gpu_surface_cpu_candidates(false)
            .build_blocking()
            .unwrap();
        GpuEngine::reset_surface_pair_pass_peak();
        assert_gpu_lanes_equal_cpu(
            &forced,
            &body,
            &cutter,
            scale,
            &cpu,
            &format!("{label} GPU pass"),
        );
        let peak = GpuEngine::surface_pair_pass_peak_pairs() as usize;
        assert!(
            peak <= (16 * triangles).max(65_536),
            "{label}: the GPU pair pass allocated {peak} pairs for {triangles} triangles"
        );
        let [_, over_budget, too_loose] = GpuEngine::surface_pair_pass_refusals();
        assert_eq!(too_loose, 0, "{label}: the explicit switch keeps the pass");
        let loose = scale < 1.0e-4;
        assert_eq!(
            over_budget > 0,
            loose,
            "{label}: {over_budget} passes over their budget"
        );
        // The default engine (above) does not try a pass that loose.
        GpuEngine::reset_surface_pair_pass_peak();
        let a = MeshInstance::new(&body);
        let b = MeshInstance::translated(&cutter, pose(0, scale));
        let result = engine
            .boolean_instances_blocking(a, b, request(Backend::Gpu))
            .unwrap();
        assert_same_mesh(&result.mesh, &cpu.meshes[0], &format!("{label} default"));
        let [_, over_budget, _] = GpuEngine::surface_pair_pass_refusals();
        assert_eq!(
            over_budget, 0,
            "{label}: the default does not try a loose pass"
        );
    }
}

/// The fixture with a normal per vertex: the GPU lanes then take the
/// vertex-channel path (the GPU pair pass and the CPU plan, no GPU preview).
fn with_normals(mesh: &Mesh) -> Mesh {
    let normals = mesh
        .vertices()
        .iter()
        .map(|&vertex| Vec3::from(vertex).normalize_or_zero().to_array())
        .collect();
    Mesh::new_with_attributes(
        mesh.vertices().to_vec(),
        mesh.triangles().to_vec(),
        MeshAttributes {
            normals: Some(normals),
            ..MeshAttributes::default()
        },
        None,
    )
    .unwrap()
}

#[test]
fn vertex_channel_gpu_lanes_equal_the_cpu_lane_at_every_scale() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let (body, cutter) = (
        deformed_sphere(1.0, 48, 24).unwrap(),
        uv_sphere(0.82, 40, 20).unwrap(),
    );
    let triangles = body.triangle_count() + cutter.triangle_count();
    let cpu = Engine::default();
    let Ok(engine) = GpuEngine::new_blocking() else {
        eprintln!("skipping the vertex-channel GPU lanes: no adapter");
        return;
    };
    // Under `BOOLCOMPUTE_SURFACE_CPU_CANDIDATES=0` (the gpu-pass gate) every
    // engine runs the GPU pass: there is no default lane to check, only the
    // explicit switch below.
    let default_lane = !std::env::var("BOOLCOMPUTE_SURFACE_CPU_CANDIDATES")
        .is_ok_and(|value| matches!(value.as_str(), "0" | "false" | "off"));
    for scale in [2.0_f32.powi(-20), 1.0e-6, 1.0e-3, 1.0, 1.0e3] {
        let label = format!("vertex channels, scale {scale:e}");
        let (body, cutter) = (
            with_normals(&scaled(&body, scale)),
            with_normals(&scaled(&cutter, scale)),
        );
        GpuEngine::reset_surface_pair_pass_peak();
        if default_lane {
            for index in 0..4 {
                let a = MeshInstance::new(&body);
                let b = MeshInstance::translated(&cutter, pose(index, scale));
                let reference = cpu.boolean_instances(a, b, request(Backend::Cpu)).unwrap();
                let host = engine
                    .boolean_instances_blocking(a, b, request(Backend::Gpu))
                    .unwrap();
                assert_same_mesh(
                    &host.mesh,
                    &reference.mesh,
                    &format!("{label} gpu-cpu pose {index}"),
                );
                assert_eq!(
                    host.mesh.attributes(),
                    reference.mesh.attributes(),
                    "{label} pose {index}"
                );
                let preview = engine
                    .prepare_surface_preview_instances_blocking(a, b, request(Backend::Gpu))
                    .unwrap();
                let baked = engine
                    .materialize_surface_preview_blocking(preview)
                    .unwrap();
                assert_same_mesh(
                    &baked.mesh,
                    &reference.mesh,
                    &format!("{label} gpu-only pose {index}"),
                );
                // The reports too, the exact volume included, bit for bit.
                for (lane, report) in [
                    ("gpu-cpu", &host.diagnostics.output),
                    ("gpu-only", &baked.diagnostics.output),
                ] {
                    assert_eq!(
                        report,
                        &reference.diagnostics.output,
                        "{label} {lane} pose {index}"
                    );
                    assert_eq!(
                        report.signed_volume.to_bits(),
                        reference.diagnostics.output.signed_volume.to_bits(),
                        "{label} {lane} pose {index}"
                    );
                }
            }
            // The lane takes the CPU lane's candidates: no GPU pair pass at all.
            assert_eq!(GpuEngine::surface_pair_pass_peak_pairs(), 0, "{label}");
        }
        // Asked for explicitly, the GPU pass runs (an A/B switch: its
        // candidates may order the output differently), and where its
        // absolute tolerance swallows the model it gives way to the CPU
        // lane's candidates before its buffers grow past its budget.
        if scale < 1.0e-4 {
            let forced = GpuEngine::builder()
                .gpu_surface_cpu_candidates(false)
                .build_blocking()
                .unwrap();
            for index in 0..2 {
                let a = MeshInstance::new(&body);
                let b = MeshInstance::translated(&cutter, pose(index, scale));
                let reference = cpu.boolean_instances(a, b, request(Backend::Cpu)).unwrap();
                let host = forced
                    .boolean_instances_blocking(a, b, request(Backend::Gpu))
                    .unwrap();
                // Over its budget the pass took the CPU lane's candidates.
                assert_same_mesh(
                    &host.mesh,
                    &reference.mesh,
                    &format!("{label} GPU pass pose {index}"),
                );
            }
            let peak = GpuEngine::surface_pair_pass_peak_pairs() as usize;
            assert!(
                peak <= (16 * triangles).max(65_536),
                "{label}: the GPU pair pass allocated {peak} pairs for {triangles} triangles"
            );
            assert!(
                GpuEngine::surface_pair_pass_refusals()[1] > 0,
                "{label}: no pass over its budget"
            );
        }
    }
}

/// The vertex-channel (legacy) Surface plan has no absolute tolerance: at
/// every power of two its result is the unit-scale result with every
/// position scaled and the same channels, bit for bit (its output order
/// follows its candidate pairs, so those are the same too).
#[test]
fn vertex_channel_cpu_boolean_is_the_scaled_unit_result_at_every_power_of_two() {
    let (body, cutter) = (
        deformed_sphere(1.0, 48, 24).unwrap(),
        uv_sphere(0.82, 40, 20).unwrap(),
    );
    let sweep = |scale: f32| {
        let engine = Engine::default();
        // The unit-scale normals at every scale: normalizing a scaled
        // position below about 2^-60 would round differently.
        let scaled_with_unit_normals = |mesh: &Mesh| {
            let unit = with_normals(mesh);
            Mesh::new_with_attributes(
                scaled(mesh, scale).vertices().to_vec(),
                mesh.triangles().to_vec(),
                unit.attributes().clone(),
                None,
            )
            .unwrap()
        };
        let (body, cutter) = (
            scaled_with_unit_normals(&body),
            scaled_with_unit_normals(&cutter),
        );
        (0..4)
            .flat_map(|index| {
                [
                    BooleanOperation::Difference,
                    BooleanOperation::Union,
                    BooleanOperation::Intersection,
                ]
                .map(|operation| {
                    let result = engine
                        .boolean_instances(
                            MeshInstance::new(&body),
                            MeshInstance::translated(&cutter, pose(index, scale)),
                            BooleanRequest {
                                operation,
                                ..request(Backend::Cpu)
                            },
                        )
                        .unwrap();
                    assert!(!result.diagnostics.approximate);
                    result.mesh
                })
            })
            .collect::<Vec<_>>()
    };
    let unit = sweep(1.0);
    let powers = std::env::var("CRATER_TEST_SCALE_POWERS")
        .map(|value| value.split(',').map(|power| power.trim().parse().unwrap()).collect())
        .unwrap_or_else(|_| vec![-60, -40, -20, -10, 10, 20, 40]);
    for power in powers {
        let scale = 2.0_f32.powi(power);
        for (index, (mesh, unit_mesh)) in sweep(scale).iter().zip(&unit).enumerate() {
            let label = format!("vertex channels, scale 2^{power}, call {index}");
            assert_same_mesh(mesh, &scaled(unit_mesh, scale), &label);
            assert_eq!(mesh.attributes(), unit_mesh.attributes(), "{label}");
        }
    }
}

/// A closed box from `min` to `max` whose top and bottom faces are
/// `cells` x `cells` grids (the sides are strips along the grid's rim).
fn append_grid_box(
    cells: u32,
    min: Vec3,
    max: Vec3,
    vertices: &mut Vec<[f32; 3]>,
    triangles: &mut Vec<[u32; 3]>,
) {
    let side = cells + 1;
    let base = vertices.len() as u32;
    for z in [min.z, max.z] {
        for j in 0..side {
            for i in 0..side {
                let (u, v) = (i as f32 / cells as f32, j as f32 / cells as f32);
                vertices.push([min.x + (max.x - min.x) * u, min.y + (max.y - min.y) * v, z]);
            }
        }
    }
    let at = |layer: u32, i: u32, j: u32| base + layer * side * side + j * side + i;
    for j in 0..cells {
        for i in 0..cells {
            let (p, q, r, s) = (
                at(1, i, j),
                at(1, i + 1, j),
                at(1, i + 1, j + 1),
                at(1, i, j + 1),
            );
            triangles.push([p, q, r]);
            triangles.push([p, r, s]);
            let (p, q, r, s) = (
                at(0, i, j),
                at(0, i + 1, j),
                at(0, i + 1, j + 1),
                at(0, i, j + 1),
            );
            triangles.push([p, r, q]);
            triangles.push([p, s, r]);
        }
    }
    // The rim, counter-clockwise seen from above.
    let mut rim = Vec::new();
    rim.extend((0..cells).map(|i| (i, 0)));
    rim.extend((0..cells).map(|j| (cells, j)));
    rim.extend((0..cells).map(|i| (cells - i, cells)));
    rim.extend((0..cells).map(|j| (0, cells - j)));
    for k in 0..rim.len() {
        let ((i0, j0), (i1, j1)) = (rim[k], rim[(k + 1) % rim.len()]);
        let (b0, b1, t0, t1) = (at(0, i0, j0), at(0, i1, j1), at(1, i0, j0), at(1, i1, j1));
        triangles.push([b0, b1, t1]);
        triangles.push([b0, t1, t0]);
    }
}

#[test]
fn gpu_wide_pass_over_its_budget_reruns_as_the_plain_pass() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    // Forty thin slabs stacked within one envelope radius (1/500 of the
    // scene) and a cutter that cuts into the top slab: the plain pass sees
    // the top slab, the wide pass of a slowly moving cutter all forty, far
    // more than eight times the plain pass's pairs.
    let (mut vertices, mut triangles) = (Vec::new(), Vec::new());
    for layer in 0..40 {
        let z = layer as f32 * 4.0e-5;
        append_grid_box(
            16,
            Vec3::new(0.0, 0.0, z),
            Vec3::new(1.0, 1.0, z + 2.0e-5),
            &mut vertices,
            &mut triangles,
        );
    }
    let body = Mesh::new(vertices, triangles).unwrap();
    let (mut vertices, mut triangles) = (Vec::new(), Vec::new());
    let top = 39.0 * 4.0e-5 + 1.0e-5;
    append_grid_box(
        16,
        Vec3::new(0.3, 0.3, top),
        Vec3::new(0.7, 0.7, top + 0.1),
        &mut vertices,
        &mut triangles,
    );
    let cutter = Mesh::new(vertices, triangles).unwrap();
    let Ok(engine) = GpuEngine::builder()
        .gpu_surface_cpu_candidates(false)
        .build_blocking()
    else {
        eprintln!("skipping the GPU wide pass: no adapter");
        return;
    };
    let cpu = Engine::default();
    GpuEngine::reset_surface_pair_pass_peak();
    for step in 0..8 {
        let a = MeshInstance::new(&body);
        let b = MeshInstance::translated(&cutter, Vec3::new(1.0e-5 * step as f32, 0.0, 0.0));
        let reference = cpu.boolean_instances(a, b, request(Backend::Cpu)).unwrap();
        assert!(!reference.diagnostics.approximate);
        let host = engine
            .boolean_instances_blocking(a, b, request(Backend::Gpu))
            .unwrap();
        assert_same_mesh(&host.mesh, &reference.mesh, &format!("step {step}"));
    }
    let [wide, over_budget, too_loose] = GpuEngine::surface_pair_pass_refusals();
    assert!(wide > 0, "the wide pass never went over its budget");
    assert_eq!((over_budget, too_loose), (0, 0));
    let triangles = body.triangle_count() + cutter.triangle_count();
    let peak = GpuEngine::surface_pair_pass_peak_pairs() as usize;
    assert!(
        peak <= triangles,
        "the GPU pair pass allocated {peak} pairs for {triangles} triangles"
    );
}

#[test]
fn gpu_lanes_equal_the_cpu_lane_far_from_the_origin() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let (body, cutter) = fixture();
    let far = Vec3::new(3_000.0, -2_000.0, 5_000.0);
    let cpu = Engine::default();
    for cpu_candidates in [true, false] {
        let Ok(engine) = GpuEngine::builder()
            .gpu_surface_cpu_candidates(cpu_candidates)
            .build_blocking()
        else {
            return;
        };
        for index in 0..4 {
            let a = MeshInstance {
                mesh: &body,
                transform: Mat4::from_translation(far),
            };
            let b = MeshInstance::translated(&cutter, far + pose(index, 1.0));
            let reference = cpu.boolean_instances(a, b, request(Backend::Cpu)).unwrap();
            let host = engine
                .boolean_instances_blocking(a, b, request(Backend::Gpu))
                .unwrap();
            assert_same_mesh(&host.mesh, &reference.mesh, &format!("far pose {index}"));
        }
    }
}
