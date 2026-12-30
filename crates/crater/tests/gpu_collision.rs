#![cfg(feature = "gpu-core")]

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::{
    CollisionOptions, CoplanarContactPolicy, Mat4, Mesh, MeshCollider, Quat, Vec3, primitives,
};

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

fn shifted(mesh: &Mesh, offset: [f32; 3]) -> Mesh {
    Mesh::new(
        mesh.vertices()
            .iter()
            .map(|&[x, y, z]| [x + offset[0], y + offset[1], z + offset[2]])
            .collect(),
        mesh.triangles().to_vec(),
    )
    .unwrap()
}

#[test]
fn gpu_collision_pairs_equal_cpu() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let sphere = primitives::deformed_sphere(1.0, 120, 80).unwrap();
    let cube = primitives::cube(1.0).unwrap();
    let cases = [
        ("spheres", sphere.clone(), shifted(&sphere, [0.9, 0.2, 0.1])),
        // Face-to-face contact: coplanar touching and overlapping triangles.
        ("cubes", cube.clone(), shifted(&cube, [1.0, 0.25, 0.0])),
        ("apart", sphere.clone(), shifted(&sphere, [3.0, 0.0, 0.0])),
        // Coincident surfaces: far more candidates than the initial capacity
        // and readback window (regrowth and overflow readback).
        ("coincident", sphere.clone(), sphere.clone()),
    ];
    let moved = Mat4::from_scale_rotation_translation(
        Vec3::splat(1.1),
        Quat::from_rotation_y(0.3),
        Vec3::new(0.2, -0.1, 0.05),
    );
    for (name, a_mesh, b_mesh) in &cases {
        let a = MeshCollider::new(a_mesh);
        let b = MeshCollider::new(b_mesh);
        let mut prepared = device.prepare_collision(&a, &b).unwrap();
        for coplanar in [
            CoplanarContactPolicy::Ignore,
            CoplanarContactPolicy::OverlappingArea,
            CoplanarContactPolicy::AnyIntersection,
        ] {
            for (absolute_tolerance, transform) in [(0.0, Mat4::IDENTITY), (1.0e-3, moved)] {
                let options = CollisionOptions {
                    coplanar,
                    absolute_tolerance,
                    ..Default::default()
                };
                let a_instance = a.identity();
                let b_instance = b.instance(transform).unwrap();
                let cpu = a_instance.colliding_pairs(b_instance, options);
                let gpu =
                    pollster::block_on(prepared.colliding_pairs(a_instance, b_instance, options))
                        .unwrap();
                assert_eq!(
                    gpu, cpu,
                    "{name} {coplanar:?} tolerance {absolute_tolerance}"
                );
            }
        }
    }
}

/// The GPU's one-sided contact certificate (certified pairs skip the CPU's
/// exact test) must never change the result: far from the origin, at small
/// and large scale, rotated, and with grazing and vertex-touching contacts.
#[test]
fn gpu_collision_certificate_keeps_cpu_pairs() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let sphere = primitives::deformed_sphere(1.0, 96, 64).unwrap();
    let cube = primitives::cube(1.0).unwrap();
    let cases = [
        ("spheres", sphere.clone(), shifted(&sphere, [0.9, 0.2, 0.1])),
        // Far from the origin: f32 transform error dominates.
        (
            "far",
            shifted(&sphere, [1000.0, -500.0, 250.0]),
            shifted(&sphere, [1000.9, -499.8, 250.1]),
        ),
        // Grazing: the spheres barely touch.
        ("grazing", sphere.clone(), shifted(&sphere, [1.999, 0.0, 0.0])),
        // A rotated cube's corner and edges poke a face.
        ("cubes", cube.clone(), shifted(&cube, [1.0, 0.25, 0.0])),
    ];
    let mut certified_total = 0;
    for (name, a_mesh, b_mesh) in &cases {
        let a = MeshCollider::new(a_mesh);
        let b = MeshCollider::new(b_mesh);
        let mut prepared = device.prepare_collision(&a, &b).unwrap();
        for (step, scale) in [1.0e-3_f32, 1.0, 1.0e3].into_iter().enumerate() {
            for turn in 0..3 {
                let angle = 0.37 * turn as f32 + 0.11 * step as f32;
                let rotation = Quat::from_rotation_z(angle) * Quat::from_rotation_x(0.5 * angle);
                let a_transform = Mat4::from_scale_rotation_translation(
                    Vec3::splat(scale),
                    rotation,
                    Vec3::new(3.0, -2.0, 1.0) * scale,
                );
                // B moves with A, plus a small extra turn on the cube case.
                let extra = if *name == "cubes" {
                    Mat4::from_rotation_y(0.05 * turn as f32)
                } else {
                    Mat4::IDENTITY
                };
                let a_instance = a.instance(a_transform).unwrap();
                let b_instance = b.instance(a_transform * extra).unwrap();
                let options = CollisionOptions::default();
                let cpu = a_instance.colliding_pairs(b_instance, options);
                let gpu =
                    pollster::block_on(prepared.colliding_pairs(a_instance, b_instance, options))
                        .unwrap();
                assert_eq!(gpu, cpu, "{name} scale {scale} turn {turn}");
                let (_, certified) = pollster::block_on(
                    prepared
                        .submit(a_instance, b_instance, options)
                        .unwrap()
                        .candidate_census(),
                )
                .unwrap();
                assert!(certified <= cpu.len(), "{name}");
                certified_total += certified;
            }
        }
    }
    assert!(certified_total > 0, "the certificate never fired");
}

fn permute(p: [f32; 3], axis: usize, sign: f32) -> [f32; 3] {
    let q = [p[0], p[1], p[2] * sign];
    match axis {
        0 => q,
        1 => [q[2], q[0], q[1]],
        _ => [q[1], q[2], q[0]],
    }
}

fn single_triangle(triangle: [[f32; 3]; 3], axis: usize, sign: f32) -> Mesh {
    Mesh::new(
        triangle.iter().map(|&p| permute(p, axis, sign)).collect(),
        vec![[0, 1, 2]],
    )
    .unwrap()
}

/// Runs A (a tilted triangle whose lowest vertex sits `eps` above B's
/// plane) against B for every axis permutation and side, and returns the
/// mismatches and the certified count.
fn far_world_runs(
    device: &GpuMeshDevice,
    a_transform: Mat4,
    b_transform: Mat4,
    b_offset: [f32; 3],
    eps_values: &[f32],
    label: &str,
) -> (Vec<String>, usize) {
    let b_triangle = [[-0.01, -0.01, 0.0], [0.01, -0.01, 0.0], [0.0, 0.01, 0.0]];
    let mut mismatches = Vec::new();
    let mut certified_total = 0;
    for axis in 0..3 {
        for sign in [1.0_f32, -1.0] {
            // B's local frame is offset by `b_offset` (after the permutation).
            let b_mesh = shifted(
                &single_triangle(b_triangle, axis, sign),
                b_offset.map(|component| -component),
            );
            for &eps in eps_values {
                let a_triangle = [[0.0, 0.0, eps], [0.005, 0.0, 0.005], [0.0, 0.005, 0.005]];
                let a_mesh = single_triangle(a_triangle, axis, sign);
                let a = MeshCollider::new(&a_mesh);
                let b = MeshCollider::new(&b_mesh);
                let mut prepared = device.prepare_collision(&a, &b).unwrap();
                let ai = a.instance(a_transform).unwrap();
                let bi = b.instance(b_transform).unwrap();
                let options = CollisionOptions::default();
                let cpu = ai.colliding_pairs(bi, options);
                let gpu = pollster::block_on(prepared.colliding_pairs(ai, bi, options)).unwrap();
                let (_, certified) = pollster::block_on(
                    prepared.submit(ai, bi, options).unwrap().candidate_census(),
                )
                .unwrap();
                certified_total += certified;
                if gpu != cpu || certified > cpu.len() {
                    mismatches.push(format!(
                        "{label} axis {axis} sign {sign} eps {eps}: cpu {} gpu {} certified {certified}",
                        cpu.len(),
                        gpu.len()
                    ));
                }
            }
        }
    }
    (mismatches, certified_total)
}

/// Exactness review probe (2026-11-08): both instances share one similarity
/// transform with a large world translation, so the CPU decides in the
/// exact identity frame; the GPU must never certify a pair the CPU rejects.
#[test]
fn gpu_collision_certificate_far_world_identity() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let eps_values = [
        1.0e-8_f32, 3.0e-8, 1.0e-7, 2.0e-7, 3.0e-7, 5.0e-7, 7.0e-7, 9.0e-7, 1.5e-6, 3.0e-6,
    ];
    let mut mismatches = Vec::new();
    for (scale, t) in [(1.0e-3_f32, 5.0e6_f32), (1.0e-3, 1.0e6), (1.0, 1.0e9)] {
        let transform = Mat4::from_scale_rotation_translation(
            Vec3::splat(scale),
            Quat::from_rotation_z(0.3) * Quat::from_rotation_x(0.2),
            Vec3::new(t, 0.84 * t, 0.6 * t),
        );
        let label = format!("scale {scale} t {t}");
        let (found, _) =
            far_world_runs(&device, transform, transform, [0.0; 3], &eps_values, &label);
        mismatches.extend(found);
    }
    assert!(mismatches.is_empty(), "{mismatches:#?}");
}

/// Sweep over scale, world translation and vertex height (both signs, so
/// crossings are certified too) with equal transforms, a B frame offset by
/// a local translation (the CPU's f64 map then carries cancellation error),
/// and a slightly turned B frame: the GPU pair set must equal the CPU's.
#[test]
fn gpu_collision_certificate_far_world_sweep() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let eps_values = [
        -1.0e-4_f32, -3.0e-6, -1.0e-7, -1.0e-8, 0.0, 1.0e-8, 1.0e-7, 5.0e-7, 9.0e-7, 3.0e-6,
        1.0e-4,
    ];
    let mut mismatches = Vec::new();
    let mut certified_total = 0;
    for (scale, t) in [
        (1.0e-3_f32, 5.0e6_f32),
        (1.0e-3, 1.0e6),
        (1.0, 1.0e9),
        (1.0, 1.0e6),
        (1.0e3, 1.0e7),
        (1.0, 0.0),
    ] {
        let a_transform = Mat4::from_scale_rotation_translation(
            Vec3::splat(scale),
            Quat::from_rotation_z(0.3) * Quat::from_rotation_x(0.2),
            Vec3::new(t, 0.84 * t, 0.6 * t),
        );
        let offset = [0.37_f32, -0.21, 0.13];
        let variants = [
            ("equal", a_transform, [0.0; 3]),
            ("offset", a_transform * Mat4::from_translation(Vec3::from(offset)), offset),
            ("turned", a_transform * Mat4::from_rotation_z(1.0e-3), [0.0; 3]),
        ];
        for (variant, b_transform, b_offset) in variants {
            let label = format!("{variant} scale {scale} t {t}");
            let (found, certified) =
                far_world_runs(&device, a_transform, b_transform, b_offset, &eps_values, &label);
            mismatches.extend(found);
            certified_total += certified;
        }
    }
    assert!(mismatches.is_empty(), "{mismatches:#?}");
    assert!(certified_total > 0, "the certificate never fired");
}
