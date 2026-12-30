#![cfg(feature = "gpu-core")]
//! GPU colliding pairs with large local coordinates (UTM-style data). The
//! GPU maps A into B's frame in f32, so its evaluation and projection errors
//! scale with the coordinate magnitudes, not with the mesh extent; the
//! kernel bounds them (`gpu_collision.wgsl`, `separation_margin`). These
//! tests compare the GPU pair list with the CPU's, which must be identical
//! (set and order), across local-coordinate magnitudes 1e0..1e7, world
//! translations, uniform scales and rotations.
//!
//! `review_far_local_coordinates` is the wave-10 review probe
//! (C:/BoolComputeTrueformRunners/scratch-w10review-collision), unchanged
//! except for this header: before the fix, "far1e6 b-far depth 0.03" lost
//! 1-2 real contacts per seed.

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::{CollisionOptions, Mat4, Mesh, MeshCollider, Quat};
use glam::{DMat4, DQuat, DVec3};

fn seeds() -> u64 {
    std::env::var("REVIEW_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(4)
}

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

fn to_local(transform: Mat4, world: DVec3) -> [f32; 3] {
    let m = transform.as_dmat4().inverse();
    let p = m.transform_point3(world);
    [p.x as f32, p.y as f32, p.z as f32]
}

/// N small triangles dipping one vertex to height `d` (world z) through a
/// big B triangle in the z = 0 plane of world space.
fn build_case(
    a_transform: Mat4,
    b_transform: Mat4,
    count: usize,
    depth: f64,
    seed: u64,
) -> (Mesh, Mesh) {
    let mut rng = Lcg(seed);
    let b_world = [
        DVec3::new(-40.0, -40.0, 0.0),
        DVec3::new(40.0, -40.0, 0.0),
        DVec3::new(0.0, 40.0, 0.0),
    ];
    let b_mesh = Mesh::new(
        b_world.iter().map(|&w| to_local(b_transform, w)).collect(),
        vec![[0, 1, 2]],
    )
    .unwrap();
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for index in 0..count {
        let x = -10.0 + 20.0 * rng.next();
        let y = -10.0 + 20.0 * rng.next();
        let d = depth * (2.0 * rng.next() - 1.0);
        let size = 0.6 + rng.next();
        let world = [
            DVec3::new(x, y, d),
            DVec3::new(x + size, y + 0.1 * size, 0.5 * size),
            DVec3::new(x - 0.2 * size, y + size, 0.5 * size),
        ];
        for w in world {
            vertices.push(to_local(a_transform, w));
        }
        let base = 3 * index as u32;
        triangles.push([base, base + 1, base + 2]);
    }
    (Mesh::new(vertices, triangles).unwrap(), b_mesh)
}

fn run(
    device: &GpuMeshDevice,
    label: &str,
    a_transform: Mat4,
    b_transform: Mat4,
    depth: f64,
    seeds: std::ops::Range<u64>,
) -> Vec<String> {
    let mut failures = Vec::new();
    let mut cpu_total = 0;
    let mut certified_total = 0;
    for seed in seeds {
        let (a_mesh, b_mesh) = build_case(a_transform, b_transform, 4000, depth, seed);
        let a = MeshCollider::new(&a_mesh);
        let b = MeshCollider::new(&b_mesh);
        let ai = a.instance(a_transform).unwrap();
        let bi = b.instance(b_transform).unwrap();
        let options = CollisionOptions::default();
        let mut prepared = device.prepare_collision(&a, &b).unwrap();
        let cpu = ai.colliding_pairs(bi, options);
        let gpu = match pollster::block_on(prepared.colliding_pairs(ai, bi, options)) {
            Ok(gpu) => gpu,
            Err(error) => {
                failures.push(format!("{label} seed {seed}: GPU error {error}"));
                continue;
            }
        };
        let (_, certified) =
            pollster::block_on(prepared.submit(ai, bi, options).unwrap().candidate_census())
                .unwrap();
        cpu_total += cpu.len();
        certified_total += certified;
        if gpu != cpu {
            let missing = cpu.iter().filter(|p| !gpu.contains(p)).count();
            let extra = gpu.iter().filter(|p| !cpu.contains(p)).count();
            failures.push(format!(
                "{label} seed {seed}: cpu {} gpu {} missing {missing} extra {extra} certified {certified}",
                cpu.len(),
                gpu.len()
            ));
        }
    }
    eprintln!("{label}: cpu pairs {cpu_total}, certified {certified_total}, failures {}", failures.len());
    failures
}

#[test]
fn review_far_local_coordinates() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let rotation = Quat::from_rotation_z(0.7) * Quat::from_rotation_x(0.45) * Quat::from_rotation_y(-0.3);
    let mut failures = Vec::new();
    for (name, local_origin) in [
        ("near", DVec3::new(0.0, 0.0, 0.0)),
        ("far1e5", DVec3::new(7.3e4, -4.1e4, 2.9e4)),
        ("far1e6", DVec3::new(7.3e5, -4.1e5, 2.9e5)),
    ] {
        // A's mesh lives around `local_origin`; its transform brings it back
        // near the world origin with a rotation.
        let t = -(rotation.as_dquat() * local_origin);
        let a_transform = Mat4::from_rotation_translation(rotation, t.as_vec3());
        for (variant, b_transform) in [
            ("b-identity", Mat4::IDENTITY),
            ("b-turned", Mat4::from_rotation_z(1.0e-3)),
        ] {
            for depth in [0.3, 0.03] {
                let label = format!("{name} {variant} depth {depth}");
                failures.extend(run(&device, &label, a_transform, b_transform, depth, 0..seeds()));
            }
        }
        // B far in local coordinates, A at identity.
        let b_transform = Mat4::from_rotation_translation(rotation, t.as_vec3());
        for depth in [0.3, 0.03] {
            let label = format!("{name} b-far depth {depth}");
            failures.extend(run(&device, &label, Mat4::IDENTITY, b_transform, depth, 0..seeds()));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// A random unit quaternion (any axis, any angle).
fn rotation(rng: &mut Lcg) -> DQuat {
    let axis = DVec3::new(rng.next() - 0.5, rng.next() - 0.5, rng.next() - 0.5);
    let axis = if axis.length() > 1.0e-3 { axis.normalize() } else { DVec3::Z };
    DQuat::from_axis_angle(axis, std::f64::consts::TAU * rng.next())
}

/// A local-coordinate centre of magnitude `magnitude` in a random octant.
fn centre(rng: &mut Lcg, magnitude: f64) -> DVec3 {
    let sign = |x: f64| if x < 0.5 { -1.0 } else { 1.0 };
    DVec3::new(
        sign(rng.next()) * magnitude * (0.6 + 0.4 * rng.next()),
        sign(rng.next()) * magnitude * (0.6 + 0.4 * rng.next()),
        sign(rng.next()) * magnitude * (0.6 + 0.4 * rng.next()),
    )
}

/// world = W + R (k (local - c)), as the f32 instance matrix.
fn instance(world: DVec3, rotation: DQuat, scale: f64, centre: DVec3) -> Mat4 {
    (DMat4::from_translation(world)
        * DMat4::from_quat(rotation)
        * DMat4::from_scale(DVec3::splat(scale))
        * DMat4::from_translation(-centre))
    .as_mat4()
}

/// B: a 6x6 grid (72 triangles) of half-width 12 s in the world plane z = 0
/// (slightly rippled) around `world`; A: 500 triangles of size ~s around it,
/// each dipping one vertex to a depth within +-`depth` s of the plane.
fn sweep_meshes(
    rng: &mut Lcg,
    world: DVec3,
    s: f64,
    depth: f64,
    a_transform: Mat4,
    b_transform: Mat4,
) -> (Mesh, Mesh) {
    let mut b_vertices = Vec::new();
    let mut b_triangles = Vec::new();
    for j in 0..=6 {
        for i in 0..=6 {
            let x = (-12.0 + 4.0 * i as f64) * s;
            let y = (-12.0 + 4.0 * j as f64) * s;
            let z = 0.002 * s * (rng.next() - 0.5);
            b_vertices.push(to_local(b_transform, world + DVec3::new(x, y, z)));
        }
    }
    for j in 0..6u32 {
        for i in 0..6u32 {
            let v = j * 7 + i;
            b_triangles.push([v, v + 1, v + 8]);
            b_triangles.push([v, v + 8, v + 7]);
        }
    }
    let mut a_vertices = Vec::new();
    let mut a_triangles = Vec::new();
    for index in 0..500u32 {
        let x = (-10.0 + 20.0 * rng.next()) * s;
        let y = (-10.0 + 20.0 * rng.next()) * s;
        let d = depth * s * (2.0 * rng.next() - 1.0);
        let size = (0.6 + rng.next()) * s;
        for w in [
            DVec3::new(x, y, d),
            DVec3::new(x + size, y + 0.1 * size, 0.5 * size),
            DVec3::new(x - 0.2 * size, y + size, 0.5 * size),
        ] {
            a_vertices.push(to_local(a_transform, world + w));
        }
        a_triangles.push([3 * index, 3 * index + 1, 3 * index + 2]);
    }
    (
        Mesh::new(a_vertices, a_triangles).unwrap(),
        Mesh::new(b_vertices, b_triangles).unwrap(),
    )
}

/// Sweep over local-coordinate magnitude (1e0..1e7), which mesh is far
/// (A, B, both with different frames, both with the same frame), world
/// translation (0, 3.7e4, 2.3e6), uniform scale and random rotations. The
/// geometry grows with the magnitude past 1e6 so f32 local coordinates
/// (ulp 1 at 1e7) still resolve the triangles. Every GPU pair list must
/// equal the CPU's exactly.
#[test]
fn gpu_collision_pairs_equal_cpu_across_coordinate_magnitudes() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    magnitude_sweep(&device);
}

/// The same sweep on D3D12 (subnormal flushing, `mad`), the backend browsers
/// on Windows use.
#[cfg(windows)]
#[test]
fn gpu_collision_pairs_equal_cpu_across_coordinate_magnitudes_on_dx12() {
    let Ok(device) =
        pollster::block_on(GpuMeshDevice::request_with_backends(wgpu::Backends::DX12))
    else {
        eprintln!("no dx12 device");
        return;
    };
    magnitude_sweep(&device);
}

fn magnitude_sweep(device: &GpuMeshDevice) {
    let options = CollisionOptions::default();
    let mut rng = Lcg(0x5eed_c011_1510);
    let mut failures = Vec::new();
    let (mut cases, mut cpu_total, mut certified_total, mut empty) = (0, 0, 0, 0);
    for exponent in 0..=7 {
        let magnitude = 10f64.powi(exponent);
        let s = (magnitude * 1.0e-6).max(1.0);
        for world in [
            DVec3::ZERO,
            DVec3::new(3.7e4, -2.2e4, 1.1e4),
            DVec3::new(-2.3e6, 1.4e6, 0.6e6),
        ] {
            for (scale_a, scale_b) in [(1.0, 1.0), (1.0e-3, 2.5), (41.0, 0.37)] {
                for layout in ["a-far", "b-far", "both-far", "same-frame"] {
                    let depth = if cases % 2 == 0 { 0.3 } else { 0.03 };
                    let rotation_a = rotation(&mut rng);
                    let rotation_b = rotation(&mut rng);
                    let far_a = centre(&mut rng, magnitude);
                    let far_b = centre(&mut rng, magnitude);
                    let (a_transform, b_transform) = match layout {
                        "a-far" => (
                            instance(world, rotation_a, scale_a, far_a),
                            instance(world, rotation_b, scale_b, DVec3::ZERO),
                        ),
                        "b-far" => (
                            instance(world, rotation_a, scale_a, DVec3::ZERO),
                            instance(world, rotation_b, scale_b, far_b),
                        ),
                        "both-far" => (
                            instance(world, rotation_a, scale_a, far_a),
                            instance(world, rotation_b, scale_b, far_b),
                        ),
                        _ => {
                            let shared = instance(world, rotation_a, scale_a, far_a);
                            (shared, shared)
                        }
                    };
                    let (a_mesh, b_mesh) =
                        sweep_meshes(&mut rng, world, s, depth, a_transform, b_transform);
                    let label = format!(
                        "1e{exponent} world {:.1e} scales {scale_a}/{scale_b} {layout} depth {depth}",
                        world.x
                    );
                    cases += 1;
                    let a = MeshCollider::new(&a_mesh);
                    let b = MeshCollider::new(&b_mesh);
                    let (Ok(ai), Ok(bi)) = (a.instance(a_transform), b.instance(b_transform))
                    else {
                        failures.push(format!("{label}: instance rejected"));
                        continue;
                    };
                    let cpu = ai.colliding_pairs(bi, options);
                    let mut prepared = device.prepare_collision(&a, &b).unwrap();
                    let gpu = match pollster::block_on(prepared.colliding_pairs(ai, bi, options)) {
                        Ok(gpu) => gpu,
                        Err(error) => {
                            failures.push(format!("{label}: GPU error {error}"));
                            continue;
                        }
                    };
                    let (_, certified) = pollster::block_on(
                        prepared.submit(ai, bi, options).unwrap().candidate_census(),
                    )
                    .unwrap();
                    cpu_total += cpu.len();
                    certified_total += certified;
                    empty += usize::from(cpu.is_empty());
                    if gpu != cpu {
                        let missing = cpu.iter().filter(|p| !gpu.contains(p)).count();
                        let extra = gpu.iter().filter(|p| !cpu.contains(p)).count();
                        failures.push(format!(
                            "{label}: cpu {} gpu {} missing {missing} extra {extra} certified {certified}",
                            cpu.len(),
                            gpu.len()
                        ));
                    }
                }
            }
        }
    }
    eprintln!(
        "{cases} cases: cpu pairs {cpu_total}, certified {certified_total}, cases without contact {empty}, failures {}",
        failures.len()
    );
    assert!(empty * 4 < cases, "too many cases without any contact: {empty} of {cases}");
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Coordinates beyond the kernel's proven range (2^40 in B's frame, after
/// recentring) take the exact CPU path inside the GPU query: same pairs,
/// nothing certified. The meshes' own extent (about 2.4e12) exceeds the
/// range, so no shift can bring them into it; at 3e12 they are not
/// recentred (not far against their extent), at 4e15 they are.
#[test]
fn gpu_collision_beyond_kernel_range_answers_exactly() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let options = CollisionOptions::default();
    let mut rng = Lcg(0xb16_c00d);
    for magnitude in [3.0e12, 4.0e15] {
        let s = 1.0e11;
        for layout in ["b-far", "same-frame"] {
            let rotation_a = rotation(&mut rng);
            let far = centre(&mut rng, magnitude);
            let a_transform = instance(DVec3::ZERO, rotation_a, 1.0, far);
            let b_transform = if layout == "same-frame" {
                a_transform
            } else {
                instance(DVec3::ZERO, rotation(&mut rng), 1.0, far * 0.75)
            };
            let (a_mesh, b_mesh) =
                sweep_meshes(&mut rng, DVec3::ZERO, s, 0.3, a_transform, b_transform);
            let a = MeshCollider::new(&a_mesh);
            let b = MeshCollider::new(&b_mesh);
            let ai = a.instance(a_transform).unwrap();
            let bi = b.instance(b_transform).unwrap();
            let cpu = ai.colliding_pairs(bi, options);
            let mut prepared = device.prepare_collision(&a, &b).unwrap();
            let gpu = pollster::block_on(prepared.colliding_pairs(ai, bi, options)).unwrap();
            let candidates = pollster::block_on(prepared.candidates(ai, bi, options)).unwrap();
            let (_, certified) =
                pollster::block_on(prepared.submit(ai, bi, options).unwrap().candidate_census())
                    .unwrap();
            assert!(!cpu.is_empty(), "{magnitude:e} {layout}: no contact");
            assert_eq!(gpu, cpu, "{magnitude:e} {layout}");
            assert_eq!(candidates, cpu, "{magnitude:e} {layout}");
            assert_eq!(certified, 0, "{magnitude:e} {layout}");
        }
    }
}

/// Data far from its local origin (1e4 up to 4e15, beyond the kernel's
/// 2^40 range before recentring) is recentred by exact f32 shifts: the GPU
/// pairs still equal the CPU's (set and order), and the contact certificate
/// fires again (before recentring it certified nothing at 1e6 and the GPU
/// was skipped beyond 2^40). Every layout, including A and B sharing one
/// far frame (the CPU's exact-identity path) and different shifts per mesh.
#[test]
fn gpu_collision_far_data_is_recentred_and_certified() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let options = CollisionOptions::default();
    let mut rng = Lcg(0x7ece_47e5);
    let mut failures = Vec::new();
    for magnitude in [1.0e4f64, 1.0e6, 3.0e7, 3.0e12, 4.0e15] {
        let s = (magnitude * 1.0e-6).max(1.0);
        for world in [DVec3::ZERO, DVec3::new(-2.3e6, 1.4e6, 0.6e6)] {
            for layout in ["a-far", "b-far", "both-far", "same-frame"] {
                let rotation_a = rotation(&mut rng);
                let rotation_b = rotation(&mut rng);
                let far_a = centre(&mut rng, magnitude);
                let far_b = centre(&mut rng, magnitude);
                let (a_transform, b_transform) = match layout {
                    "a-far" => (
                        instance(world, rotation_a, 1.0, far_a),
                        instance(world, rotation_b, 1.0, DVec3::ZERO),
                    ),
                    "b-far" => (
                        instance(world, rotation_a, 1.0, DVec3::ZERO),
                        instance(world, rotation_b, 1.0, far_b),
                    ),
                    "both-far" => (
                        instance(world, rotation_a, 1.0, far_a),
                        instance(world, rotation_b, 1.0, far_b),
                    ),
                    _ => {
                        let shared = instance(world, rotation_a, 1.0, far_a);
                        (shared, shared)
                    }
                };
                let (a_mesh, b_mesh) =
                    sweep_meshes(&mut rng, world, s, 0.3, a_transform, b_transform);
                let label = format!("{magnitude:e} world {:.1e} {layout}", world.x);
                let a = MeshCollider::new(&a_mesh);
                let b = MeshCollider::new(&b_mesh);
                let (Ok(ai), Ok(bi)) = (a.instance(a_transform), b.instance(b_transform)) else {
                    failures.push(format!("{label}: instance rejected"));
                    continue;
                };
                let cpu = ai.colliding_pairs(bi, options);
                let mut prepared = device.prepare_collision(&a, &b).unwrap();
                let gpu = pollster::block_on(prepared.colliding_pairs(ai, bi, options)).unwrap();
                let (candidates, certified) = pollster::block_on(
                    prepared.submit(ai, bi, options).unwrap().candidate_census(),
                )
                .unwrap();
                eprintln!(
                    "{label}: cpu {} candidates {candidates} certified {certified}",
                    cpu.len()
                );
                if gpu != cpu {
                    failures.push(format!("{label}: cpu {} gpu {}", cpu.len(), gpu.len()));
                }
                if cpu.is_empty() || certified * 2 < cpu.len() {
                    failures.push(format!(
                        "{label}: certified {certified} of {} CPU pairs",
                        cpu.len()
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
