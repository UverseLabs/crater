#![cfg(feature = "gpu-core")]
//! Resident face normals and area/uniform vertex normals carry the bits of
//! the CPU's `face_normals` / `vertex_normals`: f32 and f64 paths, subnormal
//! and large coordinates, near-collinear triangles that take the CPU's f64
//! fallback, degenerate, duplicate, reversed and non-manifold faces.

use crater::gpu_asset::{GpuMeshAsset, GpuMeshAssetError, GpuMeshDevice};
use crater::{Mesh, VertexNormalWeighting, face_normals, primitives, vertex_normals};

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

fn assert_bits(label: &str, expected: &[[f32; 3]], actual: &[[f32; 3]]) {
    assert_eq!(expected.len(), actual.len(), "{label}");
    for (index, (e, a)) in expected.iter().zip(actual).enumerate() {
        assert_eq!(
            e.map(f32::to_bits),
            a.map(f32::to_bits),
            "{label} element {index}: CPU {e:?} GPU {a:?}"
        );
    }
}

fn soup(scale: f32, offset: [f32; 3]) -> Mesh {
    let base: [[f32; 3]; 12] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.25],
        [0.0, -1.0, -0.5],
        [2.0, 0.0, 0.0],
        [0.5, 0.5, 3.0],
        [1.0e-4, 2.0e-4, 1.0e3],
        // Nearly on the 0-1 line: fails the f32 test (|n|^2 <= e * 1e-8),
        // passes the f64 one.
        [0.5, 1.0e-5, 0.0],
        [1.0, 3.0e-9, 1.0e-9],
        // Exactly collinear with 0 and 1.
        [3.0, 0.0, 0.0],
        [5.0, 5.0, 5.0],
    ];
    let vertices = base
        .iter()
        .map(|p| {
            [
                p[0] * scale + offset[0],
                p[1] * scale + offset[1],
                p[2] * scale + offset[2],
            ]
        })
        .collect();
    let triangles = vec![
        [0, 1, 2],
        [0, 2, 3],
        [0, 3, 4],
        [0, 4, 1],
        [0, 0, 1],
        [0, 1, 5],
        [0, 1, 2],
        [2, 1, 0],
        [0, 1, 6],
        [1, 2, 7],
        [0, 1, 8],
        [0, 1, 9],
        [1, 0, 9],
        [0, 1, 10],
        [3, 3, 3],
        [8, 9, 4],
    ];
    Mesh::new(vertices, triangles).unwrap()
}

fn check(device: &GpuMeshDevice, label: &str, mesh: &Mesh) {
    let mut asset = device.prepare_mesh(mesh).unwrap();
    let gpu =
        pollster::block_on(asset.compute_face_normals_resident().unwrap().download()).unwrap();
    assert_bits(&format!("{label} face"), &face_normals(mesh), &gpu);
    let gpu =
        pollster::block_on(asset.compute_vertex_normals_resident().unwrap().download()).unwrap();
    assert_bits(
        &format!("{label} area"),
        &vertex_normals(mesh, VertexNormalWeighting::Area),
        &gpu,
    );
    let gpu = pollster::block_on(
        asset
            .compute_uniform_vertex_normals_resident()
            .unwrap()
            .download(),
    )
    .unwrap();
    assert_bits(
        &format!("{label} uniform"),
        &vertex_normals(mesh, VertexNormalWeighting::Uniform),
        &gpu,
    );
    // Host and resident twins: the host copy is the CPU's, the resident
    // field holds the same bits.
    let mut host = vec![[9.0f32; 3]; 2];
    let resident = asset
        .compute_face_normals_resident_and_host(&mut host)
        .unwrap();
    let gpu = pollster::block_on(resident.download()).unwrap();
    assert_bits(&format!("{label} face host"), &face_normals(mesh), &host);
    assert_bits(&format!("{label} face host resident"), &host, &gpu);
    for weighting in [VertexNormalWeighting::Area, VertexNormalWeighting::Uniform] {
        let resident = asset
            .compute_vertex_normals_resident_and_host(weighting, &mut host)
            .unwrap();
        let gpu = pollster::block_on(resident.download()).unwrap();
        assert_bits(
            &format!("{label} {weighting:?} host"),
            &vertex_normals(mesh, weighting),
            &host,
        );
        assert_bits(&format!("{label} {weighting:?} host resident"), &host, &gpu);
    }
    assert!(
        asset
            .compute_vertex_normals_resident_and_host(VertexNormalWeighting::Angle, &mut host)
            .is_err()
    );
    // The group kernels are the same kernels.
    let mut assets = vec![device.prepare_mesh(mesh).unwrap()];
    pollster::block_on(
        GpuMeshAsset::compute_face_normals_resident_group(assets.iter_mut())
            .unwrap()
            .wait(),
    )
    .unwrap();
    let gpu = pollster::block_on(
        assets[0]
            .compute_face_normals_resident()
            .unwrap()
            .download(),
    )
    .unwrap();
    assert_bits(&format!("{label} face (group)"), &face_normals(mesh), &gpu);
}

#[test]
fn gpu_face_and_vertex_normals_have_the_cpu_bits() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    // Unit scale, tiny (subnormal products and coordinates), large and
    // offset soups.
    for (label, scale, offset) in [
        ("unit", 1.0f32, [0.0f32; 3]),
        ("offset", 1.0, [1.0e3, -2.5e2, 7.0]),
        ("tiny", 1.0e-19, [0.0; 3]),
        ("subnormal", 1.0e-39, [0.0; 3]),
        ("large", 1.0e18, [0.0; 3]),
        ("huge", 1.0e26, [0.0; 3]),
    ] {
        check(&device, &format!("soup {label}"), &soup(scale, offset));
    }
    check(
        &device,
        "small sphere",
        &primitives::deformed_sphere(1.0, 32, 16).unwrap(),
    );
    check(
        &device,
        "sphere",
        &primitives::deformed_sphere(1.0, 240, 171).unwrap(),
    );
    check(
        &device,
        "huge sphere",
        &primitives::deformed_sphere(1.0, 512, 512).unwrap(),
    );
    let mut grid = Vec::new();
    let mut triangles = Vec::new();
    // A sheet with coordinates far from the origin: f32 differences round.
    for j in 0..40u32 {
        for i in 0..40u32 {
            grid.push([
                4096.0 + i as f32 * 0.37,
                -8192.0 + j as f32 * 0.41,
                ((i * 7 + j * 13) % 11) as f32 * 0.003,
            ]);
        }
    }
    for j in 0..39u32 {
        for i in 0..39u32 {
            let v = j * 40 + i;
            triangles.push([v, v + 1, v + 41]);
            triangles.push([v, v + 41, v + 40]);
        }
    }
    check(&device, "far sheet", &Mesh::new(grid, triangles).unwrap());
    check(&device, "random scales", &random_scales());
    // The guarded hardware vertex pass: perturbed coordinates (no exact
    // zeros or symmetric cancellation) and long incidence rows.
    check(
        &device,
        "noisy sphere",
        &jittered(&primitives::deformed_sphere(1.0, 240, 171).unwrap(), 0.02, 3.0),
    );
    check(
        &device,
        "noisy small sphere",
        &jittered(&primitives::deformed_sphere(1.0e-3, 32, 16).unwrap(), 0.3, 0.0),
    );
    check(&device, "fans", &fans());
    check(&device, "overflowing lengths", &overflowing_lengths());
}

fn xorshift(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// Every coordinate scaled by a random factor in 1 +- amount / 2, then offset.
fn jittered(mesh: &Mesh, amount: f32, offset: f32) -> Mesh {
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let vertices = mesh
        .vertices()
        .iter()
        .map(|p| {
            p.map(|x| {
                let r = (xorshift(&mut state) >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                x * (1.0 + r * amount) + offset
            })
        })
        .collect();
    Mesh::new(vertices, mesh.triangles().to_vec()).unwrap()
}

/// Fans of 3 to 2,500 triangles around a centre (long incidence rows, terms
/// that nearly cancel in planar and folded fans).
fn fans() -> Mesh {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut unit = move || (xorshift(&mut state) >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for (fan, &count) in [3u32, 7, 40, 300, 2047, 2500].iter().enumerate() {
        let centre = vertices.len() as u32;
        let base = [fan as f32 * 10.0, 0.5, -2.0];
        vertices.push(base);
        for i in 0..count {
            let angle = i as f32 / count as f32 * std::f32::consts::TAU;
            // Even fans planar, odd fans folded with random heights.
            let height = if fan % 2 == 0 { 0.0 } else { unit() * 0.5 };
            vertices.push([
                base[0] + angle.cos() * (1.0 + unit() * 0.1),
                base[1] + angle.sin() * (1.0 + unit() * 0.1),
                base[2] + height,
            ]);
        }
        for i in 0..count {
            triangles.push([centre, centre + 1 + i, centre + 1 + (i + 1) % count]);
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

/// Triangles whose f32 |ab|^2 overflows while |ac|^2 underflows to 0: the
/// CPU's limit is inf * 0 = NaN, so it takes the f64 path (here with a -0
/// component where the f32 path gives +0); and products that overflow to
/// inf - inf in the f32 cross product.
fn overflowing_lengths() -> Mesh {
    let vertices = vec![
        [0.0, 0.0, 0.0],
        [1.0e-30, 2.0e-30, 1.0e24],
        [1.0e-30, 1.0e-30, 0.0],
        [0.0, 1.0e20, 1.0e20],
        [1.0e-30, 1.0e20, 1.0e20],
        [-7.0e-31, 9.0e-31, -1.2e24],
        [7.8e-31, 7.9e-31, -1.0e-45],
    ];
    let triangles = vec![[0, 1, 2], [0, 3, 4], [0, 5, 6], [2, 1, 0], [6, 0, 5]];
    Mesh::new(vertices, triangles).unwrap()
}

/// Triangles whose corners mix magnitudes from 2^-140 to 2^40, signs, zero
/// coordinates and near-duplicate corners: every guard of the hardware f32
/// path (subnormal and flushed intermediates, the 2^29 coordinate bound, the
/// collinearity limit) fails for some triangles and passes for others.
fn random_scales() -> Mesh {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for _ in 0..30_000 {
        let r = next();
        let exponent = (r % 181) as i32 - 140;
        let scale = 2.0f64.powi(exponent);
        let base = vertices.len() as u32;
        let anchor: [f32; 3] = std::array::from_fn(|_| {
            let r = next();
            if r % 7 == 0 {
                0.0
            } else {
                ((r >> 11) as f64 / (1u64 << 53) as f64 - 0.5) as f32
            }
        });
        for corner in 0..3 {
            let r = next();
            let point: [f32; 3] = std::array::from_fn(|axis| {
                let jitter = ((next() >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * scale;
                let value = match (r >> (axis * 4)) % 5 {
                    // Corner on an axis plane, or a near-duplicate of the anchor.
                    0 => 0.0,
                    1 => anchor[axis] as f64 * scale.sqrt() + jitter * 1.0e-6,
                    _ if corner == 0 => anchor[axis] as f64 * scale.sqrt(),
                    _ => anchor[axis] as f64 * scale.sqrt() + jitter,
                };
                value as f32
            });
            vertices.push(point);
        }
        triangles.push([base, base + 1, base + 2]);
    }
    Mesh::new(vertices, triangles).unwrap()
}

/// From the second call on, `compute_face_normals_resident_and_host` of a
/// mesh at or above the streaming threshold (262 144 triangles) takes the
/// overlapped path: the pool's workers write the host copy while the calling
/// thread submits the GPU pass. Both copies keep the CPU's bits on every
/// call.
#[test]
fn overlapped_face_normals_keep_the_cpu_bits_on_repeated_calls() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let sphere = primitives::deformed_sphere(1.0, 641, 301).unwrap();
    assert!(sphere.triangle_count() >= 262_144);
    for (label, mesh) in [
        ("sphere", sphere.clone()),
        ("noisy far sphere", jittered(&sphere, 0.02, 3.0)),
    ] {
        let expected = face_normals(&mesh);
        let mut asset = device.prepare_mesh(&mesh).unwrap();
        for call in 0..3 {
            let mut host = vec![[9.0f32; 3]; call];
            let resident = asset
                .compute_face_normals_resident_and_host(&mut host)
                .unwrap();
            let gpu = pollster::block_on(resident.download()).unwrap();
            assert_bits(&format!("{label} host, call {call}"), &expected, &host);
            assert_bits(&format!("{label} resident, call {call}"), &expected, &gpu);
        }
    }
}
