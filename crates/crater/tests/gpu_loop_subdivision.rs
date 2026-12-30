#![cfg(feature = "gpu-core")]

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::{
    GpuMeshCopyEngine, GpuMeshCopyError, LoopBoundaryRule, LoopIrregularRule, Mesh, MeshAttributes,
    MeshSubdivisionOptions, SubdivisionScheme, primitives, subdivide_mesh,
};

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

/// `mesh` with every channel, varied per vertex.
fn attributed(mesh: &Mesh) -> Mesh {
    let n = mesh.vertex_count();
    let normals = mesh
        .vertices()
        .iter()
        .map(|&[x, y, z]| {
            let length = (x * x + y * y + z * z).sqrt().max(1.0e-3);
            [x / length, y / length, z / length]
        })
        .collect();
    let tangents = (0..n)
        .map(|i| {
            let a = i as f32 * 0.37;
            [a.cos(), a.sin(), 0.25, if i % 3 == 0 { -1.0 } else { 1.0 }]
        })
        .collect();
    let uvs = (0..n)
        .map(|i| [i as f32 / n as f32, (i % 7) as f32 * 0.1])
        .collect();
    let colors = (0..n)
        .map(|i| [(i % 5) as f32 * 0.2, 0.5, (i % 3) as f32 / 3.0, 1.0])
        .collect();
    let materials = (0..mesh.triangle_count()).map(|i| (i % 4) as u32).collect();
    Mesh::new_with_attributes(
        mesh.vertices().to_vec(),
        mesh.triangles().to_vec(),
        MeshAttributes {
            normals: Some(normals),
            tangents: Some(tangents),
            tex_coords_0: Some(uvs),
            colors_0: Some(colors),
        },
        Some(materials),
    )
    .unwrap()
}

fn grid(width: usize, height: usize) -> Mesh {
    let mut vertices = Vec::new();
    for y in 0..=height {
        for x in 0..=width {
            let (fx, fy) = (x as f32 * 0.1, y as f32 * 0.1);
            vertices.push([fx, fy, (fx * 3.0).sin() * (fy * 2.0).cos() * 0.2]);
        }
    }
    let stride = (width + 1) as u32;
    let mut triangles = Vec::new();
    for y in 0..height as u32 {
        for x in 0..width as u32 {
            let a = y * stride + x;
            triangles.push([a, a + 1, a + stride + 1]);
            triangles.push([a, a + stride + 1, a + stride]);
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

/// A grid whose corner edge carries two more fins: a non-manifold edge.
fn finned() -> Mesh {
    let base = grid(4, 4);
    let mut vertices = base.vertices().to_vec();
    let mut triangles = base.triangles().to_vec();
    let start = vertices.len() as u32;
    vertices.extend([[0.05, 0.0, 0.5], [0.05, -0.1, -0.5]]);
    triangles.extend([[0, 1, start], [1, 0, start + 1]]);
    Mesh::new(vertices, triangles).unwrap()
}

/// Every position, UV, colour, normal and tangent bit for bit the CPU's
/// (signed zeros and NaN payloads included); topology and materials equal.
/// Returns the number of compared values.
fn assert_bitwise(expected: &Mesh, actual: &Mesh, label: &str) -> usize {
    assert_eq!(expected.triangles(), actual.triangles(), "{label}");
    assert_eq!(
        expected.triangle_materials(),
        actual.triangle_materials(),
        "{label}"
    );
    assert_eq!(expected.vertex_count(), actual.vertex_count(), "{label}");
    let mut total = 0;
    let mut same = |channel: &str, e: &[f32], a: &[f32]| {
        assert_eq!(e.len(), a.len(), "{label} {channel}");
        for (index, (e, a)) in e.iter().zip(a).enumerate() {
            assert_eq!(
                e.to_bits(),
                a.to_bits(),
                "{label} {channel}[{index}]: cpu {e:e} gpu {a:e}"
            );
        }
        total += e.len();
    };
    same(
        "position",
        expected.vertices().as_flattened(),
        actual.vertices().as_flattened(),
    );
    let (e, a) = (expected.attributes(), actual.attributes());
    assert_eq!(e.tex_coords_0.is_some(), a.tex_coords_0.is_some(), "{label}");
    assert_eq!(e.colors_0.is_some(), a.colors_0.is_some(), "{label}");
    assert_eq!(e.normals.is_some(), a.normals.is_some(), "{label}");
    assert_eq!(e.tangents.is_some(), a.tangents.is_some(), "{label}");
    if let (Some(e), Some(a)) = (&e.tex_coords_0, &a.tex_coords_0) {
        same("uv", e.as_flattened(), a.as_flattened());
    }
    if let (Some(e), Some(a)) = (&e.colors_0, &a.colors_0) {
        same("color", e.as_flattened(), a.as_flattened());
    }
    if let (Some(e), Some(a)) = (&e.normals, &a.normals) {
        same("normal", e.as_flattened(), a.as_flattened());
    }
    if let (Some(e), Some(a)) = (&e.tangents, &a.tangents) {
        same("tangent", e.as_flattened(), a.as_flattened());
    }
    total
}

#[test]
fn resident_loop_subdivision_matches_cpu() {
    let Some(device) = device() else { return };
    let engine = pollster::block_on(GpuMeshCopyEngine::new(device.clone())).unwrap();
    let meshes = [
        (
            "sphere",
            attributed(&primitives::deformed_sphere(1.0, 32, 16).unwrap()),
        ),
        (
            "sphere-plain",
            primitives::deformed_sphere(1.0, 64, 48).unwrap(),
        ),
        ("grid", attributed(&grid(12, 9))),
        ("finned", attributed(&finned())),
    ];
    let mut total = 0;
    for (name, mesh) in &meshes {
        for boundary in [LoopBoundaryRule::Smooth, LoopBoundaryRule::Preserve] {
            let options = MeshSubdivisionOptions {
                scheme: SubdivisionScheme::Loop,
                loop_boundary: boundary,
                loop_irregular: LoopIrregularRule::Preserve,
            };
            let expected = subdivide_mesh(mesh, options).unwrap();
            let asset = device.prepare_mesh(mesh).unwrap();
            let mut plan = engine
                .prepare_subdivision(&asset, options, Default::default())
                .unwrap();
            assert_eq!(plan.scheme(), SubdivisionScheme::Loop);
            let downloaded =
                pollster::block_on(plan.subdivide_resident().unwrap().download()).unwrap();
            let label = format!("{name} {boundary:?}");
            total += assert_bitwise(&expected.mesh, &downloaded.mesh, &label);
            let origins: Vec<_> = expected
                .report
                .vertex_provenance
                .iter()
                .map(|entry| entry.origin)
                .collect();
            assert_eq!(downloaded.vertex_origins, origins, "{label}");
            assert_eq!(
                downloaded.triangle_provenance, expected.report.triangle_provenance,
                "{label}"
            );
            // A second run reuses the plan with the same result.
            let again = pollster::block_on(plan.subdivide_resident().unwrap().download()).unwrap();
            assert_eq!(again.mesh.vertices(), downloaded.mesh.vertices(), "{label}");
        }
    }
    eprintln!("Loop GPU: {total} of {total} values bitwise equal to the CPU");
}

#[test]
fn loop_reject_and_midpoint_options_match_cpu() {
    let Some(device) = device() else { return };
    let engine = pollster::block_on(GpuMeshCopyEngine::new(device.clone())).unwrap();
    let mesh = finned();
    let asset = device.prepare_mesh(&mesh).unwrap();
    let reject = MeshSubdivisionOptions {
        scheme: SubdivisionScheme::Loop,
        loop_irregular: LoopIrregularRule::Reject,
        ..Default::default()
    };
    let cpu = subdivide_mesh(&mesh, reject).unwrap_err();
    match engine.prepare_subdivision(&asset, reject, Default::default()) {
        Err(GpuMeshCopyError::Mesh(error)) => assert_eq!(error.to_string(), cpu.to_string()),
        Err(error) => panic!("unexpected error {error}"),
        Ok(_) => panic!("Loop Reject accepted an irregular mesh"),
    }
    let midpoint = MeshSubdivisionOptions::default();
    let expected = subdivide_mesh(&mesh, midpoint).unwrap();
    let mut plan = engine
        .prepare_subdivision(&asset, midpoint, Default::default())
        .unwrap();
    assert_eq!(plan.scheme(), SubdivisionScheme::Midpoint);
    let downloaded = pollster::block_on(plan.subdivide_resident().unwrap().download()).unwrap();
    assert_eq!(downloaded.mesh.vertices(), expected.mesh.vertices());
    assert_eq!(downloaded.mesh.triangles(), expected.mesh.triangles());
}

/// Deterministic soups over few vertices: repeated, flipped and degenerate
/// triangles, non-manifold edges and isolated vertices.
fn soup(seed: u64, vertices: u32, triangles: usize) -> Mesh {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut next = |bound: u32| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % u64::from(bound)) as u32
    };
    let positions = (0..vertices)
        .map(|_| {
            [
                next(7) as f32 * 0.5,
                next(5) as f32 * 0.25,
                next(3) as f32 * 0.75,
            ]
        })
        .collect();
    let triangles = (0..triangles)
        .map(|_| [next(vertices), next(vertices), next(vertices)])
        .collect();
    Mesh::new(positions, triangles).unwrap()
}

#[test]
fn loop_subdivision_of_irregular_soups_matches_cpu() {
    let Some(device) = device() else { return };
    let engine = pollster::block_on(GpuMeshCopyEngine::new(device.clone())).unwrap();
    // A doubled pillow (equal opposites merge to one 1/4 weight), then soups.
    let mut meshes = vec![attributed(
        &Mesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0, 1, 2], [1, 0, 2]],
        )
        .unwrap(),
    )];
    for seed in 0..12 {
        meshes.push(attributed(&soup(seed, 5 + seed as u32 * 4, 4 + seed as usize * 6)));
    }
    for (index, mesh) in meshes.iter().enumerate() {
        for boundary in [LoopBoundaryRule::Smooth, LoopBoundaryRule::Preserve] {
            let options = MeshSubdivisionOptions {
                scheme: SubdivisionScheme::Loop,
                loop_boundary: boundary,
                loop_irregular: LoopIrregularRule::Preserve,
            };
            let expected = subdivide_mesh(mesh, options).unwrap();
            let asset = device.prepare_mesh(mesh).unwrap();
            let mut plan = engine
                .prepare_subdivision(&asset, options, Default::default())
                .unwrap();
            let downloaded =
                pollster::block_on(plan.subdivide_resident().unwrap().download()).unwrap();
            let label = format!("mesh {index} {boundary:?}");
            assert_bitwise(&expected.mesh, &downloaded.mesh, &label);
        }
    }
}


/// xorshift64 values for the hard-value test.
struct Bits(u64);

impl Bits {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Mostly near-dyadic values whose weighted sums often land exactly on,
    /// or within a few ulps of, an f32 rounding midpoint; a quarter span
    /// the whole finite range (subnormals included); some signed zeros.
    fn value(&mut self) -> f32 {
        let r = self.next();
        match r % 8 {
            0 => {
                // Any finite pattern.
                loop {
                    let bits = self.next() as u32;
                    let value = f32::from_bits(bits);
                    if value.is_finite() {
                        return value;
                    }
                }
            }
            1 => f32::from_bits((self.next() as u32) & 0x807f_ffff), // subnormal or zero
            2 => {
                if r & 16 == 0 {
                    0.0
                } else {
                    -0.0
                }
            }
            _ => {
                let ulps = ((r >> 8) % 9) as i32 - 4;
                let scale = [0.5f32, 1.0, 2.0, -1.0, 4096.0, -3000.0][((r >> 16) % 6) as usize];
                (1.0 + ulps as f32 * f32::EPSILON) * scale
            }
        }
    }
}

/// Positions, linear channels and frames of stress values: every output
/// bit for bit the CPU's on every backend (the certified double-f32 path,
/// the software binary64 fallback, signed zeros, subnormals and
/// zero-sum handedness).
#[test]
fn loop_subdivision_of_hard_values_is_bitwise() {
    let Some(device) = device() else { return };
    let engine = pollster::block_on(GpuMeshCopyEngine::new(device.clone())).unwrap();
    for seed in 1..4u64 {
        let base = grid(9 + seed as usize, 7);
        let mut bits = Bits(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
        let n = base.vertex_count();
        // Positions stay moderate (Mesh requires finite values; Loop weights
        // keep sums finite) but cancel and sit far from the origin.
        let vertices = base
            .vertices()
            .iter()
            .map(|&[x, y, z]| {
                let jitter = bits.value().clamp(-1.0e30, 1.0e30) * 1.0e-8;
                [x + 4096.0, y - jitter, z * jitter]
            })
            .collect();
        let mut array = |count: usize| -> Vec<[f32; 4]> {
            (0..count)
                .map(|_| [bits.value(), bits.value(), bits.value(), bits.value()])
                .collect()
        };
        let raw = array(n);
        let normals = raw.iter().map(|v| [v[0], v[1], v[2]]).collect();
        let tangents = array(n)
            .into_iter()
            .enumerate()
            .map(|(i, v)| [v[0], v[1], v[2], [1.0, -1.0, 0.0, -0.0][i % 4]])
            .collect();
        let uvs = array(n).into_iter().map(|v| [v[0], v[1]]).collect();
        let colors = array(n);
        let mesh = Mesh::new_with_attributes(
            vertices,
            base.triangles().to_vec(),
            MeshAttributes {
                normals: Some(normals),
                tangents: Some(tangents),
                tex_coords_0: Some(uvs),
                colors_0: Some(colors),
            },
            None,
        )
        .unwrap();
        for boundary in [LoopBoundaryRule::Smooth, LoopBoundaryRule::Preserve] {
            let options = MeshSubdivisionOptions {
                scheme: SubdivisionScheme::Loop,
                loop_boundary: boundary,
                loop_irregular: LoopIrregularRule::Preserve,
            };
            let expected = subdivide_mesh(&mesh, options).unwrap();
            let asset = device.prepare_mesh(&mesh).unwrap();
            let mut plan = engine
                .prepare_subdivision(&asset, options, Default::default())
                .unwrap();
            let downloaded =
                pollster::block_on(plan.subdivide_resident().unwrap().download()).unwrap();
            assert_bitwise(&expected.mesh, &downloaded.mesh, &format!("hard {seed} {boundary:?}"));
        }
    }
}
