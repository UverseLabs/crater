#![cfg(feature = "gpu-core")]

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_components::GpuPreparedComponents;
use crater::{ComponentConnectivity, Mesh, MeshComponents, primitives};

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

/// `parts` copies of `mesh`, interleaved triangle by triangle so component
/// minima are not in block order, plus a vertex-only bridge and soup.
fn many_components(mesh: &Mesh, parts: usize) -> Mesh {
    let n = mesh.vertex_count() as u32;
    let mut vertices = Vec::new();
    for part in 0..parts {
        let offset = part as f32 * 3.0;
        vertices.extend(mesh.vertices().iter().map(|&[x, y, z]| [x + offset, y, z]));
    }
    let mut triangles = Vec::new();
    for t in mesh.triangles() {
        for part in 0..parts as u32 {
            triangles.push(t.map(|v| v + part * n));
        }
    }
    // Two copies touching at one vertex: joined only by vertex connectivity.
    triangles.push([0, n, n + 1]);
    // A collapsed triangle and an isolated duplicate.
    triangles.push([2, 2, 3]);
    let last = triangles[1];
    triangles.push(last);
    Mesh::new(vertices, triangles).unwrap()
}

/// `count` triangles in strips of 50 (`[i, i + 1, i + 2]`), each strip a
/// separate component, so the triangle count is exact.
fn strips(count: u32) -> Mesh {
    let mut base = 0;
    let mut triangles = Vec::new();
    for i in 0..count {
        if i % 50 == 0 {
            base += 3;
        }
        triangles.push([base + i, base + i + 1, base + i + 2]);
    }
    let vertices = (0..base + count + 2)
        .map(|v| [v as f32, (v % 2) as f32, 0.0])
        .collect();
    Mesh::new(vertices, triangles).unwrap()
}

#[test]
fn gpu_components_match_cpu_labels() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let cases = [
        (
            "one-shell",
            primitives::deformed_sphere(1.0, 300, 230).unwrap(),
        ),
        (
            "many",
            many_components(&primitives::uv_sphere(1.0, 24, 12).unwrap(), 37),
        ),
        ("small-shell", primitives::uv_sphere(1.0, 32, 16).unwrap()),
        (
            "small-many",
            many_components(&primitives::uv_sphere(1.0, 8, 4).unwrap(), 5),
        ),
        // 3,843 and 4,099 triangles (256-triangle spheres).
        (
            "small-limit",
            many_components(&primitives::uv_sphere(1.0, 16, 9).unwrap(), 15),
        ),
        (
            "above-small-limit",
            many_components(&primitives::uv_sphere(1.0, 16, 9).unwrap(), 16),
        ),
        // Exactly at and around the 4,096-triangle fused-path limit.
        ("strips-4095", strips(4095)),
        ("strips-4096", strips(4096)),
        ("strips-4097", strips(4097)),
        (
            "large-many",
            many_components(&primitives::uv_sphere(1.0, 64, 32).unwrap(), 300),
        ),
    ];
    for (name, mesh) in &cases {
        let expected_triangles = match *name {
            "small-limit" => Some(3843),
            "above-small-limit" => Some(4099),
            "strips-4095" => Some(4095),
            "strips-4096" => Some(4096),
            "strips-4097" => Some(4097),
            _ => None,
        };
        if let Some(count) = expected_triangles {
            assert_eq!(mesh.triangle_count(), count, "{name}");
        }
        let asset = device.prepare_mesh(mesh).unwrap();
        for connectivity in [ComponentConnectivity::Edge, ComponentConnectivity::Vertex] {
            let cpu = MeshComponents::analyze(mesh, connectivity);
            let mut prepared = device.prepare_components(&asset, connectivity).unwrap();
            for _ in 0..2 {
                let gpu =
                    pollster::block_on(prepared.analyze_resident().unwrap().download()).unwrap();
                assert_eq!(
                    gpu.component_count(),
                    cpu.component_count(),
                    "{name} {connectivity:?}"
                );
                assert_eq!(
                    gpu.triangle_components,
                    cpu.triangle_components(),
                    "{name} {connectivity:?}"
                );
                for (component, &size) in gpu.component_sizes.iter().enumerate() {
                    assert_eq!(Some(size as usize), cpu.triangle_count(component));
                }
            }
            let mut group = GpuPreparedComponents::analyze_resident_group([&mut prepared]).unwrap();
            let gpu = pollster::block_on(group.pop().unwrap().download()).unwrap();
            assert_eq!(gpu.triangle_components, cpu.triangle_components());
        }
    }
}

/// Small (fused single-workgroup) and large members in one group submission.
#[test]
fn gpu_component_groups_mix_small_and_large_members() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let meshes = [
        primitives::uv_sphere(1.0, 32, 16).unwrap(),
        many_components(&primitives::uv_sphere(1.0, 64, 32).unwrap(), 30),
        many_components(&primitives::uv_sphere(1.0, 8, 4).unwrap(), 7),
        primitives::deformed_sphere(1.0, 160, 96).unwrap(),
        Mesh::new(vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], vec![[0, 1, 2]]).unwrap(),
    ];
    let assets: Vec<_> = meshes.iter().map(|m| device.prepare_mesh(m).unwrap()).collect();
    // A member of another device is rejected.
    let other = pollster::block_on(GpuMeshDevice::request()).unwrap();
    let other_asset = other.prepare_mesh(&meshes[0]).unwrap();
    let mut foreign = other
        .prepare_components(&other_asset, ComponentConnectivity::Edge)
        .unwrap();
    let mut local = device
        .prepare_components(&assets[0], ComponentConnectivity::Edge)
        .unwrap();
    assert!(matches!(
        GpuPreparedComponents::analyze_resident_group([&mut local, &mut foreign]),
        Err(GpuMeshAssetError::ForeignGroupMember { index: 1 })
    ));
    for connectivity in [ComponentConnectivity::Edge, ComponentConnectivity::Vertex] {
        let mut prepared: Vec<_> = assets
            .iter()
            .map(|asset| device.prepare_components(asset, connectivity).unwrap())
            .collect();
        for _ in 0..2 {
            let outputs = GpuPreparedComponents::analyze_resident_group(prepared.iter_mut()).unwrap();
            for (output, mesh) in outputs.into_iter().zip(&meshes) {
                let cpu = MeshComponents::analyze(mesh, connectivity);
                let gpu = pollster::block_on(output.download()).unwrap();
                assert_eq!(gpu.triangle_components, cpu.triangle_components(), "{connectivity:?}");
                assert_eq!(gpu.component_count(), cpu.component_count(), "{connectivity:?}");
                for (component, &size) in gpu.component_sizes.iter().enumerate() {
                    assert_eq!(Some(size as usize), cpu.triangle_count(component));
                }
            }
        }
    }
}
