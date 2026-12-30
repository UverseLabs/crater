#![cfg(all(feature = "gpu-core", target_os = "windows"))]
//! The exact face and area/uniform vertex normal kernels through D3D12 (which
//! browsers on Windows reach): FXC must compile them, and the bits must
//! survive D3D12's subnormal flushing and `mad` handling, on the hardware
//! adapter (and on WARP, ignored: see below).

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::{Mesh, VertexNormalWeighting, face_normals, primitives, vertex_normals};

fn soup(scale: f32) -> Mesh {
    let base: [[f32; 3]; 8] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.25],
        [0.5, 1.0e-5, 0.0],
        [1.0, 3.0e-9, 1.0e-9],
        [0.5, 0.5, 3.0],
        [2.0, 0.0, 0.0],
    ];
    let vertices = base.iter().map(|p| p.map(|x| x * scale)).collect();
    let triangles = vec![
        [0, 1, 2],
        [0, 2, 3],
        [0, 1, 4],
        [0, 1, 5],
        [1, 0, 5],
        [0, 1, 6],
        [0, 1, 7],
        [0, 0, 1],
        [4, 5, 6],
    ];
    Mesh::new(vertices, triangles).unwrap()
}

fn same(expected: &[[f32; 3]], actual: &[[f32; 3]]) -> bool {
    expected.len() == actual.len()
        && expected
            .iter()
            .zip(actual)
            .all(|(e, a)| e.map(f32::to_bits) == a.map(f32::to_bits))
}

fn check(device: &GpuMeshDevice, label: &str) {
    let meshes = [
        ("unit", soup(1.0)),
        ("tiny", soup(1.0e-19)),
        ("subnormal", soup(1.0e-39)),
        ("large", soup(1.0e20)),
        ("sphere", primitives::deformed_sphere(1.0, 64, 40).unwrap()),
    ];
    for (index, (name, mesh)) in meshes.iter().enumerate() {
        let mut asset = device.prepare_mesh(mesh).unwrap();
        let started = std::time::Instant::now();
        let face =
            pollster::block_on(asset.compute_face_normals_resident().unwrap().download()).unwrap();
        if index == 0 {
            // The first call builds the pipeline (FXC compiles it).
            eprintln!("{label}: first face normals {:?}", started.elapsed());
        }
        assert!(same(&face_normals(mesh), &face), "{label} {name} face");
        let started = std::time::Instant::now();
        let area = pollster::block_on(asset.compute_vertex_normals_resident().unwrap().download())
            .unwrap();
        if index == 0 {
            eprintln!("{label}: first area vertex normals {:?}", started.elapsed());
        }
        assert!(
            same(&vertex_normals(mesh, VertexNormalWeighting::Area), &area),
            "{label} {name} area"
        );
        let started = std::time::Instant::now();
        let uniform = pollster::block_on(
            asset
                .compute_uniform_vertex_normals_resident()
                .unwrap()
                .download(),
        )
        .unwrap();
        assert!(
            same(
                &vertex_normals(mesh, VertexNormalWeighting::Uniform),
                &uniform
            ),
            "{label} {name} uniform"
        );
        if index == 0 {
            eprintln!(
                "{label}: first uniform vertex normals {:?}",
                started.elapsed()
            );
        }
    }
}

#[test]
fn exact_normals_keep_their_bits_on_dx12_hardware() {
    let started = std::time::Instant::now();
    let device = pollster::block_on(GpuMeshDevice::request_with_backends(wgpu::Backends::DX12));
    eprintln!("dx12: device {:?}", started.elapsed());
    match device {
        Ok(device) => check(&device, "dx12"),
        Err(GpuMeshAssetError::AdapterUnavailable) => eprintln!("no D3D12 adapter"),
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

// On this machine the WARP process exits with STATUS_HEAP_CORRUPTION
// (0xC0000374) inside WARP at the first face-normal dispatch, after the
// device is created; the same class as the WARP access violation noted in
// `gpu_deformation_dx12`. The exact pipelines themselves build on WARP
// (about 40 s); the vertex kernels run but return zeros. WARP also fails the
// software binary64 unit kernel of `gpu_softf64` (garbage words, also with
// the `cd2aacc7` version of `gpu_softf64.wgsl`), while D3D12 hardware and
// Vulkan pass it and every normal kernel bit for bit: a WARP fault, not one
// of these kernels (WGSL indexing is bounds-checked). Open issue; run with
// `--ignored` to retry.
#[test]
#[ignore = "WARP exits with heap corruption on this machine (open issue)"]
fn exact_normals_keep_their_bits_on_warp() {
    let started = std::time::Instant::now();
    let device = pollster::block_on(GpuMeshDevice::request_fallback_with_backends(
        wgpu::Backends::DX12,
    ));
    eprintln!("warp: device {:?}", started.elapsed());
    match device {
        Ok(device) => check(&device, "warp"),
        Err(GpuMeshAssetError::AdapterUnavailable) => eprintln!("no WARP adapter"),
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}
