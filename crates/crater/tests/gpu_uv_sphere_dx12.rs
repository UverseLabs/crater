#![cfg(feature = "gpu-core")]

use crater::{gpu_asset::GpuMeshDevice, gpu_primitives::GpuSphereError, primitives::uv_sphere};

// Run under the shared GPU lock. Request an explicit hardware backend.
#[test]
fn resident_uv_sphere_matches_released_mesh() {
    let backends = if std::env::var_os("CRATER_DX12_TEST_BACKENDS").is_some() {
        wgpu::Backends::DX12
    } else if cfg!(target_os = "macos") {
        wgpu::Backends::METAL
    } else {
        wgpu::Backends::VULKAN
    };
    pollster::block_on(async {
        let device = GpuMeshDevice::request_with_backends(backends).await.unwrap();
        let generator = device.sphere_generator().await.unwrap();
        for radius in [0.0, -0.0, 1.0, -2.5, f32::MAX, f32::MIN_POSITIVE, f32::from_bits(1), f32::from_bits(0x807f_ffff)] {
            for (segments, rings) in [(0, 0), (3, 4), (17, 11), (32, 16), (160, 96)] {
                let reference = uv_sphere(radius, segments, rings).unwrap();
                let output = generator.uv_sphere(radius, segments, rings).await.unwrap();
                assert_eq!(output.position_buffer().size(), reference.vertex_count() as u64 * 12);
                assert_eq!(output.index_buffer().size(), reference.triangle_count() as u64 * 12);
                let downloaded = output.download().await.unwrap();
                assert_eq!(bytemuck::cast_slice::<_, u8>(reference.vertices()), bytemuck::cast_slice::<_, u8>(downloaded.vertices()));
                assert_eq!(reference.triangles(), downloaded.triangles());
                assert_eq!(reference.fingerprint(), downloaded.fingerprint());
            }
        }
        for radius in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            assert!(matches!(generator.uv_sphere(radius, 5, 4).await, Err(GpuSphereError::Mesh(crater::Error::NonFiniteVertex { index: 0 }))));
        }
        for dims in [(u32::MAX, u32::MAX), (u32::MAX / 6 + 1, 2)] {
            assert!(matches!(
                generator.uv_sphere(1.0, dims.0, dims.1).await,
                Err(GpuSphereError::Device(crater::gpu_asset::GpuMeshAssetError::IndexCapacity))
            ));
        }
    });
}
