#![cfg(all(feature = "gpu-core", target_endian = "little", not(target_arch = "wasm32")))]

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_ply_export::GpuPlyError;
use crater::mesh_io::{export_mesh, MeshExportOptions, MeshFileFormat};
use crater::{Mesh, MeshAttributes, primitives};

#[test]
fn binary_ply_file_report_and_limits_match_cpu() {
    pollster::block_on(async {
        let requested = if std::env::var_os("CRATER_DX12_TEST_BACKENDS").is_some() {
            GpuMeshDevice::request_with_backends(wgpu::Backends::DX12).await
        } else {
            GpuMeshDevice::request().await
        };
        let device = match requested {
            Ok(device) => device,
            Err(GpuMeshAssetError::AdapterUnavailable) => return,
            Err(error) => panic!("unexpected GPU initialization failure: {error}"),
        };
        eprintln!("Testing complete binary PLY on {} ({:?})", device.adapter_name(), device.adapter_backend());
        let exporter = device.ply_exporter().await.unwrap();
        let format = MeshFileFormat::PlyBinaryLittleEndian;
        let options = MeshExportOptions::default();
        let awkward = Mesh::new(vec![
            [-0.0, f32::from_bits(1), f32::MAX], [1.0, 0.0, 0.0], [0.0, -2.0, -0.0],
        ], vec![[2, 0, 1], [1, 1, 1], [2, 0, 1]]).unwrap();
        let mut retained = Vec::new();
        for mesh in [awkward, primitives::cube(2.0).unwrap(), primitives::deformed_sphere(1.0, 24, 12).unwrap()] {
            let reference = export_mesh(&mesh, format, options).unwrap();
            let output = exporter.try_export_position_only(&mesh, options).await.unwrap().unwrap();
            assert_eq!(output.byte_len(), reference.bytes.len());
            for cut in [0, 1, 32, 127, 191, reference.bytes.len() - 1] {
                for working in [false, true] {
                    let mut bounded = options;
                    if working { bounded.limits.max_working_bytes = cut; }
                    else { bounded.limits.max_output_bytes = cut; }
                    let expected = export_mesh(&mesh, format, bounded).unwrap_err();
                    match exporter.try_export_position_only(&mesh, bounded).await {
                        Err(GpuPlyError::Export(error)) => assert_eq!(format!("{error:?}"), format!("{expected:?}")),
                        _ => panic!("missing bounded PLY export error"),
                    }
                }
            }
            retained.push((output, reference));
        }
        for (output, reference) in retained.into_iter().rev() {
            let emitted = output.download().await.unwrap();
            assert_eq!(emitted.bytes, reference.bytes);
            assert_eq!(emitted.report, reference.report);
        }
        let mesh = primitives::cube(1.0).unwrap();
        // For this fixture readback is the peak (file storage + staging + host Vec).
        let expected = export_mesh(&mesh, format, options).unwrap();
        let len = expected.bytes.len();
        let peak = 2 * (len.next_multiple_of(4) + 12) + len;
        for budget in [len, peak - 1, peak] {
            let mut bounded = options;
            bounded.limits.max_working_bytes = budget;
            assert_eq!(export_mesh(&mesh, format, bounded).unwrap(), expected);
            let candidate = exporter.try_export_position_only(&mesh, bounded).await.unwrap();
            assert_eq!(candidate.is_some(), budget == peak);
            if let Some(candidate) = candidate {
                assert_eq!(candidate.download().await.unwrap(), expected);
            }
        }
        let colored = Mesh::new_with_attributes(mesh.vertices().to_vec(), mesh.triangles().to_vec(),
            MeshAttributes { colors_0: Some(vec![[0.0; 4]; mesh.vertex_count()]), ..Default::default() }, None).unwrap();
        assert!(exporter.try_export_position_only(&colored, options).await.unwrap().is_none());
    });
}

#[cfg(windows)]
#[test]
fn binary_ply_shader_compiles_with_fxc() {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::DX12;
    descriptor.backend_options.dx12.shader_compiler = wgpu::Dx12Compiler::Fxc;
    let instance = wgpu::Instance::new(descriptor);
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        return;
    };
    let info = adapter.get_info();
    eprintln!("Compiling binary PLY with FXC on {} ({:?})", info.name, info.backend);
    let (device, _) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let errors = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("binary PLY on FXC"),
        source: wgpu::ShaderSource::Wgsl(include_str!("../src/shaders/gpu_ply_export.wgsl").into()),
    });
    let _pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("binary PLY on FXC"),
        layout: None,
        module: &shader,
        entry_point: Some("encode_ply"),
        compilation_options: Default::default(),
        cache: None,
    });
    assert!(pollster::block_on(errors.pop()).is_none());
}
