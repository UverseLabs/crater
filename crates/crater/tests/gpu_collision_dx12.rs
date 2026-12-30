#![cfg(all(feature = "gpu-core", windows))]
//! The collision candidate kernel (with its contact certificate) must
//! compile through D3D12's FXC (browsers on Windows reach the same
//! compilers).
#[test]
fn collision_kernel_compiles_on_dx12() {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::DX12;
    // FXC itself: Auto prefers DXC whenever dxcompiler.dll is on PATH.
    descriptor.backend_options.dx12.shader_compiler = wgpu::Dx12Compiler::Fxc;
    let instance = wgpu::Instance::new(descriptor);
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("no dx12 adapter");
        return;
    };
    let (device, _queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let source = std::fs::read_to_string("src/shaders/gpu_collision.wgsl").unwrap();
    let errors = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = errors.clone();
    device.on_uncaptured_error(std::sync::Arc::new(move |e| {
        sink.lock().unwrap().push(e.to_string())
    }));
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let _ = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("candidates"),
        layout: None,
        module: &module,
        entry_point: Some("candidates"),
        compilation_options: Default::default(),
        cache: None,
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let errors = errors.lock().unwrap();
    assert!(errors.is_empty(), "{errors:?}");
}

/// The certified pairs on a D3D12 device (subnormal flushing, `mad`) still
/// give the CPU's exact pair list.
#[test]
fn collision_pairs_equal_cpu_on_dx12() {
    use crater::gpu_asset::GpuMeshDevice;
    use crater::{CollisionOptions, Mat4, Mesh, MeshCollider, Quat, Vec3, primitives};
    let Ok(device) = pollster::block_on(GpuMeshDevice::request_with_backends(
        wgpu::Backends::DX12,
    )) else {
        eprintln!("no dx12 device");
        return;
    };
    let sphere = primitives::deformed_sphere(1.0, 96, 64).unwrap();
    let shifted = |offset: [f32; 3]| {
        Mesh::new(
            sphere
                .vertices()
                .iter()
                .map(|&[x, y, z]| [x + offset[0], y + offset[1], z + offset[2]])
                .collect(),
            sphere.triangles().to_vec(),
        )
        .unwrap()
    };
    let cases = [
        (sphere.clone(), shifted([0.9, 0.2, 0.1])),
        (shifted([1000.0, -500.0, 250.0]), shifted([1000.9, -499.8, 250.1])),
        (sphere.clone(), shifted([1.999, 0.0, 0.0])),
    ];
    let moved = Mat4::from_scale_rotation_translation(
        Vec3::splat(1.1),
        Quat::from_rotation_y(0.3),
        Vec3::new(0.2, -0.1, 0.05),
    );
    for (a_mesh, b_mesh) in &cases {
        let a = MeshCollider::new(a_mesh);
        let b = MeshCollider::new(b_mesh);
        let mut prepared = device.prepare_collision(&a, &b).unwrap();
        for transform in [Mat4::IDENTITY, moved] {
            let options = CollisionOptions::default();
            let (a_instance, b_instance) = (a.identity(), b.instance(transform).unwrap());
            let cpu = a_instance.colliding_pairs(b_instance, options);
            let gpu = pollster::block_on(prepared.colliding_pairs(a_instance, b_instance, options))
                .unwrap();
            assert_eq!(gpu, cpu);
        }
    }
}
