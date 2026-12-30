#![cfg(all(feature = "gpu-core", windows))]
//! The surface-measurement and oriented-bounds kernels must compile through
//! D3D12's FXC (browsers on Windows reach the same compilers).
#[test]
fn measurement_and_oriented_bounds_kernels_compile_on_dx12() {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::DX12;
    let instance = wgpu::Instance::new(descriptor);
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("no dx12 adapter");
        return;
    };
    let (device, _queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let errors = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = errors.clone();
    device.on_uncaptured_error(std::sync::Arc::new(move |e| {
        sink.lock().unwrap().push(e.to_string())
    }));
    for (path, entries) in [
        (
            "src/shaders/gpu_measure.wgsl",
            &["partial_sums", "partial_sums_compact", "final_sums"][..],
        ),
        (
            "src/shaders/gpu_oriented_bounds.wgsl",
            &[
                "frame_volumes",
                "subset_bounds",
                "write_dispatch",
                "survivor_volumes",
                "select_frames",
            ][..],
        ),
    ] {
        let source = std::fs::read_to_string(path).unwrap();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(path),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        for entry in entries {
            let _ = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            });
        }
    }
    // Group combinations: one generated shader per member count.
    // (Four members fill the default eight storage bindings.)
    for count in [2, 3, 4] {
        let source = crater::gpu_measure::group_final_wgsl(count);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("group_final"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let _ = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("group_final"),
            layout: None,
            module: &module,
            entry_point: Some("group_final"),
            compilation_options: Default::default(),
            cache: None,
        });
    }
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let errors = errors.lock().unwrap();
    assert!(errors.is_empty(), "{errors:?}");
}
