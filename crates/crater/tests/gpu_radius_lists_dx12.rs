#![cfg(all(feature = "gpu-core", windows))]
//! The radius-list kernels must compile through D3D12's FXC, which rejects
//! barriers under data-dependent loop bounds that Vulkan accepts (browsers
//! on Windows reach the same compilers).
#[test]
fn radius_lists_compile_on_dx12() {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::DX12;
    // FXC itself: Auto prefers DXC whenever dxcompiler.dll is on PATH.
    descriptor.backend_options.dx12.shader_compiler = wgpu::Dx12Compiler::Fxc;
    let instance = wgpu::Instance::new(descriptor);
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("no dx12 adapter");
        return;
    };
    eprintln!("adapter {:?}", adapter.get_info().backend);
    let (device, _queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let source = std::fs::read_to_string("src/shaders/gpu_pointcloud_radius_lists.wgsl").unwrap();
    let errors = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = errors.clone();
    device.on_uncaptured_error(std::sync::Arc::new(move |e| {
        sink.lock().unwrap().push(e.to_string())
    }));
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    // Every entry point, with the override values the host uses (the long
    // rows at the WebGPU-default workgroup storage).
    let long = ("LONG_CAPACITY", 2048.0);
    let entries: [(&str, &[(&str, f64)]); 15] = [
        ("radius_list_counts", &[]),
        ("radius_list_fill", &[]),
        // The laid-out path's fill without the long rows, and their
        // cooperative fill.
        ("radius_list_fill", &[("FILL_LONG_LIMIT", 1024.0)]),
        ("radius_list_fill_long", &[]),
        ("radius_list_sort", &[]),
        ("radius_list_sort", &[("MEASURE", 1.0)]),
        ("radius_list_long", &[long]),
        // Both long-row classes (the short class at its own capacity).
        ("radius_list_long", &[long, ("LONG_CLASS", 1.0)]),
        ("radius_list_long", &[("LONG_CAPACITY", 1024.0), ("LONG_CLASS", 0.0)]),
        ("radius_list_compact", &[long]),
        ("radius_scan_local", &[]),
        ("radius_scan_blocks", &[("SCAN_CHUNKS", 2.0)]),
        ("radius_scan_add", &[]),
        ("radius_scan_local", &[("SCAN_WORDS", 1.0)]),
        ("radius_scan_blocks", &[("SCAN_CHUNKS", 2.0), ("SCAN_WORDS", 1.0)]),
    ];
    for (entry, constants) in entries {
        let _ = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants,
                ..Default::default()
            },
            cache: None,
        });
    }
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let errors = errors.lock().unwrap();
    assert!(errors.is_empty(), "{errors:?}");
}
