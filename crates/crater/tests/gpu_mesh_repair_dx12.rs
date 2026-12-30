#![cfg(all(feature = "gpu-core", windows))]
//! Every mesh-repair kernel must compile through D3D12's FXC, which rejects
//! barriers under data-dependent loop bounds that Vulkan accepts (browsers
//! on Windows reach the same compilers).
#[test]
fn mesh_repair_compiles_on_dx12() {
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
    let source = std::fs::read_to_string("src/shaders/gpu_mesh_repair.wgsl").unwrap();
    let errors = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = errors.clone();
    device.on_uncaptured_error(std::sync::Arc::new(move |e| {
        sink.lock().unwrap().push(e.to_string())
    }));
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let entries = [
        "corner_insert",
        "edge_classify",
        "scan_local",
        "scan_add",
        "fan_scatter",
        "fan_check",
        "weld_insert",
        "weld_resolve",
        "duplicate_insert",
        "duplicate_resolve",
        "si_bounds",
        "si_cell",
        "grid_count",
        "grid_scatter",
        "grid_pairs",
    ];
    for entry in entries {
        let started = std::time::Instant::now();
        let _ = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        eprintln!("{entry}: {:?}", started.elapsed());
    }
    // The stitch remap kernel (its own module).
    let remap = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            std::fs::read_to_string("src/shaders/gpu_repair_remap.wgsl").unwrap().into(),
        ),
    });
    let started = std::time::Instant::now();
    let _ = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("remap_corners"),
        layout: None,
        module: &remap,
        entry_point: Some("remap_corners"),
        compilation_options: Default::default(),
        cache: None,
    });
    eprintln!("remap_corners: {:?}", started.elapsed());
    let started = std::time::Instant::now();
    let _ = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("unpack_triangles"),
        layout: None,
        module: &remap,
        entry_point: Some("unpack_triangles"),
        compilation_options: Default::default(),
        cache: None,
    });
    eprintln!("unpack_triangles: {:?}", started.elapsed());
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let errors = errors.lock().unwrap();
    assert!(errors.is_empty(), "{errors:?}");
}
