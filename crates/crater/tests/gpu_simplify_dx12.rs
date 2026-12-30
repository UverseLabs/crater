#![cfg(all(feature = "gpu-core", windows))]
//! The simplification seeding kernels (soft f64 with square root) must
//! compile through D3D12's FXC, which browsers on Windows reach too.
#[test]
fn simplify_kernels_compile_on_dx12_fxc() {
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
    let fitted = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Surface links"),
        source: wgpu::ShaderSource::Wgsl(
            include_str!("../src/shaders/gpu_simplify_surface.wgsl").into(),
        ),
    });
    let source = format!(
        "{}{}",
        std::fs::read_to_string("src/shaders/gpu_softf64.wgsl").unwrap(),
        std::fs::read_to_string("src/shaders/gpu_simplify.wgsl").unwrap()
    );
    let errors = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = errors.clone();
    device.on_uncaptured_error(std::sync::Arc::new(move |e| {
        sink.lock().unwrap().push(e.to_string())
    }));
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    for (entry, module) in [
        ("vertex_quadrics", &module),
        ("edge_costs", &module),
        ("surface_links", &fitted),
    ] {
        let start = std::time::Instant::now();
        let _ = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        eprintln!("{entry}: {:.1} s", start.elapsed().as_secs_f64());
    }
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let errors = errors.lock().unwrap();
    assert!(errors.is_empty(), "{errors:?}");
}
