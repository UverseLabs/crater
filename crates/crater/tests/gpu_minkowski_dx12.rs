#![cfg(all(feature = "gpu-core", windows))]
//! The Minkowski kernels must compile through D3D12's FXC (browsers on
//! Windows reach the same compilers), with the override constants the host
//! sets.
#[test]
fn minkowski_kernels_compile_on_dx12() {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::DX12;
    let instance = wgpu::Instance::new(descriptor);
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("no dx12 adapter");
        return;
    };
    let (device, _queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let source = std::fs::read_to_string("src/shaders/gpu_minkowski.wgsl").unwrap();
    let errors = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = errors.clone();
    device.on_uncaptured_error(std::sync::Arc::new(move |e| {
        sink.lock().unwrap().push(e.to_string())
    }));
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    // Every variant `GpuConvexMinkowski` builds: extremes, the coarse
    // classification (2 tiles), the fine one (16 tiles), the indirect
    // arguments, the table insert and both rank histograms.
    let coarse = [("FACE_TILES", 2.0)];
    let fine = [("FACE_TILES", 16.0), ("FINE", 1.0)];
    let local = [("LOCAL_HISTOGRAM", 1.0)];
    for (entry, constants) in [
        ("extremes_partial", &[][..]),
        ("extremes_reduce", &[][..]),
        ("classify", &coarse[..]),
        ("classify", &fine[..]),
        ("fine_args", &[][..]),
        ("insert", &[][..]),
        ("rank", &[][..]),
        ("rank", &local[..]),
    ] {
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
