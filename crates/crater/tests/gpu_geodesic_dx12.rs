#![cfg(all(feature = "gpu-core", windows))]
//! The geodesic kernels must compile through D3D12's FXC (browsers on
//! Windows reach the same compilers): `relax` keeps its barriers in uniform
//! control flow, in a round loop bounded by the `INNER_ROUNDS` override
//! constant (substituted before FXC sees it). FXC compile time is printed
//! per entry point; `relax` must stay within a budget, since a browser
//! creates the pipeline synchronously.
#[test]
fn geodesic_kernels_compile_on_dx12() {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::DX12;
    let instance = wgpu::Instance::new(descriptor);
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("no dx12 adapter");
        return;
    };
    let (device, _queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let path = std::env::var("GEODESIC_DX12_SOURCE")
        .unwrap_or_else(|_| "src/shaders/gpu_geodesic.wgsl".into());
    let source = std::fs::read_to_string(path).unwrap();
    let errors = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = errors.clone();
    device.on_uncaptured_error(std::sync::Arc::new(move |e| {
        sink.lock().unwrap().push(e.to_string())
    }));
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    // Generous for a loaded machine; `relax` took ~11 s through FXC before
    // its round loop walked one edge list with a single f64 addition.
    let budget = std::time::Duration::from_secs(20);
    for entry in [
        "init_labels",
        "seed_sources",
        "prime",
        "relax",
        "publish",
        "finish",
        "pack_predecessors",
    ] {
        let start = std::time::Instant::now();
        let _ = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        let elapsed = start.elapsed();
        eprintln!("{entry}: {elapsed:?}");
        assert!(elapsed < budget, "{entry} took {elapsed:?} to compile through FXC");
    }
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let errors = errors.lock().unwrap();
    assert!(errors.is_empty(), "{errors:?}");
}
