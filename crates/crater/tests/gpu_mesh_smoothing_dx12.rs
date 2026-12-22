#![cfg(all(feature = "gpu", windows))]
//! The mesh smoothing kernels and the encoded download's (a workgroup scan)
//! must compile through D3D12's FXC, which rejects barriers under
//! data-dependent loop bounds that Vulkan accepts (browsers on Windows reach
//! the same compilers).
#[test]
fn mesh_smoothing_compiles_on_dx12() {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::DX12;
    let instance = wgpu::Instance::new(descriptor);
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("no dx12 adapter");
        return;
    };
    eprintln!("adapter {:?}", adapter.get_info().backend);
    let (device, _queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let sources = [
        std::fs::read_to_string("src/shaders/gpu_mesh_smoothing.wgsl").unwrap(),
        std::fs::read_to_string("src/shaders/gpu_smoothing_encode.wgsl").unwrap(),
    ];
    let errors = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = errors.clone();
    device.on_uncaptured_error(std::sync::Arc::new(move |e| {
        sink.lock().unwrap().push(e.to_string())
    }));
    let [smoothing, encode] = sources.map(|source| {
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        })
    });
    // Every entry point, with the override values the host uses.
    let entries: [(&wgpu::ShaderModule, &str, &[(&str, f64)]); 5] = [
        (&smoothing, "smooth_pass", &[("REVERSE", 0.0)]),
        (&smoothing, "smooth_pass", &[("REVERSE", 1.0)]),
        (&smoothing, "check_iteration", &[]),
        (&smoothing, "pack_positions", &[]),
        (&encode, "encode_positions", &[]),
    ];
    for (module, entry, constants) in entries {
        let _ = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module,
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
