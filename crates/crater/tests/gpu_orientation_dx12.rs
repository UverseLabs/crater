#![cfg(all(feature = "gpu-core", windows))]
//! Every orientation entry point must compile through D3D12's FXC (browsers
//! on Windows reach the same compiler), with the `positive` override both
//! on and off. FXC is forced: the default `Auto` would prefer DXC when
//! `dxcompiler.dll` is on PATH.

#[test]
fn orientation_kernels_compile_on_dx12() {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::DX12;
    descriptor.backend_options.dx12.shader_compiler = wgpu::Dx12Compiler::Fxc;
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
    let source = std::fs::read_to_string("src/shaders/gpu_orientation.wgsl").unwrap();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("orientation"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let entries = [
        "init",
        "union_edges",
        "flatten",
        "edge_flags",
        "accumulate",
        "count_roots",
        "scan_blocks",
        "rank_roots",
        "finalize",
    ];
    let mut compiled = 0;
    for positive in [1.0, 0.0] {
        for entry in entries {
            let _ = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[("positive", positive)],
                    ..Default::default()
                },
                cache: None,
            });
            compiled += 1;
        }
    }
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let errors = errors.lock().unwrap();
    assert!(errors.is_empty(), "FXC errors: {errors:#?}");
    assert_eq!(compiled, 18);
}
