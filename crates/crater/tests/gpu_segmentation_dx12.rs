#![cfg(all(feature = "gpu-core", windows))]
//! Every segmentation kernel must compile through D3D12's FXC (browsers on
//! Windows reach the same compiler). FXC is forced: the default `Auto` would
//! prefer DXC when `dxcompiler.dll` is on PATH.

#[test]
fn segmentation_kernels_compile_on_dx12_fxc() {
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
    let source = std::fs::read_to_string("src/shaders/gpu_segmentation.wgsl").unwrap();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("segmentation"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    for entry in [
        "face_frames",
        "shading_frames",
        "init_parent",
        "classify_union",
        "classify_neighbors",
        "union_states",
        "fixup_states",
        "fixup_neighbors",
        "init_bfs",
        "seed_init",
        "expand",
        "expand_local",
        "union_seeded",
        "flatten",
        "flatten_seeded",
        "count_roots",
        "scan_blocks",
        "rank_roots",
        "relabel",
        "pack",
    ] {
        let _ = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
    }
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let errors = errors.lock().unwrap();
    assert!(errors.is_empty(), "{errors:?}");
}
