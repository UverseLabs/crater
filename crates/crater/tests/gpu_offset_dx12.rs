#![cfg(all(feature = "gpu-core", windows))]
//! The offset embedding kernels (box-pair search with the fused certified
//! pair screen, and the index-adjacent pair screen) must compile through
//! D3D12's FXC: browsers on Windows reach the same compilers.
#[test]
fn offset_embedding_kernels_compile_on_dx12() {
    // The module is the embedding shader with the pair screen appended, as
    // `gpu_offset.rs` builds it.
    let source = concat!(
        include_str!("../src/shaders/gpu_offset_embedding.wgsl"),
        include_str!("../src/shaders/gpu_offset_pair_filter.wgsl"),
        include_str!("../src/shaders/gpu_offset_pair_screen.wgsl"),
    );
    compile_offset_kernels_on_dx12(source, &["embedding_pairs", "adjacent_screen"]);
}

#[test]
fn certified_resident_surface_kernels_compile_on_dx12() {
    let source = concat!(
        include_str!("../src/shaders/gpu_softf64.wgsl"), "\n",
        include_str!("../src/shaders/gpu_offset_pair_filter.wgsl"), "\n",
        include_str!("../src/shaders/gpu_offset_resident.wgsl"), "\n",
        include_str!("../src/shaders/gpu_offset_volume_blocks.wgsl"),
    );
    compile_offset_kernels_on_dx12(source, &["positions", "triangle_terms", "classify", "volume", "summarize_volume", "volume_from_blocks"]);
}

fn compile_offset_kernels_on_dx12(source: &str, entries: &[&str]) {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::DX12;
    // FXC itself: Auto prefers DXC whenever dxcompiler.dll is on PATH.
    descriptor.backend_options.dx12.shader_compiler = wgpu::Dx12Compiler::Fxc;
    let instance = wgpu::Instance::new(descriptor);
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("no dx12 adapter");
        return;
    };
    eprintln!("DX12 FXC on {}", adapter.get_info().name);
    let (device, _queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let errors = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = errors.clone();
    device.on_uncaptured_error(std::sync::Arc::new(move |e| {
        sink.lock().unwrap().push(e.to_string())
    }));
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    for &entry in entries {
        let _ = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        eprintln!("compiled {entry}");
    }
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let errors = errors.lock().unwrap();
    assert!(errors.is_empty(), "{errors:?}");
}
