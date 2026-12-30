#![cfg(all(feature = "gpu-core", windows))]
//! The point-filter kernels (soft f64, block scans, bitonic radix ranking)
//! must compile through D3D12's FXC, which browsers on Windows reach too.
#[test]
fn point_filters_compile_on_dx12() {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::DX12;
    let instance = wgpu::Instance::new(descriptor);
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("no dx12 adapter");
        return;
    };
    let (device, _queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let source = format!(
        "{}{}",
        std::fs::read_to_string("src/shaders/gpu_softf64.wgsl").unwrap(),
        std::fs::read_to_string("src/shaders/gpu_point_filters.wgsl").unwrap()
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
    for entry in [
        "voxel_keys",
        "insert",
        "count_positions",
        "work_reduce",
        "heads",
        "scan_reduce",
        "scan_chunks",
        "scan_apply",
        "assign",
        "radix_hist",
        "radix_scatter",
        "row_offsets",
        "represent_voxels",
        "long_voxel_list",
        "represent_duplicates",
        "pack_download",
        "pack_rows",
        "pack_remap",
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
        eprintln!("{entry}: {:.1} s", start.elapsed().as_secs_f64());
    }
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let errors = errors.lock().unwrap();
    assert!(errors.is_empty(), "{errors:?}");
}
