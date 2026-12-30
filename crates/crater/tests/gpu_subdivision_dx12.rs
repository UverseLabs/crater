#![cfg(all(feature = "gpu-core", windows))]
//! The midpoint and Loop subdivision kernels must compile through D3D12's
//! FXC (browsers on Windows reach the same compilers).
#[test]
fn subdivision_kernels_compile_on_dx12() {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::DX12;
    let instance = wgpu::Instance::new(descriptor);
    // `CRATER_AUDIT_WARP` compiles on the WARP software adapter instead.
    let options = wgpu::RequestAdapterOptions {
        force_fallback_adapter: std::env::var_os("CRATER_AUDIT_WARP").is_some(),
        ..Default::default()
    };
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&options)) else {
        eprintln!("no dx12 adapter");
        return;
    };
    let (device, _queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let errors = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = errors.clone();
    device.on_uncaptured_error(std::sync::Arc::new(move |e| {
        sink.lock().unwrap().push(e.to_string())
    }));
    let read = |name: &str| std::fs::read_to_string(format!("src/shaders/{name}")).unwrap();
    let common = read("gpu_softf64.wgsl") + "\n" + &read("gpu_loop_subdivision_common.wgsl");
    let kernels = [
        (read("gpu_midpoint_subdivision_vertices.wgsl"), "subdivide_vertices"),
        (read("gpu_midpoint_subdivision_frames.wgsl"), "subdivide_frames"),
        (read("gpu_midpoint_subdivision_channels.wgsl"), "subdivide_channels"),
        (read("gpu_midpoint_subdivision_triangles.wgsl"), "subdivide_triangles"),
        (
            format!("{common}{}", read("gpu_loop_subdivision_vertices.wgsl")),
            "loop_vertices",
        ),
        (
            format!("{common}{}", read("gpu_loop_subdivision_frames.wgsl")),
            "loop_frames",
        ),
        (
            format!("{common}{}", read("gpu_loop_subdivision_frames.wgsl")),
            "loop_frames_finish",
        ),
        (
            format!("{common}{}", read("gpu_loop_subdivision_channels.wgsl")),
            "loop_channels",
        ),
    ];
    for (source, entry) in &kernels {
        let started = std::time::Instant::now();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(entry),
            source: wgpu::ShaderSource::Wgsl(source.as_str().into()),
        });
        let _ = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        eprintln!("{entry}: {:.2?}", started.elapsed());
    }
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let errors = errors.lock().unwrap();
    assert!(errors.is_empty(), "{errors:?}");
}
