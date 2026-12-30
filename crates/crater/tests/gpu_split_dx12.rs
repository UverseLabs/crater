#![cfg(all(feature = "gpu-core", windows))]
//! The plane-split kernels must compile through D3D12's FXC (browsers on
//! Windows reach the same compilers).
#[test]
fn plane_split_kernels_compile_on_dx12_fxc() {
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
    let plane = std::fs::read_to_string("src/shaders/gpu_split_plane.wgsl").unwrap();
    // For both sides at once.
    let meshes = concat!(
        include_str!("../src/shaders/gpu_softf64.wgsl"),
        "\n",
        include_str!("../src/shaders/gpu_split_meshes.wgsl"),
        "\n",
        include_str!("../src/shaders/gpu_split_contour.wgsl"),
    );
    let errors = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = errors.clone();
    device.on_uncaptured_error(std::sync::Arc::new(move |e| {
        sink.lock().unwrap().push(e.to_string())
    }));
    let [plane, meshes] = [plane, meshes.to_owned()].map(|source| {
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        })
    });
    for (module, entry) in [
        (&plane, "classify_vertices"),
        (&plane, "classify_triangles"),
        (&plane, "count_blocks"),
        (&plane, "scan_blocks"),
        (&plane, "scatter"),
        (&meshes, "vertex_distance"),
        (&meshes, "clip"),
        (&meshes, "crossings"),
        (&meshes, "count"),
        (&meshes, "group_scan"),
        (&meshes, "scatter_vertices"),
        (&meshes, "scatter_faces"),
        (&meshes, "graph_diagnostics"),
        (&meshes, "graph_offsets"),
        (&meshes, "graph_scan"),
        (&meshes, "graph_points"),
        (&meshes, "graph_segments"),
        (&meshes, "graph_neighbors"),
        (&meshes, "graph_trails"),
    ] {
        let _ = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
    }
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let errors = errors.lock().unwrap();
    assert!(errors.is_empty(), "{errors:?}");
}
