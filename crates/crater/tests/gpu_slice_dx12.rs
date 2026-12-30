#![cfg(all(feature = "gpu-core", windows))]
//! The plane-slice kernels must compile through D3D12's FXC (browsers on
//! Windows reach the same compilers).
#[test]
fn plane_slice_kernels_compile_on_dx12() {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::DX12;
    descriptor.backend_options.dx12.shader_compiler = wgpu::Dx12Compiler::Fxc;
    let instance = wgpu::Instance::new(descriptor);
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
        .expect("the DX12/FXC gate requires an adapter; a skip is not a pass");
    eprintln!("Plane slice DX12 compiler=FXC adapter={:?}", adapter.get_info());
    let (device, _queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let errors = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = errors.clone();
    device.on_uncaptured_error(std::sync::Arc::new(move |e| {
        sink.lock().unwrap().push(e.to_string())
    }));
    let shaders: [(&str, &[&str]); 2] = [
        (
            "src/shaders/gpu_slice_plane.wgsl",
            &[
                "classify_vertices",
                "classify_triangles",
                "scatter",
                "vertex_bounds",
                "triangle_bounds",
            ],
        ),
        (
            "src/shaders/gpu_slice_topology.wgsl",
            &[
                "sort_local",
                "sort_merge_runs",
                "topo_points",
                "topo_segments",
            ],
        ),
    ];
    for (path, entries) in shaders {
        let source = std::fs::read_to_string(path).unwrap();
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
        }
    }
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let errors = errors.lock().unwrap();
    assert!(errors.is_empty(), "{errors:?}");
}
