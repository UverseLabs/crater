#![cfg(all(feature = "gpu-core", windows))]
//! The mesh-query kernels (closest point, signed distance, rays, refit) must
//! compile through D3D12's FXC, which rejects barriers in control flow that
//! Vulkan accepts (browsers on Windows reach the same compilers).
#[test]
fn mesh_query_kernels_compile_on_dx12() {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::DX12;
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
    let even_odd_ties = vec![("SOURCE_TIES", 1.0)];
    let shaders: [(&str, Vec<(&str, Vec<(&str, f64)>)>); 6] = [
        (
            "src/shaders/gpu_mesh_raycast.wgsl",
            vec![("first_hits", vec![]), ("first_hits_split", vec![])],
        ),
        (
            "src/shaders/gpu_mesh_query.wgsl",
            vec![
                ("closest_projections", vec![]),
                ("closest_projections", vec![("SIGNED", 1.0)]),
                ("closest_projections", vec![("SOURCE_TIES", 1.0)]),
                ("closest_projections", vec![("SIGNED", 1.0), ("SOURCE_TIES", 1.0)]),
                ("closest_projections_coop", vec![]),
                ("closest_projections_coop", vec![("SIGNED", 1.0)]),
                ("closest_projections_coop", vec![("SOURCE_TIES", 1.0)]),
                ("closest_projections_coop", vec![("SIGNED", 1.0), ("SOURCE_TIES", 1.0)]),
                // The ICP warm start (`warm_closest_pipelines`).
                ("closest_projections", vec![("WARM_START", 1.0)]),
                ("closest_projections", vec![("SOURCE_TIES", 1.0), ("WARM_START", 1.0)]),
                ("closest_projections_coop", vec![("WARM_START", 1.0)]),
                ("closest_projections_coop", vec![("SOURCE_TIES", 1.0), ("WARM_START", 1.0)]),
                ("closest_projections_coop_even_odd", vec![]),
                ("closest_projections_coop_even_odd", even_odd_ties.clone()),
            ],
        ),
        // The forced-fallback test variant (`CRATER_FORCE_QUERY_FALLBACK`).
        (
            "src/shaders/gpu_mesh_query.wgsl#force",
            vec![
                ("closest_projections_coop", vec![]),
                ("closest_projections_coop_even_odd", even_odd_ties),
            ],
        ),
        (
            "src/shaders/gpu_mesh_refit.wgsl",
            vec![("refit_level", vec![]), ("refit_level_run", vec![])],
        ),
        // Exact EvenOdd parity and NonZero winding signs.
        (
            "src/shaders/gpu_mesh_parity.wgsl",
            vec![
                ("exact_signs_coop", vec![("WINDING", 0.0)]),
                ("exact_signs_coop", vec![("WINDING", 1.0)]),
            ],
        ),
        // Host-decided exact signs scattered into the resident rows.
        (
            "src/shaders/gpu_mesh_sign_fix.wgsl",
            vec![("apply_sign_fixes", vec![])],
        ),
    ];
    for (path, entries) in shaders {
        let (path, force) = match path.strip_suffix("#force") {
            Some(path) => (path, true),
            None => (path, false),
        };
        let mut source = std::fs::read_to_string(path).unwrap();
        if force {
            source = source.replace(
                "const FORCE_FALLBACK: bool = false;",
                "const FORCE_FALLBACK: bool = true;",
            );
        }
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        for (entry, constants) in entries {
            let _ = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                },
                cache: None,
            });
        }
    }
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let errors = errors.lock().unwrap();
    assert!(errors.is_empty(), "{errors:?}");
}
