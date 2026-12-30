#![cfg(all(feature = "gpu-core", windows))]
//! The registration kernels (point-to-surface, similarity and point-to-plane
//! ICP) must compile through D3D12's FXC (browsers on Windows reach the same
//! compilers) with every override the host substitutes.
#[test]
fn registration_kernels_compile_on_dx12() {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::DX12;
    let instance = wgpu::Instance::new(descriptor);
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("no dx12 adapter");
        return;
    };
    let (device, _queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    // As the host assembles them: point-to-plane runs append the software
    // binary64 and the closest-triangle ties, the others the ties stub.
    let read = |name: &str| std::fs::read_to_string(format!("src/shaders/{name}")).unwrap();
    let registration = read("gpu_registration.wgsl");
    let rigid_source = [registration.clone(), read("gpu_registration_ties_stub.wgsl")].join("
");
    let plane_source = [
        registration,
        read("gpu_softf64.wgsl"),
        read("gpu_registration_ties.wgsl"),
    ]
    .join("
");
    let errors = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = errors.clone();
    device.on_uncaptured_error(std::sync::Arc::new(move |e| {
        sink.lock().unwrap().push(e.to_string())
    }));
    let module = |source: &str| {
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        })
    };
    let rigid_module = module(&rigid_source);
    let plane_module = module(&plane_source);
    let shared = [
        "transform_points",
        "moments_a",
        "reduce_a",
        "finish",
        "final_stats",
        "final_fused",
    ];
    let rigid = [
        "gate_keys",
        "moments_b",
        "solve",
        "residual_c",
        "iteration_fused",
    ];
    let plane = [
        "gate_keys_plane",
        "moments_b_plane",
        "solve_plane_pass",
        "residual_plane",
        "iteration_fused_plane",
        "plane_normals",
    ];
    // (SIMILARITY, PLANE) as the host combines them.
    for (similarity, point_to_plane) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)] {
        let kernels: &[&str] = if point_to_plane != 0.0 { &plane } else { &rigid };
        let module = if point_to_plane != 0.0 { &plane_module } else { &rigid_module };
        let mut entries: Vec<(&str, Vec<(&str, f64)>)> = Vec::new();
        for entry in shared.iter().chain(kernels.iter()) {
            entries.push((entry, Vec::new()));
        }
        for mode in [0.0, 1.0, 2.0] {
            entries.push(("select_init", vec![("MODE", mode)]));
        }
        for pass in 0..8 {
            entries.push(("histogram_pass", vec![("PASS", f64::from(pass))]));
            entries.push(("pick_pass", vec![("PASS", f64::from(pass))]));
        }
        // `CRATER_DX12_ENTRIES` (comma separated) narrows the entry
        // points, e.g. to time FXC on one kernel.
        let only = std::env::var("CRATER_DX12_ENTRIES").ok();
        for (entry, mut constants) in entries {
            if only
                .as_deref()
                .is_some_and(|only| !only.split(',').any(|name| name == entry))
            {
                continue;
            }
            constants.push(("SIMILARITY", similarity));
            constants.push(("PLANE", point_to_plane));
            let start = std::time::Instant::now();
            let _ = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                },
                cache: None,
            });
            eprintln!(
                "{entry} {constants:?}: {:.1} s",
                start.elapsed().as_secs_f64()
            );
        }
    }
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let errors = errors.lock().unwrap();
    assert!(errors.is_empty(), "{errors:?}");
}
