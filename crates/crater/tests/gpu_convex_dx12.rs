#![cfg(all(feature = "gpu-core", windows))]
//! The convex-hull kernels must compile through D3D12's FXC (browsers on
//! Windows reach the same compilers), with the override constants the host sets.
#[test]
fn convex_hull_kernels_compile_on_dx12() {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::DX12;
    let instance = wgpu::Instance::new(descriptor);
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("no dx12 adapter");
        return;
    };
    let (device, _queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let source = std::fs::read_to_string("src/shaders/gpu_convex_hull.wgsl").unwrap();
    let errors = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = errors.clone();
    device.on_uncaptured_error(std::sync::Arc::new(move |e| {
        sink.lock().unwrap().push(e.to_string())
    }));
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    // Every variant `GpuConvexHull` builds: coarse and fine extremes and
    // classification (the face count is a uniform, so one variant serves
    // every direction count). `classify_tiled`, compiled only for screens,
    // is timed by the ignored test below.
    let fine = [("FINE", 1.0)];
    for (entry, constants) in [
        ("extremes_partial", &[][..]),
        ("extremes_partial", &fine[..]),
        ("extremes_reduce", &[][..]),
        ("dedupe_insert", &[][..]),
        ("dedupe_list", &[][..]),
        ("classify", &[][..]),
        ("classify", &fine[..]),
    ] {
        let _ = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module: &module,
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

/// FXC compile time per pipeline (a fresh device each, so nothing is
/// reused): `cargo test --test gpu_convex_dx12 -- --ignored --nocapture`.
/// `CRATER_FXC_ENTRIES=classify,classify_tiled:16:fine` selects entries
/// (`name[:FACE_TILES][:fine]`).
#[test]
#[ignore = "timing screen"]
fn convex_hull_kernels_fxc_compile_times() {
    let source = std::fs::read_to_string("src/shaders/gpu_convex_hull.wgsl").unwrap();
    let list = std::env::var("CRATER_FXC_ENTRIES").unwrap_or_else(|_| {
        "extremes_partial,extremes_partial::fine,extremes_reduce,dedupe_insert,dedupe_list,         classify,classify::fine,classify_tiled:2,classify_tiled:16:fine"
            .into()
    });
    for item in list.split(',') {
        let mut parts = item.trim().split(':');
        let entry = parts.next().unwrap().to_string();
        let mut constants = Vec::new();
        if let Some(tiles) = parts.next().filter(|t| !t.is_empty()) {
            constants.push(("FACE_TILES", tiles.parse::<f64>().unwrap()));
        }
        if parts.next() == Some("fine") {
            constants.push(("FINE", 1.0));
        }
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = wgpu::Backends::DX12;
        let instance = wgpu::Instance::new(descriptor);
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
            eprintln!("no dx12 adapter");
            return;
        };
        let (device, _queue) =
            pollster::block_on(adapter.request_device(&Default::default())).unwrap();
        let errors = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = errors.clone();
        device.on_uncaptured_error(std::sync::Arc::new(move |e| {
            sink.lock().unwrap().push(e.to_string())
        }));
        let start = std::time::Instant::now();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.clone().into()),
        });
        let _pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(&entry),
            layout: None,
            module: &module,
            entry_point: Some(&entry),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &constants,
                ..Default::default()
            },
            cache: None,
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let seconds = start.elapsed().as_secs_f64();
        let errors = errors.lock().unwrap();
        eprintln!(
            "fxc {item}: {seconds:.3} s on {} {}",
            adapter.get_info().name,
            if errors.is_empty() { "ok".to_string() } else { format!("ERRORS {errors:?}") }
        );
        assert!(errors.is_empty(), "{item}: {errors:?}");
    }
}
