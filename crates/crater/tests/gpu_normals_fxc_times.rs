#![cfg(all(feature = "gpu-core", target_os = "windows"))]
//! Timing screen (ignored): how long D3D12's FXC takes for each exact
//! normal pipeline, one fresh device per pipeline. `CRATER_FXC_ENTRIES`
//! picks entry points (comma-separated).

#[test]
#[ignore = "timing screen; run with --ignored --nocapture"]
fn exact_normal_kernels_fxc_compile_times() {
    let source = std::fs::read_to_string("src/shaders/gpu_softf64.wgsl").unwrap()
        + &std::fs::read_to_string("src/shaders/gpu_normals_exact.wgsl").unwrap();
    let list = std::env::var("CRATER_FXC_ENTRIES").unwrap_or_else(|_| {
        "face_normals_exact,face_normals_soft_f32_exact,face_normals_f64_exact,\
         vertex_normals_area_guarded,vertex_normals_uniform_guarded,face_terms_area_exact,\
         face_terms_unit_exact,vertex_normals_from_terms_exact"
            .into()
    });
    for entry in list.split(',').map(str::trim) {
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
            label: Some(entry),
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let seconds = start.elapsed().as_secs_f64();
        let errors = errors.lock().unwrap();
        eprintln!(
            "fxc {entry}: {seconds:.3} s on {} {}",
            adapter.get_info().name,
            if errors.is_empty() {
                "ok".to_string()
            } else {
                format!("ERRORS {errors:?}")
            }
        );
        assert!(errors.is_empty(), "{entry}: {errors:?}");
    }
}
