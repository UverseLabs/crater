#![cfg(all(feature = "gpu-core", windows))]
//! The component, crease, adjacency and two-hop neighborhood kernels must
//! compile through D3D12's FXC (browsers on Windows reach the same
//! compiler), including the fused single-workgroup paths with barriers
//! between their stages. FXC is forced: the default `Auto` would prefer DXC
//! when `dxcompiler.dll` is on PATH.

/// Every variant of the neighborhood source the host builds: without and
/// with the merge scratch (the block between the markers is replaced).
fn neighborhood_sources() -> [String; 2] {
    let source = std::fs::read_to_string("src/shaders/gpu_neighborhood.wgsl")
        .unwrap()
        .replace("\r\n", "\n");
    let begin = source.find("// MERGE_SCRATCH_BEGIN").expect("scratch stub");
    let end_marker = "// MERGE_SCRATCH_END";
    let end = source.find(end_marker).expect("scratch stub") + end_marker.len();
    let scratch = format!(
        "{}{}{}",
        &source[..begin],
        "const MERGE_SCRATCH: u32 = 32u;
@group(0) @binding(9) var<storage, read_write> scratch: array<u32>;
fn scratch_store(index: u32, id: u32) { scratch[index] = id; }
fn scratch_load(index: u32) -> u32 { return scratch[index]; }",
        &source[end..]
    );
    [source, scratch]
}

#[test]
fn topology_kernels_compile_on_dx12() {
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
    let compile = |label: &str, source: String, entries: &[&str], constants: &[(&str, f64)]| {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        for entry in entries {
            let overrides = if matches!(*entry, "count" | "fill" | "small_all") {
                constants
            } else {
                &[]
            };
            let _ = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: overrides,
                    ..Default::default()
                },
                cache: None,
            });
        }
    };
    let shaders: [(&str, &[&str]); 4] = [
        (
            "src/shaders/gpu_components.wgsl",
            &[
                "init",
                "union_edges",
                "union_vertices",
                "flatten",
                "count_roots",
                "scan_blocks",
                "rank_roots",
                "relabel",
                "small_edges",
                "small_vertices",
            ],
        ),
        (
            "src/shaders/gpu_creases.wgsl",
            &[
                "flag_creases",
                "resolve_exact",
                "apply_fixups",
                "count_blocks",
                "scan_blocks",
                "scatter",
                "small_all",
            ],
        ),
        (
            "src/shaders/gpu_adjacency.wgsl",
            &[
                "emit",
                "digit_flags",
                "scan_blocks",
                "add_parents",
                "radix_scatter",
                "edge_flags",
                "finalize",
                "pack",
            ],
        ),
        (
            "src/shaders/gpu_adjacency_bucket.wgsl",
            &[
                "bucket_clear",
                "bucket_count",
                "bucket_scatter",
                "bucket_rank",
                "small_all",
            ],
        ),
    ];
    for (path, entries) in shaders {
        let mut source = std::fs::read_to_string(path).unwrap();
        // The crease shader is appended to the software binary64 library.
        if path.ends_with("gpu_creases.wgsl") {
            source = std::fs::read_to_string("src/shaders/gpu_softf64.wgsl").unwrap() + &source;
        }
        compile(path, source, entries, &[]);
    }
    let neighborhood_entries = [
        "init_status",
        "count",
        "scan_blocks",
        "scan_block_totals",
        "add_block_offsets",
        "finalize_status",
        "fill",
        "heavy_count",
        "heavy_fill",
        "small_all",
    ];
    for source in neighborhood_sources() {
        for local_heap in [0.0, 1.0] {
            compile(
                "src/shaders/gpu_neighborhood.wgsl",
                source.clone(),
                &neighborhood_entries,
                &[("use_local_heap", local_heap)],
            );
        }
    }
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let errors = errors.lock().unwrap();
    assert!(errors.is_empty(), "{errors:?}");
}
