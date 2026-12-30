#![cfg(feature = "gpu-core")]
//! Independent Wave 13 adversarial probes. Run native and with
//! CRATER_GPU_LIMITS=webgpu-default; raw merge additionally on DX12/WARP.

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_slice::{GpuResidentPlaneSlice, GpuSliceError};
use crater::{Mesh, SliceOptions, SlicePlane, primitives, slice_plane};

fn probe_backend() -> wgpu::Backends {
    match std::env::var("W13_SLICE_PROBE_BACKEND").as_deref() {
        Ok("dx12") | Ok("warp") => wgpu::Backends::DX12,
        _ if cfg!(target_os = "macos") => wgpu::Backends::METAL,
        _ => wgpu::Backends::VULKAN,
    }
}

fn initialized_buffer(
    device: &wgpu::Device,
    label: &str,
    words: &[u32],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (words.len() * 4) as u64,
        usage,
        mapped_at_creation: true,
    });
    {
        let mut mapped = buffer.slice(..).get_mapped_range_mut().unwrap();
        mapped.copy_from_slice(bytemuck::cast_slice(words));
    }
    buffer.unmap();
    buffer
}

fn read_words(device: &wgpu::Device, readback: &wgpu::Buffer) -> Vec<u32> {
    let (sender, receiver) = std::sync::mpsc::channel();
    readback.slice(..).map_async(wgpu::MapMode::Read, move |result| {
        sender.send(result).unwrap();
    });
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    receiver.recv().unwrap().unwrap();
    let words = {
        let mapped = readback.slice(..).get_mapped_range().unwrap();
        bytemuck::cast_slice::<u8, u32>(&mapped).to_vec()
    };
    readback.unmap();
    words
}

fn sort_key(value: &[u32; 4]) -> (u32, u32, u32) {
    (value[0], value[1], value[2])
}

#[test]
fn w13_merge_ranges_preserve_stable_rank_and_point_flags() {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = probe_backend();
    if descriptor.backends == wgpu::Backends::DX12 {
        descriptor.backend_options.dx12.shader_compiler = wgpu::Dx12Compiler::Fxc;
        eprintln!("W13 raw merge DX12 compiler=FXC");
    }
    let instance = wgpu::Instance::new(descriptor);
    let warp = std::env::var("W13_SLICE_PROBE_BACKEND").as_deref() == Ok("warp");
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        force_fallback_adapter: warp,
        ..Default::default()
    })).expect("the requested backend must have an adapter; a skip is not a gate");
    let info = adapter.get_info();
    eprintln!("W13 raw merge adapter: {info:?}");
    if warp {
        assert_eq!(info.device_type, wgpu::DeviceType::Cpu, "WARP must be software");
    }
    // Request defaults even when the adapter supports larger native limits.
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    assert_eq!(device.limits().max_storage_buffers_per_shader_stage, 8);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("W13 raw range-prune merge probe"),
        source: wgpu::ShaderSource::Wgsl(
            include_str!("../src/shaders/gpu_slice_topology.wgsl").into(),
        ),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("sort_merge_runs"),
        layout: None,
        module: &module,
        entry_point: Some("sort_merge_runs"),
        compilation_options: Default::default(),
        cache: None,
    });
    let layout = pipeline.get_bind_group_layout(0);
    // 1/2/4/8 runs exercise partial FAN_IN groups; 32 needs a second level.
    for runs in [1_usize, 2, 4, 8, 16, 32] {
        for pattern in 0..5 {
            let capacity = runs * 1024;
            eprintln!("W13 raw capacity={capacity} pattern={pattern} merge=original");
            let mut original = Vec::with_capacity(capacity);
            let mut real_count = 0_usize;
            for run_index in 0..runs {
                let real = match pattern {
                    0 => 1024,
                    1 => [0, 2, 1022][run_index % 3],
                    2 => (run_index * 172 + 510) % 1026,
                    3 => if run_index + 1 == runs { 0 } else { 1024 },
                    _ => 0,
                };
                real_count += real;
                for j in 0..1024 {
                    let id = (run_index * 1024 + j) as u32;
                    let record = if j < real {
                        let (a, b) = match pattern {
                            0 => ((run_index * 4096 + j / 2) as u32, 1_000_000),
                            1 => (((runs - run_index) * 4096 + j / 2) as u32, 2_000_000),
                            2 => (((j * 37 + run_index * 13) % 31) as u32,
                                  32 + ((j * 11 + run_index) % 17) as u32),
                            _ => (7, 11),
                        };
                        // Include all four combinations of direction/smaller bits.
                        [a, b, id | ((id % 4) << 30), id]
                    } else {
                        // .w is deliberately distinct: the comparator ignores it,
                        // so this proves stable order for identical sentinel keys.
                        [u32::MAX, u32::MAX, u32::MAX, id]
                    };
                    original.push(record);
                }
            }
            assert_eq!(real_count % 2, 0);
            for chunk in original.chunks_mut(1024) {
                chunk.sort_by_key(sort_key);
            }
            let mut source = original;
            let mut run = 1024_usize;
            loop {
                let last = run * 16 >= capacity;
                let mut expected = source.clone();
                for group in expected.chunks_mut(run * 16) {
                    group.sort_by_key(sort_key);
                }
                let storage = wgpu::BufferUsages::STORAGE;
                let input = initialized_buffer(&device, "input", bytemuck::cast_slice(&source), storage);
                let output = initialized_buffer(&device, "output", &vec![0; capacity * 4],
                    storage | wgpu::BufferUsages::COPY_SRC);
                let counts = initialized_buffer(&device, "active count", &[(real_count / 2) as u32], storage);
                let blocks = initialized_buffer(&device, "point flags", &vec![0; capacity / 1024],
                    storage | wgpu::BufferUsages::COPY_SRC);
                let step = initialized_buffer(&device, "merge step", &[run as u32, u32::from(last)],
                    wgpu::BufferUsages::UNIFORM);
                let bindings = [(3, &counts), (4, &input), (6, &blocks), (13, &step), (14, &output)];
                let entries: Vec<_> = bindings.iter().map(|&(binding, buffer)| wgpu::BindGroupEntry {
                    binding, resource: buffer.as_entire_binding(),
                }).collect();
                let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("W13 raw merge bindings"), layout: &layout, entries: &entries,
                });
                let readback = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("W13 raw merge readback"),
                    size: (capacity * 16 + capacity / 1024 * 4) as u64,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                let mut encoder = device.create_command_encoder(&Default::default());
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&pipeline);
                    pass.set_bind_group(0, &bind_group, &[]);
                    pass.dispatch_workgroups((capacity / 256) as u32, 1, 1);
                }
                encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, (capacity * 16) as u64);
                encoder.copy_buffer_to_buffer(&blocks, 0, &readback, (capacity * 16) as u64,
                    (capacity / 1024 * 4) as u64);
                queue.submit([encoder.finish()]);
                let words = read_words(&device, &readback);
                let actual: &[[u32; 4]] = bytemuck::cast_slice(&words[..capacity * 4]);
                assert_eq!(actual, expected, "runs={runs}, pattern={pattern}, run={run}");
                let mut expected_blocks = vec![0_u32; capacity / 1024];
                if last {
                    for i in 0..real_count {
                        let repeated = i > 0 && expected[i][..2] == expected[i - 1][..2];
                        expected_blocks[i / 1024] += u32::from(!repeated)
                            | ((expected[i][2] >> 31) << 16);
                    }
                }
                assert_eq!(&words[capacity * 4..], expected_blocks,
                    "point flags: runs={runs}, pattern={pattern}, run={run}");
                source = expected;
                if last { break; }
                run *= 16;
            }
        }
    }
}

fn isolated_crossings(count: u32) -> Mesh {
    let mut vertices = Vec::with_capacity(count as usize * 3);
    let mut triangles = Vec::with_capacity(count as usize);
    for triangle in 0..count {
        let x = 1_000_000.0 + (triangle % 32) as f32 * 16.0;
        let y = (triangle / 32) as f32 * 16.0;
        let base = vertices.len() as u32;
        vertices.extend([[x, y, -8.0], [x + 2.0, y, 8.0], [x, y + 2.0, -8.0]]);
        triangles.push(if triangle % 2 == 0 {
            [base, base + 1, base + 2]
        } else {
            [base + 2, base + 1, base]
        });
    }
    // Reverse face order while keeping vertex keys: disjoint merge ranges
    // then run in the opposite direction to the original triangle order.
    triangles.reverse();
    Mesh::new(vertices, triangles).unwrap()
}

#[test]
fn w13_deferred_header_drop_reuse_and_fallback_match_exact_cpu() {
    let requested = if std::env::var("W13_SLICE_PROBE_BACKEND").as_deref() == Ok("warp") {
        pollster::block_on(GpuMeshDevice::request_fallback_with_backends(probe_backend()))
    } else {
        pollster::block_on(GpuMeshDevice::request_with_backends(probe_backend()))
    };
    let device = match requested {
        Ok(device) => device,
        Err(GpuMeshAssetError::AdapterUnavailable) => panic!("requested adapter unavailable"),
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    };
    eprintln!("W13 lifecycle adapter: {} ({:?})", device.adapter_name(), device.adapter_backend());
    let mesh = isolated_crossings(8193);
    let asset = device.prepare_mesh(&mesh).unwrap();
    let foreign = device.prepare_mesh(&mesh).unwrap();
    let options = SliceOptions::default();
    let plane = |z| SlicePlane::from_point_normal([0.0, 0.0, z], [-0.0, 0.0, 1.0]).unwrap();
    for threshold in [0, usize::MAX] {
        let mut slicer = device.prepare_plane_slicer(&asset).unwrap();
        slicer.set_topology_min_active(threshold);
        assert!(matches!(slicer.slice_resident_deferred(&foreign, plane(0.0), options),
            Err(GpuSliceError::ForeignAsset)));
        for tolerance in [-1.0, f64::NAN, f64::INFINITY] {
            let invalid = SliceOptions { tolerance, ..options };
            assert!(matches!(slicer.slice_resident_deferred(&asset, plane(0.0), invalid),
                Err(GpuSliceError::Slice(_))));
        }
        // The first header-only result has no crossings; the next grows from
        // an empty estimate to 8193 active triangles and exceeds its topology
        // capacity. The touching plane causes the exact CPU fallback.
        for (index, z) in [16.0, 0.0, -16.0, 0.0, 8.0, 0.0, 16.0, 0.0].into_iter().enumerate() {
            let current = plane(z);
            let expected = slice_plane(&mesh, current, options).unwrap();
            {
                let mut output = slicer.slice_resident_deferred(&asset, current, options).unwrap();
                assert!(!output.is_cpu_only());
                let counts = pollster::block_on(output.wait_resident()).unwrap();
                assert_eq!(counts, pollster::block_on(output.wait_resident()).unwrap());
                assert_eq!(counts.active_triangles + counts.negative_triangles + counts.positive_triangles,
                    mesh.triangle_count() as u32);
                if z.abs() == 16.0 { assert_eq!(counts.active_triangles, 0); }
                if z == 0.0 { assert_eq!(counts.active_triangles, mesh.triangle_count() as u32); }
                // Drop while state is still Pending; none of its records were
                // staged. A later output reuses the same device buffers.
            }
            let mut output = slicer.slice_resident_deferred(&asset, current, options).unwrap();
            if index % 2 == 0 {
                let counts = pollster::block_on(output.wait_resident()).unwrap();
                assert_eq!(counts, pollster::block_on(output.wait_retain()).unwrap());
                assert_eq!(counts, pollster::block_on(output.wait_resident()).unwrap());
            }
            assert_eq!(pollster::block_on(output.download()).unwrap(), expected,
                "deferred reuse threshold={threshold}, z={z}");
            let eager_active = pollster::block_on(slicer.slice_resident(&asset, current, options)
                .unwrap().download_active_triangles()).unwrap();
            let mut output = slicer.slice_resident_deferred(&asset, current, options).unwrap();
            pollster::block_on(output.wait_resident()).unwrap();
            let deferred_active = pollster::block_on(output.download_active_triangles()).unwrap();
            assert_eq!(deferred_active, eager_active, "active list threshold={threshold}, z={z}");
        }
    }
    // Mixed eager/deferred outputs from separate slicers may be finalized
    // together after header-only completion in a different order.
    let mut slicers: Vec<_> = (0..3).map(|_| device.prepare_plane_slicer(&asset).unwrap()).collect();
    let mut outputs: Vec<_> = slicers.iter_mut().enumerate().map(|(i, slicer)| {
        slicer.set_topology_min_active(0);
        if i == 1 { slicer.slice_resident(&asset, plane(0.0), options).unwrap() }
        else { slicer.slice_resident_deferred(&asset, plane(0.0), options).unwrap() }
    }).collect();
    for output in outputs.iter_mut().rev() {
        pollster::block_on(output.wait_resident()).unwrap();
    }
    let expected = slice_plane(&mesh, plane(0.0), options).unwrap();
    for result in pollster::block_on(GpuResidentPlaneSlice::download_all(outputs)).unwrap() {
        assert_eq!(result, expected);
    }
    // CpuOnly counts describe host work. Callers must check is_cpu_only();
    // they must not draw from active_triangle_buffer using these counts.
    let huge = primitives::cube(2.0).unwrap()
        .transformed(glam::Mat4::from_scale(glam::Vec3::splat(4.0e37))).unwrap();
    let huge_asset = device.prepare_mesh(&huge).unwrap();
    let mut huge_slicer = device.prepare_plane_slicer(&huge_asset).unwrap();
    let mut output = huge_slicer.slice_resident_deferred(&huge_asset, plane(0.0), options).unwrap();
    assert!(output.is_cpu_only());
    let counts = pollster::block_on(output.wait_resident()).unwrap();
    assert_eq!(counts.active_triangles, huge.triangle_count() as u32);
    assert_eq!(pollster::block_on(output.download()).unwrap(), slice_plane(&huge, plane(0.0), options).unwrap());
}
