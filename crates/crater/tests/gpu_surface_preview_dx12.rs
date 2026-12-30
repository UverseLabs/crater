#![cfg(all(feature = "gpu-core", windows))]
//! The Surface preview assembly shader must compile through D3D12's FXC
//! (browsers on Windows reach the same compiler) and its source-vertex
//! transform must reproduce `glam::Mat4::transform_point3` bit for bit: the
//! exact surface Boolean takes those world positions as its input, so the
//! resident preview equals the CPU result only if no driver fuses or
//! reassociates the transform. Runs on the hardware adapter and on WARP.

use glam::{Mat4, Quat, Vec3};

const PARAMS_BYTES: usize = 32 + 128;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn storage(device: &wgpu::Device, bytes: &[u8], extra: wgpu::BufferUsages) -> wgpu::Buffer {
    use wgpu::util::DeviceExt;
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytes,
        usage: wgpu::BufferUsages::STORAGE | extra,
    })
}

fn run(device: &wgpu::Device, queue: &wgpu::Queue, label: &str) {
    let errors = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = errors.clone();
    device.on_uncaptured_error(std::sync::Arc::new(move |e| {
        sink.lock().unwrap().push(e.to_string())
    }));
    let source = std::fs::read_to_string("src/shaders/surface_preview.wgsl").unwrap();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("surface_preview"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("surface_preview"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    // Vertices over many magnitudes; A uses one transform, B another.
    let mut rng = Rng(0x5eed_1234);
    let count = 4096_usize;
    let count_a = count / 2;
    let vertices: Vec<[f32; 4]> = (0..count)
        .map(|index| {
            let scale = 10f32.powi((index % 13) as i32 - 6);
            [
                rng.next() * scale,
                rng.next() * scale,
                rng.next() * scale,
                1.0,
            ]
        })
        .collect();
    let transform_a = Mat4::from_scale_rotation_translation(
        Vec3::splat(1.7),
        Quat::from_euler(glam::EulerRot::XYZ, 0.3, -1.1, 2.0),
        Vec3::new(123.25, -7.5, 0.001),
    );
    let transform_b = Mat4::from_scale_rotation_translation(
        Vec3::splat(0.013),
        Quat::from_euler(glam::EulerRot::ZYX, 1.3, 0.2, -0.7),
        Vec3::new(-4.0e3, 1.0e-3, 17.0),
    );
    let mut params = Vec::with_capacity(PARAMS_BYTES);
    // counts0: A vertices, source vertices, A triangles, selected triangles.
    for value in [count_a as u32, count as u32, 0, 0] {
        params.extend_from_slice(&value.to_le_bytes());
    }
    // counts1: patch vertices, patch triangles, selected vertices, flags
    // (direct source: output vertex = source vertex).
    for value in [0_u32, 0, count as u32, 4] {
        params.extend_from_slice(&value.to_le_bytes());
    }
    params.extend_from_slice(bytemuck::cast_slice(&transform_a.to_cols_array()));
    params.extend_from_slice(bytemuck::cast_slice(&transform_b.to_cols_array()));
    use wgpu::util::DeviceExt;
    let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: &params,
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let none = wgpu::BufferUsages::empty();
    let zero_words = [0_u32; 4];
    let source_vertices = storage(device, bytemuck::cast_slice(&vertices), none);
    let source_triangles = storage(device, bytemuck::cast_slice(&zero_words), none);
    let selection = storage(device, bytemuck::cast_slice(&zero_words), none);
    let mapping = storage(device, bytemuck::cast_slice(&zero_words), none);
    let patch_vertices = storage(device, bytemuck::cast_slice(&zero_words), none);
    let patch_triangles = storage(device, bytemuck::cast_slice(&zero_words), none);
    let triangle_mapping = storage(device, bytemuck::cast_slice(&zero_words), none);
    let output_bytes = (count * 16) as u64;
    let output_vertices = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: output_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let output_indices = storage(device, bytemuck::cast_slice(&[0_u32; 16]), none);
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: output_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let buffers = [
        &params_buffer,
        &source_vertices,
        &source_triangles,
        &selection,
        &mapping,
        &patch_vertices,
        &patch_triangles,
        &triangle_mapping,
        &output_vertices,
        &output_indices,
    ];
    let entries: Vec<wgpu::BindGroupEntry<'_>> = buffers
        .iter()
        .enumerate()
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding: binding as u32,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(count.div_ceil(256) as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output_vertices, 0, &readback, 0, output_bytes);
    queue.submit([encoder.finish()]);
    readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    {
        let errors = errors.lock().unwrap();
        assert!(errors.is_empty(), "{label}: {errors:?}");
    }
    let mapped = readback.slice(..).get_mapped_range().unwrap();
    let out: Vec<[f32; 4]> = bytemuck::pod_collect_to_vec(&mapped);
    drop(mapped);
    let mut mismatches = 0;
    for (index, vertex) in vertices.iter().enumerate() {
        let transform = if index < count_a {
            transform_a
        } else {
            transform_b
        };
        let expected = transform.transform_point3(Vec3::new(vertex[0], vertex[1], vertex[2]));
        let actual = Vec3::new(out[index][0], out[index][1], out[index][2]);
        // `+ 0.0` identifies -0.0 with 0.0 (equal values).
        let bits = |v: Vec3| v.to_array().map(|value| (value + 0.0).to_bits());
        if bits(expected) != bits(actual) {
            if mismatches < 4 {
                // Scalar references: sequential f32 (glam's order) and with
                // fused multiply-adds, to name what the device did.
                let m = transform.to_cols_array_2d();
                let p = [vertex[0], vertex[1], vertex[2]];
                let sequential: [f32; 3] = std::array::from_fn(|r| {
                    ((m[0][r] * p[0] + m[1][r] * p[1]) + m[2][r] * p[2]) + m[3][r]
                });
                let fused: [f32; 3] = std::array::from_fn(|r| {
                    m[2][r].mul_add(p[2], m[1][r].mul_add(p[1], m[0][r] * p[0])) + m[3][r]
                });
                eprintln!(
                    "{label}: vertex {index}: GPU {actual:?} glam {expected:?}                      sequential {sequential:?} fused {fused:?}"
                );
            }
            mismatches += 1;
        }
    }
    assert_eq!(mismatches, 0, "{label}: transform differs from glam");
}

#[test]
fn surface_preview_transform_matches_glam_on_dx12() {
    let backends = std::env::var("CRATER_DX12_TEST_BACKENDS")
        .unwrap_or_else(|_| "dx12,dx12-warp".to_owned());
    for backend in backends.split(',').map(str::trim) {
        let warp = match backend {
            "dx12" => false,
            "dx12-warp" => true,
            _ => panic!("unknown DX12 test backend {backend:?}"),
        };
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = wgpu::Backends::DX12;
        descriptor.backend_options.dx12.shader_compiler = wgpu::Dx12Compiler::Fxc;
        let instance = wgpu::Instance::new(descriptor);
        let options = wgpu::RequestAdapterOptions {
            force_fallback_adapter: warp,
            ..Default::default()
        };
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&options)) else {
            eprintln!("{backend}: no adapter");
            continue;
        };
        if !warp && adapter.get_info().device_type == wgpu::DeviceType::Cpu {
            eprintln!("{backend}: no hardware adapter");
            continue;
        }
        eprintln!("{backend}: {}", adapter.get_info().name);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            // The assembly kernel binds nine storage buffers, as the engine's
            // device (adapter limits) allows.
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .unwrap();
        run(&device, &queue, &format!("dx12 fxc warp={warp}"));
    }
}

#[test]
fn surface_preview_transform_matches_glam_on_the_default_adapter() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("no adapter");
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        // The assembly kernel binds nine storage buffers, as the engine's
        // device (adapter limits) allows.
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .unwrap();
    run(
        &device,
        &queue,
        &format!("{:?}", adapter.get_info().backend),
    );
}
