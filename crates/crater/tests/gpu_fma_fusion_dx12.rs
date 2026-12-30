#![cfg(all(feature = "gpu-core", windows))]
//! naga lowers WGSL `fma` to HLSL `mad`, and D3D does not require `mad` to
//! be fused. This probe runs the error-term patterns the double-f32 shaders
//! use on Vulkan and on D3D12 (FXC and, when the Windows SDK provides it,
//! DXC; on the hardware adapter and on WARP) and compares them with the
//! exact CPU values. It prints which patterns stay exact on which device
//! and asserts only that the fma-free Dekker/Veltkamp product (the proposed
//! replacement) is exact everywhere.
//!
//! Set `CRATER_DXC_PATH` to a `dxcompiler.dll` to choose the DXC lane
//! (default: the Windows 10.0.26100 SDK copy, skipped when absent).

const SHADER: &str = r#"
struct Params { zero: u32, count: u32, _pad0: u32, _pad1: u32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> inputs: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> outputs: array<vec4<f32>>;

fn opaque(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ params.zero);
}

// gpu_loop_subdivision_common.wgsl df_product: opaque product.
fn err_opaque(a: f32, b: f32) -> f32 {
    let p = opaque(a * b);
    return fma(a, b, -p);
}

// gpu_deformation.wgsl / gpu_curvature_field.wgsl two_product: plain product.
fn err_plain(a: f32, b: f32) -> f32 {
    let p = a * b;
    return fma(a, b, -p);
}

// gpu_mesh_raycast.wgsl difference_of_products (Kahan).
fn difference_of_products(a: f32, b: f32, c: f32, d: f32) -> f32 {
    let cd = c * d;
    let error = fma(-c, d, cd);
    return fma(a, b, -cd) + error;
}

// Proposed replacement: Veltkamp split and Dekker product, every
// intermediate opaque so the compiler can neither contract nor reassociate.
fn split(a: f32) -> vec2<f32> {
    let t = opaque(4097.0 * a);
    let hi = opaque(t - opaque(t - a));
    return vec2<f32>(hi, opaque(a - hi));
}

fn err_dekker(a: f32, b: f32) -> f32 {
    let p = opaque(a * b);
    let x = split(a);
    let y = split(b);
    let e1 = opaque(opaque(x.x * y.x) - p);
    let e2 = opaque(e1 + opaque(x.x * y.y));
    let e3 = opaque(e2 + opaque(x.y * y.x));
    return opaque(e3 + opaque(x.y * y.y));
}

fn difference_of_products_dekker(a: f32, b: f32, c: f32, d: f32) -> f32 {
    let cd = opaque(c * d);
    let ab = opaque(a * b);
    let error = err_dekker(a, b) - err_dekker(c, d);
    return opaque(ab - cd) + error;
}

@compute @workgroup_size(64)
fn probe(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= params.count {
        return;
    }
    let v = inputs[i];
    outputs[3u * i] = vec4<f32>(err_opaque(v.x, v.y), err_plain(v.x, v.y),
                                difference_of_products(v.x, v.y, v.z, v.w),
                                fma(-v.x, v.y, v.z));
    outputs[3u * i + 1u] = vec4<f32>(err_dekker(v.x, v.y),
                                     difference_of_products_dekker(v.x, v.y, v.z, v.w),
                                     fma(v.x, v.x, -v.z), 0.0);
    outputs[3u * i + 2u] = vec4<f32>(v.x * v.y, opaque(v.x * v.y), 0.0, 0.0);
}
"#;

const COUNT: usize = 8192;

fn inputs() -> Vec<[f32; 4]> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut unit = move || {
        let bits = next();
        let mantissa = (bits >> 40) as f32 / (1u64 << 24) as f32;
        let exponent = ((bits >> 8) % 16) as i32 - 8;
        let sign = if bits & 1 == 0 { 1.0 } else { -1.0 };
        sign * (1.0 + mantissa) * 2f32.powi(exponent)
    };
    (0..COUNT)
        .map(|k| {
            let a = unit();
            let b = unit();
            if k % 2 == 0 {
                // Nearly cancelling c * d, as in cross products of nearly
                // parallel edges and the shear of a near-hit vertex.
                let c = a * (1.0 + 2f32.powi(-20) * unit());
                let d = b;
                [a, b, c, d]
            } else {
                [a, b, unit(), unit()]
            }
        })
        .collect()
}

/// Exact error of the f32 product a * b (exact in f64, then in f32).
fn product_error(a: f32, b: f32) -> f32 {
    let exact = f64::from(a) * f64::from(b);
    (exact - f64::from(a * b)) as f32
}

/// a * b - c * d rounded once (exact in f64; f64 rounding then f32
/// rounding can double-round only at ties, which these inputs avoid).
fn difference_exact(a: f32, b: f32, c: f32, d: f32) -> f32 {
    (f64::from(a) * f64::from(b) - f64::from(c) * f64::from(d)) as f32
}

/// Kahan's difference of products with fused fma, as on the CPU in f32.
fn difference_kahan(a: f32, b: f32, c: f32, d: f32) -> f32 {
    let cd = c * d;
    let error = (-c).mul_add(d, cd);
    a.mul_add(b, -cd) + error
}

struct Lane {
    name: String,
    // Mismatch counts, by pattern.
    counts: Vec<(&'static str, usize)>,
}

fn run(
    name: &str,
    backends: wgpu::Backends,
    compiler: Option<wgpu::Dx12Compiler>,
    fallback: bool,
) -> Option<Lane> {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = backends;
    if let Some(compiler) = compiler {
        descriptor.backend_options.dx12.shader_compiler = compiler;
    }
    let instance = wgpu::Instance::new(descriptor);
    let adapter = match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: fallback,
        compatible_surface: None,
        ..Default::default()
    })) {
        Ok(adapter) => adapter,
        Err(error) => {
            eprintln!("{name}: no adapter ({error})");
            return None;
        }
    };
    let info = adapter.get_info();
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let errors = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = errors.clone();
    device.on_uncaptured_error(std::sync::Arc::new(move |e| {
        sink.lock().unwrap().push(e.to_string())
    }));
    let started = std::time::Instant::now();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fma probe"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("fma probe"),
        layout: None,
        module: &module,
        entry_point: Some("probe"),
        compilation_options: Default::default(),
        cache: None,
    });
    let compile = started.elapsed();
    use wgpu::util::DeviceExt;
    let data = inputs();
    let params = [0u32, COUNT as u32, 0, 0];
    let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck_bytes(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let flat: Vec<f32> = data.iter().flatten().copied().collect();
    let input_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck_bytes(&flat),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let output_size = (COUNT * 3 * 16) as u64;
    let output_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: output_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: output_size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: params_buffer.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: input_buffer.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: output_buffer.as_entire_binding() },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(COUNT.div_ceil(64) as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output_buffer, 0, &readback, 0, output_size);
    queue.submit([encoder.finish()]);
    readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    {
        let errors = errors.lock().unwrap();
        assert!(errors.is_empty(), "{name}: {errors:?}");
    }
    let mapped = readback.slice(..).get_mapped_range().unwrap();
    let out: Vec<f32> = mapped
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    drop(mapped);
    let mut counts = vec![
        ("fma(a,b,-opaque(a*b)) [subdiv]", 0usize),
        ("p=a*b; fma(a,b,-p) [deform/curv]", 0),
        ("Kahan difference_of_products [raycast]", 0),
        ("fma(-a,b,c) single rounding [raycast shear]", 0),
        ("fma(a,a,-c) single rounding [curv discriminant]", 0),
        ("Dekker err (proposed)", 0),
        ("Dekker difference_of_products (proposed)", 0),
        ("a*b product itself", 0),
    ];
    let mut kahan_vs_exact = 0usize;
    let mut first: Option<String> = None;
    for (k, &[a, b, c, d]) in data.iter().enumerate() {
        let o = &out[12 * k..12 * k + 12];
        let error = product_error(a, b);
        let checks = [
            o[0].to_bits() == error.to_bits() || (o[0] == 0.0 && error == 0.0),
            o[1].to_bits() == error.to_bits() || (o[1] == 0.0 && error == 0.0),
            o[2].to_bits() == difference_kahan(a, b, c, d).to_bits(),
            o[3].to_bits() == (-a).mul_add(b, c).to_bits(),
            o[6].to_bits() == a.mul_add(a, -c).to_bits(),
            o[4] == error,
            o[5].to_bits() == difference_exact(a, b, c, d).to_bits()
                || (o[5] - difference_exact(a, b, c, d)).abs()
                    <= f32::EPSILON * difference_exact(a, b, c, d).abs(),
            o[8].to_bits() == (a * b).to_bits() && o[9].to_bits() == (a * b).to_bits(),
        ];
        if difference_kahan(a, b, c, d) != difference_exact(a, b, c, d) {
            kahan_vs_exact += 1;
        }
        for (slot, ok) in counts.iter_mut().zip(checks) {
            if !ok {
                slot.1 += 1;
            }
        }
        if !checks[0] && first.is_none() {
            first = Some(format!(
                "a={a:e} b={b:e}: gpu err {:e}, exact err {error:e}",
                o[0]
            ));
        }
    }
    eprintln!(
        "== {name}: {} ({:?}, driver {} {}), pipeline compile {:.2?}",
        info.name, info.backend, info.driver, info.driver_info, compile
    );
    for (pattern, count) in &counts {
        eprintln!("   {count:>5} / {COUNT} wrong: {pattern}");
    }
    eprintln!("   (reference: CPU Kahan differs from exact single rounding in {kahan_vs_exact})");
    if let Some(first) = first {
        eprintln!("   first wrong subdiv-pattern error term: {first}");
    }
    Some(Lane { name: name.to_owned(), counts })
}

fn bytemuck_bytes<T: Copy>(values: &[T]) -> &[u8] {
    // SAFETY: plain f32/u32 data, no padding.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

#[test]
fn fma_error_terms_on_vulkan_and_dx12() {
    let dxc_path = std::env::var("CRATER_DXC_PATH").unwrap_or_else(|_| {
        "C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64/dxcompiler.dll".to_owned()
    });
    let dxc = std::path::Path::new(&dxc_path)
        .exists()
        .then(|| wgpu::Dx12Compiler::DynamicDxc { dxc_path: dxc_path.clone() });
    let mut lanes = Vec::new();
    lanes.extend(run("vulkan", wgpu::Backends::VULKAN, None, false));
    lanes.extend(run("dx12 fxc", wgpu::Backends::DX12, Some(wgpu::Dx12Compiler::Fxc), false));
    lanes.extend(run("dx12 fxc warp", wgpu::Backends::DX12, Some(wgpu::Dx12Compiler::Fxc), true));
    if let Some(dxc) = dxc {
        lanes.extend(run("dx12 dxc", wgpu::Backends::DX12, Some(dxc.clone()), false));
        lanes.extend(run("dx12 dxc warp", wgpu::Backends::DX12, Some(dxc), true));
    } else {
        eprintln!("dx12 dxc: {dxc_path} not found, skipped");
    }
    for lane in &lanes {
        for (pattern, count) in &lane.counts {
            if pattern.contains("proposed") || pattern.contains("product itself") {
                assert_eq!(*count, 0, "{}: {pattern}", lane.name);
            }
        }
    }
}
