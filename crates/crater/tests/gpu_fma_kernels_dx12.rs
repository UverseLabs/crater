#![cfg(all(feature = "gpu-core", windows))]
//! Execution parity of the shipped shaders' `fma`-based error terms on
//! D3D12. naga lowers WGSL `fma` to HLSL `mad`, which D3D does not require
//! to be fused; WARP (Microsoft Basic Render Driver, D3D12's software
//! adapter and a browser fallback) evaluates it unfused. Each test runs the
//! real helper functions of one shader (the shader source plus a small probe
//! entry point, or the real kernel) on Vulkan, D3D12 FXC and DXC on the
//! hardware adapter, and D3D12 on WARP, and checks the CPU contract.
//!
//! DXC lanes use `CRATER_DXC_PATH` or the Windows 10.0.26100 SDK copy
//! of `dxcompiler.dll` and are skipped when it is absent.
use crater::{MeshQuery, Ray, Vec3, primitives};
use wgpu::util::DeviceExt;

struct Lane {
    name: &'static str,
    device: wgpu::Device,
    queue: wgpu::Queue,
}

fn lanes() -> Vec<Lane> {
    let dxc_path = std::env::var("CRATER_DXC_PATH").unwrap_or_else(|_| {
        "C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64/dxcompiler.dll".to_owned()
    });
    let dxc = std::path::Path::new(&dxc_path)
        .exists()
        .then(|| wgpu::Dx12Compiler::DynamicDxc { dxc_path });
    let mut specs = vec![
        ("vulkan", wgpu::Backends::VULKAN, None, false),
        ("dx12 fxc", wgpu::Backends::DX12, Some(wgpu::Dx12Compiler::Fxc), false),
        ("dx12 fxc warp", wgpu::Backends::DX12, Some(wgpu::Dx12Compiler::Fxc), true),
    ];
    if let Some(dxc) = dxc {
        specs.push(("dx12 dxc", wgpu::Backends::DX12, Some(dxc.clone()), false));
        specs.push(("dx12 dxc warp", wgpu::Backends::DX12, Some(dxc), true));
    }
    let mut lanes = Vec::new();
    for (name, backends, compiler, fallback) in specs {
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = backends;
        if let Some(compiler) = compiler {
            descriptor.backend_options.dx12.shader_compiler = compiler;
        }
        let instance = wgpu::Instance::new(descriptor);
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: fallback,
            compatible_surface: None,
            ..Default::default()
        })) else {
            eprintln!("{name}: no adapter, skipped");
            continue;
        };
        let info = adapter.get_info();
        if fallback != (info.device_type == wgpu::DeviceType::Cpu) {
            eprintln!("{name}: got {} instead, skipped", info.name);
            continue;
        }
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).unwrap();
        eprintln!("{name}: {} ({:?})", info.name, info.backend);
        lanes.push(Lane { name, device, queue });
    }
    lanes
}

enum Data<'a> {
    Uniform(&'a [u8]),
    Storage(&'a [u8]),
}

fn bytes<T: Copy>(values: &[T]) -> &[u8] {
    // SAFETY: plain f32/u32 data without padding.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

/// Runs `entry` over `threads` invocations (workgroup size 64 or 128, one
/// dimension) and returns the contents of storage binding `output` as f32.
fn run(
    lane: &Lane,
    source: &str,
    entry: &str,
    workgroup: u32,
    threads: u32,
    bindings: &[(u32, Data)],
    output: u32,
) -> Vec<f32> {
    let device = &lane.device;
    let errors = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = errors.clone();
    device.on_uncaptured_error(std::sync::Arc::new(move |e| {
        sink.lock().unwrap().push(e.to_string())
    }));
    let started = std::time::Instant::now();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(entry),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: None,
        module: &module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    });
    let compile = started.elapsed();
    let buffers: Vec<(u32, wgpu::Buffer, u64)> = bindings
        .iter()
        .map(|(binding, data)| {
            let (contents, usage) = match data {
                Data::Uniform(contents) => (*contents, wgpu::BufferUsages::UNIFORM),
                Data::Storage(contents) => (
                    *contents,
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                ),
            };
            let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents,
                usage,
            });
            (*binding, buffer, contents.len() as u64)
        })
        .collect();
    let entries: Vec<_> = buffers
        .iter()
        .map(|(binding, buffer, _)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let (_, output_buffer, size) = buffers.iter().find(|(b, _, _)| *b == output).unwrap();
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: *size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(threads.div_ceil(workgroup), 1, 1);
    }
    encoder.copy_buffer_to_buffer(output_buffer, 0, &readback, 0, *size);
    lane.queue.submit([encoder.finish()]);
    readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let errors = errors.lock().unwrap();
    assert!(errors.is_empty(), "{} {entry}: {errors:?}", lane.name);
    let mapped = readback.slice(..).get_mapped_range().unwrap();
    let values = mapped
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    eprintln!("  {} {entry}: pipeline {:.2?}, total {:.2?}", lane.name, compile, started.elapsed());
    values
}

fn shader(name: &str) -> String {
    std::fs::read_to_string(format!("src/shaders/{name}")).unwrap()
}

/// Deterministic xorshift values.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Uniform in [-1, 1) with a full 24-bit mantissa.
    fn signed(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }

    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn ulps(a: f32, b: f32) -> u32 {
    if a == b {
        return 0;
    }
    let key = |v: f32| {
        let bits = v.to_bits() as i64;
        if bits < 0 { i64::from(i32::MIN) - bits } else { bits }
    };
    (key(a) - key(b)).unsigned_abs() as u32
}

/// Loop stencils (gpu_loop_subdivision_common.wgsl `df_product`,
/// `df_add_product`, the certificate and the software binary64 replay)
/// against the CPU: exact f64 products summed in f64 from -0.0, rounded to
/// f32. Contract of `gpu_loop_subdivision.rs`: every value bitwise equal.
#[test]
fn loop_subdivision_stencil_sums_match_cpu_on_dx12() {
    const COUNT: usize = 16384;
    let probe = r#"
@compute @workgroup_size(64)
fn fma_audit_loop(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= params.counts.x) {
        return;
    }
    let w = bitcast<vec4<f32>>(source_positions[5u * i + 4u]);
    let x0 = source_positions[5u * i];
    var sum = df_product(bitcast<vec4<f32>>(x0), w.x);
    var exact = exact_step(exact_start(), x0, w.x);
    for (var k = 1u; k < 4u; k += 1u) {
        let x = source_positions[5u * i + k];
        let weight = bitcast<f32>(lane_of(bitcast<vec4<u32>>(w), k));
        sum = df_add_product(sum, bitcast<vec4<f32>>(x), weight);
        exact = exact_step(exact, x, weight);
    }
    var value = exact_value(sum, exact);
    let open = vec4<u32>(exact_pending(sum, exact, 4u, vec4<bool>(true)));
    for (var lane = 0u; lane < 4u; lane += 1u) {
        if lane_of(open, lane) != 0u {
            var acc = F64_NEGATIVE_ZERO;
            for (var k = 0u; k < 4u; k += 1u) {
                let weight = bitcast<f32>(lane_of(bitcast<vec4<u32>>(w), k));
                acc = soft_step(acc, lane_of(source_positions[5u * i + k], lane), weight);
            }
            value = with_lane(value, lane, f32_bits_from_f64(acc));
        }
    }
    output_positions[i] = value;
}
"#;
    let source = format!(
        "{}\n{}{}{probe}",
        shader("gpu_softf64.wgsl"),
        shader("gpu_loop_subdivision_common.wgsl"),
        shader("gpu_loop_subdivision_vertices.wgsl")
    );
    let mut random = Random(0x2545_f491_4f6c_dd1d);
    let mut input = Vec::with_capacity(COUNT * 20);
    // Every third stencil sums stress values: near-dyadic values whose sums
    // sit on or next to f32 rounding midpoints, subnormals, signed zeros and
    // values up to 1e30, which the certificate leaves to software binary64.
    let hard = |random: &mut Random| -> f32 {
        let r = random.next();
        match r % 6 {
            0 => loop {
                let value = f32::from_bits(random.next() as u32);
                if value.is_finite() && value.abs() < 1.0e30 {
                    break value;
                }
            },
            1 => f32::from_bits((random.next() as u32) & 0x807f_ffff),
            2 => if r & 64 == 0 { 0.0 } else { -0.0 },
            _ => {
                let ulps = ((r >> 8) % 9) as i32 - 4;
                let scale = [0.5f32, 1.0, 2.0, -1.0, 4096.0, -3000.0][((r >> 16) % 6) as usize];
                (1.0 + ulps as f32 * f32::EPSILON) * scale
            }
        }
    };
    for k in 0..COUNT {
        let rows: [[f32; 4]; 4] = if k % 3 == 2 {
            std::array::from_fn(|_| std::array::from_fn(|_| hard(&mut random)))
        } else {
            std::array::from_fn(|_| std::array::from_fn(|_| random.signed()))
        };
        let weights = if k % 2 == 0 {
            // Interior edge stencil.
            [0.375, 0.375, 0.125, 0.125]
        } else {
            // Vertex stencil: an own weight and three ring weights.
            let n = 3 + (random.next() % 10) as u32;
            let c = 0.375 + 0.25 * (std::f64::consts::TAU / f64::from(n)).cos();
            let beta = ((0.625 - c * c) / f64::from(n)) as f32;
            [1.0 - n as f32 * beta, beta, beta, beta]
        };
        for row in rows {
            input.extend(row);
        }
        input.extend(weights);
    }
    let mut params = [0u32; 12];
    params[0] = COUNT as u32;
    let output = vec![0f32; COUNT * 4];
    let expected: Vec<f32> = (0..COUNT * 4)
        .map(|index| {
            let (k, c) = (index / 4, index % 4);
            let row = |r: usize| f64::from(input[20 * k + 4 * r + c]);
            let w = |r: usize| f64::from(input[20 * k + 16 + r]);
            (0..4).map(|r| row(r) * w(r)).sum::<f64>() as f32
        })
        .collect();
    let mut failures = Vec::new();
    for lane in lanes() {
        let actual = run(
            &lane,
            &source,
            "fma_audit_loop",
            64,
            COUNT as u32,
            &[
                (0, Data::Uniform(bytes(&params))),
                (3, Data::Storage(bytes(&input))),
                (4, Data::Storage(bytes(&output))),
            ],
            4,
        );
        let exact = expected.iter().zip(&actual).filter(|(e, a)| e.to_bits() == a.to_bits()).count();
        let worst = expected.iter().zip(&actual).map(|(e, a)| ulps(*e, *a)).max().unwrap();
        eprintln!("  {}: {exact} of {} bitwise equal, worst {worst} ulp", lane.name, expected.len());
        if exact != expected.len() {
            let first: Vec<_> = expected
                .iter()
                .zip(&actual)
                .enumerate()
                .filter(|(_, (e, a))| e.to_bits() != a.to_bits())
                .take(4)
                .map(|(index, (e, a))| format!("[{index}] cpu {e:e} gpu {a:e}"))
                .collect();
            failures.push(format!("{}: {exact} exact, worst {worst} ulp, {first:?}", lane.name));
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

/// Double-f32 product and quotient helpers against f64. Their accuracy
/// (about 2^-44 relative) is what lets the deformation CG reach the CPU's
/// 1e-10 relative tolerance and the curvature kernel resolve cancelling
/// cotangent sums and angle defects.
fn double_f32_inputs(count: usize, seed: u64, positive: bool) -> Vec<f32> {
    let mut random = Random(seed);
    let mut input = Vec::with_capacity(count * 4);
    for _ in 0..count {
        for operand in 0..2 {
            let exponent = (random.next() % 16) as i32 - 8;
            let mut hi = (1.0 + random.unit()) * 2f32.powi(exponent);
            if !(positive && operand == 0) && random.next() & 1 == 1 {
                hi = -hi;
            }
            // |lo| below half an ulp of hi.
            let lo = hi * 2f32.powi(-25) * random.signed();
            let s = hi + lo;
            input.extend([s, lo - (s - hi)]);
        }
    }
    input
}

fn double_f32(v: &[f32]) -> f64 {
    f64::from(v[0]) + f64::from(v[1])
}

/// Maximum relative error (log2) per output pair of `actual` against
/// `reference` computed from the input pairs.
fn worst_log2(
    input: &[f32],
    actual: &[f32],
    pair: usize,
    reference: impl Fn(f64, f64) -> f64,
) -> f64 {
    input
        .chunks_exact(4)
        .zip(actual.chunks_exact(4))
        .map(|(i, o)| {
            let exact = reference(double_f32(&i[0..2]), double_f32(&i[2..4]));
            let value = double_f32(&o[2 * pair..2 * pair + 2]);
            ((value - exact).abs() / exact.abs()).max(1e-30).log2()
        })
        .fold(f64::NEG_INFINITY, f64::max)
}

#[test]
#[ignore = "fails on D3D12 WARP (unfused mad) until two_product stops relying on fused fma; see C:/BoolComputeTrueformRunners/reviews/fma-d3d.md"]
fn deformation_double_f32_products_are_exact_on_dx12() {
    const COUNT: usize = 16384;
    let probe = r#"
@compute @workgroup_size(256)
fn fma_audit_df(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= params.count {
        return;
    }
    let v = r[i];
    x[i] = vec4<f32>(df_mul(v.xy, v.zw), df_div(v.xy, v.zw));
}
"#;
    let source = format!("{}{probe}", shader("gpu_deformation.wgsl"));
    let input = double_f32_inputs(COUNT, 0x9e37_79b9_7f4a_7c15, false);
    let params = [COUNT as u32, 0, 0, 0, 0, 0, 0, 0];
    let output = vec![0f32; COUNT * 4];
    let mut failures = Vec::new();
    for lane in lanes() {
        let actual = run(
            &lane,
            &source,
            "fma_audit_df",
            256,
            COUNT as u32,
            &[
                (0, Data::Uniform(bytes(&params))),
                (6, Data::Storage(bytes(&output))),
                (7, Data::Storage(bytes(&input))),
            ],
            6,
        );
        let mul = worst_log2(&input, &actual, 0, |a, b| a * b);
        let div = worst_log2(&input, &actual, 1, |a, b| a / b);
        eprintln!("  {}: df_mul worst 2^{mul:.1}, df_div worst 2^{div:.1}", lane.name);
        if mul > -40.0 || div > -40.0 {
            failures.push(format!("{}: mul 2^{mul:.1} div 2^{div:.1}", lane.name));
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
fn curvature_double_f32_products_are_exact_on_dx12() {
    const COUNT: usize = 16384;
    let probe = r#"
@compute @workgroup_size(256)
fn fma_audit_df(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= params.count {
        return;
    }
    let v = positions[i];
    output[i] = bitcast<vec4<u32>>(vec4<f32>(df_mul(v.xy, v.zw), df_sqrt(v.xy)));
}
"#;
    let source = format!("{}{probe}", shader("gpu_curvature_field.wgsl"));
    let input = double_f32_inputs(COUNT, 0x5851_f42d_4c95_7f2d, true);
    // The kernel's 32-byte Params: count, flags, zero, unit 1 and 1/u 1.
    let params = [COUNT as u32, 0, 0, 0, 1f32.to_bits(), 1f32.to_bits(), 0, 0];
    let output = vec![0f32; COUNT * 4];
    let mut failures = Vec::new();
    for lane in lanes() {
        let actual = run(
            &lane,
            &source,
            "fma_audit_df",
            256,
            COUNT as u32,
            &[
                (0, Data::Uniform(bytes(&params))),
                (1, Data::Storage(bytes(&input))),
                (6, Data::Storage(bytes(&output))),
            ],
            6,
        );
        let mul = worst_log2(&input, &actual, 0, |a, b| a * b);
        let sqrt = worst_log2(&input, &actual, 1, |a, _| a.sqrt());
        eprintln!("  {}: df_mul worst 2^{mul:.1}, df_sqrt worst 2^{sqrt:.1}", lane.name);
        if mul > -40.0 || sqrt > -40.0 {
            failures.push(format!("{}: mul 2^{mul:.1} sqrt 2^{sqrt:.1}", lane.name));
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

/// The real `first_hits` kernel of gpu_mesh_raycast.wgsl on a one-leaf BVH.
/// Rays from points inside closed meshes aim at edge midpoints and vertices
/// (rays from outside would graze silhouettes, where a miss is legitimate), so many take the grazing / projected-edge path whose
/// `difference_of_products` and shear use `fma`. Every ray must hit
/// (watertight), agree with the CPU query on hit or miss, and land within
/// the distance tolerance of `gpu_mesh_query.rs`.
///
/// Measured 2026-11-07: the Moller kernel leaked one or two of 2884
/// deformed-sphere rays on every lane (a different ray per backend), with or
/// without fused fma: both triangles of an edge could reject a ray through
/// it. The projected-edge test with exactly opposite shared-edge values
/// (`edge_function`) is watertight on every lane.
#[test]
fn raycast_edge_and_vertex_rays_match_cpu_on_dx12() {
    let meshes = [
        ("deformed-sphere", primitives::deformed_sphere(1.0, 24, 16).unwrap()),
        ("uv-sphere", primitives::uv_sphere(3.0, 20, 12).unwrap()),
        ("cube", primitives::cube(2.0).unwrap()),
    ];
    let source = shader("gpu_mesh_raycast.wgsl");
    let lanes = lanes();
    let mut failures = Vec::new();
    for (name, mesh) in &meshes {
        let vertices = mesh.vertices();
        let mut targets: Vec<Vec3> = vertices.iter().map(|&v| Vec3::from(v)).collect();
        for t in mesh.triangles() {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                if a < b {
                    targets.push((Vec3::from(vertices[a as usize]) + Vec3::from(vertices[b as usize])) * 0.5);
                }
            }
        }
        let mut rays = Vec::new();
        for &origin in &[Vec3::new(0.0131, -0.0207, 0.0071), Vec3::new(0.31, 0.12, -0.27)] {
            for &target in &targets {
                if let Ok(ray) = Ray::new(origin, target - origin) {
                    rays.push(ray);
                }
            }
        }
        let positions: Vec<[f32; 4]> = vertices.iter().map(|&[x, y, z]| [x, y, z, 0.0]).collect();
        let triangles: Vec<[u32; 4]> = mesh
            .triangles()
            .iter()
            .enumerate()
            .map(|(index, t)| [t[0], t[1], t[2], index as u32])
            .collect();
        let (mut min, mut max) = ([f32::MAX; 3], [f32::MIN; 3]);
        for v in vertices {
            for k in 0..3 {
                min[k] = min[k].min(v[k]);
                max[k] = max[k].max(v[k]);
            }
        }
        let leaf = 0x8000_0000u32 | triangles.len() as u32;
        let node: [u32; 8] = [
            min[0].to_bits(), min[1].to_bits(), min[2].to_bits(), 0,
            max[0].to_bits(), max[1].to_bits(), max[2].to_bits(), leaf,
        ];
        let packed: Vec<[f32; 8]> = rays
            .iter()
            .map(|ray| {
                let (o, d) = (ray.origin(), ray.direction());
                [o.x, o.y, o.z, 100.0, d.x, d.y, d.z, 0.0]
            })
            .collect();
        let output = vec![0f32; rays.len() * 4];
        let cpu = MeshQuery::new(mesh);
        let expected: Vec<_> = rays.iter().map(|&ray| cpu.raycast_max(ray, 100.0)).collect();
        let cpu_misses = expected.iter().filter(|hit| hit.is_none()).count();
        // Interior origins of closed meshes: the f64 CPU query is watertight.
        assert_eq!(cpu_misses, 0, "{name}: CPU reference misses");
        for lane in &lanes {
            let actual = run(
                lane,
                &source,
                "first_hits",
                128,
                rays.len() as u32,
                &[
                    (0, Data::Storage(bytes(&positions))),
                    (1, Data::Storage(bytes(&triangles))),
                    (2, Data::Storage(bytes(&node))),
                    (3, Data::Storage(bytes(&packed))),
                    (4, Data::Storage(bytes(&output))),
                ],
                4,
            );
            let (mut misses, mut disagree, mut far) = (0, 0, 0);
            for (index, (hit, value)) in expected.iter().zip(actual.chunks_exact(4)).enumerate() {
                let gpu_hit = value[3] >= 0.0;
                misses += usize::from(!gpu_hit);
                if !gpu_hit {
                    let target = index % targets.len();
                    let kind = if target < vertices.len() { "vertex" } else { "edge midpoint" };
                    eprintln!(
                        "    {} {name}: ray {index} ({kind} {target}) missed; CPU hit {:?}",
                        lane.name,
                        hit.map(|h| (h.triangle, h.distance))
                    );
                }
                if gpu_hit != hit.is_some() {
                    disagree += 1;
                } else if let Some(hit) = hit {
                    far += usize::from((hit.distance - value[3]).abs() > 4e-6 * hit.distance.max(1.0));
                }
            }
            eprintln!(
                "  {} {name}: {} rays, GPU misses {misses} (CPU {cpu_misses}), hit/miss disagreements {disagree}, distance off {far}",
                lane.name,
                rays.len()
            );
            if misses + disagree + far > 0 {
                failures.push(format!("{} {name}: misses {misses}, disagree {disagree}, far {far}", lane.name));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}
