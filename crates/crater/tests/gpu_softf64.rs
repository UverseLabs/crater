#![cfg(feature = "gpu-core")]
//! The WGSL software binary64 (`gpu_softf64.wgsl`) must round exactly as the
//! CPU's f64 arithmetic: random, cancelling, subnormal and boundary operands
//! (the general routines, the `_fast` short paths, the branch-free
//! `f64_add_normal` and the square root).

const KERNEL: &str = r#"
@group(0) @binding(0) var<storage, read> inputs: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> outputs: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&inputs) {
        return;
    }
    let a = inputs[i].xy;
    let b = inputs[i].zw;
    let add = f64_add(a, b);
    let sub = f64_sub(a, b);
    let mul = f64_mul(a, b);
    let div = f64_div(a, b);
    let widened = f64_from_f32_bits(b.y);
    let floor = f64_floor_i64(a);
    let add_fast = f64_add_fast(a, b);
    let sub_fast = f64_add_fast(a, f64_neg(b));
    let mul_fast = f64_mul_fast(a, b);
    let root = f64_sqrt(f64_magnitude(a));
    // a + b, a - b, b - a.
    let flat_add = f64_add_normal(a, b);
    let flat_sub = f64_add_normal(a, f64_neg(b));
    let flat_rsub = f64_add_normal(b, f64_neg(a));
    let o = i * 29u;
    outputs[o] = add.x;
    outputs[o + 1u] = add.y;
    outputs[o + 2u] = sub.x;
    outputs[o + 3u] = sub.y;
    outputs[o + 4u] = mul.x;
    outputs[o + 5u] = mul.y;
    outputs[o + 6u] = div.x;
    outputs[o + 7u] = div.y;
    outputs[o + 8u] = f32_bits_from_f64(a);
    outputs[o + 9u] = widened.x;
    outputs[o + 10u] = widened.y;
    outputs[o + 11u] = select(0u, 1u, floor.ok);
    outputs[o + 12u] = floor.value.x;
    outputs[o + 13u] = floor.value.y;
    outputs[o + 14u] = add_fast.x;
    outputs[o + 15u] = add_fast.y;
    outputs[o + 16u] = sub_fast.x;
    outputs[o + 17u] = sub_fast.y;
    outputs[o + 18u] = mul_fast.x;
    outputs[o + 19u] = mul_fast.y;
    outputs[o + 20u] = root.x;
    outputs[o + 21u] = root.y;
    outputs[o + 22u] = flat_add.value.x;
    outputs[o + 23u] = flat_add.value.y;
    outputs[o + 24u] = flat_sub.value.x;
    outputs[o + 25u] = flat_sub.value.y;
    outputs[o + 26u] = flat_rsub.value.x;
    outputs[o + 27u] = flat_rsub.value.y;
    outputs[o + 28u] = select(0u, 1u, flat_add.ok & flat_sub.ok & flat_rsub.ok);
}
"#;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn finite(&mut self) -> f64 {
        loop {
            let bits = self.next();
            let value = match self.next() % 6 {
                0 => f64::from_bits(bits),
                // Subnormal and tiny.
                1 => f64::from_bits(bits & 0x801F_FFFF_FFFF_FFFF),
                // Moderate magnitudes.
                2 => {
                    let exponent = (0x3C0 + (bits >> 52) % 128) << 52;
                    f64::from_bits((bits & 0x800F_FFFF_FFFF_FFFF) | exponent)
                }
                // Small integers and halves (floor ties, exact sums).
                3 => ((bits % 20_001) as f64 - 10_000.0) * 0.5,
                // f32 values (the production operands).
                4 => f64::from(f32::from_bits(bits as u32)),
                _ => ((bits % 2_000_001) as f64 - 1_000_000.0) * 2f64.powi(-20),
            };
            if value.is_finite() {
                return value;
            }
        }
    }
}

fn soft_cases() -> Vec<(f64, f64, u32)> {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut cases = Vec::new();
    let specials = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        f64::from_bits(1),
        f64::from_bits(0x000F_FFFF_FFFF_FFFF),
        f64::MAX,
        -f64::MAX,
        9_007_199_254_740_992.0,
        -9_007_199_254_740_992.0,
        9_007_199_254_740_993.0,
        -9_007_199_254_740_994.0,
        0.5,
        -0.5,
        1e-300,
        -1e-300,
        3.0,
        // Exact square roots (no sticky bits), and just off them.
        4.0,
        2.25,
        4_503_599_761_588_225.0,
        4_503_599_761_588_226.0,
        1.0 + f64::EPSILON,
        2.0 - f64::EPSILON,
    ];
    for &a in &specials {
        for &b in &specials {
            cases.push((a, b, (rng.next() as u32) & 0xBF7F_FFFF));
        }
    }
    while cases.len() < 400_000 {
        let a = rng.finite();
        let b = match rng.next() % 4 {
            // Near-cancellation partners.
            0 => f64::from_bits(a.to_bits() ^ (rng.next() & 0xFFFF)),
            1 => -f64::from_bits(a.to_bits() ^ (rng.next() & 0xFF)),
            _ => rng.finite(),
        };
        let mut f32_bits = rng.next() as u32;
        if !f32::from_bits(f32_bits).is_finite() {
            f32_bits &= 0x807F_FFFF;
        }
        cases.push((a, b, f32_bits));
    }
    cases
}

#[test]
fn soft_f64_rounds_exactly_like_the_cpu() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let source = format!(
        "{}\n{}",
        std::fs::read_to_string("src/shaders/gpu_softf64.wgsl").unwrap(),
        KERNEL
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let cases = soft_cases();
    let mut words = Vec::with_capacity(cases.len() * 4);
    for &(a, b, f) in &cases {
        let (a, b) = (a.to_bits(), b.to_bits());
        // b's low word carries the f32 widening operand; the division by b
        // uses b with that low word.
        let b = (b & 0xFFFF_FFFF_0000_0000) | u64::from(f);
        words.extend([(a >> 32) as u32, a as u32, (b >> 32) as u32, b as u32]);
    }
    use wgpu::util::DeviceExt;
    let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&words),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let size = cases.len() as u64 * 29 * 4;
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        let groups = (cases.len() as u32).div_ceil(64);
        pass.dispatch_workgroups(groups, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, size);
    queue.submit([encoder.finish()]);
    readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let mapped = readback.slice(..).get_mapped_range().unwrap();
    let out: &[u32] = bytemuck::cast_slice(&mapped);
    let join = |hi: u32, lo: u32| (u64::from(hi) << 32) | u64::from(lo);
    let mut failures = Vec::new();
    let mut lane_cases = 0usize;
    for (index, &(a, _, f)) in cases.iter().enumerate() {
        let b_bits = (cases[index].1.to_bits() & 0xFFFF_FFFF_0000_0000) | u64::from(f);
        let b = f64::from_bits(b_bits);
        let o = &out[index * 29..index * 29 + 29];
        let mut check = |name: &str, got: u64, expected: u64| {
            if got != expected && failures.len() < 20 {
                failures.push(format!(
                    "{name}: a={a:e} ({:#x}) b={b:e} ({b_bits:#x}) \
                     got {got:#x} expected {expected:#x}",
                    a.to_bits()
                ));
            }
        };
        if b.is_finite() {
            check("add", join(o[0], o[1]), (a + b).to_bits());
            check("sub", join(o[2], o[3]), (a - b).to_bits());
            check("mul", join(o[4], o[5]), (a * b).to_bits());
            check("add_fast", join(o[14], o[15]), (a + b).to_bits());
            check("sub_fast", join(o[16], o[17]), (a - b).to_bits());
            check("mul_fast", join(o[18], o[19]), (a * b).to_bits());
            if b != 0.0 {
                check("div", join(o[6], o[7]), (a / b).to_bits());
            }
            // Zero or normal, and not within a factor 2 of the subnormals
            // (a sum that rounds up to the smallest normal may decline).
            let tame = |x: f64| x == 0.0 || (x.is_finite() && x.abs() >= 2.0 * f64::MIN_POSITIVE);
            let sums = [a + b, a - b, b - a];
            let ok = o[28] == 1;
            if tame(a) && tame(b) && sums.iter().all(|&s| tame(s)) {
                check("flat_ok", u64::from(ok), 1);
            }
            if ok {
                lane_cases += 1;
                check("flat_add", join(o[22], o[23]), sums[0].to_bits());
                check("flat_sub", join(o[24], o[25]), sums[1].to_bits());
                check("flat_rsub", join(o[26], o[27]), sums[2].to_bits());
            }
        }
        if a.is_finite() {
            check("sqrt", join(o[20], o[21]), a.abs().sqrt().to_bits());
        }
        check("to_f32", u64::from(o[8]), u64::from((a as f32).to_bits()));
        check(
            "from_f32",
            join(o[9], o[10]),
            f64::from(f32::from_bits(f)).to_bits(),
        );
        let floor = a.floor();
        let ok = floor.is_finite() && floor.abs() <= 9_007_199_254_740_992.0;
        check("floor_ok", u64::from(o[11]), u64::from(ok));
        if ok {
            check("floor", join(o[12], o[13]), floor as i64 as u64);
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
    assert!(lane_cases > cases.len() / 3, "{lane_cases} branch-free cases");
}

const ADD_NORMAL_KERNEL: &str = r#"
@group(0) @binding(0) var<storage, read> inputs: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> outputs: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&inputs) {
        return;
    }
    let r = f64_add_normal(inputs[i].xy, inputs[i].zw);
    outputs[3u * i] = r.value.x;
    outputs[3u * i + 1u] = r.value.y;
    outputs[3u * i + 2u] = select(0u, 1u, r.ok);
}
"#;

/// Operand pairs for `f64_add_normal`: a + a at the top exponent (the sum
/// overflows; review of gpu-w15/normals-r2), other overflows, and random
/// pairs over exponent gaps, cancellation partners, carries and specials.
fn add_normal_cases() -> Vec<(u64, u64)> {
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    let mut cases = Vec::new();
    let sign = 0x8000_0000_0000_0000u64;
    let top = 0x7FEu64 << 52;
    let mantissa_mask = 0x000F_FFFF_FFFF_FFFFu64;
    for mantissa in [1u64, 0x0008_0000_0000_0000, mantissa_mask, 0x0008_DCA5_92B6_B880] {
        for s in [0, sign] {
            cases.push((s | top | mantissa, s | top | mantissa));
        }
    }
    for _ in 0..2000 {
        let x = top | (rng.next() & mantissa_mask) | 1;
        let s = if rng.next() & 1 == 0 { 0 } else { sign };
        // a == b exactly, nonzero mantissa: 2a overflows to +-inf.
        cases.push((s | x, s | x));
        // A same-sign partner at the top exponent: always overflows.
        cases.push((s | x, s | top | (rng.next() & mantissa_mask)));
        // Opposite signs: exact cancellation to +0.
        cases.push((s | x, (s ^ sign) | x));
    }
    let specials: Vec<u64> = [
        0.0f64,
        -0.0,
        1.0,
        -1.0,
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        2.0 * f64::MIN_POSITIVE,
        f64::MAX,
        -f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        1.0 + f64::EPSILON,
        2.0 - f64::EPSILON,
        2f64.powi(1023),
    ]
    .iter()
    .map(|x| x.to_bits())
    .chain([1u64, mantissa_mask, 0x8000_0000_0000_0001])
    .collect();
    for &a in &specials {
        for &b in &specials {
            cases.push((a, b));
        }
    }
    while cases.len() < 400_000 {
        let sa = (rng.next() & 1) << 63;
        let sb = (rng.next() & 1) << 63;
        let ea = match rng.next() % 8 {
            0 => 1 + rng.next() % 80,
            1 => 0x7FE - rng.next() % 80,
            _ => 1 + rng.next() % 0x7FE,
        };
        let gap = match rng.next() % 6 {
            0 => rng.next() % 3,
            1 => 9 + rng.next() % 4,
            2 => 52 + rng.next() % 4,
            3 => 60 + rng.next() % 8,
            4 => rng.next() % 70,
            _ => rng.next() % 2100,
        };
        let eb = ea.saturating_sub(gap);
        let ma = match rng.next() % 4 {
            0 => mantissa_mask,
            1 => 0,
            _ => rng.next() & mantissa_mask,
        };
        let mb = match rng.next() % 5 {
            0 => ma ^ (rng.next() & 0xFFF),
            1 => ma,
            2 => 1 << (rng.next() % 52),
            3 => 0,
            _ => rng.next() & mantissa_mask,
        };
        let a = sa | (ea << 52) | ma;
        let b = sb | (eb << 52) | mb;
        cases.push(if rng.next() & 1 == 0 { (a, b) } else { (b, a) });
    }
    cases
}

/// `f64_add_normal` either declines or returns the CPU's binary64 sum; it
/// accepts every pair of zero or normal operands whose sum is zero or normal
/// and not within a factor 2 of the subnormals, and declines every overflow
/// (a + a at the top exponent once passed as an exact cancellation).
#[test]
fn f64_add_normal_declines_or_matches_the_cpu() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let source = format!(
        "{}\n{}",
        std::fs::read_to_string("src/shaders/gpu_softf64.wgsl").unwrap(),
        ADD_NORMAL_KERNEL
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let cases = add_normal_cases();
    let words: Vec<u32> = cases
        .iter()
        .flat_map(|&(a, b)| [(a >> 32) as u32, a as u32, (b >> 32) as u32, b as u32])
        .collect();
    use wgpu::util::DeviceExt;
    let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&words),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let size = cases.len() as u64 * 3 * 4;
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups((cases.len() as u32).div_ceil(64), 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, size);
    queue.submit([encoder.finish()]);
    readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let mapped = readback.slice(..).get_mapped_range().unwrap();
    let out: &[u32] = bytemuck::cast_slice(&mapped);
    let tame = |x: f64| x == 0.0 || (x.is_finite() && x.abs() >= 2.0 * f64::MIN_POSITIVE);
    let mut failures = Vec::new();
    let mut accepted = 0usize;
    let mut overflows = 0usize;
    for (i, &(a, b)) in cases.iter().enumerate() {
        let (x, y) = (f64::from_bits(a), f64::from_bits(b));
        let sum = x + y;
        let got = (u64::from(out[3 * i]) << 32) | u64::from(out[3 * i + 1]);
        let ok = out[3 * i + 2] == 1;
        if x.is_finite() && y.is_finite() && sum.is_infinite() {
            overflows += 1;
            if ok && failures.len() < 20 {
                failures.push(format!(
                    "{a:016x} + {b:016x} overflows but was accepted as {got:016x}"
                ));
            }
        }
        if ok {
            accepted += 1;
            if got != sum.to_bits() && failures.len() < 20 {
                failures.push(format!(
                    "{a:016x} + {b:016x}: cpu {:016x} gpu {got:016x}",
                    sum.to_bits()
                ));
            }
        } else if tame(x) && tame(y) && tame(sum) && failures.len() < 20 {
            failures.push(format!("{a:016x} + {b:016x}: declined a normal sum"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
    assert!(overflows > 4000, "{overflows} overflowing cases");
    assert!(
        accepted > cases.len() / 2,
        "{accepted} of {} accepted",
        cases.len()
    );
}
