#![cfg(feature = "gpu-core")]
//! Op-level check of the sampling kernel's software binary64: every helper
//! of `gpu_surface_sampling.wgsl` that the sampler relies on is run on
//! random and edge-case bit patterns (subnormals, near-overflow, ties,
//! cancellation) and compared bit for bit with Rust's f64/f32 arithmetic,
//! on the default backend and, on Windows, on D3D12.
use wgpu::util::DeviceExt;

const INPUTS: usize = 1 << 16;
const OUTPUTS_PER_INPUT: usize = 5;

/// The shader's helpers (everything above the sampling entry point) plus a
/// test entry point; the sampler's own bindings stay declared but unused.
fn test_shader() -> String {
    let source = std::fs::read_to_string("src/shaders/gpu_surface_sampling.wgsl").unwrap();
    let end = source
        .find("@compute")
        .expect("the sampling entry point follows the helpers");
    format!(
        "{}
@group(0) @binding(10) var<storage, read> op_inputs: array<vec4<u32>>;
@group(0) @binding(11) var<storage, read_write> op_outputs: array<vec4<u32>>;

@compute @workgroup_size(64)
fn op_test(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.x;
    if (i >= arrayLength(&op_inputs)) {{
        return;
    }}
    let input = op_inputs[i];
    let a = input.xy;
    let b = input.zw;
    let magnitude = f64_abs(a);
    var quotient = vec2<u32>(0u, 0u);
    if (!f64_is_zero(b)) {{
        quotient = f64_div(a, b);
    }}
    let base = i * {OUTPUTS_PER_INPUT}u;
    op_outputs[base] = vec4<u32>(f64_add(a, b), f64_sub(a, b));
    op_outputs[base + 1u] = vec4<u32>(f64_mul(a, b), quotient);
    op_outputs[base + 2u] = vec4<u32>(f64_sqrt(magnitude), f64_trunc(magnitude));
    op_outputs[base + 3u] = vec4<u32>(f64_from_f32(input.x), f32_from_f64(a), select(0u, 1u, f64_lt(a, b)));
    op_outputs[base + 4u] = vec4<u32>(f64_floor_u32(magnitude), f64_from_u32(input.z), 0u);
}}
",
        &source[..end]
    )
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Finite f64 bits with exponents concentrated on subnormals, tiny,
    /// huge and unit-scale binades, mantissas with forced trailing zeros or
    /// ones (rounding ties and sticky bits).
    fn f64_bits(&mut self) -> u64 {
        let exponent = match self.next() % 6 {
            0 => 0,
            1 => 1 + self.next() % 3,
            2 => 2044 + self.next() % 3,
            3 => 1019 + self.next() % 9,
            _ => self.next() % 2047,
        };
        let mut mantissa = self.next() & ((1 << 52) - 1);
        match self.next() % 4 {
            0 => mantissa &= !((1 << (self.next() % 52)) - 1),
            1 => mantissa |= (1 << (self.next() % 52)) - 1,
            _ => {}
        }
        (self.next() & (1 << 63)) | (exponent << 52) | mantissa
    }

    /// A second operand: often within +-60 binades of `a`, same or opposite
    /// sign (cancellation), otherwise independent.
    fn near(&mut self, a: u64) -> u64 {
        if self.next() % 2 == 0 {
            return self.f64_bits();
        }
        let exponent = ((a >> 52) & 0x7ff) as i64 + (self.next() % 121) as i64 - 60;
        let exponent = exponent.clamp(0, 2046) as u64;
        let mantissa = if self.next() % 3 == 0 {
            a & ((1 << 52) - 1)
        } else {
            self.next() & ((1 << 52) - 1)
        };
        let sign = if self.next() % 2 == 0 { a & (1 << 63) } else { !a & (1 << 63) };
        sign | (exponent << 52) | mantissa
    }
}

fn split(value: u64) -> [u32; 2] {
    [value as u32, (value >> 32) as u32]
}

fn join(low: u32, high: u32) -> u64 {
    u64::from(low) | (u64::from(high) << 32)
}

fn check_backend(backends: wgpu::Backends) {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = backends;
    let instance = wgpu::Instance::new(descriptor);
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("no adapter for {backends:?}");
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut inputs = Vec::with_capacity(INPUTS);
    for index in 0..INPUTS {
        let (a, b) = match index {
            // Exact zeros, signed zeros, ones, the f32 rounding boundary.
            0 => (0, 1 << 63),
            1 => (1.0f64.to_bits(), (-1.0f64).to_bits()),
            2 => (f64::from(f32::MAX).to_bits(), 0x47ef_ffff_f000_0000),
            3 => (0x3690_0000_0000_0000, 0x36a0_0000_0000_0001),
            4 => (4_294_967_295.5f64.to_bits(), 4_294_967_296.0f64.to_bits()),
            _ => {
                let a = rng.f64_bits();
                (a, rng.near(a))
            }
        };
        let [a0, a1] = split(a);
        let [b0, b1] = split(b);
        inputs.push([a0, a1, b0, b1]);
    }
    let input_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&inputs),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let output_bytes = (INPUTS * OUTPUTS_PER_INPUT * 16) as u64;
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: output_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: output_bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    // `Params` with the run-time loop bounds (3, 4, 32, 62) and 55.
    let mut params = [0u32; 40];
    params[32..37].copy_from_slice(&[3, 4, 32, 62, 55]);
    let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(test_shader().into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("op_test"),
        layout: None,
        module: &module,
        entry_point: Some("op_test"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: input_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 11,
                resource: output.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups((INPUTS / 64) as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, output_bytes);
    queue.submit([encoder.finish()]);
    readback.slice(..).map_async(wgpu::MapMode::Read, |result| result.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let words: Vec<u32> = bytemuck::cast_slice(&readback.slice(..).get_mapped_range().unwrap()).to_vec();
    let mut failures = Vec::new();
    let mut expect = |name: &str, index: usize, got: u64, want: u64| {
        if got != want && failures.len() < 20 {
            let [a0, a1, b0, b1] = inputs[index];
            failures.push(format!(
                "{name}: a={:#018x} b={:#018x} got {got:#018x} want {want:#018x}",
                join(a0, a1),
                join(b0, b1)
            ));
        }
    };
    for (index, &[a0, a1, b0, b1]) in inputs.iter().enumerate() {
        let (a, b) = (f64::from_bits(join(a0, a1)), f64::from_bits(join(b0, b1)));
        let out = &words[index * OUTPUTS_PER_INPUT * 4..(index + 1) * OUTPUTS_PER_INPUT * 4];
        let pair = |offset: usize| join(out[offset], out[offset + 1]);
        // Finite results only: the sampler never overflows.
        let mut binary = |name: &str, got: u64, want: f64| {
            if want.is_finite() {
                expect(name, index, got, want.to_bits());
            }
        };
        binary("add", pair(0), a + b);
        binary("sub", pair(2), a - b);
        binary("mul", pair(4), a * b);
        if b != 0.0 {
            binary("div", pair(6), a / b);
        }
        binary("sqrt", pair(8), a.abs().sqrt());
        binary("trunc", pair(10), a.abs().trunc());
        let narrow = f32::from_bits(a0);
        if narrow.is_finite() {
            expect("f64_from_f32", index, pair(12), f64::from(narrow).to_bits());
        }
        expect("f32_from_f64", index, u64::from(out[14]), u64::from((a as f32).to_bits()));
        expect("lt", index, u64::from(out[15]), u64::from(a < b));
        expect("floor_u32", index, u64::from(out[16]), u64::from(a.abs().floor() as u32));
        expect("from_u32", index, pair(17), f64::from(b0).to_bits());
    }
    assert!(failures.is_empty(), "{backends:?}:\n{}", failures.join("\n"));
}

#[test]
fn soft_binary64_ops_match_the_host() {
    check_backend(wgpu::Backends::PRIMARY);
    #[cfg(windows)]
    check_backend(wgpu::Backends::DX12);
}
