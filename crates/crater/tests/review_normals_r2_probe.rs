#![cfg(feature = "gpu-core")]
//! Review probe for gpu-w15/normals-r2 (ignored tests; run by hand).
//!
//! 1. The guarded hardware vertex pass on its own: every vertex it decides
//!    (.w = 0) must carry the CPU's bits; counts decided versus flagged.
//! 2. End to end: face, area and uniform normals against the CPU bits.
//! 3. `f64_add_normal`: whenever it accepts, the CPU's binary64 sum.
//!
//! PROBE_BACKEND=dx12|vulkan (default: the default adapter);
//! CRATER_GPU_LIMITS=webgpu-default for the browser limits.
//!
//! Review of c30a2e7d: (1) and (2) passed on Vulkan and D3D12 (2,930,521
//! vertices decided by the guarded pass, 0 wrong). (3) failed there:
//! `f64_add_normal(a, a)` with a's biased exponent 0x7FE accepted the
//! overflowing sum (`cancelled` was also true for x - y = 0 when the signs
//! agree) and returned a NaN pattern, e.g. 0x7FEFFFFFFFFFFFFF +
//! 0x7FEFFFFFFFFFFFFF gave 0x7FFFFFFFFFFFFFFF, the CPU +inf. Fixed on
//! gpu-w15/normals-r2-review (`cancelled & !same`), with a permanent
//! regression test in gpu_softf64.rs.

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::{Mesh, VertexNormalWeighting, face_normals, primitives, vertex_normals};
use wgpu::util::DeviceExt;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn signed(&mut self) -> f64 {
        self.unit() * 2.0 - 1.0
    }
}

fn backends() -> wgpu::Backends {
    match std::env::var("PROBE_BACKEND").as_deref() {
        Ok("dx12") => wgpu::Backends::DX12,
        Ok("vulkan") => wgpu::Backends::VULKAN,
        _ => wgpu::Backends::all(),
    }
}

// ---------------------------------------------------------------- meshes

/// Fans around a centre with `count` triangles: planar (cancelling x/y),
/// folded, or nearly planar.
fn fans(rng: &mut Rng, counts: &[u32]) -> Mesh {
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for (fan, &count) in counts.iter().enumerate() {
        for style in 0..3 {
            let centre = vertices.len() as u32;
            let base = [fan as f32 * 7.0 + style as f32 * 3.0 + 0.375, -1.25, 2.5];
            vertices.push(base);
            for i in 0..count {
                let angle = i as f64 / count as f64 * std::f64::consts::TAU;
                let r = 1.0 + rng.signed() * 0.05;
                let height = match style {
                    0 => 0.0,
                    1 => rng.signed() * 0.5,
                    _ => rng.signed() * 1.0e-6,
                };
                vertices.push([
                    (base[0] as f64 + angle.cos() * r) as f32,
                    (base[1] as f64 + angle.sin() * r) as f32,
                    (base[2] as f64 + height) as f32,
                ]);
            }
            for i in 0..count {
                triangles.push([centre, centre + 1 + i, centre + 1 + (i + 1) % count]);
            }
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

/// Per vertex: one ordinary triangle plus near-collinear ones whose
/// |n| / (|ab| |ac|) sits at a chosen ratio (around the CPU's 1e-6 and the
/// guard's 0.25e-6 / 4e-6 margins); some vertices have only the slivers.
fn slivers(rng: &mut Rng) -> Mesh {
    let ratios = [
        1.0e-8,
        1.0e-7,
        2.4e-7,
        2.5e-7,
        2.6e-7,
        5.0e-7,
        9.99999e-7,
        1.0e-6,
        1.000001e-6,
        1.1e-6,
        2.0e-6,
        3.9e-6,
        4.0e-6,
        4.1e-6,
        1.0e-5,
    ];
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for group in 0..2000 {
        let centre = vertices.len() as u32;
        let c = [
            rng.signed() as f32 * 4.0,
            rng.signed() as f32 * 4.0,
            rng.signed() as f32 * 4.0,
        ];
        vertices.push(c);
        let with_ordinary = group % 3 != 0;
        if with_ordinary {
            let i = vertices.len() as u32;
            vertices.push([c[0] + 1.0, c[1] + 0.25, c[2] - 0.5]);
            vertices.push([c[0] - 0.125, c[1] + 1.0, c[2] + 0.75]);
            triangles.push([centre, i, i + 1]);
        }
        for _ in 0..(1 + rng.below(4)) {
            let ratio =
                ratios[rng.below(ratios.len() as u64) as usize] * (1.0 + rng.signed() * 1e-3);
            // ab along a random direction, ac = ab * s + perpendicular * ratio.
            let dir = [rng.signed(), rng.signed(), rng.signed()];
            let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
            let d = dir.map(|x| x / len);
            let mut p = [rng.signed(), rng.signed(), rng.signed()];
            let dot = p[0] * d[0] + p[1] * d[1] + p[2] * d[2];
            for k in 0..3 {
                p[k] -= dot * d[k];
            }
            let pl = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            let p = p.map(|x| x / pl);
            let s = 0.3 + rng.unit() * 2.0;
            let i = vertices.len() as u32;
            let ab: [f64; 3] = d;
            let ac: [f64; 3] = std::array::from_fn(|k| d[k] * s + p[k] * ratio * s);
            vertices.push(std::array::from_fn(|k| (c[k] as f64 + ab[k]) as f32));
            vertices.push(std::array::from_fn(|k| (c[k] as f64 + ac[k]) as f32));
            triangles.push(if rng.below(2) == 0 {
                [centre, i, i + 1]
            } else {
                [i, centre, i + 1]
            });
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

/// Coordinates on and around the guard range [2^-30, 2^29), subnormals,
/// signed zeros, mixed scales in one triangle (the CPU's f64 differences
/// then round), with shared vertices so that rows mix them.
fn guard_edges(rng: &mut Rng) -> Mesh {
    let mut special: Vec<f32> = vec![0.0, -0.0];
    for e in [-30i32, 29, -29, 28, -31, 30, -126, -100, -60, 0, 10, 20] {
        let x = 2.0f32.powi(e);
        special.extend([
            x,
            f32::from_bits(x.to_bits() - 1),
            f32::from_bits(x.to_bits() + 1),
        ]);
    }
    special.extend([
        f32::from_bits(1),
        f32::from_bits(0x007F_FFFF),
        f32::MIN_POSITIVE,
        1.0e-20,
        3.0e8,
        5.0e8,
    ]);
    let pool = 6000usize;
    let mut vertices = Vec::with_capacity(pool);
    for _ in 0..pool {
        let scale = 2.0f64.powi(rng.below(62) as i32 - 31);
        vertices.push(std::array::from_fn(|_| {
            let v = match rng.below(5) {
                0 => special[rng.below(special.len() as u64) as usize],
                1 => (rng.signed() * scale) as f32,
                _ => (rng.signed() * 2.0) as f32,
            };
            if rng.below(2) == 0 { -v } else { v }
        }));
    }
    let mut triangles = Vec::new();
    for _ in 0..60_000 {
        triangles.push([
            rng.below(pool as u64) as u32,
            rng.below(pool as u64) as u32,
            rng.below(pool as u64) as u32,
        ]);
    }
    Mesh::new(vertices, triangles).unwrap()
}

/// Separate triangles whose coordinates are all just inside the guard range
/// (+-0, 2^-30 and its successor, 2^29's predecessor, mixed scales in one
/// triangle so the CPU's f64 differences round), or each with one coordinate
/// just outside it (2^-30's predecessor, 2^29, a subnormal): the latter must
/// all be flagged.
fn guard_range(rng: &mut Rng, inside: bool) -> Mesh {
    let lo = 2.0f32.powi(-30);
    let hi = 2.0f32.powi(29);
    let edge = [
        0.0f32,
        -0.0,
        lo,
        f32::from_bits(lo.to_bits() + 1),
        f32::from_bits(hi.to_bits() - 1),
        f32::from_bits(hi.to_bits() - 2),
        1.0,
        3.0e8,
        1.5 * lo,
    ];
    let outside = [
        f32::from_bits(lo.to_bits() - 1),
        hi,
        f32::from_bits(1),
        f32::MIN_POSITIVE,
        2.0f32.powi(-31),
    ];
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for t in 0..20_000 {
        let base = vertices.len() as u32;
        let scale = [lo as f64, 1.0, hi as f64 / 4.0][rng.below(3) as usize];
        for _ in 0..3 {
            let p: [f32; 3] = std::array::from_fn(|_| {
                let v = match rng.below(4) {
                    0 => edge[rng.below(edge.len() as u64) as usize],
                    _ => {
                        let x = (rng.unit() * 3.0 + 1.0) * scale;
                        (x as f32).clamp(lo, f32::from_bits(hi.to_bits() - 1))
                    }
                };
                if rng.below(2) == 0 { -v } else { v }
            });
            vertices.push(p);
        }
        if !inside {
            let corner = rng.below(3) as usize;
            let axis = rng.below(3) as usize;
            let v = outside[t % outside.len()];
            vertices[base as usize + corner][axis] = if rng.below(2) == 0 { -v } else { v };
        }
        triangles.push([base, base + 1, base + 2]);
    }
    Mesh::new(vertices, triangles).unwrap()
}

/// A surface z = f(x, y) symmetric in x on an exactly mirrored grid, so the
/// x components of vertex normals on x = 0 cancel; `nudge` moves the mirror
/// side by one ulp in z (near cancellation instead).
fn mirrored(rng: &mut Rng, n: usize, nudge: bool) -> Mesh {
    let h = 1.0f32 / 64.0;
    let half = n as i32;
    let mut heights = std::collections::HashMap::new();
    let mut vertices = Vec::new();
    let w = (2 * half + 1) as u32;
    for j in 0..=(2 * half) {
        for i in -half..=half {
            let key = (i.abs(), j);
            let z = *heights
                .entry(key)
                .or_insert_with(|| (rng.signed() * 0.3) as f32 + 1.5);
            let z = if nudge && i < 0 && rng.below(3) == 0 {
                f32::from_bits(z.to_bits() + 1)
            } else {
                z
            };
            vertices.push([i as f32 * h, j as f32 * h - 0.5, z]);
        }
    }
    let mut triangles = Vec::new();
    for j in 0..(2 * half) as u32 {
        for i in 0..(w - 1) {
            let a = j * w + i;
            // Mirrored diagonals: left half one way, right half the other.
            if (i as i32) < half {
                triangles.push([a, a + 1, a + w + 1]);
                triangles.push([a, a + w + 1, a + w]);
            } else {
                triangles.push([a, a + 1, a + w]);
                triangles.push([a + 1, a + w + 1, a + w]);
            }
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

/// Single-triangle (and doubled) vertices whose CPU normal component lies
/// within `2^-k` ulp of an f32 rounding boundary (a midpoint), found by
/// search; also components near powers of two.
fn near_ties(
    rng: &mut Rng,
    uniform: bool,
    wanted: usize,
    log2_threshold: i32,
    power_only: bool,
) -> Mesh {
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    let mut found = 0usize;
    let mut tried = 0u64;
    let origin = [0.5f32, 0.25, 0.125];
    while found < wanted && tried < 600_000_000 {
        tried += 1;
        // u = (1, 0, p), v = (0, 1, q): u x v = (-p, -q, 1).
        let mode = if power_only {
            1
        } else {
            [0, 2][rng.below(2) as usize]
        };
        let (p, q) = match mode {
            0 => ((rng.signed() * 4.0) as f32, (rng.signed() * 4.0) as f32),
            // |n|^2 near 4 or 16: the z component near 1/2 or 1/4.
            1 => {
                let t = rng.unit() * std::f64::consts::TAU;
                let r = if rng.below(2) == 0 {
                    3.0f64.sqrt()
                } else {
                    15.0f64.sqrt()
                };
                let r = r * (1.0 + rng.signed() * 1.0e-7);
                ((r * t.cos()) as f32, (r * t.sin()) as f32)
            }
            _ => ((rng.signed() * 0.01) as f32, (rng.signed() * 1000.0) as f32),
        };
        let a = [origin[0], origin[1], origin[2]];
        let b = [origin[0] + 1.0, origin[1], origin[2] + p];
        let c = [origin[0], origin[1] + 1.0, origin[2] + q];
        // Exact differences only (else skip: the search assumes them).
        if (b[2] as f64 - a[2] as f64) != p as f64 || (c[2] as f64 - a[2] as f64) != q as f64 {
            continue;
        }
        let n = [-(p as f64), -(q as f64), 1.0];
        let len2 = ((0.0 + n[0] * n[0]) + n[1] * n[1]) + n[2] * n[2];
        let term = if uniform {
            let l = len2.sqrt();
            n.map(|x| x / l)
        } else {
            n
        };
        let t2 = ((0.0 + term[0] * term[0]) + term[1] * term[1]) + term[2] * term[2];
        let l = t2.sqrt();
        let qv = term.map(|x| x / l);
        let close = qv.iter().any(|&x| {
            let f = x as f32;
            if f == 0.0 || !f.is_normal() {
                return false;
            }
            let fb = f.to_bits();
            let up = f32::from_bits(fb + 1) as f64;
            let down = f32::from_bits(fb - 1) as f64;
            let fd = f as f64;
            let mid_up = (fd + up) / 2.0;
            let mid_down = (fd + down) / 2.0;
            let ulp = (up - fd).abs();
            let d = (x - mid_up).abs().min((x - mid_down).abs());
            d < ulp * 2.0f64.powi(log2_threshold)
        });
        if !close && !power_only {
            continue;
        }
        found += 1;
        let i = vertices.len() as u32;
        vertices.extend([a, b, c]);
        triangles.push([i, i + 1, i + 2]);
        if found % 2 == 0 {
            // The same triangle twice: the sum is 2n.
            triangles.push([i, i + 1, i + 2]);
        }
    }
    eprintln!(
        "near_ties(uniform={uniform}, 2^{log2_threshold} ulp, power={power_only}): {found} after {tried} candidates"
    );
    Mesh::new(vertices, triangles).unwrap()
}

/// A jittered sphere with fuzzed low mantissa bits and some vertices given
/// random exponents inside the guard range.
fn fuzzed_sphere(rng: &mut Rng, lon: u32, lat: u32) -> Mesh {
    let sphere = primitives::deformed_sphere(1.0, lon, lat).unwrap();
    let vertices = sphere
        .vertices()
        .iter()
        .map(|p| {
            p.map(|x| {
                let y = x * (1.0 + rng.signed() as f32 * 0.01) + 0.75;
                let y = f32::from_bits(y.to_bits() ^ (rng.next() as u32 & 0xF));
                match rng.below(200) {
                    0 => y * 2.0f32.powi(rng.below(40) as i32 - 20),
                    _ => y,
                }
            })
        })
        .collect();
    Mesh::new(vertices, sphere.triangles().to_vec()).unwrap()
}

fn random_soup(rng: &mut Rng, triangle_count: usize) -> Mesh {
    let pool = triangle_count / 2 + 3;
    let vertices: Vec<[f32; 3]> = (0..pool)
        .map(|_| {
            let s = 2.0f64.powi(rng.below(40) as i32 - 20);
            std::array::from_fn(|_| (rng.signed() * s) as f32)
        })
        .collect();
    let triangles = (0..triangle_count)
        .map(|_| std::array::from_fn(|_| rng.below(pool as u64) as u32))
        .collect();
    Mesh::new(vertices, triangles).unwrap()
}

fn meshes() -> Vec<(String, Mesh)> {
    let mut rng = Rng(0xA076_1D64_78BD_642F);
    let mut out = vec![
        (
            "fans".to_string(),
            fans(&mut rng, &[3, 101, 150, 500, 2047, 2048, 2049, 3000]),
        ),
        ("slivers".to_string(), slivers(&mut rng)),
        ("guard-edges".to_string(), guard_edges(&mut rng)),
        ("mirrored".to_string(), mirrored(&mut rng, 120, false)),
        ("mirrored-nudged".to_string(), mirrored(&mut rng, 120, true)),
        (
            "ties-area-13".to_string(),
            near_ties(&mut rng, false, 1500, -13, false),
        ),
        (
            "ties-uniform-13".to_string(),
            near_ties(&mut rng, true, 1500, -13, false),
        ),
        (
            "ties-area-22".to_string(),
            near_ties(&mut rng, false, 150, -22, false),
        ),
        (
            "ties-uniform-22".to_string(),
            near_ties(&mut rng, true, 150, -22, false),
        ),
        (
            "powers-area".to_string(),
            near_ties(&mut rng, false, 3000, 0, true),
        ),
        (
            "powers-uniform".to_string(),
            near_ties(&mut rng, true, 3000, 0, true),
        ),
        ("guard-inside".to_string(), guard_range(&mut rng, true)),
        ("guard-outside".to_string(), guard_range(&mut rng, false)),
    ];
    out.push((
        "fuzzed-sphere".to_string(),
        fuzzed_sphere(&mut rng, 1000, 700),
    ));
    out.push(("soup".to_string(), random_soup(&mut rng, 300_000)));
    out.push((
        "sphere".to_string(),
        primitives::deformed_sphere(1.0, 800, 600).unwrap(),
    ));
    // The screen's Medium and Huge fixtures (mesh-normals-gpu-screen), for
    // the doc's flagged-vertex counts.
    out.push((
        "screen-medium".to_string(),
        primitives::deformed_sphere(1.0, 160, 96).unwrap(),
    ));
    out.push((
        "screen-huge".to_string(),
        primitives::deformed_sphere(1.0, 512, 512).unwrap(),
    ));
    out
}

/// Whether some triangle around `v` has a coordinate outside the guarded
/// pass's range (`+-0` or `[2^-30, 2^29)` in magnitude).
fn outside_coordinate_guard(mesh: &Mesh, row: &[u32]) -> bool {
    row.iter().any(|&t| {
        mesh.triangles()[t as usize].iter().any(|&i| {
            mesh.vertices()[i as usize].iter().any(|&c| {
                let m = c.abs();
                m != 0.0 && !(m >= 2.0f32.powi(-30) && m < 2.0f32.powi(29))
            })
        })
    })
}

// ------------------------------------------------- guarded pass harness

struct Harness {
    device: wgpu::Device,
    queue: wgpu::Queue,
    area: wgpu::ComputePipeline,
    uniform: wgpu::ComputePipeline,
}

fn harness() -> Option<Harness> {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = backends();
    let instance = wgpu::Instance::new(descriptor);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .ok()?;
    eprintln!("harness adapter: {:?}", adapter.get_info());
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .unwrap();
    let source = concat!(
        include_str!("../src/shaders/gpu_softf64.wgsl"),
        include_str!("../src/shaders/gpu_normals_exact.wgsl")
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let make = |entry: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let area = make("vertex_normals_area_guarded");
    let uniform = make("vertex_normals_uniform_guarded");
    Some(Harness {
        device,
        queue,
        area,
        uniform,
    })
}

fn incidence(mesh: &Mesh) -> (Vec<u32>, Vec<u32>) {
    let n = mesh.vertices().len();
    let mut counts = vec![0u32; n];
    for t in mesh.triangles() {
        for &v in t {
            counts[v as usize] += 1;
        }
    }
    let mut offsets = vec![0u32];
    for c in counts {
        offsets.push(offsets.last().unwrap() + c);
    }
    let mut cursor = offsets[..n].to_vec();
    let mut rows = vec![0u32; *offsets.last().unwrap() as usize];
    for (id, t) in mesh.triangles().iter().enumerate() {
        for &v in t {
            rows[cursor[v as usize] as usize] = id as u32;
            cursor[v as usize] += 1;
        }
    }
    (offsets, rows)
}

fn guarded(h: &Harness, mesh: &Mesh, unit: bool) -> Vec<[u32; 4]> {
    let positions: Vec<u32> = mesh
        .vertices()
        .iter()
        .flat_map(|p| [p[0].to_bits(), p[1].to_bits(), p[2].to_bits(), 0])
        .collect();
    let triangles: Vec<u32> = mesh
        .triangles()
        .iter()
        .flat_map(|t| [t[0], t[1], t[2], 0])
        .collect();
    let (offsets, rows) = incidence(mesh);
    let rows = if rows.is_empty() { vec![0u32] } else { rows };
    let make = |data: &[u32]| {
        h.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(data),
                usage: wgpu::BufferUsages::STORAGE,
            })
    };
    let bp = make(&positions);
    let bt = make(&triangles);
    let bo = make(&offsets);
    let br = make(&rows);
    let size = (mesh.vertices().len() * 16) as u64;
    let out = h.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read = h.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let pipeline = if unit { &h.uniform } else { &h.area };
    let layout = pipeline.get_bind_group_layout(0);
    let bind = h.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: bp.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: bt.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: bo.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: br.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: out.as_entire_binding(),
            },
        ],
    });
    let groups = mesh.vertices().len().div_ceil(128) as u32;
    let x = groups.min(65535);
    let y = groups.div_ceil(x);
    let mut encoder = h.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(x, y, 1);
    }
    encoder.copy_buffer_to_buffer(&out, 0, &read, 0, size);
    h.queue.submit([encoder.finish()]);
    let slice = read.slice(..);
    slice.map_async(wgpu::MapMode::Read, |r| r.unwrap());
    h.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let data = slice.get_mapped_range().unwrap();
    let words: &[u32] = bytemuck::cast_slice(&data);
    words.chunks(4).map(|c| [c[0], c[1], c[2], c[3]]).collect()
}

#[test]
#[ignore = "review probe (GPU, about a minute); run with --ignored --nocapture"]
fn review_guarded_pass_decides_only_cpu_bits() {
    let Some(h) = harness() else {
        eprintln!("no adapter");
        return;
    };
    let mut failures = Vec::new();
    let mut totals = (0usize, 0usize);
    for (label, mesh) in meshes() {
        for (unit, weighting) in [
            (false, VertexNormalWeighting::Area),
            (true, VertexNormalWeighting::Uniform),
        ] {
            let cpu = vertex_normals(&mesh, weighting);
            let gpu = guarded(&h, &mesh, unit);
            let mut decided = 0usize;
            let mut flagged = 0usize;
            let mut bad = 0usize;
            for (v, (c, g)) in cpu.iter().zip(&gpu).enumerate() {
                match g[3] {
                    0 => {
                        decided += 1;
                        if c.map(f32::to_bits) != [g[0], g[1], g[2]] {
                            bad += 1;
                            if bad <= 5 {
                                let (offsets, rows) = incidence(&mesh);
                                let row = &rows[offsets[v] as usize..offsets[v + 1] as usize];
                                let tris: Vec<_> = row
                                    .iter()
                                    .take(4)
                                    .map(|&t| {
                                        mesh.triangles()[t as usize]
                                            .map(|i| mesh.vertices()[i as usize].map(f32::to_bits))
                                    })
                                    .collect();
                                failures.push(format!(
                                    "{label} {weighting:?} v{v} (valence {}): cpu {:x?} gpu {:x?}; first triangles (bits) {tris:x?}",
                                    row.len(),
                                    c.map(f32::to_bits),
                                    [g[0], g[1], g[2]]
                                ));
                            }
                        }
                    }
                    1 => flagged += 1,
                    other => failures.push(format!("{label} v{v}: flag {other}")),
                }
            }
            totals.0 += decided;
            totals.1 += flagged;
            let (offsets, rows) = incidence(&mesh);
            let guard_failures = gpu
                .iter()
                .enumerate()
                .filter(|(v, g)| {
                    g[3] == 1
                        && outside_coordinate_guard(
                            &mesh,
                            &rows[offsets[*v] as usize..offsets[*v + 1] as usize],
                        )
                })
                .count();
            eprintln!(
                "{label} {weighting:?}: {decided} decided, {flagged} flagged \
                 ({guard_failures} outside the coordinate guard), {bad} wrong"
            );
            if label == "guard-outside" && decided != 0 {
                failures.push(format!(
                    "{label} {weighting:?}: {decided} decided outside the guard"
                ));
            }
            if bad > 5 {
                failures.push(format!("{label} {weighting:?}: {bad} wrong in total"));
            }
        }
    }
    eprintln!("total: {} decided, {} flagged", totals.0, totals.1);
    for f in &failures {
        eprintln!("FAIL {f}");
    }
    assert!(failures.is_empty());
}

// ----------------------------------------------------------- end to end

fn diff(failures: &mut Vec<String>, label: &str, expected: &[[f32; 3]], actual: &[[f32; 3]]) {
    if expected.len() != actual.len() {
        failures.push(format!(
            "{label}: length {} vs {}",
            expected.len(),
            actual.len()
        ));
        return;
    }
    let mut count = 0usize;
    let mut first = None;
    for (index, (e, a)) in expected.iter().zip(actual).enumerate() {
        if e.map(f32::to_bits) != a.map(f32::to_bits) {
            count += 1;
            first.get_or_insert_with(|| {
                format!(
                    "#{index}: cpu {:x?} gpu {:x?}",
                    e.map(f32::to_bits),
                    a.map(f32::to_bits)
                )
            });
        }
    }
    if count != 0 {
        failures.push(format!(
            "{label}: {count} of {} differ, first {}",
            expected.len(),
            first.unwrap()
        ));
    }
}

#[test]
#[ignore = "review probe (GPU, about a minute); run with --ignored --nocapture"]
fn review_end_to_end_normals_have_cpu_bits() {
    let device = match pollster::block_on(GpuMeshDevice::request_with_backends(backends())) {
        Ok(device) => device,
        Err(GpuMeshAssetError::AdapterUnavailable) => {
            eprintln!("no adapter");
            return;
        }
        Err(error) => panic!("{error}"),
    };
    let mut failures = Vec::new();
    for (label, mesh) in meshes() {
        let started = std::time::Instant::now();
        let mut asset = device.prepare_mesh(&mesh).unwrap();
        match asset.compute_face_normals_resident() {
            Ok(r) => {
                let gpu = pollster::block_on(r.download()).unwrap();
                diff(
                    &mut failures,
                    &format!("{label} face"),
                    &face_normals(&mesh),
                    &gpu,
                );
            }
            Err(error) => {
                eprintln!("{label}: face refused: {error}");
                continue;
            }
        }
        let gpu = pollster::block_on(asset.compute_vertex_normals_resident().unwrap().download())
            .unwrap();
        diff(
            &mut failures,
            &format!("{label} area"),
            &vertex_normals(&mesh, VertexNormalWeighting::Area),
            &gpu,
        );
        let gpu = pollster::block_on(
            asset
                .compute_uniform_vertex_normals_resident()
                .unwrap()
                .download(),
        )
        .unwrap();
        diff(
            &mut failures,
            &format!("{label} uniform"),
            &vertex_normals(&mesh, VertexNormalWeighting::Uniform),
            &gpu,
        );
        // Area again after uniform (the term buffer is reused).
        let gpu = pollster::block_on(asset.compute_vertex_normals_resident().unwrap().download())
            .unwrap();
        diff(
            &mut failures,
            &format!("{label} area again"),
            &vertex_normals(&mesh, VertexNormalWeighting::Area),
            &gpu,
        );
        eprintln!("{label}: {:?}", started.elapsed());
    }
    for f in &failures {
        eprintln!("FAIL {f}");
    }
    assert!(failures.is_empty(), "{} failures", failures.len());
}

// ------------------------------------------------------- f64_add_normal

const ADD_KERNEL: &str = r#"
@group(0) @binding(0) var<storage, read> inputs: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> outputs: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
    let i = id.x + id.y * n.x * 64u;
    if i >= arrayLength(&inputs) {
        return;
    }
    let a = inputs[i].xy;
    let b = inputs[i].zw;
    let r = f64_add_normal(a, b);
    let o = i * 3u;
    outputs[o] = r.value.x;
    outputs[o + 1u] = r.value.y;
    outputs[o + 2u] = select(0u, 1u, r.ok);
}
"#;

fn add_cases() -> Vec<(u64, u64)> {
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    let mut cases = Vec::new();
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
        f64::EPSILON,
        1.0 + f64::EPSILON,
        2.0 - f64::EPSILON,
        0.5,
        2f64.powi(-1022) * 1.5,
        2f64.powi(1023),
    ]
    .iter()
    .map(|x| x.to_bits())
    .chain([
        1u64,
        0x000F_FFFF_FFFF_FFFF,
        0x8000_0000_0000_0001,
        0x7FF0_0000_0000_0001,
        0x7FEF_FFFF_FFFF_FFFF,
    ])
    .collect();
    for &a in &specials {
        for &b in &specials {
            cases.push((a, b));
        }
    }
    let random_mantissa = |rng: &mut Rng| rng.next() & 0x000F_FFFF_FFFF_FFFF;
    while cases.len() < 6_000_000 {
        let sa = (rng.next() & 1) << 63;
        let sb = (rng.next() & 1) << 63;
        let ea = match rng.below(8) {
            0 => 1 + rng.below(80),
            1 => 0x7FE - rng.below(80),
            _ => 1 + rng.below(0x7FE),
        };
        let gap = match rng.below(6) {
            0 => rng.below(3),
            1 => 9 + rng.below(4),
            2 => 52 + rng.below(4),
            3 => 60 + rng.below(8),
            4 => rng.below(70),
            _ => rng.below(2100),
        };
        let eb = ea.saturating_sub(gap).max(0);
        let ma = match rng.below(5) {
            0 => 0x000F_FFFF_FFFF_FFFF,
            1 => 0,
            2 => random_mantissa(&mut rng) & !0x3FF,
            _ => random_mantissa(&mut rng),
        };
        let mb = match rng.below(6) {
            // Near-cancellation partners of a.
            0 => ma ^ (rng.next() & 0xFFF),
            1 => ma,
            2 => 0x000F_FFFF_FFFF_FFFF,
            3 => 1 << rng.below(52),
            4 => 0,
            _ => random_mantissa(&mut rng),
        };
        let a = sa | (ea << 52) | ma;
        let b = sb | (eb << 52) | mb;
        if rng.below(2) == 0 {
            cases.push((a, b))
        } else {
            cases.push((b, a))
        }
    }
    cases
}

#[test]
#[ignore = "review probe (GPU, about a minute); run with --ignored --nocapture"]
fn review_f64_add_normal_matches_the_cpu_when_it_accepts() {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = backends();
    let instance = wgpu::Instance::new(descriptor);
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    })) else {
        eprintln!("no adapter");
        return;
    };
    eprintln!("adapter: {:?}", adapter.get_info().name);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .unwrap();
    let library = include_str!("../src/shaders/gpu_softf64.wgsl");
    let source = format!("{library}\n{ADD_KERNEL}");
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
    let cases = add_cases();
    let words: Vec<u32> = cases
        .iter()
        .flat_map(|&(a, b)| [(a >> 32) as u32, a as u32, (b >> 32) as u32, b as u32])
        .collect();
    let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&words),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let size = cases.len() as u64 * 12;
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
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
    let groups = cases.len().div_ceil(64) as u32;
    let x = groups.min(65535);
    let y = groups.div_ceil(x);
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(x, y, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &read, 0, size);
    queue.submit([encoder.finish()]);
    let slice = read.slice(..);
    slice.map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let data = slice.get_mapped_range().unwrap();
    let out: &[u32] = bytemuck::cast_slice(&data);
    let tame = |x: f64| x == 0.0 || (x.is_finite() && x.abs() >= 2.0 * f64::MIN_POSITIVE);
    let mut accepted = 0usize;
    let mut tame_declined = 0usize;
    let mut wrong = Vec::new();
    let mut accepted_untame = 0usize;
    let mut wrong_total = 0usize;
    let mut wrong_other = 0usize;
    for (i, &(a, b)) in cases.iter().enumerate() {
        let (fa, fb) = (f64::from_bits(a), f64::from_bits(b));
        let expected = (fa + fb).to_bits();
        let got = (u64::from(out[3 * i]) << 32) | u64::from(out[3 * i + 1]);
        let ok = out[3 * i + 2] == 1;
        if ok {
            accepted += 1;
            if !(tame(fa) && tame(fb) && tame(fa + fb)) {
                accepted_untame += 1;
            }
            if got != expected {
                wrong_total += 1;
                if !(fa == fb && (fa + fb).is_infinite()) {
                    wrong_other += 1;
                }
                if wrong.len() < 20 {
                    wrong.push(format!(
                        "{a:016x} + {b:016x}: cpu {expected:016x} gpu {got:016x}"
                    ));
                }
            }
        } else if tame(fa) && tame(fb) && tame(fa + fb) {
            tame_declined += 1;
        }
    }
    eprintln!(
        "{} cases, {accepted} accepted ({accepted_untame} outside the tame set), {tame_declined} tame declined, {wrong_total} wrong ({wrong_other} not a + a overflowing)",
        cases.len()
    );
    for w in &wrong {
        eprintln!("WRONG {w}");
    }
    assert!(wrong.is_empty());
}
