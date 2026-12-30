#![cfg(feature = "gpu-core")]
//! The GPU exact zero-area triangle screen must return exactly the CPU list
//! (same triangles, ascending), and its length must equal the CPU
//! diagnosis' `exact_degenerate_triangles`, at native and WebGPU-default
//! limits (`CRATER_GPU_LIMITS=webgpu-default`).

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_repair_diagnose::exact_degenerate_triangle_ids;
use crater::repair::{RepairResourceLimits, SelfIntersectionPolicy, diagnose_mesh_repair};
use crater::{Mesh, primitives};

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

/// Small deterministic generator (no external crate).
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
}

/// A sphere with appended exact and near degeneracies of every kind the
/// filters must separate: repeated indices, coincident positions, exactly
/// collinear triples (in one, two and three projections), one-ulp
/// perturbations, -0.0, subnormal, tiny and huge finite coordinates.
fn defective(segments: u32, rings: u32, seed: u64) -> Mesh {
    let base = primitives::deformed_sphere(1.0, segments, rings).unwrap();
    let mut vertices = base.vertices().to_vec();
    let mut triangles = base.triangles().to_vec();
    let add = |points: [[f32; 3]; 3], vertices: &mut Vec<[f32; 3]>| {
        let first = vertices.len() as u32;
        vertices.extend_from_slice(&points);
        [first, first + 1, first + 2]
    };
    let up = |value: f32| f32::from_bits(value.to_bits() + 1);
    let tiny = f32::from_bits(1); // smallest subnormal
    let specials: Vec<[[f32; 3]; 3]> = vec![
        [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]],
        [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [up(2.0), 2.0, 2.0]],
        [[0.1, 0.2, 0.3], [0.2, 0.4, 0.6], [0.3, 0.6, 0.9]],
        [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, tiny, 0.0]],
        [[-0.0, 0.0, 0.0], [0.0, -0.0, 0.0], [5.0, 5.0, 5.0]],
        [[tiny, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[tiny, tiny, 0.0], [2.0 * tiny, 2.0 * tiny, 0.0], [3.0 * tiny, 3.0 * tiny, 0.0]],
        [[1.0e-35, 0.0, 0.0], [0.0, 1.0e-35, 0.0], [0.0, 0.0, 1.0e-35]],
        [[3.0e9, 1.0, 0.0], [6.0e9, 2.0, 0.0], [9.0e9, 3.0, 0.0]],
        [[3.0e9, 1.0, 0.0], [6.0e9, 2.0, 0.0], [9.0e9, up(3.0), 0.0]],
        [[1.0e-20, 1.0e-20, 0.0], [2.0e-20, 2.0e-20, 0.0], [3.0e-20, 3.0e-20, 0.0]],
        [[3.0e38, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        [[f32::MAX, 1.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        [[0.5, 0.25, 0.125], [0.5, 0.25, 0.125], [7.0, 3.0, 1.0]],
    ];
    for points in &specials {
        let triangle = add(*points, &mut vertices);
        triangles.push(triangle);
    }
    // Repeated indices into the sphere.
    let mut rng = Lcg(seed);
    let base_vertices = base.vertex_count() as u32;
    for _ in 0..64 {
        let a = rng.next() % base_vertices;
        let b = rng.next() % base_vertices;
        triangles.push([a, a, b]);
    }
    // Collinear triples on random lines, with small integer steps (exactly
    // collinear in f32) and with a one-ulp nudge (not collinear).
    for index in 0..256 {
        let origin = [
            (rng.next() % 1000) as f32 * 0.125,
            (rng.next() % 1000) as f32 * 0.125,
            (rng.next() % 1000) as f32 * 0.125,
        ];
        let step = [
            (rng.next() % 16) as f32,
            (rng.next() % 16) as f32,
            (rng.next() % 16) as f32 + 1.0,
        ];
        let point = |k: f32| std::array::from_fn(|axis| origin[axis] + k * step[axis]);
        let mut third: [f32; 3] = point(3.0);
        if index % 2 == 1 {
            third[(index / 2) % 3] = up(third[(index / 2) % 3]);
        }
        let triangle = add([point(0.0), point(1.0), third], &mut vertices);
        triangles.push(triangle);
    }
    // Interleave the defects with the sphere so the packed words mix
    // classes.
    let count = triangles.len();
    for index in 0..count {
        let other = rng.next() as usize % count;
        triangles.swap(index, other);
    }
    Mesh::new(vertices, triangles).unwrap()
}

#[test]
fn gpu_exact_degenerate_triangles_equal_cpu() {
    let Some(device) = device() else {
        eprintln!("no GPU adapter");
        return;
    };
    check_device(&device);
}

/// D3D12 flushes subnormals; the range test on the raw bits must keep the
/// subnormal fixtures off the certified paths there too.
#[test]
fn gpu_exact_degenerate_triangles_equal_cpu_on_dx12() {
    let device = match pollster::block_on(GpuMeshDevice::request_with_backends(wgpu::Backends::DX12)) {
        Ok(device) => device,
        Err(error) => {
            eprintln!("no dx12 device: {error}");
            return;
        }
    };
    eprintln!("backend {:?}", device.adapter_backend());
    check_device(&device);
}

fn check_device(device: &GpuMeshDevice) {
    let screen = device.repair_diagnose_screen().unwrap();
    let mut fixtures = vec![
        primitives::deformed_sphere(1.0, 24, 16).unwrap(),
        defective(24, 16, 1),
        defective(97, 61, 2),
        defective(512, 384, 3),
    ];
    // A single triangle, and a tail that does not fill its packed word.
    fixtures.push(Mesh::new(vec![[0.0; 3], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], vec![[0, 1, 2]]).unwrap());
    let mut host_total = 0;
    for (index, mesh) in fixtures.iter().enumerate() {
        let cpu = exact_degenerate_triangle_ids(mesh);
        let diagnosis =
            diagnose_mesh_repair(mesh, SelfIntersectionPolicy::Disabled, RepairResourceLimits::default())
                .unwrap();
        assert_eq!(cpu.len(), diagnosis.exact_degenerate_triangles, "fixture {index}: CPU reference");
        let gpu = pollster::block_on(screen.exact_degenerate_triangles(mesh)).unwrap();
        assert!(!gpu.cpu_fallback, "fixture {index}: GPU skipped");
        assert_eq!(gpu.triangles, cpu, "fixture {index}: GPU list");
        host_total += gpu.host_decisions;
        eprintln!(
            "fixture {index}: F={} degenerate {} host decisions {}",
            mesh.triangle_count(),
            cpu.len(),
            gpu.host_decisions
        );
    }
    // The subnormal and huge-coordinate fixtures must reach the host path.
    assert!(host_total > 0);
}

fn stats(mut samples: Vec<f64>) -> String {
    let one_hit = samples[0];
    samples.sort_by(f64::total_cmp);
    let at = |q: f64| samples[((samples.len() - 1) as f64 * q).round() as usize];
    format!("{one_hit:.3} / {:.3} / {:.3} / {:.3}", at(0.5), at(0.95), at(0.99))
}

/// Timing screen (run under the shared GPU lock):
/// `cargo test --release --features gpu --test gpu_repair_diagnose -- --ignored --nocapture`.
/// gpu-cpu: upload, classify, readback and host decisions, list on the host.
/// cpu-only: `exact_degenerate_triangle_ids` (rayon), the CPU's own work.
#[test]
#[ignore]
fn gpu_exact_degenerate_triangles_timing() {
    let Some(device) = device() else {
        eprintln!("no GPU adapter");
        return;
    };
    let screen = device.repair_diagnose_screen().unwrap();
    let scales = [
        ("small", 22u32, 23u32, 41usize),
        ("medium", 174, 88, 41),
        ("huge", 724, 362, 21),
        ("giant", 1630, 814, 11),
    ];
    for (name, segments, rings, samples) in scales {
        let mesh = defective(segments, rings, 7);
        let expected = exact_degenerate_triangle_ids(&mesh);
        let mut cpu = Vec::new();
        let mut gpu = Vec::new();
        let mut host = 0;
        // Interleaved A/B.
        for _ in 0..samples {
            let start = std::time::Instant::now();
            let list = exact_degenerate_triangle_ids(&mesh);
            cpu.push(start.elapsed().as_secs_f64() * 1e3);
            assert_eq!(list, expected);
            let start = std::time::Instant::now();
            let result = pollster::block_on(screen.exact_degenerate_triangles(&mesh)).unwrap();
            gpu.push(start.elapsed().as_secs_f64() * 1e3);
            assert_eq!(result.triangles, expected);
            host = result.host_decisions;
        }
        let median = |values: &Vec<f64>| {
            let mut sorted = values.clone();
            sorted.sort_by(f64::total_cmp);
            sorted[sorted.len() / 2]
        };
        eprintln!(
            "{name} x1 F={} degenerate {} host {host} | cpu-only {} | gpu-cpu {} | speedup {:.2}x",
            mesh.triangle_count(),
            expected.len(),
            stats(cpu.clone()),
            stats(gpu.clone()),
            median(&cpu) / median(&gpu)
        );
    }
}

/// Triangle pairs whose self-intersection verdict depends on coordinates a
/// subnormal-flushing device (D3D12) cannot tell apart: corners that differ
/// only by a subnormal (equal after a flush, so a false "zero-area"
/// certificate would skip a proper crossing), boxes separated only by
/// subnormals (overlapping after a flush, so a false broad-phase pair),
/// -0.0 against 0.0, and one-ulp-apart normal coordinates (separated and
/// exactly touching boxes).
fn subnormal_contacts() -> Mesh {
    let tiny = f32::from_bits(1);
    let tiny2 = f32::from_bits(2);
    let up = |value: f32| f32::from_bits(value.to_bits() + 1);
    let mut vertices: Vec<[f32; 3]> = Vec::new();
    let mut triangles = Vec::new();
    let mut add = |points: [[f32; 3]; 3]| {
        let first = vertices.len() as u32;
        vertices.extend_from_slice(&points);
        triangles.push([first, first + 1, first + 2]);
    };
    // A sliver in z = 0 whose first two corners differ only in a subnormal
    // x, crossed properly by a triangle in the plane x = tiny.
    add([[tiny2, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    add([[tiny, 0.25, -1.0], [tiny, 0.25, 1.0], [tiny, 2.0, 0.0]]);
    // Boxes separated in x only by subnormals: tiny < tiny2.
    add([[-1.0, 5.0, 5.0], [tiny, 6.0, 5.0], [-1.0, 5.0, 6.0]]);
    add([[tiny2, 5.5, 5.2], [1.0, 5.0, 5.0], [1.0, 6.0, 6.0]]);
    // -0.0 against 0.0: the same point under two indices.
    add([[-0.0, 10.0, 10.0], [1.0, 10.0, 10.0], [0.0, 11.0, 10.0]]);
    add([[0.0, 10.0, 10.0], [0.0, 10.0, 11.0], [-1.0, 11.0, 11.0]]);
    add([[-0.0, -0.0, 20.0], [1.0, -0.0, 20.0], [-0.0, 1.0, 20.0]]);
    add([[0.25, 0.25, 19.5], [0.25, 0.25, 20.5], [2.0, 2.0, 21.0]]);
    // One ulp apart (normal): separated boxes, then exactly touching ones.
    add([[20.0, 0.0, 0.0], [21.0, 0.0, 0.0], [20.0, 1.0, 0.0]]);
    add([[up(21.0), 0.0, -1.0], [22.0, 0.5, 1.0], [22.0, 0.0, 1.0]]);
    add([[21.0, 0.0, -1.0], [21.0, 0.0, 1.0], [23.0, 0.5, 0.0]]);
    add([[20.5, 0.25, up(0.0)], [20.5, 0.25, -1.0], [20.0, 0.75, -0.5]]);
    Mesh::new(vertices, triangles).unwrap()
}

/// The self-intersection diagnosis of `subnormal_contacts` must equal the
/// CPU's on a forced D3D12 device and on the default device.
#[test]
fn gpu_self_intersections_with_subnormals_equal_cpu_on_dx12() {
    let mesh = subnormal_contacts();
    let limits = RepairResourceLimits::default();
    let cpu = diagnose_mesh_repair(&mesh, SelfIntersectionPolicy::Diagnose, limits).unwrap();
    // The fixture must exercise the crossing that a flush would hide.
    assert!(
        cpu.self_intersections
            .contacts
            .iter()
            .any(|contact| (contact.triangle_a, contact.triangle_b) == (0, 1)),
        "{:?}",
        cpu.self_intersections
    );
    let mut devices = Vec::new();
    match pollster::block_on(GpuMeshDevice::request_with_backends(wgpu::Backends::DX12)) {
        Ok(device) => devices.push(device),
        Err(error) => eprintln!("no dx12 device: {error}"),
    }
    devices.extend(device());
    for device in devices {
        eprintln!("backend {:?}", device.adapter_backend());
        let mut repair = device.mesh_repair().unwrap();
        for policy in [SelfIntersectionPolicy::Disabled, SelfIntersectionPolicy::Diagnose] {
            let cpu = diagnose_mesh_repair(&mesh, policy, limits).unwrap();
            let gpu = pollster::block_on(repair.diagnose(&mesh, policy, limits)).unwrap();
            assert_eq!(gpu, cpu, "{:?} {policy:?}", device.adapter_backend());
        }
    }
}
