#![cfg(feature = "gpu-core")]

use std::f64::consts::{FRAC_PI_2, PI};

use crater::features::extract_crease_edges;
use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_creases::GpuPreparedCreases;
use crater::gpu_host_emit::GpuHostEmitter;
use crater::{Mesh, primitives};

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

/// GPU creases are exactly the CPU's.
fn check(name: &str, mesh: &Mesh, angle: f64, gpu: &[[u32; 2]]) {
    let cpu = extract_crease_edges(mesh, angle).unwrap();
    assert!(
        gpu == cpu.as_slice(),
        "{name} at {angle} rad: GPU {} creases, CPU {}; first difference {:?}",
        gpu.len(),
        cpu.len(),
        gpu.iter()
            .zip(&cpu)
            .position(|(a, b)| a != b)
            .unwrap_or(gpu.len().min(cpu.len()))
    );
}

fn soup() -> Mesh {
    // Open, non-manifold, flipped and collapsed pieces next to a closed box.
    let cube = primitives::cube(1.0).unwrap();
    let base = cube.vertex_count() as u32;
    let mut vertices = cube.vertices().to_vec();
    vertices.extend([
        [3.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
        [3.0, 1.0, 0.0],
        [3.0, 0.0, 1.0],
        [4.0, 1.0, 0.5],
    ]);
    let mut triangles = cube.triangles().to_vec();
    triangles.extend([
        [base, base + 1, base + 2],
        [base + 1, base, base + 3],
        [base, base + 1, base + 4],
        [base + 2, base + 1, base + 4],
        [base, base, base + 2],
    ]);
    Mesh::new(vertices, triangles).unwrap()
}

/// xorshift64*: deterministic test randomness.
struct Random(u64);

impl Random {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// A random rotation (unit quaternion) as a 3x3 matrix.
    fn rotation(&mut self) -> [[f64; 3]; 3] {
        let (u1, u2, u3) = (self.unit(), self.unit(), self.unit());
        let (a, b) = ((1.0 - u1).sqrt(), u1.sqrt());
        let (w, x, y, z) = (
            a * (2.0 * PI * u2).sin(),
            a * (2.0 * PI * u2).cos(),
            b * (2.0 * PI * u3).sin(),
            b * (2.0 * PI * u3).cos(),
        );
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ]
    }
}

/// Builds a mesh of disjoint hinges: two triangles over the edge (0,0,0)-
/// (1,0,0) whose normals meet at `alpha` (the second triangle's apex
/// height `h` sets its area), rotated, scaled and offset, rounded to f32.
struct Hinges {
    vertices: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
}

impl Hinges {
    fn new() -> Self {
        Self {
            vertices: Vec::new(),
            triangles: Vec::new(),
        }
    }

    fn push(&mut self, alpha: f64, h: f64, rotation: [[f64; 3]; 3], scale: f64, offset: [f64; 3]) {
        let points = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [0.5, -h * alpha.cos(), h * alpha.sin()],
        ];
        let base = self.vertices.len() as u32;
        for p in points {
            let mut q = [0.0f32; 3];
            for (axis, (row, out)) in rotation.iter().zip(&mut q).enumerate() {
                let v = row[0] * p[0] + row[1] * p[1] + row[2] * p[2];
                *out = (v * scale + offset[axis]) as f32;
            }
            self.vertices.push(q);
        }
        self.triangles
            .extend([[base, base + 1, base + 2], [base + 1, base, base + 3]]);
    }

    fn mesh(self) -> Mesh {
        Mesh::new(self.vertices, self.triangles).unwrap()
    }
}

const IDENTITY: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Hinges at the threshold: angles theta + k * step for several steps down
/// to below f64 resolution, random rotations, and the coordinate ranges
/// (`scale`, `offset`) where f32 loses the most.
fn threshold_hinges(theta: f64, scale: f64, offset: [f64; 3], seed: u64) -> Mesh {
    let mut random = Random(seed);
    let mut hinges = Hinges::new();
    for step in [1e-5, 1e-7, 1e-9, 1e-12, 1e-15, 0.0] {
        for k in -6..=6 {
            let alpha = (theta + k as f64 * step).clamp(0.0, PI);
            hinges.push(alpha, 1.0, IDENTITY, scale, offset);
            let rotation = random.rotation();
            hinges.push(alpha, 0.7 + random.unit(), rotation, scale, offset);
        }
    }
    hinges.mesh()
}

/// Sliver hinges around the CPU's degenerate limit |c| = 1e-6 * L^2, folded
/// well above and below the threshold.
fn sliver_hinges(seed: u64) -> Mesh {
    let mut random = Random(seed);
    let mut hinges = Hinges::new();
    for h in [
        1e-7, 5e-7, 9.9e-7, 9.99999e-7, 1e-6, 1.000001e-6, 1.01e-6, 2e-6, 4e-6, 7.6e-6, 7.7e-6,
        1e-5, 1e-4,
    ] {
        for alpha in [0.1, 0.6, 1.0, 2.5, 3.1] {
            let rotation = random.rotation();
            hinges.push(alpha, h, IDENTITY, 1.0, [0.0; 3]);
            hinges.push(alpha, h * (1.0 + 1e-7), rotation, 1.0, [0.0; 3]);
            hinges.push(alpha, h, rotation, 1e3, [1e6, -2e6, 3e5]);
        }
    }
    hinges.mesh()
}

fn rotated(mesh: &Mesh, seed: u64) -> Mesh {
    let rotation = Random(seed).rotation();
    let vertices = mesh
        .vertices()
        .iter()
        .map(|p| {
            rotation.map(|row| {
                (row[0] * f64::from(p[0]) + row[1] * f64::from(p[1]) + row[2] * f64::from(p[2]))
                    as f32
            })
        })
        .collect();
    Mesh::new(vertices, mesh.triangles().to_vec()).unwrap()
}

fn octahedron() -> Mesh {
    let vertices = vec![
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let triangles = vec![
        [0, 2, 4],
        [2, 1, 4],
        [1, 3, 4],
        [3, 0, 4],
        [2, 0, 5],
        [1, 2, 5],
        [3, 1, 5],
        [0, 3, 5],
    ];
    Mesh::new(vertices, triangles).unwrap()
}

/// A flat grid (every interior edge has d = 1 in f64 or next to it).
fn grid(n: u32, scale: f32, offset: f32) -> Mesh {
    let mut vertices = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            vertices.push([offset + i as f32 * scale, offset + j as f32 * scale, offset]);
        }
    }
    let mut triangles = Vec::new();
    let at = |i: u32, j: u32| j * (n + 1) + i;
    for j in 0..n {
        for i in 0..n {
            triangles.push([at(i, j), at(i + 1, j), at(i + 1, j + 1)]);
            triangles.push([at(i, j), at(i + 1, j + 1), at(i, j + 1)]);
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

const DEGREES: [f64; 7] = [0.5, 1.0, 10.0, 30.0, 89.0, 179.0, 180.0];

/// The four routes (screen; all through the software-f64 prefilter; all
/// through the full software-f64 path; all through the host) agree with the
/// CPU, resident and emitted.
fn check_all_routes(device: &GpuMeshDevice, name: &str, mesh: &Mesh, angles: &[f64]) -> u32 {
    let asset = device.prepare_mesh(mesh).unwrap();
    let mut prepared = device.prepare_creases(&asset).unwrap();
    let mut host_records = 0;
    for (force_exact, force_full, force_host) in [
        (false, false, false),
        (true, false, false),
        (true, true, false),
        (true, true, true),
    ] {
        prepared.set_exactness_test_mode(force_exact, force_full, force_host);
        let route = format!("{name} exact={force_exact} full={force_full} host={force_host}");
        for &angle in angles {
            let mut resident = prepared.extract_resident(angle).unwrap();
            pollster::block_on(resident.wait_retain()).unwrap();
            if !force_exact {
                host_records += resident.exactness_counts().1;
            }
            let gpu = pollster::block_on(resident.download()).unwrap();
            check(&route, mesh, angle, &gpu);
            let mut emitter = GpuHostEmitter::<GpuPreparedCreases>::new();
            let emitted = pollster::block_on(emitter.emit(&mut prepared, angle)).unwrap();
            check(&format!("{route} emitted"), mesh, angle, &emitted);
        }
    }
    prepared.set_exactness_test_mode(false, false, false);
    host_records
}

#[test]
fn gpu_crease_edges_match_cpu() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let cases = [
        ("deformed", primitives::deformed_sphere(1.0, 300, 230).unwrap()),
        ("small", primitives::deformed_sphere(1.0, 32, 16).unwrap()),
        // Either side of the 4,096-edge single-workgroup path.
        ("small-limit", primitives::deformed_sphere(1.0, 64, 21).unwrap()),
        ("above-small-limit", primitives::deformed_sphere(1.0, 64, 23).unwrap()),
        ("cube", primitives::cube(2.0).unwrap()),
        ("soup", soup()),
    ];
    for (name, mesh) in &cases {
        let asset = device.prepare_mesh(mesh).unwrap();
        let edges = asset.incidence().edges().len();
        match *name {
            "small-limit" => assert!(edges <= 4096, "{edges}"),
            "above-small-limit" => assert!(edges > 4096, "{edges}"),
            _ => {}
        }
        let mut prepared = device.prepare_creases(&asset).unwrap();
        for degrees in DEGREES {
            let angle = degrees.to_radians();
            let gpu = pollster::block_on(prepared.extract_resident(angle).unwrap().download())
                .unwrap();
            check(name, mesh, angle, &gpu);
        }
    }
}

/// The exact software-f64 path and the host path reproduce the CPU on whole
/// meshes, not only near the threshold.
#[test]
fn gpu_crease_exact_routes_match_cpu() {
    let Some(device) = device() else { return };
    let angles: Vec<f64> = [0.25, 1.0, 30.0, 90.0, 179.0]
        .iter()
        .map(|d: &f64| d.to_radians())
        .collect();
    for (name, mesh) in [
        ("deformed", primitives::deformed_sphere(1.0, 96, 64).unwrap()),
        ("small", primitives::deformed_sphere(1.0, 32, 16).unwrap()),
        ("soup", soup()),
    ] {
        check_all_routes(&device, name, &mesh, &angles);
    }
}

/// Edges exactly at the threshold: axis-aligned and rotated cubes at pi/2
/// (dot products 0 and ~1e-17), the octahedron at its own normal angle
/// acos(1/3), flat grids at 0 (dot products 1 and 1 - 2^-53) and every mesh
/// at 0 and pi.
#[test]
fn gpu_creases_exactly_at_the_threshold() {
    let Some(device) = device() else { return };
    let cube = primitives::cube(2.0).unwrap();
    let octahedron_angle = (1.0f64 / 3.0).acos();
    let cases = [
        ("cube", cube.clone(), vec![0.0, FRAC_PI_2, PI]),
        ("rotated cube", rotated(&cube, 7), vec![0.0, FRAC_PI_2, PI]),
        ("octahedron", octahedron(), vec![octahedron_angle, PI - octahedron_angle]),
        ("rotated octahedron", rotated(&octahedron(), 11), vec![octahedron_angle]),
        ("grid", grid(40, 0.1, 0.0), vec![0.0, 1e-9, PI]),
        ("offset grid", grid(40, 0.37, 1.0e6), vec![0.0, PI]),
        ("rotated grid", rotated(&grid(40, 0.1, 0.0), 5), vec![0.0, 1e-9]),
    ];
    let mut host_records = 0;
    for (name, mesh, angles) in &cases {
        host_records += check_all_routes(&device, name, mesh, angles);
    }
    // The rotated cube's 90-degree edges reach the host's acos.
    assert!(host_records > 0);
}

/// Hinges folded at the threshold to within 1e-15 rad, at large offsets and
/// tiny (subnormal) scales.
#[test]
fn gpu_crease_hinges_at_the_threshold() {
    let Some(device) = device() else { return };
    for (theta, scale, offset) in [
        (30f64.to_radians(), 1.0, [0.0; 3]),
        (0.25f64.to_radians(), 1.0, [0.0; 3]),
        (FRAC_PI_2, 1.0, [0.0; 3]),
        (2.9, 1.0, [0.0; 3]),
        (30f64.to_radians(), 1.0, [1.0e6, -3.0e7, 2.5e6]),
        (FRAC_PI_2, 1e-3, [1.0e4, 1.0e4, -1.0e4]),
        (30f64.to_radians(), 1e-30, [0.0; 3]),
        (30f64.to_radians(), 1e-40, [0.0; 3]),
        (30f64.to_radians(), 1e30, [0.0; 3]),
    ] {
        let mesh = threshold_hinges(theta, scale, offset, 3);
        // Below the single-workgroup limit, then the multi-pass path.
        let mut big = threshold_hinges(theta, scale, offset, 3);
        for seed in 4..30 {
            let more = threshold_hinges(theta, scale, offset, seed);
            let base = big.vertex_count() as u32;
            let mut vertices = big.vertices().to_vec();
            vertices.extend_from_slice(more.vertices());
            let mut triangles = big.triangles().to_vec();
            triangles.extend(more.triangles().iter().map(|t| t.map(|v| v + base)));
            big = Mesh::new(vertices, triangles).unwrap();
        }
        let name = format!("hinges theta={theta} scale={scale} offset={offset:?}");
        let angles = [theta, theta.next_up().min(PI), theta.next_down().max(0.0)];
        check_all_routes(&device, &name, &mesh, &angles);
        check_all_routes(&device, &format!("{name} x27"), &big, &angles);
    }
}

/// Sliver triangles on both sides of the CPU's degenerate limit.
#[test]
fn gpu_crease_slivers_match_cpu() {
    let Some(device) = device() else { return };
    let angles: Vec<f64> = [0.0, 0.25, 30.0, 90.0, 150.0, 180.0]
        .iter()
        .map(|d: &f64| d.to_radians())
        .collect();
    check_all_routes(&device, "slivers", &sliver_hinges(17), &angles);
}

/// Small (single-workgroup) and large members in one group submission.
#[test]
fn gpu_crease_groups_match_cpu() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let meshes = [
        primitives::deformed_sphere(1.0, 32, 16).unwrap(),
        primitives::deformed_sphere(1.0, 160, 96).unwrap(),
        soup(),
        primitives::deformed_sphere(1.0, 64, 23).unwrap(),
        primitives::cube(2.0).unwrap(),
        rotated(&primitives::cube(2.0).unwrap(), 7),
    ];
    let assets: Vec<_> = meshes.iter().map(|m| device.prepare_mesh(m).unwrap()).collect();
    let mut prepared: Vec<_> = assets
        .iter()
        .map(|asset| device.prepare_creases(asset).unwrap())
        .collect();
    assert!(
        GpuPreparedCreases::extract_resident_group([], 0.5)
            .unwrap()
            .is_empty()
    );
    // An invalid angle is rejected before anything is recorded.
    assert!(GpuPreparedCreases::extract_resident_group(prepared.iter_mut(), 4.0).is_err());
    // A member of another device is rejected, not silently empty.
    let other = pollster::block_on(GpuMeshDevice::request()).unwrap();
    let other_asset = other.prepare_mesh(&meshes[0]).unwrap();
    let mut foreign = other.prepare_creases(&other_asset).unwrap();
    assert!(matches!(
        GpuPreparedCreases::extract_resident_group([&mut prepared[0], &mut foreign], 0.5),
        Err(GpuMeshAssetError::ForeignGroupMember { index: 1 })
    ));
    let angles = DEGREES.map(f64::to_radians);
    for angle in angles.into_iter().chain([FRAC_PI_2]) {
        let outputs =
            GpuPreparedCreases::extract_resident_group(prepared.iter_mut(), angle).unwrap();
        for (index, (output, mesh)) in outputs.into_iter().zip(&meshes).enumerate() {
            let gpu = pollster::block_on(output.download()).unwrap();
            check(&format!("member {index}"), mesh, angle, &gpu);
        }
    }
}
