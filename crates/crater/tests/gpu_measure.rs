#![cfg(feature = "gpu-core")]

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::{Mesh, primitives, signed_volume, surface_area};

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

fn assert_close(name: &str, what: &str, gpu: f64, cpu: f64, magnitude: f64) {
    // The documented bound (`gpu_measure`): 2^-38 of the summed term
    // magnitudes against the exact value, which the f64 CPU meets far
    // closer; 2^-37 leaves room for the CPU's own rounding.
    assert!(
        (gpu - cpu).abs() <= magnitude * 2.0f64.powi(-37) + 1.0e-30,
        "{name} {what}: GPU {gpu}, CPU {cpu}, bound {}",
        magnitude * 2.0f64.powi(-37)
    );
}

/// (Σ |b - a| |c - a| / 2, Σ |a| |b| |c| / 6): the magnitudes the area and
/// volume bounds scale with.
fn magnitudes(mesh: &Mesh) -> (f64, f64) {
    let v = |index: u32| glam::DVec3::from(mesh.vertices()[index as usize].map(f64::from));
    mesh.triangles().iter().fold((0.0, 0.0), |(area, volume), &[a, b, c]| {
        let (a, b, c) = (v(a), v(b), v(c));
        (
            area + (b - a).length() * (c - a).length() / 2.0,
            volume + a.length() * b.length() * c.length() / 6.0,
        )
    })
}

#[test]
fn resident_area_and_volume_match_cpu_and_follow_position_updates() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let soup = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [2.0, 2.0, 2.0],
        ],
        vec![[0, 1, 2], [0, 2, 3], [1, 1, 4], [0, 1, 2]],
    )
    .unwrap();
    // The far-index variant takes each second corner from a duplicate of
    // the vertex array, beyond 16-bit corner differences, so it measures
    // through the asset's own topology instead of the compact copy.
    let large = primitives::deformed_sphere(1.0, 300, 230).unwrap();
    let count = large.vertices().len() as u32;
    let far = Mesh::new(
        large
            .vertices()
            .iter()
            .chain(large.vertices())
            .copied()
            .collect(),
        large
            .triangles()
            .iter()
            .map(|&[a, b, c]| [a, b + count, c])
            .collect(),
    )
    .unwrap();
    let meshes = [
        ("large", large.clone()),
        ("far-indices", far),
        ("uv-sphere", primitives::uv_sphere(2.5, 32, 16).unwrap()),
        ("cube", primitives::cube(3.0).unwrap()),
        // Far from the origin at scale 1000: the origin-referenced volume
        // terms cancel to six orders below their magnitude.
        (
            "far-scaled",
            Mesh::new(
                large
                    .vertices()
                    .iter()
                    .map(|&[x, y, z]| [x * 1000.0 + 4096.0, y * 1000.0 - 3000.0, z * 1000.0 + 512.0])
                    .collect(),
                large.triangles().to_vec(),
            )
            .unwrap(),
        ),
        ("soup", soup),
    ];
    for (name, mesh) in &meshes {
        let mut asset = device.prepare_mesh(mesh).unwrap();
        let mut measurement = device.prepare_measurement(&asset).unwrap();
        let gpu = pollster::block_on(measurement.measure_resident().unwrap().download()).unwrap();
        let area = surface_area(mesh);
        assert_close(name, "area", gpu.surface_area, area, magnitudes(mesh).0);
        assert_close(name, "volume", gpu.signed_volume, signed_volume(mesh), magnitudes(mesh).1);
        // A resident position update is measured without re-preparation.
        let moved: Vec<[f32; 3]> = mesh
            .vertices()
            .iter()
            .map(|&[x, y, z]| [x * 1.5 + 0.25, y * 0.75, z * 1.25])
            .collect();
        asset.update_positions(0, &moved).unwrap();
        let moved_mesh = Mesh::new(moved, mesh.triangles().to_vec()).unwrap();
        let mut resident = measurement.measure_resident().unwrap();
        pollster::block_on(resident.wait_retain()).unwrap();
        let gpu = pollster::block_on(resident.download()).unwrap();
        let area = surface_area(&moved_mesh);
        assert_close(name, "moved area", gpu.surface_area, area, magnitudes(&moved_mesh).0);
        assert_close(
            name,
            "moved volume",
            gpu.signed_volume,
            signed_volume(&moved_mesh),
            magnitudes(&moved_mesh).1,
        );
    }
}

/// Groups of 1 to 21 members (several combination dispatches at the WebGPU
/// default binding limit and beyond 16 members natively), mixed sizes and
/// topologies, repeated so cached bind groups are reused and replaced.
#[test]
fn resident_group_measurements_match_cpu() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let meshes: Vec<Mesh> = (0..21)
        .map(|k| match k % 4 {
            0 => primitives::deformed_sphere(1.0 + k as f32 * 0.1, 40 + k, 20 + k).unwrap(),
            1 => primitives::uv_sphere(0.5 + k as f32 * 0.05, 16 + k, 8).unwrap(),
            2 => primitives::cube(1.0 + k as f32).unwrap(),
            _ => primitives::deformed_sphere(2.0, 300, 230).unwrap(),
        })
        .collect();
    let assets: Vec<_> = meshes.iter().map(|mesh| device.prepare_mesh(mesh).unwrap()).collect();
    let mut prepared: Vec<_> = assets
        .iter()
        .map(|asset| device.prepare_measurement(asset).unwrap())
        .collect();
    for (round, size) in [1usize, 2, 3, 4, 5, 9, 10, 16, 17, 21, 10, 3, 21].into_iter().enumerate() {
        // Rotate which members form the group so different sets are cached.
        let offset = round % 3;
        let mut members: Vec<(usize, &mut _)> = prepared
            .iter_mut()
            .enumerate()
            .skip(offset)
            .take(size)
            .collect();
        if members.len() < size {
            continue;
        }
        let indices: Vec<usize> = members.iter().map(|(index, _)| *index).collect();
        let outputs = crater::gpu_measure::GpuPreparedMeasurement::measure_resident_group(
            members.iter_mut().map(|(_, member)| &mut **member),
        )
        .unwrap();
        for (output, index) in outputs.into_iter().zip(indices) {
            let gpu = pollster::block_on(output.download()).unwrap();
            let mesh = &meshes[index];
            let area = surface_area(mesh);
            let name = format!("group of {size}, member {index}");
            assert_close(&name, "area", gpu.surface_area, area, magnitudes(mesh).0);
            assert_close(&name, "volume", gpu.signed_volume, signed_volume(mesh), magnitudes(mesh).1);
        }
    }
}

/// Reruns the measurement tests in a child process capped at the WebGPU
/// default limits that browsers guarantee (four members per combination).
#[test]
fn resident_measurements_match_cpu_with_webgpu_default_limits() {
    if std::env::var("CRATER_GPU_LIMITS").as_deref() == Ok("webgpu-default") {
        return;
    }
    if device().is_none() {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    }
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["resident_", "--skip", "webgpu_default", "--test-threads", "1"])
        .env("CRATER_GPU_LIMITS", "webgpu-default")
        .status()
        .unwrap();
    assert!(status.success());
}

/// The compact topology at its extreme corner differences (+32767 and
/// -32768, mixed signs) measures bit for bit like the asset topology, which
/// one extra zero-term triangle at difference +32768 forces.
#[test]
fn compact_topology_extreme_differences_match_asset_topology() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let count = 80_000u32;
    let vertices: Vec<[f32; 3]> = (0..count)
        .map(|i| {
            let t = i as f32 * 0.001;
            [t.sin() * (1.0 + 0.1 * t), t.cos(), (i % 97) as f32 * 0.01]
        })
        .collect();
    let mut triangles = Vec::new();
    for a in (32_768..count - 32_767).step_by(7) {
        triangles.push([a, a + 32_767, a - 32_768]);
        triangles.push([a, a - 32_768, a + 32_767]);
        triangles.push([a, a + 1, a - 32_768]);
    }
    let compact = Mesh::new(vertices.clone(), triangles.clone()).unwrap();
    let mut forced = triangles;
    forced.push([0, 32_768, 32_768]);
    let forced = Mesh::new(vertices, forced).unwrap();
    let measure = |mesh: &Mesh| {
        let asset = device.prepare_mesh(mesh).unwrap();
        let mut measurement = device.prepare_measurement(&asset).unwrap();
        let bytes = measurement.resident_bytes();
        let value = pollster::block_on(measurement.measure_resident().unwrap().download()).unwrap();
        (value, bytes)
    };
    let (a, compact_bytes) = measure(&compact);
    let (b, forced_bytes) = measure(&forced);
    assert_eq!(a.surface_area.to_bits(), b.surface_area.to_bits());
    assert_eq!(a.signed_volume.to_bits(), b.signed_volume.to_bits());
    // The compact copy is counted: 8 bytes per triangle.
    assert!(compact_bytes >= compact.triangle_count() as u64 * 8);
    assert!(forced_bytes < compact.triangle_count() as u64 * 8);
    let area = surface_area(&compact);
    assert_close("extreme", "area", a.surface_area, area, magnitudes(&compact).0);
    assert_close("extreme", "volume", a.signed_volume, signed_volume(&compact), magnitudes(&compact).1);
}

/// The GPU result equals its CPU definition
/// ([`crater::gpu_measure::reference_measurement`]) bit for bit: grid
/// spheres, permuted triangles, far-from-origin and scaled copies, a cube,
/// the far-index (asset topology) mesh and random soups over wide magnitude
/// ranges (which take both volume forms), on the default backend and on
/// D3D12 where available, alone and in a group.
#[test]
fn resident_measurements_equal_their_cpu_definition_bit_for_bit() {
    use crater::gpu_measure::{GpuPreparedMeasurement, reference_measurement};
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        seed >> 11
    };
    // Coordinates of magnitude 2^-13 to 2^(exponents/2), both signs: no
    // subnormal intermediates, which D3D flushes.
    let mut soup = |vertices: u64, triangles: usize, exponents: u64| {
        let points: Vec<[f32; 3]> = (0..vertices)
            .map(|_| {
                [0; 3].map(|_| {
                    let magnitude = 1.0 + (next() >> 30) as f32 / (1u64 << 23) as f32;
                    let sign = if next() % 2 == 0 { 0.5 } else { -0.5 };
                    let exponent = (next() % exponents) as i32 - exponents as i32 / 2;
                    sign * magnitude * 2.0f32.powi(exponent)
                })
            })
            .collect();
        let tris = (0..triangles)
            .map(|_| [next() % vertices, next() % vertices, next() % vertices].map(|i| i as u32))
            .collect();
        Mesh::new(points, tris).unwrap()
    };
    let sphere = primitives::deformed_sphere(1.0, 300, 230).unwrap();
    let count = sphere.vertices().len() as u32;
    let mut permuted = sphere.triangles().to_vec();
    for i in (1..permuted.len()).rev() {
        permuted.swap(i, (i * 7919 + 13) % (i + 1));
    }
    let meshes = [
        sphere.clone(),
        Mesh::new(sphere.vertices().to_vec(), permuted).unwrap(),
        Mesh::new(
            sphere
                .vertices()
                .iter()
                .map(|&[x, y, z]| [x * 1000.0 + 4096.0, y * 1000.0 - 3000.0, z * 1000.0 + 512.0])
                .collect(),
            sphere.triangles().to_vec(),
        )
        .unwrap(),
        Mesh::new(
            sphere.vertices().iter().chain(sphere.vertices()).copied().collect(),
            sphere.triangles().iter().map(|&[a, b, c]| [a, b + count, c]).collect(),
        )
        .unwrap(),
        primitives::uv_sphere(2.5, 32, 16).unwrap(),
        primitives::cube(3.0).unwrap(),
        soup(20_000, 30_000, 24),
        soup(5_000, 9_000, 2),
    ];
    let mut devices = Vec::new();
    devices.extend(device());
    #[cfg(windows)]
    devices.extend(
        pollster::block_on(GpuMeshDevice::request_with_backends(wgpu::Backends::DX12)).ok(),
    );
    for device in &devices {
        let assets: Vec<_> =
            meshes.iter().map(|mesh| device.prepare_mesh(mesh).unwrap()).collect();
        let mut prepared: Vec<_> = assets
            .iter()
            .map(|asset| device.prepare_measurement(asset).unwrap())
            .collect();
        let expected: Vec<_> = meshes.iter().map(reference_measurement).collect();
        for (index, measurement) in prepared.iter_mut().enumerate() {
            let resident = measurement.measure_resident().unwrap();
            let gpu = pollster::block_on(resident.download()).unwrap();
            let want = expected[index];
            assert_eq!(gpu.surface_area.to_bits(), want.surface_area.to_bits(), "mesh {index} area");
            assert_eq!(gpu.signed_volume.to_bits(), want.signed_volume.to_bits(), "mesh {index} volume");
        }
        let outputs = GpuPreparedMeasurement::measure_resident_group(prepared.iter_mut()).unwrap();
        for (index, output) in outputs.into_iter().enumerate() {
            let gpu = pollster::block_on(output.download()).unwrap();
            let want = expected[index];
            assert_eq!(gpu.surface_area.to_bits(), want.surface_area.to_bits(), "group {index} area");
            assert_eq!(gpu.signed_volume.to_bits(), want.signed_volume.to_bits(), "group {index} volume");
        }
    }
}

/// The pipelined stream emits each call's measurements in submission order
/// with the bits of the CPU definition, while positions change between
/// calls and up to three calls are in flight; a full stream refuses more.
#[test]
fn measurement_stream_emits_each_call_in_order() {
    use crater::gpu_measure::{GpuMeasurementStream, reference_measurement};
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let meshes: Vec<Mesh> = (0..3)
        .map(|k| primitives::deformed_sphere(1.0 + k as f32, 60 + k, 40).unwrap())
        .collect();
    let mut assets: Vec<_> = meshes.iter().map(|mesh| device.prepare_mesh(mesh).unwrap()).collect();
    let mut prepared: Vec<_> = assets
        .iter()
        .map(|asset| device.prepare_measurement(asset).unwrap())
        .collect();
    let mut stream = GpuMeasurementStream::new(&device, 3);
    let mut expected = std::collections::VecDeque::new();
    let check = |got: Vec<crater::gpu_measure::GpuMeasurement>, want: &Vec<(u64, u64)>| {
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want) {
            assert_eq!((g.surface_area.to_bits(), g.signed_volume.to_bits()), *w);
        }
    };
    for call in 0..8 {
        // The first member moves before every call.
        let scale = 1.0 + call as f32 * 0.125;
        let moved: Vec<[f32; 3]> = meshes[0]
            .vertices()
            .iter()
            .map(|&[x, y, z]| [x * scale, y, z + call as f32])
            .collect();
        assets[0].update_positions(0, &moved).unwrap();
        let first = Mesh::new(moved, meshes[0].triangles().to_vec()).unwrap();
        let want: Vec<(u64, u64)> = std::iter::once(&first)
            .chain(&meshes[1..])
            .map(|mesh| {
                let m = reference_measurement(mesh);
                (m.surface_area.to_bits(), m.signed_volume.to_bits())
            })
            .collect();
        expected.push_back(want);
        stream.submit(prepared.iter_mut()).unwrap();
        if stream.in_flight() == 3 {
            assert!(stream.submit(prepared.iter_mut()).is_err());
            let got = pollster::block_on(stream.receive()).unwrap().unwrap();
            check(got, &expected.pop_front().unwrap());
        }
    }
    while let Some(got) = pollster::block_on(stream.receive()).unwrap() {
        check(got, &expected.pop_front().unwrap());
    }
    assert!(expected.is_empty());
}
