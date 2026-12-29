#![cfg(feature = "gpu")]
//! Operations on a mesh that is only in GPU buffers, against the CPU.

use std::collections::HashMap;

use crater::wgpu::{self, util::DeviceExt};
use crater::{
    GpuEngine, Mesh, MeshSmoothingOptions, VertexNormalWeighting, gpu_asset::GpuMeshDevice,
    primitives, smooth_mesh,
};
use pollster::block_on;

fn read(device: &GpuMeshDevice, buffer: &wgpu::Buffer) -> Vec<f32> {
    let raw = device.preview_device();
    let target = raw.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: buffer.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = raw.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &target, 0, buffer.size());
    device.preview_queue().submit([encoder.finish()]);
    target.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
    raw.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let bytes = target.slice(..).get_mapped_range().unwrap();
    bytemuck::pod_collect_to_vec(&bytes)
}

/// The mesh with one vertex for each corner, in an order that mixes them, and
/// a vertex that nothing uses.
fn soup(mesh: &Mesh) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let corners = mesh.triangles().as_flattened();
    let count = corners.len() as u32;
    let step = (count / 3 * 2 + 1..).find(|&s| gcd(s, count) == 1).unwrap();
    let place = |c: u32| (u64::from(c) * u64::from(step) % u64::from(count)) as u32;
    let mut positions = vec![[9.0; 3]; count as usize + 1];
    for (c, &v) in corners.iter().enumerate() {
        // Both zeros are the same place.
        let sign = |x: f32| if x == 0.0 && c % 2 == 0 { -0.0 } else { x };
        positions[place(c as u32) as usize] = mesh.vertices()[v as usize].map(sign);
    }
    let triangles = (0..count / 3).map(|t| [0, 1, 2].map(|i| place(3 * t + i)));
    (positions, triangles.collect())
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

fn compare(device: &GpuMeshDevice, name: &str, mesh: &Mesh) {
    let (positions, triangles) = soup(mesh);
    let buffer = |contents: &[u8]| {
        let descriptor = wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage: wgpu::BufferUsages::STORAGE,
        };
        device.preview_device().create_buffer_init(&descriptor)
    };
    let places = buffer(bytemuck::cast_slice(&positions));
    let indices = buffer(bytemuck::cast_slice(&triangles));
    let own = block_on(device.prepare_resident_mesh(
        &places,
        positions.len() as u32,
        &indices,
        triangles.len() as u32,
    ))
    .unwrap();
    // The joined mesh on the CPU: the lowest vertex stands for its place.
    let mut first = HashMap::new();
    let key = |p: &[f32; 3]| p.map(|x| (x + 0.0).to_bits());
    let joined: Vec<u32> = positions
        .iter()
        .enumerate()
        .map(|(v, p)| *first.entry(key(p)).or_insert(v as u32))
        .collect();
    let faces: Vec<_> = triangles
        .iter()
        .map(|t| t.map(|v| joined[v as usize]))
        .collect();
    let whole = Mesh::new(positions.clone(), faces).unwrap();

    for weights in [
        VertexNormalWeighting::Area,
        VertexNormalWeighting::Uniform,
        VertexNormalWeighting::Angle,
    ] {
        let found = read(device, &block_on(own.vertex_normals(weights)).unwrap());
        let expected = crater::vertex_normals(&whole, weights);
        for (v, row) in found.chunks(3).enumerate() {
            let other = expected[joined[v] as usize];
            for (a, b) in row.iter().zip(other) {
                let close = match weights {
                    VertexNormalWeighting::Angle => (a - b).abs() < 1e-4,
                    _ => a == &b,
                };
                assert!(close, "{name}, {weights:?}, vertex {v}: {a} and {b}");
            }
        }
    }
    let found = read(device, &block_on(own.face_normals()).unwrap());
    let expected = crater::face_normals(&whole);
    assert_eq!(found.len(), expected.len() * 4);
    for (a, b) in found.chunks(4).zip(expected) {
        assert_eq!(a[..3], b, "{name}, faces");
    }

    let options = MeshSmoothingOptions {
        iterations: 4,
        ..Default::default()
    };
    let mut smoothing = own.prepare_smoothing().unwrap();
    let running = smoothing.smooth_resident(options).unwrap();
    // Every corner had the normal of its face, so all edges are hard.
    let flat = crater::face_normals(&whole);
    let mut old = vec![[0.0; 3]; positions.len()];
    for (t, normal) in triangles.iter().zip(&flat) {
        for &v in t {
            old[v as usize] = *normal;
        }
    }
    let old = buffer(bytemuck::cast_slice(&old));
    let (moved, turned) = block_on(own.moved(running.buffer(), Some(&old))).unwrap();
    block_on(running.wait()).unwrap();
    let (moved, turned) = (read(device, &moved), read(device, &turned.unwrap()));
    let expected = smooth_mesh(&whole, options).unwrap().mesh;
    let size = (whole.bounds().max - whole.bounds().min).max_element();
    for (v, row) in moved.chunks(3).enumerate() {
        let other = expected.vertices()[joined[v] as usize];
        for (a, b) in row.iter().zip(other) {
            assert!((a - b).abs() <= size * 1e-5, "{name}, place {v}: {a} and {b}");
        }
    }
    let length = |v: usize| turned[3 * v..3 * v + 3].iter().map(|x| x * x).sum::<f32>();
    for (t, normal) in triangles.iter().zip(&flat) {
        if *normal != [0.0; 3] {
            let one = |v: u32| (length(v as usize) - 1.0).abs() < 1e-5;
            assert!(t.iter().all(|&v| one(v)), "{name}, turned normals");
        }
    }
}

#[test]
fn a_mesh_in_buffers_gives_the_results_of_the_cpu() {
    let Ok(engine) = block_on(GpuEngine::new()) else {
        return;
    };
    let device = block_on(engine.mesh_device()).unwrap();
    let ball = primitives::deformed_sphere(1.0, 96, 48).unwrap();
    let open = Mesh::new(
        ball.vertices().to_vec(),
        ball.triangles()[..ball.triangle_count() / 3].to_vec(),
    )
    .unwrap();
    // Around one vertex are many triangles.
    let mut points = vec![[0.0, 0.0, 1.0]];
    points.extend((0..5000).map(|i| {
        let angle = i as f32 * std::f32::consts::TAU / 5000.0;
        [angle.cos(), angle.sin(), 0.0]
    }));
    let around = (0..5000).map(|i| [0, i + 1, (i + 1) % 5000 + 1]).collect();
    let fan = Mesh::new(points, around).unwrap();
    // Three faces at one edge, and one without an area.
    let odd = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
            [2.0, 0.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 1, 3], [1, 0, 4], [0, 1, 5]],
    )
    .unwrap();
    let large = primitives::deformed_sphere(1.0, 512, 256).unwrap();
    for (name, mesh) in [
        ("ball", &ball),
        ("open", &open),
        ("fan", &fan),
        ("odd", &odd),
        ("large", &large),
    ] {
        compare(&device, name, mesh);
    }
}
