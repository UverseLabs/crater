//! What it costs that a result leaves the GPU between two operations:
//! subtract, smooth, simplify, split into its parts. Then subtract and
//! smooth as they are, and as a chain that stays on the GPU.
use std::time::Instant;

use crater::gpu_asset::GpuMeshDevice;
use crater::{
    Backend, BooleanOperation, BooleanRequest, GpuEngine, Mat4, Mesh, MeshInstance,
    MeshSmoothingOptions, PreparedMeshSmoothing, SimplifyTarget, Vec3, wgpu,
};
use pollster::block_on;

const PARTS: [(&str, &str); 9] = [
    ("subtract", "compute"),
    ("subtract", "download"),
    ("smooth", "prepare"),
    ("smooth", "upload"),
    ("smooth", "compute"),
    ("smooth", "download"),
    ("simplify", "upload"),
    ("simplify", "prepare"),
    ("simplify", "compute"),
];

fn torus(rows: u32, columns: u32) -> Mesh {
    let mut points = Vec::new();
    let mut sides = Vec::new();
    let turn = |i: u32, n: u32| (i as f32 / n as f32 * std::f32::consts::TAU).sin_cos();
    for i in 0..rows {
        for j in 0..columns {
            let ((sin_a, cos_a), (sin_b, cos_b)) = (turn(i, rows), turn(j, columns));
            let r = 1.0 + 0.4 * cos_b;
            points.push([r * cos_a, r * sin_a, 0.4 * sin_b]);
            let at = |i: u32, j: u32| (i % rows) * columns + j % columns;
            let [a, b, c, d] = [at(i, j), at(i + 1, j), at(i, j + 1), at(i + 1, j + 1)];
            sides.extend([[a, b, c], [c, b, d]]);
        }
    }
    Mesh::new(points, sides).unwrap()
}

fn main() {
    let engine = block_on(GpuEngine::new()).unwrap();
    let device = block_on(engine.mesh_device()).unwrap();
    println!(
        "{} ({:?}), ms",
        device.adapter_name(),
        device.adapter_backend()
    );
    for columns in [50, 158, 500] {
        let large = torus(columns * 2, columns);
        let cutter = torus(96, 48);
        let mut times = vec![Vec::new(); PARTS.len()];
        let (mut size, mut left) = (0, 0);
        for round in 0..12 {
            let mut now = Vec::new();
            let mut last = Instant::now();
            // Everything that was sent has arrived when a part ends.
            let idle = || {
                let raw = device.preview_device();
                raw.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            };
            let mut mark = |now: &mut Vec<f64>| {
                idle();
                now.push(last.elapsed().as_secs_f64() * 1e3);
                last = Instant::now();
            };
            let request = BooleanRequest {
                operation: BooleanOperation::Difference,
                backend: Backend::Gpu,
                ..Default::default()
            };
            let place = |i: u32| Mat4::from_translation(Vec3::new(0.5 + i as f32 * 1e-3, 0.3, 0.1));
            let instances = |i| {
                let moved = MeshInstance::with_transform(&cutter, place(i));
                (MeshInstance::new(&large), moved)
            };
            let (a, b) = instances(round * 2);
            block_on(engine.select_surface_instances(a, b, request)).unwrap();
            mark(&mut now);
            // The same with the mesh put together in ordinary memory.
            let (a, b) = instances(round * 2 + 1);
            let result = block_on(engine.boolean_instances(a, b, request)).unwrap();
            mark(&mut now);
            now[1] = (now[1] - now[0]).max(0.0);
            let mesh = result.mesh;
            size = mesh.triangle_count();

            let shape = PreparedMeshSmoothing::new(&mesh);
            mark(&mut now);
            let mut smoothing = device.prepare_mesh_smoothing(&shape).unwrap();
            mark(&mut now);
            let options = MeshSmoothingOptions::default();
            block_on(smoothing.smooth_resident(options).unwrap().wait()).unwrap();
            mark(&mut now);
            let running = smoothing.smooth_resident(options).unwrap();
            let positions = block_on(running.download()).unwrap().positions;
            let smooth = Mesh::new(positions, mesh.triangles().to_vec()).unwrap();
            mark(&mut now);
            now[5] = (now[5] - now[4]).max(0.0);

            let asset = device.prepare_mesh(&smooth).unwrap();
            mark(&mut now);
            let mut simplifier = device.prepare_surface_simplifier(&asset, &smooth).unwrap();
            mark(&mut now);
            let half = SimplifyTarget::TriangleRatio(0.5);
            let simple = block_on(simplifier.simplify_async(&asset, half)).unwrap();
            mark(&mut now);
            left = simple.mesh.triangle_count();
            // The first rounds compile shaders.
            if round >= 3 {
                times
                    .iter_mut()
                    .zip(now)
                    .for_each(|(all, time)| all.push(time));
            }
        }
        println!(
            "\n{} triangles, {size} after the cut, {left} after simplify",
            large.triangle_count()
        );
        let mut total = 0.0;
        for ((operation, part), all) in PARTS.iter().zip(&mut times) {
            all.sort_by(f64::total_cmp);
            let median = all[all.len() / 2];
            total += median;
            println!("  {operation:9} {part:9} {median:8.2}");
        }
        println!("  {:19} {total:8.2}", "all");
        chain(&engine, &device, &large, &cutter);
    }
}

/// Milliseconds until the smoothed cut is on the GPU.
fn chain(engine: &GpuEngine, device: &GpuMeshDevice, large: &Mesh, cutter: &Mesh) {
    let request = BooleanRequest {
        operation: BooleanOperation::Difference,
        backend: Backend::Gpu,
        ..Default::default()
    };
    let options = MeshSmoothingOptions::default();
    let mut times = [Vec::new(), Vec::new()];
    for round in 0..24_u32 {
        let place = Mat4::from_translation(Vec3::new(0.5 + round as f32 * 7e-4, 0.3, 0.1));
        let a = MeshInstance::new(large);
        let b = MeshInstance::with_transform(cutter, place);
        let start = Instant::now();
        let mut smoothing = if round % 2 == 0 {
            let cut = block_on(engine.boolean_instances(a, b, request)).unwrap();
            let shape = PreparedMeshSmoothing::new(&cut.mesh);
            device.prepare_mesh_smoothing(&shape)
        } else {
            let cut = block_on(engine.prepare_surface_preview_instances(a, b, request)).unwrap();
            device.prepare_mesh_smoothing_from_buffers(
                cut.vertex_buffer().unwrap(),
                cut.vertex_count() as u32,
                cut.index_buffer().unwrap(),
                cut.triangle_count() as u32,
            )
        }
        .unwrap();
        block_on(smoothing.smooth_resident(options).unwrap().wait()).unwrap();
        if round >= 6 {
            times[round as usize % 2].push(start.elapsed().as_secs_f64() * 1e3);
        }
    }
    let [apart, chained] = times.map(|mut all| {
        all.sort_by(f64::total_cmp);
        all[all.len() / 2]
    });
    println!("  subtract, smooth: {apart:.2} through memory, {chained:.2} as a chain");
}
