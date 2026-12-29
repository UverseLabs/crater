//! The operations of `packages/python/scripts/measure.py`, called from plain
//! Rust with the engine alone. Prints milliseconds as `name first again`.
use std::hint::black_box;
use std::time::{Duration, Instant};

use crater::{
    Backend, BooleanOperation, BooleanRequest, Engine, GpuEngine, Mat4, Mesh, MeshAttributes,
    MeshInstance, MeshSmoothingOptions, PreparedMeshSmoothing, SimplifyTarget, Vec3, smooth_mesh,
};
use crater_bind::MeshHandle;
use crater_bind::host::Value;
use pollster::block_on;

fn time<T>(mut work: impl FnMut() -> T) -> f64 {
    let start = Instant::now();
    black_box(work());
    start.elapsed().as_secs_f64() * 1e3
}

/// The first run, and the median of the others.
fn show<T>(name: &str, mut work: impl FnMut() -> T) {
    let first = time(&mut work);
    let start = Instant::now();
    let mut times = Vec::new();
    while times.len() < 5 || (start.elapsed() < Duration::from_millis(1500) && times.len() < 200) {
        times.push(time(&mut work));
    }
    times.sort_by(f64::total_cmp);
    println!("{name}\t{first}\t{}", times[times.len() / 2]);
}

fn main() {
    let read = |path: String| {
        let file = std::fs::read(path).unwrap();
        let mesh = MeshHandle::read(&file, &Value::Object(Vec::new()));
        mesh.unwrap().mesh().clone()
    };
    let mut paths = std::env::args().skip(1);
    let large = read(paths.next().expect("a large mesh"));
    let cutter = read(paths.next().expect("a cutter"));
    // Each in the shape that the caller has it in.
    let copy = |mesh: &Mesh| {
        let (vertices, triangles) = (mesh.vertices().to_vec(), mesh.triangles().to_vec());
        let none = MeshAttributes::default();
        Mesh::new_with_attributes_deferred(vertices, triangles, none, None).unwrap()
    };
    show("mesh from arrays", || copy(&large));

    let request = |backend| BooleanRequest {
        operation: BooleanOperation::Difference,
        backend,
        ..Default::default()
    };
    let mut step = 0;
    let mut place = move || {
        step += 1;
        Mat4::from_translation(Vec3::new(1.0 + (step % 50) as f32 / 250.0, 0.0, 0.1))
    };
    let instance = MeshInstance::with_transform;

    let engine = Engine::builder().build();
    show("cpu subtract, cutter moves", || {
        let (a, b) = (instance(&large, Mat4::IDENTITY), instance(&cutter, place()));
        engine
            .boolean_instances(a, b, request(Backend::Cpu))
            .unwrap()
    });
    let smoothing = MeshSmoothingOptions::default();
    show("cpu smooth", || smooth_mesh(&large, smoothing).unwrap());
    show("cpu simplify", || {
        let half = SimplifyTarget::TriangleRatio(0.5);
        large.simplified_surface(half).unwrap()
    });

    let engine = block_on(GpuEngine::new()).unwrap();
    show("gpu subtract, cutter moves", || {
        let (a, b) = (instance(&large, Mat4::IDENTITY), instance(&cutter, place()));
        block_on(engine.boolean_instances(a, b, request(Backend::Gpu))).unwrap()
    });
    let device = block_on(engine.mesh_device()).unwrap();
    let mut prepared = None;
    show("gpu smooth", || {
        let own = prepared.get_or_insert_with(|| {
            let shape = PreparedMeshSmoothing::new(&large);
            device.prepare_mesh_smoothing(&shape).unwrap()
        });
        block_on(own.smooth_resident(smoothing).unwrap().download()).unwrap()
    });
    let asset = device.prepare_mesh(&large).unwrap();
    let mut prepared = None;
    show("gpu simplify", || {
        let own = prepared
            .get_or_insert_with(|| device.prepare_surface_simplifier(&asset, &large).unwrap());
        let target = SimplifyTarget::TriangleRatio(0.5);
        block_on(own.simplify_async(&asset, target)).unwrap()
    });
}
