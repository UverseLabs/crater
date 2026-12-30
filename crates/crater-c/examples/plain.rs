//! The same work as `packages/csharp/bench`, in plain Rust, to see what the C
//! interface and C# add. Run `sh packages/csharp/bench/run.sh`.
use std::hint::black_box;
use std::time::{Duration, Instant};

use engine::mesh_io::{
    MeshExportOptions, MeshFileFormat, MeshImportOptions, export_mesh, import_mesh,
};
use engine::repair::{MeshRepairOptions, repair_mesh};
use engine::{
    BooleanOperation, BooleanRequest, DegenerateFacePolicy, DuplicateFacePolicy, Engine, GpuEngine,
    Mat4, Mesh, MeshCleanupOptions, MeshInstance, SimplifyTarget, Vec3, VertexWeld, cleanup_mesh, measure_mesh, primitives,
};

/// The middle of many runs, after one that does not count.
fn time<T>(name: &str, triangles: usize, mut work: impl FnMut() -> T) {
    black_box(work());
    let mut times = Vec::new();
    let end = Instant::now() + Duration::from_millis(1500);
    while times.len() < 10 || Instant::now() < end {
        let start = Instant::now();
        black_box(work());
        times.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(f64::total_cmp);
    println!("{name} {triangles} {:.5}", times[times.len() / 2]);
}

fn main() {
    let cpu = Engine::default();
    let gpu = pollster::block_on(GpuEngine::new()).ok();
    let request = BooleanRequest {
        operation: BooleanOperation::Difference,
        ..Default::default()
    };
    for (segments, rings) in [(6, 3), (64, 32), (320, 160), (1000, 500)] {
        let ball = primitives::uv_sphere(1.0, segments, rings).unwrap();
        // No normals, because C# would carry them on.
        let ball = Mesh::new(ball.vertices().to_vec(), ball.triangles().to_vec()).unwrap();
        let cube = primitives::cube(1.2).unwrap();
        let n = ball.triangle_count();
        let write = || {
            let format = MeshFileFormat::PlyBinaryLittleEndian;
            export_mesh(&ball, format, MeshExportOptions::default())
                .unwrap()
                .bytes
        };
        let file = write();
        time("write", n, write);
        time("read", n, || {
            import_mesh(&file, None, MeshImportOptions::default()).unwrap()
        });
        // It moves every time, because the engine remembers the last result.
        let mut step = 0;
        let mut moved = || {
            step = (step + 1) % 1000;
            let place = Mat4::from_translation(Vec3::X * (0.1 + step as f32 * 1e-4));
            MeshInstance::with_transform(&cube, place)
        };
        let still = || MeshInstance::new(&ball);
        time("subtract", n, || {
            cpu.boolean_instances(still(), moved(), request.clone())
                .unwrap()
        });
        if let Some(gpu) = &gpu {
            time("gpu-subtract", n, || {
                pollster::block_on(gpu.boolean_instances(still(), moved(), request.clone()))
                    .unwrap()
            });
        }
        time("repair", n, || {
            let options = MeshCleanupOptions {
                weld: VertexWeld::Exact,
                degenerate_faces: DegenerateFacePolicy::Remove { minimum_area: 0.0 },
                duplicate_faces: DuplicateFacePolicy::SameWinding,
                ..Default::default()
            };
            let clean = cleanup_mesh(&ball, options).unwrap();
            repair_mesh(&clean.mesh, MeshRepairOptions::default()).unwrap()
        });
        time("simplify", n, || {
            ball.simplified_surface(SimplifyTarget::TriangleRatio(0.5))
                .unwrap()
        });
        time("inspect", n, || (measure_mesh(&ball), ball.bounds()));
    }
}
