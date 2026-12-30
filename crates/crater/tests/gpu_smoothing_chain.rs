#![cfg(feature = "gpu-core")]
//! Smoothing a mesh that is only in GPU buffers.

use crater::gpu_asset::GpuMeshDevice;
use crater::wgpu::{self, util::DeviceExt};
use crater::{
    Backend, BooleanOperation, BooleanRequest, GpuEngine, Mat4, Mesh, MeshInstance,
    MeshSmoothingOptions, PreparedMeshSmoothing, SmoothingConstraint, SmoothingMethod,
    SmoothingWeighting, Vec3, primitives, smooth_mesh,
};
use pollster::block_on;

fn options() -> Vec<MeshSmoothingOptions> {
    let base = MeshSmoothingOptions {
        iterations: 3,
        ..Default::default()
    };
    let with = |constraint| MeshSmoothingOptions {
        boundary: constraint,
        non_manifold: constraint,
        orientation_conflict: constraint,
        degenerate: match constraint {
            SmoothingConstraint::FeatureTangent => SmoothingConstraint::Fixed,
            other => other,
        },
        ..base
    };
    vec![
        base,
        with(SmoothingConstraint::Free),
        with(SmoothingConstraint::FeatureTangent),
        MeshSmoothingOptions {
            method: SmoothingMethod::Taubin {
                forward_relaxation: 0.5,
                reverse_relaxation: -0.53,
            },
            weighting: SmoothingWeighting::InverseDistance,
            ..base
        },
        MeshSmoothingOptions {
            iterations: 50,
            convergence_threshold: 0.004,
            ..base
        },
    ]
}

/// The mesh in buffers, smoothed with every option, against the same mesh
/// prepared on the CPU: the same bits.
fn compare(device: &GpuMeshDevice, name: &str, mesh: &Mesh) {
    let raw = device.preview_device();
    let positions: Vec<[f32; 4]> = mesh
        .vertices()
        .iter()
        .map(|p| [p[0], p[1], p[2], 0.0])
        .collect();
    let buffer = |contents: &[u8]| {
        raw.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        })
    };
    let points = buffer(bytemuck::cast_slice(&positions));
    let indices = match mesh.triangles() {
        [] => buffer(&[0; 4]),
        triangles => buffer(bytemuck::cast_slice(triangles)),
    };
    let mut resident = device
        .prepare_mesh_smoothing_from_buffers(
            &points,
            mesh.vertex_count() as u32,
            &indices,
            mesh.triangle_count() as u32,
        )
        .unwrap();
    let mut host = device
        .prepare_mesh_smoothing(&PreparedMeshSmoothing::new(mesh))
        .unwrap();
    for (i, options) in options().into_iter().enumerate() {
        let a = block_on(resident.smooth_resident(options).unwrap().download()).unwrap();
        let b = block_on(host.smooth_resident(options).unwrap().download()).unwrap();
        assert_eq!(
            a.completed_iterations, b.completed_iterations,
            "{name}, option {i}"
        );
        let bits = |p: &[[f32; 3]]| {
            p.as_flattened()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        };
        let (a, b) = (bits(&a.positions), bits(&b.positions));
        let different = a.iter().zip(&b).filter(|(a, b)| a != b).count();
        assert_eq!((a.len(), different), (b.len(), 0), "{name}, option {i}");
    }
}

/// A fan of `count` triangles around one vertex, open.
fn fan(count: u32) -> Mesh {
    let mut points = vec![[0.0, 0.0, 1.0]];
    points.extend((0..=count).map(|i| {
        let (sin, cos) = (i as f32 / count as f32 * 6.0).sin_cos();
        [cos, sin, 0.1 * (i % 7) as f32]
    }));
    Mesh::new(points, (1..=count).map(|i| [0, i, i + 1]).collect()).unwrap()
}

#[test]
fn preparing_on_the_gpu_changes_nothing() {
    let Ok(engine) = block_on(GpuEngine::new()) else {
        return;
    };
    let device = block_on(engine.mesh_device()).unwrap();
    let ball = primitives::deformed_sphere(1.0, 64, 32).unwrap();
    let part = |keep: &dyn Fn(usize) -> bool| {
        let all = ball.triangles().iter().enumerate();
        let kept = all.filter(|(i, _)| keep(*i)).map(|(_, t)| *t).collect();
        Mesh::new(ball.vertices().to_vec(), kept).unwrap()
    };
    compare(&device, "closed", &ball);
    compare(
        &device,
        "open, with unused vertices",
        &part(&|i| i % 11 != 0 && i > 900),
    );
    let mut turned = ball.triangles().to_vec();
    turned.iter_mut().step_by(13).for_each(|t| t.swap(0, 1));
    let turned = Mesh::new(ball.vertices().to_vec(), turned).unwrap();
    compare(&device, "turned triangles", &turned);
    let mut twice = ball.triangles().to_vec();
    twice.extend_from_within(100..200);
    let twice = Mesh::new(ball.vertices().to_vec(), twice).unwrap();
    compare(&device, "more than two triangles on an edge", &twice);
    let mut flat = ball.triangles().to_vec();
    flat.extend([[5, 5, 9], [7, 7, 7], [3, 300, 3]]);
    let mut points = ball.vertices().to_vec();
    points[400] = points[401];
    compare(&device, "no area", &Mesh::new(points, flat).unwrap());
    compare(&device, "a vertex with 20,000 triangles", &fan(20_000));
    let soup: Vec<_> = (0..3000).map(|i| ball.vertices()[i * 7 % 1900]).collect();
    let loose = (0..1000).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect();
    compare(&device, "loose triangles", &Mesh::new(soup, loose).unwrap());
    // Enough vertices for every round of the prefix sum.
    compare(
        &device,
        "large",
        &primitives::deformed_sphere(1.0, 640, 320).unwrap(),
    );
}

/// Subtract and smooth without leaving the GPU, against the CPU.
#[test]
fn a_cut_is_smoothed_where_it_is() {
    let Ok(engine) = block_on(GpuEngine::new()) else {
        return;
    };
    let device = block_on(engine.mesh_device()).unwrap();
    let ball = primitives::deformed_sphere(1.0, 128, 64).unwrap();
    let cutter = primitives::deformed_sphere(0.6, 48, 24).unwrap();
    let place = Mat4::from_translation(Vec3::new(0.7, 0.2, 0.1));
    let (a, b) = (
        MeshInstance::new(&ball),
        MeshInstance::with_transform(&cutter, place),
    );
    let request = |backend| BooleanRequest {
        operation: BooleanOperation::Difference,
        backend,
        ..Default::default()
    };
    let cut =
        block_on(engine.prepare_surface_preview_instances(a, b, request(Backend::Gpu))).unwrap();
    let mut smoothing = device
        .prepare_mesh_smoothing_from_buffers(
            cut.vertex_buffer().unwrap(),
            cut.vertex_count() as u32,
            cut.index_buffer().unwrap(),
            cut.triangle_count() as u32,
        )
        .unwrap();
    let options = MeshSmoothingOptions {
        iterations: 5,
        ..Default::default()
    };
    let found = block_on(smoothing.smooth_resident(options).unwrap().download()).unwrap();

    let whole = crater::Engine::builder().build();
    let expected = whole
        .boolean_instances(a, b, request(Backend::Cpu))
        .unwrap()
        .mesh;
    assert_eq!(cut.triangle_count(), expected.triangle_count());
    let expected = smooth_mesh(&expected, options).unwrap().mesh;
    // Vertices have other numbers, so each looks for its nearest.
    let far = expected.vertices().iter().map(|&p| {
        let to = |q: &[f32; 3]| Vec3::from(*q).distance_squared(Vec3::from(p));
        found
            .positions
            .iter()
            .map(to)
            .fold(f32::MAX, f32::min)
            .sqrt()
    });
    let far = far.fold(0.0, f32::max);
    assert!(far < 1e-6, "{far}");
}
