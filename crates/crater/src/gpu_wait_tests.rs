//! Async GPU calls leave their thread free, and can be dropped halfway.

use std::{
    future::Future,
    pin::{Pin, pin},
    sync::{Arc, Condvar, Mutex},
    task::{Context, Poll, Wake, Waker},
    time::{Duration, Instant},
};

use crate::{
    gpu_asset::{GpuMeshAsset, GpuMeshAssetError, GpuMeshDevice},
    primitives,
};

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("{error}"),
    }
}

/// Counts how often a future gave its thread back.
#[derive(Default)]
struct Bell(Mutex<bool>, Condvar);
impl Wake for Bell {
    fn wake(self: Arc<Self>) {
        *self.0.lock().unwrap() = true;
        self.1.notify_one();
    }
}

struct Run<T> {
    value: T,
    /// Polls that returned to the executor.
    yields: usize,
    /// Time inside the future, and in total.
    busy: Duration,
    total: Duration,
}

fn run<T>(future: impl Future<Output = T>) -> Run<T> {
    let mut future = pin!(future);
    let bell = Arc::new(Bell::default());
    let waker = Waker::from(bell.clone());
    let (started, mut yields, mut busy) = (Instant::now(), 0, Duration::ZERO);
    loop {
        let poll = Instant::now();
        let result = future.as_mut().poll(&mut Context::from_waker(&waker));
        busy += poll.elapsed();
        if let Poll::Ready(value) = result {
            return Run { value, yields, busy, total: started.elapsed() };
        }
        yields += 1;
        let mut rung = bell.0.lock().unwrap();
        while !*rung {
            let (guard, timeout) = bell.1.wait_timeout(rung, Duration::from_secs(20)).unwrap();
            rung = guard;
            assert!(!timeout.timed_out(), "a GPU wait never woke its future");
        }
        *rung = false;
    }
}

/// GPU work that runs for a while: repeated passes over a storage buffer.
fn occupy(device: &GpuMeshDevice, passes: u32) -> wgpu::SubmissionIndex {
    let raw = device.raw_device();
    let shader = raw.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            "@group(0) @binding(0) var<storage, read_write> v: array<u32>;
             @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                 var x = v[id.x] + id.x;
                 for (var i = 0u; i < 2000u; i++) { x = x * 1664525u + 1013904223u; }
                 v[id.x] = x;
             }"
            .into(),
        ),
    });
    let pipeline = raw.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &shader,
        entry_point: None,
        compilation_options: Default::default(),
        cache: None,
    });
    let buffer = raw.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 4 * 64 * 4096,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let group = raw.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() }],
    });
    let mut encoder = raw.create_command_encoder(&Default::default());
    for _ in 0..passes {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(4096, 1, 1);
    }
    device.raw_queue().submit([encoder.finish()])
}

/// Passes that keep this GPU busy for about `target`.
fn passes_for(device: &GpuMeshDevice, target: Duration) -> u32 {
    let mut passes = 4;
    loop {
        let started = Instant::now();
        let submission = occupy(device, passes);
        device
            .raw_device()
            .poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: None })
            .unwrap();
        let elapsed = started.elapsed();
        if elapsed * 2 > target || passes > 1 << 16 {
            let scale = target.as_secs_f64() / elapsed.as_secs_f64();
            return ((f64::from(passes) * scale).ceil() as u32).max(1);
        }
        passes *= 4;
    }
}

#[test]
fn async_calls_leave_the_thread_free_while_the_gpu_works() {
    let Some(device) = device() else { return };
    let mesh = primitives::uv_sphere(1.0, 64, 32).unwrap();
    let mut asset = device.prepare_mesh(&mesh).unwrap();
    let expected = pollster::block_on(async {
        asset.compute_face_normals_resident().unwrap().download().await.unwrap()
    });
    let passes = passes_for(&device, Duration::from_millis(120));
    occupy(&device, passes);
    let run = run(async { asset.compute_face_normals_resident().unwrap().download().await.unwrap() });
    assert_eq!(run.value, expected);
    assert!(run.total > Duration::from_millis(40), "the GPU was not busy: {:?}", run.total);
    assert!(run.yields > 0);
    assert!(run.busy * 4 < run.total, "{:?} of {:?} on the thread", run.busy, run.total);
}

#[test]
fn a_waiting_call_does_not_hold_up_other_work_on_the_device() {
    let Some(device) = device() else { return };
    let mesh = primitives::uv_sphere(1.0, 64, 32).unwrap();
    let mut asset = device.prepare_mesh(&mesh).unwrap();
    let passes = passes_for(&device, Duration::from_millis(300));
    occupy(&device, passes);
    let started = Instant::now();
    let mut slowest = Duration::ZERO;
    std::thread::scope(|scope| {
        let waiting = scope.spawn(|| {
            pollster::block_on(async {
                asset.compute_face_normals_resident().unwrap().download().await.unwrap()
            })
        });
        std::thread::sleep(Duration::from_millis(30));
        // Destroying a buffer takes the same lock as presenting a frame.
        while !waiting.is_finished() {
            let buffer = device.raw_device().create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 256,
                usage: wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let call = Instant::now();
            buffer.destroy();
            slowest = slowest.max(call.elapsed());
            std::thread::sleep(Duration::from_millis(1));
        }
    });
    let total = started.elapsed();
    println!("slowest call beside a {total:?} wait: {slowest:?}");
    assert!(total > Duration::from_millis(100));
    assert!(slowest * 3 < total, "{slowest:?} beside a wait of {total:?}");
}

/// Polls once, then drops the future while the GPU still works.
fn abandon<T>(future: impl Future<Output = T>) -> bool {
    let mut future: Pin<Box<dyn Future<Output = T> + '_>> = Box::pin(future);
    future.as_mut().poll(&mut Context::from_waker(Waker::noop())).is_pending()
}

#[test]
fn a_dropped_call_leaves_the_mesh_usable() {
    let Some(device) = device() else { return };
    let mesh = primitives::uv_sphere(1.0, 64, 32).unwrap();
    let mut asset: GpuMeshAsset = device.prepare_mesh(&mesh).unwrap();
    let expected = pollster::block_on(async {
        asset.compute_face_normals_resident().unwrap().download().await.unwrap()
    });
    let passes = passes_for(&device, Duration::from_millis(60));
    for _ in 0..3 {
        occupy(&device, passes);
        assert!(abandon(async {
            asset.compute_face_normals_resident().unwrap().download().await.unwrap()
        }));
        // The same wait twice: dropped, then repeated.
        let mut resident = asset.compute_face_normals_resident().unwrap();
        occupy(&device, passes);
        abandon(resident.wait_retain());
        run(resident.wait_retain()).value.unwrap();
        assert_eq!(run(resident.download()).value.unwrap(), expected);
    }
}

/// Drops `call` after more and more polls, repeats it each time, and stops
/// once it finishes before the drop.
macro_rules! survives_drops {
    ($dropped:ident, $name:literal, $call:expr) => {{
        let expected = format!("{:?}", pollster::block_on(async { $call }));
        assert!(expected.starts_with("Ok"), "{}: {expected}", $name);
        for polls in [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987] {
            let finished = {
                let mut call = pin!(async { $call });
                let mut cx = Context::from_waker(Waker::noop());
                (0..polls).any(|_| call.as_mut().poll(&mut cx).is_ready())
            };
            let again = format!("{:?}", pollster::block_on(async { $call }));
            assert!(again == expected, "{} after {polls} polls: {again:.300}", $name);
            if finished {
                break;
            }
            $dropped.push(($name, polls));
        }
    }};
}

#[test]
fn every_kind_of_call_can_be_dropped_and_repeated() {
    use crate::{
        BooleanOperation, BooleanRequest, ComponentConnectivity, GpuEngine, Mat4, SliceOptions,
        SlicePlane, collision::MeshCollider,
    };
    let Some(device) = device() else { return };
    let mesh = primitives::deformed_sphere(1.0, 192, 128).unwrap();
    let other = primitives::uv_sphere(0.9, 96, 64).unwrap();
    let asset = device.prepare_mesh(&mesh).unwrap();
    let plane = SlicePlane::from_point_normal([0.0, 0.0, 0.125], [0.0, 0.0, 1.0]).unwrap();
    let mut dropped = Vec::new();

    let mut slicer = device.prepare_plane_slicer(&asset).unwrap();
    survives_drops!(dropped, "slice", {
        slicer.slice_resident(&asset, plane, SliceOptions::default()).unwrap().download().await
    });
    let mut splitter = device.prepare_plane_splitter(&asset).unwrap();
    survives_drops!(dropped, "split", {
        splitter.split_resident(&asset, plane, Default::default()).unwrap().download().await
    });
    let mut components =
        device.prepare_components(&asset, ComponentConnectivity::Edge).unwrap();
    survives_drops!(dropped, "components", {
        components.analyze_resident().unwrap().download().await.map(|labels| format!("{labels:?}"))
    });
    let mut measure = device.prepare_measurement(&asset).unwrap();
    survives_drops!(dropped, "measure", measure.measure_resident().unwrap().download().await);
    let mut orientation = device.prepare_orientation(&asset, Default::default()).unwrap();
    survives_drops!(dropped, "orientation", {
        orientation.orient_resident().unwrap().download().await.map(|output| format!("{output:?}"))
    });
    let graph = crate::geodesic::SurfaceGeodesic::new(&mesh, Default::default()).unwrap();
    let mut geodesic = device.prepare_geodesic(&graph).unwrap();
    survives_drops!(dropped, "geodesic", geodesic.distances_to_host(&[0]).await);
    survives_drops!(dropped, "geodesic on the GPU", {
        geodesic.distances_resident(&[0]).unwrap().download().await
    });
    let (a, b) = (MeshCollider::new(&mesh), MeshCollider::new(&other));
    let mut collision = device.prepare_collision(&a, &b).unwrap();
    survives_drops!(dropped, "collision", {
        collision
            .colliding_pairs(
                a.instance(Mat4::IDENTITY).unwrap(),
                b.instance(Mat4::IDENTITY).unwrap(),
                Default::default(),
            )
            .await
    });
    let mut repair = device.mesh_repair().unwrap();
    survives_drops!(dropped, "repair", repair.repair(&mesh, Default::default()).await);

    let hull = crate::gpu_convex::GpuConvexHull::new(&device).unwrap();
    survives_drops!(dropped, "hull", hull.hull_3d(mesh.vertices(), Default::default()).await);

    let engine = pollster::block_on(GpuEngine::new()).unwrap();
    let request =
        BooleanRequest { operation: BooleanOperation::Difference, ..Default::default() };
    survives_drops!(dropped, "Boolean", {
        match engine.prepare_surface_preview(&mesh, &other, request).await {
            Ok(preview) => engine.readback_surface_preview(preview).await.map(|m| m.fingerprint()),
            Err(error) => Err(error),
        }
    });
    let field = BooleanRequest {
        operation: BooleanOperation::Difference,
        algorithm: crate::BooleanAlgorithm::Field,
        ..Default::default()
    };
    survives_drops!(dropped, "field Boolean", {
        engine.boolean(&mesh, &other, field).await.map(|result| result.mesh.fingerprint())
    });
    println!("dropped: {dropped:?}");
    assert!(dropped.len() > 12, "{dropped:?}");
}
