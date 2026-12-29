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
    // Smaller meshes take the CPU path.
    let large = primitives::deformed_sphere(1.0, 384, 256).unwrap();
    survives_drops!(dropped, "repair", repair.repair(&large, Default::default()).await);

    let hull = crate::gpu_convex::GpuConvexHull::new(&device).unwrap();
    // Smaller point sets take the CPU path.
    assert!(large.vertex_count() >= crate::gpu_convex::GPU_MINIMUM_POINTS);
    survives_drops!(dropped, "hull", hull.hull_3d(large.vertices(), Default::default()).await);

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
    // A call that never waited would prove nothing.
    for name in ["slice", "split", "components", "measure", "orientation", "geodesic",
        "geodesic on the GPU", "collision", "repair", "hull", "Boolean", "field Boolean"]
    {
        assert!(dropped.iter().any(|&(dropped, _)| dropped == name), "{name} never waited");
    }
}

/// Runs `$call` alone and then beside GPU work that never ends, and checks
/// that the thread did not spend the extra time inside the call. Other load
/// on the machine can spoil a try, so one good try is enough: a call that
/// blocks spends all of its time on the thread and has none.
macro_rules! stays_free {
    ($device:expr, $passes:expr, $name:literal, $call:expr) => {{
        let warm = run(async { $call });
        let mut tries = Vec::new();
        let free = (0..25).any(|_| {
            let quiet = run(async { $call });
            assert_eq!(warm.value, quiet.value, "{}", $name);
            let stop = std::sync::atomic::AtomicBool::new(false);
            let loaded = std::thread::scope(|scope| {
                for _ in 0..2 {
                    scope.spawn(|| {
                        while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                            let submission = occupy($device, $passes);
                            let _ = $device.raw_device().poll(wgpu::PollType::Wait {
                                submission_index: Some(submission),
                                timeout: None,
                            });
                        }
                    });
                }
                std::thread::sleep(Duration::from_millis(80));
                let loaded = run(async { $call });
                stop.store(true, std::sync::atomic::Ordering::Relaxed);
                loaded
            });
            assert_eq!(loaded.value, quiet.value, "{}", $name);
            let extra = loaded.total.saturating_sub(quiet.total);
            let held = loaded.busy.saturating_sub(quiet.busy);
            tries.push((held, extra));
            extra > Duration::from_millis(20) && held * 3 < extra
        });
        println!("{}: on the thread, of the extra time: {tries:?}", $name);
        assert!(free, "{} blocks its thread: {tries:?}", $name);
    }};
}

#[test]
fn offsets_minkowski_groups_and_large_downloads_leave_the_thread_free() {
    use crate::{
        gpu_minkowski::GpuConvexMinkowski,
        minkowski::{ConvexMinkowskiOperation, MinkowskiOperand},
        offset::{MeshOffsetOptions, OffsetIntersectionPolicy, OffsetOperation, PreparedMeshOffset},
        sampling::{PreparedSurfaceSampler, SurfaceSamplingOptions},
    };
    let Some(device) = device() else { return };
    let passes = passes_for(&device, Duration::from_millis(40));
    let mut dropped = Vec::new();
    let shape = |result: Option<crate::offset::MeshOffsetResult>| {
        result.map(|result| (result.mesh.fingerprint(), format!("{:?}", result.report.embedding)))
    };

    // A small mesh, and one whose upload streams while it is computed.
    for (segments, rings) in [(96, 64), (256, 160)] {
        let mesh = primitives::uv_sphere(1.0, segments, rings).unwrap();
        let mut embedding = device.prepare_offset_embedding(&mesh).unwrap();
        for intersections in
            [OffsetIntersectionPolicy::DiagnoseExact, OffsetIntersectionPolicy::DiagnosePotential]
        {
            let options = MeshOffsetOptions { intersections, ..Default::default() };
            let prepared = PreparedMeshOffset::new(&mesh, options).unwrap();
            let expected = shape(prepared.apply(OffsetOperation::Surface { distance: 0.01 }).ok());
            macro_rules! call {
                () => {{
                    let surface = OffsetOperation::Surface { distance: 0.01 };
                    // Twice, so that the second call needs the upload buffer
                    // of the first.
                    let first = shape(prepared.apply_gpu(surface, &mut embedding).await.ok());
                    let second = shape(prepared.apply_gpu(surface, &mut embedding).await.ok());
                    assert!(first == expected && second == expected);
                }};
            }
            stays_free!(&device, passes, "offset", call!());
            survives_drops!(dropped, "offset", {
                call!();
                Ok::<_, ()>(())
            });
        }
        // Outside the certified screen's domain: every pair goes to the CPU.
        let far = PreparedMeshOffset::new(
            &mesh,
            MeshOffsetOptions {
                intersections: OffsetIntersectionPolicy::DiagnoseExact,
                ..Default::default()
            },
        )
        .unwrap();
        let away = OffsetOperation::Surface { distance: 1.0e18 };
        let expected = shape(far.apply(away).ok());
        for _ in 0..2 {
            let result = pollster::block_on(far.apply_gpu(away, &mut embedding));
            let error = result.as_ref().err().map(|error| format!("{error:?}"));
            assert_eq!(shape(result.ok()), expected, "{error:?}");
        }
    }

    let minkowski = GpuConvexMinkowski::new(&device).unwrap();
    let left = primitives::deformed_sphere(1.0, 64, 40).unwrap();
    let right = primitives::uv_sphere(0.4, 48, 24).unwrap();
    let options = Default::default();
    let (left, right) = pollster::block_on(async {
        (
            minkowski
                .prepare_points(left.vertices(), MinkowskiOperand::Left, options)
                .await
                .unwrap(),
            minkowski
                .prepare_points(right.vertices(), MinkowskiOperand::Right, options)
                .await
                .unwrap(),
        )
    });
    let members = [
        (&left, &right, ConvexMinkowskiOperation::Sum),
        (&left, &right, ConvexMinkowskiOperation::Difference),
        (&left, &right, ConvexMinkowskiOperation::Sum),
        (&left, &right, ConvexMinkowskiOperation::Difference),
    ];
    macro_rules! group {
        () => {
            minkowski
                .minkowski_prepared_group(&members, options)
                .await
                .into_iter()
                .map(|result| format!("{:?}", result.unwrap().candidate_hull.geometry))
                .collect::<Vec<_>>()
        };
    }
    stays_free!(&device, passes, "Minkowski sums", group!());
    survives_drops!(dropped, "Minkowski sums", Ok::<_, ()>(group!()));

    let mesh = primitives::uv_sphere(1.0, 96, 64).unwrap();
    let sampler = PreparedSurfaceSampler::new(&mesh, Default::default()).unwrap();
    let mut sampler = device.prepare_surface_sampler(sampler).unwrap();
    // Eleven slices, more than the ring holds.
    let request = SurfaceSamplingOptions { count: 1_400_000, ..Default::default() };
    macro_rules! download {
        () => {
            sampler.sample_resident(request).unwrap().download().await.unwrap().samples
        };
    }
    stays_free!(&device, passes, "surface samples", {
        let samples = download!();
        (samples.len(), format!("{:?}{:?}", samples[0], samples[1_399_999]))
    });
    survives_drops!(dropped, "surface samples", {
        let samples = download!();
        Ok::<_, ()>((samples.len(), format!("{:?}{:?}", samples[0], samples[1_399_999])))
    });
    for name in ["offset", "Minkowski sums", "surface samples"] {
        assert!(dropped.iter().any(|&(dropped, _)| dropped == name), "{name} never waited");
    }
}

/// The async version of every function that waits for the GPU on its thread:
/// the same result, a free thread and nothing broken by a drop.
#[test]
fn async_versions_of_waiting_functions_leave_the_thread_free() {
    use crate::{
        BooleanOperation, BooleanRequest, GpuEngine, MeshAttributes, SliceOptions, SlicePlane,
        Vec3,
        cleanup::MeshCleanupOptions,
        registration::{PointToPlaneIcpOptions, RigidIcpOptions},
        repair::LeanRepairOptions,
        similarity_registration::SimilarityIcpOptions,
    };
    let Some(device) = device() else { return };
    let passes = passes_for(&device, Duration::from_millis(40));
    let mut dropped = Vec::new();
    let mut names = Vec::new();
    macro_rules! check {
        ($device:expr, $name:literal, $blocking:expr, $call:expr) => {{
            let expected = $blocking;
            assert_eq!(pollster::block_on(async { $call }), expected, "{}", $name);
            stays_free!($device, passes, $name, $call);
            survives_drops!(dropped, $name, Ok::<_, ()>($call));
            names.push($name);
        }};
    }

    // Registrations that use up their iterations, so that submitting waits.
    let target = primitives::deformed_sphere(1.0, 64, 48).unwrap();
    let axes = Vec3::new(1.4, 0.75, 1.1);
    let vertices: Vec<[f32; 3]> =
        target.vertices().iter().map(|&p| (Vec3::from(p) * axes).to_array()).collect();
    let normals =
        vertices.iter().map(|&p| (Vec3::from(p) / (axes * axes)).normalize().to_array()).collect();
    let target = crate::Mesh::new_with_attributes(
        vertices,
        target.triangles().to_vec(),
        MeshAttributes { normals: Some(normals), ..Default::default() },
        None,
    )
    .unwrap();
    let normals = target.attributes().normals.as_deref();
    let query = device.prepare_mesh_query(&target).unwrap();
    let turn = crate::Quat::from_rotation_y(0.3);
    let source: Vec<Vec3> = target
        .vertices()
        .iter()
        .map(|&p| turn * Vec3::from(p) + Vec3::new(0.03, -0.02, 0.01))
        .collect();
    let sources = [source.as_slice(), &source[..source.len() / 2]];
    let rigid = RigidIcpOptions {
        maximum_iterations: 64,
        translation_tolerance: 0.0,
        rotation_tolerance_radians: 0.0,
        ..Default::default()
    };
    let plane = PointToPlaneIcpOptions { rigid, ..Default::default() };
    let similarity = SimilarityIcpOptions { maximum_iterations: 64, ..Default::default() };
    macro_rules! registration {
        ($name:literal, $icp:expr, $download:ident, submit) => {{
            let mut icp = $icp.unwrap();
            check!(
                &device,
                $name,
                format!("{:?}", pollster::block_on(icp.submit().unwrap().finish()).unwrap()),
                format!("{:?}", icp.submit_async().await.unwrap().finish().await.unwrap())
            );
        }};
        ($name:literal, $icp:expr, $download:ident, submit_resident) => {{
            let mut icp = $icp.unwrap();
            check!(
                &device,
                $name,
                format!(
                    "{:?}",
                    pollster::block_on(icp.submit_resident().unwrap().$download()).unwrap()
                ),
                format!(
                    "{:?}",
                    icp.submit_resident_async().await.unwrap().$download().await.unwrap()
                )
            );
        }};
    }
    registration!("rigid", query.prepare_rigid_icp(&source, rigid), finish, submit);
    registration!(
        "plane",
        query.prepare_point_to_plane_icp(normals, &source, plane),
        finish,
        submit
    );
    registration!(
        "rigid batch",
        query.prepare_rigid_icp_batch(&sources, rigid),
        finish,
        submit
    );
    registration!(
        "plane batch",
        query.prepare_point_to_plane_icp_batch(normals, &sources, plane),
        finish,
        submit
    );
    registration!(
        "resident rigid",
        query.prepare_rigid_icp(&source, rigid),
        download,
        submit_resident
    );
    registration!(
        "resident plane",
        query.prepare_point_to_plane_icp(normals, &source, plane),
        download,
        submit_resident
    );
    registration!(
        "resident similarity",
        query.prepare_similarity_icp(&source, similarity),
        download,
        submit_resident
    );
    registration!(
        "resident rigid batch",
        query.prepare_rigid_icp_batch(&sources, rigid),
        download_rigid,
        submit_resident
    );
    registration!(
        "resident plane batch",
        query.prepare_point_to_plane_icp_batch(normals, &sources, plane),
        download_point_to_plane,
        submit_resident
    );

    let mesh = primitives::deformed_sphere(1.0, 192, 128).unwrap();
    let options = MeshCleanupOptions::default();
    check!(
        &device,
        "cleanup",
        {
            let mut cleanup = device.prepare_mesh_cleanup(&mesh).unwrap();
            let result = pollster::block_on(cleanup.cleanup_resident(options).unwrap().download());
            result.unwrap().fingerprint()
        },
        {
            let mut cleanup = device.prepare_mesh_cleanup_async(&mesh).await.unwrap();
            let result = cleanup.cleanup_resident(options).unwrap().download().await;
            result.unwrap().fingerprint()
        }
    );
    let asset = device.prepare_mesh(&mesh).unwrap();
    let cut = SlicePlane::from_point_normal([0.0, 0.0, 0.125], [0.0, 0.0, 1.0]).unwrap();
    let options = SliceOptions::default();
    check!(
        &device,
        "slicer",
        {
            let mut slicer = device.prepare_plane_slicer(&asset).unwrap();
            let slice = slicer.slice_resident(&asset, cut, options).unwrap();
            format!("{:?}", pollster::block_on(slice.download()).unwrap())
        },
        {
            let mut slicer = device.prepare_plane_slicer_async(&asset).await.unwrap();
            let slice = slicer.slice_resident(&asset, cut, options).unwrap();
            format!("{:?}", slice.download().await.unwrap())
        }
    );

    let mut repair = device.mesh_repair().unwrap();
    macro_rules! diagnosis {
        () => {
            repair.submit_diagnosis(&mesh, Default::default(), Default::default()).unwrap()
        };
    }
    check!(
        &device,
        "diagnosis",
        {
            let diagnosis = diagnosis!();
            diagnosis.wait_resident().unwrap();
            format!("{:?}", pollster::block_on(diagnosis.download()).unwrap())
        },
        {
            let diagnosis = diagnosis!();
            diagnosis.wait_resident_async().await.unwrap();
            // Again, when the work is done.
            diagnosis.wait_resident_async().await.unwrap();
            format!("{:?}", diagnosis.download().await.unwrap())
        }
    );
    let mut cleanup = device.prepare_mesh_cleanup(&mesh).unwrap();
    let options = LeanRepairOptions::default();
    check!(
        &device,
        "lean repair",
        {
            let lean =
                pollster::block_on(repair.lean_repair_resident(&mut cleanup, options)).unwrap();
            lean.wait_resident().unwrap();
            pollster::block_on(lean.download()).unwrap().mesh.fingerprint()
        },
        {
            let lean = repair.lean_repair_resident(&mut cleanup, options).await.unwrap();
            lean.wait_resident_async().await.unwrap();
            lean.download().await.unwrap().mesh.fingerprint()
        }
    );

    let engine = pollster::block_on(GpuEngine::new()).unwrap();
    let engine_device = pollster::block_on(engine.mesh_device()).unwrap();
    let other = primitives::uv_sphere(0.9, 96, 64).unwrap();
    let request =
        BooleanRequest { operation: BooleanOperation::Difference, ..Default::default() };
    macro_rules! preview {
        () => {{
            let preview = engine.prepare_surface_preview(&mesh, &other, request).await.unwrap();
            engine.readback_surface_preview(preview).await.unwrap().fingerprint()
        }};
    }
    check!(
        &engine_device,
        "surface inputs",
        {
            engine.prepare_surface_inputs(&mesh, &other).unwrap();
            pollster::block_on(async { preview!() })
        },
        {
            let stats = engine.prepare_surface_inputs_async(&mesh, &other).await.unwrap();
            assert!(stats.gpu_entry_count > 0);
            preview!()
        }
    );
    println!("dropped: {dropped:?}");
    assert_eq!(names.len(), 14);
    for name in names {
        assert!(dropped.iter().any(|&(dropped, _)| dropped == name), "{name} never waited");
    }
}

/// `wgpu` 30 panics when a wait with a timeout runs out while another thread
/// sees the queue become empty, so no wait here has one.
#[test]
fn many_threads_wait_on_one_device() {
    let Some(device) = device() else { return };
    let started = Instant::now();
    let calls = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for index in 0..3 {
            let (device, calls) = (&device, &calls);
            scope.spawn(move || {
                // Short work, so that the queue runs empty all the time.
                let mesh = primitives::uv_sphere(1.0, 192 + 64 * index, 128).unwrap();
                let mut asset = device.prepare_mesh(&mesh).unwrap();
                let mut expected = None;
                while started.elapsed() < Duration::from_secs(2) {
                    let normals = pollster::block_on(async {
                        asset.compute_face_normals_resident().unwrap().download().await.unwrap()
                    });
                    assert!(*expected.get_or_insert_with(|| normals.clone()) == normals);
                    calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            });
        }
    });
    println!("{calls:?} calls");
}
