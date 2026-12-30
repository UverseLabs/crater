#![cfg(feature = "gpu-core")]

use std::collections::BTreeSet;
use std::future::Future;
use std::task::{Context, Poll, Waker};

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_neighborhood::{
    GpuNeighborhoodError, GpuNeighborhoodOptions, GpuPreparedVertexNeighborhoods,
    GpuVertexNeighborhoodSets,
};
use crater::{
    Backend, BooleanOperation, BooleanRequest, Engine, KRingNeighborhoods, KRingSelection, Mesh,
    MeshInstance, NeighborhoodLimits, NeighborhoodOptions, Vec3, VertexNeighborhoodIndex,
    primitives,
};

struct Expected {
    offsets: Vec<u32>,
    vertices: Vec<u32>,
}

impl Expected {
    fn from_source(mesh: &Mesh) -> Self {
        // Deliberately independent of VertexNeighborhoodIndex and CPU k-ring queries.
        let mut edges = vec![BTreeSet::new(); mesh.vertex_count()];
        for &[a, b, c] in mesh.triangles() {
            for (a, b) in [(a, b), (b, c), (c, a)] {
                if a != b {
                    edges[a as usize].insert(b);
                    edges[b as usize].insert(a);
                }
            }
        }
        let mut offsets = vec![0];
        let mut vertices = Vec::new();
        for (center, direct) in edges.iter().enumerate() {
            let mut selected = direct.clone();
            for &neighbor in direct {
                selected.extend(&edges[neighbor as usize]);
            }
            selected.remove(&(center as u32));
            vertices.extend(selected);
            offsets.push(u32::try_from(vertices.len()).unwrap());
        }
        Self { offsets, vertices }
    }

    fn check(&self, actual: &GpuVertexNeighborhoodSets) {
        assert_eq!(actual.offsets, self.offsets);
        assert_eq!(actual.vertices, self.vertices);
        assert_eq!(actual.offsets.first(), Some(&0));
        assert_eq!(
            actual.offsets.last().copied().unwrap() as usize,
            actual.vertices.len()
        );
        for (center, range) in actual.offsets.windows(2).enumerate() {
            let row = &actual.vertices[range[0] as usize..range[1] as usize];
            assert!(row.windows(2).all(|pair| pair[0] < pair[1]));
            assert!(!row.contains(&(center as u32)));
            assert!(row.iter().all(|&id| (id as usize) < self.offsets.len() - 1));
        }
    }

    fn quota_failure(&self, capacity: u32) -> ExpectedFailure {
        let center = self.offsets[1..]
            .iter()
            .position(|&end| end > capacity)
            .unwrap();
        ExpectedFailure::Quota {
            center: center as u32,
            required: u64::from(self.offsets[center + 1]),
            capacity,
        }
    }
}

fn sparse_source(count: u32) -> Mesh {
    let vertices = (0..count).map(|id| [(id % 5) as f32, 0.0, 0.0]).collect();
    let mut triangles = vec![[0, 0, 0]];
    for vertex in 1..count {
        triangles.push([vertex - 1, vertex, vertex]);
    }
    if count >= 5 {
        triangles.extend([[0, 1, 2], [1, 0, 3], [0, 1, 4], [2, 1, 0]]);
    }
    Mesh::new(vertices, triangles).unwrap()
}

fn clique_source(count: u32) -> Mesh {
    let mut triangles = Vec::new();
    for left in 0..count {
        for right in left + 1..count {
            triangles.push([left, right, right]);
        }
    }
    Mesh::new(
        (0..count).map(|id| [id as f32, 0.0, 0.0]).collect(),
        triangles,
    )
    .unwrap()
}

fn high_valence_fan(count: u32) -> Mesh {
    let mut triangles = vec![[0, 0, 0]];
    for tip in 2..count {
        triangles.extend([[0, 1, tip], [tip, 1, 0]]);
    }
    Mesh::new(
        (0..count).map(|id| [(id % 7) as f32, 0.0, 0.0]).collect(),
        triangles,
    )
    .unwrap()
}

fn empty_source() -> Mesh {
    // Public constructors reject empty arrays. A disjoint exact CPU intersection
    // supplies a legitimate empty result without exposing internal constructors.
    let cube = primitives::cube(1.0).unwrap();
    let result = Engine::default()
        .boolean_instances(
            MeshInstance::new(&cube),
            MeshInstance::translated(&cube, Vec3::new(4.0, 0.0, 0.0)),
            BooleanRequest {
                operation: BooleanOperation::Intersection,
                backend: Backend::Cpu,
                ..BooleanRequest::default()
            },
        )
        .unwrap();
    assert_eq!(result.mesh.vertex_count(), 0);
    assert_eq!(result.mesh.triangle_count(), 0);
    result.mesh
}

thread_local! {
    /// Selects the merge-scratch variant for every helper-prepared batch.
    static MERGE_SCRATCH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The optional merge scratch needs a ninth storage binding, which the WebGPU
/// defaults do not guarantee; preparation must then refuse it.
fn scratch_supported(device: &GpuMeshDevice) -> bool {
    let index =
        VertexNeighborhoodIndex::new(&sparse_source(1), NeighborhoodLimits::default()).unwrap();
    let options = GpuNeighborhoodOptions {
        local_heap: true,
        output_capacity: 1,
        max_merge_steps: 1,
        merge_scratch: true,
    };
    match pollster::block_on(device.prepare_vertex_neighborhoods(&index, options)) {
        Ok(_) => true,
        Err(GpuNeighborhoodError::InvalidConfiguration(message)) => {
            assert!(message.contains("ninth storage binding"), "{message}");
            false
        }
        Err(error) => panic!("unexpected scratch preparation failure: {error}"),
    }
}

async fn prepare(
    device: &GpuMeshDevice,
    source: &Mesh,
    capacity: u32,
    work: u32,
) -> GpuPreparedVertexNeighborhoods {
    let index = VertexNeighborhoodIndex::new(source, NeighborhoodLimits::default()).unwrap();
    // The borrowed CPU index is dropped here, exercising ownership of uploaded data.
    device
        .prepare_vertex_neighborhoods(
            &index,
            GpuNeighborhoodOptions {
                local_heap: true,
                output_capacity: capacity,
                max_merge_steps: work,
                merge_scratch: MERGE_SCRATCH.with(std::cell::Cell::get),
            },
        )
        .await
        .unwrap()
}

async fn check_success(prepared: &mut GpuPreparedVertexNeighborhoods, expected: &Expected) {
    for repetition in 0..3 {
        let mut resident = prepared.compute_resident().unwrap();
        assert!(
            resident.buffers().is_err(),
            "unchecked buffers must not be exposed"
        );
        assert!(
            resident.output_count().is_err(),
            "unchecked counts must not be exposed"
        );
        if repetition != 1 {
            resident.wait_retain().await.unwrap();
            resident.wait_retain().await.unwrap();
            assert_eq!(
                resident.output_count().unwrap() as usize,
                expected.vertices.len()
            );
            let (offsets, vertices) = resident.buffers().unwrap();
            assert!(offsets.size() >= expected.offsets.len() as u64 * 4);
            assert!(vertices.size() >= expected.vertices.len() as u64 * 4);
        }
        // Also cover direct materialization without a preceding explicit wait.
        expected.check(&resident.download().await.unwrap());
    }
}

fn cpu_sets(
    source: &Mesh,
    rings: u32,
    selection: KRingSelection,
    include_center: bool,
) -> KRingNeighborhoods {
    VertexNeighborhoodIndex::new(source, NeighborhoodLimits::default())
        .unwrap()
        .all_k_ring_neighborhoods(
            rings,
            selection,
            NeighborhoodOptions { include_center },
            NeighborhoodLimits::default(),
        )
        .unwrap()
}

async fn check_uploaded_success(
    prepared: &mut GpuPreparedVertexNeighborhoods,
    sets: KRingNeighborhoods,
    expected: &Expected,
) {
    let mut resident = prepared.upload_cpu_sets_resident(&sets).unwrap();
    // Transport owns/copies the supplied bytes before returning; the caller's
    // CPU mesh result must not be borrowed until GPU completion.
    drop(sets);
    assert!(resident.buffers().is_err());
    assert!(resident.output_count().is_err());
    resident.wait_retain().await.unwrap();
    resident.wait_retain().await.unwrap();
    assert_eq!(
        resident.output_count().unwrap() as usize,
        expected.vertices.len()
    );
    assert!(resident.buffers().is_ok());
    expected.check(&resident.download().await.unwrap());
}

async fn check_upload_transport(
    prepared: &mut GpuPreparedVertexNeighborhoods,
    source: &Mesh,
    expected: &Expected,
) {
    for _ in 0..3 {
        check_uploaded_success(
            prepared,
            cpu_sets(source, 2, KRingSelection::Within, false),
            expected,
        )
        .await;
        // Dropping an unchecked uploaded handle must not leave staging writes
        // or stale status that changes the following GPU-computed result.
        {
            let sets = cpu_sets(source, 2, KRingSelection::Within, false);
            let resident = prepared.upload_cpu_sets_resident(&sets).unwrap();
            drop(sets);
            assert!(resident.buffers().is_err());
        }
        check_success(prepared, expected).await;
    }

    // Upload is explicitly caller-supplied CPU output transport, not an implicit
    // GPU graph traversal or membership certificate. Same-size valid sets from
    // a different graph must be transported exactly, then compute must overwrite
    // them with the prepared graph's own result.
    let edge_less = Mesh::new(source.vertices().to_vec(), vec![[0, 0, 0]]).unwrap();
    let expected_edge_less = Expected::from_source(&edge_less);
    check_uploaded_success(
        prepared,
        cpu_sets(&edge_less, 2, KRingSelection::Within, false),
        &expected_edge_less,
    )
    .await;
    check_success(prepared, expected).await;

    let smaller = sparse_source(3);
    let invalid_sets = [
        cpu_sets(&smaller, 2, KRingSelection::Within, false),
        cpu_sets(source, 0, KRingSelection::Within, false),
        cpu_sets(source, 1, KRingSelection::Within, false),
        cpu_sets(source, 3, KRingSelection::Within, false),
        cpu_sets(source, u32::MAX, KRingSelection::Exact, false),
        cpu_sets(source, 2, KRingSelection::Exact, false),
        cpu_sets(source, 2, KRingSelection::Within, true),
    ];
    for invalid in invalid_sets {
        assert!(matches!(
            prepared.upload_cpu_sets_resident(&invalid),
            Err(GpuNeighborhoodError::InvalidUpload(_))
        ));
        // Synchronous validation failures must not poison a later legal upload
        // or a GPU computation using the same mutable resident storage.
        check_uploaded_success(
            prepared,
            cpu_sets(source, 2, KRingSelection::Within, false),
            expected,
        )
        .await;
        expected.check(
            &prepared
                .compute_resident()
                .unwrap()
                .download()
                .await
                .unwrap(),
        );
    }
}

async fn check_upload_quota_reuse(
    prepared: &mut GpuPreparedVertexNeighborhoods,
    source: &Mesh,
    failure: ExpectedFailure,
) {
    let sets = cpu_sets(source, 2, KRingSelection::Within, false);
    let edge_less = Mesh::new(source.vertices().to_vec(), vec![[0, 0, 0]]).unwrap();
    let expected_edge_less = Expected::from_source(&edge_less);
    for _ in 0..2 {
        match prepared.upload_cpu_sets_resident(&sets) {
            Err(error) => failure.check(&error),
            Ok(_) => panic!("over-capacity CPU upload must fail synchronously"),
        }
        // Even a zero-capacity batch remains usable for a legitimate empty
        // payload with one CSR block for each prepared source vertex.
        check_uploaded_success(
            prepared,
            cpu_sets(&edge_less, 2, KRingSelection::Within, false),
            &expected_edge_less,
        )
        .await;
        match prepared.compute_resident().unwrap().download().await {
            Err(error) => failure.check(&error),
            Ok(_) => panic!("GPU compute must revalidate its own quota after a valid empty upload"),
        }
    }
}

async fn check_dropped_and_cancelled_waits(
    prepared: &mut GpuPreparedVertexNeighborhoods,
    expected: &Expected,
) {
    for _ in 0..2 {
        {
            let pending = prepared.compute_resident().unwrap();
            assert!(pending.buffers().is_err());
            // The submission can still be in flight when this handle expires.
            // Reuse must respect queue order without retaining completion.
        }
        check_success(prepared, expected).await;
    }

    let mut resident = prepared.compute_resident().unwrap();
    let first_poll = {
        let mut wait = Box::pin(resident.wait_retain());
        let mut context = Context::from_waker(Waker::noop());
        // Dropping this future after Pending cancels an initialized map wait.
        // Native backends may synchronously finish during their blocking poll;
        // do not require a race or pretend that Ready exercised cancellation.
        wait.as_mut().poll(&mut context)
    };
    match first_poll {
        Poll::Pending => {
            eprintln!("GPU neighborhood wait cancellation exercised after Pending");
            assert!(resident.buffers().is_err());
            assert!(resident.output_count().is_err());
        }
        Poll::Ready(result) => {
            result.unwrap();
            eprintln!(
                "GPU neighborhood wait completed synchronously; Pending cancellation not exercised"
            );
        }
    }
    resident.wait_retain().await.unwrap();
    expected.check(&resident.download().await.unwrap());
    check_success(prepared, expected).await;
}

#[derive(Clone, Copy, Debug)]
enum ExpectedFailure {
    Quota {
        center: u32,
        required: u64,
        capacity: u32,
    },
    Work {
        center: u32,
    },
}

impl ExpectedFailure {
    fn check(self, actual: &GpuNeighborhoodError) {
        match (self, actual) {
            (
                Self::Quota {
                    center,
                    required,
                    capacity,
                },
                GpuNeighborhoodError::OutputQuota {
                    center: actual_center,
                    required: actual_required,
                    capacity: actual_capacity,
                },
            ) => assert_eq!(
                (center, required, capacity),
                (*actual_center, *actual_required, *actual_capacity)
            ),
            (
                Self::Work { center },
                GpuNeighborhoodError::WorkLimit {
                    center: actual_center,
                },
            ) => {
                assert_eq!(center, *actual_center);
            }
            (expected, actual) => panic!("expected {expected:?}, got {actual:?}"),
        }
    }
}

async fn check_failure(prepared: &mut GpuPreparedVertexNeighborhoods, expected: ExpectedFailure) {
    for _ in 0..3 {
        let mut resident = prepared.compute_resident().unwrap();
        assert!(resident.buffers().is_err());
        expected.check(&resident.wait_retain().await.unwrap_err());
        expected.check(&resident.wait_retain().await.unwrap_err());
        assert!(
            resident.buffers().is_err(),
            "failed batches cannot expose partial sets"
        );
        assert!(resident.output_count().is_err());
        match resident.download().await {
            Err(error) => expected.check(&error),
            Ok(_) => panic!("invalid output must not materialize after a failed wait"),
        }
        // Fresh resident handles must validate status even without wait_retain.
        match prepared.compute_resident().unwrap().download().await {
            Err(error) => expected.check(&error),
            Ok(_) => panic!("direct download must reject the invalid batch"),
        }
    }
}

/// One-submission groups: heterogeneous members (sparse, dense heavy rows,
/// high-valence fan, isolates) match their oracles and singleton results;
/// a member over its quota fails the group wait without hiding the others.
async fn check_group(device: &GpuMeshDevice) {
    let sources = [
        sparse_source(129),
        clique_source(96),
        high_valence_fan(300),
        Mesh::new(vec![[0.0, 0.0, 0.0]; 65], vec![[0, 0, 0], [64, 64, 64]]).unwrap(),
    ];
    let expected: Vec<_> = sources.iter().map(Expected::from_source).collect();
    let mut prepared = Vec::new();
    for (source, expected) in sources.iter().zip(&expected) {
        prepared.push(prepare(device, source, expected.vertices.len() as u32 + 5, 262_144).await);
    }
    for _ in 0..2 {
        let mut group =
            GpuPreparedVertexNeighborhoods::compute_resident_group(prepared.iter_mut()).unwrap();
        assert_eq!(group.len(), sources.len());
        assert!(group.output_count(0).is_err(), "counts before the fence");
        group.wait_retain().await.unwrap();
        group.wait_retain().await.unwrap();
        for (member, expected) in expected.iter().enumerate() {
            assert_eq!(
                group.output_count(member).unwrap() as usize,
                expected.vertices.len()
            );
            let (offsets, vertices) = group.buffers(member).unwrap();
            assert!(offsets.size() >= expected.offsets.len() as u64 * 4);
            assert!(vertices.size() >= expected.vertices.len() as u64 * 4);
        }
        assert!(matches!(
            group.output_count(sources.len()),
            Err(GpuNeighborhoodError::GroupMemberRange { .. })
        ));
        for (actual, expected) in group.download_all().await.unwrap().iter().zip(&expected) {
            expected.check(actual);
        }
        for (batch, expected) in prepared.iter_mut().zip(&expected) {
            expected.check(&batch.compute_resident().unwrap().download().await.unwrap());
        }
    }
    let tight_capacity = expected[1].vertices.len() as u32 - 1;
    let mut tight = [
        prepare(device, &sources[1], tight_capacity, 262_144).await,
        prepare(
            device,
            &sources[0],
            expected[0].vertices.len() as u32,
            262_144,
        )
        .await,
    ];
    let mut group =
        GpuPreparedVertexNeighborhoods::compute_resident_group(tight.iter_mut()).unwrap();
    assert!(matches!(
        group.wait_retain().await,
        Err(GpuNeighborhoodError::OutputQuota { .. })
    ));
    assert!(group.buffers(0).is_err());
    assert_eq!(
        group.output_count(1).unwrap() as usize,
        expected[0].vertices.len()
    );
    drop(group);
    assert!(matches!(
        GpuPreparedVertexNeighborhoods::compute_resident_group(std::iter::empty()),
        Err(GpuNeighborhoodError::EmptyGroup)
    ));

    // Borrowed CSR slices from any CPU producer reach the same destination.
    let sets = &expected[1];
    let batch = &mut prepared[1];
    expected[1].check(
        &batch
            .upload_sorted_sets_resident(&sets.offsets, &sets.vertices)
            .unwrap()
            .download()
            .await
            .unwrap(),
    );
    let n = sets.offsets.len() as u32 - 1;
    let mut out_of_range = sets.vertices.clone();
    out_of_range[0] = n;
    let mut with_center = sets.vertices.clone();
    with_center[0] = 0;
    let mut descending = sets.offsets.clone();
    descending[1] = descending[2] + 1;
    for (offsets, ids) in [
        (&sets.offsets[..sets.offsets.len() - 1], &sets.vertices[..]),
        (&descending[..], &sets.vertices[..]),
        (&sets.offsets[..], &out_of_range[..]),
        (&sets.offsets[..], &with_center[..]),
    ] {
        assert!(matches!(
            batch.upload_sorted_sets_resident(offsets, ids),
            Err(GpuNeighborhoodError::InvalidUpload(_))
        ));
    }
    // The batch stays usable after rejected uploads.
    expected[1].check(&batch.compute_resident().unwrap().download().await.unwrap());
}

#[test]
fn resident_two_hop_sets_match_source_oracle_and_fail_closed_under_reuse() {
    // One test/device deliberately serializes all GPU cases in this test binary.
    let device = match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => device,
        Err(GpuMeshAssetError::AdapterUnavailable) => {
            eprintln!("skipped because no WebGPU adapter is available");
            return;
        }
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    };
    eprintln!("GPU neighborhood adapter: {}", device.adapter_name());
    // The whole suite runs without and with the optional merge scratch.
    for scratch in [false, true] {
        MERGE_SCRATCH.with(|flag| flag.set(scratch));
        if scratch && !scratch_supported(&device) {
            eprintln!("merge scratch skipped: the device has fewer than nine storage bindings");
            continue;
        }
        pollster::block_on(async {
            for count in [1, 63, 64, 65, 127, 128, 129] {
                let source = sparse_source(count);
                let expected = Expected::from_source(&source);
                let mut prepared =
                    prepare(&device, &source, expected.vertices.len() as u32, 262_144).await;
                drop(source);
                check_success(&mut prepared, &expected).await;
            }
            check_group(&device).await;
            let empty = empty_source();
            let expected_empty = Expected::from_source(&empty);
            let mut empty_batch = prepare(&device, &empty, 0, 0).await;
            check_success(&mut empty_batch, &expected_empty).await;
            check_uploaded_success(
                &mut empty_batch,
                cpu_sets(&empty, 2, KRingSelection::Within, false),
                &expected_empty,
            )
            .await;

            let isolates =
                Mesh::new(vec![[0.0, 0.0, 0.0]; 65], vec![[0, 0, 0], [64, 64, 64]]).unwrap();
            let expected_isolates = Expected::from_source(&isolates);
            let mut isolate_batch = prepare(&device, &isolates, 0, 262_144).await;
            check_success(&mut isolate_batch, &expected_isolates).await;

            for dense in [
                clique_source(15),
                clique_source(16),
                clique_source(17),
                clique_source(18),
                clique_source(96),
                high_valence_fan(96),
            ] {
                let expected_dense = Expected::from_source(&dense);
                let mut dense_batch = prepare(
                    &device,
                    &dense,
                    expected_dense.vertices.len() as u32,
                    262_144,
                )
                .await;
                check_success(&mut dense_batch, &expected_dense).await;
            }

            let source = sparse_source(129);
            let expected = Expected::from_source(&source);
            let total = expected.vertices.len() as u32;
            let mut valid = prepare(&device, &source, total + 17, 262_144).await;
            let resident_bytes = valid.resident_bytes();
            {
                let mut resident = valid.compute_resident().unwrap();
                resident.wait_retain().await.unwrap();
            }
            assert_eq!(
                valid.resident_bytes(),
                resident_bytes,
                "resident waits must not allocate full readback"
            );
            expected.check(&valid.compute_resident().unwrap().download().await.unwrap());
            let staged_bytes =
                resident_bytes + ((expected.offsets.len() + expected.vertices.len()) as u64 * 4);
            assert_eq!(valid.resident_bytes(), staged_bytes);
            expected.check(&valid.compute_resident().unwrap().download().await.unwrap());
            assert_eq!(
                valid.resident_bytes(),
                staged_bytes,
                "download allocation must be reused"
            );
            check_dropped_and_cancelled_waits(&mut valid, &expected).await;
            check_upload_transport(&mut valid, &source, &expected).await;
            for capacity in [0, expected.offsets[65] - 1, total - 1] {
                let mut limited = prepare(&device, &source, capacity, 262_144).await;
                check_failure(&mut limited, expected.quota_failure(capacity)).await;
                check_upload_quota_reuse(&mut limited, &source, expected.quota_failure(capacity))
                    .await;
                check_success(&mut valid, &expected).await;
            }
            for work in [0, 1] {
                let mut limited = prepare(&device, &source, total, work).await;
                check_failure(&mut limited, ExpectedFailure::Work { center: 0 }).await;
                // CPU-assisted transport performs no merge, so GPU traversal work
                // limits must not reject an already-computed, well-formed payload.
                check_uploaded_success(
                    &mut limited,
                    cpu_sets(&source, 2, KRingSelection::Within, false),
                    &expected,
                )
                .await;
                check_failure(&mut limited, ExpectedFailure::Work { center: 0 }).await;
                check_success(&mut valid, &expected).await;
            }
            // The 96-clique with budget64 fails the initialization precheck, so
            // also exercise budgets that permit initialization but exhaust while
            // merging/sifting duplicate candidates. Never expose partial output.
            for (count, work) in [(8, 64), (96, 256)] {
                let dense = clique_source(count);
                let expected_dense = Expected::from_source(&dense);
                let mut limited =
                    prepare(&device, &dense, expected_dense.vertices.len() as u32, work).await;
                check_failure(&mut limited, ExpectedFailure::Work { center: 0 }).await;
                check_success(&mut valid, &expected).await;
            }
            let index =
                VertexNeighborhoodIndex::new(&source, NeighborhoodLimits::default()).unwrap();
            let mut global = device
                .prepare_vertex_neighborhoods(
                    &index,
                    GpuNeighborhoodOptions {
                        local_heap: false,
                        output_capacity: total,
                        max_merge_steps: 262_144,
                        merge_scratch: MERGE_SCRATCH.with(std::cell::Cell::get),
                    },
                )
                .await
                .unwrap();
            check_success(&mut global, &expected).await;
            assert!(matches!(
                device
                    .prepare_vertex_neighborhoods(
                        &index,
                        GpuNeighborhoodOptions {
                            local_heap: false,
                            output_capacity: total,
                            max_merge_steps: 262_145,
                            merge_scratch: MERGE_SCRATCH.with(std::cell::Cell::get),
                        }
                    )
                    .await,
                Err(GpuNeighborhoodError::InvalidConfiguration(_))
            ));
        });
    }
}
