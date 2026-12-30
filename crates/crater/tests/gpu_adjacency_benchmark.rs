//! Manual development screen, NOT certified performance evidence.
//!
//! Run this ignored test alone, in release mode with --nocapture --test-threads=1.
//! Environment: GPU_ADJACENCY_SCALE=small|medium|huge|giant (default medium),
//! GPU_ADJACENCY_SAMPLES>=3 (default 101), GPU_ADJACENCY_WARMUPS (default 20).
//! GPU_ADJACENCY_COPIES=1|10 (default 1) selects an independently allocated group.
//! GPU_ADJACENCY_ARGS="medium 101 20 10" provides equivalent positional settings;
//! supplied positional values override the individual environment settings.
//!
//! Fixture creation, independent oracle, device startup, shader preparation and
//! triangle upload are reported separately. No CPU adjacency is prepared.
//! Every CPU call freshly builds MeshAdjacency, copies its native canonical
//! edges/incidences into owned CSR, and disposes the native topology in time.
//! This CPU baseline builds extra native topology beyond edge/face CSR.
//! Resident lanes both finish with the same status fence and buffer layout.
//! Materialized lanes replace/drop their previous owned CSR group in the timer.
//! CPU upload disposes its temporary CSR inside the timer. Resident allocations
//! are reused equally; output verification downloads are outside both resident
//! timers. Every group holds all distinct outputs/buffers until its timer ends.
//! Each GPU copy has independent preparation, triangle upload and allocations;
//! CPU copies share only immutable geometry, never adjacency results. Every
//! actual output, including warmups, is checked against the full independent
//! source oracle after the group timer and before any group overwrites it.
//! Verification affects cache/thermal state: these are instrumented development
//! distributions, not an uninstrumented throughput or publication certificate.

#![cfg(feature = "gpu-core")]

use crater::gpu_adjacency::{GpuEdgeFaceCsr, GpuPreparedAdjacency};
use crater::gpu_asset::GpuMeshDevice;
use crater::{Mesh, MeshAdjacency, primitives};
use std::{collections::BTreeMap, hint::black_box, time::Instant};

fn oracle(mesh: &Mesh) -> GpuEdgeFaceCsr {
    let mut edges = BTreeMap::<[u32; 2], Vec<u32>>::new();
    for (face, &[a, b, c]) in mesh.triangles().iter().enumerate() {
        for (a, b) in [(a, b), (b, c), (c, a)] {
            edges
                .entry([a.min(b), a.max(b)])
                .or_default()
                .push(face as u32);
        }
    }
    let mut result = GpuEdgeFaceCsr {
        edges: Vec::with_capacity(edges.len()),
        offsets: Vec::with_capacity(edges.len() + 1),
        face_ids: Vec::with_capacity(mesh.triangle_count() * 3),
    };
    result.offsets.push(0);
    for (edge, faces) in edges {
        result.edges.push(edge);
        result.face_ids.extend(faces);
        result.offsets.push(result.face_ids.len() as u64);
    }
    result
}

fn cpu(mesh: &Mesh) -> GpuEdgeFaceCsr {
    let native = MeshAdjacency::build(black_box(mesh)).expect("fresh native adjacency");
    let mut result = GpuEdgeFaceCsr {
        edges: native.edges().to_vec(),
        offsets: Vec::with_capacity(native.edge_count() + 1),
        face_ids: Vec::with_capacity(mesh.triangle_count() * 3),
    };
    result.offsets.push(0);
    for edge in 0..native.edge_count() {
        result
            .face_ids
            .extend_from_slice(native.edge_incidents(edge as u32).unwrap().triangles());
        result.offsets.push(result.face_ids.len() as u64);
    }
    // Native output already guarantees canonical edges and sorted face rows.
    // Packing never reconstructs adjacency from the source triangles.
    drop(native);
    result
}

#[derive(Clone, Copy, Debug)]
enum Lane {
    CpuMaterialized,
    GpuDownloaded,
    CpuUploaded,
    GpuResident,
    /// CPU build, pack and upload of every member, then one wait per member
    /// only after all uploads were submitted.
    CpuUploadedDeferred,
    /// All members in one GPU submission with one group wait.
    GpuGroupResident,
}
impl Lane {
    fn name(self) -> &'static str {
        match self {
            Self::CpuMaterialized => "cpu-build-pack-materialized",
            Self::GpuDownloaded => "gpu-build-download",
            Self::CpuUploaded => "cpu-build-pack-upload-wait",
            Self::GpuResident => "gpu-build-wait",
            Self::CpuUploadedDeferred => "cpu-build-pack-upload-deferred-wait",
            Self::GpuGroupResident => "gpu-group-build-wait",
        }
    }
}

fn checked_sample(
    lane: Lane,
    mesh: &Mesh,
    prepared: &mut [GpuPreparedAdjacency],
    expected: &GpuEdgeFaceCsr,
    previous: &mut Option<Vec<GpuEdgeFaceCsr>>,
) -> f64 {
    let start = Instant::now();
    // Replacement/disposal belongs to the materialization lane, not preparation
    // or verification. Steady samples have a previous output from their warmup.
    drop(previous.take());
    match lane {
        Lane::CpuMaterialized | Lane::GpuDownloaded => {
            *previous = Some(
                prepared
                    .iter_mut()
                    .map(|batch| match lane {
                        Lane::CpuMaterialized => cpu(mesh),
                        Lane::GpuDownloaded => {
                            pollster::block_on(batch.compute_resident().unwrap().download())
                                .unwrap()
                        }
                        _ => unreachable!(),
                    })
                    .collect(),
            );
            black_box(previous.as_ref().unwrap());
            let elapsed = start.elapsed().as_secs_f64() * 1000.0;
            for (copy, actual) in previous.as_ref().unwrap().iter().enumerate() {
                assert_eq!(
                    actual,
                    expected,
                    "{} copy={copy} full timed output",
                    lane.name()
                );
            }
            elapsed
        }
        Lane::GpuGroupResident => {
            let mut group =
                GpuPreparedAdjacency::compute_resident_group(prepared.iter_mut()).unwrap();
            pollster::block_on(group.wait_retain()).unwrap();
            black_box(group.counts(0).unwrap());
            black_box(&group);
            let elapsed = start.elapsed().as_secs_f64() * 1000.0;
            // Validate this actual group invocation, member by member.
            let outputs = pollster::block_on(group.download_all()).unwrap();
            for (copy, actual) in outputs.iter().enumerate() {
                assert_eq!(
                    actual,
                    expected,
                    "{} copy={copy} full timed group output",
                    lane.name()
                );
            }
            elapsed
        }
        Lane::CpuUploadedDeferred => {
            let mut residents = Vec::with_capacity(prepared.len());
            for batch in prepared.iter_mut() {
                let owned = cpu(mesh);
                let resident = batch
                    .upload_cpu_csr_resident(
                        mesh.vertex_count() as u32,
                        mesh.triangle_count() as u32,
                        &owned,
                    )
                    .unwrap();
                drop(owned);
                residents.push(resident);
            }
            for resident in residents.iter_mut() {
                pollster::block_on(resident.wait_retain()).unwrap();
                black_box(resident.counts().unwrap());
            }
            black_box(&residents);
            let elapsed = start.elapsed().as_secs_f64() * 1000.0;
            for (copy, resident) in residents.into_iter().enumerate() {
                let downloaded = pollster::block_on(resident.download()).unwrap();
                assert_eq!(
                    &downloaded,
                    expected,
                    "{} copy={copy} full timed output",
                    lane.name()
                );
            }
            elapsed
        }
        Lane::CpuUploaded | Lane::GpuResident => {
            let mut residents = Vec::with_capacity(prepared.len());
            for batch in prepared.iter_mut() {
                let mut resident = if matches!(lane, Lane::CpuUploaded) {
                    let owned = cpu(mesh);
                    let resident = batch
                        .upload_cpu_csr_resident(
                            mesh.vertex_count() as u32,
                            mesh.triangle_count() as u32,
                            &owned,
                        )
                        .unwrap();
                    drop(owned);
                    resident
                } else {
                    batch.compute_resident().unwrap()
                };
                pollster::block_on(resident.wait_retain()).unwrap();
                black_box(resident.counts().unwrap());
                // Retain every independently allocated output until the whole
                // group finishes; do not verify/download between timed steps.
                residents.push(resident);
            }
            black_box(&residents);
            let elapsed = start.elapsed().as_secs_f64() * 1000.0;
            for (copy, resident) in residents.into_iter().enumerate() {
                assert_eq!(
                    resident.counts().unwrap(),
                    (expected.edges.len() as u32, expected.face_ids.len() as u32),
                    "{} copy={copy} resident counts",
                    lane.name()
                );
                // Validate this actual invocation, not a rerun or checksum.
                let downloaded = pollster::block_on(resident.download()).unwrap();
                assert_eq!(
                    &downloaded,
                    expected,
                    "{} copy={copy} full timed resident output",
                    lane.name()
                );
                drop(downloaded);
            }
            elapsed
        }
    }
}

fn report(lane: Lane, round: usize, copies: usize, resident_bytes: u64, samples: &[f64]) {
    let mut ordered = samples.to_vec();
    ordered.sort_by(f64::total_cmp);
    let percentile =
        |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    let median = percentile(0.5);
    let mut deviations: Vec<_> = ordered.iter().map(|v| (v - median).abs()).collect();
    deviations.sort_by(f64::total_cmp);
    println!(
        "{{\"development_only\":true,\"lane\":\"{}\",\"round\":{},\"copies\":{copies},\"resident_bytes\":{resident_bytes},\"median_ms\":{},\"p95_ms\":{},\"p99_ms\":{},\"mad_ms\":{},\"samples_ms\":{:?}}}",
        lane.name(),
        round,
        median,
        percentile(0.95),
        percentile(0.99),
        deviations[(deviations.len() - 1) / 2],
        samples
    );
}

#[test]
#[ignore = "manual serialized release development A/B; never run alongside another benchmark"]
fn exact_gpu_adjacency_development_ab() {
    let args: Vec<_> = std::env::var("GPU_ADJACENCY_ARGS")
        .unwrap_or_default()
        .split_whitespace()
        .map(str::to_owned)
        .collect();
    assert!(
        args.len() <= 4,
        "GPU_ADJACENCY_ARGS: scale samples warmups [copies]"
    );
    let setting = |index: usize, name: &str, default: &str| {
        args.get(index)
            .cloned()
            .or_else(|| std::env::var(name).ok())
            .unwrap_or_else(|| default.to_owned())
    };
    let scale = setting(0, "GPU_ADJACENCY_SCALE", "medium").to_ascii_lowercase();
    let samples: usize = setting(1, "GPU_ADJACENCY_SAMPLES", "101").parse().unwrap();
    let warmups: usize = setting(2, "GPU_ADJACENCY_WARMUPS", "20").parse().unwrap();
    let copies: usize = setting(3, "GPU_ADJACENCY_COPIES", "1").parse().unwrap();
    assert!(matches!(copies, 1 | 10), "copies must be 1 or 10");
    assert!(
        (3..=1_000_000).contains(&samples),
        "samples must be 3..=1000000"
    );
    assert!(
        (1..=1_000_000).contains(&warmups),
        "warmups must be 1..=1000000 for disposal parity"
    );
    let (segments, rings) = match scale.as_str() {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        _ => panic!("expected small|medium|huge|giant"),
    };
    let start = Instant::now();
    let mesh = primitives::deformed_sphere(1.0, segments, rings).unwrap();
    let fixture_ms = start.elapsed().as_secs_f64() * 1000.0;
    let start = Instant::now();
    let expected = oracle(&mesh);
    let oracle_ms = start.elapsed().as_secs_f64() * 1000.0;
    let start = Instant::now();
    let device =
        pollster::block_on(GpuMeshDevice::request()).expect("manual benchmark requires GPU");
    let device_ms = start.elapsed().as_secs_f64() * 1000.0;
    // Conservative capacity derives from source count, never from oracle E.
    let capacity = u32::try_from(mesh.triangle_count())
        .unwrap()
        .checked_mul(3)
        .unwrap();
    let start = Instant::now();
    let mut prepared = Vec::with_capacity(copies);
    let mut preparation_per_copy_ms = Vec::with_capacity(copies);
    for _ in 0..copies {
        let copy_start = Instant::now();
        // New preparation for each copy: sharing the device/input geometry
        // never aliases uploaded triangles, scratch or resident output buffers.
        prepared.push(
            pollster::block_on(device.prepare_adjacency(
                mesh.vertex_count() as u32,
                mesh.triangles(),
                capacity,
            ))
            .expect("GPU preparation or device capacity failed; no fallback"),
        );
        preparation_per_copy_ms.push(copy_start.elapsed().as_secs_f64() * 1000.0);
    }
    let preparation_ms = start.elapsed().as_secs_f64() * 1000.0;
    let resident_bytes = prepared.iter().fold(0_u64, |total, batch| {
        total
            .checked_add(batch.resident_bytes())
            .expect("resident byte sum overflow")
    });
    eprintln!(
        "DEVELOPMENT ONLY; adapter={:?}; scale={scale}; vertices={}; faces={}; edges={}; copies={copies}; resident_bytes={resident_bytes}; rayon_threads={}; fixture_ms={fixture_ms}; oracle_ms={oracle_ms}; device_ms={device_ms}; triangle_upload_allocation_pipeline_ms={preparation_ms}; preparation_per_copy_ms={preparation_per_copy_ms:?}; cpu_native_extra_topology=true; samples={samples}; warmups={warmups}",
        device.adapter_name(),
        mesh.vertex_count(),
        mesh.triangle_count(),
        expected.edges.len(),
        rayon::current_num_threads()
    );
    println!(
        "{{\"development_only\":true,\"scale\":\"{scale}\",\"copies\":{copies},\"resident_bytes\":{resident_bytes},\"triangle_upload_allocation_pipeline_ms\":{preparation_ms},\"preparation_per_copy_ms\":{preparation_per_copy_ms:?},\"cpu_native_extra_topology\":true}}"
    );
    let forward = [
        Lane::CpuMaterialized,
        Lane::GpuDownloaded,
        Lane::CpuUploaded,
        Lane::CpuUploadedDeferred,
        Lane::GpuResident,
        Lane::GpuGroupResident,
    ];
    // Prepared first invocation per lane, not a device-cold end-to-end claim.
    for lane in forward {
        let mut previous = None;
        let first = checked_sample(lane, &mesh, &mut prepared, &expected, &mut previous);
        println!(
            "{{\"development_only\":true,\"lane\":\"{}\",\"copies\":{copies},\"resident_bytes\":{resident_bytes},\"prepared_one_shot_ms\":{first}}}",
            lane.name()
        );
    }
    let mut reverse = forward;
    reverse.reverse();
    for (round, order) in [forward, reverse].into_iter().enumerate() {
        for lane in order {
            eprintln!(
                "{scale} round={round} lane={} copies={copies} ({warmups} warmups + {samples} group samples; every output validated after its group)",
                lane.name()
            );
            let mut previous = None;
            for _ in 0..warmups {
                checked_sample(lane, &mesh, &mut prepared, &expected, &mut previous);
            }
            let mut times = Vec::with_capacity(samples);
            for _ in 0..samples {
                times.push(checked_sample(
                    lane,
                    &mesh,
                    &mut prepared,
                    &expected,
                    &mut previous,
                ));
            }
            report(lane, round, copies, resident_bytes, &times);
        }
    }
}
