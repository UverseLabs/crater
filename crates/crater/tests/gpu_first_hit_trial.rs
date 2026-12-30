//! Manual prepared first-hit A/B producer, linked to the ordinary library.
//! Declared kernel labels require external source/build binding; they are not
//! selection telemetry. Every actual result is checked after its clock.
//! Neither this producer nor a short screen proves native parity or a 5x gain.
#![cfg(feature = "gpu-core")]

use crater::gpu_asset::GpuMeshDevice;
use crater::mesh_io::{MeshFileFormat, MeshImportOptions, ObjPolygonPolicy, import_mesh};
use crater::{
    GpuPreparedFirstHitRayBatch, GpuRayHitProjection, Mesh, MeshQuery, PreparedRayBatch, Ray,
    RayProjection, Vec3, primitives,
};
use std::{
    hint::black_box,
    io::{BufWriter, Write},
    path::PathBuf,
    time::Instant,
};

const RAYS: usize = 4096;
const POSITION_ABS_TOLERANCE: f32 = 2.0e-5;
const DISTANCE_ABS_TOLERANCE: f32 = 2.0e-5;
type ProjectionBits = Option<[u32; 4]>;
struct Member {
    cpu: MeshQuery,
    prepared: PreparedRayBatch,
    cpu_upload_scratch: Vec<Option<RayProjection>>,
    gpu: GpuPreparedFirstHitRayBatch,
}
enum OwnedOutputs {
    Cpu(Vec<Vec<Option<RayProjection>>>),
    Gpu(Vec<Vec<Option<GpuRayHitProjection>>>),
}
#[derive(Clone, Copy)]
enum Lane {
    CpuMaterialized,
    GpuDownloaded,
    CpuUploaded,
    GpuResident,
}
impl Lane {
    fn name(self) -> &'static str {
        match self {
            Self::CpuMaterialized => "cpu-prepared-minimal-materialized",
            Self::GpuDownloaded => "gpu-first-hit-owned-download",
            Self::CpuUploaded => "cpu-prepared-minimal-upload-wait",
            Self::GpuResident => "gpu-first-hit-wait",
        }
    }
}
fn deterministic_rays() -> Vec<(Ray, f32)> {
    // 64x64 cell centers avoid deliberately exact silhouette/grid boundaries;
    // ordinary hits and misses both remain. Same immutable ordered rays/member.
    (0..64)
        .flat_map(|y| {
            (0..64).map(move |x| {
                let u = -1.6 + (x as f32 + 0.5) * (3.2 / 64.0);
                let v = -1.6 + (y as f32 + 0.5) * (3.2 / 64.0);
                (Ray::new(Vec3::new(u, v, 3.0), -Vec3::Z).unwrap(), 10.0)
            })
        })
        .collect()
}

fn capture_source_and_rays(directory: &std::path::Path, mesh: &Mesh, rays: &[(Ray, f32)]) {
    // All actual source words retained outside clocks; position-only scope,
    // not a hash standing in for output equivalence or an independent oracle.
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(directory.join("source.pmr"))
        .unwrap();
    let mut writer = BufWriter::new(file);
    writer.write_all(b"PMR1").unwrap();
    writer
        .write_all(&(mesh.vertex_count() as u64).to_le_bytes())
        .unwrap();
    writer
        .write_all(&(mesh.triangle_count() as u64).to_le_bytes())
        .unwrap();
    for point in mesh.vertices() {
        for value in point {
            writer.write_all(&value.to_bits().to_le_bytes()).unwrap();
        }
    }
    for face in mesh.triangles() {
        for value in face {
            writer.write_all(&value.to_le_bytes()).unwrap();
        }
    }
    writer.write_all(b"END1").unwrap();
    writer.flush().unwrap();
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(directory.join("rays.prr"))
        .unwrap();
    let mut writer = BufWriter::new(file);
    writer.write_all(b"PRR1").unwrap();
    writer
        .write_all(&(rays.len() as u64).to_le_bytes())
        .unwrap();
    for (ray, maximum) in rays {
        for value in ray
            .origin()
            .to_array()
            .into_iter()
            .chain(ray.direction().to_array())
            .chain([*maximum])
        {
            writer.write_all(&value.to_bits().to_le_bytes()).unwrap();
        }
    }
    writer.write_all(b"END1").unwrap();
    writer.flush().unwrap();
}
fn cpu_bits(values: &[Option<RayProjection>]) -> Vec<ProjectionBits> {
    values
        .iter()
        .map(|value| {
            value.map(|value| {
                [
                    value.position.x.to_bits(),
                    value.position.y.to_bits(),
                    value.position.z.to_bits(),
                    value.distance.to_bits(),
                ]
            })
        })
        .collect()
}
fn gpu_bits(values: &[Option<GpuRayHitProjection>]) -> Vec<ProjectionBits> {
    values
        .iter()
        .map(|value| {
            value.map(|value| {
                [
                    value.position.x.to_bits(),
                    value.position.y.to_bits(),
                    value.position.z.to_bits(),
                    value.distance.to_bits(),
                ]
            })
        })
        .collect()
}
fn bit_records(values: &[ProjectionBits]) -> Vec<[u32; 5]> {
    // Canonical JSON-compatible [present,x_bits,y_bits,z_bits,distance_bits].
    values
        .iter()
        .map(|value| value.map_or([0; 5], |value| [1, value[0], value[1], value[2], value[3]]))
        .collect()
}
fn check_cpu(actual: &[Option<RayProjection>], expected: &[Option<RayProjection>], copy: usize) {
    assert_eq!(
        cpu_bits(actual),
        cpu_bits(expected),
        "copy={copy} CPU actual fresh projection bits"
    );
}
fn check_gpu(
    actual: &[Option<GpuRayHitProjection>],
    expected: &[Option<RayProjection>],
    copy: usize,
    stable: &mut [Option<Vec<ProjectionBits>>],
) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "copy={copy} GPU complete count"
    );
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        match (actual, expected) {
            (None, None) => {}
            (Some(actual), Some(expected)) => {
                assert!(
                    actual.position.is_finite()
                        && actual.distance.is_finite()
                        && actual.distance >= 0.0
                );
                assert!(
                    (actual.position - expected.position).abs().max_element()
                        <= POSITION_ABS_TOLERANCE,
                    "copy={copy} ray={index} GPU position accuracy"
                );
                assert!(
                    (actual.distance - expected.distance).abs() <= DISTANCE_ABS_TOLERANCE,
                    "copy={copy} ray={index} GPU distance accuracy"
                );
            }
            _ => panic!("copy={copy} ray={index} hit/miss disagreement"),
        }
    }
    let bits = gpu_bits(actual);
    if let Some(prior) = &stable[copy] {
        assert_eq!(&bits, prior, "copy={copy} GPU lane bit stability");
    } else {
        stable[copy] = Some(bits);
    }
}

fn sample(
    lane: Lane,
    members: &mut [Member],
    expected: &[Option<RayProjection>],
    previous: &mut Option<OwnedOutputs>,
    gpu_stable: &mut [Option<Vec<ProjectionBits>>],
) -> f64 {
    let start = Instant::now();
    drop(previous.take()); // Full prior owned GROUP disposal stays inside clock.
    match lane {
        Lane::CpuMaterialized => {
            let actual: Vec<_> = members
                .iter()
                .map(|member| {
                    let mut projections = Vec::new();
                    member
                        .cpu
                        .raycast_prepared_projections_into(&member.prepared, &mut projections);
                    projections
                })
                .collect();
            *previous = Some(OwnedOutputs::Cpu(actual));
            black_box(previous.as_ref().unwrap());
            let elapsed = start.elapsed().as_secs_f64() * 1000.0;
            let Some(OwnedOutputs::Cpu(actual)) = previous.as_ref() else {
                unreachable!()
            };
            assert_eq!(actual.len(), members.len());
            for (copy, actual) in actual.iter().enumerate() {
                check_cpu(actual, expected, copy);
            }
            elapsed
        }
        Lane::GpuDownloaded => {
            let actual: Vec<_> = members
                .iter_mut()
                .map(|member| {
                    pollster::block_on(member.gpu.raycast_first_resident().unwrap().download())
                        .unwrap()
                })
                .collect();
            *previous = Some(OwnedOutputs::Gpu(actual));
            black_box(previous.as_ref().unwrap());
            let elapsed = start.elapsed().as_secs_f64() * 1000.0;
            let Some(OwnedOutputs::Gpu(actual)) = previous.as_ref() else {
                unreachable!()
            };
            assert_eq!(actual.len(), members.len());
            for (copy, actual) in actual.iter().enumerate() {
                check_gpu(actual, expected, copy, gpu_stable);
            }
            elapsed
        }
        Lane::CpuUploaded | Lane::GpuResident => {
            let mut residents = Vec::with_capacity(members.len());
            // Both resident destinations use EXACT existing per-member upload/
            // dispatch + mapped fence policy. No cross-mesh batching in this trial.
            for member in members.iter_mut() {
                let mut resident = if matches!(lane, Lane::CpuUploaded) {
                    // This public CPU fallback deliberately retains its allocation,
                    // just like the GPU output and the transport's packing scratch.
                    // Every projection is freshly traversed/overwritten; no result cache.
                    member.cpu.raycast_prepared_projections_into(
                        &member.prepared,
                        &mut member.cpu_upload_scratch,
                    );
                    member
                        .gpu
                        .upload_cpu_projections_resident(&member.cpu_upload_scratch)
                        .unwrap()
                } else {
                    member.gpu.raycast_first_resident().unwrap()
                };
                pollster::block_on(resident.wait_retain()).unwrap();
                black_box(resident.ray_count());
                residents.push(resident); // ALL independent outputs held to timer end.
            }
            black_box(&residents);
            let elapsed = start.elapsed().as_secs_f64() * 1000.0;
            for (copy, resident) in residents.into_iter().enumerate() {
                let actual = pollster::block_on(resident.download()).unwrap(); // SAME timed output; no rerun.
                if matches!(lane, Lane::CpuUploaded) {
                    assert_eq!(
                        gpu_bits(&actual),
                        cpu_bits(expected),
                        "copy={copy} exact fresh CPU transport output"
                    );
                } else {
                    check_gpu(&actual, expected, copy, gpu_stable);
                }
                drop(actual); // Verification transport/materialization not resident timing.
            }
            elapsed
        }
    }
}
fn report(
    scale: &str,
    copies: usize,
    declared_kernel: &str,
    lane: Lane,
    round: usize,
    times: &[f64],
) {
    assert!(times.iter().all(|value| value.is_finite() && *value >= 0.0));
    let mut sorted = times.to_vec();
    sorted.sort_by(f64::total_cmp);
    let at = |q: f64| sorted[((sorted.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    let median = at(0.5);
    let mut deviations: Vec<_> = sorted.iter().map(|value| (value - median).abs()).collect();
    deviations.sort_by(f64::total_cmp);
    println!(
        "{{\"development_only\":true,\"publication_allowed\":false,\"kind\":\"warm\",\"scale\":\"{scale}\",\"copies\":{copies},\"rays_per_member\":{RAYS},\"declared_kernel\":\"{declared_kernel}\",\"lane\":\"{}\",\"round\":{round},\"retained\":{},\"median_ms\":{median},\"p95_ms\":{},\"p99_ms\":{},\"mad_ms\":{},\"samples_ms\":{times:?}}}",
        lane.name(),
        times.len(),
        at(0.95),
        at(0.99),
        deviations[(deviations.len() - 1) / 2]
    );
}

#[test]
#[ignore = "manual private normal-library first-hit producer; root runs alone in Release"]
fn exact_gpu_first_hit_stack_development_ab() {
    let raw = std::env::var("GPU_FIRST_HIT_ARGS")
        .expect("scale retained warmups copies declared-kernel required");
    let args: Vec<_> = raw.split_whitespace().collect();
    assert_eq!(args.len(), 5);
    let scale = args[0];
    let retained: usize = args[1].parse().unwrap();
    let warmups: usize = args[2].parse().unwrap();
    let copies: usize = args[3].parse().unwrap();
    let declared_kernel = args[4];
    assert!(matches!(retained, 101 | 10000));
    assert_eq!(warmups, 20);
    assert!(matches!(copies, 1 | 10));
    assert!(matches!(declared_kernel, "original64" | "depth-selected"));
    assert_eq!(
        rayon::current_num_threads(),
        16,
        "frozen CPU thread budget; set RAYON_NUM_THREADS=16 before process"
    );
    let output = PathBuf::from(
        std::env::var_os("GPU_FIRST_HIT_OUTPUT_DIR")
            .expect("new absolute output directory required"),
    );
    assert!(output.is_absolute() && !output.exists());
    std::fs::create_dir(&output).expect("refuse existing directory; parent must already exist");
    let start = Instant::now();
    let mesh: Mesh = if scale == "custom" {
        let input = PathBuf::from(
            std::env::var_os("GPU_FIRST_HIT_INPUT_OBJ")
                .expect("custom requires original registered Lion OBJ; no fallback"),
        );
        assert!(input.is_absolute());
        let imported = import_mesh(
            &std::fs::read(&input).unwrap(),
            Some(MeshFileFormat::Obj),
            MeshImportOptions {
                obj_polygons: ObjPolygonPolicy::Reject,
                ..MeshImportOptions::default()
            },
        )
        .unwrap();
        assert!(
            imported.report.warnings.is_empty(),
            "no silent conversion or ignored statements"
        );
        assert_eq!(
            imported.report.source_positions,
            imported.mesh.vertex_count()
        );
        assert_eq!(imported.report.source_faces, imported.mesh.triangle_count());
        assert_eq!(imported.mesh.vertex_count(), 176331);
        assert_eq!(imported.mesh.triangle_count(), 300000);
        imported.mesh
    } else {
        assert!(
            std::env::var_os("GPU_FIRST_HIT_INPUT_OBJ").is_none(),
            "custom input forbidden on procedural case"
        );
        let (segments, rings) = match scale {
            "small" => (32, 16),
            "medium" => (160, 96),
            "huge" => (512, 512),
            "giant" => (1152, 1152),
            _ => panic!("small|medium|huge|giant|custom required"),
        };
        primitives::deformed_sphere(1.0, segments, rings).unwrap()
    };
    assert!(
        mesh.attributes().normals.is_none()
            && mesh.attributes().tangents.is_none()
            && mesh.attributes().tex_coords_0.is_none()
            && mesh.attributes().colors_0.is_none()
            && mesh.triangle_materials().is_none(),
        "position-only source; never strip channels"
    );
    let fixture_ms = start.elapsed().as_secs_f64() * 1000.0;
    let start = Instant::now();
    let rays = deterministic_rays();
    assert_eq!(rays.len(), RAYS);
    let ray_generation_ms = start.elapsed().as_secs_f64() * 1000.0;
    let start = Instant::now();
    capture_source_and_rays(&output, &mesh, &rays);
    let source_capture_ms = start.elapsed().as_secs_f64() * 1000.0;
    // Conservative host declared-byte preflight, not physical-memory availability.
    // A binary tree over T nonempty triangle leaves has at most2T-1 nodes.
    let max_nodes = mesh
        .triangle_count()
        .checked_mul(2)
        .unwrap()
        .checked_sub(1)
        .unwrap();
    let member_byte_bound = u64::try_from(mesh.vertex_count())
        .unwrap()
        .checked_mul(16)
        .unwrap()
        .checked_add(
            u64::try_from(mesh.triangle_count())
                .unwrap()
                .checked_mul(16)
                .unwrap(),
        )
        .unwrap()
        .checked_add(u64::try_from(max_nodes).unwrap().checked_mul(32).unwrap())
        .unwrap()
        .checked_add((RAYS as u64).checked_mul(64).unwrap())
        .unwrap()
        .checked_add(4)
        .unwrap();
    let group_byte_bound = member_byte_bound.checked_mul(copies as u64).unwrap();
    let host_budget: u64 = std::env::var("GPU_FIRST_HIT_MAX_DECLARED_RESIDENT_BYTES")
        .expect("explicit host GPU declared-byte budget required")
        .parse()
        .unwrap();
    assert!(
        group_byte_bound <= host_budget,
        "whole requested case exceeds prospective host byte budget; REFUSE, no substitution"
    );
    let start = Instant::now();
    let reference = MeshQuery::new(&mesh);
    let expected: Vec<_> = rays
        .iter()
        .map(|&(ray, limit)| reference.raycast_projection_max(ray, limit))
        .collect();
    assert!(expected.iter().any(Option::is_some) && expected.iter().any(Option::is_none));
    let cpu_reference_bits = bit_records(&cpu_bits(&expected));
    drop(reference);
    let reference_setup_ms = start.elapsed().as_secs_f64() * 1000.0;
    let start = Instant::now();
    let device =
        pollster::block_on(GpuMeshDevice::request()).expect("real GPU REQUIRED; no adapter skip");
    let device_ms = start.elapsed().as_secs_f64() * 1000.0;
    let mut members = Vec::with_capacity(copies);
    let mut cpu_setup_ms = Vec::with_capacity(copies);
    let mut gpu_mesh_setup_ms = Vec::with_capacity(copies);
    let mut gpu_ray_setup_ms = Vec::with_capacity(copies);
    let mut node_counts = Vec::with_capacity(copies);
    let mut depths = Vec::with_capacity(copies);
    let mut declared_bytes = Vec::with_capacity(copies);
    for _ in 0..copies {
        let start = Instant::now();
        let cpu = MeshQuery::new(&mesh);
        let prepared = PreparedRayBatch::new(&rays);
        cpu_setup_ms.push(start.elapsed().as_secs_f64() * 1000.0);
        let start = Instant::now();
        // New preparation/member, NOT clone of a GPU prepared query. Public
        // methods perform actual coordinate/depth/storage/dispatch limit checks.
        let gpu_query = device
            .prepare_mesh_query(&mesh)
            .expect("GPU query preparation REFUSED");
        gpu_mesh_setup_ms.push(start.elapsed().as_secs_f64() * 1000.0);
        node_counts.push(gpu_query.node_count());
        depths.push(gpu_query.max_depth());
        assert!(gpu_query.node_count() <= max_nodes);
        let start = Instant::now();
        let gpu = gpu_query
            .prepare_first_hit_rays(&rays)
            .expect("GPU ray batch preparation REFUSED");
        gpu_ray_setup_ms.push(start.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(gpu.ray_count(), RAYS);
        assert!(gpu.resident_bytes() <= member_byte_bound);
        declared_bytes.push(gpu.resident_bytes());
        members.push(Member {
            cpu,
            prepared,
            cpu_upload_scratch: Vec::new(),
            gpu,
        });
    }
    let total_declared_bytes = declared_bytes
        .iter()
        .try_fold(0_u64, |sum, &bytes| sum.checked_add(bytes))
        .unwrap();
    assert!(total_declared_bytes <= host_budget);
    eprintln!(
        "PRIVATE NORMAL-LIBRARY DEVELOPMENT; adapter={:?}; scale={scale}; copies={copies}; rays_per_member={RAYS}; retained={retained}; warmups={warmups}; rayon_threads=16; declared_kernel={declared_kernel}; actual_kernel_binding=external_source_artifact_required; all_outputs_checked=true",
        device.adapter_name()
    );
    let custom_fixture_id = if scale == "custom" {
        "\"lion-static\""
    } else {
        "null"
    };
    println!(
        "{{\"development_only\":true,\"publication_allowed\":false,\"kind\":\"preparation\",\"scale\":\"{scale}\",\"copies\":{copies},\"rays_per_member\":{RAYS},\"declared_kernel\":\"{declared_kernel}\",\"vertices\":{},\"faces\":{},\"fixture_ms\":{fixture_ms},\"ray_generation_ms\":{ray_generation_ms},\"source_capture_ms\":{source_capture_ms},\"source_sidecar\":\"source.pmr\",\"ray_sidecar\":\"rays.prr\",\"custom_fixture_id\":{custom_fixture_id},\"reference_setup_ms\":{reference_setup_ms},\"device_ms\":{device_ms},\"cpu_bvh_ray_setup_per_member_ms\":{cpu_setup_ms:?},\"gpu_bvh_geometry_setup_per_member_ms\":{gpu_mesh_setup_ms:?},\"gpu_ray_setup_per_member_ms\":{gpu_ray_setup_ms:?},\"gpu_node_counts\":{node_counts:?},\"gpu_max_depths\":{depths:?},\"declared_resident_bytes_per_member\":{declared_bytes:?},\"declared_resident_bytes_total\":{total_declared_bytes},\"host_byte_budget\":{host_budget},\"host_conservative_byte_bound\":{group_byte_bound},\"position_abs_tolerance\":{POSITION_ABS_TOLERANCE},\"distance_abs_tolerance\":{DISTANCE_ABS_TOLERANCE},\"cpu_scalar_reference_bits\":{cpu_reference_bits:?}}}",
        mesh.vertex_count(),
        mesh.triangle_count()
    );
    let forward = [
        Lane::CpuMaterialized,
        Lane::GpuDownloaded,
        Lane::CpuUploaded,
        Lane::GpuResident,
    ];
    let mut gpu_stable = vec![None; copies];
    for lane in forward {
        let mut previous = None;
        let first = sample(
            lane,
            &mut members,
            &expected,
            &mut previous,
            &mut gpu_stable,
        );
        if matches!(lane, Lane::GpuDownloaded) {
            let first_gpu_bits: Vec<_> = gpu_stable
                .iter()
                .map(|bits| bit_records(bits.as_ref().unwrap()))
                .collect();
            // Exact complete actual first GPU payload, no checksum-only parity.
            println!(
                "{{\"development_only\":true,\"publication_allowed\":false,\"kind\":\"first\",\"scale\":\"{scale}\",\"copies\":{copies},\"declared_kernel\":\"{declared_kernel}\",\"lane\":\"{}\",\"prepared_one_shot_ms\":{first},\"first_gpu_bits\":{first_gpu_bits:?}}}",
                lane.name()
            );
        } else {
            println!(
                "{{\"development_only\":true,\"publication_allowed\":false,\"kind\":\"first\",\"scale\":\"{scale}\",\"copies\":{copies},\"declared_kernel\":\"{declared_kernel}\",\"lane\":\"{}\",\"prepared_one_shot_ms\":{first}}}",
                lane.name()
            );
        }
    }
    let mut reverse = forward;
    reverse.reverse();
    for (round, order) in [forward, reverse].into_iter().enumerate() {
        for lane in order {
            eprintln!(
                "{scale} copies={copies} round={round} lane={} ({warmups} warmups + {retained} samples; every actual output checked)",
                lane.name()
            );
            let mut previous = None;
            for _ in 0..warmups {
                sample(
                    lane,
                    &mut members,
                    &expected,
                    &mut previous,
                    &mut gpu_stable,
                );
            }
            let mut times = Vec::with_capacity(retained);
            for _ in 0..retained {
                times.push(sample(
                    lane,
                    &mut members,
                    &expected,
                    &mut previous,
                    &mut gpu_stable,
                ));
            }
            report(scale, copies, declared_kernel, lane, round, &times);
        }
    }
}
