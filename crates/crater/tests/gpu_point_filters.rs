#![cfg(feature = "gpu-core")]
//! GPU voxel downsampling and duplicate consolidation must equal the CPU
//! results exactly (bitwise positions, cells, provenance, order, errors).
//! Run also with `CRATER_GPU_LIMITS=webgpu-default`.

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_point_filters::{GpuDuplicateRemap, GpuPointFilterError};
use crater::pointcloud_filters::{
    DuplicateConsolidationOptions, DuplicateConsolidationResult, DuplicateNormalPolicy,
    PointCloudFilterError, PointCloudFilterLimits, VoxelDownsampleOptions,
    VoxelDownsampleResult, VoxelRepresentativePolicy, consolidate_exact_duplicates,
    voxel_downsample,
};
use crater::{Vec3, primitives};
use glam::DVec3;

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Sphere samples, exact duplicates, cell-boundary and near-zero values.
fn cloud(segments: u32, rings: u32, seed: u64) -> Vec<Vec3> {
    let mesh = primitives::deformed_sphere(1.0, segments, rings).unwrap();
    let mut points: Vec<Vec3> = mesh.vertices().iter().map(|&p| Vec3::from(p)).collect();
    let mut rng = Rng(seed);
    let base = points.len();
    for _ in 0..base / 7 {
        let source = points[(rng.next() % base as u64) as usize];
        points.push(source);
    }
    for k in 0..200 {
        let t = k as f32 * 0.01 - 1.0;
        points.push(Vec3::new(t, -t, 0.0));
        points.push(Vec3::new(1e-30 * t, 1e-8 * rng.unit(), -0.0));
        points.push(Vec3::new(0.05 * (k % 9) as f32, 0.1 * rng.unit(), -0.05));
    }
    for _ in 0..500 {
        points.push(Vec3::new(rng.unit() * 3.0 - 1.5, rng.unit() - 0.5, rng.unit() * 1e-3));
    }
    // Interleave so groups are not contiguous in source order.
    let len = points.len();
    let mut order: Vec<usize> = (0..len).collect();
    for i in (1..len).rev() {
        order.swap(i, (rng.next() % (i as u64 + 1)) as usize);
    }
    order.into_iter().map(|i| points[i]).collect()
}

fn voxel_bits(result: &VoxelDownsampleResult) -> Vec<[u32; 3]> {
    result
        .points
        .iter()
        .map(|p| p.to_array().map(f32::to_bits))
        .collect()
}

fn duplicate_bits(result: &DuplicateConsolidationResult) -> Vec<[u32; 3]> {
    result
        .points
        .iter()
        .map(|p| p.to_array().map(f32::to_bits))
        .collect()
}

fn check_voxels(device: &GpuMeshDevice, points: &[Vec3], label: &str) {
    let mut prepared = device.prepare_voxel_downsample(points).unwrap();
    let options = [
        (0.05, DVec3::ZERO),
        (0.013, DVec3::new(0.123, -7.5, 1e-3)),
        (0.1, DVec3::new(-0.05, 0.0, 0.0)),
        (1e6, DVec3::ZERO),
        (1e-6, DVec3::new(1e-300, -2.5, 0.0)),
        (0.3, DVec3::new(1e15, -1e15, 3.0)),
    ];
    for (voxel_size, grid_origin) in options {
        for representative in [
            VoxelRepresentativePolicy::Centroid,
            VoxelRepresentativePolicy::FirstSource,
            VoxelRepresentativePolicy::NearestToCentroid,
        ] {
            let options = VoxelDownsampleOptions {
                voxel_size,
                grid_origin,
                representative,
                limits: PointCloudFilterLimits::default(),
            };
            let cpu = voxel_downsample(points, options);
            let mut resident = match prepared.downsample_resident(options) {
                Ok(resident) => resident,
                Err(GpuPointFilterError::Filter(error)) => {
                    assert_eq!(Err(error), cpu.map(|_| ()), "{label} {options:?}");
                    continue;
                }
                Err(error) => panic!("{error}"),
            };
            let cells = pollster::block_on(resident.download_cells());
            let gpu = pollster::block_on(resident.download_voxels());
            match (cpu, gpu) {
                (Ok(cpu), Ok(gpu)) => {
                    assert_eq!(gpu, cpu, "{label} {options:?}");
                    assert_eq!(voxel_bits(&gpu), voxel_bits(&cpu), "{label} {options:?}");
                    let cpu_cells: Vec<_> = cpu.samples.iter().map(|s| s.cell).collect();
                    assert_eq!(cells.unwrap(), cpu_cells, "{label} {options:?}");
                    // The recorded emit: the capacity follows the previous
                    // emit's output count (more or fewer outputs than the
                    // last options), flat and as the struct, also after a
                    // wait_retain.
                    for mode in ["struct", "flat", "waited"] {
                        let mut resident = prepared.downsample_emit(options).unwrap();
                        if mode == "waited" {
                            let count = pollster::block_on(resident.wait_retain()).unwrap();
                            assert_eq!(count, cpu.points.len(), "{label} {options:?}");
                        }
                        let context = format!("{label} {options:?} emit {mode}");
                        if mode == "flat" {
                            let groups = pollster::block_on(resident.download())
                                .unwrap_or_else(|error| panic!("{context}: {error}"));
                            assert_eq!(groups.source_to_output, cpu.source_to_output, "{context}");
                            assert_eq!(groups.points, cpu.points, "{context}");
                            for (output, sample) in cpu.samples.iter().enumerate() {
                                assert_eq!(groups.sources_of(output), sample.source_indices);
                            }
                        } else {
                            let gpu = pollster::block_on(resident.download_voxels())
                                .unwrap_or_else(|error| panic!("{context}: {error}"));
                            assert_eq!(voxel_bits(&gpu), voxel_bits(&cpu), "{context}");
                            assert_eq!(gpu, cpu, "{context}");
                        }
                    }
                }
                (Err(cpu), Err(GpuPointFilterError::Filter(gpu))) => {
                    assert_eq!(gpu, cpu, "{label} {options:?}");
                    let emitted = prepared
                        .downsample_emit(options)
                        .and_then(|resident| pollster::block_on(resident.download_voxels()));
                    match emitted {
                        Err(GpuPointFilterError::Filter(error)) => {
                            assert_eq!(error, cpu, "{label} {options:?} emit")
                        }
                        other => panic!("{label} {options:?} emit: {other:?}"),
                    }
                }
                (cpu, gpu) => panic!("{label} {options:?}: cpu {cpu:?} gpu {gpu:?}"),
            }
        }
    }
}

#[test]
fn gpu_voxel_downsample_matches_cpu_exactly() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    // 1, 2 and 3 radix passes.
    check_voxels(&device, &cloud(6, 4, 3)[..150], "tiny");
    check_voxels(&device, &cloud(40, 30, 5), "small");
    check_voxels(&device, &cloud(300, 230, 7), "large");
    // Twice through the same prepared buffers.
    let points = cloud(64, 48, 11);
    let mut prepared = device.prepare_voxel_downsample(&points).unwrap();
    let options = VoxelDownsampleOptions::new(0.02);
    let cpu = voxel_downsample(&points, options).unwrap();
    for _ in 0..2 {
        let gpu = pollster::block_on(
            prepared
                .downsample_resident(options)
                .unwrap()
                .download_voxels(),
        )
        .unwrap();
        assert_eq!(gpu, cpu);
    }
}

#[test]
fn gpu_voxel_downsample_reports_cpu_errors() {
    let Some(device) = device() else {
        return;
    };
    let mut points = cloud(20, 10, 13);
    let mut prepared = device.prepare_voxel_downsample(&points).unwrap();
    let mut options = VoxelDownsampleOptions::new(1e-17);
    // Coordinates near 1 overflow 2^53 cells: the first sample and axis.
    let gpu = pollster::block_on(prepared.downsample_resident(options).unwrap().wait_retain());
    let cpu = voxel_downsample(&points, options).unwrap_err();
    match gpu {
        Err(GpuPointFilterError::Filter(error)) => assert_eq!(error, cpu),
        other => panic!("{other:?}"),
    }
    for (size, error) in [
        (0.0, PointCloudFilterError::InvalidVoxelSize),
        (f64::NAN, PointCloudFilterError::InvalidVoxelSize),
    ] {
        options.voxel_size = size;
        match prepared.downsample_resident(options) {
            Err(GpuPointFilterError::Filter(gpu)) => assert_eq!(gpu, error),
            _ => panic!("expected {error:?}"),
        }
    }
    options.voxel_size = 0.1;
    options.grid_origin = DVec3::new(f64::INFINITY, 0.0, 0.0);
    assert!(matches!(
        prepared.downsample_resident(options),
        Err(GpuPointFilterError::Filter(PointCloudFilterError::InvalidGridOrigin))
    ));
    options.grid_origin = DVec3::ZERO;
    points[17].y = f32::NAN;
    let mut prepared = device.prepare_voxel_downsample(&points).unwrap();
    assert!(matches!(
        prepared.downsample_resident(options),
        Err(GpuPointFilterError::Filter(PointCloudFilterError::NonFinitePoint { index: 17 }))
    ));
    let mut empty = device.prepare_voxel_downsample(&[]).unwrap();
    let gpu = pollster::block_on(empty.downsample_resident(options).unwrap().download_voxels());
    assert_eq!(gpu.unwrap(), voxel_downsample(&[], options).unwrap());
}

fn normals_for(points: &[Vec3], seed: u64) -> Vec<Vec3> {
    let mut rng = Rng(seed);
    points
        .iter()
        .map(|_| match rng.next() % 4 {
            0 => Vec3::Z,
            1 => Vec3::new(0.0, -0.0, 1.0),
            2 => Vec3::new(1.0, 2.0, 2.0) / 3.0,
            _ => Vec3::new(rng.unit() - 0.5, 0.25, 1.0),
        })
        .collect()
}

fn check_duplicates(device: &GpuMeshDevice, points: &[Vec3], label: &str) {
    let normals = normals_for(points, 17);
    // One value reused by every remap download (stale contents must go).
    let mut remap = GpuDuplicateRemap {
        source_to_output: vec![7; 3],
        representatives: vec![9; 100_000],
        points: vec![Vec3::ONE; 5],
    };
    for with_normals in [false, true] {
        let normals = with_normals.then_some(normals.as_slice());
        let mut prepared = device.prepare_duplicate_consolidation(points, normals).unwrap();
        for policy in [DuplicateNormalPolicy::Ignore, DuplicateNormalPolicy::ExactBits] {
            let options = DuplicateConsolidationOptions {
                normal_policy: policy,
                ..Default::default()
            };
            let cpu = consolidate_exact_duplicates(points, normals, options);
            let gpu = prepared
                .consolidate_resident(options)
                .and_then(|resident| pollster::block_on(resident.download_duplicates()))
                .map_err(|error| match error {
                    GpuPointFilterError::Filter(error) => error,
                    other => panic!("{other}"),
                });
            match (cpu, gpu) {
                (Ok(cpu), Ok(gpu)) => {
                    assert_eq!(gpu, cpu, "{label} {policy:?} {with_normals}");
                    assert_eq!(duplicate_bits(&gpu), duplicate_bits(&cpu));
                    // The struct from a `consolidate_remap` run (the recorded
                    // map below 131,072 samples), also after a wait_retain.
                    for waited in [false, true] {
                        let mut resident = prepared.consolidate_remap(options).unwrap();
                        if waited {
                            pollster::block_on(resident.wait_retain()).unwrap();
                        }
                        let gpu = pollster::block_on(resident.download_duplicates()).unwrap();
                        let context = format!("{label} {policy:?} {with_normals} remap struct");
                        assert_eq!(gpu, cpu, "{context}");
                        assert_eq!(duplicate_bits(&gpu), duplicate_bits(&cpu), "{context}");
                    }
                    // The remap emit: recorded with the run (also after a
                    // wait_retain) and after a plain resident run.
                    for mode in ["recorded", "recorded waited", "resident"] {
                        let mut resident = if mode == "resident" {
                            prepared.consolidate_resident(options)
                        } else {
                            prepared.consolidate_remap(options)
                        }
                        .unwrap();
                        if mode == "recorded waited" {
                            let count = pollster::block_on(resident.wait_retain()).unwrap();
                            assert_eq!(count, cpu.points.len());
                        }
                        pollster::block_on(resident.download_remap_into(&mut remap)).unwrap();
                        let context = format!("{label} {policy:?} {with_normals} {mode}");
                        assert_eq!(remap.source_to_output, cpu.source_to_output, "{context}");
                        let representatives: Vec<u32> = cpu
                            .samples
                            .iter()
                            .map(|sample| sample.representative_source)
                            .collect();
                        assert_eq!(remap.representatives, representatives, "{context}");
                        let bits = |points: &[Vec3]| -> Vec<[u32; 3]> {
                            points
                                .iter()
                                .map(|point| point.to_array().map(f32::to_bits))
                                .collect()
                        };
                        assert_eq!(bits(&remap.points), bits(&cpu.points), "{context}");
                    }
                }
                (Err(cpu), Err(gpu)) => {
                    assert_eq!(gpu, cpu, "{label} {policy:?}");
                    let remap_error = prepared
                        .consolidate_remap(options)
                        .and_then(|resident| {
                            pollster::block_on(resident.download_remap_into(&mut remap))
                        })
                        .unwrap_err();
                    match remap_error {
                        GpuPointFilterError::Filter(error) => assert_eq!(error, cpu),
                        other => panic!("{other}"),
                    }
                }
                (cpu, gpu) => panic!("{label} {policy:?}: cpu {cpu:?} gpu {gpu:?}"),
            }
        }
    }
}

#[test]
fn gpu_duplicate_consolidation_matches_cpu_exactly() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    check_duplicates(&device, &cloud(6, 4, 3)[..150], "tiny");
    check_duplicates(&device, &cloud(40, 30, 5), "small");
    check_duplicates(&device, &cloud(300, 230, 7), "large");
    // Signed zeros are distinct bit patterns.
    let points = vec![
        Vec3::ZERO,
        Vec3::new(-0.0, 0.0, 0.0),
        Vec3::ZERO,
        Vec3::ONE,
        Vec3::new(-0.0, 0.0, 0.0),
    ];
    check_duplicates(&device, &points, "zeros");
    check_duplicates(&device, &[Vec3::new(1.0, 2.0, 3.0)], "one sample");
    let one_group = vec![Vec3::new(0.5, -2.0, 3.0); 70_000];
    check_duplicates(&device, &one_group, "one group");
    // From 131,072 samples the remap emit downloads head bits instead.
    let mut large = cloud(420, 330, 9);
    let repeats: Vec<Vec3> = large.iter().step_by(3).copied().collect();
    large.extend(repeats);
    assert!(large.len() >= 1 << 17);
    check_duplicates(&device, &large, "large remap");
    check_duplicates(&device, &vec![Vec3::new(0.5, -2.0, 3.0); 140_000], "one large group");
}

#[test]
fn gpu_duplicate_consolidation_reports_cpu_errors() {
    let Some(device) = device() else {
        return;
    };
    let points = cloud(30, 20, 19);
    let mut normals = normals_for(&points, 23);
    let limited = |relations| DuplicateConsolidationOptions {
        normal_policy: DuplicateNormalPolicy::ExactBits,
        limits: PointCloudFilterLimits {
            max_neighbor_relations: relations,
            ..Default::default()
        },
    };
    let mut prepared = device
        .prepare_duplicate_consolidation(&points, Some(&normals))
        .unwrap();
    for relations in [10, points.len() as u64, 1_000_000_000] {
        for policy in [DuplicateNormalPolicy::Ignore, DuplicateNormalPolicy::ExactBits] {
            let mut options = limited(relations);
            options.normal_policy = policy;
            let cpu = consolidate_exact_duplicates(&points, Some(&normals), options);
            let gpu = match prepared.consolidate_resident(options) {
                Ok(resident) => pollster::block_on(resident.download_duplicates()),
                Err(error) => Err(error),
            };
            match (cpu, gpu) {
                (Ok(cpu), Ok(gpu)) => assert_eq!(gpu, cpu),
                (Err(cpu), Err(GpuPointFilterError::Filter(gpu))) => assert_eq!(gpu, cpu),
                (cpu, gpu) => panic!("{relations} {policy:?}: cpu {cpu:?} gpu {gpu:?}"),
            }
        }
    }
    let angle = DuplicateConsolidationOptions {
        normal_policy: DuplicateNormalPolicy::WithinAngle {
            maximum_radians: 0.1,
        },
        ..Default::default()
    };
    assert!(matches!(
        prepared.consolidate_resident(angle),
        Err(GpuPointFilterError::Unsupported(_))
    ));
    normals[40] = Vec3::ZERO;
    normals[90] = Vec3::new(f32::INFINITY, 0.0, 0.0);
    let mut prepared = device
        .prepare_duplicate_consolidation(&points, Some(&normals))
        .unwrap();
    for policy in [DuplicateNormalPolicy::Ignore, DuplicateNormalPolicy::ExactBits] {
        let options = DuplicateConsolidationOptions {
            normal_policy: policy,
            ..Default::default()
        };
        let cpu = consolidate_exact_duplicates(&points, Some(&normals), options).unwrap_err();
        match prepared.consolidate_resident(options) {
            Err(GpuPointFilterError::Filter(gpu)) => assert_eq!(gpu, cpu),
            _ => panic!("expected {cpu:?}"),
        }
    }
    let mut prepared = device
        .prepare_duplicate_consolidation(&points, Some(&normals[1..]))
        .unwrap();
    let cpu = consolidate_exact_duplicates(&points, Some(&normals[1..]), Default::default())
        .unwrap_err();
    match prepared.consolidate_resident(Default::default()) {
        Err(GpuPointFilterError::Filter(gpu)) => assert_eq!(gpu, cpu),
        _ => panic!("expected {cpu:?}"),
    }
    let mut empty = device.prepare_duplicate_consolidation(&[], None).unwrap();
    let gpu = pollster::block_on(
        empty
            .consolidate_resident(Default::default())
            .unwrap()
            .download_duplicates(),
    );
    assert_eq!(
        gpu.unwrap(),
        consolidate_exact_duplicates(&[], None, Default::default()).unwrap()
    );
}

/// Voxels far above the GPU's per-invocation sum length (2048 samples) are
/// finished on the host: a whole 1M-sample cloud in one voxel, and a long
/// voxel among short ones, must equal the CPU and keep the device alive.
#[test]
fn gpu_voxel_downsample_handles_huge_voxels() {
    let Some(device) = device() else {
        return;
    };
    let mut rng = Rng(77);
    let one_voxel: Vec<Vec3> = (0..1 << 20)
        .map(|_| Vec3::new(rng.unit(), rng.unit() * 0.5, rng.unit() * 1e-3))
        .collect();
    let mut mixed: Vec<Vec3> = (0..1 << 18)
        .map(|k| {
            if k % 3 == 0 {
                Vec3::new(rng.unit() * 0.01, rng.unit() * 0.01, 0.0)
            } else {
                Vec3::new(rng.unit() * 4.0 - 2.0, rng.unit() * 4.0, rng.unit())
            }
        })
        .collect();
    mixed.extend((0..5000).map(|k| Vec3::new(3.0 + k as f32 * 1e-6, 0.5, 0.5)));
    for (points, voxel_size) in [(&one_voxel, 100.0), (&mixed, 0.05)] {
        let mut prepared = device.prepare_voxel_downsample(points).unwrap();
        for representative in [
            VoxelRepresentativePolicy::Centroid,
            VoxelRepresentativePolicy::FirstSource,
            VoxelRepresentativePolicy::NearestToCentroid,
        ] {
            let options = VoxelDownsampleOptions {
                representative,
                ..VoxelDownsampleOptions::new(voxel_size)
            };
            let cpu = voxel_downsample(points, options).unwrap();
            let mut resident = prepared.downsample_resident(options).unwrap();
            pollster::block_on(resident.wait_retain()).unwrap();
            let gpu = pollster::block_on(resident.download_voxels()).unwrap();
            assert_eq!(voxel_bits(&gpu), voxel_bits(&cpu), "{voxel_size} {representative:?}");
            assert!(gpu == cpu, "{voxel_size} {representative:?}");
            // The recorded emit falls back for host-finished voxels.
            for _ in 0..2 {
                let resident = prepared.downsample_emit(options).unwrap();
                let gpu = pollster::block_on(resident.download_voxels()).unwrap();
                assert_eq!(voxel_bits(&gpu), voxel_bits(&cpu), "emit {representative:?}");
                assert!(gpu == cpu, "emit {voxel_size} {representative:?}");
            }
        }
    }
}

#[test]
fn gpu_duplicate_consolidation_of_empty_cloud_matches_cpu_for_every_policy() {
    let Some(device) = device() else {
        return;
    };
    let mut empty = device
        .prepare_duplicate_consolidation(&[], Some(&[]))
        .unwrap();
    for normal_policy in [
        DuplicateNormalPolicy::Ignore,
        DuplicateNormalPolicy::ExactBits,
        DuplicateNormalPolicy::WithinAngle {
            maximum_radians: 0.1,
        },
    ] {
        let options = DuplicateConsolidationOptions {
            normal_policy,
            ..Default::default()
        };
        let cpu = consolidate_exact_duplicates(&[], Some(&[]), options).unwrap();
        let gpu = empty
            .consolidate_resident(options)
            .map(|resident| pollster::block_on(resident.download_duplicates()));
        assert_eq!(gpu.unwrap().unwrap(), cpu, "{normal_policy:?}");
    }
}

/// Compensated centroid sums whose f64 partial sums are exact or just not
/// (members spanning about 29 - bitlen(count) binary exponents), with mixed
/// signs, subnormals, zeros and cancelling members, must equal the CPU bit
/// for bit, resident and through the recorded emit.
#[test]
fn gpu_voxel_centroids_match_cpu_at_the_exact_sum_bound() {
    let Some(device) = device() else {
        return;
    };
    let mut rng = Rng(5);
    let mut points = Vec::new();
    // One voxel per case, 16 apart on x; members vary y and z only.
    for case in 0..64u32 {
        let base = 16.0 * case as f32 + 1.0;
        let count = 2 + (case % 9) as usize;
        // Exponent spans around the bound 29 - bitlen(count).
        let span = 20 + (case % 12) as i32;
        for member in 0..count {
            let small = 2f32.powi(-span) * (1.0 + rng.unit());
            let sign = if (member + case as usize) % 3 == 0 { -1.0 } else { 1.0 };
            let y = match member % 4 {
                0 => 1.0 + rng.unit() * 0.5,
                1 => sign * small,
                2 => -(1.0 + rng.unit() * 0.5),
                _ => 0.0,
            };
            let z = match (member + case as usize) % 5 {
                0 => f32::from_bits(1 + rng.unit().to_bits() % 1000),
                1 => -0.0,
                2 => 3.0 - small,
                3 => -(2.0 + small),
                _ => sign * 2f32.powi(-(case as i32 % 40)) * (1.0 + rng.unit()),
            };
            points.push(Vec3::new(base + rng.unit(), y, z));
        }
    }
    let mut prepared = device.prepare_voxel_downsample(&points).unwrap();
    for representative in [
        VoxelRepresentativePolicy::Centroid,
        VoxelRepresentativePolicy::NearestToCentroid,
    ] {
        let options = VoxelDownsampleOptions {
            representative,
            grid_origin: DVec3::new(0.0, -8.0, -8.0),
            ..VoxelDownsampleOptions::new(16.0)
        };
        let cpu = voxel_downsample(&points, options).unwrap();
        assert_eq!(cpu.points.len(), 64);
        for emit in [false, true] {
            let resident = if emit {
                prepared.downsample_emit(options)
            } else {
                prepared.downsample_resident(options)
            }
            .unwrap();
            let gpu = pollster::block_on(resident.download_voxels()).unwrap();
            assert_eq!(voxel_bits(&gpu), voxel_bits(&cpu), "{representative:?} emit {emit}");
            assert!(gpu == cpu, "{representative:?} emit {emit}");
        }
    }
}
