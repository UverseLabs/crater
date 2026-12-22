// Manual real-GPU transport checks. Run explicitly with --ignored; ordinary
// CPU-only CI does not require an adapter. An explicit run fails without one.
use super::*;
use crate::{MeshQuery, RayProjection, primitives};

fn real_device() -> GpuMeshDevice {
    pollster::block_on(GpuMeshDevice::request())
        .expect("minimal-upload validation REQUIRES a real GPU adapter")
}
type ProjectionBits = Option<[u32; 4]>;
fn expected_bits(values: &[Option<RayProjection>]) -> Vec<ProjectionBits> {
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
fn actual_bits(values: &[Option<GpuRayHitProjection>]) -> Vec<ProjectionBits> {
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
fn scratch_bits(batch: &GpuPreparedFirstHitRayBatch) -> Vec<[u32; 4]> {
    batch
        .upload_scratch
        .iter()
        .map(|value| value.0.map(f32::to_bits))
        .collect()
}
fn current_destination(
    batch: &mut GpuPreparedFirstHitRayBatch,
) -> Vec<Option<GpuRayHitProjection>> {
    // Existing private handle + existing readback only: DOES NOT compute/upload
    // or replace the destination whose preservation is being checked.
    pollster::block_on(
        GpuResidentRayHitProjections {
            batch,
            submission: None,
            completed: true,
        }
        .download(),
    )
    .unwrap()
}
fn rays(count: usize) -> Vec<(Ray, f32)> {
    let ray = Ray::new(Vec3::new(0.0, 0.0, 3.0), -Vec3::Z).unwrap();
    (0..count)
        .map(|index| (ray, [0.5, -1.0, f32::NAN, f32::INFINITY][index % 4]))
        .collect()
}

#[test]
#[ignore = "manual real-GPU minimal projection transport validation"]
fn minimal_upload_exact_transport_signed_zero_subnormal_extremes_and_misses() {
    let device = real_device();
    let mesh = primitives::cube(2.0).unwrap();
    let query = device.prepare_mesh_query(&mesh).unwrap();
    let tiny = f32::from_bits(1);
    let corpus = vec![
        None,
        Some(RayProjection {
            position: Vec3::new(-0.0, 0.0, -0.0),
            distance: -0.0,
        }),
        Some(RayProjection {
            position: Vec3::new(0.0, -0.0, 0.0),
            distance: 0.0,
        }),
        Some(RayProjection {
            position: Vec3::new(tiny, -tiny, tiny),
            distance: tiny,
        }),
        Some(RayProjection {
            position: Vec3::new(f32::MAX, -f32::MAX, 1.0),
            distance: f32::MAX,
        }),
        Some(RayProjection {
            position: Vec3::new(1.0e30, -1.0e30, 1.0e30),
            distance: 1.0e30,
        }),
        None,
    ];
    let mut batch = query.prepare_first_hit_rays(&rays(corpus.len())).unwrap();
    for _ in 0..3 {
        let mut resident = batch.upload_cpu_projections_resident(&corpus).unwrap();
        assert_eq!(resident.ray_count(), corpus.len());
        assert_eq!(resident.buffer().size(), corpus.len() as u64 * 16);
        pollster::block_on(resident.wait_retain()).unwrap();
        let actual = pollster::block_on(resident.download()).unwrap();
        assert_eq!(actual_bits(&actual), expected_bits(&corpus));
        let direct = pollster::block_on(
            batch
                .upload_cpu_projections_resident(&corpus)
                .unwrap()
                .download(),
        )
        .unwrap();
        assert_eq!(actual_bits(&direct), expected_bits(&corpus));
    }
    // Finite transported values outside shader geometry bounds and ray limits
    // remain admissible, exactly as existing rich upload's transport policy.
}

#[test]
#[ignore = "manual real-GPU minimal projection transport validation"]
fn minimal_upload_late_invalid_and_count_rejections_preserve_previous_gpu_destination() {
    let device = real_device();
    let mesh = primitives::cube(2.0).unwrap();
    let query = device.prepare_mesh_query(&mesh).unwrap();
    let seed = vec![
        Some(RayProjection {
            position: Vec3::new(-0.0, 1.0, 2.0),
            distance: -0.0
        });
        6
    ];
    let mut batch = query.prepare_first_hit_rays(&rays(seed.len())).unwrap();
    pollster::block_on(batch.upload_cpu_projections_resident(&seed).unwrap().wait()).unwrap();
    let original_scratch = scratch_bits(&batch);
    let valid_changed = Some(RayProjection {
        position: Vec3::new(99.0, 98.0, 97.0),
        distance: 96.0,
    });
    let bad = [
        RayProjection {
            position: Vec3::new(f32::NAN, 0.0, 0.0),
            distance: 0.0,
        },
        RayProjection {
            position: Vec3::new(0.0, f32::INFINITY, 0.0),
            distance: 0.0,
        },
        RayProjection {
            position: Vec3::new(0.0, 0.0, f32::NEG_INFINITY),
            distance: 0.0,
        },
        RayProjection {
            position: Vec3::ZERO,
            distance: f32::NAN,
        },
        RayProjection {
            position: Vec3::ZERO,
            distance: f32::INFINITY,
        },
        RayProjection {
            position: Vec3::ZERO,
            distance: f32::NEG_INFINITY,
        },
        RayProjection {
            position: Vec3::ZERO,
            distance: -1.0,
        },
        RayProjection {
            position: Vec3::ZERO,
            distance: f32::from_bits(0x8000_0001),
        },
    ];
    for invalid in bad {
        let mut incoming = vec![valid_changed; seed.len()];
        incoming[5] = Some(invalid);
        let error = batch
            .upload_cpu_projections_resident(&incoming)
            .err()
            .expect("late entry must reject");
        assert!(matches!(
            error,
            GpuMeshAssetError::InvalidRayProjectionOutput { index: 5 }
        ));
        assert_eq!(scratch_bits(&batch), original_scratch);
        assert_eq!(
            actual_bits(&current_destination(&mut batch)),
            expected_bits(&seed)
        );
    }
    for count in [0, 5, 7] {
        let incoming = vec![Some(bad[0]); count];
        let error = batch
            .upload_cpu_projections_resident(&incoming)
            .err()
            .expect("count must reject first");
        assert!(
            matches!(error, GpuMeshAssetError::InvalidRayProjectionOutputCount { provided, ray_count }
            if provided == count && ray_count == seed.len())
        );
        assert_eq!(scratch_bits(&batch), original_scratch);
        assert_eq!(
            actual_bits(&current_destination(&mut batch)),
            expected_bits(&seed)
        );
    }
    let mut two_bad = vec![valid_changed; seed.len()];
    two_bad[2] = Some(bad[0]);
    two_bad[5] = Some(bad[1]);
    assert!(matches!(
        batch.upload_cpu_projections_resident(&two_bad),
        Err(GpuMeshAssetError::InvalidRayProjectionOutput { index: 2 })
    ));
    assert_eq!(
        actual_bits(&current_destination(&mut batch)),
        expected_bits(&seed)
    );
}

#[test]
#[ignore = "manual real-GPU minimal projection transport validation"]
fn minimal_upload_bounded_seeded_finite_bits_and_batch_tails() {
    let device = real_device();
    let mesh = primitives::cube(2.0).unwrap();
    let query = device.prepare_mesh_query(&mesh).unwrap();
    let mut state = 0x8271_3905_u32;
    let mut finite = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let mut bits = state;
        if bits & 0x7f80_0000 == 0x7f80_0000 {
            bits ^= 0x0080_0000;
        }
        f32::from_bits(bits)
    };
    for count in [1, 3, 127, 128, 129, 257] {
        let corpus: Vec<_> = (0..count)
            .map(|index| {
                if index % 5 == 0 {
                    None
                } else {
                    Some(RayProjection {
                        position: Vec3::new(finite(), finite(), finite()),
                        distance: f32::from_bits(finite().to_bits() & 0x7fff_ffff),
                    })
                }
            })
            .collect();
        let mut batch = query.prepare_first_hit_rays(&rays(count)).unwrap();
        let actual = pollster::block_on(
            batch
                .upload_cpu_projections_resident(&corpus)
                .unwrap()
                .download(),
        )
        .unwrap();
        assert_eq!(actual_bits(&actual), expected_bits(&corpus));
    }
}

#[test]
#[ignore = "manual real-GPU minimal projection transport validation"]
fn minimal_upload_matches_existing_real_cpu_projection_and_rich_transport() {
    let device = real_device();
    let mesh = primitives::cube(2.0).unwrap();
    let ray = Ray::new(Vec3::new(0.2, 0.3, 3.0), -Vec3::Z).unwrap();
    let source_rays = [
        (ray, 10.0),
        (ray, 0.5),
        (ray, -1.0),
        (ray, f32::NAN),
        (Ray::new(Vec3::new(4.0, 4.0, 3.0), -Vec3::Z).unwrap(), 10.0),
    ];
    let cpu = MeshQuery::new(&mesh);
    let projections = cpu.raycast_projections(&source_rays);
    let real_rich = cpu.raycast_max_batch(&source_rays);
    let query = device.prepare_mesh_query(&mesh).unwrap();
    let mut batch = query.prepare_first_hit_rays(&source_rays).unwrap();
    let minimal = pollster::block_on(
        batch
            .upload_cpu_projections_resident(&projections)
            .unwrap()
            .download(),
    )
    .unwrap();
    assert_eq!(actual_bits(&minimal), expected_bits(&projections));
    let rich = pollster::block_on(
        batch
            .upload_cpu_hits_resident(&real_rich)
            .unwrap()
            .download(),
    )
    .unwrap();
    let rich_expected: Vec<_> = real_rich
        .iter()
        .map(|hit| {
            hit.map(|hit| RayProjection {
                position: hit.position,
                distance: hit.distance,
            })
        })
        .collect();
    assert_eq!(actual_bits(&rich), expected_bits(&rich_expected));
    assert_eq!(actual_bits(&minimal), actual_bits(&rich));
}

#[test]
#[ignore = "manual real-GPU minimal projection transport validation"]
fn minimal_upload_live_device_error_precedes_input_validation_and_packing() {
    let device = real_device();
    let mesh = primitives::cube(2.0).unwrap();
    let query = device.prepare_mesh_query(&mesh).unwrap();
    let seed = [Some(RayProjection {
        position: Vec3::new(-0.0, 1.0, 2.0),
        distance: -0.0,
    })];
    let mut batch = query.prepare_first_hit_rays(&rays(1)).unwrap();
    pollster::block_on(batch.upload_cpu_projections_resident(&seed).unwrap().wait()).unwrap();
    let prior_scratch = scratch_bits(&batch);
    // Existing unit-test hook on a REAL live device: simulated recorded error,
    // not a claim of physical adapter-loss recovery or browser cancellation.
    device.inject_device_error_for_test("private minimal-upload injected device error");
    assert!(matches!(
        batch.upload_cpu_projections_resident(&[]),
        Err(GpuMeshAssetError::DeviceUnavailable(_))
    ));
    assert_eq!(scratch_bits(&batch), prior_scratch);
}
