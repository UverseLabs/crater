//! The ICP warm start (`WARM_START` closest-point pipelines) must reproduce
//! the unseeded kernels' runs bit for bit, on the split (meshes below 2^17
//! triangles) and the cooperative branch, for every ICP kind.
use super::*;

/// `run` on a registration prepared cold (unseeded kernels) and warm.
fn cold_and_warm<T>(prepare: impl Fn() -> T, run: impl Fn(&mut T) -> String) -> (String, String) {
    COLD_CLOSEST.with(|cold| cold.set(true));
    let mut cold = prepare();
    COLD_CLOSEST.with(|cold| cold.set(false));
    let mut warm = prepare();
    // Twice each: the second run starts from the first run's projections.
    let cold_runs = (run(&mut cold), run(&mut cold));
    let warm_runs = (run(&mut warm), run(&mut warm));
    assert_eq!(cold_runs.0, cold_runs.1);
    assert_eq!(warm_runs.0, warm_runs.1);
    (cold_runs.0, warm_runs.0)
}

#[test]
fn warm_closest_points_match_cold_runs() {
    let Ok(device) = pollster::block_on(GpuMeshDevice::request()) else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    // 2 976 triangles (split kernel) and 162 816 (cooperative kernel).
    for (segments, rings) in [(48, 32), (512, 160)] {
        let target = crate::primitives::deformed_sphere(1.0, segments, rings).unwrap();
        assert_eq!(
            target.triangles().len() >= 1 << 17,
            segments == 512,
            "branch coverage"
        );
        let moved = Mat4::from_scale_rotation_translation(
            Vec3::splat(1.06),
            Quat::from_axis_angle(Vec3::new(0.3, 1.0, 0.2).normalize(), 6f32.to_radians()),
            Vec3::new(0.04, -0.03, 0.02),
        );
        let rigid_move = Mat4::from_rotation_translation(
            Quat::from_axis_angle(Vec3::new(0.3, 1.0, 0.2).normalize(), 6f32.to_radians()),
            Vec3::new(0.04, -0.03, 0.02),
        );
        let scaled: Vec<Vec3> = target
            .vertices()
            .iter()
            .map(|&p| moved.transform_point3(Vec3::from(p)))
            .collect();
        let rigid: Vec<Vec3> = target
            .vertices()
            .iter()
            .map(|&p| rigid_move.transform_point3(Vec3::from(p)))
            .collect();
        let query = device.prepare_mesh_query(&target).unwrap();
        let normals = target.attributes().normals.as_deref();
        let label = format!("{segments}x{rings}");

        let (cold, warm) = cold_and_warm(
            || {
                let options = SimilarityIcpOptions {
                    maximum_samples: Some(4096),
                    ..Default::default()
                };
                query.prepare_similarity_icp(&scaled, options).unwrap()
            },
            |icp| format!("{:?}", pollster::block_on(icp.run()).unwrap()),
        );
        assert_eq!(cold, warm, "similarity {label}");

        let (cold, warm) = cold_and_warm(
            || {
                let options = RigidIcpOptions {
                    maximum_samples: Some(4096),
                    ..Default::default()
                };
                query.prepare_rigid_icp(&rigid, options).unwrap()
            },
            |icp| format!("{:?}", pollster::block_on(icp.run()).unwrap()),
        );
        assert_eq!(cold, warm, "rigid {label}");

        let (cold, warm) = cold_and_warm(
            || {
                let options = PointToPlaneIcpOptions::default();
                query
                    .prepare_point_to_plane_icp(normals, &rigid, options)
                    .unwrap()
            },
            |icp| format!("{:?}", pollster::block_on(icp.run()).unwrap()),
        );
        assert_eq!(cold, warm, "point-to-plane {label}");
    }
}
