//! The cooperative closest-point kernels re-run an overflowed query exactly
//! in the same workgroup, and the fused even-odd kernel recounts an
//! overflowed parity ray serially. Real searches overflow rarely, so this
//! test binary forces both paths (`CRATER_FORCE_QUERY_FALLBACK=1`,
//! read when the device compiles its query shader) and compares single
//! cooperative batches with groups, which take the eight-lane kernel and the
//! separate parity pass on meshes below 2^17 triangles. It is its own test
//! binary because the variable applies to every device of the process.
use crater::gpu_asset::GpuMeshDevice;
use crater::{FillRule, GpuPreparedClosestPointBatch, MeshQuery, Vec3, primitives};

#[test]
fn forced_cooperative_fallbacks_match_split_kernels_and_cpu() {
    // SAFETY: set before any device exists; this binary has one test.
    unsafe { std::env::set_var("CRATER_FORCE_QUERY_FALLBACK", "1") };
    let Ok(device) = pollster::block_on(GpuMeshDevice::request()) else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = primitives::deformed_sphere(1.0, 96, 64).unwrap();
    assert!(mesh.triangle_count() < 1 << 17);
    let mut seed = 0x2545_f491u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    };
    let mut points = vec![Vec3::ZERO, Vec3::new(0.0, 0.0, 0.5)];
    points.extend((0..1500).map(|_| Vec3::new(next(), next(), next()) * 2.5));
    let query = device.prepare_mesh_query(&mesh).unwrap();
    let cpu = MeshQuery::new(&mesh);
    let expected = cpu.closest_projections(&points);

    let batches = [
        query.prepare_closest_points(&points).unwrap(),
        query.prepare_signed_distances(&points, FillRule::EvenOdd).unwrap(),
        query.prepare_signed_distances(&points, FillRule::OrientedSheet).unwrap(),
        query.prepare_closest_points_with_triangles(&points).unwrap(),
    ];
    let mut twins = [
        query.prepare_closest_points(&points).unwrap(),
        query.prepare_signed_distances(&points, FillRule::EvenOdd).unwrap(),
        query.prepare_signed_distances(&points, FillRule::OrientedSheet).unwrap(),
        query.prepare_closest_points_with_triangles(&points).unwrap(),
    ];
    for (kind, (mut single, twin)) in batches.into_iter().zip(twins.iter_mut()).enumerate() {
        let cooperative =
            pollster::block_on(single.project_resident().unwrap().download()).unwrap();
        let mut group = GpuPreparedClosestPointBatch::project_resident_group([twin]).unwrap();
        pollster::block_on(group.wait_retain()).unwrap();
        let split = pollster::block_on(group.download_all()).unwrap().remove(0);
        assert_eq!(cooperative, split, "batch kind {kind}");
        for (index, (cpu, gpu)) in expected.iter().zip(&cooperative).enumerate() {
            let error = (cpu.distance_squared - gpu.distance_squared.abs()).abs();
            assert!(error <= 2.0e-5, "kind {kind} query {index}: CPU={cpu:?}, GPU={gpu:?}");
        }
        if kind == 1 {
            // Even-odd signs: negative exactly for the CPU's inside points.
            for (index, (point, gpu)) in points.iter().zip(&cooperative).enumerate() {
                if gpu.distance_squared == 0.0 {
                    continue;
                }
                assert_eq!(
                    gpu.distance_squared < 0.0,
                    cpu.contains(*point, FillRule::EvenOdd),
                    "query {index} at {point:?}"
                );
            }
        }
    }
}
