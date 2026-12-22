//! Shared cases: every GPU Minkowski result must equal the CPU result
//! exactly (hull, ranks, dispositions, facets, provenance, counts) or return
//! the CPU's error.
use crater::gpu_asset::GpuMeshDevice;
use crater::gpu_minkowski::{GpuConvexMinkowski, GpuMinkowskiOperand};
use crater::minkowski::{
    ConvexMinkowskiLimits, ConvexMinkowskiOperation, ConvexMinkowskiOptions, MinkowskiOperand,
    PreparedMinkowskiOperand, convex_minkowski_points, convex_minkowski_prepared,
};

const OPERATIONS: [ConvexMinkowskiOperation; 2] = [
    ConvexMinkowskiOperation::Sum,
    ConvexMinkowskiOperation::Difference,
];

fn device() -> GpuMeshDevice {
    pollster::block_on(GpuMeshDevice::request()).expect("GPU device")
}

fn next(state: &mut u64) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    ((*state >> 40) as f32) / (1u64 << 24) as f32
}

/// A bumpy UV sphere (the deformed-sphere fixture's shape).
fn bumpy_sphere(radius: f32, segments: u32, rings: u32, center: [f32; 3]) -> Vec<[f32; 3]> {
    let mut points = vec![
        [center[0], center[1] + radius, center[2]],
        [center[0], center[1] - radius, center[2]],
    ];
    for ring in 1..rings {
        let polar = std::f32::consts::PI * ring as f32 / rings as f32;
        for segment in 0..segments {
            let azimuth = std::f32::consts::TAU * segment as f32 / segments as f32;
            let d = [
                polar.sin() * azimuth.cos(),
                polar.cos(),
                polar.sin() * azimuth.sin(),
            ];
            let wave =
                1.0 + 0.08 * (d[0] * 9.0).sin() * (d[1] * 7.0).cos() + 0.04 * (d[2] * 13.0).sin();
            points.push([0, 1, 2].map(|axis| center[axis] + d[axis] * wave * radius));
        }
    }
    points
}

fn lattice(n: usize, step: f32, offset: [f32; 3]) -> Vec<[f32; 3]> {
    let mut points = Vec::new();
    for x in 0..n {
        for y in 0..n {
            for z in 0..n {
                points.push([
                    offset[0] + x as f32 * step,
                    offset[1] + y as f32 * step,
                    offset[2] + z as f32 * step,
                ]);
            }
        }
    }
    points
}

fn random_ball(state: &mut u64, count: usize, radius: f32, center: [f32; 3]) -> Vec<[f32; 3]> {
    (0..count)
        .map(|_| {
            [0, 1, 2].map(|axis| center[axis] + (next(state) * 2.0 - 1.0) * radius)
        })
        .collect()
}

fn options() -> ConvexMinkowskiOptions {
    ConvexMinkowskiOptions::default()
}

pub fn opt_in_report() {
    let device = device();
    let solver = GpuConvexMinkowski::new(&device).unwrap();
    let builder = solver.resident_hull_builder().unwrap();
    let mut points = bumpy_sphere(1., 20, 10, [0.; 3]);
    points.extend_from_within(0..8);
    let tool = [[0., 0.1, 0.], [0., 0., 0.12], [-0.09, 0., 0.], [0., 0.1, 0.]];
    let options = options();
    let left = PreparedMinkowskiOperand::from_points(&points, MinkowskiOperand::Left, options.limits).unwrap();
    let right = PreparedMinkowskiOperand::from_points(&tool, MinkowskiOperand::Right, options.limits).unwrap();
    let a = pollster::block_on(solver.prepare_operand(&left)).unwrap();
    let b = pollster::block_on(solver.prepare_operand(&right)).unwrap();
    for op in OPERATIONS {
        let expected = convex_minkowski_prepared(&left, &right, op, options).unwrap();
        let actual = pollster::block_on(builder.prepared(&a, &b, op, options)).unwrap();
        assert_eq!(actual, expected);
        assert!(actual.vertex_provenance.iter().any(|v| v.source_pairs.len() > 1));
        let mut limited = options;
        limited.limits.maximum_output_provenance_pairs = 1;
        let error = convex_minkowski_prepared(&left, &right, op, limited).unwrap_err();
        assert!(matches!(
            pollster::block_on(builder.prepared(&a, &b, op, limited)),
            Err(crater::gpu_minkowski::GpuConvexMinkowskiError::Minkowski(actual)) if error == actual
        ));
    }
}

/// Checks the prepared, point, and geometry entry points against the CPU and
/// returns whether the GPU path served the prepared call.
fn check(
    minkowski: &GpuConvexMinkowski,
    left: &[[f32; 3]],
    right: &[[f32; 3]],
    options: ConvexMinkowskiOptions,
    label: &str,
) -> bool {
    let mut used = true;
    for operation in OPERATIONS {
        let expected = convex_minkowski_points(left, right, operation, options);
        let actual = pollster::block_on(minkowski.minkowski_points(left, right, operation, options));
        match (&expected, &actual) {
            (Ok(expected), Ok(actual)) => {
                assert!(expected == actual, "{label} {operation:?}: points result differs");
            }
            (Err(expected), Err(crater::gpu_minkowski::GpuConvexMinkowskiError::Minkowski(actual))) => {
                assert_eq!(expected, actual, "{label} {operation:?}: error differs");
            }
            _ => panic!(
                "{label} {operation:?}: {:?} vs {:?}",
                expected.as_ref().err(),
                actual.as_ref().err()
            ),
        }
        let (Ok(left_prepared), Ok(right_prepared)) = (
            PreparedMinkowskiOperand::from_points(left, MinkowskiOperand::Left, options.limits),
            PreparedMinkowskiOperand::from_points(right, MinkowskiOperand::Right, options.limits),
        ) else {
            continue;
        };
        let gpu_left: GpuMinkowskiOperand =
            pollster::block_on(minkowski.prepare_operand(&left_prepared)).unwrap();
        let gpu_right = pollster::block_on(minkowski.prepare_operand(&right_prepared)).unwrap();
        let prepared = pollster::block_on(minkowski.minkowski_prepared(
            &gpu_left, &gpu_right, operation, options,
        ));
        used &= minkowski.last_call_used_gpu();
        let cpu = convex_minkowski_prepared(&left_prepared, &right_prepared, operation, options);
        match (&cpu, &prepared) {
            (Ok(cpu), Ok(prepared)) => {
                assert!(cpu == prepared, "{label} {operation:?}: prepared result differs");
                let geometry = pollster::block_on(minkowski.minkowski_geometry_resident(
                    &gpu_left, &gpu_right, operation, options,
                ))
                .unwrap();
                assert!(
                    geometry.geometry == cpu.candidate_hull.geometry,
                    "{label} {operation:?}: geometry differs"
                );
                if let Some(resident) = &geometry.resident {
                    let mesh = pollster::block_on(resident.download()).unwrap();
                    assert_eq!(Some(&mesh), cpu.candidate_hull.mesh());
                }
            }
            (Err(cpu), Err(crater::gpu_minkowski::GpuConvexMinkowskiError::Minkowski(gpu))) => {
                assert_eq!(cpu, gpu, "{label} {operation:?}: prepared error differs");
            }
            _ => panic!(
                "{label} {operation:?}: {:?} vs {:?}",
                cpu.as_ref().err(),
                prepared.as_ref().err()
            ),
        }
    }
    used
}

pub fn volumetric_inputs() {
    let device = device();
    let minkowski = GpuConvexMinkowski::new(&device).unwrap();
    let mut state = 0x2545_f491_4f6c_dd1d_u64;

    // Smooth bumpy body plus a small ball: the benchmark shape.
    let sphere = bumpy_sphere(1.0, 96, 48, [0.25, -0.5, 0.125]);
    let ball = bumpy_sphere(0.05, 8, 5, [0.0; 3]);
    assert!(check(&minkowski, &sphere, &ball, options(), "sphere+ball"));

    // A finer body: enough survivors for the per-cell survivor hull.
    let fine_sphere = bumpy_sphere(1.0, 256, 128, [0.0, 0.25, -0.5]);
    assert!(check(&minkowski, &fine_sphere, &ball, options(), "fine sphere+ball"));

    // Random clouds with many interior points.
    let cloud = random_ball(&mut state, 3000, 2.0, [1.0, 2.0, 3.0]);
    let small = random_ball(&mut state, 40, 0.3, [-0.5, 0.0, 0.25]);
    assert!(check(&minkowski, &cloud, &small, options(), "clouds"));

    // Lattices: exact candidate collisions, coplanar facets, collinear
    // edges and many provenance pairs per vertex.
    let big = lattice(22, 0.5, [-3.0, -2.0, 1.0]);
    let tool = lattice(4, 0.25, [0.0; 3]);
    assert!(check(&minkowski, &big, &tool, options(), "lattices"));

    // Duplicate stored points and signed zeros in both operands.
    let mut duplicated = sphere.clone();
    duplicated.extend_from_within(100..400);
    duplicated.push([-0.0, 0.0, -0.0]);
    duplicated.push([0.0, 0.0, 0.0]);
    let mut tool = ball.clone();
    tool.extend_from_within(0..10);
    tool.push([0.0, -0.0, 0.0]);
    assert!(check(&minkowski, &duplicated, &tool, options(), "duplicates"));

    // Rounding collisions: large coordinates plus tiny offsets.
    let far = random_ball(&mut state, 2500, 1.0, [3.0e6, -2.0e6, 1.0e6]);
    let tiny = random_ball(&mut state, 40, 0.06, [0.0; 3]);
    assert!(check(&minkowski, &far, &tiny, options(), "rounding"));

    // A box surface plus a box: normals on every cell border.
    let mut surface = Vec::new();
    for _ in 0..4000 {
        let u = (next(&mut state) * 64.0).floor() / 8.0 - 4.0;
        let v = (next(&mut state) * 64.0).floor() / 8.0 - 4.0;
        surface.push(match (next(&mut state) * 6.0) as u32 {
            0 => [4.0, u, v],
            1 => [-4.0, u, v],
            2 => [u, 4.0, v],
            3 => [u, -4.0, v],
            4 => [u, v, 4.0],
            _ => [u, v, -4.0],
        });
    }
    let corners = lattice(2, 0.5, [-0.25; 3]);
    let mut box_tool = corners.clone();
    box_tool.extend(random_ball(&mut state, 30, 0.25, [0.0; 3]));
    assert!(check(&minkowski, &surface, &box_tool, options(), "box surface"));

    // Thin operands (a flat sheet plus a ball).
    let sheet = random_ball(&mut state, 3000, 1.0, [0.0; 3])
        .into_iter()
        .map(|p| [p[0], p[1], p[2] * 1.0e-3])
        .collect::<Vec<_>>();
    check(&minkowski, &sheet, &small, options(), "thin");
}

pub fn degenerate_inputs_and_errors() {
    let device = device();
    let minkowski = GpuConvexMinkowski::new(&device).unwrap();
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;

    // Planar sum: both operands in z = 0 (no volumetric inner polytope).
    let plane = random_ball(&mut state, 600, 1.0, [0.0; 3])
        .into_iter()
        .map(|p| [p[0], p[1], 0.0])
        .collect::<Vec<_>>();
    let plane_tool = random_ball(&mut state, 200, 0.1, [0.0; 3])
        .into_iter()
        .map(|p| [p[0], p[1], 0.0])
        .collect::<Vec<_>>();
    check(&minkowski, &plane, &plane_tool, options(), "planar");

    // Collinear operands: a segment sum.
    let line = (0..700).map(|i| [i as f32 * 0.5, 0.0, 0.0]).collect::<Vec<_>>();
    let line_tool = (0..100).map(|i| [i as f32 * 0.25, 0.0, 0.0]).collect::<Vec<_>>();
    check(&minkowski, &line, &line_tool, options(), "segment");

    // Out-of-range coordinates run the CPU path (and its overflow error).
    let mut huge = bumpy_sphere(1.0, 64, 32, [0.0; 3]);
    huge[5] = [3.0e38, 0.0, 0.0];
    let ball = bumpy_sphere(0.05, 8, 5, [0.0; 3]);
    let mut overflow = ball.clone();
    overflow[3] = [3.0e38, 0.0, 0.0];
    assert!(!check(&minkowski, &huge, &overflow, options(), "overflow"));
    let mut subnormal_scale = bumpy_sphere(1.0e-30, 64, 32, [0.0; 3]);
    subnormal_scale.push([1.0e-39, 0.0, 0.0]);
    check(&minkowski, &subnormal_scale, &ball, options(), "tiny");

    // Resource limits: the same errors from the GPU path.
    let sphere = bumpy_sphere(1.0, 96, 48, [0.0; 3]);
    let tool = bumpy_sphere(0.05, 8, 5, [0.0; 3]);
    let pairs = sphere.len() * tool.len();
    for limits in [
        ConvexMinkowskiLimits {
            maximum_unique_candidates: pairs / 2,
            ..Default::default()
        },
        ConvexMinkowskiLimits {
            maximum_output_provenance_pairs: 50,
            ..Default::default()
        },
        ConvexMinkowskiLimits {
            maximum_candidate_pairs: pairs - 1,
            ..Default::default()
        },
        ConvexMinkowskiLimits {
            maximum_points_per_operand: 100,
            ..Default::default()
        },
    ] {
        check(&minkowski, &sphere, &tool, ConvexMinkowskiOptions { limits }, "limits");
    }
    // The unique limit exactly at the distinct count still succeeds.
    let expected = convex_minkowski_points(
        &sphere,
        &tool,
        ConvexMinkowskiOperation::Sum,
        options(),
    )
    .unwrap();
    let limits = ConvexMinkowskiLimits {
        maximum_unique_candidates: expected.unique_candidate_count,
        ..Default::default()
    };
    assert!(check(&minkowski, &sphere, &tool, ConvexMinkowskiOptions { limits }, "limit edge"));
}

pub fn overlapping_calls() {
    let device = device();
    let minkowski = GpuConvexMinkowski::new(&device).unwrap();
    let sphere = bumpy_sphere(1.0, 96, 48, [0.0; 3]);
    let tool = bumpy_sphere(0.05, 8, 5, [0.0; 3]);
    let options = options();
    let expected =
        convex_minkowski_points(&sphere, &tool, ConvexMinkowskiOperation::Sum, options).unwrap();
    let results = pollster::block_on(async {
        let first = minkowski.minkowski_points(&sphere, &tool, ConvexMinkowskiOperation::Sum, options);
        let second =
            minkowski.minkowski_points(&sphere, &tool, ConvexMinkowskiOperation::Sum, options);
        futures_join(first, second).await
    });
    assert!(results.0.unwrap() == expected);
    assert!(results.1.unwrap() == expected);

    // Grouped calls: mixed operand pairs and operations, a CPU-path member
    // (too few pairs), results in member order, each equal to the CPU's.
    let blob = bumpy_sphere(0.7, 64, 40, [0.2, -0.1, 0.3]);
    let small = bumpy_sphere(0.3, 6, 4, [0.0; 3]);
    let prepare = |points: &[[f32; 3]], operand| {
        pollster::block_on(minkowski.prepare_points(points, operand, options)).unwrap()
    };
    let (sphere_left, blob_left, small_left) = (
        prepare(&sphere, MinkowskiOperand::Left),
        prepare(&blob, MinkowskiOperand::Left),
        prepare(&small, MinkowskiOperand::Left),
    );
    let (tool_right, small_right) = (
        prepare(&tool, MinkowskiOperand::Right),
        prepare(&small, MinkowskiOperand::Right),
    );
    let members = [
        (&sphere_left, &tool_right, ConvexMinkowskiOperation::Sum),
        (&blob_left, &tool_right, ConvexMinkowskiOperation::Difference),
        (&small_left, &small_right, ConvexMinkowskiOperation::Sum),
        (&sphere_left, &tool_right, ConvexMinkowskiOperation::Difference),
        (&blob_left, &tool_right, ConvexMinkowskiOperation::Sum),
    ];
    let grouped = pollster::block_on(minkowski.minkowski_prepared_group(&members, options));
    assert_eq!(grouped.len(), members.len());
    for (&(left, right, operation), result) in members.iter().zip(grouped) {
        let expected =
            convex_minkowski_prepared(left.prepared(), right.prepared(), operation, options)
                .unwrap();
        assert!(result.unwrap() == expected, "grouped member differs");
    }
}

/// Polls two futures to completion on one thread.
async fn futures_join<A: std::future::Future, B: std::future::Future>(
    a: A,
    b: B,
) -> (A::Output, B::Output) {
    let mut a = Box::pin(a);
    let mut b = Box::pin(b);
    let mut a_out = None;
    let mut b_out = None;
    std::future::poll_fn(|cx| {
        if a_out.is_none()
            && let std::task::Poll::Ready(value) = a.as_mut().poll(cx)
        {
            a_out = Some(value);
        }
        if b_out.is_none()
            && let std::task::Poll::Ready(value) = b.as_mut().poll(cx)
        {
            b_out = Some(value);
        }
        if a_out.is_some() && b_out.is_some() {
            std::task::Poll::Ready(())
        } else {
            std::task::Poll::Pending
        }
    })
    .await;
    (a_out.unwrap(), b_out.unwrap())
}
