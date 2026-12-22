//! Shared GPU-hull equality cases (included by `gpu_convex.rs` and `gpu_convex_webgpu_limits.rs`).
use crater::convex::{
    ConvexHull3dDimension, ConvexHull3dGeometry, ConvexHullError, ConvexHullOptions,
    DuplicatePointPolicy, InputPointDisposition, NonFinitePointPolicy, convex_hull_3d,
};
use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_convex::{GpuConvexHull, GpuConvexHullError, convex_hull_3d_gpu};
use crater::{Mesh, primitives};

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

fn shuffle<T>(values: &mut [T], rng: &mut Rng) {
    for index in (1..values.len()).rev() {
        values.swap(index, (rng.next() % (index as u64 + 1)) as usize);
    }
}

/// Asserts GPU == CPU for both entry points; returns whether the GPU served
/// the full hull.
fn assert_matches(
    hull: &GpuConvexHull,
    points: &[[f32; 3]],
    options: ConvexHullOptions,
    label: &str,
) -> bool {
    let cpu = convex_hull_3d(points, options);
    let gpu = pollster::block_on(hull.hull_3d(points, options));
    let used_gpu = hull.last_call_used_gpu();
    match (&cpu, gpu) {
        (Ok(cpu), Ok(gpu)) => assert!(gpu == *cpu, "{label}: hull differs"),
        (Err(cpu), Err(GpuConvexHullError::Hull(gpu))) => assert_eq!(&gpu, cpu, "{label}"),
        (cpu, gpu) => panic!("{label}: cpu {cpu:?} vs gpu {:?}", gpu.map(|_| ())),
    }
    let geometry = pollster::block_on(hull.hull_geometry_3d(points, options));
    match (&cpu, geometry) {
        (Ok(cpu), Ok(geometry)) => {
            assert!(geometry == cpu.geometry, "{label}: geometry differs")
        }
        (Err(cpu), Err(GpuConvexHullError::Hull(gpu))) => assert_eq!(&gpu, cpu, "{label}"),
        (cpu, gpu) => panic!("{label}: cpu {cpu:?} vs gpu geometry {:?}", gpu.map(|_| ())),
    }
    used_gpu
}

fn sphere_points(segments: u32, rings: u32) -> Vec<[f32; 3]> {
    primitives::deformed_sphere(1.0, segments, rings)
        .unwrap()
        .vertices()
        .to_vec()
}

pub fn volumetric_inputs() {
    let Some(device) = device() else { return };
    let hull = GpuConvexHull::new(&device).unwrap();
    let options = ConvexHullOptions::default();
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);

    // Deformed spheres: plain, rotated/anisotropic/offset, and offset far
    // from the origin (f32 collisions create exact duplicates).
    let sphere = sphere_points(320, 256);
    let (s, c) = 0.7f32.sin_cos();
    let tilted = sphere
        .iter()
        .map(|&[x, y, z]| {
            let (x, y) = (2.5 * x, 0.8 * y);
            let (x, y) = (c * x - s * y, s * x + c * y);
            let (y, z) = (c * y - s * z, s * y + c * z);
            [x + 10.0, y - 3.0, z + 0.5]
        })
        .collect::<Vec<_>>();
    let far = sphere
        .iter()
        .map(|&[x, y, z]| [x + 3000.0, y - 2000.0, z * 0.001 + 1.0])
        .collect::<Vec<_>>();
    // Thin and stretched boxes: extremes are scored in box-normalized
    // coordinates, so the GPU still finds a full-dimensional inner polytope.
    let thin = sphere
        .iter()
        .map(|&[x, y, z]| [x, y, z * 1.0e-5])
        .collect::<Vec<_>>();
    let stretched = sphere
        .iter()
        .map(|&[x, y, z]| [x * 1.0e3, y, z * 1.0e-3])
        .collect::<Vec<_>>();
    for (label, points) in [
        ("sphere", &sphere),
        ("tilted", &tilted),
        ("far", &far),
        ("thin", &thin),
        ("stretched", &stretched),
    ] {
        assert!(assert_matches(&hull, points, options, label), "{label}: GPU path");
    }

    // Resident asset positions.
    let mesh = primitives::deformed_sphere(1.0, 320, 256).unwrap();
    let asset = device.prepare_mesh(&mesh).unwrap();
    let cpu = convex_hull_3d(mesh.vertices(), options).unwrap();
    let gpu = pollster::block_on(hull.asset_hull_3d(&asset, options)).unwrap();
    assert!(hull.last_call_used_gpu());
    assert!(gpu == cpu, "asset hull differs");
    let geometry = pollster::block_on(hull.asset_hull_geometry_3d(&asset, options)).unwrap();
    assert!(geometry == cpu.geometry, "asset geometry differs");

    // Integer lattice cube: coplanar facets with collinear perimeter points,
    // interior points, shuffled, with duplicates and negative zeros.
    let mut lattice = Vec::new();
    for x in 0..42 {
        for y in 0..42 {
            for z in 0..42 {
                lattice.push([x as f32 - 20.0, y as f32 * 0.5, z as f32 * 0.25 - 5.0]);
            }
        }
    }
    let duplicates = (0..2000)
        .map(|_| lattice[(rng.next() % lattice.len() as u64) as usize])
        .collect::<Vec<_>>();
    lattice.extend(duplicates);
    lattice.push([-0.0, 0.0, -5.0]);
    lattice.push([0.0, -0.0, -5.0]);
    shuffle(&mut lattice, &mut rng);
    assert!(assert_matches(&hull, &lattice, options, "lattice"), "lattice: GPU path");
    let cpu = convex_hull_3d(&lattice, options).unwrap();
    assert!(
        cpu.input_disposition
            .iter()
            .any(|d| matches!(d, InputPointDisposition::DuplicateOf(_)))
    );

    // Box surface: facet normals on the axes (cell borders).
    let box_points = (0..120_000)
        .map(|_| {
            let u = (rng.next() % 512) as f32 / 64.0 - 4.0;
            let v = (rng.next() % 512) as f32 / 64.0 - 4.0;
            match rng.next() % 6 {
                0 => [4.0, u, v],
                1 => [-4.0, u, v],
                2 => [u, 4.0, v],
                3 => [u, -4.0, v],
                4 => [u, v, 4.0],
                _ => [u, v, -4.0],
            }
        })
        .collect::<Vec<_>>();
    assert!(assert_matches(&hull, &box_points, options, "box"), "box: GPU path");

    // Octahedron surface: every facet normal has |x| = |y| = |z|
    // (dominance ties), plus points along its edges.
    let octahedron = (0..120_000)
        .map(|_| {
            let a = (rng.next() % 256) as f32 / 256.0;
            let b = (rng.next() % 256) as f32 / 256.0 * (1.0 - a);
            let point = [a, b, 1.0 - a - b];
            let signs = rng.next();
            std::array::from_fn(|axis| {
                if signs & (1 << axis) != 0 {
                    -point[axis]
                } else {
                    point[axis]
                }
            })
        })
        .collect::<Vec<[f32; 3]>>();
    assert!(
        assert_matches(&hull, &octahedron, options, "octahedron"),
        "octahedron: GPU path"
    );

    // Uniform ball with duplicates, several scales.
    for scale in [1.0e-30_f32, 1.0e-3, 1.0, 1.0e6, 1.0e15] {
        let mut ball = Vec::new();
        while ball.len() < 150_000 {
            let p = [
                rng.unit() * 2.0 - 1.0,
                rng.unit() * 2.0 - 1.0,
                rng.unit() * 2.0 - 1.0,
            ];
            if p[0] * p[0] + p[1] * p[1] + p[2] * p[2] <= 1.0 {
                ball.push(p.map(|v| v * scale));
            }
        }
        for index in 0..500 {
            ball.push(ball[index * 7]);
        }
        let label = format!("ball {scale:e}");
        assert!(assert_matches(&hull, &ball, options, &label), "{label}: GPU path");
    }

    // Points nearly on a sphere: most points are hull vertices.
    let sphere_cloud = (0..100_000)
        .map(|_| loop {
            let p = [
                rng.unit() * 2.0 - 1.0,
                rng.unit() * 2.0 - 1.0,
                rng.unit() * 2.0 - 1.0,
            ];
            let length = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            if length > 0.1 && length <= 1.0 {
                break p.map(|v| v / length);
            }
        })
        .collect::<Vec<_>>();
    assert!(
        assert_matches(&hull, &sphere_cloud, options, "sphere cloud"),
        "sphere cloud: GPU path"
    );

    // Smaller input after larger ones reuses the scratch buffers.
    let small = sphere_points(272, 256);
    assert!(assert_matches(&hull, &small, options, "reuse"), "reuse: GPU path");

    // One-shot entry point.
    let cpu = convex_hull_3d(&sphere, options).unwrap();
    let gpu = pollster::block_on(convex_hull_3d_gpu(&sphere, options, &device)).unwrap();
    assert!(gpu == cpu);
}

pub fn degenerate_inputs_and_errors() {
    let Some(device) = device() else { return };
    let hull = GpuConvexHull::new(&device).unwrap();
    let options = ConvexHullOptions::default();
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let sphere = sphere_points(320, 256);

    // Below the GPU threshold.
    assert!(!assert_matches(&hull, &sphere_points(32, 16), options, "small"));

    // Exactly coplanar (tilted plane z = x), collinear, and single-point
    // inputs; f32-rounded tilted planes are thin solids instead.
    let planar = sphere
        .iter()
        .map(|&[x, y, _]| [x, y, x])
        .collect::<Vec<_>>();
    let rounded_plane = sphere
        .iter()
        .map(|&[x, y, _]| [x, y, 0.5 * x - 0.3 * y + 2.0])
        .collect::<Vec<_>>();
    assert_matches(&hull, &rounded_plane, options, "rounded plane");
    assert!(!assert_matches(&hull, &planar, options, "planar"));
    assert_eq!(
        convex_hull_3d(&planar, options).unwrap().dimension(),
        ConvexHull3dDimension::Planar
    );
    let collinear = (0..70_000)
        .map(|i| {
            let t = i as f32;
            [t, 2.0 * t, -t]
        })
        .collect::<Vec<_>>();
    assert!(!assert_matches(&hull, &collinear, options, "collinear"));
    let same = vec![[1.5_f32, -2.0, 3.0]; 70_000];
    assert!(!assert_matches(&hull, &same, options, "single point"));

    // A flat but volumetric slab: extreme points can be nearly coplanar.
    let slab = (0..100_000)
        .map(|_| [rng.unit(), rng.unit(), rng.unit() * 1.0e-6])
        .collect::<Vec<_>>();
    assert_matches(&hull, &slab, options, "slab");

    // Duplicate rejection, with the earliest duplicate reported.
    let mut duplicated = sphere.clone();
    duplicated.push(sphere[1234]);
    duplicated.push(sphere[17]);
    let reject = ConvexHullOptions {
        duplicates: DuplicatePointPolicy::Reject,
        ..options
    };
    assert!(matches!(
        convex_hull_3d(&duplicated, reject),
        Err(ConvexHullError::DuplicatePoint { .. })
    ));
    assert_matches(&hull, &duplicated, reject, "duplicate reject");
    assert_matches(&hull, &sphere, reject, "no duplicates reject");

    // Non-finite coordinates: rejected, or ignored.
    let mut non_finite = sphere.clone();
    non_finite[40_000] = [f32::NAN, 0.0, 0.0];
    non_finite[50_000] = [0.0, f32::INFINITY, 0.0];
    assert_matches(&hull, &non_finite, options, "non-finite reject");
    let ignore = ConvexHullOptions {
        non_finite: NonFinitePointPolicy::Ignore,
        ..options
    };
    assert_matches(&hull, &non_finite, ignore, "non-finite ignore");

    // Coordinates beyond the GPU range, and mixed magnitudes.
    let huge = sphere.iter().map(|p| p.map(|v| v * 1.0e30)).collect::<Vec<_>>();
    assert!(!assert_matches(&hull, &huge, options, "huge"));
    let mut mixed = sphere.iter().map(|p| p.map(|v| v * 1.0e17)).collect::<Vec<_>>();
    mixed.extend(sphere.iter().take(5000).map(|p| p.map(|v| v * 1.0e-20)));
    assert_matches(&hull, &mixed, options, "mixed");

    // Subnormal coordinates around an interior point.
    let mut subnormal = sphere.clone();
    for i in 0..1000 {
        subnormal.push([f32::from_bits(i + 1), -f32::from_bits(i * 3 + 1), 0.0]);
    }
    assert!(assert_matches(&hull, &subnormal, options, "subnormal"), "subnormal: GPU path");

    // The CPU's own result is a valid closed solid (sanity of the oracle).
    let cpu = convex_hull_3d(&sphere, options).unwrap();
    let ConvexHull3dGeometry::Solid(mesh) = &cpu.geometry else {
        panic!("expected a solid");
    };
    let mesh: &Mesh = mesh;
    assert!(mesh.topology_report().is_closed_manifold());
}

/// Calls overlapping on one `GpuConvexHull` (each holds its own scratch while
/// it runs) return the CPU's hulls.
pub fn overlapping_calls() {
    let Some(device) = device() else { return };
    let hull = GpuConvexHull::new(&device).unwrap();
    let options = ConvexHullOptions::default();
    let inputs = [sphere_points(320, 256), sphere_points(256, 300)];
    std::thread::scope(|scope| {
        for points in &inputs {
            let hull = &hull;
            scope.spawn(move || {
                let cpu = convex_hull_3d(points, options).unwrap();
                for _ in 0..4 {
                    let gpu = pollster::block_on(hull.hull_3d(points, options)).unwrap();
                    assert!(gpu == cpu, "overlapping hull differs");
                }
            });
        }
    });
}

/// The default classification kernel and the tiled one it replaced, at the
/// smallest, default and largest fine direction counts (face counts from a
/// few hundred to about 16,000), return the CPU's hulls.
pub fn kernel_variants_and_direction_counts() {
    let Some(device) = device() else { return };
    let options = ConvexHullOptions::default();
    let sphere = sphere_points(320, 256);
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut ball = (0..120_000)
        .map(|_| {
            let mut p = [0.0f32; 3];
            loop {
                for value in &mut p {
                    *value = 2.0 * rng.unit() - 1.0;
                }
                if p.iter().map(|v| v * v).sum::<f32>() <= 1.0 {
                    break p;
                }
            }
        })
        .collect::<Vec<_>>();
    shuffle(&mut ball, &mut rng);
    for directions in [256, 2048, 8192] {
        let hull = GpuConvexHull::with_tile_classify(&device, directions).unwrap();
        for variant in [0, 1] {
            hull.set_classify_variant(variant);
            for (label, points) in [("sphere", &sphere), ("ball", &ball)] {
                let label = format!("{label}, {directions} directions, kernel {variant}");
                assert!(assert_matches(&hull, points, options, &label), "{label}: GPU path");
            }
        }
    }
}
