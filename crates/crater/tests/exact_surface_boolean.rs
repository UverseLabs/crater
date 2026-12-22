//! Adversarial inputs for the exact surface Boolean: coplanar faces, shared
//! faces, edges and vertices, identical operands, slivers, extreme scales and
//! offsets. Every result must be closed, consistently oriented, free of
//! degenerate facets where the construction is exactly representable, and
//! have the analytic volume.

use crater::primitives::{cube, deformed_sphere, uv_sphere};
use crater::{
    Backend, BooleanOperation, BooleanRequest, BooleanResult, Engine, Mat4, Mesh, MeshInstance,
    Quat, Vec3,
};

const OPERATIONS: [BooleanOperation; 3] = [
    BooleanOperation::Union,
    BooleanOperation::Intersection,
    BooleanOperation::Difference,
];

fn run(a: MeshInstance<'_>, b: MeshInstance<'_>, operation: BooleanOperation) -> BooleanResult {
    Engine::default()
        .boolean_instances(
            a,
            b,
            BooleanRequest {
                operation,
                backend: Backend::Cpu,
                ..BooleanRequest::default()
            },
        )
        .unwrap_or_else(|error| panic!("{operation:?}: {error}"))
}

/// Full audit of the output mesh. The engine's own output report (which a
/// certified plan fills without auditing) must agree with it on every edge
/// defect, so the self-check cannot hide a non-manifold edge.
fn audited(result: &BooleanResult, context: &str) -> crater::TopologyReport {
    let audit = result.mesh.topology_report();
    let report = &result.diagnostics.output;
    assert_eq!(
        (
            report.boundary_edges,
            report.non_manifold_edges,
            report.orientation_conflicts
        ),
        (
            audit.boundary_edges,
            audit.non_manifold_edges,
            audit.orientation_conflicts
        ),
        "{context}: output report {report:#?} differs from the audit {audit:#?}"
    );
    audit
}

/// Closed and consistently oriented. Non-manifold edges are allowed (exact
/// touching contact makes them part of the regularized result) but must be
/// reported.
fn assert_closed(result: &BooleanResult, context: &str) {
    if result.mesh.triangle_count() == 0 {
        return;
    }
    let audit = audited(result, context);
    assert_eq!(audit.boundary_edges, 0, "{context}: {audit:#?}");
    assert_eq!(audit.orientation_conflicts, 0, "{context}: {audit:#?}");
}

/// Closed, consistently oriented and edge-manifold.
fn assert_manifold(result: &BooleanResult, context: &str) {
    if result.mesh.triangle_count() == 0 {
        return;
    }
    let audit = audited(result, context);
    assert_eq!(
        (
            audit.boundary_edges,
            audit.non_manifold_edges,
            audit.orientation_conflicts
        ),
        (0, 0, 0),
        "{context}: {audit:#?}"
    );
}

fn volume(result: &BooleanResult) -> f64 {
    // Recomputed from the output geometry in f64, relative to one output
    // vertex (f32 differences are exact in f64), so offsets cost no digits.
    let vertices = result.mesh.vertices();
    let Some(origin) = vertices.first().map(|v| v.map(f64::from)) else {
        return 0.0;
    };
    result
        .mesh
        .triangles()
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| {
                let v = vertices[i as usize].map(f64::from);
                [v[0] - origin[0], v[1] - origin[1], v[2] - origin[2]]
            });
            (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                + a[2] * (b[0] * c[1] - b[1] * c[0]))
                / 6.0
        })
        .sum()
}

fn assert_volume(result: &BooleanResult, expected: f64, relative: f64, context: &str) {
    let actual = volume(result);
    let scale = expected.abs().max(f64::MIN_POSITIVE);
    assert!(
        (actual - expected).abs() <= relative * scale.max(1e-300),
        "{context}: volume {actual:e}, expected {expected:e}"
    );
}

/// Axis-aligned box `[min, min + size]`.
fn boxed(size: f32, min: Vec3) -> (Mesh, Mat4) {
    let mesh = cube(1.0).unwrap();
    // `cube(1.0)` spans [-0.5, 0.5]^3.
    let transform = Mat4::from_scale_rotation_translation(
        Vec3::splat(size),
        Quat::IDENTITY,
        min + Vec3::splat(0.5 * size),
    );
    (mesh, transform)
}

/// Union, intersection and difference volumes of two transformed boxes,
/// from their actual (rounded) world vertices.
fn box_pair_volumes(a: (&Mesh, Mat4), b: (&Mesh, Mat4)) -> [f64; 3] {
    let bounds = |(mesh, transform): (&Mesh, Mat4)| {
        let mut low = [f64::INFINITY; 3];
        let mut high = [f64::NEG_INFINITY; 3];
        for vertex in mesh.vertices() {
            let world = transform.transform_point3(Vec3::from_array(*vertex));
            for axis in 0..3 {
                low[axis] = low[axis].min(f64::from(world[axis]));
                high[axis] = high[axis].max(f64::from(world[axis]));
            }
        }
        (low, high)
    };
    let (a_low, a_high) = bounds(a);
    let (b_low, b_high) = bounds(b);
    let size = |low: [f64; 3], high: [f64; 3]| (0..3).map(|i| high[i] - low[i]).product::<f64>();
    let overlap: f64 = (0..3)
        .map(|i| (a_high[i].min(b_high[i]) - a_low[i].max(b_low[i])).max(0.0))
        .product();
    let (va, vb) = (size(a_low, a_high), size(b_low, b_high));
    [va + vb - overlap, overlap, va - overlap]
}

#[test]
fn coplanar_and_touching_boxes_have_exact_volume_and_closed_topology() {
    let cases = [
        (Vec3::new(0.5, 0.0, 0.0), true),  // four coplanar face pairs
        (Vec3::new(0.5, 0.25, 0.0), true), // two coplanar face pairs
        (Vec3::new(0.5, 0.25, 0.125), true),
        (Vec3::new(1.0, 0.0, 0.0), true),  // shared face
        (Vec3::new(1.0, 0.5, 0.0), true),  // partially shared face
        (Vec3::new(1.0, 1.0, 0.0), false), // shared edge (non-manifold union)
        (Vec3::new(1.0, 1.0, 1.0), false), // shared vertex
        (Vec3::ZERO, true),                // identical
    ];
    for (offset, manifold) in cases {
        let (a, ta) = boxed(1.0, Vec3::ZERO);
        let (b, tb) = boxed(1.0, offset);
        let expected = box_pair_volumes((&a, ta), (&b, tb));
        for (operation, expected) in OPERATIONS.into_iter().zip(expected) {
            let context = format!("offset {offset:?} {operation:?}");
            let result = run(
                MeshInstance::with_transform(&a, ta),
                MeshInstance::with_transform(&b, tb),
                operation,
            );
            if manifold {
                assert_manifold(&result, &context);
            } else {
                assert_closed(&result, &context);
            }
            assert_eq!(
                result.diagnostics.output.degenerate_triangles, 0,
                "{context}"
            );
            assert_volume(&result, expected, 1e-12, &context);
        }
    }
}

#[test]
fn extreme_scales_and_offsets_are_exact() {
    for (scale, origin) in [
        (1.0e-20_f32, Vec3::ZERO),
        (1.0e20, Vec3::ZERO),
        (1.0, Vec3::splat(1.0e6)),
        (0.25, Vec3::new(-3.0e4, 7.0e4, 1.0e5)),
        (1.0e-3, Vec3::splat(1.0e3)),
    ] {
        let offset = Vec3::new(0.5, 0.25, 0.125);
        let (a, ta) = boxed(scale, origin);
        let (b, tb) = boxed(scale, origin + offset * scale);
        let expected = box_pair_volumes((&a, ta), (&b, tb));
        for (operation, expected) in OPERATIONS.into_iter().zip(expected) {
            let context = format!("scale {scale:e} origin {origin:?} {operation:?}");
            let result = run(
                MeshInstance::with_transform(&a, ta),
                MeshInstance::with_transform(&b, tb),
                operation,
            );
            assert_manifold(&result, &context);
            assert_volume(&result, expected, 1e-12, &context);
        }
    }
}

#[test]
fn slivers_and_near_coplanar_rotations_stay_closed_and_consistent() {
    let a = cube(1.0).unwrap();
    for angle in [1.0e-7_f32, 1.0e-5, 1.0e-3, 0.3] {
        for axis in [
            Vec3::Z,
            Vec3::new(1.0, 1.0, 0.0).normalize(),
            Vec3::ONE.normalize(),
        ] {
            let transform = Mat4::from_rotation_translation(
                Quat::from_axis_angle(axis, angle),
                Vec3::new(0.25, 0.0, 0.0),
            );
            let b = MeshInstance::with_transform(&a, transform);
            let results = OPERATIONS.map(|operation| run(MeshInstance::new(&a), b, operation));
            let context = format!("angle {angle:e} axis {axis:?}");
            for (operation, result) in OPERATIONS.iter().zip(&results) {
                assert_closed(result, &format!("{context} {operation:?}"));
            }
            let [union, intersection, difference] = results.each_ref().map(volume);
            // Inclusion-exclusion with |A| = |B| = 1.
            assert!(
                (union + intersection - 2.0).abs() < 1e-6,
                "{context}: {union} {intersection}"
            );
            assert!((difference + intersection - 1.0).abs() < 1e-6, "{context}");
        }
    }
}

#[test]
fn curved_operands_with_shared_vertices_stay_closed() {
    // The same sphere, and the sphere against itself rotated about its pole
    // axis by one segment (every vertex coincides with a vertex of the other).
    let sphere = uv_sphere(1.0, 24, 12).unwrap();
    let step = std::f32::consts::TAU / 24.0;
    for transform in [
        Mat4::IDENTITY,
        Mat4::from_rotation_y(step),
        Mat4::from_rotation_y(0.5 * step),
    ] {
        for operation in OPERATIONS {
            let context = format!("{transform:?} {operation:?}");
            let result = run(
                MeshInstance::new(&sphere),
                MeshInstance::with_transform(&sphere, transform),
                operation,
            );
            assert_closed(&result, &context);
        }
    }
}

struct Lcg(u64);

impl Lcg {
    /// Uniform in [-1, 1).
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn mesh_volume(mesh: &Mesh) -> f64 {
    mesh.topology_report().signed_volume
}

/// Facets with zero area after rounding: the exact construction has none,
/// but rounding each constructed vertex once to f32 can put two distinct
/// exact points within an ulp of each other on a line through a third
/// (design note, section 2, item 3). Such a facet must therefore have an
/// edge of at most a few ulps; any other collinear facet is a construction
/// error. Returns the number of rounding collapses.
fn rounding_collapsed_facets(result: &BooleanResult, context: &str) -> usize {
    let vertices = result.mesh.vertices();
    let mut collapsed = 0;
    for triangle in result.mesh.triangles() {
        let [a, b, c] = triangle.map(|index| vertices[index as usize].map(f64::from));
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        if n.iter().any(|&value| value != 0.0) {
            continue;
        }
        let magnitude = [a, b, c]
            .iter()
            .flatten()
            .fold(f64::MIN_POSITIVE, |m, &value| m.max(value.abs()));
        let ulp = magnitude * f64::from(f32::EPSILON);
        let length = |p: [f64; 3], q: [f64; 3]| {
            ((q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2) + (q[2] - p[2]).powi(2)).sqrt()
        };
        let shortest = length(a, b).min(length(b, c)).min(length(c, a));
        assert!(
            shortest <= 4.0 * ulp,
            "{context}: collinear facet that is not a rounding collapse {:?}",
            [a, b, c]
        );
        collapsed += 1;
    }
    collapsed
}

/// Moving-pose robustness (the website's animated preview runs one Boolean
/// per frame): random rigid poses of a cube or sphere tool against a body,
/// plus poses snapped to a coarse grid with quarter-turn rotations, which
/// produce coplanar faces, shared edges and vertices and collinear
/// intersections. No pose may error; every output is closed and
/// consistently oriented (edge-manifold for the generic poses), has no
/// collinear facet other than a rounding collapse (counted and printed), and
/// the three operations satisfy inclusion-exclusion.
#[test]
fn thousands_of_moving_poses_never_error_and_stay_valid() {
    let poses = if cfg!(debug_assertions) { 60 } else { 1_000 };
    let bodies = [
        ("sphere body", deformed_sphere(1.0, 24, 12).unwrap()),
        ("cube body", cube(1.6).unwrap()),
    ];
    let tools = [
        ("cube tool", cube(0.7).unwrap()),
        ("sphere tool", uv_sphere(0.5, 16, 8).unwrap()),
    ];
    let mut rng = Lcg(0x00c0_ffee_d00d);
    let mut collapsed = 0;
    let mut booleans = 0;
    for (body_label, body) in &bodies {
        let body_volume = mesh_volume(body);
        for (tool_label, tool) in &tools {
            for pose in 0..poses {
                let snapped = pose % 4 == 3;
                let transform = if snapped {
                    // Grid poses: translations in quarter units, quarter turns.
                    let step = |value: f32| (value * 4.0).round() * 0.25;
                    let turn = |value: f32| (value * 2.0).round() * std::f32::consts::FRAC_PI_2;
                    Mat4::from_rotation_translation(
                        Quat::from_rotation_z(turn(rng.next()))
                            * Quat::from_rotation_x(turn(rng.next())),
                        Vec3::new(step(rng.next()), step(rng.next()), step(rng.next())),
                    )
                } else {
                    let axis = Vec3::new(rng.next(), rng.next(), rng.next() + 1.5).normalize();
                    Mat4::from_rotation_translation(
                        Quat::from_axis_angle(axis, rng.next() * std::f32::consts::PI),
                        Vec3::new(rng.next(), rng.next(), rng.next()) * 1.1,
                    )
                };
                let a = MeshInstance::new(body);
                let b = MeshInstance::with_transform(tool, transform);
                let tool_volume = mesh_volume(tool);
                let context = format!("{body_label} {tool_label} pose {pose} {transform:?}");
                let results = OPERATIONS.map(|operation| {
                    let result = Engine::default()
                        .boolean_instances(
                            a,
                            b,
                            BooleanRequest {
                                operation,
                                backend: Backend::Cpu,
                                ..BooleanRequest::default()
                            },
                        )
                        .unwrap_or_else(|error| panic!("{context} {operation:?}: {error}"));
                    let context = format!("{context} {operation:?}");
                    if snapped {
                        assert_closed(&result, &context);
                    } else {
                        assert_manifold(&result, &context);
                    }
                    collapsed += rounding_collapsed_facets(&result, &context);
                    booleans += 1;
                    result
                });
                let [union, intersection, difference] = results.each_ref().map(volume);
                let scale = body_volume + tool_volume;
                assert!(
                    (union + intersection - body_volume - tool_volume).abs() <= 1e-5 * scale,
                    "{context}: union {union} intersection {intersection}"
                );
                assert!(
                    (difference + intersection - body_volume).abs() <= 1e-5 * scale,
                    "{context}: difference {difference} intersection {intersection}"
                );
            }
        }
    }
    eprintln!("{booleans} Booleans, {collapsed} rounding-collapsed facets");
}

/// The moving-cutter schedule of the reuse tests: small steps (candidate
/// envelope reused, then rebuilt), a large jump, the cutter leaving the body,
/// re-entering it, enclosed in it, a rotated pose (no envelope), and
/// `None` entries where another body is cut in between (the reuse entries
/// must be replaced, then rebuilt for the first body).
fn reuse_schedule() -> Vec<Option<Mat4>> {
    let mut poses = Vec::new();
    let start = Vec3::new(0.82, 0.05, 0.03);
    for step in 0..12 {
        poses.push(Some(Mat4::from_translation(start + Vec3::new(-1.0e-3, 0.7e-3, 0.0) * step as f32)));
    }
    poses.push(Some(Mat4::from_translation(Vec3::new(-0.8, 0.2, 0.25))));
    poses.push(Some(Mat4::from_translation(Vec3::new(-0.8, 0.2, 0.251))));
    poses.push(Some(Mat4::from_translation(Vec3::new(4.0, 0.0, 0.0))));
    poses.push(Some(Mat4::from_translation(Vec3::new(0.0, 0.9, 0.1))));
    poses.push(Some(Mat4::from_translation(Vec3::new(0.0, 0.0, 0.0))));
    poses.push(None);
    poses.push(Some(Mat4::from_translation(Vec3::new(0.0, 0.901, 0.1))));
    poses.push(Some(Mat4::from_rotation_translation(
        Quat::from_rotation_z(0.3),
        Vec3::new(0.0, 0.902, 0.1),
    )));
    poses.push(Some(Mat4::from_translation(Vec3::new(0.0, 0.903, 0.1))));
    poses.push(None);
    poses.push(Some(Mat4::from_translation(Vec3::new(0.0, 0.904, 0.1))));
    poses
}

/// Bit-level identity of two results: vertex bits, triangles, provenance and
/// the output report (its certified volume included).
fn assert_identical(reused: &BooleanResult, fresh: &BooleanResult, context: &str) {
    let bits = |mesh: &Mesh| -> Vec<[u32; 3]> {
        mesh.vertices().iter().map(|vertex| vertex.map(f32::to_bits)).collect()
    };
    assert!(bits(&reused.mesh) == bits(&fresh.mesh), "{context}: vertices differ");
    assert!(reused.mesh.triangles() == fresh.mesh.triangles(), "{context}: triangles differ");
    assert!(
        reused.triangle_provenance == fresh.triangle_provenance,
        "{context}: provenance differs"
    );
    assert_eq!(
        format!("{:?}", reused.diagnostics.output),
        format!("{:?}", fresh.diagnostics.output),
        "{context}: output report differs"
    );
    assert_eq!(
        reused.diagnostics.output.signed_volume.to_bits(),
        fresh.diagnostics.output.signed_volume.to_bits(),
        "{context}"
    );
}

/// One engine reused across a moving-cutter sequence (exact selection reuse
/// and the candidate envelope engaged) returns exactly what a fresh engine
/// returns for every pose, operation and body change.
#[test]
fn reused_moving_cutter_calls_equal_fresh_calls_bit_for_bit() {
    // Large enough for the cluster graph (65,536 triangles) and the
    // candidate envelope (16,384 triangles in both operands together).
    let body = deformed_sphere(1.0, 384, 272).unwrap();
    assert!(body.triangle_count() >= 200_000);
    let other_body = deformed_sphere(1.05, 320, 224).unwrap();
    let cutter = uv_sphere(0.35, 48, 24).unwrap();
    let engine = Engine::default();
    for operation in [BooleanOperation::Difference, BooleanOperation::Union] {
        let request = BooleanRequest {
            operation,
            backend: Backend::Cpu,
            ..BooleanRequest::default()
        };
        for (index, pose) in reuse_schedule().into_iter().enumerate() {
            let (a, b, label) = match pose {
                Some(transform) => (
                    MeshInstance::new(&body),
                    MeshInstance::with_transform(&cutter, transform),
                    "body",
                ),
                None => (
                    MeshInstance::new(&other_body),
                    MeshInstance::translated(&cutter, Vec3::new(0.9, 0.0, 0.0)),
                    "other body",
                ),
            };
            let context = format!("{operation:?} pose {index} ({label})");
            let reused = engine
                .boolean_instances(a, b, request)
                .unwrap_or_else(|error| panic!("{context}: {error}"));
            let fresh = Engine::default()
                .boolean_instances(a, b, request)
                .unwrap_or_else(|error| panic!("{context}: fresh: {error}"));
            assert_identical(&reused, &fresh, &context);
        }
    }
}

/// The website's live Boolean part: the spur gear of the site's procedural
/// catalog (`site/src/live/models/catalog.ts`, `gear()`), dumped as the f32
/// positions and u32 indices the page hands to `SiteBoolean`: a little-endian
/// vertex count and triangle count, then the positions, then the indices.
fn site_gear() -> Mesh {
    let bytes = include_bytes!("exact_surface_support/site_gear.bin");
    let word = |index: usize| {
        u32::from_le_bytes(
            bytes[index * 4..index * 4 + 4]
                .try_into()
                .expect("four bytes"),
        )
    };
    let (vertex_count, triangle_count) = (word(0) as usize, word(1) as usize);
    let vertices = (0..vertex_count)
        .map(|vertex| [0, 1, 2].map(|axis| f32::from_bits(word(2 + vertex * 3 + axis))))
        .collect();
    let triangles = (0..triangle_count)
        .map(|triangle| [0, 1, 2].map(|corner| word(2 + vertex_count * 3 + triangle * 3 + corner)))
        .collect();
    Mesh::new(vertices, triangles).expect("valid site gear")
}

/// Poses captured from the live site preview, where the robust (perturbed)
/// path failed with "materialized collinear face drops planar area" on
/// source triangle 1009 of the gear. The exact path must return a closed,
/// consistently oriented result for every tool tessellation the page uses,
/// and along the page's animated tool path for all three operations.
#[test]
fn website_preview_gear_poses_stay_closed() {
    let part = site_gear();
    assert!(part.topology_report().is_closed_manifold());
    let mut low = [f32::INFINITY; 3];
    let mut high = [f32::NEG_INFINITY; 3];
    for vertex in part.vertices() {
        for axis in 0..3 {
            low[axis] = low[axis].min(vertex[axis]);
            high[axis] = high[axis].max(vertex[axis]);
        }
    }
    let centre = [0, 1, 2].map(|axis| (low[axis] + high[axis]) / 2.0);
    let half_extent = (0..3)
        .map(|axis| high[axis] - low[axis])
        .fold(0.0, f32::max)
        / 2.0;
    let captured = Vec3::new(
        -0.022_953_798_911_017_793,
        -0.064_090_154_394_427_51,
        0.010_891_661_297_885_389,
    );
    let frames = if cfg!(debug_assertions) { 8 } else { 120 };
    for (segments, rings) in [(56, 32), (40, 24), (28, 16), (20, 12)] {
        let tool = uv_sphere(0.5 * half_extent, segments, rings).unwrap();
        let context = format!("gear, {segments}x{rings} tool at the captured pose");
        let result = run(
            MeshInstance::new(&part),
            MeshInstance::translated(&tool, captured),
            BooleanOperation::Difference,
        );
        assert_manifold(&result, &context);
        assert!(
            result.mesh.triangle_count() > part.triangle_count(),
            "{context}"
        );
        // The page's tool path (boolean.ts, `toolAt`), over one period.
        for frame in 0..frames {
            let t = frame as f32 * (std::f32::consts::TAU / 0.62) / frames as f32;
            let offset = [
                0.95 * (t * 0.62).sin(),
                0.42 * (t * 0.9 + 0.6).sin(),
                0.75 * (t * 0.62).cos(),
            ];
            let at =
                Vec3::from_array([0, 1, 2].map(|axis| centre[axis] + offset[axis] * half_extent));
            let volumes = OPERATIONS.map(|operation| {
                let result = run(
                    MeshInstance::new(&part),
                    MeshInstance::translated(&tool, at),
                    operation,
                );
                let context =
                    format!("gear, {segments}x{rings} tool, frame {frame}, {operation:?}");
                assert_manifold(&result, &context);
                volume(&result)
            });
            // Union + intersection = part + tool; part - tool = union - tool.
            let tool_volume = mesh_volume(&tool);
            let part_volume = mesh_volume(&part);
            let [union, intersection, difference] = volumes;
            let scale = part_volume + tool_volume;
            assert!(
                (union + intersection - scale).abs() <= 1.0e-5 * scale,
                "frame {frame}: {union} + {intersection} vs {scale}"
            );
            assert!(
                (difference - (union - tool_volume)).abs() <= 1.0e-5 * scale,
                "frame {frame}: {difference} vs {}",
                union - tool_volume
            );
        }
    }
}

/// Poses of the three-lane Boolean benchmark (`boolean-three-lane-screen`)
/// where the robust surface Boolean returned one to four non-manifold edges
/// that its output report missed (validation of 2026-11-07): the deformed
/// sphere minus a sphere cutter on the scaled grid (both operands grow), pose
/// index `i` at translation `resident_translation(base, 1 + (i-1)*8 % 4095,
/// 4095)`. Pose 337 of the giant grid is the one the report did flag.
#[test]
fn benchmark_poses_with_non_manifold_robust_output_stay_manifold() {
    fn translation(pose: usize) -> Vec3 {
        // crater_bench::workload::resident_translation
        let param = 1 + ((pose - 1) * 8) % 4_095;
        let phase = std::f32::consts::TAU * param as f32 / (4_095_f32 + 1.0);
        Vec3::new(0.55, 0.08, 0.0)
            + Vec3::new(
                phase.sin() * 0.08,
                (phase.cos() - 1.0) * 0.04,
                (phase * 2.0).sin() * 0.03,
            )
    }
    let mut cases: Vec<(&str, u32, u32, &[usize])> = vec![
        ("huge scaled", 512, 512, &[6, 334, 418]),
        ("medium fixed", 160, 96, &[23, 358]),
    ];
    if !cfg!(debug_assertions) {
        cases.push(("giant scaled", 1_152, 1_152, &[337, 8, 452, 5]));
    }
    for (label, segments, rings, poses) in cases {
        let body = deformed_sphere(1.0, segments, rings).unwrap();
        let (cutter_segments, cutter_rings) = if label.ends_with("fixed") {
            (160, 96)
        } else {
            (segments, rings)
        };
        let cutter = uv_sphere(0.82, cutter_segments, cutter_rings).unwrap();
        for &pose in poses {
            let context = format!("{label} pose {pose}");
            let result = run(
                MeshInstance::new(&body),
                MeshInstance::translated(&cutter, translation(pose)),
                BooleanOperation::Difference,
            );
            assert_manifold(&result, &context);
        }
    }
}
