//! Independent contracts for the public procedural generator module.

use crater::{Mesh, generators};

use std::f64::consts::PI;
use std::hint::black_box;
use std::time::{Duration, Instant};

use generators::{
    CapMode, CapsuleOptions, ConeOptions, CylinderOptions, ExtrudeOptions, GeneratorAttributes,
    GeneratorError, PlaneOptions, RevolveOptions, TorusOptions, TubeOptions, capsule, cone,
    cylinder, extrude_polygon, plane, revolve_profile, torus, tube_along_polyline,
};

fn assert_closed_outward(mesh: &Mesh) {
    let topology = mesh.topology_report();
    assert!(topology.is_closed_manifold(), "{topology:#?}");
    assert!(topology.signed_volume > 0.0, "{topology:#?}");
}

fn assert_relative(actual: f64, expected: f64, tolerance: f64) {
    let relative = (actual - expected).abs() / expected.abs().max(1.0e-12);
    assert!(
        relative <= tolerance,
        "actual={actual}, expected={expected}, relative error={relative}"
    );
}

#[test]
fn cylinder_is_closed_outward_and_has_expected_volume() {
    let mesh = cylinder(CylinderOptions {
        radius: 2.0,
        height: 3.0,
        radial_segments: 128,
        height_segments: 4,
        attributes: GeneratorAttributes {
            material: Some(17),
            ..GeneratorAttributes::default()
        },
        ..CylinderOptions::default()
    })
    .unwrap();
    assert_closed_outward(&mesh);
    assert_relative(
        mesh.topology_report().absolute_volume(),
        PI * 4.0 * 3.0,
        0.001,
    );
    assert_eq!(
        mesh.attributes().normals.as_ref().unwrap().len(),
        mesh.vertex_count()
    );
    assert_eq!(
        mesh.attributes().tex_coords_0.as_ref().unwrap().len(),
        mesh.vertex_count()
    );
    assert!(
        mesh.triangle_materials()
            .unwrap()
            .iter()
            .all(|&id| id == 17)
    );
}

#[test]
fn cylinder_translates_subnormal_rim_coordinates_per_height_row() {
    let mesh = cylinder(CylinderOptions {
        radius: f32::from_bits(1),
        height: 2.0,
        radial_segments: 7,
        height_segments: 2,
        ..CylinderOptions::default()
    })
    .unwrap();
    // cos(2 * TAU / 7) is approximately -0.223. At this radius the unshifted
    // x coordinate is -0. The row translations add -0, +0 and +0.
    assert_eq!(mesh.vertices()[2][0].to_bits(), (-0.0_f32).to_bits());
    assert_eq!(mesh.vertices()[9][0].to_bits(), 0.0_f32.to_bits());
    assert_eq!(mesh.vertices()[16][0].to_bits(), 0.0_f32.to_bits());
}

#[test]
fn cone_uses_one_apex_vertex_and_is_a_closed_manifold() {
    let segments = 96;
    let mesh = cone(ConeOptions {
        bottom_radius: 2.0,
        top_radius: 0.0,
        height: 3.0,
        radial_segments: segments,
        height_segments: 3,
        ..ConeOptions::default()
    })
    .unwrap();
    assert_closed_outward(&mesh);
    assert_relative(mesh.topology_report().absolute_volume(), PI * 4.0, 0.002);
    let apex_count = mesh
        .vertices()
        .iter()
        .filter(|&&position| position == [0.0, 1.5, 0.0])
        .count();
    assert_eq!(apex_count, 1);
}

#[test]
fn partial_cylinder_caps_have_explicit_boundary_loops() {
    for (caps, expected_boundary_edges) in [
        (CapMode::None, 64),
        (CapMode::Start, 32),
        (CapMode::End, 32),
        (CapMode::Both, 0),
    ] {
        let mesh = cylinder(CylinderOptions {
            radial_segments: 32,
            caps,
            ..CylinderOptions::default()
        })
        .unwrap();
        let topology = mesh.topology_report();
        assert_eq!(topology.boundary_edges, expected_boundary_edges, "{caps:?}");
        assert_eq!(topology.non_manifold_edges, 0, "{caps:?}");
        assert_eq!(topology.orientation_conflicts, 0, "{caps:?}");
    }
}

#[test]
fn plane_grid_is_open_with_positive_y_normals() {
    let mesh = plane(PlaneOptions {
        width: 4.0,
        depth: 2.0,
        x_segments: 7,
        z_segments: 5,
        ..PlaneOptions::default()
    })
    .unwrap();
    let topology = mesh.topology_report();
    assert_eq!(mesh.vertex_count(), 8 * 6);
    assert_eq!(mesh.triangle_count(), 7 * 5 * 2);
    assert_eq!(topology.boundary_edges, 2 * (7 + 5));
    assert_eq!(topology.non_manifold_edges, 0);
    assert_eq!(topology.orientation_conflicts, 0);
    assert!(
        mesh.attributes()
            .normals
            .as_ref()
            .unwrap()
            .iter()
            .all(|&normal| normal == [0.0, 1.0, 0.0])
    );
}

#[test]
fn capsule_is_closed_and_matches_analytic_volume() {
    let radius = 0.75_f64;
    let cylinder_height = 2.25_f64;
    let mesh = capsule(CapsuleOptions {
        radius: radius as f32,
        cylinder_height: cylinder_height as f32,
        radial_segments: 128,
        hemisphere_segments: 48,
        cylinder_segments: 3,
        ..CapsuleOptions::default()
    })
    .unwrap();
    assert_closed_outward(&mesh);
    let expected = PI * radius * radius * cylinder_height + 4.0 * PI * radius.powi(3) / 3.0;
    assert_relative(mesh.topology_report().absolute_volume(), expected, 0.001);
}

#[test]
fn torus_is_closed_and_matches_analytic_volume() {
    let major = 2.5_f64;
    let minor = 0.6_f64;
    let mesh = torus(TorusOptions {
        major_radius: major as f32,
        minor_radius: minor as f32,
        major_segments: 192,
        minor_segments: 64,
        ..TorusOptions::default()
    })
    .unwrap();
    assert_closed_outward(&mesh);
    assert_relative(
        mesh.topology_report().absolute_volume(),
        2.0 * PI * PI * major * minor * minor,
        0.002,
    );
}

#[test]
fn curved_parallel_transport_tube_is_closed_without_frame_seams() {
    let path = [
        [-2.0, -0.5, 0.0],
        [-1.0, 0.3, 0.4],
        [0.0, 0.8, -0.2],
        [1.0, 0.2, 0.5],
        [2.0, 0.7, 0.0],
    ];
    let mesh = tube_along_polyline(
        &path,
        TubeOptions {
            radius: 0.2,
            radial_segments: 48,
            ..TubeOptions::default()
        },
    )
    .unwrap();
    assert_closed_outward(&mesh);
    assert_eq!(mesh.vertex_count(), path.len() * 48 + 2);
}

#[test]
fn closed_loop_tube_distributes_holonomy_and_is_manifold() {
    let points = (0..37)
        .map(|index| {
            let angle = std::f32::consts::TAU * index as f32 / 37.0;
            [
                2.0 * angle.cos(),
                0.35 * (3.0 * angle).sin(),
                2.0 * angle.sin(),
            ]
        })
        .collect::<Vec<_>>();
    let mesh = tube_along_polyline(
        &points,
        TubeOptions {
            radius: 0.15,
            radial_segments: 24,
            closed_path: true,
            caps: CapMode::None,
            ..TubeOptions::default()
        },
    )
    .unwrap();
    assert_closed_outward(&mesh);
    assert_eq!(mesh.vertex_count(), points.len() * 24);
}

#[test]
fn concave_polygon_extrusion_is_closed_and_preserves_exact_prism_volume() {
    // L shape: area 5, supplied clockwise to exercise winding normalization.
    let polygon = [
        [0.0, 0.0],
        [0.0, 3.0],
        [1.0, 3.0],
        [1.0, 1.0],
        [3.0, 1.0],
        [3.0, 0.0],
    ];
    let mesh = extrude_polygon(
        &polygon,
        ExtrudeOptions {
            depth: 2.5,
            ..ExtrudeOptions::default()
        },
    )
    .unwrap();
    assert_closed_outward(&mesh);
    assert_relative(mesh.topology_report().absolute_volume(), 12.5, 1.0e-6);
}

#[test]
fn microscopic_polygon_uses_scale_relative_validation() {
    let side = 4.0e-6_f32;
    let depth = 3.0e-6_f32;
    let mesh = extrude_polygon(
        &[[0.0, 0.0], [side, 0.0], [side, side], [0.0, side]],
        ExtrudeOptions {
            depth,
            ..ExtrudeOptions::default()
        },
    )
    .unwrap();
    assert_closed_outward(&mesh);
    assert_relative(
        mesh.topology_report().absolute_volume(),
        f64::from(side * side * depth),
        1.0e-5,
    );
}

#[test]
fn revolved_profile_supports_axis_poles_and_capped_open_ends() {
    let spindle = revolve_profile(
        &[[0.0, -1.0], [0.8, -0.5], [1.0, 0.0], [0.8, 0.5], [0.0, 1.0]],
        RevolveOptions {
            radial_segments: 96,
            caps: CapMode::None,
            ..RevolveOptions::default()
        },
    )
    .unwrap();
    assert_closed_outward(&spindle);

    let cylinder_profile = revolve_profile(
        &[[1.0, -1.0], [1.0, 1.0]],
        RevolveOptions {
            radial_segments: 128,
            caps: CapMode::Both,
            ..RevolveOptions::default()
        },
    )
    .unwrap();
    assert_closed_outward(&cylinder_profile);
    assert_relative(
        cylinder_profile.topology_report().absolute_volume(),
        2.0 * PI,
        0.001,
    );
}

#[test]
fn invalid_parameters_fail_before_mesh_construction() {
    assert!(matches!(
        torus(TorusOptions {
            minor_radius: 2.0,
            ..TorusOptions::default()
        }),
        Err(GeneratorError::InvalidRange { .. })
    ));
    assert!(matches!(
        cylinder(CylinderOptions {
            radial_segments: 2,
            ..CylinderOptions::default()
        }),
        Err(GeneratorError::TooFewSegments { .. })
    ));
    assert!(matches!(
        tube_along_polyline(&[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], TubeOptions::default()),
        Err(GeneratorError::DuplicatePathPoint { .. })
    ));
    assert!(matches!(
        extrude_polygon(
            &[[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]],
            ExtrudeOptions::default()
        ),
        Err(GeneratorError::SelfIntersectingPolygon)
    ));
    assert!(matches!(
        revolve_profile(&[[1.0, 0.0], [0.5, -1.0]], RevolveOptions::default()),
        Err(GeneratorError::InvalidProfileHeight { .. })
    ));
    assert!(matches!(
        revolve_profile(
            &[[1.0, -1.0], [0.0, 0.0], [1.0, 1.0]],
            RevolveOptions::default()
        ),
        Err(GeneratorError::InteriorAxisPoint { .. })
    ));
    assert!(matches!(
        cylinder(CylinderOptions {
            radial_segments: u32::MAX,
            height_segments: u32::MAX,
            ..CylinderOptions::default()
        }),
        Err(GeneratorError::AllocationTooLarge { .. })
    ));
}

#[test]
#[ignore = "manual dense generator A/B distribution"]
fn dense_torus_preallocation_ab_distribution() {
    const SAMPLES: usize = 21;
    let options = TorusOptions {
        major_radius: 2.0,
        minor_radius: 0.5,
        major_segments: 512,
        minor_segments: 128,
        attributes: GeneratorAttributes {
            normals: false,
            tex_coords_0: false,
            material: None,
        },
    };
    let optimized_control = torus(options).unwrap();
    let reference_control = reference_torus(options).unwrap();
    assert_eq!(optimized_control, reference_control);

    let mut optimized = Vec::with_capacity(SAMPLES);
    let mut reference = Vec::with_capacity(SAMPLES);
    for sample in 0..SAMPLES + 2 {
        let start = Instant::now();
        black_box(torus(black_box(options)).unwrap());
        let optimized_elapsed = start.elapsed();
        let start = Instant::now();
        black_box(reference_torus(black_box(options)).unwrap());
        let reference_elapsed = start.elapsed();
        if sample >= 2 {
            optimized.push(optimized_elapsed);
            reference.push(reference_elapsed);
        }
    }
    print_distribution("optimized/preallocated", &mut optimized);
    print_distribution("reference/unreserved", &mut reference);
}

#[test]
#[ignore = "manual dense generator family distributions"]
fn dense_generator_family_distributions() {
    time_generator("plane 512x512", || {
        plane(PlaneOptions {
            x_segments: 512,
            z_segments: 512,
            attributes: position_only(),
            ..PlaneOptions::default()
        })
        .unwrap()
    });
    time_generator("cylinder 2048x128", || {
        cylinder(CylinderOptions {
            radial_segments: 2_048,
            height_segments: 128,
            attributes: position_only(),
            ..CylinderOptions::default()
        })
        .unwrap()
    });
    time_generator("capsule 512x128", || {
        capsule(CapsuleOptions {
            radial_segments: 512,
            hemisphere_segments: 64,
            cylinder_segments: 4,
            attributes: position_only(),
            ..CapsuleOptions::default()
        })
        .unwrap()
    });
    time_generator("torus 512x256", || {
        torus(TorusOptions {
            major_segments: 512,
            minor_segments: 256,
            attributes: position_only(),
            ..TorusOptions::default()
        })
        .unwrap()
    });

    let path = (0..4_096)
        .map(|index| {
            let t = index as f32 * 0.01;
            [t, 0.3 * (t * 0.7).sin(), 0.2 * (t * 0.41).cos()]
        })
        .collect::<Vec<_>>();
    time_generator("tube 4096x64", || {
        tube_along_polyline(
            &path,
            TubeOptions {
                radial_segments: 64,
                attributes: position_only(),
                ..TubeOptions::default()
            },
        )
        .unwrap()
    });

    let profile = (0..1_024)
        .map(|index| {
            let fraction = index as f32 / 1_023.0;
            [
                0.8 + 0.2 * (fraction * std::f32::consts::TAU * 4.0).sin(),
                fraction * 4.0,
            ]
        })
        .collect::<Vec<_>>();
    time_generator("revolve 1024x256", || {
        revolve_profile(
            &profile,
            RevolveOptions {
                radial_segments: 256,
                attributes: position_only(),
                ..RevolveOptions::default()
            },
        )
        .unwrap()
    });
}

fn position_only() -> GeneratorAttributes {
    GeneratorAttributes {
        normals: false,
        tex_coords_0: false,
        material: None,
    }
}

fn time_generator(mut label: &str, mut generator: impl FnMut() -> Mesh) {
    const SAMPLES: usize = 11;
    black_box(generator());
    let one_shot_start = Instant::now();
    black_box(generator());
    let one_shot = one_shot_start.elapsed();
    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let start = Instant::now();
        black_box(generator());
        samples.push(start.elapsed());
    }
    label = black_box(label);
    eprint!("{label}: one-shot={one_shot:?}, ");
    print_distribution("moving", &mut samples);
}

fn reference_torus(options: TorusOptions) -> generators::GeneratorResult<Mesh> {
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for major in 0..options.major_segments {
        let theta = std::f32::consts::TAU * major as f32 / options.major_segments as f32;
        for minor in 0..options.minor_segments {
            let phi = std::f32::consts::TAU * minor as f32 / options.minor_segments as f32;
            let radius = options.major_radius + options.minor_radius * phi.cos();
            vertices.push([
                radius * theta.cos(),
                options.minor_radius * phi.sin(),
                radius * theta.sin(),
            ]);
        }
    }
    for major in 0..options.major_segments {
        let next_major = (major + 1) % options.major_segments;
        for minor in 0..options.minor_segments {
            let next_minor = (minor + 1) % options.minor_segments;
            let a = major * options.minor_segments + minor;
            let b = next_major * options.minor_segments + minor;
            let c = major * options.minor_segments + next_minor;
            let d = next_major * options.minor_segments + next_minor;
            triangles.push([a, d, b]);
            triangles.push([a, c, d]);
        }
    }
    Mesh::new(vertices, triangles).map_err(|error| GeneratorError::InvalidMesh(error.to_string()))
}

fn print_distribution(label: &str, samples: &mut [Duration]) {
    samples.sort_unstable();
    let median = samples[samples.len() / 2];
    let p95 = samples[(samples.len() * 95).div_ceil(100).saturating_sub(1)];
    let p99 = samples[(samples.len() * 99).div_ceil(100).saturating_sub(1)];
    eprintln!("{label}: median={median:?}, p95={p95:?}, p99={p99:?}");
}
