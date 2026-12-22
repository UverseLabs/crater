use std::collections::BTreeSet;
use std::hint::black_box;
use std::time::{Duration, Instant};

use approx::assert_relative_eq;
use crater::{
    Mat4, Mesh, MeshAttributes, Result, TopologyReport, Vec3, VertexNormalWeighting,
    area_and_volume, edge_length_statistics, face_normals, face_normals_into, measure_mesh,
    mesh_with_vertex_normals, point_statistics, primitives, signed_volume, signed_volume_f32,
    surface_area, surface_area_f32, vertex_normals, vertex_normals_area_f32, volume_properties,
};
use glam::DVec3;

#[test]
fn cube_measurements_are_exact_and_topology_is_unchanged() -> Result<()> {
    let mesh = primitives::cube(2.0)?;
    let before = mesh.topology_report();
    let measurements = measure_mesh(&mesh);

    assert_eq!(measurements.topology, before);
    assert!(measurements.topology.is_closed_manifold());
    assert_relative_eq!(measurements.surface_area, 24.0, epsilon = 1.0e-12);
    assert_relative_eq!(measurements.volume.signed_volume, 8.0, epsilon = 1.0e-12);
    assert_relative_eq!(measurements.volume.absolute_volume, 8.0, epsilon = 1.0e-12);
    assert_eq!(measurements.volume.centroid, Some([0.0; 3]));
    assert!(measurements.volume.validity.is_oriented_volume_defined());
    assert_eq!(mesh.topology_report(), before);

    assert_eq!(measurements.points.bounds, mesh.bounds());
    for component in measurements.points.centroid {
        assert_relative_eq!(component, 0.0, epsilon = 1.0e-15);
    }
    let expected_covariance = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for (actual_row, expected_row) in measurements
        .points
        .covariance
        .iter()
        .zip(expected_covariance)
    {
        for (&actual, expected) in actual_row.iter().zip(expected_row) {
            assert_relative_eq!(actual, expected, epsilon = 1.0e-15);
        }
    }

    let expected_total = 24.0 + 12.0 * 2.0_f64.sqrt();
    assert_eq!(measurements.edges.unique_edge_count, 18);
    assert_eq!(measurements.edges.zero_length_edges, 0);
    assert_relative_eq!(measurements.edges.minimum, 2.0, epsilon = 1.0e-12);
    assert_relative_eq!(
        measurements.edges.maximum,
        2.0_f64.sqrt() * 2.0,
        epsilon = 1.0e-12
    );
    assert_relative_eq!(measurements.edges.total, expected_total, epsilon = 1.0e-12);
    assert_relative_eq!(
        measurements.edges.mean,
        expected_total / 18.0,
        epsilon = 1.0e-12
    );

    assert_relative_eq!(
        surface_area(&mesh),
        measurements.surface_area,
        epsilon = 1.0e-12
    );
    assert_relative_eq!(signed_volume(&mesh), 8.0, epsilon = 1.0e-12);
    assert_eq!(volume_properties(&mesh), measurements.volume);
    assert_eq!(point_statistics(&mesh), measurements.points);
    assert_eq!(edge_length_statistics(&mesh), measurements.edges);
    Ok(())
}

#[test]
fn volume_centroid_is_translation_stable_and_winding_aware() -> Result<()> {
    let translation = Vec3::new(12_345.0, -2_048.0, 77.25);
    let source = primitives::cube(2.0)?;
    let translated = source.transformed(Mat4::from_translation(translation))?;
    let outward = volume_properties(&translated);

    assert_relative_eq!(outward.signed_volume, 8.0, epsilon = 1.0e-9);
    let outward_centroid = outward.centroid.expect("closed cube centroid");
    for (actual, expected) in outward_centroid.iter().zip(translation.to_array()) {
        assert_relative_eq!(*actual, f64::from(expected), epsilon = 1.0e-10);
    }

    let reversed = Mesh::new(
        translated.vertices().to_vec(),
        translated
            .triangles()
            .iter()
            .map(|&[a, b, c]| [a, c, b])
            .collect(),
    )?;
    let inward = volume_properties(&reversed);
    assert_relative_eq!(inward.signed_volume, -8.0, epsilon = 1.0e-9);
    assert_eq!(inward.centroid, outward.centroid);
    assert!(inward.validity.is_oriented_volume_defined());
    Ok(())
}

#[test]
fn open_non_manifold_and_degenerate_inputs_are_reported_not_repaired() -> Result<()> {
    let open = primitives::sheet(2.0)?;
    let open_before = open.topology_report();
    let open_measurements = measure_mesh(&open);
    assert_relative_eq!(open_measurements.surface_area, 4.0, epsilon = 1.0e-12);
    assert!(!open_measurements.volume.validity.closed);
    assert!(open_measurements.volume.centroid.is_none());
    assert_eq!(open.topology_report(), open_before);

    let non_manifold = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    )?;
    let non_manifold_before = non_manifold.topology_report();
    let non_manifold_volume = volume_properties(&non_manifold);
    assert!(non_manifold_before.non_manifold_edges > 0);
    assert!(!non_manifold_volume.validity.edge_manifold);
    assert!(non_manifold_volume.centroid.is_none());
    assert_eq!(non_manifold.topology_report(), non_manifold_before);

    let degenerate = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        vec![[0, 1, 2]],
    )?;
    let degenerate_before = degenerate.topology_report();
    let degenerate_volume = volume_properties(&degenerate);
    assert_eq!(degenerate_before.degenerate_triangles, 1);
    assert!(!degenerate_volume.validity.non_degenerate);
    assert!(degenerate_volume.centroid.is_none());
    assert_eq!(face_normals(&degenerate), vec![[0.0; 3]]);
    assert_eq!(
        vertex_normals(&degenerate, VertexNormalWeighting::Area),
        vec![[0.0; 3]; 3]
    );
    assert_eq!(degenerate.topology_report(), degenerate_before);
    Ok(())
}

#[test]
fn orientation_conflicts_make_oriented_volume_undefined() -> Result<()> {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        // Both triangles traverse edge 0 -> 1 in the same direction.
        vec![[0, 1, 2], [0, 1, 3]],
    )?;
    let properties = volume_properties(&mesh);

    assert!(mesh.topology_report().orientation_conflicts > 0);
    assert!(!properties.validity.consistently_oriented);
    assert!(properties.centroid.is_none());
    Ok(())
}

#[test]
fn unique_edge_statistics_include_zero_length_edges_explicitly() -> Result<()> {
    let mesh = Mesh::new(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], vec![[0, 0, 1]])?;
    let edges = edge_length_statistics(&mesh);

    assert_eq!(edges.unique_edge_count, 2);
    assert_eq!(edges.zero_length_edges, 1);
    assert_eq!(edges.minimum, 0.0);
    assert_eq!(edges.maximum, 1.0);
    assert_eq!(edges.total, 1.0);
    assert_eq!(edges.mean, 0.5);
    assert_relative_eq!(edges.root_mean_square, 0.5_f64.sqrt(), epsilon = 1.0e-12);
    Ok(())
}

#[test]
fn point_statistics_include_unreferenced_vertices() -> Result<()> {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [10.0, 10.0, 10.0],
        ],
        vec![[0, 1, 2]],
    )?;
    let statistics = point_statistics(&mesh);

    assert_eq!(mesh.topology_report().unreferenced_vertices, 1);
    assert_eq!(statistics.centroid, [3.0, 3.0, 2.5]);
    assert_eq!(statistics.bounds.min, Vec3::ZERO);
    assert_eq!(statistics.bounds.max, Vec3::splat(10.0));
    Ok(())
}

#[test]
fn normal_weighting_rules_are_distinct_and_deterministic() -> Result<()> {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, 0.0, 0.5],
        ],
        vec![[0, 1, 2], [0, 3, 4]],
    )?;

    let expected_face_normals = vec![[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]];
    assert_eq!(face_normals(&mesh), expected_face_normals);
    let mut reused_face_normals = Vec::with_capacity(8);
    face_normals_into(&mesh, &mut reused_face_normals);
    assert_eq!(reused_face_normals, expected_face_normals);
    assert_eq!(reused_face_normals.capacity(), 8);
    let uniform = vertex_normals(&mesh, VertexNormalWeighting::Uniform);
    let area = vertex_normals(&mesh, VertexNormalWeighting::Area);
    let angle = vertex_normals(&mesh, VertexNormalWeighting::Angle);

    let inverse_sqrt_two = std::f32::consts::FRAC_1_SQRT_2;
    assert_relative_eq!(uniform[0][0], inverse_sqrt_two, epsilon = 1.0e-6);
    assert_relative_eq!(uniform[0][2], inverse_sqrt_two, epsilon = 1.0e-6);
    assert_relative_eq!(angle[0][0], uniform[0][0], epsilon = 1.0e-6);
    assert_relative_eq!(angle[0][2], uniform[0][2], epsilon = 1.0e-6);
    assert!(area[0][2] > area[0][0] * 10.0, "area normal: {:?}", area[0]);
    for normals in [&uniform, &area, &angle] {
        for normal in normals {
            let length = Vec3::from(*normal).length();
            assert_relative_eq!(length, 1.0, epsilon = 1.0e-6);
        }
    }
    Ok(())
}

#[test]
fn fast_area_vertex_normals_match_robust_normals_and_are_deterministic() -> Result<()> {
    let closed = primitives::deformed_sphere(1.0, 64, 32)?;
    let open = primitives::sheet(2.0)?;
    let non_manifold = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    )?;

    for mesh in [&closed, &open, &non_manifold] {
        let robust = vertex_normals(mesh, VertexNormalWeighting::Area);
        let fast = vertex_normals_area_f32(mesh);
        assert_eq!(fast, vertex_normals_area_f32(mesh));
        assert_eq!(fast.len(), robust.len());
        for (actual, expected) in fast.into_iter().zip(robust.iter().copied()) {
            let actual_f32 = Vec3::from(actual);
            let expected_f32 = Vec3::from(expected);
            if actual_f32 == Vec3::ZERO || expected_f32 == Vec3::ZERO {
                assert_eq!(actual_f32, expected_f32);
                continue;
            }
            let actual = DVec3::from_array(actual.map(f64::from)).normalize();
            let expected = DVec3::from_array(expected.map(f64::from)).normalize();
            let angle = actual.dot(expected).clamp(-1.0, 1.0).acos();
            assert!(angle <= 5.0e-5, "normal angle {angle} exceeds f32 contract");
        }
    }
    Ok(())
}

#[test]
fn fast_area_vertex_normals_fall_back_for_f32_normalization_extremes() -> Result<()> {
    let large = f32::MAX / 4.0;
    let tiny = f32::MIN_POSITIVE;
    for mesh in [
        Mesh::new(
            vec![[0.0, 0.0, 0.0], [large, 0.0, 0.0], [0.0, large, 0.0]],
            vec![[0, 1, 2]],
        )?,
        Mesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, tiny, 0.0]],
            vec![[0, 1, 2], [0, 0, 1]],
        )?,
    ] {
        assert_eq!(
            vertex_normals_area_f32(&mesh),
            vertex_normals(&mesh, VertexNormalWeighting::Area)
        );
    }
    Ok(())
}

#[test]
fn generated_normal_mesh_preserves_every_other_channel_and_material() -> Result<()> {
    let source = Mesh::new_with_attributes(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
        MeshAttributes {
            normals: Some(vec![[1.0, 0.0, 0.0]; 3]),
            tangents: Some(vec![[1.0, 0.0, 0.0, -1.0]; 3]),
            tex_coords_0: Some(vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
            colors_0: Some(vec![[1.0, 0.5, 0.25, 1.0]; 3]),
        },
        Some(vec![17]),
    )?;
    let output = mesh_with_vertex_normals(&source, VertexNormalWeighting::Angle)?;

    assert_eq!(output.vertices(), source.vertices());
    assert_eq!(output.triangles(), source.triangles());
    assert_eq!(output.triangle_materials(), source.triangle_materials());
    assert_eq!(output.attributes().tangents, source.attributes().tangents);
    assert_eq!(
        output.attributes().tex_coords_0,
        source.attributes().tex_coords_0
    );
    assert_eq!(output.attributes().colors_0, source.attributes().colors_0);
    assert_eq!(output.attributes().normals, Some(vec![[0.0, 0.0, 1.0]; 3]));
    Ok(())
}

#[test]
fn specialized_surface_area_matches_full_measurement_bitwise() -> Result<()> {
    let closed = primitives::deformed_sphere(1.0, 64, 32)?;
    let open = primitives::sheet(2.0)?;
    let mixed_soup = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 3.0, 0.0],
            [0.0, 0.0, 4.0],
        ],
        vec![[0, 1, 2], [0, 1, 3], [0, 1, 2], [0, 0, 1]],
    )?;

    for mesh in [&closed, &open, &mixed_soup] {
        assert_eq!(
            surface_area(mesh).to_bits(),
            measure_mesh(mesh).surface_area.to_bits(),
            "area-only accumulation must preserve the full-integral area bits"
        );
    }
    Ok(())
}

#[test]
fn large_parallel_measurements_are_deterministic_and_match_compensated_reference() -> Result<()> {
    let mesh = primitives::deformed_sphere(1.0, 384, 192)?;
    let (reference_area, reference_volume, _) = reference_full_triangle_integrals(&mesh);
    let area = surface_area(&mesh);
    let volume = signed_volume(&mesh);

    assert_relative_eq!(area, reference_area, max_relative = 1.0e-12);
    assert_relative_eq!(volume, reference_volume, max_relative = 1.0e-12);
    for _ in 0..4 {
        assert_eq!(surface_area(&mesh).to_bits(), area.to_bits());
        assert_eq!(signed_volume(&mesh).to_bits(), volume.to_bits());
    }
    Ok(())
}

#[test]
fn f32_geometry_measurements_are_deterministic_and_close_to_precise_results() -> Result<()> {
    for mesh in [
        primitives::deformed_sphere(1.0, 32, 16)?,
        primitives::deformed_sphere(1.0, 160, 96)?,
        primitives::deformed_sphere(1.0, 384, 192)?,
    ] {
        let area = surface_area_f32(&mesh);
        let volume = signed_volume_f32(&mesh);
        assert_relative_eq!(area, surface_area(&mesh), max_relative = 5.0e-6);
        assert_relative_eq!(volume, signed_volume(&mesh), max_relative = 5.0e-6);
        for _ in 0..4 {
            assert_eq!(surface_area_f32(&mesh).to_bits(), area.to_bits());
            assert_eq!(signed_volume_f32(&mesh).to_bits(), volume.to_bits());
        }
    }
    Ok(())
}

#[test]
fn f32_geometry_measurements_fall_back_when_intermediates_overflow() -> Result<()> {
    let maximum = f32::MAX;
    let mesh = Mesh::new(
        vec![
            [maximum, 0.0, 0.0],
            [0.0, maximum, 0.0],
            [0.0, 0.0, maximum],
        ],
        vec![[0, 1, 2]],
    )?;

    assert_eq!(
        surface_area_f32(&mesh).to_bits(),
        surface_area(&mesh).to_bits()
    );
    assert_eq!(
        signed_volume_f32(&mesh).to_bits(),
        signed_volume(&mesh).to_bits()
    );
    Ok(())
}

#[test]
fn fused_area_and_volume_matches_specialists_bitwise() -> Result<()> {
    let serial = primitives::deformed_sphere(1.0, 64, 32)?;
    let medium_parallel = primitives::deformed_sphere(1.0, 160, 96)?;
    let parallel = primitives::deformed_sphere(1.0, 384, 192)?;

    for mesh in [&serial, &medium_parallel, &parallel] {
        let expected = (surface_area(mesh), signed_volume(mesh));
        for _ in 0..4 {
            let actual = area_and_volume(mesh);
            assert_eq!(actual.0.to_bits(), expected.0.to_bits());
            assert_eq!(actual.1.to_bits(), expected.1.to_bits());
        }
    }
    Ok(())
}

#[test]
fn face_normals_keep_robust_fallbacks_for_extreme_and_collinear_faces() -> Result<()> {
    let maximum = f32::MAX;
    let mesh = Mesh::new(
        vec![
            [maximum, 0.0, 0.0],
            [-maximum, 0.0, 0.0],
            [maximum, maximum, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 1.0e-7, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )?;

    let normals = face_normals(&mesh);
    assert_eq!(normals[0], [0.0, 0.0, -1.0]);
    assert_eq!(normals[1], [0.0; 3]);
    Ok(())
}

#[test]
#[ignore = "manual 11-sample specialized-area-vs-full-integrals CPU A/B benchmark"]
fn specialized_surface_area_vs_full_integrals_cpu_ab() -> Result<()> {
    const SAMPLE_COUNT: usize = 11;
    let mesh = primitives::deformed_sphere(1.0, 384, 192)?;

    let optimized_check = surface_area(&mesh);
    let reference_check = reference_full_triangle_integrals(&mesh).0;
    assert_eq!(
        optimized_check.to_bits(),
        reference_check.to_bits(),
        "performance rows require bit-identical surface area"
    );

    black_box(surface_area(black_box(&mesh)));
    black_box(reference_full_triangle_integrals(black_box(&mesh)));

    let mut optimized_samples = Vec::with_capacity(SAMPLE_COUNT);
    let mut reference_samples = Vec::with_capacity(SAMPLE_COUNT);
    for sample in 0..SAMPLE_COUNT {
        if sample % 2 == 0 {
            reference_samples.push(time_once(|| {
                reference_full_triangle_integrals(black_box(&mesh))
            }));
            optimized_samples.push(time_once(|| surface_area(black_box(&mesh))));
        } else {
            optimized_samples.push(time_once(|| surface_area(black_box(&mesh))));
            reference_samples.push(time_once(|| {
                reference_full_triangle_integrals(black_box(&mesh))
            }));
        }
    }

    let optimized = timing_summary(&optimized_samples);
    let reference = timing_summary(&reference_samples);
    eprintln!(
        "surface-area A/B ({} vertices, {} triangles, {SAMPLE_COUNT} samples/lane):\n\
         specialized median={:.3} ms p95={:.3} ms p99={:.3} ms MAD={:.3} ms\n\
         full-integrals median={:.3} ms p95={:.3} ms p99={:.3} ms MAD={:.3} ms\n\
         median speedup={:.2}x",
        mesh.vertex_count(),
        mesh.triangle_count(),
        optimized.median_ms,
        optimized.p95_ms,
        optimized.p99_ms,
        optimized.mad_ms,
        reference.median_ms,
        reference.p95_ms,
        reference.p99_ms,
        reference.mad_ms,
        reference.median_ms / optimized.median_ms,
    );
    assert!(
        optimized.median_ms < reference.median_ms,
        "specialized median {:.3} ms did not beat full-integrals median {:.3} ms",
        optimized.median_ms,
        reference.median_ms
    );
    Ok(())
}

#[test]
#[ignore = "manual 11-sample optimized-vs-reference CPU A/B benchmark"]
fn mesh_measurement_optimized_vs_reference_cpu_ab() -> Result<()> {
    const SAMPLE_COUNT: usize = 11;
    let mesh = primitives::deformed_sphere(1.0, 384, 192)?;

    let optimized_check = measure_mesh(&mesh);
    let reference_check = reference_measurements(&mesh);
    assert_reference_agreement(&optimized_check, &reference_check);

    black_box(measure_mesh(black_box(&mesh)));
    black_box(reference_measurements(black_box(&mesh)));

    let mut optimized_samples = Vec::with_capacity(SAMPLE_COUNT);
    let mut reference_samples = Vec::with_capacity(SAMPLE_COUNT);
    for sample in 0..SAMPLE_COUNT {
        if sample % 2 == 0 {
            reference_samples.push(time_once(|| reference_measurements(black_box(&mesh))));
            optimized_samples.push(time_once(|| measure_mesh(black_box(&mesh))));
        } else {
            optimized_samples.push(time_once(|| measure_mesh(black_box(&mesh))));
            reference_samples.push(time_once(|| reference_measurements(black_box(&mesh))));
        }
    }

    let optimized = timing_summary(&optimized_samples);
    let reference = timing_summary(&reference_samples);
    eprintln!(
        "measurement A/B ({} vertices, {} triangles, {SAMPLE_COUNT} samples/lane):\n\
         optimized median={:.3} ms p95={:.3} ms p99={:.3} ms MAD={:.3} ms\n\
         reference median={:.3} ms p95={:.3} ms p99={:.3} ms MAD={:.3} ms\n\
         median speedup={:.2}x",
        mesh.vertex_count(),
        mesh.triangle_count(),
        optimized.median_ms,
        optimized.p95_ms,
        optimized.p99_ms,
        optimized.mad_ms,
        reference.median_ms,
        reference.p95_ms,
        reference.p99_ms,
        reference.mad_ms,
        reference.median_ms / optimized.median_ms,
    );
    assert!(
        optimized.median_ms < reference.median_ms,
        "optimized median {:.3} ms did not beat reference {:.3} ms",
        optimized.median_ms,
        reference.median_ms
    );
    Ok(())
}

#[derive(Clone, Debug)]
struct ReferenceMeasurements {
    surface_area: f64,
    signed_volume: f64,
    centroid: [f64; 3],
    covariance: [[f64; 3]; 3],
    edge_count: usize,
    edge_total: f64,
    topology: TopologyReport,
}

fn reference_full_triangle_integrals(mesh: &Mesh) -> (f64, f64, [f64; 3]) {
    let mut area = TestCompensatedSum::default();
    let mut volume = TestCompensatedSum::default();
    let mut moment = [TestCompensatedSum::default(); 3];

    for &[a, b, c] in mesh.triangles() {
        let pa = DVec3::from_array(mesh.vertices()[a as usize].map(f64::from));
        let pb = DVec3::from_array(mesh.vertices()[b as usize].map(f64::from));
        let pc = DVec3::from_array(mesh.vertices()[c as usize].map(f64::from));
        area.add((pb - pa).cross(pc - pa).length() * 0.5);

        let signed_tetrahedron_volume = pa.dot(pb.cross(pc)) / 6.0;
        volume.add(signed_tetrahedron_volume);
        let contribution = (pa + pb + pc) * (signed_tetrahedron_volume * 0.25);
        moment[0].add(contribution.x);
        moment[1].add(contribution.y);
        moment[2].add(contribution.z);
    }

    (
        area.total(),
        volume.total(),
        [moment[0].total(), moment[1].total(), moment[2].total()],
    )
}

#[derive(Clone, Copy, Debug, Default)]
struct TestCompensatedSum {
    sum: f64,
    correction: f64,
}

impl TestCompensatedSum {
    fn add(&mut self, value: f64) {
        let next = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.correction += (self.sum - next) + value;
        } else {
            self.correction += (value - next) + self.sum;
        }
        self.sum = next;
    }

    fn total(self) -> f64 {
        self.sum + self.correction
    }
}

fn reference_measurements(mesh: &Mesh) -> ReferenceMeasurements {
    let mut area = 0.0;
    for &[a, b, c] in mesh.triangles() {
        let pa = DVec3::from_array(mesh.vertices()[a as usize].map(f64::from));
        let pb = DVec3::from_array(mesh.vertices()[b as usize].map(f64::from));
        let pc = DVec3::from_array(mesh.vertices()[c as usize].map(f64::from));
        area += (pb - pa).cross(pc - pa).length() * 0.5;
    }

    let mut centroid = DVec3::ZERO;
    for &position in mesh.vertices() {
        centroid += DVec3::from_array(position.map(f64::from));
    }
    centroid /= mesh.vertex_count() as f64;
    let mut covariance = [[0.0_f64; 3]; 3];
    for &position in mesh.vertices() {
        let delta = DVec3::from_array(position.map(f64::from)) - centroid;
        let values = delta.to_array();
        for (row_index, row) in covariance.iter_mut().enumerate() {
            for (column_index, value) in row.iter_mut().enumerate() {
                *value += values[row_index] * values[column_index];
            }
        }
    }
    for row in &mut covariance {
        for value in row {
            *value /= mesh.vertex_count() as f64;
        }
    }

    let mut edges = BTreeSet::new();
    for &[a, b, c] in mesh.triangles() {
        for (from, to) in [(a, b), (b, c), (c, a)] {
            edges.insert((from.min(to), from.max(to)));
        }
    }
    let mut edge_total = 0.0;
    for &(a, b) in &edges {
        let pa = DVec3::from_array(mesh.vertices()[a as usize].map(f64::from));
        let pb = DVec3::from_array(mesh.vertices()[b as usize].map(f64::from));
        edge_total += pa.distance(pb);
    }
    let topology = mesh.topology_report();

    ReferenceMeasurements {
        surface_area: area,
        signed_volume: topology.signed_volume,
        centroid: centroid.to_array(),
        covariance,
        edge_count: edges.len(),
        edge_total,
        topology,
    }
}

fn assert_reference_agreement(
    optimized: &crater::MeshMeasurements,
    reference: &ReferenceMeasurements,
) {
    assert_relative_eq!(
        optimized.surface_area,
        reference.surface_area,
        max_relative = 1.0e-12
    );
    assert_relative_eq!(
        optimized.volume.signed_volume,
        reference.signed_volume,
        max_relative = 1.0e-12
    );
    for (optimized_axis, reference_axis) in optimized.points.centroid.iter().zip(reference.centroid)
    {
        assert_relative_eq!(*optimized_axis, reference_axis, epsilon = 1.0e-12);
    }
    for (optimized_row, reference_row) in
        optimized.points.covariance.iter().zip(reference.covariance)
    {
        for (optimized_value, reference_value) in optimized_row.iter().zip(reference_row) {
            assert_relative_eq!(
                *optimized_value,
                reference_value,
                max_relative = 1.0e-11,
                epsilon = 1.0e-13
            );
        }
    }
    assert_eq!(optimized.edges.unique_edge_count, reference.edge_count);
    assert_relative_eq!(
        optimized.edges.total,
        reference.edge_total,
        max_relative = 1.0e-12
    );
    assert_eq!(optimized.topology, reference.topology);
}

fn time_once<T>(operation: impl FnOnce() -> T) -> Duration {
    let started = Instant::now();
    black_box(operation());
    started.elapsed()
}

#[derive(Clone, Copy, Debug)]
struct TimingSummary {
    median_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    mad_ms: f64,
}

fn timing_summary(samples: &[Duration]) -> TimingSummary {
    let mut milliseconds = samples
        .iter()
        .map(|sample| sample.as_secs_f64() * 1_000.0)
        .collect::<Vec<_>>();
    milliseconds.sort_by(f64::total_cmp);
    let median_ms = percentile(&milliseconds, 0.5);
    let mut deviations = milliseconds
        .iter()
        .map(|sample| (sample - median_ms).abs())
        .collect::<Vec<_>>();
    deviations.sort_by(f64::total_cmp);

    TimingSummary {
        median_ms,
        p95_ms: percentile(&milliseconds, 0.95),
        p99_ms: percentile(&milliseconds, 0.99),
        mad_ms: percentile(&deviations, 0.5),
    }
}

fn percentile(sorted: &[f64], percentile: f64) -> f64 {
    let rank = (percentile * sorted.len() as f64).ceil() as usize;
    sorted[rank.saturating_sub(1).min(sorted.len() - 1)]
}
