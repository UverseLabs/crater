use crater::{
    Mat4, Mesh, MeshAttributes, PlaneSplitOptions, SliceError, SliceOptions, SlicePlane,
    SlicePointSource, SliceSegmentKind, SplitTriangleSource, Vec3, primitives, scalar_isocontours,
    slice_plane, split_mesh_by_plane,
};

#[test]
fn cube_plane_slice_is_one_deterministic_provenanced_loop() {
    let cube = primitives::cube(2.0).unwrap();
    let plane = SlicePlane::from_point_normal([0.0; 3], [0.0, 0.0, 1.0]).unwrap();
    let first = slice_plane(&cube, plane, SliceOptions::default()).unwrap();
    let second = slice_plane(&cube, plane, SliceOptions::default()).unwrap();

    assert_eq!(first, second);
    assert_eq!(first.segments.len(), 8);
    assert_eq!(first.polylines.len(), 1);
    assert!(first.polylines[0].closed);
    assert_eq!(first.polylines[0].segments.len(), 8);
    assert!(first.junctions.is_empty());
    assert!(first.tangents.is_empty());
    assert!(first.coplanar_triangles.is_empty());
    assert!(
        first
            .segments
            .iter()
            .all(|segment| segment.source_triangles.len() == 1)
    );
    assert_eq!(
        first
            .segments
            .iter()
            .flat_map(|segment| segment.source_triangles.iter().copied())
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        8
    );
}

#[test]
fn scalar_isocontour_matches_the_equivalent_plane_exactly() {
    let mesh = primitives::deformed_sphere(1.0, 32, 16).unwrap();
    let plane = SlicePlane::from_point_normal([0.0, 0.125, 0.0], [0.0, 1.0, 0.0]).unwrap();
    let scalars = mesh
        .vertices()
        .iter()
        .map(|position| f64::from(position[1]))
        .collect::<Vec<_>>();

    let sliced = slice_plane(&mesh, plane, SliceOptions::default()).unwrap();
    let contoured = scalar_isocontours(&mesh, &scalars, 0.125, SliceOptions::default()).unwrap();
    assert_eq!(sliced, contoured);
}

#[test]
fn scalar_isocontour_interpolates_extreme_finite_values_without_overflow() {
    let mesh = Mesh::new(
        vec![[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let scalars = [f64::MAX, -f64::MAX, -f64::MAX];

    let centered = scalar_isocontours(&mesh, &scalars, 0.0, SliceOptions::default()).unwrap();
    let midpoint = centered
        .points
        .iter()
        .find(|point| point.source == SlicePointSource::Edge { vertices: [0, 1] })
        .unwrap();
    assert_eq!(midpoint.position, [0.0, 0.0, 0.0]);
    assert!(
        centered
            .points
            .iter()
            .all(|point| point.position.into_iter().all(f64::is_finite))
    );

    let overflowed_difference =
        scalar_isocontours(&mesh, &scalars, f64::MAX * 0.5, SliceOptions::default()).unwrap();
    let quarter = overflowed_difference
        .points
        .iter()
        .find(|point| point.source == SlicePointSource::Edge { vertices: [0, 1] })
        .unwrap();
    assert_eq!(quarter.position, [-0.5, 0.0, 0.0]);
    assert!(
        overflowed_difference
            .points
            .iter()
            .all(|point| point.position.into_iter().all(f64::is_finite))
    );
}

#[test]
fn open_sheet_produces_an_open_trail_without_fake_capping() {
    let sheet = primitives::sheet(2.0).unwrap();
    let plane = SlicePlane::from_point_normal([0.0; 3], [1.0, 0.0, 0.0]).unwrap();
    let result = slice_plane(&sheet, plane, SliceOptions::default()).unwrap();

    assert_eq!(result.segments.len(), 2);
    assert_eq!(result.polylines.len(), 1);
    assert!(!result.polylines[0].closed);
    assert_eq!(result.polylines[0].points.len(), 3);
    assert!(!result.has_proven_cap_topology());
}

#[test]
fn disconnected_solids_retain_multiple_closed_loops() {
    let first = primitives::cube(2.0).unwrap();
    let second = first
        .transformed(Mat4::from_translation(Vec3::new(4.0, 0.0, 0.0)))
        .unwrap();
    let mesh = concatenate(&first, &second);
    let plane = SlicePlane::from_point_normal([0.0; 3], [0.0, 1.0, 0.0]).unwrap();
    let result = slice_plane(&mesh, plane, SliceOptions::default()).unwrap();

    assert_eq!(result.polylines.len(), 2);
    assert!(result.polylines.iter().all(|polyline| polyline.closed));
    assert_eq!(result.segments.len(), 16);
}

#[test]
fn coplanar_face_reports_patch_boundary_and_internal_diagonal() {
    let cube = primitives::cube(2.0).unwrap();
    let plane = SlicePlane::from_point_normal([0.0, 0.0, 1.0], [0.0, 0.0, 1.0]).unwrap();
    let result = slice_plane(&cube, plane, SliceOptions::default()).unwrap();

    assert_eq!(result.coplanar_triangles, vec![2, 3]);
    assert_eq!(
        result
            .on_contour_edges
            .iter()
            .filter(|edge| edge.kind == SliceSegmentKind::CoplanarInterior)
            .count(),
        1
    );
    assert_eq!(result.segments.len(), 4);
    assert_eq!(result.polylines.len(), 1);
    assert!(result.polylines[0].closed);

    let with_interior = slice_plane(
        &cube,
        plane,
        SliceOptions {
            include_coplanar_interior_edges: true,
            ..SliceOptions::default()
        },
    )
    .unwrap();
    assert_eq!(with_interior.segments.len(), 5);
    assert!(!with_interior.junctions.is_empty());
}

#[test]
fn same_winding_coplanar_owners_are_not_hidden_as_manifold_interior() {
    let mesh = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2], [0, 1, 2]],
    )
    .unwrap();
    assert!(mesh.topology_report().orientation_conflicts > 0);
    let plane = SlicePlane::from_point_normal([0.0; 3], [0.0, 0.0, 1.0]).unwrap();
    let result = slice_plane(&mesh, plane, SliceOptions::default()).unwrap();

    assert_eq!(result.segments.len(), 3);
    assert!(result.on_contour_edges.iter().all(|edge| {
        edge.kind == SliceSegmentKind::OnContourNonManifold && edge.source_triangles == [0, 1]
    }));
    assert!(
        result
            .on_contour_edges
            .iter()
            .all(|edge| edge.kind != SliceSegmentKind::CoplanarInterior)
    );
}

#[test]
fn tangent_contact_is_preserved_as_zero_dimensional_provenance() {
    let sphere = primitives::uv_sphere(1.0, 16, 8).unwrap();
    let plane = SlicePlane::from_point_normal([0.0, 1.0, 0.0], [0.0, 1.0, 0.0]).unwrap();
    let result = slice_plane(&sphere, plane, SliceOptions::default()).unwrap();

    assert!(result.segments.is_empty());
    assert_eq!(result.points.len(), 1);
    assert_eq!(result.tangents.len(), 16);
    assert!(result.tangents.iter().all(|tangent| tangent.point == 0));
    assert_eq!(
        result.points[0].source,
        SlicePointSource::Vertex { vertex: 0 }
    );
}

#[test]
fn non_manifold_crossing_is_an_explicit_three_way_junction() {
    let mesh = Mesh::new(
        vec![
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    )
    .unwrap();
    assert!(mesh.topology_report().non_manifold_edges > 0);
    let plane = SlicePlane::from_point_normal([0.0; 3], [1.0, 0.0, 0.0]).unwrap();
    let result = slice_plane(&mesh, plane, SliceOptions::default()).unwrap();

    assert_eq!(result.segments.len(), 3);
    assert_eq!(result.junctions.len(), 1);
    assert_eq!(result.junctions[0].incident_segments.len(), 3);
    assert_eq!(result.polylines.len(), 3);
    assert!(result.polylines.iter().all(|polyline| !polyline.closed));
}

#[test]
fn non_manifold_on_contour_edge_retains_all_incident_triangles() {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 1.0],
            [0.0, -1.0, -1.0],
            [0.0, 2.0, 1.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    )
    .unwrap();
    let plane = SlicePlane::from_point_normal([0.0; 3], [0.0, 0.0, 1.0]).unwrap();
    let result = slice_plane(&mesh, plane, SliceOptions::default()).unwrap();

    let shared = result
        .on_contour_edges
        .iter()
        .find(|edge| edge.vertices == [0, 1])
        .unwrap();
    assert_eq!(shared.kind, SliceSegmentKind::OnContourNonManifold);
    assert_eq!(shared.source_triangles, vec![0, 1, 2]);
    assert!(result.segments.iter().any(|segment| {
        segment.kind == SliceSegmentKind::OnContourNonManifold
            && segment.source_triangles == [0, 1, 2]
    }));
}

#[test]
fn closed_cube_split_caps_both_manifold_halves_and_preserves_provenance() {
    let cube = primitives::cube(2.0).unwrap();
    let plane = SlicePlane::from_point_normal([0.0; 3], [1.0, 0.0, 0.0]).unwrap();
    let split = split_mesh_by_plane(
        &cube,
        plane,
        PlaneSplitOptions {
            cap: true,
            cap_material: Some(19),
            ..PlaneSplitOptions::default()
        },
    )
    .unwrap();

    assert!(split.capped);
    for side in [&split.negative, &split.positive] {
        let mesh = side.mesh.as_ref().unwrap();
        let topology = mesh.topology_report();
        assert!(topology.is_closed_manifold(), "{topology:#?}");
        assert!((topology.absolute_volume() - 4.0).abs() < 1.0e-6);
        assert_eq!(side.triangle_provenance.len(), mesh.triangle_count());
        let materials = mesh.triangle_materials().unwrap();
        assert_eq!(materials.len(), mesh.triangle_count());
        let mut source_count = 0;
        let mut cap_count = 0;
        for (&provenance, &material) in side.triangle_provenance.iter().zip(materials) {
            match provenance {
                SplitTriangleSource::Source { triangle } => {
                    assert!((triangle as usize) < cube.triangle_count());
                    assert_eq!(material, 0);
                    source_count += 1;
                }
                SplitTriangleSource::Cap { contour } => {
                    assert!((contour as usize) < split.contour.polylines.len());
                    assert_eq!(material, 19);
                    cap_count += 1;
                }
            }
        }
        assert!(source_count > 0);
        assert_eq!(cap_count, split.contour.polylines[0].points.len() - 3);
    }
}

#[test]
fn split_interpolates_every_vertex_channel_and_source_material() {
    let cube = primitives::cube(2.0).unwrap();
    let vertex_count = cube.vertex_count();
    let attributes = MeshAttributes {
        normals: Some(
            cube.vertices()
                .iter()
                .map(|&position| Vec3::from(position).normalize().to_array())
                .collect(),
        ),
        tangents: Some(vec![[1.0, 0.0, 0.0, 1.0]; vertex_count]),
        tex_coords_0: Some(
            cube.vertices()
                .iter()
                .map(|position| [position[0] * 0.5 + 0.5, position[1] * 0.5 + 0.5])
                .collect(),
        ),
        colors_0: Some(
            (0..vertex_count)
                .map(|index| [index as f32 / vertex_count as f32, 0.25, 0.75, 1.0])
                .collect(),
        ),
    };
    let materials = (0..cube.triangle_count() as u32).collect::<Vec<_>>();
    let attributed = Mesh::new_with_attributes(
        cube.vertices().to_vec(),
        cube.triangles().to_vec(),
        attributes,
        Some(materials),
    )
    .unwrap();
    let plane = SlicePlane::from_point_normal([0.0; 3], [1.0, 0.0, 0.0]).unwrap();
    let split = split_mesh_by_plane(&attributed, plane, PlaneSplitOptions::default()).unwrap();

    for side in [&split.negative, &split.positive] {
        let mesh = side.mesh.as_ref().unwrap();
        let attributes = mesh.attributes();
        let source_attributes = attributed.attributes();
        assert_eq!(
            attributes.normals.as_ref().unwrap().len(),
            mesh.vertex_count()
        );
        assert_eq!(
            attributes.tangents.as_ref().unwrap().len(),
            mesh.vertex_count()
        );
        assert_eq!(
            attributes.tex_coords_0.as_ref().unwrap().len(),
            mesh.vertex_count()
        );
        assert_eq!(
            attributes.colors_0.as_ref().unwrap().len(),
            mesh.vertex_count()
        );
        assert_eq!(
            mesh.triangle_materials().unwrap().len(),
            mesh.triangle_count()
        );
        assert!(
            attributes
                .normals
                .as_ref()
                .unwrap()
                .iter()
                .all(|normal| Vec3::from(*normal).is_normalized())
        );
        for (&provenance, &material) in side
            .triangle_provenance
            .iter()
            .zip(mesh.triangle_materials().unwrap())
        {
            let SplitTriangleSource::Source { triangle } = provenance else {
                panic!("an uncapped split emitted cap provenance");
            };
            assert_eq!(
                material,
                attributed.triangle_materials().unwrap()[triangle as usize]
            );
        }

        for contour_point in &split.contour.points {
            let SlicePointSource::Edge { vertices: [a, b] } = contour_point.source else {
                panic!("the central cube cut should intersect edges, not source vertices");
            };
            let source_a = attributed.vertices()[a as usize];
            let source_b = attributed.vertices()[b as usize];
            let t = f64::from(-source_a[0]) / f64::from(source_b[0] - source_a[0]);
            let expected_position = contour_point.position.map(|component| component as f32);
            let output_vertex = mesh
                .vertices()
                .iter()
                .position(|&position| position == expected_position)
                .expect("each contour point must be shared with each split side");

            let expected_normal = Vec3::from(interpolate(
                source_attributes.normals.as_ref().unwrap()[a as usize],
                source_attributes.normals.as_ref().unwrap()[b as usize],
                t,
            ))
            .normalize_or_zero()
            .to_array();
            assert_array_close(
                attributes.normals.as_ref().unwrap()[output_vertex],
                expected_normal,
            );
            assert_array_close(
                attributes.tangents.as_ref().unwrap()[output_vertex],
                [1.0, 0.0, 0.0, 1.0],
            );
            assert_array_close(
                attributes.tex_coords_0.as_ref().unwrap()[output_vertex],
                interpolate(
                    source_attributes.tex_coords_0.as_ref().unwrap()[a as usize],
                    source_attributes.tex_coords_0.as_ref().unwrap()[b as usize],
                    t,
                ),
            );
            assert_array_close(
                attributes.colors_0.as_ref().unwrap()[output_vertex],
                interpolate(
                    source_attributes.colors_0.as_ref().unwrap()[a as usize],
                    source_attributes.colors_0.as_ref().unwrap()[b as usize],
                    t,
                ),
            );
        }
    }
}

#[test]
fn cap_rejects_nested_loops_instead_of_silently_filling_a_hole() {
    let outer = primitives::cube(4.0).unwrap();
    let inner = primitives::cube(2.0).unwrap();
    let nested_shells = concatenate(&outer, &inner);
    assert!(nested_shells.topology_report().is_closed_manifold());
    let plane = SlicePlane::from_point_normal([0.0; 3], [0.0, 0.0, 1.0]).unwrap();
    let error = split_mesh_by_plane(
        &nested_shells,
        plane,
        PlaneSplitOptions {
            cap: true,
            ..PlaneSplitOptions::default()
        },
    )
    .unwrap_err();

    assert!(matches!(error, SliceError::CannotCap { .. }));
}

#[test]
fn cap_request_rejects_open_and_non_manifold_sources_explicitly() {
    let sheet = primitives::sheet(2.0).unwrap();
    let plane = SlicePlane::from_point_normal([0.0; 3], [1.0, 0.0, 0.0]).unwrap();
    let error = split_mesh_by_plane(
        &sheet,
        plane,
        PlaneSplitOptions {
            cap: true,
            ..PlaneSplitOptions::default()
        },
    )
    .unwrap_err();
    assert!(matches!(error, SliceError::CannotCap { .. }));

    let non_manifold = Mesh::new(
        vec![
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    )
    .unwrap();
    assert!(non_manifold.topology_report().non_manifold_edges > 0);
    let error = split_mesh_by_plane(
        &non_manifold,
        plane,
        PlaneSplitOptions {
            cap: true,
            ..PlaneSplitOptions::default()
        },
    )
    .unwrap_err();
    assert!(matches!(error, SliceError::CannotCap { .. }));
}

#[test]
fn split_without_caps_supports_open_non_manifold_triangle_soup() {
    let mesh = Mesh::new(
        vec![
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    )
    .unwrap();
    let plane = SlicePlane::from_point_normal([0.0; 3], [1.0, 0.0, 0.0]).unwrap();
    let split = split_mesh_by_plane(&mesh, plane, PlaneSplitOptions::default()).unwrap();

    assert!(!split.capped);
    assert!(split.negative.mesh.is_some());
    assert!(split.positive.mesh.is_some());
    assert_eq!(split.contour.junctions.len(), 1);
}

#[test]
fn invalid_scalar_inputs_are_rejected_without_partial_output() {
    let cube = primitives::cube(2.0).unwrap();
    assert!(scalar_isocontours(&cube, &[0.0], 0.0, SliceOptions::default()).is_err());
    let mut values = vec![0.0; cube.vertex_count()];
    values[3] = f64::NAN;
    assert!(scalar_isocontours(&cube, &values, 0.0, SliceOptions::default()).is_err());
}

#[test]
fn plane_constructors_normalize_equations_and_reject_invalid_normals() {
    let from_vectors = SlicePlane::from_vec3(Vec3::new(0.0, 2.0, 0.0), Vec3::Y).unwrap();
    let from_equation = SlicePlane::from_equation([0.0, 4.0, 0.0], -8.0).unwrap();
    assert_eq!(from_vectors, from_equation);
    assert_eq!(from_vectors.normal(), [0.0, 1.0, 0.0]);
    assert_eq!(from_vectors.offset(), -2.0);
    assert!(SlicePlane::from_equation([0.0; 3], 0.0).is_err());

    let huge = SlicePlane::from_equation([f64::MAX, 0.0, 0.0], 0.0).unwrap();
    assert_eq!(huge.normal(), [1.0, 0.0, 0.0]);
    let tiny = SlicePlane::from_equation([f64::from_bits(1), 0.0, 0.0], 0.0).unwrap();
    assert_eq!(tiny.normal(), [1.0, 0.0, 0.0]);
    let through_point =
        SlicePlane::from_point_normal([2.0, 0.0, 0.0], [f64::from_bits(1), 0.0, 0.0]).unwrap();
    assert_eq!(through_point.offset(), -2.0);

    assert!(SlicePlane::from_equation([1.0e-150, 0.0, 0.0], f64::MAX).is_err());
    assert!(
        SlicePlane::from_point_normal([f64::MAX; 3], [1.0; 3]).is_err(),
        "a normalized offset that overflows must not enter contour classification"
    );
}

fn interpolate<const N: usize>(first: [f32; N], second: [f32; N], t: f64) -> [f32; N] {
    std::array::from_fn(|component| {
        (f64::from(first[component]) * (1.0 - t) + f64::from(second[component]) * t) as f32
    })
}

fn assert_array_close<const N: usize>(actual: [f32; N], expected: [f32; N]) {
    for (actual, expected) in actual.into_iter().zip(expected) {
        assert!(
            (actual - expected).abs() <= 1.0e-6,
            "{actual} != {expected}"
        );
    }
}

fn concatenate(first: &Mesh, second: &Mesh) -> Mesh {
    let mut vertices = first.vertices().to_vec();
    let offset = vertices.len() as u32;
    vertices.extend_from_slice(second.vertices());
    let mut triangles = first.triangles().to_vec();
    triangles.extend(
        second
            .triangles()
            .iter()
            .map(|triangle| triangle.map(|vertex| vertex + offset)),
    );
    Mesh::new(vertices, triangles).unwrap()
}
