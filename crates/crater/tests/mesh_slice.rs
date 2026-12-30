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

/// A sphere as most programs make it: the cosine of a quarter turn is not
/// exactly zero, so a row of vertices lies a hair beside the plane.
fn latitude_sphere(around: u32, down: u32) -> Mesh {
    let mut vertices = vec![[0.0, 1.0, 0.0]];
    for y in 1..down {
        for x in 0..around {
            let a = f64::from(y) / f64::from(down) * std::f64::consts::PI;
            let b = f64::from(x) / f64::from(around) * std::f64::consts::TAU;
            vertices.push([-b.cos() * a.sin(), a.cos(), b.sin() * a.sin()].map(|v| v as f32));
        }
    }
    vertices.push([0.0, -1.0, 0.0]);
    let last = vertices.len() as u32 - 1;
    let at = |y: u32, x: u32| 1 + (y - 1) * around + x % around;
    let mut triangles = Vec::new();
    for x in 0..around {
        triangles.push([0, at(1, x), at(1, x + 1)]);
        triangles.push([last, at(down - 1, x + 1), at(down - 1, x)]);
        for y in 1..down - 1 {
            triangles.push([at(y, x), at(y + 1, x), at(y + 1, x + 1)]);
            triangles.push([at(y, x), at(y + 1, x + 1), at(y, x + 1)]);
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

/// A torus with waves. Near the top, a plane cuts it into many small islands
/// and one face with a hole.
fn wavy_torus(around: u32, across: u32) -> Mesh {
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for y in 0..across {
        for x in 0..around {
            let a = f64::from(x) / f64::from(around) * std::f64::consts::TAU;
            let b = f64::from(y) / f64::from(across) * std::f64::consts::TAU;
            let r = 0.35 + 0.05 * (40.0 * a).sin() * (12.0 * b).sin();
            let far = 1.0 + r * b.cos();
            vertices.push([far * a.cos(), far * a.sin(), r * b.sin()].map(|v| v as f32));
            let at = |y: u32, x: u32| y % across * around + x % around;
            let [i, j, k, l] = [at(y, x), at(y, x + 1), at(y + 1, x), at(y + 1, x + 1)];
            triangles.extend([[i, j, l], [i, l, k]]);
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

/// Both halves are closed, and together they are as large as the mesh.
/// Returns them, and how many of their triangles have no area.
fn closed_halves(mesh: &Mesh, plane: SlicePlane) -> (Vec<Mesh>, usize) {
    let options = PlaneSplitOptions {
        cap: true,
        slice: SliceOptions {
            tolerance: crater::plane_split_tolerance(mesh),
            ..Default::default()
        },
        ..Default::default()
    };
    let split = crater::split_mesh_by_plane_keeping_flat(mesh, plane, options).unwrap();
    let halves = [split.negative.mesh, split.positive.mesh];
    let halves = halves.into_iter().flatten().collect::<Vec<_>>();
    let mut volume = 0.0;
    let mut flat = 0;
    for half in &halves {
        let topology = half.topology_report();
        assert_eq!(
            (
                topology.boundary_edges,
                topology.non_manifold_edges,
                topology.orientation_conflicts
            ),
            (0, 0, 0),
        );
        volume += topology.signed_volume;
        let corner = |i: u32| half.vertices()[i as usize].map(f64::from);
        for triangle in half.triangles() {
            let [a, b, c] = triangle.map(corner);
            let u: [f64; 3] = std::array::from_fn(|i| b[i] - a[i]);
            let v: [f64; 3] = std::array::from_fn(|i| c[i] - a[i]);
            let area = (0..3)
                .map(|i| {
                    (u[(i + 1) % 3] * v[(i + 2) % 3] - u[(i + 2) % 3] * v[(i + 1) % 3]).powi(2)
                })
                .sum::<f64>()
                .sqrt();
            flat += usize::from(area < 1.0e-12);
        }
    }
    let whole = mesh.topology_report().signed_volume;
    assert!(
        (volume - whole).abs() < 1.0e-5 * whole.abs(),
        "{volume} instead of {whole}"
    );
    (halves, flat)
}

#[test]
fn planes_through_vertices_leave_no_flat_triangles() {
    for mesh in [
        latitude_sphere(64, 32),
        latitude_sphere(176, 89),
        wavy_torus(176, 88),
    ] {
        for normal in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
            let plane = SlicePlane::from_point_normal([0.0; 3], normal).unwrap();
            let (halves, flat) = closed_halves(&mesh, plane);
            assert_eq!((halves.len(), flat), (2, 0), "{normal:?}");
        }
    }
}

#[test]
fn outlines_of_a_cut_can_meet_in_points() {
    let plane = SlicePlane::from_point_normal([0.0, 0.0, 0.35], [0.0, 0.0, 1.0]).unwrap();
    for mesh in [wavy_torus(176, 88), wavy_torus(704, 352)] {
        let (halves, flat) = closed_halves(&mesh, plane);
        assert_eq!((halves.len(), flat), (2, 0));
    }
}

#[test]
fn halves_can_be_cut_again_through_the_same_point() {
    let mut parts = vec![latitude_sphere(64, 32)];
    let normals = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    for normal in normals {
        let plane = SlicePlane::from_point_normal([0.0; 3], normal).unwrap();
        let (next, flat): (Vec<_>, Vec<_>) =
            parts.iter().map(|part| closed_halves(part, plane)).unzip();
        parts = next.into_iter().flatten().collect();
        println!(
            "{normal:?}: {} parts, {} flat",
            parts.len(),
            flat.iter().sum::<usize>()
        );
    }
}

#[test]
fn a_cut_face_can_have_holes_and_many_islands() {
    let mesh = wavy_torus(704, 352);
    let plane = SlicePlane::from_point_normal([0.0, 0.0, 0.345], [0.0, 0.0, 1.0]).unwrap();
    let start = std::time::Instant::now();
    split_mesh_by_plane(&mesh, plane, PlaneSplitOptions::default()).unwrap();
    let open = start.elapsed();
    let start = std::time::Instant::now();
    let (halves, flat) = closed_halves(&mesh, plane);
    println!("open {open:?}, closed {:?}, {flat} flat", start.elapsed());
    assert_eq!(halves.len(), 2);
}

#[test]
fn a_long_outline_gets_its_cap_quickly() {
    let mesh = latitude_sphere(4096, 33);
    let plane = SlicePlane::from_point_normal([0.0, 0.01, 0.0], [0.0, 1.0, 0.0]).unwrap();
    let options = PlaneSplitOptions {
        cap: true,
        ..Default::default()
    };
    let start = std::time::Instant::now();
    let split = split_mesh_by_plane(&mesh, plane, options).unwrap();
    println!("strict {:?}", start.elapsed());
    for side in [split.negative, split.positive] {
        assert!(side.mesh.unwrap().topology_report().is_closed_manifold());
    }
}
