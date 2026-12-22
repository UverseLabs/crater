use std::collections::BTreeSet;
use std::hint::black_box;
use std::time::{Duration, Instant};

use approx::assert_abs_diff_eq;
use crater::{
    ArrangedMesh, ArrangementError, ArrangementLimits, ArrangementOptions,
    ArrangementTriangleProvenance, ArrangementVertexOccurrence, CollisionBroadPhase,
    EmbeddedIntersectionSource, IntersectionError, Mat4, Mesh, MeshAttributes, MeshCollider,
    MeshInstance, MeshSubdivisionOptions, Quat, SelfCollisionFilter, TriangleContactKind,
    TrianglePair, Vec3, arrange_mesh_intersection, primitives,
};

fn triangle(vertices: [[f32; 3]; 3]) -> Mesh {
    Mesh::new(vertices.to_vec(), vec![[0, 1, 2]]).unwrap()
}

fn crossing_triangles() -> (Mesh, Mesh) {
    (
        triangle([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]]),
        triangle([[0.0, -0.5, -1.0], [0.0, -0.5, 1.0], [0.0, 0.8, 0.0]]),
    )
}

fn horizontal_plane(size: f32) -> Mesh {
    Mesh::new(
        vec![
            [-size, -size, 0.0],
            [size, -size, 0.0],
            [size, size, 0.0],
            [-size, size, 0.0],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )
    .unwrap()
}

fn attributed(mesh: &Mesh, material: u32) -> Mesh {
    let vertex_count = mesh.vertex_count();
    Mesh::new_with_attributes(
        mesh.vertices().to_vec(),
        mesh.triangles().to_vec(),
        MeshAttributes {
            normals: Some(vec![[0.0, 0.0, 1.0]; vertex_count]),
            tangents: Some(vec![[1.0, 0.0, 0.0, 1.0]; vertex_count]),
            tex_coords_0: Some(
                mesh.vertices()
                    .iter()
                    .map(|position| [position[0] * 0.25 + 0.5, position[1] * 0.25 + 0.5])
                    .collect(),
            ),
            colors_0: Some(
                (0..vertex_count)
                    .map(|vertex| [vertex as f32 / vertex_count as f32, 0.25, 0.75, 1.0])
                    .collect(),
            ),
        },
        Some(vec![material; mesh.triangle_count()]),
    )
    .unwrap()
}

fn arrange(a: &Mesh, b: &Mesh, options: ArrangementOptions) -> crater::BinaryMeshArrangement {
    arrange_mesh_intersection(MeshInstance::new(a), MeshInstance::new(b), options).unwrap()
}

fn assert_source_prefix(arranged: &ArrangedMesh, source: &Mesh, transform: Mat4) {
    assert!(arranged.mesh.vertex_count() >= source.vertex_count());
    for (output, &source_position) in arranged
        .mesh
        .vertices()
        .iter()
        .zip(source.vertices())
        .take(source.vertex_count())
    {
        let expected = transform
            .transform_point3(Vec3::from(source_position))
            .to_array();
        assert_eq!(*output, expected);
    }
    for (vertex, occurrences) in arranged
        .vertex_provenance
        .iter()
        .take(source.vertex_count())
        .enumerate()
    {
        assert!(
            occurrences.contains(&ArrangementVertexOccurrence::SourceVertex {
                vertex: vertex as u32,
            })
        );
    }
}

fn assert_triangle_provenance(arranged: &ArrangedMesh, source: &Mesh) {
    assert_eq!(
        arranged.triangle_provenance.len(),
        arranged.mesh.triangle_count()
    );
    assert!(arranged.triangle_provenance.iter().all(|provenance| {
        (provenance.source_triangle as usize) < source.triangle_count()
            && provenance.material_id
                == source
                    .triangle_materials()
                    .map(|materials| materials[provenance.source_triangle as usize])
    }));
    if let Some(materials) = arranged.mesh.triangle_materials() {
        assert_eq!(materials.len(), arranged.mesh.triangle_count());
        for (&material, provenance) in materials.iter().zip(&arranged.triangle_provenance) {
            assert_eq!(Some(material), provenance.material_id);
        }
    }
}

fn contact_pair(source: EmbeddedIntersectionSource) -> Option<TrianglePair> {
    match source {
        EmbeddedIntersectionSource::Contact { pair, .. }
        | EmbeddedIntersectionSource::CoplanarOverlapVertex { pair, .. }
        | EmbeddedIntersectionSource::CoplanarOverlapEdge { pair, .. } => Some(pair),
    }
}

#[test]
fn no_contact_is_source_exact_and_keeps_the_complete_vertex_prefix() {
    let base = Mesh::new_with_attributes(
        vec![
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [17.0, 19.0, 23.0],
        ],
        vec![[0, 1, 2]],
        MeshAttributes {
            normals: Some(vec![[0.0, 0.0, 1.0]; 4]),
            tangents: Some(vec![[1.0, 0.0, 0.0, 1.0]; 4]),
            tex_coords_0: Some(vec![[0.0, 0.0], [1.0, 0.0], [0.5, 1.0], [0.25, 0.75]]),
            colors_0: Some(vec![[1.0, 0.5, 0.25, 1.0]; 4]),
        },
        Some(vec![41]),
    )
    .unwrap();
    let distant = triangle([[-1.0, -1.0, 10.0], [1.0, -1.0, 10.0], [0.0, 1.0, 10.0]]);

    let result = arrange(&base, &distant, ArrangementOptions::default());

    assert_eq!(result.a.mesh, base);
    assert_eq!(result.b.mesh, distant);
    assert_source_prefix(&result.a, &base, Mat4::IDENTITY);
    assert_source_prefix(&result.b, &distant, Mat4::IDENTITY);
    assert_eq!(
        result.a.triangle_provenance,
        vec![ArrangementTriangleProvenance {
            source_triangle: 0,
            material_id: Some(41),
        }]
    );
    assert!(result.a.intersection_points.is_empty());
    assert!(result.a.intersection_edges.is_empty());
    assert!(result.b.intersection_points.is_empty());
    assert!(result.b.intersection_edges.is_empty());
    assert_eq!(result.diagnostics.output_vertices_a, base.vertex_count());
    assert_eq!(result.diagnostics.output_triangles_a, base.triangle_count());
}

#[test]
fn cube_plane_transverse_curve_is_embedded_in_both_operands() {
    let cube = primitives::cube(2.0).unwrap();
    let plane = horizontal_plane(2.0);

    let result = arrange(&cube, &plane, ArrangementOptions::default());

    assert_source_prefix(&result.a, &cube, Mat4::IDENTITY);
    assert_source_prefix(&result.b, &plane, Mat4::IDENTITY);
    assert!(result.a.mesh.triangle_count() > cube.triangle_count());
    assert!(result.b.mesh.triangle_count() > plane.triangle_count());
    assert!(!result.a.intersection_edges.is_empty());
    assert!(!result.b.intersection_edges.is_empty());
    assert_triangle_provenance(&result.a, &cube);
    assert_triangle_provenance(&result.b, &plane);

    for arranged in [&result.a, &result.b] {
        for edge in &arranged.intersection_edges {
            assert!(edge.sources.iter().all(|source| matches!(
                source,
                EmbeddedIntersectionSource::Contact {
                    kind: TriangleContactKind::Segment,
                    ..
                }
            )));
            for &vertex in &edge.vertices {
                assert_abs_diff_eq!(
                    arranged.mesh.vertices()[vertex as usize][2],
                    0.0,
                    epsilon = 1.0e-6
                );
            }
        }
    }
    let pairs_a = result
        .a
        .intersection_edges
        .iter()
        .flat_map(|edge| edge.sources.iter().copied().filter_map(contact_pair))
        .collect::<BTreeSet<_>>();
    let pairs_b = result
        .b
        .intersection_edges
        .iter()
        .flat_map(|edge| edge.sources.iter().copied().filter_map(contact_pair))
        .collect::<BTreeSet<_>>();
    assert_eq!(pairs_a, pairs_b);
}

#[test]
fn dense_curved_arrangement_remains_closed_and_volume_preserving() {
    let a = primitives::uv_sphere(1.0, 96, 48).unwrap();
    let b = primitives::uv_sphere(0.72, 80, 40).unwrap();
    let transform = Mat4::from_rotation_translation(
        Quat::from_rotation_y(0.13) * Quat::from_rotation_x(-0.09),
        Vec3::new(0.52, 0.03, -0.04),
    );
    let result = arrange_mesh_intersection(
        MeshInstance::new(&a),
        MeshInstance::with_transform(&b, transform),
        ArrangementOptions::default(),
    )
    .unwrap();

    for (arranged, source) in [(&result.a, &a), (&result.b, &b)] {
        let topology = arranged.mesh.topology_report();
        assert!(topology.is_closed_manifold(), "{topology:?}");
        assert_eq!(topology.orientation_conflicts, 0);
        assert_abs_diff_eq!(
            crater::signed_volume(&arranged.mesh),
            crater::signed_volume(source),
            epsilon = 2.0e-5
        );
    }
}

#[test]
fn isolated_transverse_point_is_a_vertex_not_a_fake_edge() {
    let a = triangle([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]]);
    let tangent = triangle([[0.0, 0.0, 0.0], [0.0, -0.5, 1.0], [0.0, 0.5, 1.0]]);

    let result = arrange(&a, &tangent, ArrangementOptions::default());

    assert_eq!(result.a.intersection_points.len(), 1);
    assert_eq!(result.b.intersection_points.len(), 1);
    assert!(result.a.intersection_edges.is_empty());
    assert!(result.b.intersection_edges.is_empty());
    let point_a = &result.a.intersection_points[0];
    let point_b = &result.b.intersection_points[0];
    assert_eq!(result.a.mesh.vertices()[point_a.vertex as usize], [0.0; 3]);
    assert_eq!(result.b.mesh.vertices()[point_b.vertex as usize], [0.0; 3]);
    assert!(point_a.sources.iter().all(|source| matches!(
        source,
        EmbeddedIntersectionSource::Contact {
            kind: TriangleContactKind::Point,
            ..
        }
    )));
    assert!(result.a.mesh.triangle_count() > a.triangle_count());
}

#[test]
fn positive_area_coplanar_overlap_embeds_its_boundary() {
    let outer = triangle([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]);
    let inner = triangle([[0.4, 0.4, 0.0], [1.4, 0.4, 0.0], [0.4, 1.4, 0.0]]);

    let result = arrange(&outer, &inner, ArrangementOptions::default());

    assert_eq!(result.a.intersection_edges.len(), 3);
    assert_eq!(result.b.intersection_edges.len(), 3);
    assert!(result.a.mesh.triangle_count() > outer.triangle_count());
    for arranged in [&result.a, &result.b] {
        let overlap_edges = arranged
            .intersection_edges
            .iter()
            .flat_map(|edge| edge.sources.iter())
            .filter(|source| {
                matches!(
                    source,
                    EmbeddedIntersectionSource::CoplanarOverlapEdge { .. }
                )
            })
            .count();
        assert_eq!(overlap_edges, 3);
        assert!(arranged.intersection_points.iter().all(|point| {
            point.sources.iter().all(|source| {
                matches!(
                    source,
                    EmbeddedIntersectionSource::CoplanarOverlapVertex { .. }
                        | EmbeddedIntersectionSource::CoplanarOverlapEdge { .. }
                )
            })
        }));
    }
}

#[test]
fn touched_non_manifold_edge_fan_shares_one_embedded_vertex() {
    let fan = Mesh::new(
        vec![
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    )
    .unwrap();
    assert_eq!(fan.topology_report().non_manifold_edges, 1);
    let cutter = triangle([[0.0, -2.0, -2.0], [0.0, 2.0, -2.0], [0.0, 0.0, 2.0]]);

    let result = arrange(&fan, &cutter, ArrangementOptions::default());

    let midpoint_vertices = result
        .a
        .mesh
        .vertices()
        .iter()
        .enumerate()
        .filter_map(|(vertex, &position)| (position == [0.0; 3]).then_some(vertex as u32))
        .collect::<Vec<_>>();
    assert_eq!(midpoint_vertices.len(), 1);
    let midpoint = midpoint_vertices[0];
    let source_triangles = result
        .a
        .mesh
        .triangles()
        .iter()
        .zip(&result.a.triangle_provenance)
        .filter_map(|(triangle, provenance)| {
            triangle
                .contains(&midpoint)
                .then_some(provenance.source_triangle)
        })
        .collect::<BTreeSet<_>>();
    assert_eq!(source_triangles, BTreeSet::from([0, 1, 2]));
    assert!(result.a.mesh.topology_report().non_manifold_edges >= 1);
}

#[test]
fn disconnected_coincident_soup_facets_are_not_welded() {
    let duplicate_soup = Mesh::new(
        vec![
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )
    .unwrap();
    let cutter = triangle([[0.0, -0.5, -1.0], [0.0, -0.5, 1.0], [0.0, 0.8, 0.0]]);

    let result = arrange(&duplicate_soup, &cutter, ArrangementOptions::default());
    let vertices_for_source = |source_triangle| {
        result
            .a
            .intersection_edges
            .iter()
            .filter(|edge| {
                edge.sources.iter().any(|source| {
                    matches!(
                        source,
                        EmbeddedIntersectionSource::Contact {
                            pair: TrianglePair { triangle_a, .. },
                            ..
                        } if *triangle_a == source_triangle
                    )
                })
            })
            .flat_map(|edge| edge.vertices)
            .collect::<BTreeSet<_>>()
    };
    let first = vertices_for_source(0);
    let second = vertices_for_source(1);
    assert!(!first.is_empty());
    assert!(!second.is_empty());
    assert!(first.is_disjoint(&second));
    let positions = |vertices: &BTreeSet<u32>| {
        let mut positions = vertices
            .iter()
            .map(|&vertex| result.a.mesh.vertices()[vertex as usize].map(f32::to_bits))
            .collect::<Vec<_>>();
        positions.sort_unstable();
        positions
    };
    assert_eq!(positions(&first), positions(&second));
}

#[test]
fn self_arrangement_reports_exact_equivalence_without_welding_coincident_soup_facets() {
    let duplicate_soup = Mesh::new(
        vec![
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )
    .unwrap();

    let result = MeshCollider::new(&duplicate_soup)
        .arrange_self_intersection(Mat4::IDENTITY, ArrangementOptions::default())
        .unwrap();

    assert_source_prefix(&result.arranged, &duplicate_soup, Mat4::IDENTITY);
    assert_eq!(result.arranged.mesh.vertex_count(), 6);
    let descendant_vertices = |source_triangle| {
        result
            .arranged
            .mesh
            .triangles()
            .iter()
            .zip(&result.arranged.triangle_provenance)
            .filter(|(_, provenance)| provenance.source_triangle == source_triangle)
            .flat_map(|(triangle, _)| *triangle)
            .collect::<BTreeSet<_>>()
    };
    let first = descendant_vertices(0);
    let second = descendant_vertices(1);
    assert_eq!(first, BTreeSet::from([0, 1, 2]));
    assert_eq!(second, BTreeSet::from([3, 4, 5]));
    assert!(first.is_disjoint(&second));
    assert_eq!(
        result.contact_vertex_equivalence,
        vec![vec![0, 3], vec![1, 4], vec![2, 5]]
    );
}

#[test]
fn transformed_attributes_and_materials_are_preserved_and_interpolated() {
    let (plain_a, plain_b) = crossing_triangles();
    let a = attributed(&plain_a, 11);
    let b = attributed(&plain_b, 29);
    let reflection = Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));

    let result = arrange_mesh_intersection(
        MeshInstance::with_transform(&a, reflection),
        MeshInstance::new(&b),
        ArrangementOptions::default(),
    )
    .unwrap();

    assert_source_prefix(&result.a, &a, reflection);
    assert_triangle_provenance(&result.a, &a);
    assert_triangle_provenance(&result.b, &b);
    for arranged in [&result.a, &result.b] {
        let attributes = arranged.mesh.attributes();
        assert_eq!(
            attributes.normals.as_ref().unwrap().len(),
            arranged.mesh.vertex_count()
        );
        assert_eq!(
            attributes.tangents.as_ref().unwrap().len(),
            arranged.mesh.vertex_count()
        );
        assert_eq!(
            attributes.tex_coords_0.as_ref().unwrap().len(),
            arranged.mesh.vertex_count()
        );
        assert_eq!(
            attributes.colors_0.as_ref().unwrap().len(),
            arranged.mesh.vertex_count()
        );
        assert!(
            attributes
                .normals
                .as_ref()
                .unwrap()
                .iter()
                .all(|normal| { (Vec3::from(*normal).length() - 1.0).abs() <= 1.0e-6 })
        );
    }
    assert_eq!(
        result.a.mesh.attributes().tangents.as_ref().unwrap()[0],
        [-1.0, 0.0, 0.0, -1.0]
    );
    assert!(
        result
            .a
            .triangle_provenance
            .iter()
            .all(|entry| entry.material_id == Some(11))
    );
    assert!(
        result
            .b
            .triangle_provenance
            .iter()
            .all(|entry| entry.material_id == Some(29))
    );
}

#[test]
fn extreme_uniform_instance_scales_preserve_nonzero_direction_channels() {
    let source = attributed(
        &triangle([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]]),
        7,
    );
    let distant = triangle([[-1.0, -1.0, 10.0], [1.0, -1.0, 10.0], [0.0, 1.0, 10.0]]);
    for scale in [f32::from_bits(1), 1.0e38] {
        let transform = Mat4::from_scale(Vec3::splat(scale));
        let result = arrange_mesh_intersection(
            MeshInstance::with_transform(&source, transform),
            MeshInstance::new(&distant),
            ArrangementOptions::default(),
        )
        .unwrap();
        let attributes = result.a.mesh.attributes();
        assert!(attributes.normals.as_ref().unwrap().iter().all(|normal| {
            normal.iter().all(|component| component.is_finite())
                && (Vec3::from(*normal).length() - 1.0).abs() <= 1.0e-6
        }));
        assert!(attributes.tangents.as_ref().unwrap().iter().all(|tangent| {
            tangent.iter().all(|component| component.is_finite())
                && (Vec3::new(tangent[0], tangent[1], tangent[2]).length() - 1.0).abs() <= 1.0e-6
        }));
        assert_eq!(
            result.a.mesh.topology_report().degenerate_triangles,
            source.topology_report().degenerate_triangles
        );
    }
}

#[test]
fn binary_arrangement_is_exactly_deterministic_across_search_and_threads() {
    let cube = primitives::cube(2.0).unwrap();
    let plane = horizontal_plane(2.0);
    let run = |broad_phase| {
        arrange(
            &cube,
            &plane,
            ArrangementOptions {
                intersection: crater::IntersectionOptions {
                    broad_phase,
                    ..crater::IntersectionOptions::default()
                },
                ..ArrangementOptions::default()
            },
        )
    };

    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| run(CollisionBroadPhase::Bvh));
    let four = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| run(CollisionBroadPhase::Bvh));
    let reference = run(CollisionBroadPhase::BruteForce);
    assert_eq!(one, four);
    assert_eq!(one, reference);
}

#[test]
fn each_arrangement_resource_family_returns_a_typed_limit_error() {
    let (a, b) = crossing_triangles();

    let error = arrange_mesh_intersection(
        MeshInstance::new(&a),
        MeshInstance::new(&b),
        ArrangementOptions {
            limits: ArrangementLimits {
                max_constraint_references: 0,
                ..ArrangementLimits::default()
            },
            ..ArrangementOptions::default()
        },
    )
    .unwrap_err();
    assert!(matches!(
        error,
        ArrangementError::LimitExceeded {
            resource: "constraint references",
            limit: 0,
            ..
        }
    ));

    let error = arrange_mesh_intersection(
        MeshInstance::new(&a),
        MeshInstance::new(&b),
        ArrangementOptions {
            limits: ArrangementLimits {
                max_planar_pair_tests: 0,
                ..ArrangementLimits::default()
            },
            ..ArrangementOptions::default()
        },
    )
    .unwrap_err();
    assert!(matches!(
        error,
        ArrangementError::WorkLimitExceeded { limit: 0, .. }
    ));

    let error = arrange_mesh_intersection(
        MeshInstance::new(&a),
        MeshInstance::new(&b),
        ArrangementOptions {
            limits: ArrangementLimits {
                max_output_triangles_per_operand: 1,
                ..ArrangementLimits::default()
            },
            ..ArrangementOptions::default()
        },
    )
    .unwrap_err();
    assert!(matches!(
        error,
        ArrangementError::LimitExceeded {
            resource: "output triangles per operand",
            limit: 1,
            ..
        }
    ));

    let distant = triangle([[-1.0, -1.0, 10.0], [1.0, -1.0, 10.0], [0.0, 1.0, 10.0]]);
    let error = arrange_mesh_intersection(
        MeshInstance::new(&a),
        MeshInstance::new(&distant),
        ArrangementOptions {
            limits: ArrangementLimits {
                max_workspace_bytes_per_operand: 0,
                ..ArrangementLimits::default()
            },
            ..ArrangementOptions::default()
        },
    )
    .unwrap_err();
    assert!(matches!(
        error,
        ArrangementError::LimitExceeded {
            resource: "workspace bytes per operand",
            limit: 0,
            ..
        }
    ));

    let error = arrange_mesh_intersection(
        MeshInstance::new(&a),
        MeshInstance::new(&b),
        ArrangementOptions {
            intersection: crater::IntersectionOptions {
                limits: crater::IntersectionLimits {
                    max_contacts: 0,
                    ..crater::IntersectionLimits::default()
                },
                ..crater::IntersectionOptions::default()
            },
            ..ArrangementOptions::default()
        },
    )
    .unwrap_err();
    assert!(matches!(
        error,
        ArrangementError::Intersection(IntersectionError::LimitExceeded {
            resource: "triangle contacts",
            limit: 0,
            ..
        })
    ));

    let mut vertices = a.vertices().to_vec();
    let offset = vertices.len() as u32;
    vertices.extend_from_slice(b.vertices());
    let soup = Mesh::new(
        vertices,
        a.triangles()
            .iter()
            .copied()
            .chain(
                b.triangles()
                    .iter()
                    .map(|triangle| triangle.map(|vertex| vertex + offset)),
            )
            .collect(),
    )
    .unwrap();
    let provenance_limit = 100;
    let error = MeshCollider::new(&soup)
        .arrange_self_intersection(
            Mat4::IDENTITY,
            ArrangementOptions {
                intersection: crater::IntersectionOptions {
                    self_collision: SelfCollisionFilter::DistinctTriangles,
                    ..crater::IntersectionOptions::default()
                },
                limits: ArrangementLimits {
                    max_provenance_records_per_operand: provenance_limit,
                    ..ArrangementLimits::default()
                },
            },
        )
        .unwrap_err();
    assert!(
        matches!(
        &error,
        ArrangementError::LimitExceeded {
            resource: "provenance records per operand",
            required,
            limit,
        } if required > limit && *limit == provenance_limit
        ),
        "unexpected self-equivalence provenance error: {error:?}"
    );
}

#[test]
fn prepared_and_one_shot_binary_arrangements_are_exactly_equal() {
    let cube = primitives::cube(2.0).unwrap();
    let plane = horizontal_plane(2.0);
    let transform = Mat4::from_rotation_z(0.17);
    let expected = arrange_mesh_intersection(
        MeshInstance::new(&cube),
        MeshInstance::with_transform(&plane, transform),
        ArrangementOptions::default(),
    )
    .unwrap();

    let collider_a = MeshCollider::new(&cube);
    let collider_b = MeshCollider::new(&plane);
    let prepared = collider_a
        .identity()
        .arrange_intersection(
            collider_b.instance(transform).unwrap(),
            ArrangementOptions::default(),
        )
        .unwrap();

    assert_eq!(prepared, expected);
}

#[test]
fn coincident_world_f32_cuts_share_output_vertices_and_edge_on_each_sheet() {
    let a = triangle([[-32.0, -32.0, 0.0], [32.0, -32.0, 0.0], [0.0, 32.0, 0.0]]);
    let b = Mesh::new(
        vec![
            [1.0, -10.0, -10.0],
            [1.0, 10.0, -10.0],
            [1.0, 0.0, 10.0],
            [2.0, -10.0, -10.0],
            [2.0, 10.0, -10.0],
            [2.0, 0.0, 10.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )
    .unwrap();
    let a = attributed(&a, 41);
    let b = attributed(&b, 73);
    let transform = Mat4::from_translation(Vec3::new(1.0e8, 0.0, 0.0));

    let result = arrange_mesh_intersection(
        MeshInstance::with_transform(&a, transform),
        MeshInstance::with_transform(&b, transform),
        ArrangementOptions::default(),
    )
    .unwrap();

    for (arranged, source) in [(&result.a, &a), (&result.b, &b)] {
        assert_source_prefix(arranged, source, transform);
        assert_triangle_provenance(arranged, source);
        assert_eq!(arranged.mesh.topology_report().degenerate_triangles, 0);
        for edge in &arranged.intersection_edges {
            assert!(arranged.mesh.triangles().iter().any(|triangle|
                edge.vertices.iter().all(|vertex| triangle.contains(vertex))));
        }
    }
    // A carries both cuts on one sheet. B has two disconnected source facets.
    assert_eq!(result.a.intersection_points.len(), 2);
    assert_eq!(result.a.intersection_edges.len(), 1);
    assert_eq!(result.a.mesh.vertex_count(), a.vertex_count() + 2);
    assert_eq!(result.a.intersection_edges[0].sources.len(), 2);
    assert!(result.a.intersection_points.iter().all(|point| point.sources.len() == 2));
    assert_eq!(result.b.intersection_points.len(), 4);
    assert_eq!(result.b.intersection_edges.len(), 2);
}

#[test]
fn exact_segment_rounded_to_one_point_keeps_its_contact_source() {
    let a = triangle([[-32.0, -32.0, 0.0], [32.0, -32.0, 0.0], [0.0, 32.0, 0.0]]);
    let b = triangle([[-32.0, 0.0, -100.0], [32.0, 0.0, -100.0], [0.0, 0.0, 1.0]]);
    let transform = Mat4::from_translation(Vec3::new(1.0e8, 0.0, 0.0));
    let result = arrange_mesh_intersection(
        MeshInstance::with_transform(&a, transform),
        MeshInstance::with_transform(&b, transform),
        ArrangementOptions::default(),
    ).unwrap();
    for arranged in [&result.a, &result.b] {
        assert!(arranged.intersection_edges.is_empty());
        assert_eq!(arranged.intersection_points.len(), 1);
        let point = &arranged.intersection_points[0];
        assert_eq!(arranged.mesh.vertices()[point.vertex as usize], [1.0e8, 0.0, 0.0]);
        assert_eq!(point.sources, [EmbeddedIntersectionSource::Contact {
            pair: TrianglePair { triangle_a: 0, triangle_b: 0 },
            kind: TriangleContactKind::Segment,
        }]);
        assert_eq!(arranged.mesh.topology_report().degenerate_triangles, 0);
    }
}

#[test]
fn self_intersection_arranges_one_mesh_with_both_source_roles() {
    let (a, b) = crossing_triangles();
    let mut vertices = a.vertices().to_vec();
    let offset = vertices.len() as u32;
    vertices.extend_from_slice(b.vertices());
    let mut triangles = a.triangles().to_vec();
    triangles.extend(
        b.triangles()
            .iter()
            .map(|triangle| triangle.map(|vertex| vertex + offset)),
    );
    let soup = Mesh::new(vertices, triangles).unwrap();
    let collider = MeshCollider::new(&soup);

    let result = collider
        .arrange_self_intersection(
            Mat4::IDENTITY,
            ArrangementOptions {
                intersection: crater::IntersectionOptions {
                    self_collision: SelfCollisionFilter::DistinctTriangles,
                    ..crater::IntersectionOptions::default()
                },
                ..ArrangementOptions::default()
            },
        )
        .unwrap();

    assert_source_prefix(&result.arranged, &soup, Mat4::IDENTITY);
    assert!(result.arranged.mesh.triangle_count() > soup.triangle_count());
    assert!(!result.arranged.intersection_edges.is_empty());
    assert!(result.arranged.intersection_edges.iter().all(|edge| {
        edge.sources.iter().any(|source| {
            matches!(
                source,
                EmbeddedIntersectionSource::Contact {
                    pair: TrianglePair {
                        triangle_a: 0,
                        triangle_b: 1,
                    },
                    kind: TriangleContactKind::Segment,
                }
            )
        })
    }));
    let curve_edges = result
        .arranged
        .intersection_edges
        .iter()
        .filter(|edge| {
            edge.sources.iter().any(|source| {
                matches!(
                    source,
                    EmbeddedIntersectionSource::Contact {
                        pair: TrianglePair {
                            triangle_a: 0,
                            triangle_b: 1,
                        },
                        kind: TriangleContactKind::Segment,
                    }
                )
            })
        })
        .collect::<Vec<_>>();
    assert_eq!(
        curve_edges.len(),
        2,
        "each source sheet keeps its curve copy"
    );
    let first_vertices = BTreeSet::from(curve_edges[0].vertices);
    let second_vertices = BTreeSet::from(curve_edges[1].vertices);
    assert!(first_vertices.is_disjoint(&second_vertices));
    let edge_positions = |edge: &crater::EmbeddedIntersectionEdge| {
        let mut positions = edge
            .vertices
            .map(|vertex| result.arranged.mesh.vertices()[vertex as usize].map(f32::to_bits));
        positions.sort_unstable();
        positions
    };
    assert_eq!(
        edge_positions(curve_edges[0]),
        edge_positions(curve_edges[1])
    );
    assert_eq!(result.contact_vertex_equivalence.len(), 2);
    let curve_vertices = first_vertices
        .union(&second_vertices)
        .copied()
        .collect::<BTreeSet<_>>();
    let equivalent_vertices = result
        .contact_vertex_equivalence
        .iter()
        .flatten()
        .copied()
        .collect::<BTreeSet<_>>();
    assert_eq!(equivalent_vertices, curve_vertices);
    for group in &result.contact_vertex_equivalence {
        assert_eq!(group.len(), 2);
        assert_eq!(
            result.arranged.mesh.vertices()[group[0] as usize],
            result.arranged.mesh.vertices()[group[1] as usize]
        );
        assert_eq!(
            usize::from(first_vertices.contains(&group[0]))
                + usize::from(first_vertices.contains(&group[1])),
            1
        );
        assert_eq!(
            usize::from(second_vertices.contains(&group[0]))
                + usize::from(second_vertices.contains(&group[1])),
            1
        );
    }
    let source_endpoint = offset + 2;
    let source_endpoint_group = result
        .contact_vertex_equivalence
        .iter()
        .find(|group| group.contains(&source_endpoint))
        .expect("the source-corner endpoint must retain its cross-sheet equivalence");
    assert!(
        source_endpoint_group
            .iter()
            .any(|&vertex| { vertex != source_endpoint && vertex as usize >= soup.vertex_count() })
    );
    assert_eq!(result.diagnostics.source_triangles_a, 2);
    assert_eq!(result.diagnostics.source_triangles_b, 0);
}

#[test]
fn self_arrangement_keeps_a_cut_connected_across_a_shared_indexed_edge() {
    let mesh = Mesh::new(
        vec![
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [-1.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, -2.0, -1.0],
            [0.0, 2.0, -1.0],
            [0.0, 0.0, 1.0],
        ],
        // The cutter ID sits between the two edge-adjacent sheet facets, so
        // their ordered self-collision roles are intentionally opposite.
        vec![[0, 1, 2], [4, 5, 6], [1, 3, 2]],
    )
    .unwrap();
    let result = MeshCollider::new(&mesh)
        .arrange_self_intersection(Mat4::IDENTITY, ArrangementOptions::default())
        .unwrap();
    let descendant_vertices = |source_triangle: u32| {
        result
            .arranged
            .mesh
            .triangles()
            .iter()
            .zip(&result.arranged.triangle_provenance)
            .filter(|(_, provenance)| provenance.source_triangle == source_triangle)
            .flat_map(|(triangle, _)| *triangle)
            .collect::<BTreeSet<_>>()
    };
    let left = descendant_vertices(0);
    let right = descendant_vertices(2);
    let shared_cut_vertices = left
        .intersection(&right)
        .copied()
        .filter(|&vertex| result.arranged.mesh.vertices()[vertex as usize] == [0.0, 0.0, 0.0])
        .collect::<Vec<_>>();

    assert_eq!(shared_cut_vertices.len(), 1);
    let cut_vertex = shared_cut_vertices[0];
    let horizontal_incidents = result
        .arranged
        .mesh
        .triangles()
        .iter()
        .zip(&result.arranged.triangle_provenance)
        .filter(|(triangle, provenance)| {
            matches!(provenance.source_triangle, 0 | 2) && triangle.contains(&cut_vertex)
        })
        .count();
    assert!(horizontal_incidents >= 4);
}

fn distribution(mut samples: Vec<Duration>) -> (Duration, Duration, Duration, Duration) {
    samples.sort_unstable();
    let median = samples[samples.len() / 2];
    let percentile = |numerator: usize| {
        let index = (samples.len() * numerator).div_ceil(100).saturating_sub(1);
        samples[index.min(samples.len() - 1)]
    };
    let mut deviations = samples
        .iter()
        .map(|sample| sample.abs_diff(median))
        .collect::<Vec<_>>();
    deviations.sort_unstable();
    (
        median,
        percentile(95),
        percentile(99),
        deviations[deviations.len() / 2],
    )
}

#[test]
#[ignore = "manual release A/B benchmark"]
fn prepared_arrangement_ab_avoids_rebuilding_static_acceleration() {
    let mut a = primitives::cube(2.0).unwrap();
    for _ in 0..6 {
        a = a
            .subdivided(MeshSubdivisionOptions::default())
            .unwrap()
            .mesh;
    }
    let b = a.clone();
    let transform = Mat4::from_rotation_translation(
        Quat::from_rotation_x(0.19) * Quat::from_rotation_y(-0.27),
        Vec3::new(0.31, -0.17, 0.13),
    );
    let options = ArrangementOptions::default();
    let collider_a = MeshCollider::new(&a);
    let collider_b = MeshCollider::new(&b);
    let prepared_a = collider_a.identity();
    let prepared_b = collider_b.instance(transform).unwrap();
    let expected = prepared_a
        .arrange_intersection(prepared_b, options)
        .unwrap();
    for arranged in [&expected.a, &expected.b] {
        let topology = arranged.mesh.topology_report();
        assert!(topology.is_closed_manifold());
        assert_eq!(topology.orientation_conflicts, 0);
        assert_abs_diff_eq!(
            crater::signed_volume(&arranged.mesh),
            8.0,
            epsilon = 1.0e-4
        );
    }

    let cold = || {
        arrange_mesh_intersection(
            MeshInstance::new(&a),
            MeshInstance::with_transform(&b, transform),
            options,
        )
        .unwrap()
    };
    let prepared = || {
        prepared_a
            .arrange_intersection(prepared_b, options)
            .unwrap()
    };
    for _ in 0..3 {
        assert_eq!(cold(), expected);
        assert_eq!(prepared(), expected);
    }

    let mut cold_samples = Vec::with_capacity(11);
    let mut prepared_samples = Vec::with_capacity(11);
    for sample in 0..11 {
        let time = |run: &dyn Fn() -> crater::BinaryMeshArrangement| {
            let started = Instant::now();
            let result = black_box(run());
            let elapsed = started.elapsed();
            assert_eq!(result, expected);
            elapsed
        };
        if sample % 2 == 0 {
            cold_samples.push(time(&cold));
            prepared_samples.push(time(&prepared));
        } else {
            prepared_samples.push(time(&prepared));
            cold_samples.push(time(&cold));
        }
    }
    let cold_stats = distribution(cold_samples);
    let prepared_stats = distribution(prepared_samples);
    eprintln!(
        "arrangement A/B: cold median/p95/p99/MAD={:.3}/{:.3}/{:.3}/{:.3} ms; prepared={:.3}/{:.3}/{:.3}/{:.3} ms; median speedup={:.2}x",
        cold_stats.0.as_secs_f64() * 1_000.0,
        cold_stats.1.as_secs_f64() * 1_000.0,
        cold_stats.2.as_secs_f64() * 1_000.0,
        cold_stats.3.as_secs_f64() * 1_000.0,
        prepared_stats.0.as_secs_f64() * 1_000.0,
        prepared_stats.1.as_secs_f64() * 1_000.0,
        prepared_stats.2.as_secs_f64() * 1_000.0,
        prepared_stats.3.as_secs_f64() * 1_000.0,
        cold_stats.0.as_secs_f64() / prepared_stats.0.as_secs_f64(),
    );
    assert!(
        prepared_stats.0 < cold_stats.0,
        "prepared arrangement should avoid the two static BVH builds"
    );
}

#[test]
fn exact_workspace_includes_contact_definitions_and_split_storage() {
    let (a, b) = crossing_triangles();
    let run = |absolute_tolerance, budget| {
        arrange_mesh_intersection(
            MeshInstance::new(&a),
            MeshInstance::new(&b),
            ArrangementOptions {
                intersection: crater::IntersectionOptions { absolute_tolerance, ..Default::default() },
                limits: ArrangementLimits { max_workspace_bytes_per_operand: budget, ..Default::default() },
            },
        )
    };
    // Both routes cut the same segment. Discover the ordinary materializer's
    // workspace on this platform without pinning type widths or pointer size.
    let mut baseline = 0;
    let reference = loop {
        match run(1.0e-8, baseline) {
            Ok(result) => break result,
            Err(ArrangementError::LimitExceeded {
                resource: "workspace bytes per operand", required, limit,
            }) => {
                assert_eq!(limit, baseline);
                assert!(required > baseline);
                baseline = required;
            }
            Err(other) => panic!("{other}"),
        }
    };
    assert_eq!(reference.a.intersection_edges.len(), 1);
    match run(0.0, baseline) {
        Err(ArrangementError::LimitExceeded {
            resource: "workspace bytes per operand", required, limit,
        }) => {
            assert_eq!(limit, baseline);
            assert!(required > baseline);
        }
        other => panic!("exact split must charge its extra records: {other:?}"),
    }
    let result = run(0.0, ArrangementLimits::default().max_workspace_bytes_per_operand).unwrap();
    assert_eq!(result.a.intersection_edges.len(), 1);
}
