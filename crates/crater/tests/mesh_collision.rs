use std::time::Instant;

use approx::assert_relative_eq;
use crater::{
    Backend, BooleanAlgorithm, BooleanOperation, BooleanRequest, CollisionBroadPhase,
    CollisionOptions, CollisionSearch, ContactGeometry, CoplanarContactPolicy, Engine, Mat4, Mesh,
    MeshAttributes, MeshCollider, MeshInstance, Quat, SelfCollisionFilter, TriangleContactKind,
    Vec3, collide_meshes, primitives,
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

#[test]
fn pair_only_query_matches_rich_contacts_on_open_nonmanifold_and_coplanar_cases() {
    let open_nonmanifold = Mesh::new(
        vec![
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 1, 2], [0, 2, 3], [0, 2, 4]],
    )
    .unwrap();
    let cutter = primitives::cube(1.5).unwrap();
    let a = MeshCollider::new(&open_nonmanifold);
    let b = MeshCollider::new(&cutter);
    for pose in [Vec3::ZERO, Vec3::new(0.3, 0.1, 0.1), Vec3::splat(5.0)] {
        for coplanar in [
            CoplanarContactPolicy::Ignore,
            CoplanarContactPolicy::OverlappingArea,
            CoplanarContactPolicy::AnyIntersection,
        ] {
            for broad_phase in [CollisionBroadPhase::Bvh, CollisionBroadPhase::BruteForce] {
                let options = CollisionOptions {
                    coplanar,
                    broad_phase,
                    search: CollisionSearch::All,
                    ..CollisionOptions::default()
                };
                let b_instance = b.instance(Mat4::from_translation(pose)).unwrap();
                let rich = a.identity().collide(b_instance, options);
                let pair_only = a.identity().colliding_pairs(
                    b_instance,
                    CollisionOptions {
                        search: CollisionSearch::Any,
                        ..options
                    },
                );
                let expected = rich
                    .contacts
                    .iter()
                    .map(|contact| contact.pair)
                    .collect::<Vec<_>>();
                assert_eq!(
                    pair_only, expected,
                    "pose {pose:?}, {coplanar:?}, {broad_phase:?}"
                );
            }
        }
    }
}

#[test]
fn crossing_contact_has_segment_and_barycentric_provenance() {
    let (a, b) = crossing_triangles();
    let result = collide_meshes(
        MeshInstance::new(&a),
        MeshInstance::new(&b),
        CollisionOptions::default(),
    )
    .unwrap();

    assert!(result.exhaustive);
    assert_eq!(result.contacts.len(), 1);
    assert_eq!(result.contacts[0].kind, TriangleContactKind::Segment);
    let ContactGeometry::Segment(points) = &result.contacts[0].geometry else {
        panic!("expected a transverse segment")
    };
    for point in points {
        assert!(point.position.is_finite());
        assert_relative_eq!(point.position.x, 0.0, epsilon = 1.0e-6);
        assert_relative_eq!(point.position.z, 0.0, epsilon = 1.0e-6);
        assert_relative_eq!(point.barycentric_a.element_sum(), 1.0, epsilon = 1.0e-5);
        assert_relative_eq!(point.barycentric_b.element_sum(), 1.0, epsilon = 1.0e-5);
    }
}

#[test]
fn extreme_accepted_instance_scale_ratio_keeps_transverse_contact_and_normals() {
    let horizontal = triangle([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    let vertical = triangle([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    let collider_a = MeshCollider::new(&horizontal);
    let collider_b = MeshCollider::new(&vertical);
    let tiny = f32::from_bits(1);
    let huge = 1.0e38_f32;
    let result = collider_a
        .instance(Mat4::from_scale(Vec3::splat(tiny)))
        .unwrap()
        .collide(
            collider_b
                .instance(Mat4::from_scale(Vec3::splat(huge)))
                .unwrap(),
            CollisionOptions {
                broad_phase: CollisionBroadPhase::BruteForce,
                absolute_tolerance: 0.0,
                relative_tolerance: 0.0,
                ..CollisionOptions::default()
            },
        );

    assert_eq!(result.contacts.len(), 1);
    assert_eq!(result.contacts[0].kind, TriangleContactKind::Segment);
    assert!(matches!(
        result.contacts[0].geometry,
        ContactGeometry::Segment(_)
    ));
    for normal in [result.contacts[0].normal_a, result.contacts[0].normal_b] {
        assert!(normal.is_finite());
        assert_relative_eq!(normal.length(), 1.0, epsilon = 1.0e-6);
    }
    assert_relative_eq!(
        result.contacts[0].normal_a.dot(result.contacts[0].normal_b),
        0.0,
        epsilon = 1.0e-6
    );
}

#[test]
fn early_any_stops_after_a_deterministic_contact_and_completes_a_miss() {
    let a = primitives::cube(2.0).unwrap();
    let b = primitives::cube(1.5).unwrap();
    let collider_a = MeshCollider::new(&a);
    let collider_b = MeshCollider::new(&b);
    let options = CollisionOptions {
        search: CollisionSearch::Any,
        coplanar: CoplanarContactPolicy::AnyIntersection,
        ..CollisionOptions::default()
    };
    let first = collider_a.identity().collide(
        collider_b
            .instance(Mat4::from_translation(Vec3::new(0.8, 0.2, 0.1)))
            .unwrap(),
        options,
    );
    let second = collider_a.identity().collide(
        collider_b
            .instance(Mat4::from_translation(Vec3::new(0.8, 0.2, 0.1)))
            .unwrap(),
        options,
    );
    assert!(first.has_contact());
    assert_eq!(first.contacts.len(), 1);
    assert!(!first.exhaustive);
    assert_eq!(first, second);

    let miss = collider_a.identity().collide(
        collider_b
            .instance(Mat4::from_translation(Vec3::splat(10.0)))
            .unwrap(),
        options,
    );
    assert!(!miss.has_contact());
    assert!(miss.exhaustive);
}

#[test]
fn coplanar_area_and_boundary_semantics_are_explicit() {
    let a = triangle([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]);
    let overlap = triangle([[0.4, 0.4, 0.0], [1.4, 0.4, 0.0], [0.4, 1.4, 0.0]]);
    let boundary = triangle([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, -1.0, 0.0]]);

    let area = collide_meshes(
        MeshInstance::new(&a),
        MeshInstance::new(&overlap),
        CollisionOptions::default(),
    )
    .unwrap();
    assert_eq!(area.contacts[0].kind, TriangleContactKind::CoplanarOverlap);
    let ContactGeometry::Polygon(polygon) = &area.contacts[0].geometry else {
        panic!("positive-area overlap must retain its polygon")
    };
    assert!(polygon.len() >= 3 && polygon.len() <= 6);

    let area_only_boundary = collide_meshes(
        MeshInstance::new(&a),
        MeshInstance::new(&boundary),
        CollisionOptions::default(),
    )
    .unwrap();
    assert!(!area_only_boundary.has_contact());

    let any_boundary = collide_meshes(
        MeshInstance::new(&a),
        MeshInstance::new(&boundary),
        CollisionOptions {
            coplanar: CoplanarContactPolicy::AnyIntersection,
            ..CollisionOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        any_boundary.contacts[0].kind,
        TriangleContactKind::CoplanarTouch
    );
    assert!(matches!(
        any_boundary.contacts[0].geometry,
        ContactGeometry::Segment(_)
    ));

    let ignored = collide_meshes(
        MeshInstance::new(&a),
        MeshInstance::new(&overlap),
        CollisionOptions {
            coplanar: CoplanarContactPolicy::Ignore,
            ..CollisionOptions::default()
        },
    )
    .unwrap();
    assert!(!ignored.has_contact());
}

#[test]
fn self_collision_filters_use_indexed_adjacency_without_repairing_soups() {
    let vertices = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    // The first two source facets are duplicate non-manifold uses of the same
    // indices. The third is geometrically coincident but index-disconnected.
    let soup = Mesh::new(vertices, vec![[0, 1, 2], [0, 1, 2], [3, 4, 5]]).unwrap();
    let collider = MeshCollider::new(&soup);
    let options = CollisionOptions {
        coplanar: CoplanarContactPolicy::AnyIntersection,
        self_collision: SelfCollisionFilter::DistinctTriangles,
        ..CollisionOptions::default()
    };
    let distinct = collider.self_contacts(Mat4::IDENTITY, options).unwrap();
    assert_eq!(distinct.contacts.len(), 3);
    assert!(
        distinct
            .contacts
            .iter()
            .all(|contact| contact.pair.triangle_a < contact.pair.triangle_b)
    );

    let edge_filtered = collider
        .self_contacts(
            Mat4::IDENTITY,
            CollisionOptions {
                self_collision: SelfCollisionFilter::ExcludeSharedEdge,
                ..options
            },
        )
        .unwrap();
    assert_eq!(edge_filtered.contacts.len(), 2);
    assert!(
        edge_filtered
            .contacts
            .iter()
            .all(|contact| contact.pair != distinct.contacts[0].pair)
    );

    let vertex_filtered = collider
        .self_contacts(
            Mat4::IDENTITY,
            CollisionOptions {
                self_collision: SelfCollisionFilter::ExcludeSharedVertex,
                ..options
            },
        )
        .unwrap();
    assert_eq!(vertex_filtered.contacts, edge_filtered.contacts);
}

#[test]
fn self_collision_distinguishes_shared_vertex_from_shared_edge() {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 3, 4]],
    )
    .unwrap();
    let collider = MeshCollider::new(&mesh);
    let options = CollisionOptions {
        coplanar: CoplanarContactPolicy::AnyIntersection,
        self_collision: SelfCollisionFilter::ExcludeSharedEdge,
        ..CollisionOptions::default()
    };
    let edge_filter = collider.self_contacts(Mat4::IDENTITY, options).unwrap();
    assert_eq!(edge_filter.contacts.len(), 1);
    assert_eq!(
        edge_filter.contacts[0].kind,
        TriangleContactKind::CoplanarTouch
    );

    let vertex_filter = collider
        .self_contacts(
            Mat4::IDENTITY,
            CollisionOptions {
                self_collision: SelfCollisionFilter::ExcludeSharedVertex,
                ..options
            },
        )
        .unwrap();
    assert!(!vertex_filter.has_contact());
}

#[test]
fn degenerate_facets_are_contact_sets_instead_of_being_discarded() {
    let segment = Mesh::new(vec![[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]], vec![[0, 1, 1]]).unwrap();
    let sheet = triangle([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]]);
    let contact = collide_meshes(
        MeshInstance::new(&segment),
        MeshInstance::new(&sheet),
        CollisionOptions {
            coplanar: CoplanarContactPolicy::AnyIntersection,
            ..CollisionOptions::default()
        },
    )
    .unwrap();
    assert_eq!(contact.contacts.len(), 1);
    assert_eq!(contact.contacts[0].kind, TriangleContactKind::CoplanarTouch);
    assert!(matches!(
        contact.contacts[0].geometry,
        ContactGeometry::Segment(_)
    ));

    let vertical_segment =
        Mesh::new(vec![[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]], vec![[0, 1, 1]]).unwrap();
    let crossing = collide_meshes(
        MeshInstance::new(&segment),
        MeshInstance::new(&vertical_segment),
        CollisionOptions::default(),
    )
    .unwrap();
    assert_eq!(crossing.contacts[0].kind, TriangleContactKind::Point);
}

#[test]
fn instances_accept_uniform_scale_rotation_and_reflection_but_reject_shear() {
    let (a, b) = crossing_triangles();
    let collider_a = MeshCollider::new(&a);
    let collider_b = MeshCollider::new(&b);
    let transform = Mat4::from_scale_rotation_translation(
        Vec3::splat(1.5),
        Quat::from_rotation_z(0.15),
        Vec3::new(0.05, 0.0, 0.0),
    );
    let result = collider_a.instance(transform).unwrap().collide(
        collider_b.instance(transform).unwrap(),
        CollisionOptions::default(),
    );
    assert!(result.has_contact());
    assert!(
        collider_a
            .instance(Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0)))
            .is_ok()
    );
    assert!(
        collider_a
            .instance(Mat4::from_scale(Vec3::new(1.0, 2.0, 1.0)))
            .is_err()
    );
    assert!(
        collider_a
            .instance(Mat4::from_scale(Vec3::new(1.0e-4, 1.0e-4, 2.0e-4)))
            .is_err()
    );
    assert!(
        collider_a
            .instance(Mat4::from_cols_array(&[
                1.0, 0.0, 0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ]))
            .is_err()
    );
    assert!(
        collider_a
            .instance(Mat4::from_cols_array(&[
                2.0e-4,
                0.0,
                0.0,
                0.0,
                1.0e-4,
                1.732_050_8e-4,
                0.0,
                0.0,
                0.0,
                0.0,
                2.0e-4,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
            ]))
            .is_err()
    );
}

#[test]
fn bvh_contacts_match_the_complete_pair_reference() {
    let a = primitives::cube(2.0).unwrap();
    let b = primitives::cube(1.5).unwrap();
    let collider_a = MeshCollider::new(&a);
    let collider_b = MeshCollider::new(&b);
    let a = collider_a.identity();
    let b = collider_b
        .instance(Mat4::from_rotation_translation(
            Quat::from_rotation_y(0.37),
            Vec3::new(0.65, 0.17, -0.09),
        ))
        .unwrap();
    let options = CollisionOptions {
        coplanar: CoplanarContactPolicy::AnyIntersection,
        ..CollisionOptions::default()
    };
    let accelerated = a.collide(b, options);
    let reference = a.collide(
        b,
        CollisionOptions {
            broad_phase: CollisionBroadPhase::BruteForce,
            ..options
        },
    );
    assert_eq!(accelerated.contacts, reference.contacts);
    assert_eq!(reference.candidate_pairs.len(), 12 * 12);
    assert!(
        accelerated
            .candidate_pairs
            .iter()
            .all(|pair| reference.candidate_pairs.contains(pair))
    );
}

#[test]
fn common_large_translation_preserves_local_separation_in_both_broad_phases() {
    let a = triangle([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    let b = triangle([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 0.0, 1.0]]);
    let collider_a = MeshCollider::new(&a);
    let collider_b = MeshCollider::new(&b);
    let world = Mat4::from_translation(Vec3::new(67_108_864.0, 0.0, 0.0));
    let a = collider_a.instance(world).unwrap();
    let b = collider_b.instance(world).unwrap();

    for broad_phase in [CollisionBroadPhase::Bvh, CollisionBroadPhase::BruteForce] {
        let result = a.collide(
            b,
            CollisionOptions {
                broad_phase,
                ..CollisionOptions::default()
            },
        );
        assert!(!result.has_contact());
        assert!(result.exhaustive);
    }
}

#[test]
fn common_rotated_large_translation_composes_to_exact_local_identity() {
    let mesh = triangle([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    let collider_a = MeshCollider::new(&mesh);
    let collider_b = MeshCollider::new(&mesh);
    let transform = Mat4::from_scale_rotation_translation(
        Vec3::splat(1.25),
        Quat::from_rotation_z(0.15),
        Vec3::new(1.0e10, 1.0e10, 0.0),
    );
    let result = collider_a.instance(transform).unwrap().collide(
        collider_b.instance(transform).unwrap(),
        CollisionOptions::default(),
    );

    assert_eq!(result.contacts.len(), 1);
    assert_eq!(
        result.contacts[0].kind,
        TriangleContactKind::CoplanarOverlap
    );
}

#[test]
fn f64_relative_affine_handles_reciprocal_extreme_instance_scales() {
    let huge = triangle([[0.0, 0.0, 0.0], [1.0e38, 0.0, 0.0], [0.0, 1.0e38, 0.0]]);
    let tiny = triangle([[0.0, 0.0, 0.0], [1.0e-38, 0.0, 0.0], [0.0, 1.0e-38, 0.0]]);
    let huge = MeshCollider::new(&huge);
    let tiny = MeshCollider::new(&tiny);
    let huge_world = huge
        .instance(Mat4::from_scale(Vec3::splat(1.0e-38)))
        .unwrap();
    let tiny_world = tiny
        .instance(Mat4::from_scale(Vec3::splat(1.0e38)))
        .unwrap();

    for result in [
        huge_world.collide(tiny_world, CollisionOptions::default()),
        tiny_world.collide(huge_world, CollisionOptions::default()),
    ] {
        assert_eq!(result.contacts.len(), 1);
        assert_eq!(
            result.contacts[0].kind,
            TriangleContactKind::CoplanarOverlap
        );
        assert!(contact_is_finite(&result.contacts[0]));
    }
}

#[test]
fn contact_semantics_are_invariant_to_uniform_local_representation_scale() {
    let tiny = triangle([[0.0, 0.0, 0.0], [1.0e-10, 0.0, 0.0], [0.0, 1.0e-10, 0.0]]);
    let unit = triangle([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    let tiny = MeshCollider::new(&tiny);
    let unit = MeshCollider::new(&unit);
    let tiny_world = tiny
        .instance(Mat4::from_scale(Vec3::splat(1.0e10)))
        .unwrap();
    let unit_world = unit.identity();

    for result in [
        tiny_world.collide(unit_world, CollisionOptions::default()),
        unit_world.collide(tiny_world, CollisionOptions::default()),
    ] {
        assert_eq!(result.contacts.len(), 1);
        assert_eq!(
            result.contacts[0].kind,
            TriangleContactKind::CoplanarOverlap
        );
    }

    let separated_unit = unit
        .instance(Mat4::from_translation(Vec3::new(0.0, 0.0, 1.0e-6)))
        .unwrap();
    let options = CollisionOptions {
        coplanar: CoplanarContactPolicy::AnyIntersection,
        ..CollisionOptions::default()
    };
    assert!(!tiny_world.collide(separated_unit, options).has_contact());
    assert!(!separated_unit.collide(tiny_world, options).has_contact());
}

#[test]
fn near_parallel_degenerate_segments_report_their_exact_crossing() {
    let a = Mesh::new(vec![[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], vec![[0, 1, 1]]).unwrap();
    let b = Mesh::new(
        vec![[-1.0, -1.0e-8, 0.0], [1.0, 1.0e-8, 0.0]],
        vec![[0, 1, 1]],
    )
    .unwrap();
    let result = collide_meshes(
        MeshInstance::new(&a),
        MeshInstance::new(&b),
        CollisionOptions::default(),
    )
    .unwrap();

    assert_eq!(result.contacts.len(), 1);
    assert_eq!(result.contacts[0].kind, TriangleContactKind::Point);
    let ContactGeometry::Point(point) = result.contacts[0].geometry else {
        panic!("expected a point contact")
    };
    assert_relative_eq!(point.position.x, 0.0, epsilon = 1.0e-6);
    assert_relative_eq!(point.position.y, 0.0, epsilon = 1.0e-12);
}

#[test]
fn semantic_tolerance_admits_degenerate_proximity_without_collapsing_support() {
    let point = |x: f32, y: f32| triangle([[x, y, 0.0], [x, y, 0.0], [x, y, 0.0]]);
    let segment = |y: f32| triangle([[0.0, y, 0.0], [1.0, y, 0.0], [1.0, y, 0.0]]);
    let proper = triangle([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    let point_origin = point(0.0, 0.0);
    let point_near = point(0.05, 0.0);
    let point_far = point(0.101, 0.0);
    let segment_origin = segment(0.0);
    let segment_near = segment(0.05);
    let segment_far = segment(0.101);
    let proper_point_near = point(1.05, 0.0);
    let proper_point_far = point(1.101, 0.0);
    let proper_segment_near = segment(-0.05);
    let proper_segment_far = segment(-0.101);
    let options = CollisionOptions {
        coplanar: CoplanarContactPolicy::AnyIntersection,
        absolute_tolerance: 0.1,
        relative_tolerance: 0.0,
        ..CollisionOptions::default()
    };

    for broad_phase in [CollisionBroadPhase::Bvh, CollisionBroadPhase::BruteForce] {
        for (label, left, right, expected_kind) in [
            (
                "point-point",
                &point_origin,
                &point_near,
                TriangleContactKind::Point,
            ),
            (
                "parallel-segments",
                &segment_origin,
                &segment_near,
                TriangleContactKind::Segment,
            ),
            (
                "point-proper",
                &proper_point_near,
                &proper,
                TriangleContactKind::CoplanarTouch,
            ),
            (
                "segment-proper",
                &proper_segment_near,
                &proper,
                TriangleContactKind::CoplanarTouch,
            ),
        ] {
            for (order, a, b) in [("forward", left, right), ("reverse", right, left)] {
                let result = collide_meshes(
                    MeshInstance::new(a),
                    MeshInstance::new(b),
                    CollisionOptions {
                        broad_phase,
                        ..options
                    },
                )
                .unwrap();
                assert_eq!(result.contacts.len(), 1, "{label}/{order}/{broad_phase:?}");
                assert_eq!(
                    result.contacts[0].kind, expected_kind,
                    "{label}/{order}/{broad_phase:?}"
                );
                for point in geometry_points(&result.contacts[0].geometry) {
                    assert!(
                        point.position_a.distance(point.position_b) <= 0.1 + 1.0e-6,
                        "{label}/{order}/{broad_phase:?}: {point:?}"
                    );
                }
                if label == "parallel-segments" || label == "segment-proper" {
                    let ContactGeometry::Segment(points) = &result.contacts[0].geometry else {
                        panic!("{label}/{order}/{broad_phase:?}: expected segment")
                    };
                    assert_relative_eq!(points[0].position.x, 0.0, epsilon = 1.0e-6);
                    assert_relative_eq!(points[1].position.x, 1.0, epsilon = 1.0e-6);
                }
            }
        }

        for (label, left, right) in [
            ("point-point", &point_origin, &point_far),
            ("parallel-segments", &segment_origin, &segment_far),
            ("point-proper", &proper_point_far, &proper),
            ("segment-proper", &proper_segment_far, &proper),
        ] {
            for (order, a, b) in [("forward", left, right), ("reverse", right, left)] {
                let result = collide_meshes(
                    MeshInstance::new(a),
                    MeshInstance::new(b),
                    CollisionOptions {
                        broad_phase,
                        ..options
                    },
                )
                .unwrap();
                assert!(
                    !result.has_contact(),
                    "{label}/{order}/{broad_phase:?}: {:?}",
                    result.contacts
                );
            }
        }
    }
}

#[test]
fn zero_requested_tolerance_uses_one_numeric_floor_in_broad_and_narrow_phases() {
    let a = triangle([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    let b = triangle([
        [0.0, 0.0, 1.0e-15],
        [1.0, 0.0, 1.0e-15],
        [0.0, 1.0, 1.0e-15],
    ]);
    let collider_a = MeshCollider::new(&a);
    let collider_b = MeshCollider::new(&b);
    let a = collider_a.identity();
    let b = collider_b.identity();
    let options = CollisionOptions {
        absolute_tolerance: 0.0,
        relative_tolerance: 0.0,
        ..CollisionOptions::default()
    };
    let accelerated = a.collide(b, options);
    let reference = a.collide(
        b,
        CollisionOptions {
            broad_phase: CollisionBroadPhase::BruteForce,
            ..options
        },
    );

    assert_eq!(accelerated.contacts, reference.contacts);
    assert_eq!(accelerated.contacts.len(), 1);
    assert_eq!(
        accelerated.contacts[0].kind,
        TriangleContactKind::CoplanarOverlap
    );
}

#[test]
fn tolerance_coplanar_contacts_retain_symmetric_dual_witnesses() {
    let a = triangle([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    let b = triangle([[0.0, 0.0, 0.05], [1.0, 0.0, 0.05], [0.0, 1.0, 0.05]]);
    let options = CollisionOptions {
        absolute_tolerance: 0.1,
        relative_tolerance: 0.0,
        ..CollisionOptions::default()
    };
    let forward = collide_meshes(MeshInstance::new(&a), MeshInstance::new(&b), options).unwrap();
    let reverse = collide_meshes(MeshInstance::new(&b), MeshInstance::new(&a), options).unwrap();

    assert_eq!(
        forward.contacts[0].kind,
        TriangleContactKind::CoplanarOverlap
    );
    assert_eq!(
        reverse.contacts[0].kind,
        TriangleContactKind::CoplanarOverlap
    );
    for point in geometry_points(&forward.contacts[0].geometry) {
        assert_relative_eq!(point.position_a.z, 0.0, epsilon = 1.0e-6);
        assert_relative_eq!(point.position_b.z, 0.05, epsilon = 1.0e-6);
        assert_relative_eq!(point.position.z, 0.025, epsilon = 1.0e-6);
        assert_witness_reconstructs(point, &a, &b);
    }
    for point in geometry_points(&reverse.contacts[0].geometry) {
        assert_relative_eq!(point.position_a.z, 0.05, epsilon = 1.0e-6);
        assert_relative_eq!(point.position_b.z, 0.0, epsilon = 1.0e-6);
        assert_relative_eq!(point.position.z, 0.025, epsilon = 1.0e-6);
        assert_witness_reconstructs(point, &b, &a);
    }
}

#[test]
fn tolerance_only_contacts_clamp_witnesses_to_both_triangle_surfaces() {
    let a = triangle([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    let b = triangle([[1.05, 0.0, 0.0], [2.05, 0.0, 0.0], [1.05, 1.0, 0.0]]);
    let options = CollisionOptions {
        coplanar: CoplanarContactPolicy::AnyIntersection,
        absolute_tolerance: 0.1,
        relative_tolerance: 0.0,
        ..CollisionOptions::default()
    };

    for (left, right) in [(&a, &b), (&b, &a)] {
        let result =
            collide_meshes(MeshInstance::new(left), MeshInstance::new(right), options).unwrap();
        assert!(result.has_contact());
        for point in geometry_points(&result.contacts[0].geometry) {
            for weights in [point.barycentric_a, point.barycentric_b] {
                assert!(weights.min_element() >= 0.0, "{weights:?}");
                assert!(weights.max_element() <= 1.0, "{weights:?}");
                assert_relative_eq!(weights.element_sum(), 1.0, epsilon = 1.0e-6);
            }
            assert_witness_reconstructs(point, left, right);
            assert!(point.position_a.distance(point.position_b) <= 0.1 + 1.0e-6);
        }
    }
}

#[test]
fn proper_triangle_normals_remain_finite_at_large_coordinate_scales() {
    let a = triangle([[0.0, 0.0, 0.0], [1.0e30, 0.0, 0.0], [0.0, 1.0e30, 0.0]]);
    let b = triangle([
        [2.5e29, 0.0, -1.0e30],
        [2.5e29, 0.0, 1.0e30],
        [2.5e29, 5.0e29, 0.0],
    ]);
    let result = collide_meshes(
        MeshInstance::new(&a),
        MeshInstance::new(&b),
        CollisionOptions::default(),
    )
    .unwrap();

    assert_eq!(result.contacts.len(), 1);
    for normal in [result.contacts[0].normal_a, result.contacts[0].normal_b] {
        assert!(normal.is_finite());
        assert_relative_eq!(normal.length(), 1.0, epsilon = 1.0e-6);
    }
}

#[test]
fn positive_area_overlap_is_not_downgraded_by_large_contact_tolerance() {
    let a = triangle([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    let result = collide_meshes(
        MeshInstance::new(&a),
        MeshInstance::new(&a),
        CollisionOptions {
            absolute_tolerance: 0.9,
            relative_tolerance: 0.0,
            ..CollisionOptions::default()
        },
    )
    .unwrap();

    assert_eq!(
        result.contacts[0].kind,
        TriangleContactKind::CoplanarOverlap
    );
    assert!(matches!(
        result.contacts[0].geometry,
        ContactGeometry::Polygon(_)
    ));
}

#[test]
fn disparate_triangle_scales_preserve_exact_overlap_in_both_operand_orders() {
    let small = triangle([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    for scale in [1.0e8, 1.0e15, 1.0e30] {
        let large = triangle([[0.0, 0.0, 0.0], [scale, 0.0, 0.0], [0.0, scale, 0.0]]);
        for (order, left, right) in [
            ("large-small", &large, &small),
            ("small-large", &small, &large),
        ] {
            for broad_phase in [CollisionBroadPhase::Bvh, CollisionBroadPhase::BruteForce] {
                let result = collide_meshes(
                    MeshInstance::new(left),
                    MeshInstance::new(right),
                    CollisionOptions {
                        broad_phase,
                        ..CollisionOptions::default()
                    },
                )
                .unwrap();
                assert_eq!(
                    result.contacts.len(),
                    1,
                    "scale={scale:e}, order={order}, broad_phase={broad_phase:?}, candidates={:?}",
                    result.candidate_pairs
                );
                assert_eq!(
                    result.contacts[0].kind,
                    TriangleContactKind::CoplanarOverlap,
                    "scale={scale:e}, order={order}, broad_phase={broad_phase:?}"
                );
                let ContactGeometry::Polygon(points) = &result.contacts[0].geometry else {
                    panic!(
                        "scale={scale:e}, order={order}, broad_phase={broad_phase:?}: expected overlap polygon"
                    )
                };
                assert_eq!(points.len(), 3);
                assert!(points.iter().all(|point| {
                    point.barycentric_a.min_element() >= 0.0
                        && point.barycentric_b.min_element() >= 0.0
                }));
            }
        }
    }
}

#[test]
fn reciprocal_tiny_triangle_containment_preserves_exact_overlap() {
    let tiny_scale = 1.0e-30;
    let tiny = triangle([
        [0.0, 0.0, 0.0],
        [tiny_scale, 0.0, 0.0],
        [0.0, tiny_scale, 0.0],
    ]);
    let unit = triangle([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    for (order, left, right) in [("unit-tiny", &unit, &tiny), ("tiny-unit", &tiny, &unit)] {
        for broad_phase in [CollisionBroadPhase::Bvh, CollisionBroadPhase::BruteForce] {
            let result = collide_meshes(
                MeshInstance::new(left),
                MeshInstance::new(right),
                CollisionOptions {
                    broad_phase,
                    ..CollisionOptions::default()
                },
            )
            .unwrap();
            assert_eq!(
                result.contacts.len(),
                1,
                "order={order}, broad_phase={broad_phase:?}"
            );
            assert_eq!(
                result.contacts[0].kind,
                TriangleContactKind::CoplanarOverlap
            );
            let ContactGeometry::Polygon(points) = &result.contacts[0].geometry else {
                panic!("order={order}, broad_phase={broad_phase:?}: expected polygon")
            };
            assert_eq!(points.len(), 3);
        }
    }
}

#[test]
fn exact_transverse_segment_survives_mixed_scales_and_semantic_tolerance() {
    let small = triangle([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]]);
    let scale = 1.0e15;
    let large = triangle([
        [0.0, -scale, -scale],
        [0.0, scale, -scale],
        [0.0, 0.0, scale],
    ]);
    for absolute_tolerance in [0.0, 100.0] {
        for (order, left, right) in [
            ("large-small", &large, &small),
            ("small-large", &small, &large),
        ] {
            for broad_phase in [CollisionBroadPhase::Bvh, CollisionBroadPhase::BruteForce] {
                let result = collide_meshes(
                    MeshInstance::new(left),
                    MeshInstance::new(right),
                    CollisionOptions {
                        broad_phase,
                        absolute_tolerance,
                        relative_tolerance: 0.0,
                        ..CollisionOptions::default()
                    },
                )
                .unwrap();
                assert_eq!(
                    result.contacts.len(),
                    1,
                    "tol={absolute_tolerance:e}, order={order}, broad_phase={broad_phase:?}"
                );
                assert_eq!(result.contacts[0].kind, TriangleContactKind::Segment);
                let ContactGeometry::Segment(points) = &result.contacts[0].geometry else {
                    panic!(
                        "tol={absolute_tolerance:e}, order={order}, broad_phase={broad_phase:?}: expected segment"
                    )
                };
                assert_relative_eq!(points[0].position.x, 0.0, epsilon = 1.0e-6);
                assert_relative_eq!(points[0].position.y, -1.0, epsilon = 1.0e-6);
                assert_relative_eq!(points[0].position.z, 0.0, epsilon = 1.0e-6);
                assert_relative_eq!(points[1].position.x, 0.0, epsilon = 1.0e-6);
                assert_relative_eq!(points[1].position.y, 1.0, epsilon = 1.0e-6);
                assert_relative_eq!(points[1].position.z, 0.0, epsilon = 1.0e-6);
            }
        }
    }
}

#[test]
fn unreferenced_extreme_vertex_does_not_inflate_broad_phase_candidates() {
    let vertices = vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]];
    let plain = Mesh::new(vertices.clone(), vec![[0, 1, 2]]).unwrap();
    let mut with_outlier = vertices;
    with_outlier.push([1.0e30, 1.0e30, 1.0e30]);
    let with_outlier = Mesh::new(with_outlier, vec![[0, 1, 2]]).unwrap();
    let cutter = triangle([[0.0, -0.5, -1.0], [0.0, -0.5, 1.0], [0.0, 0.8, 0.0]]);
    let plain = collide_meshes(
        MeshInstance::new(&plain),
        MeshInstance::new(&cutter),
        CollisionOptions::default(),
    )
    .unwrap();
    let outlier = collide_meshes(
        MeshInstance::new(&with_outlier),
        MeshInstance::new(&cutter),
        CollisionOptions::default(),
    )
    .unwrap();

    assert_eq!(outlier.candidate_pairs, plain.candidate_pairs);
    assert_eq!(outlier.contacts, plain.contacts);
}

#[test]
fn self_filter_identity_ignores_non_geometric_attributes() {
    let vertices = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let triangles = vec![[0, 1, 2]];
    let plain = Mesh::new(vertices.clone(), triangles.clone()).unwrap();
    let attributed = Mesh::new_with_attributes(
        vertices,
        triangles,
        MeshAttributes {
            colors_0: Some(vec![[1.0, 0.5, 0.0, 1.0]; 3]),
            ..MeshAttributes::default()
        },
        Some(vec![7]),
    )
    .unwrap();
    let collider_a = MeshCollider::new(&plain);
    let collider_b = MeshCollider::new(&attributed);
    let result = collider_a.identity().collide(
        collider_b.identity(),
        CollisionOptions {
            coplanar: CoplanarContactPolicy::AnyIntersection,
            self_collision: SelfCollisionFilter::DistinctTriangles,
            ..CollisionOptions::default()
        },
    );

    assert!(result.candidate_pairs.is_empty());
    assert!(!result.has_contact());
}

#[test]
fn instance_rejects_finite_transform_when_referenced_world_bounds_overflow() {
    let mesh = triangle([
        [1.0e38, 0.0, 0.0],
        [1.1e38, 0.0, 0.0],
        [1.0e38, 1.0e37, 0.0],
    ]);
    let collider = MeshCollider::new(&mesh);
    assert!(
        collider
            .instance(Mat4::from_scale(Vec3::splat(10.0)))
            .is_err()
    );
}

#[test]
fn noncoplanar_point_tangency_and_collinear_degenerate_overlap_are_reported() {
    let sheet = triangle([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    let tangent = triangle([[0.25, 0.25, 0.0], [0.25, 0.5, 1.0], [0.5, 0.25, 1.0]]);
    let point = collide_meshes(
        MeshInstance::new(&sheet),
        MeshInstance::new(&tangent),
        CollisionOptions::default(),
    )
    .unwrap();
    assert_eq!(point.contacts[0].kind, TriangleContactKind::Point);

    let left = Mesh::new(vec![[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], vec![[0, 1, 1]]).unwrap();
    let right = Mesh::new(vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], vec![[0, 1, 1]]).unwrap();
    let overlap = collide_meshes(
        MeshInstance::new(&left),
        MeshInstance::new(&right),
        CollisionOptions::default(),
    )
    .unwrap();
    assert_eq!(overlap.contacts[0].kind, TriangleContactKind::Segment);
    let ContactGeometry::Segment(points) = overlap.contacts[0].geometry else {
        panic!("expected collinear segment overlap")
    };
    assert_relative_eq!(points[0].position.x, 0.0, epsilon = 1.0e-6);
    assert_relative_eq!(points[1].position.x, 1.0, epsilon = 1.0e-6);
}

#[test]
fn open_and_manifold_inputs_require_no_topology_conversion() {
    let open = triangle([[-2.0, -2.0, 0.0], [2.0, -2.0, 0.0], [0.0, 2.0, 0.0]]);
    let manifold = primitives::cube(1.0).unwrap();
    let result = collide_meshes(
        MeshInstance::new(&open),
        MeshInstance::translated(&manifold, Vec3::new(0.0, 0.0, 0.2)),
        CollisionOptions::default(),
    )
    .unwrap();
    assert!(result.has_contact());
    assert_eq!(open.topology_report().boundary_edges, 3);
    assert!(manifold.topology_report().is_closed_manifold());
}

#[test]
fn valid_empty_boolean_mesh_accepts_instances_and_returns_exhaustive_empty_results() {
    let cube = primitives::cube(1.0).unwrap();
    let empty = Engine::default()
        .boolean_instances(
            MeshInstance::new(&cube),
            MeshInstance::translated(&cube, Vec3::splat(5.0)),
            BooleanRequest {
                algorithm: BooleanAlgorithm::Field,
                operation: BooleanOperation::Intersection,
                backend: Backend::Cpu,
                resolution: 8,
                ..BooleanRequest::default()
            },
        )
        .unwrap()
        .mesh;
    assert_eq!(empty.triangle_count(), 0);
    let transform = Mat4::from_scale_rotation_translation(
        Vec3::splat(2.0),
        Quat::from_rotation_x(0.2),
        Vec3::new(3.0, -2.0, 1.0),
    );

    let one_shot = collide_meshes(
        MeshInstance::with_transform(&empty, transform),
        MeshInstance::new(&cube),
        CollisionOptions::default(),
    )
    .unwrap();
    assert!(one_shot.exhaustive);
    assert!(one_shot.candidate_pairs.is_empty());
    assert!(!one_shot.has_contact());

    let collider = MeshCollider::new(&empty);
    let self_contacts = collider
        .self_contacts(transform, CollisionOptions::default())
        .unwrap();
    assert!(self_contacts.exhaustive);
    assert!(self_contacts.candidate_pairs.is_empty());
    assert!(!self_contacts.has_contact());
}

/// Manual A/B gate: eleven timed samples compare production traversal against
/// complete pair enumeration. Contact geometry and dual-witness provenance
/// must agree before any timing is printed. The larger input deliberately
/// crosses the native threaded-LBVH threshold.
#[test]
#[ignore = "manual 11-sample collision A/B distribution"]
fn collision_bvh_ab_distribution_matches_full_pair_reference() {
    let a = grid_xy(46);
    let b = grid_xz(8);
    let collider_a = MeshCollider::new(&a);
    let collider_b = MeshCollider::new(&b);
    let a = collider_a.identity();
    let b = collider_b
        .instance(Mat4::from_translation(Vec3::new(0.013, 0.037, -0.019)))
        .unwrap();
    let optimized_options = CollisionOptions {
        coplanar: CoplanarContactPolicy::AnyIntersection,
        broad_phase: CollisionBroadPhase::Bvh,
        ..CollisionOptions::default()
    };
    let reference_options = CollisionOptions {
        broad_phase: CollisionBroadPhase::BruteForce,
        ..optimized_options
    };

    let optimized_quality = a.collide(b, optimized_options);
    let reference_quality = a.collide(b, reference_options);
    assert_eq!(optimized_quality.contacts, reference_quality.contacts);
    assert_eq!(
        reference_quality.candidate_pairs.len(),
        collider_a.mesh().triangle_count() * collider_b.mesh().triangle_count()
    );
    assert!(
        optimized_quality
            .candidate_pairs
            .iter()
            .all(|pair| reference_quality.candidate_pairs.contains(pair))
    );
    assert!(optimized_quality.exhaustive);
    assert!(reference_quality.exhaustive);
    assert!(optimized_quality.has_contact());
    assert!(optimized_quality.contacts.iter().all(contact_is_finite));

    let mut optimized_ms = Vec::with_capacity(11);
    let mut reference_ms = Vec::with_capacity(11);
    for _ in 0..11 {
        let start = Instant::now();
        let result = a.collide(b, optimized_options);
        optimized_ms.push(start.elapsed().as_secs_f64() * 1_000.0);
        assert_eq!(result.contacts, optimized_quality.contacts);

        let start = Instant::now();
        let result = a.collide(b, reference_options);
        reference_ms.push(start.elapsed().as_secs_f64() * 1_000.0);
        assert_eq!(result.contacts, reference_quality.contacts);
    }
    let optimized = distribution(&optimized_ms);
    let reference = distribution(&reference_ms);
    let speedup = reference.0 / optimized.0;
    println!(
        "collision A/B: triangles={}/{} contacts={} BVH median/p95/p99/MAD={:.3}/{:.3}/{:.3}/{:.3} ms full-pair={:.3}/{:.3}/{:.3}/{:.3} ms speedup={:.2}x",
        collider_a.mesh().triangle_count(),
        collider_b.mesh().triangle_count(),
        optimized_quality.contacts.len(),
        optimized.0,
        optimized.1,
        optimized.2,
        optimized.3,
        reference.0,
        reference.1,
        reference.2,
        reference.3,
        speedup,
    );
    assert!(speedup > 1.0, "BVH broad phase regressed: {speedup:.2}x");
}

fn geometry_points(geometry: &ContactGeometry) -> Vec<&crater::ContactPoint> {
    match geometry {
        ContactGeometry::Point(point) => vec![point],
        ContactGeometry::Segment(points) => points.iter().collect(),
        ContactGeometry::Polygon(points) => points.iter().collect(),
    }
}

fn assert_witness_reconstructs(point: &crater::ContactPoint, a: &Mesh, b: &Mesh) {
    let reconstruct = |mesh: &Mesh, weights: Vec3| {
        let vertices = mesh.triangle_vertices(0);
        vertices[0] * weights.x + vertices[1] * weights.y + vertices[2] * weights.z
    };
    let witness_a = reconstruct(a, point.barycentric_a);
    let witness_b = reconstruct(b, point.barycentric_b);
    assert_relative_eq!(witness_a.x, point.position_a.x, epsilon = 1.0e-6);
    assert_relative_eq!(witness_a.y, point.position_a.y, epsilon = 1.0e-6);
    assert_relative_eq!(witness_a.z, point.position_a.z, epsilon = 1.0e-6);
    assert_relative_eq!(witness_b.x, point.position_b.x, epsilon = 1.0e-6);
    assert_relative_eq!(witness_b.y, point.position_b.y, epsilon = 1.0e-6);
    assert_relative_eq!(witness_b.z, point.position_b.z, epsilon = 1.0e-6);
}

fn contact_is_finite(contact: &crater::TriangleContact) -> bool {
    let finite = |point: &crater::ContactPoint| {
        point.position.is_finite()
            && point.position_a.is_finite()
            && point.position_b.is_finite()
            && point.barycentric_a.is_finite()
            && point.barycentric_b.is_finite()
    };
    contact.normal_a.is_finite()
        && contact.normal_b.is_finite()
        && match &contact.geometry {
            ContactGeometry::Point(point) => finite(point),
            ContactGeometry::Segment(points) => points.iter().all(finite),
            ContactGeometry::Polygon(points) => points.iter().all(finite),
        }
}

fn grid_xy(side: u32) -> Mesh {
    grid(side, |x, y| [x, y, 0.0])
}

fn grid_xz(side: u32) -> Mesh {
    grid(side, |x, z| [x, 0.0, z])
}

fn grid(side: u32, position: impl Fn(f32, f32) -> [f32; 3]) -> Mesh {
    let mut vertices = Vec::with_capacity(((side + 1) * (side + 1)) as usize);
    for y in 0..=side {
        for x in 0..=side {
            let x = x as f32 / side as f32 * 2.0 - 1.0;
            let y = y as f32 / side as f32 * 2.0 - 1.0;
            vertices.push(position(x, y));
        }
    }
    let stride = side + 1;
    let mut triangles = Vec::with_capacity((side * side * 2) as usize);
    for y in 0..side {
        for x in 0..side {
            let lower_left = y * stride + x;
            let lower_right = lower_left + 1;
            let upper_left = lower_left + stride;
            let upper_right = upper_left + 1;
            triangles.push([lower_left, lower_right, upper_right]);
            triangles.push([lower_left, upper_right, upper_left]);
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

fn distribution(samples: &[f64]) -> (f64, f64, f64, f64) {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[sorted.len() / 2];
    let p95 = percentile(&sorted, 0.95);
    let p99 = percentile(&sorted, 0.99);
    let mut deviations = sorted
        .iter()
        .map(|sample| (sample - median).abs())
        .collect::<Vec<_>>();
    deviations.sort_by(f64::total_cmp);
    let mad = deviations[deviations.len() / 2];
    (median, p95, p99, mad)
}

fn percentile(sorted: &[f64], percentile: f64) -> f64 {
    let index = ((sorted.len() as f64 * percentile).ceil() as usize)
        .saturating_sub(1)
        .min(sorted.len() - 1);
    sorted[index]
}
