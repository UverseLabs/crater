use approx::assert_abs_diff_eq;
use crater::{
    CollisionBroadPhase, Error, IntersectionCoplanarPolicy, IntersectionError, IntersectionFeature,
    IntersectionLimits, IntersectionOptions, IntersectionSegmentKind, Mat4, Mesh, MeshCollider,
    MeshInstance, MeshIntersection, Quat, SelfCollisionFilter, TriangleContactKind, TrianglePair,
    Vec3, primitives, trace_mesh_intersection,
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

fn intersect(a: &Mesh, b: &Mesh, options: IntersectionOptions) -> MeshIntersection {
    trace_mesh_intersection(MeshInstance::new(a), MeshInstance::new(b), options).unwrap()
}

#[test]
fn sparse_contacts_across_evidence_batches_preserve_the_full_graph_and_contact_limit() {
    let (_, cutter) = crossing_triangles();
    let vertices = vec![
        [-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0],
        [3.0, -1.0, 0.0], [5.0, -1.0, 0.0], [4.0, 1.0, 0.0],
    ];
    let mut triangles = vec![[3, 4, 5]; 5_000];
    triangles[0] = [0, 1, 2];
    triangles[4_999] = [0, 1, 2];
    let mesh = Mesh::new(vertices, triangles).unwrap();
    let options = IntersectionOptions {
        broad_phase: CollisionBroadPhase::BruteForce,
        ..IntersectionOptions::default()
    };
    let expected = intersect(&mesh, &cutter, options);
    assert_eq!(expected.diagnostics.candidate_pairs, 5_000);
    assert_eq!(expected.diagnostics.triangle_contacts, 2);
    let limit = |max_contacts| IntersectionOptions {
        limits: IntersectionLimits { max_contacts, ..options.limits },
        ..options
    };
    for bound in [2, 2_049] {
        assert_eq!(intersect(&mesh, &cutter, limit(bound)), expected);
    }
    let error = trace_mesh_intersection(MeshInstance::new(&mesh), MeshInstance::new(&cutter), limit(1))
        .expect_err("the final candidate is the second real contact");
    assert!(matches!(error, IntersectionError::LimitExceeded { resource: "triangle contacts", .. }));
}

fn assert_f64_point_provenance(mesh: &Mesh, triangle: u32, barycentric: [f64; 3], point: [f64; 3]) {
    fn requires_f64(_: [f64; 3]) {}
    requires_f64(barycentric);
    requires_f64(point);

    let indices = mesh.triangles()[triangle as usize];
    for (axis, &expected) in point.iter().enumerate() {
        let reconstructed = indices
            .into_iter()
            .zip(barycentric)
            .map(|(vertex, weight)| f64::from(mesh.vertices()[vertex as usize][axis]) * weight)
            .sum::<f64>();
        assert_abs_diff_eq!(reconstructed, expected, epsilon = 1.0e-12);
    }
    assert_abs_diff_eq!(barycentric.into_iter().sum::<f64>(), 1.0, epsilon = 1.0e-12);
}

fn assert_same_graph(left: &MeshIntersection, right: &MeshIntersection) {
    assert_eq!(left.points, right.points);
    assert_eq!(left.segments, right.segments);
    assert_eq!(left.paths, right.paths);
    assert_eq!(left.junctions, right.junctions);
    assert_eq!(left.point_contacts, right.point_contacts);
    assert_eq!(left.coplanar_overlaps, right.coplanar_overlaps);
    assert_eq!(
        left.diagnostics.transverse_segments,
        right.diagnostics.transverse_segments
    );
    assert_eq!(
        left.diagnostics.coplanar_boundary_segments,
        right.diagnostics.coplanar_boundary_segments
    );
    assert_eq!(
        left.diagnostics.isolated_point_contacts,
        right.diagnostics.isolated_point_contacts
    );
    assert_eq!(
        left.diagnostics.coplanar_overlap_polygons,
        right.diagnostics.coplanar_overlap_polygons
    );
    assert_eq!(
        left.diagnostics.coplanar_overlap_vertices,
        right.diagnostics.coplanar_overlap_vertices
    );
    assert_eq!(
        left.diagnostics.maximum_join_distance,
        right.diagnostics.maximum_join_distance
    );
}

fn assert_limit(
    a: &Mesh,
    b: &Mesh,
    options: IntersectionOptions,
    expected_resource: &'static str,
    expected_limit: usize,
) {
    let error = trace_mesh_intersection(MeshInstance::new(a), MeshInstance::new(b), options)
        .expect_err("the configured resource limit should reject the query");
    match error {
        IntersectionError::LimitExceeded {
            resource,
            required,
            limit,
        } => {
            assert_eq!(resource, expected_resource);
            assert_eq!(limit, expected_limit);
            assert!(required > limit);
        }
        other => panic!("expected a limit error for {expected_resource}, got {other:?}"),
    }
}

fn intersecting_cubes() -> (Mesh, Mesh, Mat4) {
    let a = primitives::cube(2.0).unwrap();
    let b = primitives::cube(2.0).unwrap();
    let transform = Mat4::from_rotation_translation(
        Quat::from_rotation_y(0.37) * Quat::from_rotation_x(-0.21),
        Vec3::new(0.31, 0.17, -0.23),
    );
    (a, b, transform)
}

#[test]
fn a_single_transverse_segment_retains_f64_source_provenance() {
    let (a, b) = crossing_triangles();
    let result = intersect(&a, &b, IntersectionOptions::default());

    assert_eq!(result.points.len(), 2);
    assert_eq!(result.segments.len(), 1);
    assert_eq!(result.paths.len(), 1);
    assert!(result.junctions.is_empty());
    assert!(result.point_contacts.is_empty());
    assert!(result.coplanar_overlaps.is_empty());
    assert_eq!(result.segments[0].kind, IntersectionSegmentKind::Transverse);
    assert_eq!(
        result.segments[0].source_pairs,
        vec![TrianglePair {
            triangle_a: 0,
            triangle_b: 0,
        }]
    );
    assert_eq!(result.paths[0].segments, vec![0]);
    assert!(!result.paths[0].closed);
    assert_eq!(result.diagnostics.transverse_segments, 1);

    for point in &result.points {
        assert_eq!(point.occurrences.len(), 1);
        let occurrence = point.occurrences[0];
        assert_eq!(
            occurrence.pair,
            TrianglePair {
                triangle_a: 0,
                triangle_b: 0,
            }
        );
        assert_f64_point_provenance(&a, 0, occurrence.barycentric_a, occurrence.position_a);
        assert_f64_point_provenance(&b, 0, occurrence.barycentric_b, occurrence.position_b);
        for axis in 0..3 {
            assert_abs_diff_eq!(
                occurrence.position[axis],
                (occurrence.position_a[axis] + occurrence.position_b[axis]) * 0.5,
                epsilon = 1.0e-12
            );
        }
    }
}

#[test]
fn triangulated_closed_meshes_produce_only_closed_canonical_paths() {
    let (a, b, transform) = intersecting_cubes();
    let first = trace_mesh_intersection(
        MeshInstance::new(&a),
        MeshInstance::with_transform(&b, transform),
        IntersectionOptions::default(),
    )
    .unwrap();
    let second = trace_mesh_intersection(
        MeshInstance::new(&a),
        MeshInstance::with_transform(&b, transform),
        IntersectionOptions::default(),
    )
    .unwrap();

    assert!(!first.segments.is_empty());
    assert!(!first.paths.is_empty());
    assert!(first.paths.iter().all(|path| path.closed));
    assert!(first.paths.iter().all(|path| path.points.len() > 3));
    assert!(
        first
            .paths
            .iter()
            .all(|path| path.points.first() == path.points.last())
    );
    assert!(
        first.paths.iter().all(|path| {
            path.points[..path.points.len() - 1].iter().min() == path.points.first()
        })
    );
    assert!(first.junctions.is_empty());
    assert!(first.point_contacts.is_empty());
    assert!(first.coplanar_overlaps.is_empty());
    assert_eq!(first, second);
}

#[test]
fn intersecting_triangulated_sheets_form_one_open_trail() {
    let horizontal = Mesh::new(
        vec![
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )
    .unwrap();
    let vertical = Mesh::new(
        vec![
            [0.0, -1.0, -1.0],
            [0.0, 1.0, -1.0],
            [0.0, 1.0, 1.0],
            [0.0, -1.0, 1.0],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )
    .unwrap();

    let result = intersect(&horizontal, &vertical, IntersectionOptions::default());

    assert_eq!(result.segments.len(), 2);
    assert_eq!(result.paths.len(), 1);
    assert_eq!(result.paths[0].segments.len(), 2);
    assert_eq!(result.paths[0].points.len(), 3);
    assert!(!result.paths[0].closed);
    assert!(result.junctions.is_empty());
    let positions = result.paths[0]
        .points
        .iter()
        .map(|&point| result.points[point as usize].position)
        .collect::<Vec<_>>();
    assert_abs_diff_eq!(positions[0][1], -1.0, epsilon = 1.0e-12);
    assert_abs_diff_eq!(positions[1][1], 0.0, epsilon = 1.0e-12);
    assert_abs_diff_eq!(positions[2][1], 1.0, epsilon = 1.0e-12);
}

#[test]
fn coplanar_area_and_boundary_policies_keep_dimensions_separate() {
    let a = triangle([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]);
    let overlap = triangle([[0.4, 0.4, 0.0], [1.4, 0.4, 0.0], [0.4, 1.4, 0.0]]);
    let boundary = triangle([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, -1.0, 0.0]]);

    let area = intersect(&a, &overlap, IntersectionOptions::default());
    assert!(area.points.is_empty());
    assert!(area.segments.is_empty());
    assert!(area.paths.is_empty());
    assert_eq!(area.coplanar_overlaps.len(), 1);
    assert_eq!(area.coplanar_overlaps[0].points.len(), 3);
    assert_eq!(area.diagnostics.coplanar_overlap_polygons, 1);
    assert_eq!(area.diagnostics.coplanar_overlap_vertices, 3);
    assert!(!area.is_empty());

    let ignored_area = intersect(
        &a,
        &overlap,
        IntersectionOptions {
            coplanar: IntersectionCoplanarPolicy::Ignore,
            ..IntersectionOptions::default()
        },
    );
    assert!(ignored_area.is_empty());

    let area_only_boundary = intersect(&a, &boundary, IntersectionOptions::default());
    assert!(area_only_boundary.is_empty());

    let retained_boundary = intersect(
        &a,
        &boundary,
        IntersectionOptions {
            coplanar: IntersectionCoplanarPolicy::PairPolygonsAndBoundary,
            ..IntersectionOptions::default()
        },
    );
    assert!(retained_boundary.coplanar_overlaps.is_empty());
    assert_eq!(retained_boundary.points.len(), 2);
    assert_eq!(retained_boundary.segments.len(), 1);
    assert_eq!(
        retained_boundary.segments[0].kind,
        IntersectionSegmentKind::CoplanarBoundary
    );
    assert_eq!(retained_boundary.paths.len(), 1);
    assert!(!retained_boundary.paths[0].closed);
    assert_eq!(retained_boundary.diagnostics.coplanar_boundary_segments, 1);
}

#[test]
fn a_transverse_tangency_is_an_isolated_point_contact() {
    let a = triangle([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]]);
    let tangent = triangle([[0.0, 0.0, 0.0], [0.0, -0.5, 1.0], [0.0, 0.5, 1.0]]);

    let result = intersect(&a, &tangent, IntersectionOptions::default());

    assert_eq!(result.points.len(), 1);
    assert!(result.segments.is_empty());
    assert!(result.paths.is_empty());
    assert!(result.junctions.is_empty());
    assert_eq!(result.point_contacts.len(), 1);
    assert_eq!(result.point_contacts[0].kind, TriangleContactKind::Point);
    assert_eq!(result.point_contacts[0].point, 0);
    assert_eq!(result.diagnostics.isolated_point_contacts, 1);
    assert!(!result.is_empty());
    assert_eq!(result.points[0].position, [0.0, 0.0, 0.0]);
}

#[test]
fn self_intersection_filters_remove_indexed_adjacency() {
    let sheet = Mesh::new(
        vec![
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )
    .unwrap();
    let collider = MeshCollider::new(&sheet);
    let options = IntersectionOptions {
        coplanar: IntersectionCoplanarPolicy::PairPolygonsAndBoundary,
        self_collision: SelfCollisionFilter::DistinctTriangles,
        ..IntersectionOptions::default()
    };

    let distinct = collider
        .trace_self_intersection(Mat4::IDENTITY, options)
        .unwrap();
    assert_eq!(distinct.segments.len(), 1);
    assert_eq!(
        distinct.segments[0].source_pairs,
        vec![TrianglePair {
            triangle_a: 0,
            triangle_b: 1,
        }]
    );

    let edge_filtered = collider
        .trace_self_intersection(
            Mat4::IDENTITY,
            IntersectionOptions {
                self_collision: SelfCollisionFilter::ExcludeSharedEdge,
                ..options
            },
        )
        .unwrap();
    assert!(edge_filtered.is_empty());

    let promoted_default = collider
        .trace_self_intersection(
            Mat4::IDENTITY,
            IntersectionOptions {
                self_collision: SelfCollisionFilter::Disabled,
                ..options
            },
        )
        .unwrap();
    assert!(promoted_default.is_empty());
}

#[test]
fn three_transverse_branches_form_a_non_manifold_junction() {
    let plane = triangle([[-4.0, -3.0, 0.0], [4.0, -3.0, 0.0], [0.0, 4.0, 0.0]]);
    let branches = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
            [1.0, 0.0, -1.0],
            [-0.5, 0.866_025_4, 1.0],
            [-0.5, 0.866_025_4, -1.0],
            [-0.5, -0.866_025_4, 1.0],
            [-0.5, -0.866_025_4, -1.0],
        ],
        vec![[0, 1, 2], [0, 3, 4], [0, 5, 6]],
    )
    .unwrap();

    let result = intersect(&plane, &branches, IntersectionOptions::default());

    assert_eq!(result.points.len(), 4);
    assert_eq!(result.segments.len(), 3);
    assert_eq!(result.paths.len(), 3);
    assert!(result.paths.iter().all(|path| !path.closed));
    assert_eq!(result.junctions.len(), 1);
    let junction = &result.junctions[0];
    assert_eq!(junction.incident_segments.len(), 3);
    assert_eq!(
        result.points[junction.point as usize].position,
        [0.0, 0.0, 0.0]
    );
    assert_eq!(junction.incident_segments, vec![0, 1, 2]);
}

#[test]
fn bvh_and_bruteforce_graphs_are_exactly_equal() {
    let (a, b, transform) = intersecting_cubes();
    let accelerated = trace_mesh_intersection(
        MeshInstance::new(&a),
        MeshInstance::with_transform(&b, transform),
        IntersectionOptions::default(),
    )
    .unwrap();
    let reference = trace_mesh_intersection(
        MeshInstance::new(&a),
        MeshInstance::with_transform(&b, transform),
        IntersectionOptions {
            broad_phase: CollisionBroadPhase::BruteForce,
            ..IntersectionOptions::default()
        },
    )
    .unwrap();

    assert_same_graph(&accelerated, &reference);
    assert_eq!(
        accelerated.diagnostics.triangle_contacts,
        reference.diagnostics.triangle_contacts
    );
    assert_eq!(reference.diagnostics.candidate_pairs, 12 * 12);
    assert!(accelerated.diagnostics.candidate_pairs < reference.diagnostics.candidate_pairs);
}

#[test]
fn common_similarity_transforms_the_graph_and_shear_is_rejected() {
    let (a, b) = crossing_triangles();
    let identity = intersect(&a, &b, IntersectionOptions::default());
    let similarity = Mat4::from_scale_rotation_translation(
        Vec3::splat(2.5),
        Quat::from_rotation_z(0.31),
        Vec3::new(3.0, -2.0, 0.75),
    );
    let transformed = trace_mesh_intersection(
        MeshInstance::with_transform(&a, similarity),
        MeshInstance::with_transform(&b, similarity),
        IntersectionOptions::default(),
    )
    .unwrap();

    assert_eq!(identity.segments, transformed.segments);
    assert_eq!(identity.paths, transformed.paths);
    assert_eq!(identity.junctions, transformed.junctions);
    assert_eq!(identity.points.len(), transformed.points.len());
    for (source, world) in identity.points.iter().zip(&transformed.points) {
        assert_eq!(source.feature_a, world.feature_a);
        assert_eq!(source.feature_b, world.feature_b);
        let expected = similarity.transform_point3(Vec3::new(
            source.position[0] as f32,
            source.position[1] as f32,
            source.position[2] as f32,
        ));
        for axis in 0..3 {
            assert_abs_diff_eq!(
                world.position[axis],
                f64::from(expected[axis]),
                epsilon = 5.0e-7
            );
        }
    }

    let shear = Mat4::from_cols_array(&[
        1.0, 0.0, 0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]);
    let error = trace_mesh_intersection(
        MeshInstance::with_transform(&a, shear),
        MeshInstance::new(&b),
        IntersectionOptions::default(),
    )
    .expect_err("shear is outside the supported similarity transforms");
    assert!(matches!(
        error,
        IntersectionError::Source(Error::UnsupportedTransform)
    ));
}

#[test]
fn invalid_tolerances_and_each_materialized_resource_limit_are_reported() {
    let (a, b) = crossing_triangles();

    for (absolute_tolerance, relative_tolerance) in [
        (-1.0, 0.0),
        (f64::NAN, 0.0),
        (f64::INFINITY, 0.0),
        (0.0, -1.0),
        (0.0, f64::NAN),
        (0.0, f64::INFINITY),
    ] {
        let error = trace_mesh_intersection(
            MeshInstance::new(&a),
            MeshInstance::new(&b),
            IntersectionOptions {
                absolute_tolerance,
                relative_tolerance,
                ..IntersectionOptions::default()
            },
        )
        .expect_err("invalid tolerances must not be silently clamped");
        assert!(matches!(error, IntersectionError::InvalidTolerance));
    }

    let limits = IntersectionLimits {
        max_broad_phase_work: 0,
        ..IntersectionLimits::default()
    };
    let error = trace_mesh_intersection(
        MeshInstance::new(&a),
        MeshInstance::new(&b),
        IntersectionOptions {
            limits,
            ..IntersectionOptions::default()
        },
    )
    .expect_err("the broad-phase work limit must stop traversal");
    assert!(matches!(
        error,
        IntersectionError::WorkLimitExceeded {
            required: 1,
            limit: 0
        }
    ));

    let limits = IntersectionLimits {
        max_candidate_pairs: 0,
        ..IntersectionLimits::default()
    };
    assert_limit(
        &a,
        &b,
        IntersectionOptions {
            limits,
            ..IntersectionOptions::default()
        },
        "candidate pairs",
        0,
    );

    let limits = IntersectionLimits {
        max_contacts: 0,
        ..IntersectionLimits::default()
    };
    assert_limit(
        &a,
        &b,
        IntersectionOptions {
            limits,
            ..IntersectionOptions::default()
        },
        "triangle contacts",
        0,
    );

    let limits = IntersectionLimits {
        max_graph_points: 1,
        ..IntersectionLimits::default()
    };
    assert_limit(
        &a,
        &b,
        IntersectionOptions {
            limits,
            ..IntersectionOptions::default()
        },
        "graph points",
        1,
    );

    let limits = IntersectionLimits {
        max_graph_segments: 0,
        ..IntersectionLimits::default()
    };
    assert_limit(
        &a,
        &b,
        IntersectionOptions {
            limits,
            ..IntersectionOptions::default()
        },
        "graph segments",
        0,
    );

    let limits = IntersectionLimits {
        max_provenance_records: 0,
        ..IntersectionLimits::default()
    };
    assert_limit(
        &a,
        &b,
        IntersectionOptions {
            limits,
            ..IntersectionOptions::default()
        },
        "provenance records",
        0,
    );

    let limits = IntersectionLimits {
        max_workspace_bytes: 0,
        ..IntersectionLimits::default()
    };
    assert_limit(
        &a,
        &b,
        IntersectionOptions {
            limits,
            ..IntersectionOptions::default()
        },
        "workspace bytes",
        0,
    );

    let limits = IntersectionLimits {
        // One candidate fits; materializing its contact evidence does not.
        max_workspace_bytes: std::mem::size_of::<TrianglePair>(),
        ..IntersectionLimits::default()
    };
    assert_limit(
        &a,
        &b,
        IntersectionOptions {
            limits,
            ..IntersectionOptions::default()
        },
        "workspace bytes",
        std::mem::size_of::<TrianglePair>(),
    );

    let overlap = triangle([[0.4, 0.4, 0.0], [1.4, 0.4, 0.0], [0.4, 1.4, 0.0]]);
    let area = triangle([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]);
    let limits = IntersectionLimits {
        max_coplanar_polygon_vertices: 2,
        ..IntersectionLimits::default()
    };
    assert_limit(
        &area,
        &overlap,
        IntersectionOptions {
            limits,
            ..IntersectionOptions::default()
        },
        "coplanar polygon vertices",
        2,
    );
}

#[test]
fn dense_bvh_scan_charges_workspace_before_visiting_the_remaining_pairs() {
    let (a, b) = crossing_triangles();
    let a = Mesh::new(a.vertices().to_vec(), vec![[0, 1, 2]; 256]).unwrap();
    let b = Mesh::new(b.vertices().to_vec(), vec![[0, 1, 2]; 256]).unwrap();
    let bytes = 4 * std::mem::size_of::<TrianglePair>();
    let options = IntersectionOptions {
        limits: IntersectionLimits {
            max_workspace_bytes: bytes,
            max_broad_phase_work: 2_048,
            ..IntersectionLimits::default()
        },
        ..IntersectionOptions::default()
    };
    // 65,536 overlapping pairs. Running the full scan before charging even
    // the first candidate buffer would exhaust the much larger work budget.
    assert_limit(&a, &b, options, "workspace bytes", bytes);
}

#[test]
fn repeated_accelerated_queries_are_bitwise_deterministic() {
    let (a, b, transform) = intersecting_cubes();
    let collider_a = MeshCollider::new(&a);
    let collider_b = MeshCollider::new(&b);
    let a = collider_a.identity();
    let b = collider_b.instance(transform).unwrap();
    let expected = a
        .trace_intersection(b, IntersectionOptions::default())
        .unwrap();

    for _ in 0..16 {
        let actual = a
            .trace_intersection(b, IntersectionOptions::default())
            .unwrap();
        assert_eq!(actual, expected);
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn accelerated_queries_are_bitwise_deterministic_across_thread_counts() {
    let a = primitives::uv_sphere(1.0, 48, 28).unwrap();
    let b = primitives::uv_sphere(0.82, 48, 28).unwrap();
    let collider_a = MeshCollider::new(&a);
    let collider_b = MeshCollider::new(&b);
    let a = collider_a.identity();
    let b = collider_b
        .instance(Mat4::from_translation(Vec3::new(0.57, 0.11, -0.08)))
        .unwrap();
    let expected = a
        .trace_intersection(b, IntersectionOptions::default())
        .unwrap();

    for thread_count in [1, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(thread_count)
            .build()
            .unwrap();
        let actual = pool.install(|| {
            a.trace_intersection(b, IntersectionOptions::default())
                .unwrap()
        });
        assert_eq!(actual, expected, "thread count {thread_count}");
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn bounded_parallel_queries_report_the_same_limit_across_thread_counts() {
    let a = triangle([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]]);
    let b = Mesh::new(
        vec![[0.0, -0.5, -1.0], [0.0, -0.5, 1.0], [0.0, 0.8, 0.0]],
        vec![[0, 1, 2]; 3_000],
    )
    .unwrap();
    let collider_a = MeshCollider::new(&a);
    let collider_b = MeshCollider::new(&b);
    let a = collider_a.identity();
    let b = collider_b.identity();

    let cases = [
        IntersectionOptions {
            broad_phase: CollisionBroadPhase::BruteForce,
            limits: IntersectionLimits {
                max_contacts: 32,
                ..IntersectionLimits::default()
            },
            ..IntersectionOptions::default()
        },
        IntersectionOptions {
            broad_phase: CollisionBroadPhase::BruteForce,
            limits: IntersectionLimits {
                max_workspace_bytes: 25_000,
                ..IntersectionLimits::default()
            },
            ..IntersectionOptions::default()
        },
    ];

    for options in cases {
        let mut expected = None;
        for thread_count in [1, 2, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(thread_count)
                .build()
                .unwrap();
            let error = pool
                .install(|| a.trace_intersection(b, options))
                .expect_err("the configured limit must reject this contact set")
                .to_string();
            if let Some(expected) = &expected {
                assert_eq!(&error, expected, "thread count {thread_count}");
            } else {
                expected = Some(error);
            }
        }
    }
}

#[test]
fn feature_identity_does_not_snap_to_the_large_operands_scale() {
    let huge = triangle([[0.0, 0.0, 0.0], [1.0e30, 0.0, 0.0], [0.0, 1.0e30, 0.0]]);
    let interior = triangle([[1.0, 1.0, -1.0], [1.0, 1.0, 1.0], [1.0, 3.0, 0.0]]);
    let interior_result = intersect(&huge, &interior, IntersectionOptions::default());
    assert_eq!(interior_result.points.len(), 2);
    assert!(
        interior_result
            .points
            .iter()
            .all(|point| { point.feature_a == IntersectionFeature::Triangle { triangle: 0 } })
    );

    let on_edge = triangle([[0.0, 1.0, -1.0], [0.0, 1.0, 1.0], [0.0, 3.0, 0.0]]);
    let edge_result = intersect(&huge, &on_edge, IntersectionOptions::default());
    assert_eq!(edge_result.points.len(), 2);
    assert!(
        edge_result
            .points
            .iter()
            .all(|point| { point.feature_a == IntersectionFeature::Edge { vertices: [0, 2] } }),
        "{:#?}",
        edge_result.points
    );
    let mut edge_positions = edge_result
        .points
        .iter()
        .map(|point| point.position)
        .collect::<Vec<_>>();
    edge_positions.sort_by(|left, right| left[1].total_cmp(&right[1]));
    assert_eq!(edge_positions, [[0.0, 1.0, 0.0], [0.0, 3.0, 0.0]]);
    for point in &edge_result.points {
        let occurrence = point.occurrences[0];
        assert_eq!(occurrence.position_a, point.position);
        assert_eq!(occurrence.position_b, point.position);
        assert_f64_point_provenance(
            &huge,
            occurrence.pair.triangle_a,
            occurrence.barycentric_a,
            occurrence.position_a,
        );
        assert_f64_point_provenance(
            &on_edge,
            occurrence.pair.triangle_b,
            occurrence.barycentric_b,
            occurrence.position_b,
        );
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn percentile_ms(samples: &[f64], percentile: f64) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let index = ((sorted.len() - 1) as f64 * percentile).round() as usize;
    sorted[index]
}

#[cfg(not(target_arch = "wasm32"))]
fn median_absolute_deviation_ms(samples: &[f64]) -> f64 {
    let median = percentile_ms(samples, 0.5);
    let deviations = samples
        .iter()
        .map(|sample| (sample - median).abs())
        .collect::<Vec<_>>();
    percentile_ms(&deviations, 0.5)
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "manual same-output performance A/B"]
fn prepared_intersection_ab_avoids_rebuilding_static_acceleration() {
    use std::hint::black_box;
    use std::time::Instant;

    const SAMPLES: usize = 31;
    let a = primitives::uv_sphere(1.0, 96, 56).unwrap();
    let b = primitives::uv_sphere(0.82, 96, 56).unwrap();
    let transform = Mat4::from_rotation_translation(
        Quat::from_rotation_y(0.29) * Quat::from_rotation_z(-0.17),
        Vec3::new(0.57, 0.11, -0.08),
    );
    let options = IntersectionOptions::default();
    let collider_a = MeshCollider::new(&a);
    let collider_b = MeshCollider::new(&b);
    let prepared_a = collider_a.identity();
    let prepared_b = collider_b.instance(transform).unwrap();
    let expected = trace_mesh_intersection(
        MeshInstance::new(&a),
        MeshInstance::with_transform(&b, transform),
        options,
    )
    .unwrap();
    let prepared = prepared_a.trace_intersection(prepared_b, options).unwrap();
    assert_eq!(
        prepared, expected,
        "the A/B lanes must produce identical output"
    );

    for _ in 0..3 {
        black_box(prepared_a.trace_intersection(prepared_b, options).unwrap());
        black_box(
            trace_mesh_intersection(
                MeshInstance::new(&a),
                MeshInstance::with_transform(&b, transform),
                options,
            )
            .unwrap(),
        );
    }

    let mut cold_ms = Vec::with_capacity(SAMPLES);
    let mut prepared_ms = Vec::with_capacity(SAMPLES);
    for sample in 0..SAMPLES {
        let measure_cold = || {
            let start = Instant::now();
            black_box(
                trace_mesh_intersection(
                    MeshInstance::new(&a),
                    MeshInstance::with_transform(&b, transform),
                    options,
                )
                .unwrap(),
            );
            start.elapsed().as_secs_f64() * 1_000.0
        };
        let measure_prepared = || {
            let start = Instant::now();
            black_box(prepared_a.trace_intersection(prepared_b, options).unwrap());
            start.elapsed().as_secs_f64() * 1_000.0
        };
        if sample % 2 == 0 {
            cold_ms.push(measure_cold());
            prepared_ms.push(measure_prepared());
        } else {
            prepared_ms.push(measure_prepared());
            cold_ms.push(measure_cold());
        }
    }

    let cold_median = percentile_ms(&cold_ms, 0.5);
    let prepared_median = percentile_ms(&prepared_ms, 0.5);
    eprintln!(
        "intersection A/B ({SAMPLES} samples): cold median/p95/p99/MAD = {:.3}/{:.3}/{:.3}/{:.3} ms; prepared = {:.3}/{:.3}/{:.3}/{:.3} ms; speedup = {:.2}x",
        cold_median,
        percentile_ms(&cold_ms, 0.95),
        percentile_ms(&cold_ms, 0.99),
        median_absolute_deviation_ms(&cold_ms),
        prepared_median,
        percentile_ms(&prepared_ms, 0.95),
        percentile_ms(&prepared_ms, 0.99),
        median_absolute_deviation_ms(&prepared_ms),
        cold_median / prepared_median,
    );
    assert!(
        prepared_median < cold_median,
        "prepared median {prepared_median:.3} ms did not beat cold median {cold_median:.3} ms"
    );
}
