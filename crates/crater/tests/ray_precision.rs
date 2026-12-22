use crater::{
    Mesh, MeshQuery, MeshQueryBuildStrategy, MeshQueryRefitOptions, MeshQueryUpdateKind,
    PreparedRayBatch, Ray, RayHit, RefittableMeshQuery, Vec3,
};

#[derive(Clone, Copy)]
struct ExpectedHit {
    triangle: u32,
    distance: f64,
    barycentric: [f64; 3],
    front_face: bool,
    normal_z: f32,
}

struct Probe {
    ray: Ray,
    limit: f32,
    expected: Vec<ExpectedHit>,
}

fn assert_f32_rounding(actual: f32, expected: f64) {
    assert!(actual.is_finite());
    let rounded = expected as f32;
    let ulp = f64::from((rounded.next_up() - rounded).abs())
        .max(f64::from((rounded - rounded.next_down()).abs()));
    // Public outputs are f32. Two adjacent representable steps allow the
    // final conversion and one preceding rounded arithmetic operation.
    assert!(
        (f64::from(actual) - expected).abs() <= 2.0 * ulp,
        "actual={actual:?}, expected={expected:?}, ulp={ulp:?}"
    );
}

fn assert_analytical_hit(hit: RayHit, ray: Ray, expected: ExpectedHit) {
    assert_eq!(hit.triangle, expected.triangle);
    assert_eq!(hit.front_face, expected.front_face);
    assert_eq!(hit.geometric_normal, Vec3::Z * expected.normal_z);
    assert_f32_rounding(hit.distance, expected.distance);
    for axis in 0..3 {
        assert_f32_rounding(hit.barycentric[axis], expected.barycentric[axis]);
        let origin = f64::from(ray.origin()[axis]);
        let direction = f64::from(ray.direction()[axis]);
        let point = origin + direction * expected.distance;
        // This is the f32 ray-materialization error budget, not a tolerance
        // proportional to the fixture bounding box: rounded t, multiply, add.
        let distance_error = (f64::from(hit.distance) - expected.distance).abs();
        let rounding_error = f64::from(f32::EPSILON)
            * (origin.abs() + (direction * f64::from(hit.distance)).abs())
            + 2.0 * f64::from(f32::from_bits(1));
        assert!(hit.position[axis].is_finite());
        assert!(
            (f64::from(hit.position[axis]) - point).abs()
                <= direction.abs() * distance_error + rounding_error,
            "axis={axis}, actual={:?}, analytical={point:?}",
            hit.position[axis]
        );
    }
}

fn check_probes(mesh: &Mesh, probes: &[Probe]) {
    let mut strategy_reference = None;
    for strategy in [
        MeshQueryBuildStrategy::TraceOptimized,
        MeshQueryBuildStrategy::FastBuild,
    ] {
        let immutable = MeshQuery::new_with_strategy(mesh, strategy);
        let refittable = RefittableMeshQuery::new_with_options(
            mesh,
            MeshQueryRefitOptions {
                build_strategy: strategy,
                ..MeshQueryRefitOptions::default()
            },
        )
        .unwrap();
        let mut all_hits = Vec::new();
        for probe in probes {
            let hits = immutable.raycast_all(probe.ray, probe.limit);
            assert_eq!(hits.len(), probe.expected.len(), "{strategy:?}");
            for (&hit, &expected) in hits.iter().zip(&probe.expected) {
                assert_analytical_hit(hit, probe.ray, expected);
            }
            assert_eq!(
                immutable.raycast_max(probe.ray, probe.limit),
                hits.first().copied()
            );
            assert_eq!(
                refittable.raycast_max(probe.ray, probe.limit),
                hits.first().copied()
            );
            assert_eq!(refittable.raycast_all(probe.ray, probe.limit), hits);
            all_hits.push(hits);
        }
        if let Some(reference) = &strategy_reference {
            assert_eq!(&all_hits, reference);
        } else {
            strategy_reference = Some(all_hits.clone());
        }
        // Cross the parallel batch threshold to include deferred-normal paths.
        let rays = probes
            .iter()
            .cycle()
            .take(513)
            .map(|probe| (probe.ray, probe.limit))
            .collect::<Vec<_>>();
        let expected_all = all_hits
            .iter()
            .cycle()
            .take(513)
            .cloned()
            .collect::<Vec<_>>();
        let expected_nearest = expected_all
            .iter()
            .map(|hits| hits.first().copied())
            .collect::<Vec<_>>();
        let prepared = PreparedRayBatch::new(&rays);
        let mut compact = Vec::new();
        immutable.raycast_prepared_projections_into(&prepared, &mut compact);
        assert_eq!(compact.len(), expected_nearest.len());
        for (actual, expected) in compact.iter().zip(&expected_nearest) {
            assert_eq!(actual.is_some(), expected.is_some());
            if let (Some(actual), Some(expected)) = (actual, expected) {
                assert_eq!(actual.distance.to_bits(), expected.distance.to_bits());
                assert_eq!(
                    actual.position.to_array().map(f32::to_bits),
                    expected.position.to_array().map(f32::to_bits)
                );
            }
        }
        assert_eq!(immutable.raycast_max_batch(&rays), expected_nearest);
        assert_eq!(refittable.raycast_max_batch(&rays), expected_nearest);
        let mut prepared_hits = Vec::new();
        refittable.raycast_prepared_max_batch_into(&prepared, &mut prepared_hits);
        assert_eq!(prepared_hits, expected_nearest);
        refittable
            .snapshot()
            .raycast_prepared_max_batch_into(&prepared, &mut prepared_hits);
        assert_eq!(prepared_hits, expected_nearest);
        let empty = PreparedRayBatch::new(&[]);
        refittable.raycast_prepared_max_batch_into(&empty, &mut prepared_hits);
        assert!(prepared_hits.is_empty());
        assert_eq!(immutable.raycast_all_batch(&rays), expected_all);
        assert_eq!(refittable.raycast_all_batch(&rays), expected_all);
        assert_eq!(
            immutable
                .raycast_max_batch_bounded(&rays, u64::MAX)
                .unwrap(),
            expected_nearest
        );
        assert_eq!(
            refittable
                .raycast_max_batch_bounded(&rays, u64::MAX)
                .unwrap(),
            expected_nearest
        );
        assert_eq!(
            immutable
                .raycast_all_batch_bounded(&rays, u64::MAX, usize::MAX)
                .unwrap(),
            expected_all
        );
        assert_eq!(
            refittable
                .raycast_all_batch_bounded(&rays, u64::MAX, usize::MAX)
                .unwrap(),
            expected_all
        );
        assert_eq!(refittable.try_materialize_mesh().unwrap(), *mesh);
    }
}

#[test]
fn nondegenerate_thin_triangles_survive_reflection_and_soup_multiplicity() {
    let height = 2.0_f32.powi(-30);
    for reflection in [1.0, -1.0] {
        let mesh = Mesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [reflection, 0.0, 0.0],
                [0.0, height, 0.0],
                [2.0 * reflection, 0.0, 0.0],
                [0.0, -height, 0.0],
                [0.0, 0.0, -2.0],
                [reflection, 0.0, -2.0],
                [0.0, height, -2.0],
            ],
            vec![
                [0, 1, 2],
                [0, 1, 2],
                [0, 2, 1], // Duplicate and reversed facets.
                [0, 0, 1],
                [0, 1, 3], // Point/line degeneracies must not hit.
                [1, 0, 4], // Another open facet sharing the overused edge.
                [5, 6, 7],
            ],
        )
        .unwrap();
        assert!(mesh.topology_report().non_manifold_edges > 0);
        assert!(mesh.topology_report().boundary_edges > 0);
        for from_above in [true, false] {
            let ray = Ray::new(
                Vec3::new(
                    reflection * 0.25,
                    height * 0.25,
                    if from_above { 1.0 } else { -3.0 },
                ),
                if from_above { -Vec3::Z } else { Vec3::Z },
            )
            .unwrap();
            let make = |triangle, distance, reversed| ExpectedHit {
                triangle,
                distance,
                barycentric: [0.5, 0.25, 0.25],
                front_face: ((reflection > 0.0) == from_above) != reversed,
                normal_z: if reversed { -reflection } else { reflection },
            };
            let top_distance = if from_above { 1.0 } else { 3.0 };
            let bottom_distance = if from_above { 3.0 } else { 1.0 };
            let mut hits = vec![
                make(0, top_distance, false),
                make(1, top_distance, false),
                make(2, top_distance, true),
                make(6, bottom_distance, false),
            ];
            hits.sort_by(|left, right| {
                left.distance
                    .total_cmp(&right.distance)
                    .then_with(|| left.triangle.cmp(&right.triangle))
            });
            check_probes(
                &mesh,
                &[
                    Probe {
                        ray,
                        limit: 1.0_f32.next_down(),
                        expected: vec![],
                    },
                    Probe {
                        ray,
                        limit: 1.0,
                        expected: hits
                            .iter()
                            .copied()
                            .filter(|hit| hit.distance == 1.0)
                            .collect(),
                    },
                    Probe {
                        ray,
                        limit: 3.0_f32.next_down(),
                        expected: hits
                            .iter()
                            .copied()
                            .filter(|hit| hit.distance == 1.0)
                            .collect(),
                    },
                    Probe {
                        ray,
                        limit: 3.0,
                        expected: hits,
                    },
                ],
            );
        }
    }
}

#[test]
fn grazing_plane_hits_use_the_serialized_ray_not_an_angle_rejection_epsilon() {
    let mesh = Mesh::new(
        vec![[-4.0, -4.0, 0.0], [4.0, -4.0, 0.0], [-4.0, 4.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let probes = [4, 12, 20, 24, 30].map(|exponent| {
        let slope = 2.0_f32.powi(-exponent);
        let ray = Ray::new(
            Vec3::new(-3.0, -1.0, 2.0 * slope),
            Vec3::new(1.0, 0.0, -slope),
        )
        .unwrap();
        // Independent plane equation z=0, evaluated from the actual f32 ray.
        let distance = -f64::from(ray.origin().z) / f64::from(ray.direction().z);
        let x = f64::from(ray.origin().x) + distance * f64::from(ray.direction().x);
        let u = (x + 4.0) / 8.0;
        let v = 3.0 / 8.0;
        Probe {
            ray,
            limit: (distance as f32).next_up(),
            expected: vec![ExpectedHit {
                triangle: 0,
                distance,
                barycentric: [1.0 - u - v, u, v],
                front_face: true,
                normal_z: 1.0,
            }],
        }
    });
    check_probes(&mesh, &probes);
}

#[test]
fn finite_power_of_two_scales_preserve_distance_barycentrics_and_normals() {
    for exponent in [-60, -30, 0, 30, 60] {
        let scale = 2.0_f32.powi(exponent);
        let mesh = Mesh::new(
            vec![[0.0, 0.0, 0.0], [scale, 0.0, 0.0], [0.0, scale, 0.0]],
            vec![[0, 1, 2]],
        )
        .unwrap();
        let ray = Ray::new(Vec3::new(scale * 0.25, scale * 0.25, scale), -Vec3::Z).unwrap();
        check_probes(
            &mesh,
            &[
                Probe {
                    ray,
                    limit: scale.next_down(),
                    expected: vec![],
                },
                Probe {
                    ray,
                    limit: scale,
                    expected: vec![ExpectedHit {
                        triangle: 0,
                        distance: f64::from(scale),
                        barycentric: [0.5, 0.25, 0.25],
                        front_face: true,
                        normal_z: 1.0,
                    }],
                },
            ],
        );
    }
}

#[test]
fn dyadic_shared_edges_vertices_and_zero_distance_preserve_all_source_hits() {
    // Exact dyadic boundary probes, not a claim of general watertight predicates.
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )
    .unwrap();
    let make = |triangle, barycentric| ExpectedHit {
        triangle,
        distance: 1.0,
        barycentric,
        front_face: true,
        normal_z: 1.0,
    };
    let probes = [
        Probe {
            ray: Ray::new(Vec3::new(0.5, 0.5, 1.0), -Vec3::Z).unwrap(),
            limit: 1.0,
            expected: vec![make(0, [0.5, 0.0, 0.5]), make(1, [0.5, 0.5, 0.0])],
        },
        Probe {
            ray: Ray::new(Vec3::new(0.0, 0.0, 1.0), -Vec3::Z).unwrap(),
            limit: 1.0,
            expected: vec![make(0, [1.0, 0.0, 0.0]), make(1, [1.0, 0.0, 0.0])],
        },
        Probe {
            ray: Ray::new(Vec3::new(1.0, 1.0, 1.0), -Vec3::Z).unwrap(),
            limit: 1.0,
            expected: vec![make(0, [0.0, 0.0, 1.0]), make(1, [0.0, 1.0, 0.0])],
        },
        Probe {
            ray: Ray::new(Vec3::new(0.5, 0.0, 1.0), -Vec3::Z).unwrap(),
            limit: 1.0,
            expected: vec![make(0, [0.5, 0.5, 0.0])],
        },
        Probe {
            ray: Ray::new(Vec3::new(-f32::EPSILON, 0.5, 1.0), -Vec3::Z).unwrap(),
            limit: 1.0,
            expected: vec![],
        },
        Probe {
            ray: Ray::new(Vec3::new(0.5, 0.5, 0.0), Vec3::Z).unwrap(),
            limit: 0.0,
            expected: vec![
                ExpectedHit {
                    distance: 0.0,
                    front_face: false,
                    ..make(0, [0.5, 0.0, 0.5])
                },
                ExpectedHit {
                    distance: 0.0,
                    front_face: false,
                    ..make(1, [0.5, 0.5, 0.0])
                },
            ],
        },
    ];
    check_probes(&mesh, &probes);
}

#[test]
fn thin_facet_precision_survives_actual_refits_and_source_restoration() {
    let height = 2.0_f32.powi(-30);
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, height, 0.0],
            [10.0, 0.0, 0.0],
            [11.0, 0.0, 0.0],
            [10.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )
    .unwrap();
    for strategy in [
        MeshQueryBuildStrategy::TraceOptimized,
        MeshQueryBuildStrategy::FastBuild,
    ] {
        let mut query = RefittableMeshQuery::new_with_options(
            &mesh,
            MeshQueryRefitOptions {
                build_strategy: strategy,
                rebuild_dirty_triangle_fraction: 1.0,
                minimum_quality_rebuild_triangles: usize::MAX,
                ..MeshQueryRefitOptions::default()
            },
        )
        .unwrap();
        for z in [0.5, -0.5, 0.0] {
            let report = query
                .update_positions(0, &[[0.0, 0.0, z], [1.0, 0.0, z], [0.0, height, z]])
                .unwrap();
            assert_eq!(report.kind, MeshQueryUpdateKind::Refit);
            let ray = Ray::new(Vec3::new(0.25, height * 0.25, z + 1.0), -Vec3::Z).unwrap();
            let hit = query.raycast_max(ray, 1.0).unwrap();
            assert_analytical_hit(
                hit,
                ray,
                ExpectedHit {
                    triangle: 0,
                    distance: 1.0,
                    barycentric: [0.5, 0.25, 0.25],
                    front_face: true,
                    normal_z: 1.0,
                },
            );
            let rebuilt = query.try_mesh_query_snapshot().unwrap();
            assert_eq!(Some(hit), rebuilt.raycast_max(ray, 1.0));
            let rays = vec![(ray, 1.0); 513];
            let prepared = PreparedRayBatch::new(&rays);
            let expected = vec![Some(hit); rays.len()];
            let mut prepared_hits = Vec::new();
            query.raycast_prepared_max_batch_into(&prepared, &mut prepared_hits);
            assert_eq!(prepared_hits, expected);
            assert_eq!(query.raycast_all(ray, 1.0), vec![hit]);
            assert_eq!(query.triangles(), mesh.triangles());
            assert_eq!(query.source_mesh(), &mesh);
        }
        assert_eq!(query.try_materialize_mesh().unwrap(), mesh);
    }
}

#[test]
fn nonzero_subnormal_ray_axis_reaches_a_finite_plane_hit() {
    let distance = 2.0_f32.powi(30);
    let mesh = Mesh::new(
        vec![
            [distance * 0.5, -1.0, 0.0],
            [distance * 1.5, -1.0, 0.0],
            [distance, 1.0, 0.0],
        ],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let ray = Ray::from_normalized(
        Vec3::new(0.0, 0.0, 2.0_f32.powi(-100)),
        Vec3::new(1.0, 0.0, -f32::from_bits(1 << 19)), // -2^-130
    )
    .unwrap();
    check_probes(
        &mesh,
        &[
            Probe {
                ray,
                limit: distance.next_down(),
                expected: vec![],
            },
            Probe {
                ray,
                limit: distance,
                expected: vec![ExpectedHit {
                    triangle: 0,
                    distance: f64::from(distance),
                    barycentric: [0.25, 0.25, 0.5],
                    front_face: true,
                    normal_z: 1.0,
                }],
            },
        ],
    );
}

fn check_non_axis_boundary(
    mesh: &Mesh,
    ray: Ray,
    dominant_axis: usize,
    expected_barycentrics: &[[f64; 3]],
    reversed_triangle: u32,
) {
    for strategy in [
        MeshQueryBuildStrategy::TraceOptimized,
        MeshQueryBuildStrategy::FastBuild,
    ] {
        let query = MeshQuery::new_with_strategy(mesh, strategy);
        let refittable = RefittableMeshQuery::new_with_options(
            mesh,
            MeshQueryRefitOptions {
                build_strategy: strategy,
                ..MeshQueryRefitOptions::default()
            },
        )
        .unwrap();
        let hits = query.raycast_all(ray, 2.0);
        assert_eq!(hits.len(), expected_barycentrics.len());
        for (index, hit) in hits.iter().enumerate() {
            assert_eq!(hit.triangle, index as u32);
            assert_f32_rounding(hit.distance, 1.0);
            let reversed = hit.triangle == reversed_triangle;
            let mut normal = Vec3::ZERO;
            normal[dominant_axis] = if reversed { -1.0 } else { 1.0 };
            assert_eq!(hit.geometric_normal, normal);
            assert_eq!(
                hit.front_face,
                (ray.direction()[dominant_axis] < 0.0) != reversed
            );
            for (axis, &expected) in expected_barycentrics[index].iter().enumerate() {
                assert_f32_rounding(hit.barycentric[axis], expected);
                assert_f32_rounding(hit.position[axis], f64::from(ray.direction()[axis]));
            }
        }
        assert_eq!(query.raycast_max(ray, 2.0), hits.first().copied());
        assert_eq!(refittable.raycast_max(ray, 2.0), hits.first().copied());
        assert_eq!(refittable.raycast_all(ray, 2.0), hits);

        // Identity transforms must not change a serialized direction or
        // reclassify a boundary hit through another normalization round.
        let identity = query.instance(crater::Mat4::IDENTITY).unwrap();
        assert_eq!(identity.raycast_max(ray, 2.0), hits.first().copied());
        assert_eq!(identity.raycast_all(ray, 2.0), hits);
        let rays = vec![(ray, 2.0); 513];
        assert_eq!(
            identity.raycast_max_batch_bounded(&rays, u64::MAX).unwrap(),
            vec![hits.first().copied(); rays.len()]
        );
        assert_eq!(
            identity
                .raycast_all_batch_bounded(&rays, u64::MAX, usize::MAX)
                .unwrap(),
            vec![hits; rays.len()]
        );
        assert_eq!(refittable.try_materialize_mesh().unwrap(), *mesh);
    }
}

#[test]
fn non_axis_source_vertex_and_shared_edge_hits_survive_each_dominant_axis_and_sign() {
    for dominant_axis in 0..3 {
        let x = (dominant_axis + 1) % 3;
        let y = (x + 1) % 3;
        for sign in [-1.0, 1.0] {
            let mut direction = Vec3::ZERO;
            direction[dominant_axis] = 0.770_154_06 * sign;
            direction[x] = 0.449_256_54 * sign;
            direction[y] = 0.451_771_05 * sign;
            let ray = Ray::new(Vec3::ZERO, direction).unwrap();
            // Reuse the exact public ray bits as the source vertex, so t=1
            // is an analytical hit even when normalization is not idempotent.
            let target = ray.direction();
            let mut b = target;
            b[x] += 1.0;
            let mut c = target;
            c[y] += 1.0;
            let vertex_mesh = Mesh::new(
                vec![target.to_array(), b.to_array(), c.to_array()],
                vec![[0, 1, 2], [0, 1, 2], [0, 2, 1]],
            )
            .unwrap();
            check_non_axis_boundary(&vertex_mesh, ray, dominant_axis, &[[1.0, 0.0, 0.0]; 3], 2);

            // The edge varies only in x. Its other two coordinates equal the
            // ray's source-vertex coordinates exactly; no midpoint rounding is
            // used to construct the boundary condition.
            let mut a = target;
            a[x] = -1.0;
            let mut b = target;
            b[x] = 1.0;
            let mut upper = target;
            upper[y] += 1.0;
            let mut lower = target;
            lower[y] -= 1.0;
            let edge_mesh = Mesh::new(
                vec![
                    a.to_array(),
                    b.to_array(),
                    upper.to_array(),
                    lower.to_array(),
                ],
                vec![[0, 1, 2], [1, 0, 3], [0, 1, 2], [0, 2, 1]],
            )
            .unwrap();
            let fraction = (f64::from(target[x]) + 1.0) / 2.0;
            check_non_axis_boundary(
                &edge_mesh,
                ray,
                dominant_axis,
                &[
                    [1.0 - fraction, fraction, 0.0],
                    [fraction, 1.0 - fraction, 0.0],
                    [1.0 - fraction, fraction, 0.0],
                    [1.0 - fraction, 0.0, fraction],
                ],
                3,
            );
        }
    }
}

#[test]
fn exactly_collinear_oblique_soup_does_not_gain_surface_hits_after_projection() {
    // Coordinates are integer multiples of 16, including after translation;
    // the source remains exactly collinear in its serialized f32 values.
    let step = Vec3::new(262_128.0, 131_056.0, 65_520.0);
    for translation in [
        Vec3::ZERO,
        Vec3::new(67_108_864.0, -33_554_432.0, 16_777_216.0),
    ] {
        for sign in [-1.0, 1.0] {
            let a = translation;
            let b = translation + step * sign;
            let c = translation + step * (2.0 * sign);
            let cross = (b.as_dvec3() - a.as_dvec3()).cross(c.as_dvec3() - a.as_dvec3());
            assert_eq!(cross.to_array(), [0.0; 3]);
            let mesh = Mesh::new(
                vec![a.to_array(), b.to_array(), c.to_array()],
                vec![[0, 1, 2], [2, 1, 0], [0, 1, 2], [0, 0, 1]],
            )
            .unwrap();
            let offset = Vec3::new(64.0, 160.0, 352.0);
            let probes = [
                Probe {
                    ray: Ray::new(a, Vec3::new(0.77, -0.45, 0.46)).unwrap(),
                    limit: f32::INFINITY,
                    expected: vec![],
                },
                Probe {
                    ray: Ray::new(a + offset, -offset).unwrap(),
                    limit: f32::INFINITY,
                    expected: vec![],
                },
                Probe {
                    ray: Ray::new(b + offset, -offset).unwrap(),
                    limit: f32::INFINITY,
                    expected: vec![],
                },
                Probe {
                    ray: Ray::new(c, -step * sign).unwrap(),
                    limit: f32::INFINITY,
                    expected: vec![],
                },
            ];
            check_probes(&mesh, &probes);
        }
    }
}
