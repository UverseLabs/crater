// Private prepared-contract audit, included inside certified_moments_trial::tests.
mod prepared_contract_tests {
    use super::super::super::rich_contract_tests::check_solid_geometry;
    use super::*;

    fn bits(points: &[[f32; 3]]) -> Vec<[u32; 3]> {
        points.iter().map(|p| p.map(f32::to_bits)).collect()
    }

    fn inputs(points: &[[f32; 3]]) -> Vec<Vec<[f32; 3]>> {
        let mut reversed = points.to_vec();
        reversed.reverse();
        let mut rotated = points.to_vec();
        if !rotated.is_empty() {
            rotated.rotate_left(points.len() / 3);
        }
        vec![points.to_vec(), reversed, rotated]
    }

    fn solid() -> Vec<[f32; 3]> {
        vec![
            [0.0, -0.0, 0.0],
            [-0.0, 0.0, -0.0],
            [4.0, 1.0, 0.0],
            [1.0, 3.0, 1.0],
            [0.0, 1.0, 2.0],
            [4.0, 1.0, 0.0],
            [0.0, 0.0, 0.25],
            [0.5, 0.5, 0.5],
        ]
    }

    fn options(execution: FacetFrameExecution, candidate_limit: usize) -> BoundsMethod {
        BoundsMethod::HullFacetFrames(FacetFrameOptions {
            execution,
            candidate_limit,
        })
    }

    // Exhaustive FAMILY replay, not an independent floating-point projection oracle.
    // check_solid_geometry below independently checks geometry, supports and metrics.
    fn replay_family(p: &PreparedOrientedBounds) -> (OrientedBox, usize) {
        let mut best = choose_better(
            p.bounds(BoundsMethod::AxisAligned).unwrap(),
            p.bounds(BoundsMethod::PrincipalAxes).unwrap(),
        );
        let hull = convex_hull_3d(&p.points, ConvexHullOptions::default()).unwrap();
        let count = hull.facets.iter().map(|f| f.vertices.len()).sum();
        for (fi, facet) in hull.facets.iter().enumerate() {
            let Some(normal) = facet_normal(&hull, &facet.vertices) else {
                continue;
            };
            for e in 0..facet.vertices.len() {
                let next = (e + 1) % facet.vertices.len();
                let from = hull.vertices()[facet.vertices[e] as usize].map(f64::from);
                let to = hull.vertices()[facet.vertices[next] as usize].map(f64::from);
                let Some(edge) = normalize(sub(to, from)) else {
                    continue;
                };
                let Some(axes) = canonical_frame(edge, normal) else {
                    continue;
                };
                best = choose_better(
                    best,
                    evaluate_frame(
                        &p.points,
                        &p.sorted_indices,
                        p.anchor,
                        axes,
                        p.dimension,
                        p.planar_normal,
                        FrameProvenance::HullFacetEdge {
                            facet: u32::try_from(fi).unwrap(),
                            edge_source_points: [facet.source_points[e], facet.source_points[next]],
                        },
                    ),
                );
            }
        }
        (best, count)
    }

    fn scalar_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
        (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
    }

    fn independently_check_provenance(points: &[[f32; 3]], b: &OrientedBox) -> bool {
        let FrameProvenance::HullFacetEdge {
            facet,
            edge_source_points,
        } = b.provenance
        else {
            return false;
        };
        let hull = convex_hull_3d(points, ConvexHullOptions::default()).unwrap();
        let f = &hull.facets[facet as usize];
        let edge = (0..f.vertices.len())
            .find(|&e| {
                [
                    f.source_points[e],
                    f.source_points[(e + 1) % f.vertices.len()],
                ] == edge_source_points
            })
            .expect("selected source edge must be a directed perimeter edge of selected facet");
        for (slot, source) in edge_source_points.into_iter().enumerate() {
            assert_eq!(
                points[source].map(f32::to_bits),
                hull.vertices()[f.vertices[(edge + slot) % f.vertices.len()] as usize]
                    .map(f32::to_bits)
            );
        }
        let a = points[edge_source_points[0]].map(f64::from);
        let c = points[edge_source_points[1]].map(f64::from);
        let delta: [f64; 3] = std::array::from_fn(|i| c[i] - a[i]);
        let length = scalar_dot(delta, delta).sqrt();
        assert!(length > 0.0);
        let direction = delta.map(|v| v / length);
        assert!(scalar_dot(direction, b.axes[2]).abs() <= 1.0e-9);
        assert!((scalar_dot(direction, b.axes[0]).abs() - 1.0).abs() <= 1.0e-9);
        // Independently construct a nondegenerate facet normal from source coordinates.
        let origin = points[f.source_points[0]].map(f64::from);
        let normal = (1..f.source_points.len() - 1)
            .find_map(|i| {
                let left: [f64; 3] =
                    std::array::from_fn(|j| f64::from(points[f.source_points[i]][j]) - origin[j]);
                let right: [f64; 3] = std::array::from_fn(|j| {
                    f64::from(points[f.source_points[i + 1]][j]) - origin[j]
                });
                let n = [
                    left[1] * right[2] - left[2] * right[1],
                    left[2] * right[0] - left[0] * right[2],
                    left[0] * right[1] - left[1] * right[0],
                ];
                let len = scalar_dot(n, n).sqrt();
                (len > 0.0).then(|| n.map(|v| v / len))
            })
            .expect("solid hull facet normal");
        assert!((scalar_dot(normal, b.axes[2]).abs() - 1.0).abs() <= 1.0e-9);
        true
    }

    #[test]
    fn certified_prepared_aabb_hull_full_reports_and_lazy_owned_storage() {
        let mut provenance_checks = 0;
        for mut caller in inputs(&solid()) {
            let snapshot = bits(&caller);
            assert!(certified_reductions(&caller).unwrap().is_some());
            let p = certified_prepared(&caller).unwrap();
            assert_eq!(p.point_count(), caller.len());
            assert_eq!(p.dimension(), BoundsDimension::Solid);
            assert_eq!(
                p.base_storage_bytes(),
                caller.len() * (size_of::<[f32; 3]>() + size_of::<usize>())
            );
            assert_eq!(bits(&p.points), snapshot);
            assert_eq!(p.sorted_indices, (0..caller.len()).collect::<Vec<_>>());
            assert!(p.axis_aligned.get().is_none() && p.hull.get().is_none());
            let pca = p.bounds(BoundsMethod::PrincipalAxes).unwrap();
            check_solid_rich(&caller, &pca);
            check_pca_residual(&caller, &pca);
            assert!(p.axis_aligned.get().is_none() && p.hull.get().is_none());
            let world = p.bounds(BoundsMethod::AxisAligned).unwrap();
            check_solid_geometry(&caller, &world);
            assert_eq!(
                report_bits(&world, true),
                report_bits(
                    &oriented_bounds(&caller, BoundsMethod::AxisAligned).unwrap(),
                    true
                )
            );
            assert!(p.axis_aligned.get().is_some() && p.hull.get().is_none());
            let (expected, count) = replay_family(&p);
            assert!(count > 0 && p.hull.get().is_none());
            let mut reports = Vec::new();
            for execution in [
                FacetFrameExecution::Serial,
                FacetFrameExecution::Auto,
                FacetFrameExecution::Parallel,
            ] {
                #[cfg(target_arch = "wasm32")]
                if execution == FacetFrameExecution::Parallel {
                    continue;
                }
                assert_eq!(
                    p.bounds(options(execution, count - 1)).unwrap_err(),
                    OrientedBoundsError::CandidateLimitExceeded {
                        count,
                        limit: count - 1
                    }
                );
                let b = p.bounds(options(execution, count)).unwrap();
                check_solid_geometry(&caller, &b);
                assert!(b.volume <= world.volume && b.volume <= pca.volume);
                assert_eq!(report_bits(&b, true), report_bits(&expected, true));
                provenance_checks += usize::from(independently_check_provenance(&caller, &b));
                reports.push((options(execution, count), report_bits(&b, true)));
            }
            assert!(p.hull.get().is_some());
            reports.extend([
                (BoundsMethod::PrincipalAxes, report_bits(&pca, true)),
                (BoundsMethod::AxisAligned, report_bits(&world, true)),
            ]);
            caller.fill([99.0, -88.0, 77.0]);
            for (method, expected) in reports {
                assert_eq!(report_bits(&p.bounds(method).unwrap(), true), expected);
            }
            assert_eq!(bits(&p.points), snapshot);
        }
        assert!(
            provenance_checks > 0,
            "must actually exercise selected hull edge provenance"
        );
    }

    #[test]
    fn certified_prepared_all_fallback_methods_keep_historical_bits() {
        let cases = [
            (vec![], BoundsDimension::Empty),
            (
                vec![[0.0, -0.0, 0.0], [-0.0, 0.0, -0.0]],
                BoundsDimension::Point,
            ),
            (
                vec![[0.0; 3], [1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [1.0, 2.0, 3.0]],
                BoundsDimension::Segment,
            ),
            (
                vec![[0.0; 3], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 2.0]],
                BoundsDimension::Planar,
            ),
            (
                vec![
                    [f32::MAX, 0.0, 0.0],
                    [f32::from_bits(1), 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                BoundsDimension::Solid,
            ),
        ];
        for (points, dimension) in cases {
            for input in inputs(&points) {
                assert!(certified_reductions(&input).unwrap().is_none());
                let p = certified_prepared(&input).unwrap();
                let old = PreparedOrientedBounds::from_points(&input).unwrap();
                assert_eq!(p.dimension(), dimension);
                assert_eq!(bits(&p.points), bits(&input));
                assert_eq!(p.base_storage_bytes(), old.base_storage_bytes());
                for method in [
                    BoundsMethod::AxisAligned,
                    BoundsMethod::PrincipalAxes,
                    options(FacetFrameExecution::Serial, 1000),
                    options(FacetFrameExecution::Auto, 1000),
                    options(FacetFrameExecution::Parallel, 1000),
                ] {
                    #[cfg(target_arch = "wasm32")]
                    if matches!(
                        method,
                        BoundsMethod::HullFacetFrames(FacetFrameOptions {
                            execution: FacetFrameExecution::Parallel,
                            ..
                        })
                    ) {
                        continue;
                    }
                    match (p.bounds(method), old.bounds(method)) {
                        (Ok(a), Ok(b)) => assert_eq!(report_bits(&a, true), report_bits(&b, true)),
                        (Err(a), Err(b)) => assert_eq!(a, b),
                        pair => panic!("fallback changed success/refusal: {pair:?}"),
                    }
                }
            }
        }
    }

    #[test]
    fn certified_prepared_triangle_soups_are_only_stored_points() {
        let points = solid();
        let expected = certified_prepared(&points).unwrap();
        for triangles in [
            vec![],
            vec![[0, 2, 3]],
            vec![[0, 2, 3], [3, 2, 0]],
            vec![[0, 2, 3], [0, 2, 4], [0, 2, 7]],
            vec![[0, 0, 0], [2, 2, 3]],
        ] {
            if triangles.is_empty() {
                // The public Mesh constructor rejects faceless meshes. Keep
                // the point-only case without reaching crate-private builders.
                assert!(Mesh::new(points.clone(), triangles).is_err());
                assert_eq!(bits(&expected.points), bits(&points));
                continue;
            }
            let mesh = Mesh::new(points.clone(), triangles).unwrap();
            let p = certified_prepared(mesh.vertices()).unwrap();
            for method in [
                BoundsMethod::AxisAligned,
                BoundsMethod::PrincipalAxes,
                options(FacetFrameExecution::Serial, 1000),
            ] {
                assert_eq!(
                    report_bits(&p.bounds(method).unwrap(), true),
                    report_bits(&expected.bounds(method).unwrap(), true)
                );
            }
            assert_eq!(bits(mesh.vertices()), bits(&points));
        }
    }

    #[test]
    fn certified_prepared_reports_first_bad_original_source_point() {
        for count in [8, 65, 129] {
            for bad_index in [0, count / 2, count - 1] {
                for axis in 0..3 {
                    for invalid in [
                        f32::INFINITY,
                        f32::NEG_INFINITY,
                        f32::from_bits(0x7f80_0001),
                    ] {
                        let base = solid();
                        let mut input: Vec<_> = (0..count).map(|i| base[i % base.len()]).collect();
                        input[bad_index][axis] = invalid;
                        if bad_index + 1 < count {
                            input[bad_index + 1][0] = f32::NAN;
                        }
                        let snapshot = bits(&input);
                        let expected = OrientedBoundsError::NonFinitePoint { index: bad_index };
                        assert_eq!(certified_prepared(&input).unwrap_err(), expected);
                        assert_eq!(certified_bounds(&input).unwrap_err(), expected);
                        assert_eq!(bits(&input), snapshot);
                    }
                }
            }
        }
    }
}
