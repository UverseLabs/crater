use approx::assert_abs_diff_eq;
use crater::Mesh;
use crater::geodesic::{
    BoundaryPolicy, DegenerateTrianglePolicy, GeodesicError, GeodesicMode, GeodesicOptions,
    NonManifoldPolicy, OrientationPolicy, SurfaceGeodesic, SurfacePointProvenance,
};

#[test]
fn edge_distance_and_path_retain_source_provenance() {
    let mesh = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let graph = SurfaceGeodesic::new(&mesh, GeodesicOptions::default()).unwrap();
    let field = graph.distances(&[0]).unwrap();

    assert_abs_diff_eq!(field.vertex_distance(1).unwrap().unwrap(), 1.0);
    assert_abs_diff_eq!(field.vertex_distance(2).unwrap().unwrap(), 2.0_f64.sqrt());
    let path = field.shortest_path_to(2).unwrap().unwrap();
    assert_eq!(path.source_vertex, 0);
    assert_eq!(path.target_vertex, 2);
    assert_eq!(path.points.len(), 2);
    assert_eq!(
        path.points[0].provenance,
        SurfacePointProvenance::Vertex { vertex: 0 }
    );
    assert_eq!(
        path.points[1].provenance,
        SurfacePointProvenance::Vertex { vertex: 2 }
    );
}

#[test]
fn edge_paths_match_the_native_meshlib_capability_fixtures() {
    let cases = [
        (
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
            0,
            3,
            1.0,
            0,
            0,
        ),
        (
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0, 1, 2], [0, 2, 3]],
            0,
            2,
            2.0_f64.sqrt(),
            4,
            0,
        ),
        (
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]],
            vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
            2,
            4,
            2.0,
            6,
            1,
        ),
    ];
    for (vertices, faces, source, target, expected, boundary, non_manifold) in cases {
        let mesh = Mesh::new(vertices, faces).unwrap();
        let graph = SurfaceGeodesic::new(&mesh, GeodesicOptions::default()).unwrap();
        assert_eq!(graph.topology().boundary_edge_count, boundary);
        assert_eq!(graph.topology().non_manifold_edge_count, non_manifold);
        let field = graph.distances(&[source]).unwrap();
        let distance = field.vertex_distance(target).unwrap().unwrap();
        assert_abs_diff_eq!(distance, expected, epsilon = 1.0e-6);
        let path = field.shortest_path_to(target).unwrap().unwrap();
        assert_eq!(path.source_vertex, source);
        assert_eq!(path.target_vertex, target);
        assert_abs_diff_eq!(path.distance, expected, epsilon = 1.0e-6);
    }
}

#[test]
fn triangle_steiner_crosses_face_interiors_and_reports_every_kind_of_node() {
    let mesh = unit_square();
    let edge_graph = SurfaceGeodesic::new(&mesh, GeodesicOptions::default()).unwrap();
    let steiner_graph = SurfaceGeodesic::new(
        &mesh,
        GeodesicOptions {
            mode: GeodesicMode::TriangleSteiner,
            ..GeodesicOptions::default()
        },
    )
    .unwrap();
    let edge_field = edge_graph.distances(&[1]).unwrap();
    let steiner_field = steiner_graph.distances(&[1]).unwrap();

    assert_abs_diff_eq!(edge_field.vertex_distance(3).unwrap().unwrap(), 2.0);
    assert_abs_diff_eq!(
        steiner_field.vertex_distance(3).unwrap().unwrap(),
        2.0_f64.sqrt(),
        epsilon = 1.0e-6
    );
    let path = steiner_field.shortest_path_to(3).unwrap().unwrap();
    assert!(path.points.iter().any(|point| matches!(
        point.provenance,
        SurfacePointProvenance::TriangleCentroid { .. }
    )));
    let midpoint = path
        .points
        .iter()
        .find_map(|point| match &point.provenance {
            SurfacePointProvenance::EdgeMidpoint {
                vertices,
                incident_triangles,
            } => Some((*vertices, incident_triangles.clone())),
            _ => None,
        })
        .unwrap();
    assert_eq!(midpoint.0, [0, 2]);
    assert_eq!(&*midpoint.1, &[0, 1]);
}

#[test]
fn multisource_ties_choose_lower_source_independent_of_input_order() {
    let mesh = Mesh::new(
        vec![
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        vec![[0, 1, 3], [1, 2, 3]],
    )
    .unwrap();
    let graph = SurfaceGeodesic::new(&mesh, GeodesicOptions::default()).unwrap();
    let left_first = graph.distances(&[0, 2, 2]).unwrap();
    let right_first = graph.distances(&[2, 0]).unwrap();

    assert_eq!(left_first.source_vertices(), &[0, 2]);
    assert_eq!(
        left_first.vertex_distances(),
        right_first.vertex_distances()
    );
    assert_eq!(left_first.nearest_source(1).unwrap(), Some(0));
    assert_eq!(right_first.nearest_source(1).unwrap(), Some(0));
}

#[test]
fn dynamic_range_routes_follow_accumulated_f64_before_source_id_tie_breaking() {
    // Both source-to-target routes have the same four mathematical segment
    // lengths. Their opposite addition orders round differently in IEEE f64,
    // so the smaller stored distance wins even though its source ID is higher.
    let large = 2.0_f32.powi(100);
    let small = 3.0 * 2.0_f32.powi(46);
    let large_half = large * 0.5;
    let small_half = small * 0.5;
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],                // 0: lower source, small-first route
            [0.0, 0.0, 0.0],                // 1: higher source, large-first route
            [0.0, 0.0, 0.0],                // 2: shared target
            [large, 0.0, 0.0],              // 3
            [0.0, 0.0, 0.0],                // 4
            [small, 0.0, 0.0],              // 5
            [small, 0.0, 0.0],              // 6
            [0.0, 0.0, 0.0],                // 7
            [large, 0.0, 0.0],              // 8
            [large_half, large_half, 0.0],  // 9
            [large_half, -large_half, 0.0], // 10
            [small_half, small_half, 0.0],  // 11
            [small_half, -small_half, 0.0], // 12
            [small_half, small_half, 0.0],  // 13
            [small_half, -small_half, 0.0], // 14
            [large_half, large_half, 0.0],  // 15
            [large_half, -large_half, 0.0], // 16
        ],
        vec![
            [1, 9, 3],
            [3, 10, 4],
            [4, 11, 5],
            [5, 12, 2],
            [0, 13, 6],
            [6, 14, 7],
            [7, 15, 8],
            [8, 16, 2],
        ],
    )
    .unwrap();
    let large = f64::from(large);
    let small = f64::from(small);
    let large_first = ((large + large) + small) + small;
    let small_first = ((small + small) + large) + large;
    assert!(large_first < small_first);

    let field = SurfaceGeodesic::new(&mesh, GeodesicOptions::default())
        .unwrap()
        .distances(&[0, 1])
        .unwrap();

    assert_eq!(field.vertex_distance(2).unwrap(), Some(large_first));
    assert_eq!(field.nearest_source(2).unwrap(), Some(1));
    assert_eq!(field.shortest_path_to(2).unwrap().unwrap().source_vertex, 1);
}

#[test]
fn disconnected_components_stay_infinite_and_have_no_invented_path() {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [4.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [4.0, 1.0, 0.0],
            [9.0, 9.0, 9.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )
    .unwrap();
    let graph = SurfaceGeodesic::new(&mesh, GeodesicOptions::default()).unwrap();
    assert_eq!(graph.topology().traversal_component_count, 3);
    assert_eq!(graph.topology().traversal_isolated_vertex_count, 1);
    assert_eq!(graph.vertex_components(), &[0, 0, 0, 1, 1, 1, 2]);

    let field = graph.distances(&[0]).unwrap();
    assert_eq!(field.vertex_distance(4).unwrap(), None);
    assert!(field.vertex_distances()[4].is_infinite());
    assert_eq!(field.nearest_source(4).unwrap(), None);
    assert_eq!(field.shortest_path_to(4).unwrap(), None);
}

#[test]
fn topology_policies_report_or_reject_open_non_manifold_and_orientation_conflicts() {
    let non_manifold = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    )
    .unwrap();
    let permissive = SurfaceGeodesic::new(&non_manifold, GeodesicOptions::default()).unwrap();
    assert_eq!(permissive.topology().non_manifold_edge_count, 1);
    assert_eq!(permissive.topology().boundary_edge_count, 6);
    assert!(
        permissive
            .distances(&[2])
            .unwrap()
            .vertex_distance(4)
            .unwrap()
            .is_some()
    );

    assert!(matches!(
        SurfaceGeodesic::new(
            &non_manifold,
            GeodesicOptions {
                non_manifold_policy: NonManifoldPolicy::Reject,
                ..GeodesicOptions::default()
            }
        ),
        Err(GeodesicError::NonManifoldMeshRejected {
            non_manifold_edge_count: 1
        })
    ));
    assert!(matches!(
        SurfaceGeodesic::new(
            &non_manifold,
            GeodesicOptions {
                boundary_policy: BoundaryPolicy::Reject,
                ..GeodesicOptions::default()
            }
        ),
        Err(GeodesicError::OpenMeshRejected { .. })
    ));

    let orientation_conflict = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [1, 2, 3]],
    )
    .unwrap();
    assert!(matches!(
        SurfaceGeodesic::new(
            &orientation_conflict,
            GeodesicOptions {
                orientation_policy: OrientationPolicy::RejectConflicts,
                ..GeodesicOptions::default()
            }
        ),
        Err(GeodesicError::OrientationConflictRejected {
            orientation_conflict_count: 1
        })
    ));
}

#[test]
fn degenerate_policy_keeps_skips_or_rejects_edges_without_repairing_source() {
    let mesh = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .unwrap();

    let kept = SurfaceGeodesic::new(&mesh, GeodesicOptions::default()).unwrap();
    assert_eq!(kept.topology().degenerate_triangle_count, 1);
    assert_abs_diff_eq!(
        kept.distances(&[0])
            .unwrap()
            .vertex_distance(2)
            .unwrap()
            .unwrap(),
        2.0
    );

    let skipped = SurfaceGeodesic::new(
        &mesh,
        GeodesicOptions {
            degenerate_policy: DegenerateTrianglePolicy::Skip,
            ..GeodesicOptions::default()
        },
    )
    .unwrap();
    assert_eq!(skipped.topology().traversal_component_count, 3);
    assert_eq!(
        skipped.distances(&[0]).unwrap().vertex_distance(2).unwrap(),
        None
    );
    assert_eq!(skipped.mesh(), &mesh);

    assert!(matches!(
        SurfaceGeodesic::new(
            &mesh,
            GeodesicOptions {
                degenerate_policy: DegenerateTrianglePolicy::Reject,
                ..GeodesicOptions::default()
            }
        ),
        Err(GeodesicError::DegenerateTrianglesRejected {
            degenerate_triangle_count: 1
        })
    ));
}

#[test]
fn regions_return_original_vertex_and_triangle_indices() {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
        ],
        vec![[0, 1, 2], [1, 3, 2]],
    )
    .unwrap();
    let graph = SurfaceGeodesic::new(&mesh, GeodesicOptions::default()).unwrap();
    let field = graph.distances(&[0]).unwrap();
    let region = field.region_within(1.0).unwrap();

    assert_eq!(region.vertices, vec![0, 1, 2]);
    assert_eq!(region.fully_contained_triangles, vec![0]);
    assert_eq!(region.intersected_triangles, vec![1]);
    assert!(matches!(
        field.region_within(f64::INFINITY),
        Err(GeodesicError::InvalidDistanceLimit { .. })
    ));
}

#[test]
fn extreme_finite_coordinates_keep_edge_and_steiner_paths_finite() {
    let extent = f32::MAX;
    let mesh = Mesh::new(
        vec![
            [extent, 0.0, 0.0],
            [extent, extent, 0.0],
            [0.0, extent, 0.0],
            [0.0, 0.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )
    .unwrap();

    let edge_graph = SurfaceGeodesic::new(&mesh, GeodesicOptions::default()).unwrap();
    assert_eq!(edge_graph.topology().degenerate_triangle_count, 0);
    let edge_field = edge_graph.distances(&[1]).unwrap();
    let edge_distance = edge_field.vertex_distance(3).unwrap().unwrap();
    assert!(edge_distance.is_finite());
    assert!(edge_distance > f64::from(f32::MAX));

    let steiner_graph = SurfaceGeodesic::new(
        &mesh,
        GeodesicOptions {
            mode: GeodesicMode::TriangleSteiner,
            degenerate_policy: DegenerateTrianglePolicy::Reject,
            ..GeodesicOptions::default()
        },
    )
    .unwrap();
    assert_eq!(steiner_graph.topology().degenerate_triangle_count, 0);
    let steiner_field = steiner_graph.distances(&[1]).unwrap();
    assert!(
        steiner_field
            .vertex_distances()
            .iter()
            .all(|distance| distance.is_finite())
    );
    let path = steiner_field.shortest_path_to(3).unwrap().unwrap();
    assert!(path.distance.is_finite());
    assert!(path.distance > f64::from(f32::MAX));
    assert_abs_diff_eq!(
        path.distance / f64::from(extent),
        2.0_f64.sqrt(),
        epsilon = 1.0e-6
    );
    assert!(path.points.iter().any(|point| matches!(
        point.provenance,
        SurfacePointProvenance::EdgeMidpoint { .. }
    )));
    assert!(path.points.iter().any(|point| matches!(
        point.provenance,
        SurfacePointProvenance::TriangleCentroid { .. }
    )));
    assert!(path.points.iter().all(|point| {
        point.position.iter().all(|component| component.is_finite())
            && point.distance_from_source.is_finite()
    }));
    assert!(
        path.points
            .windows(2)
            .all(|points| { points[0].distance_from_source <= points[1].distance_from_source })
    );
}

#[test]
fn long_topological_path_accumulates_beyond_f32_without_false_disconnection() {
    let step = 1.0e38_f32;
    let half = step * 0.5;
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [step, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [step, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [half, half, 0.0],
            [half, -half, 0.0],
            [half, half, 0.0],
            [half, -half, 0.0],
        ],
        vec![[0, 5, 1], [1, 6, 2], [2, 7, 3], [3, 8, 4]],
    )
    .unwrap();
    let graph = SurfaceGeodesic::new(&mesh, GeodesicOptions::default()).unwrap();
    assert_eq!(graph.topology().degenerate_triangle_count, 0);
    let field = graph.distances(&[0]).unwrap();
    let distance = field.vertex_distance(4).unwrap().unwrap();

    assert!(distance.is_finite());
    assert!(distance > f64::from(f32::MAX));
    assert_abs_diff_eq!(distance / f64::from(step), 4.0, epsilon = 1.0e-12);
    let path = field.shortest_path_to(4).unwrap().unwrap();
    assert_eq!(path.points.len(), 5);
    assert_eq!(
        path.points
            .iter()
            .map(|point| match &point.provenance {
                SurfacePointProvenance::Vertex { vertex } => *vertex,
                _ => panic!("edge-mode path unexpectedly used a Steiner node"),
            })
            .collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 4]
    );
}

#[test]
fn invalid_sources_targets_and_empty_source_sets_are_explicit() {
    let mesh = unit_square();
    let graph = SurfaceGeodesic::new(&mesh, GeodesicOptions::default()).unwrap();

    assert!(matches!(
        graph.distances(&[]),
        Err(GeodesicError::EmptySources)
    ));
    assert!(matches!(
        graph.distances(&[9]),
        Err(GeodesicError::SourceOutOfRange { vertex: 9, .. })
    ));
    let field = graph.distances(&[0]).unwrap();
    assert!(matches!(
        field.shortest_path_to(9),
        Err(GeodesicError::TargetOutOfRange { vertex: 9, .. })
    ));
}

fn unit_square() -> Mesh {
    Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )
    .unwrap()
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "manual release-mode 31-pair geodesic preprocessing-cache A/B benchmark"]
fn benchmark_surface_graph_preprocessing_cache_benefit() {
    use std::hint::black_box;
    use std::time::{Duration, Instant};

    fn grid(width: usize, height: usize) -> Mesh {
        let vertices = (0..=height)
            .flat_map(|y| {
                (0..=width).map(move |x| {
                    let z = ((x as f32) * 0.031).sin() * ((y as f32) * 0.027).cos() * 0.1;
                    [x as f32, y as f32, z]
                })
            })
            .collect::<Vec<_>>();
        let stride = width + 1;
        let mut triangles = Vec::with_capacity(width * height * 2);
        for y in 0..height {
            for x in 0..width {
                let a = (y * stride + x) as u32;
                let b = a + 1;
                let d = ((y + 1) * stride + x) as u32;
                let c = d + 1;
                triangles.push([a, b, c]);
                triangles.push([a, c, d]);
            }
        }
        Mesh::new(vertices, triangles).unwrap()
    }

    fn measure<T>(operation: impl FnOnce() -> T) -> Duration {
        let started = Instant::now();
        let outcome = operation();
        let elapsed = started.elapsed();
        black_box(outcome);
        elapsed
    }

    fn percentile(samples: &[Duration], percentile: f64) -> Duration {
        let mut sorted = samples.to_vec();
        sorted.sort_unstable();
        let index = ((sorted.len() - 1) as f64 * percentile).ceil() as usize;
        sorted[index]
    }

    fn mad(samples: &[Duration], median: Duration) -> Duration {
        let deviations = samples
            .iter()
            .map(|sample| sample.abs_diff(median))
            .collect::<Vec<_>>();
        percentile(&deviations, 0.5)
    }

    fn report(name: &str, samples: &[Duration]) -> (Duration, Duration, Duration, Duration) {
        let median = percentile(samples, 0.5);
        let p95 = percentile(samples, 0.95);
        let p99 = percentile(samples, 0.99);
        let dispersion = mad(samples, median);
        eprintln!(
            "{name}: median={:.3} ms p95={:.3} ms p99={:.3} ms MAD={:.3} ms",
            median.as_secs_f64() * 1_000.0,
            p95.as_secs_f64() * 1_000.0,
            p99.as_secs_f64() * 1_000.0,
            dispersion.as_secs_f64() * 1_000.0,
        );
        (median, p95, p99, dispersion)
    }

    let mesh = grid(320, 256);
    let source = 0;
    let options = GeodesicOptions::default();
    let reused_graph = SurfaceGeodesic::new(&mesh, options).unwrap();
    let expected = SurfaceGeodesic::new(&mesh, options)
        .unwrap()
        .distances(&[source])
        .unwrap();
    let actual = reused_graph.distances(&[source]).unwrap();
    assert_eq!(actual.vertex_distances(), expected.vertex_distances());
    drop(expected);
    drop(actual);

    const SAMPLE_PAIRS: usize = 31;
    let mut one_shot = Vec::with_capacity(SAMPLE_PAIRS);
    let mut reused = Vec::with_capacity(SAMPLE_PAIRS);
    for iteration in 0..SAMPLE_PAIRS {
        if iteration & 1 == 0 {
            one_shot.push(measure(|| {
                let graph = SurfaceGeodesic::new(black_box(&mesh), options).unwrap();
                let field = graph.distances(&[source]).unwrap();
                (graph, field)
            }));
            reused.push(measure(|| reused_graph.distances(&[source]).unwrap()));
        } else {
            reused.push(measure(|| reused_graph.distances(&[source]).unwrap()));
            one_shot.push(measure(|| {
                let graph = SurfaceGeodesic::new(black_box(&mesh), options).unwrap();
                let field = graph.distances(&[source]).unwrap();
                (graph, field)
            }));
        }
    }
    let (one_shot_median, ..) = report("one-shot graph construction + propagation", &one_shot);
    let (reused_median, ..) = report("reused graph propagation", &reused);
    eprintln!(
        "geodesic preprocessing-cache A/B: vertices={} triangles={} pairs={SAMPLE_PAIRS} cache-amortization ratio={:.2}x (same propagation algorithm; graph construction is reused, teardown is outside both timing windows, and this is not an algorithmic speedup)",
        mesh.vertex_count(),
        mesh.triangle_count(),
        one_shot_median.as_secs_f64() / reused_median.as_secs_f64(),
    );
}
