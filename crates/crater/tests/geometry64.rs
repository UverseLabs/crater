use crater::MeshAttributes;
use crater::geometry64::{
    CurveNetwork64, CurveNetworkOptions64, CurvePolyline64, CurveSegmentProvenance64,
    FrameSelection64, Geometry64Error, Geometry64Limits, MeshConditioningOptions64, MeshFrame64,
    NonPlanarFacePolicy, PolygonSoup64, PolygonTriangulation3dOptions, PositionLossPolicy64,
    TriangleSoup64,
};
use std::hint::black_box;
use std::time::{Duration, Instant};

fn limits() -> Geometry64Limits {
    Geometry64Limits::default()
}

fn triangle_area_xy(points: [[f64; 3]; 3]) -> f64 {
    let [a, b, c] = points;
    ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs() * 0.5
}

fn polygon_area_xy(points: &[[f64; 3]]) -> f64 {
    let anchor = points[0];
    let twice_area = (0..points.len())
        .map(|index| {
            let current = points[index];
            let next = points[(index + 1) % points.len()];
            (current[0] - anchor[0]) * (next[1] - anchor[1])
                - (next[0] - anchor[0]) * (current[1] - anchor[1])
        })
        .sum::<f64>();
    twice_area.abs() * 0.5
}

#[test]
fn concave_f64_ngon_uses_exact_planar_kernel_and_retains_provenance() {
    let base = 1_000_000_000_000.0;
    let positions = vec![
        [base, base, 4.0],
        [base + 3.0, base, 4.0],
        [base + 3.0, base + 3.0, 4.0],
        [base + 1.5, base + 1.0, 4.0],
        [base, base + 3.0, 4.0],
    ];
    let polygon = PolygonSoup64::new(
        positions.clone(),
        vec![0, 5],
        vec![0, 1, 2, 3, 4],
        MeshAttributes::default(),
        Some(vec![17]),
        limits(),
    )
    .expect("valid concave polygon");

    let output = polygon
        .triangulate(PolygonTriangulation3dOptions::default())
        .expect("exact-predicate triangulation");

    assert_eq!(output.mesh.triangle_count(), 3);
    assert_eq!(output.mesh.triangle_materials(), Some(&[17, 17, 17][..]));
    assert_eq!(output.triangle_provenance.len(), 3);
    assert!(
        output
            .triangle_provenance
            .iter()
            .all(|provenance| provenance.source_face == 0)
    );
    for provenance in &output.triangle_provenance {
        for corner in provenance.source_corners {
            assert!(corner < 5);
        }
        assert_eq!(
            provenance.source_vertices,
            provenance
                .source_corners
                .map(|corner| polygon.corner_vertices()[corner as usize])
        );
    }
    let triangulated_area = output
        .mesh
        .triangles()
        .iter()
        .map(|triangle| triangle_area_xy(triangle.map(|vertex| positions[vertex as usize])))
        .sum::<f64>();
    assert!((triangulated_area - polygon_area_xy(&positions)).abs() <= f64::EPSILON * 16.0);
}

#[test]
fn triangulation_preserves_face_order_at_the_single_worker_workspace_limit() {
    use crater::geometry64::PolygonTriangleProvenance;

    // The faces have different triangle counts and carry source material IDs.
    let face_count = 600;
    let mut corners = Vec::new();
    let mut offsets = vec![0];
    for face in 0..face_count {
        let count = if face % 2 == 0 { 3 } else { 4 };
        corners.extend(0..count);
        offsets.push(corners.len() as u32);
    }
    let make_soup = |corners| {
        PolygonSoup64::new(
            vec![[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 2.0, 0.0], [0.0, 1.0, 0.0]],
            offsets.clone(),
            corners,
            MeshAttributes::default(),
            Some((0..face_count).collect()),
            limits(),
        )
        .unwrap()
    };
    let soup = make_soup(corners.clone());
    let options = PolygonTriangulation3dOptions::default();
    let expected = soup.triangulate(options).unwrap();
    let mut bounded = options;
    let triangle_bytes =
        size_of::<[u32; 3]>() + size_of::<PolygonTriangleProvenance>() + size_of::<u32>();
    bounded.limits.max_workspace_bytes = expected.mesh.triangle_count() * triangle_bytes + 4 * 256;
    assert_eq!(soup.triangulate(bounded).unwrap(), expected);

    // Both halves fail. Even if the right half finishes first, the caller
    // observes the earliest face in input order.
    for face in [157, 319] {
        let span = offsets[face] as usize..offsets[face + 1] as usize;
        corners[span].fill(0);
    }
    let invalid = make_soup(corners);
    for settings in [options, bounded] {
        assert!(matches!(
            invalid.triangulate(settings),
            Err(Geometry64Error::DegenerateFace { face: 157 })
        ));
    }
    bounded.limits.max_workspace_bytes -= 1;
    assert!(matches!(
        soup.triangulate(bounded),
        Err(Geometry64Error::WorkspaceExceeded { .. })
    ));
}

#[test]
fn non_planar_ngon_requires_explicit_projection_tolerance() {
    let polygon = PolygonSoup64::new(
        vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 2.0, 0.1],
            [0.0, 2.0, 0.0],
        ],
        vec![0, 4],
        vec![0, 1, 2, 3],
        MeshAttributes::default(),
        None,
        limits(),
    )
    .expect("valid source soup");
    assert!(matches!(
        polygon.triangulate(PolygonTriangulation3dOptions::default()),
        Err(Geometry64Error::NonPlanarFace { .. })
    ));

    let options = PolygonTriangulation3dOptions {
        non_planar: NonPlanarFacePolicy::Project,
        absolute_planarity_tolerance: 0.2,
        ..PolygonTriangulation3dOptions::default()
    };
    let output = polygon.triangulate(options).expect("audited projection");
    assert_eq!(output.mesh.triangle_count(), 2);
    assert_eq!(output.report.projected_non_planar_faces, 1);
    assert!(output.report.maximum_planarity_deviation > 0.0);
}

#[test]
fn triangle_soup_preserves_open_nonmanifold_and_duplicate_incidence() {
    let triangles = vec![[0, 1, 2], [1, 0, 2], [0, 1, 3], [0, 1, 2]];
    let soup = TriangleSoup64::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        triangles.clone(),
        limits(),
    )
    .expect("soup topology is intentionally unrestricted");
    assert_eq!(soup.triangles(), triangles);
}

#[test]
fn exact_conditioning_round_trips_binary_positions_and_attributes() {
    let attributes = MeshAttributes {
        normals: Some(vec![[0.0, 0.0, 1.0]; 3]),
        ..MeshAttributes::default()
    };
    let positions = vec![
        [1_000_000_000.0, -1_000_000_000.0, 0.0],
        [1_000_000_000.25, -1_000_000_000.0, 0.0],
        [1_000_000_000.0, -999_999_999.75, 0.0],
    ];
    let soup = TriangleSoup64::new_with_attributes(
        positions.clone(),
        vec![[0, 1, 2]],
        attributes.clone(),
        Some(vec![9]),
        limits(),
    )
    .expect("valid source");
    let framed = soup
        .condition(MeshConditioningOptions64::default())
        .expect("binary fractions should be exact in their fitted frame");
    assert_eq!(framed.report().exact_vertex_count, 3);
    assert_eq!(framed.report().lossy_vertex_count, 0);
    assert_eq!(framed.mesh().attributes(), &attributes);
    assert_eq!(framed.mesh().triangle_materials(), Some(&[9][..]));
    assert_eq!(framed.decode_positions(limits()).unwrap(), positions);
}

#[test]
fn conditioning_never_silently_loses_f64_precision() {
    let positions = vec![[0.0, 0.0, 0.0], [1.0 + 1.0e-12, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let soup = TriangleSoup64::new(positions, vec![[0, 1, 2]], limits()).unwrap();
    assert!(matches!(
        soup.condition(MeshConditioningOptions64::default()),
        Err(Geometry64Error::PositionPrecisionLoss { .. })
    ));

    let bounded = MeshConditioningOptions64 {
        position_loss: PositionLossPolicy64::Bounded {
            max_absolute_error: 1.0e-6,
            max_relative_error: 1.0e-6,
        },
        ..MeshConditioningOptions64::default()
    };
    let output = soup
        .condition(bounded)
        .expect("explicit error budget accepts loss");
    assert!(output.report().lossy_vertex_count > 0);
    assert!(output.report().maximum_absolute_error <= 1.0e-6);
}

#[test]
fn conditioning_detects_new_aliases_and_collapsed_triangles() {
    let soup = TriangleSoup64::new(
        vec![[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0 + 1.0e-8, 1.0, 0.0]],
        vec![[0, 1, 2]],
        limits(),
    )
    .unwrap();
    let bounded = MeshConditioningOptions64 {
        position_loss: PositionLossPolicy64::Bounded {
            max_absolute_error: 1.0e-6,
            max_relative_error: 1.0e-6,
        },
        ..MeshConditioningOptions64::default()
    };
    assert!(matches!(
        soup.condition(bounded),
        Err(Geometry64Error::NewVertexAlias { .. })
    ));

    let allow_alias = MeshConditioningOptions64 {
        reject_new_vertex_aliases: false,
        ..bounded
    };
    assert!(matches!(
        soup.condition(allow_alias),
        Err(Geometry64Error::NewDegenerateTriangle { triangle: 0 })
    ));
}

#[test]
fn curve_network_preserves_duplicates_and_reports_high_degree_junctions() {
    let segments = vec![[0, 1], [0, 2], [0, 3], [0, 1]];
    let network = CurveNetwork64::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        segments.clone(),
        Vec::new(),
        CurveNetworkOptions64::default(),
    )
    .expect("duplicate segments and branches are source semantics");
    assert_eq!(network.segments(), segments);
    assert_eq!(network.junctions().len(), 1);
    assert_eq!(network.junctions()[0].point, 0);
    assert_eq!(network.junctions()[0].degree, 4);
}

#[test]
fn indexed_closed_polyline_builds_closing_edge_with_provenance() {
    let network = CurveNetwork64::from_indexed_polylines(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![0, 3],
        vec![0, 1, 2],
        vec![true],
        CurveNetworkOptions64::default(),
    )
    .expect("closed triangle path");
    assert_eq!(network.segments(), &[[0, 1], [1, 2], [2, 0]]);
    assert!(network.polylines()[0].is_closed());
    assert_eq!(
        network.segment_provenance()[2],
        CurveSegmentProvenance64::PolylineEdge {
            source_polyline: 0,
            source_edge: 2,
        }
    );
}

#[test]
fn geometry_limits_fail_with_typed_errors_before_processing() {
    let mut constrained = limits();
    constrained.max_vertices = 2;
    let error = TriangleSoup64::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
        constrained,
    )
    .unwrap_err();
    assert!(matches!(
        error,
        Geometry64Error::LimitExceeded {
            resource: "vertices",
            requested: 3,
            limit: 2
        }
    ));
}

#[test]
fn eleven_sample_shared_frame_ab_preserves_detail_lost_by_raw_f32_cast() {
    let mut framed_maximum_error = 0.0_f64;
    let mut raw_maximum_error = 0.0_f64;
    for sample in 0..11 {
        let base = 1_000_000_000.0 + sample as f64 * 1_000_000.0;
        let a_positions = vec![
            [base, base, 0.0],
            [base + 0.25, base, 0.0],
            [base, base + 0.25, 0.0],
        ];
        let b_positions = vec![
            [base + 0.5, base + 0.5, 0.0],
            [base + 0.75, base + 0.5, 0.0],
            [base + 0.5, base + 0.75, 0.0],
        ];
        let a = TriangleSoup64::new(a_positions.clone(), vec![[0, 1, 2]], limits()).unwrap();
        let b = TriangleSoup64::new(b_positions.clone(), vec![[0, 1, 2]], limits()).unwrap();
        let frame = MeshFrame64::fit_triangle_soups(&[&a, &b]).unwrap();
        let options = MeshConditioningOptions64 {
            frame: FrameSelection64::Explicit(frame),
            ..MeshConditioningOptions64::default()
        };
        for (soup, source) in [(&a, &a_positions), (&b, &b_positions)] {
            let framed = soup.condition(options).expect("shared frame is exact");
            let decoded = framed.decode_positions(limits()).unwrap();
            for (&actual, &expected) in decoded.iter().zip(source) {
                for axis in 0..3 {
                    framed_maximum_error =
                        framed_maximum_error.max((actual[axis] - expected[axis]).abs());
                    let raw = expected[axis] as f32 as f64;
                    raw_maximum_error = raw_maximum_error.max((raw - expected[axis]).abs());
                }
            }
        }
    }
    assert_eq!(framed_maximum_error, 0.0);
    assert!(raw_maximum_error >= 0.25);
}

#[test]
fn explicit_polyline_topology_is_validated_without_reordering() {
    let error = CurveNetwork64::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        vec![[0, 1], [0, 2]],
        vec![CurvePolyline64::new(vec![0, 1, 2], vec![0, 1], false)],
        CurveNetworkOptions64::default(),
    )
    .unwrap_err();
    assert!(matches!(
        error,
        Geometry64Error::DisconnectedPolylineSegment {
            polyline: 0,
            segment: 1
        }
    ));
}

#[derive(Clone, Copy, Debug)]
struct TimingDistribution {
    median_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    mad_ms: f64,
}

fn timing_distribution(samples: &[Duration]) -> TimingDistribution {
    assert_eq!(samples.len(), 11, "the manual A/B contract is 11 samples");
    let mut milliseconds = samples
        .iter()
        .map(|duration| duration.as_secs_f64() * 1_000.0)
        .collect::<Vec<_>>();
    milliseconds.sort_by(f64::total_cmp);
    let median_ms = milliseconds[5];
    let p95_ms = milliseconds[10];
    let p99_ms = milliseconds[10];
    let mut absolute_deviations = milliseconds
        .iter()
        .map(|value| (value - median_ms).abs())
        .collect::<Vec<_>>();
    absolute_deviations.sort_by(f64::total_cmp);
    TimingDistribution {
        median_ms,
        p95_ms,
        p99_ms,
        mad_ms: absolute_deviations[5],
    }
}

fn dense_exact_grid() -> TriangleSoup64 {
    const SIDE: usize = 256;
    let base = 1_099_511_627_776.0;
    let mut positions = Vec::with_capacity(SIDE * SIDE);
    for row in 0..SIDE {
        for column in 0..SIDE {
            positions.push([
                base + column as f64 * 0.25,
                -base + row as f64 * 0.25,
                ((row ^ column) & 1) as f64 * 0.25,
            ]);
        }
    }
    let mut triangles = Vec::with_capacity((SIDE - 1) * (SIDE - 1) * 2);
    for row in 0..SIDE - 1 {
        for column in 0..SIDE - 1 {
            let a = (row * SIDE + column) as u32;
            let b = a + 1;
            let c = a + SIDE as u32;
            let d = c + 1;
            triangles.push([a, b, c]);
            triangles.push([b, d, c]);
        }
    }
    TriangleSoup64::new(positions, triangles, limits()).expect("exact benchmark grid")
}

fn timed_condition(
    soup: &TriangleSoup64,
    options: MeshConditioningOptions64,
) -> (Duration, crater::geometry64::FramedMesh) {
    let start = Instant::now();
    let output = black_box(soup)
        .condition(black_box(options))
        .expect("benchmark conditioning");
    (start.elapsed(), black_box(output))
}

/// Manual performance evidence only. This is ignored because host load can
/// dominate sub-millisecond distribution differences; it never gates CI on a
/// timing ratio. Exact output equivalence is asserted before a speedup is
/// printed.
#[test]
#[ignore = "manual order-balanced 11-pair conditioning A/B"]
fn manual_eleven_pair_reused_frame_vs_cold_auto_fit_ab() {
    let soup = dense_exact_grid();
    let fitted_frame = MeshFrame64::fit_triangle_soups(&[&soup]).expect("fitted shared frame");
    let reused_options = MeshConditioningOptions64 {
        frame: FrameSelection64::Explicit(fitted_frame),
        ..MeshConditioningOptions64::default()
    };
    let cold_options = MeshConditioningOptions64::default();

    let (_, warm_reused) = timed_condition(&soup, reused_options);
    let (_, warm_cold) = timed_condition(&soup, cold_options);
    assert_eq!(warm_reused.frame(), warm_cold.frame());
    assert_eq!(warm_reused.mesh(), warm_cold.mesh());
    assert_eq!(warm_reused.report(), warm_cold.report());
    assert_eq!(warm_reused.mesh().triangles(), soup.triangles());

    let mut reused_samples = Vec::with_capacity(11);
    let mut cold_samples = Vec::with_capacity(11);
    for pair in 0..11 {
        let (reused_duration, reused_output, cold_duration, cold_output) = if pair % 2 == 0 {
            let (reused_duration, reused_output) = timed_condition(&soup, reused_options);
            let (cold_duration, cold_output) = timed_condition(&soup, cold_options);
            (reused_duration, reused_output, cold_duration, cold_output)
        } else {
            let (cold_duration, cold_output) = timed_condition(&soup, cold_options);
            let (reused_duration, reused_output) = timed_condition(&soup, reused_options);
            (reused_duration, reused_output, cold_duration, cold_output)
        };
        assert_eq!(reused_output.frame(), cold_output.frame());
        assert_eq!(reused_output.mesh(), cold_output.mesh());
        assert_eq!(reused_output.report(), cold_output.report());
        assert_eq!(reused_output.mesh().triangles(), soup.triangles());
        assert_eq!(cold_output.mesh().triangles(), soup.triangles());
        reused_samples.push(reused_duration);
        cold_samples.push(cold_duration);
    }

    let reused = timing_distribution(&reused_samples);
    let cold = timing_distribution(&cold_samples);
    println!(
        "reused explicit frame: median={:.3} ms p95={:.3} ms p99={:.3} ms MAD={:.3} ms",
        reused.median_ms, reused.p95_ms, reused.p99_ms, reused.mad_ms
    );
    println!(
        "cold automatic fit: median={:.3} ms p95={:.3} ms p99={:.3} ms MAD={:.3} ms",
        cold.median_ms, cold.p95_ms, cold.p99_ms, cold.mad_ms
    );
    if reused.median_ms < cold.median_ms {
        println!(
            "exact-output median speedup from frame reuse: {:.3}x",
            cold.median_ms / reused.median_ms
        );
    } else {
        println!("no exact-output median speedup observed from frame reuse on this run");
    }
}
