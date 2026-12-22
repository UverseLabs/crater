use crater::{
    IntersectionOptions, IntersectionSegmentKind, Mat4, Mesh, MeshInstance, MeshIntersection,
    NaryIntersectionError, NaryIntersectionOptions, NaryIntersectionSource, NaryMeshIntersection,
    NaryTriangle, NaryTrianglePair, TriangleContactKind, Vec3, trace_mesh_intersection,
    trace_nary_mesh_intersection,
};

fn triangle(vertices: [[f32; 3]; 3]) -> Mesh {
    Mesh::new(vertices.to_vec(), vec![[0, 1, 2]]).unwrap()
}

fn xy_triangle() -> Mesh {
    triangle([[-2.0, -1.0, 0.0], [2.0, -1.0, 0.0], [0.0, 2.0, 0.0]])
}

fn yz_triangle() -> Mesh {
    triangle([[0.0, -2.0, -1.0], [0.0, 2.0, -1.0], [0.0, 0.0, 2.0]])
}

fn xz_triangle() -> Mesh {
    triangle([[-2.0, 0.0, -1.0], [2.0, 0.0, -1.0], [0.0, 0.0, 2.0]])
}

#[test]
fn three_transverse_sheets_share_one_certified_junction() {
    let xy = xy_triangle();
    let yz = yz_triangle();
    let xz = xz_triangle();
    let result = trace_nary_mesh_intersection(
        &[
            MeshInstance::new(&xy),
            MeshInstance::new(&yz),
            MeshInstance::new(&xz),
        ],
        NaryIntersectionOptions::default(),
    )
    .unwrap();

    let junction = result
        .junctions
        .iter()
        .find(|junction| junction.incident_segments.len() == 6)
        .expect("three pairwise curves must be split at their triple event");
    let position = result.points[junction.point as usize].position;
    assert!(position.iter().all(|coordinate| coordinate.abs() <= 1.0e-6));
    assert_eq!(result.segments.len(), 6);
    assert_eq!(result.paths.len(), 6);
    assert_eq!(result.diagnostics.graph_junctions, 1);
}

#[test]
fn two_input_graph_matches_binary_segment_geometry() {
    let xy = xy_triangle();
    let yz = yz_triangle();
    let nary = trace_nary_mesh_intersection(
        &[MeshInstance::new(&xy), MeshInstance::new(&yz)],
        NaryIntersectionOptions::default(),
    )
    .unwrap();
    let binary = trace_mesh_intersection(
        MeshInstance::new(&xy),
        MeshInstance::new(&yz),
        IntersectionOptions::default(),
    )
    .unwrap();
    assert_eq!(nary.segments.len(), binary.segments.len());
    let mut nary_positions = nary.segments[0]
        .points
        .map(|point| nary.points[point as usize].position);
    let mut binary_positions = binary.segments[0]
        .points
        .map(|point| binary.points[point as usize].position);
    nary_positions.sort_by(|left, right| left.partial_cmp(right).unwrap());
    binary_positions.sort_by(|left, right| left.partial_cmp(right).unwrap());
    for (nary, binary) in nary_positions.into_iter().zip(binary_positions) {
        assert!(
            nary.into_iter()
                .zip(binary)
                .all(|(left, right)| (left - right).abs() <= 1.0e-6)
        );
    }
}

#[test]
fn transformed_inputs_retain_original_input_provenance() {
    let xy = xy_triangle();
    let yz = yz_triangle();
    let transform = Mat4::from_translation(Vec3::new(0.25, 0.0, 0.0));
    let result = trace_nary_mesh_intersection(
        &[
            MeshInstance::new(&xy),
            MeshInstance::with_transform(&yz, transform),
        ],
        NaryIntersectionOptions::default(),
    )
    .unwrap();
    assert_eq!(result.segments.len(), 1);
    assert!(result.points.iter().all(|point| {
        (point.position[0] - 0.25).abs() <= 1.0e-12
            && point.sources.iter().all(|source| match source {
                crater::NaryIntersectionSource::Contact { pair, .. }
                | crater::NaryIntersectionSource::CoplanarOverlapVertex { pair, .. }
                | crater::NaryIntersectionSource::CoplanarOverlapEdge { pair, .. } => {
                    pair.a.input == 0 && pair.b.input == 1
                }
            })
    }));
}

#[test]
fn coplanar_overlap_remains_a_polygon() {
    let a = triangle([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]);
    let b = triangle([[0.25, 0.25, 0.0], [1.25, 0.25, 0.0], [0.25, 1.25, 0.0]]);
    let result = trace_nary_mesh_intersection(
        &[MeshInstance::new(&a), MeshInstance::new(&b)],
        NaryIntersectionOptions::default(),
    )
    .unwrap();
    assert_eq!(result.coplanar_overlaps.len(), 1);
    assert_eq!(result.coplanar_overlaps[0].points.len(), 3);
    assert!(result.segments.is_empty());
}

#[test]
fn same_input_self_contacts_are_not_reported() {
    let self_intersecting = Mesh::new(
        vec![
            [-2.0, -1.0, 0.0],
            [2.0, -1.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, -2.0, -1.0],
            [0.0, 2.0, -1.0],
            [0.0, 0.0, 2.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )
    .unwrap();
    let distant = triangle([[10.0, 10.0, 10.0], [11.0, 10.0, 10.0], [10.0, 11.0, 10.0]]);
    let result = trace_nary_mesh_intersection(
        &[
            MeshInstance::new(&self_intersecting),
            MeshInstance::new(&distant),
        ],
        NaryIntersectionOptions::default(),
    )
    .unwrap();
    assert!(result.is_empty());
}

#[test]
fn non_manifold_input_is_supported_without_changing_its_incidence() {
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
    let cutter = yz_triangle();
    let result = trace_nary_mesh_intersection(
        &[MeshInstance::new(&non_manifold), MeshInstance::new(&cutter)],
        NaryIntersectionOptions::default(),
    )
    .unwrap();
    assert!(!result.is_empty());
    assert_eq!(non_manifold.triangle_count(), 3);
    assert!(
        result
            .points
            .iter()
            .all(|point| point.sources.iter().all(|source| match source {
                crater::NaryIntersectionSource::Contact { pair, .. }
                | crater::NaryIntersectionSource::CoplanarOverlapVertex { pair, .. }
                | crater::NaryIntersectionSource::CoplanarOverlapEdge { pair, .. } =>
                    pair.a.input == 0 && pair.b.input == 1,
            }))
    );
}

#[test]
fn near_but_distinct_events_do_not_form_a_junction() {
    let xy = xy_triangle();
    let yz_a = yz_triangle();
    let yz_b = yz_triangle();
    let result = trace_nary_mesh_intersection(
        &[
            MeshInstance::new(&xy),
            MeshInstance::new(&yz_a),
            MeshInstance::translated(&yz_b, Vec3::new(0.01, 0.0, 0.0)),
        ],
        NaryIntersectionOptions::default(),
    )
    .unwrap();
    assert!(result.junctions.is_empty());
    assert_eq!(result.segments.len(), 2);
}

#[test]
fn output_is_deterministic() {
    let xy = xy_triangle();
    let yz = yz_triangle();
    let xz = xz_triangle();
    let inputs = [
        MeshInstance::new(&xy),
        MeshInstance::new(&yz),
        MeshInstance::new(&xz),
    ];
    let first = trace_nary_mesh_intersection(&inputs, NaryIntersectionOptions::default()).unwrap();
    for _ in 0..4 {
        assert_eq!(
            trace_nary_mesh_intersection(&inputs, NaryIntersectionOptions::default()).unwrap(),
            first
        );
    }
}

#[test]
fn graph_limits_fail_with_a_typed_error() {
    let xy = xy_triangle();
    let yz = yz_triangle();
    let mut options = NaryIntersectionOptions::default();
    options.intersection.limits.max_graph_points = 1;
    let error =
        trace_nary_mesh_intersection(&[MeshInstance::new(&xy), MeshInstance::new(&yz)], options)
            .unwrap_err();
    assert!(matches!(
        error,
        NaryIntersectionError::Arrangement(_)
            | NaryIntersectionError::Intersection(_)
            | NaryIntersectionError::LimitExceeded { .. }
    ));
}

fn assert_binary_nary_shared_contract(
    binary: &MeshIntersection,
    nary: &NaryMeshIntersection,
    source_vertices: usize,
    source_triangles: usize,
) {
    let map_pair = |pair: crater::TrianglePair| NaryTrianglePair {
        a: NaryTriangle {
            input: 0,
            triangle: pair.triangle_a,
        },
        b: NaryTriangle {
            input: 1,
            triangle: pair.triangle_b,
        },
    };
    let segment_contact_kind = |kind| match kind {
        IntersectionSegmentKind::Transverse => TriangleContactKind::Segment,
        IntersectionSegmentKind::CoplanarBoundary => TriangleContactKind::CoplanarTouch,
    };

    let overlap_point_count = binary
        .coplanar_overlaps
        .iter()
        .map(|overlap| overlap.points.len())
        .sum::<usize>();
    assert_eq!(nary.points.len(), binary.points.len() + overlap_point_count);
    assert_eq!(nary.segments.len(), binary.segments.len());
    assert_eq!(nary.paths, binary.paths);
    assert_eq!(nary.junctions, binary.junctions);

    for (point_index, (binary_point, nary_point)) in binary
        .points
        .iter()
        .zip(&nary.points[..binary.points.len()])
        .enumerate()
    {
        assert_eq!(nary_point.position, binary_point.position);
        let point_index = point_index as u32;
        let mut expected_sources = binary
            .segments
            .iter()
            .filter(|segment| segment.points.contains(&point_index))
            .flat_map(|segment| {
                let kind = segment_contact_kind(segment.kind);
                segment.source_pairs.iter().copied().map(move |pair| {
                    NaryIntersectionSource::Contact {
                        pair: map_pair(pair),
                        kind,
                    }
                })
            })
            .chain(
                binary
                    .point_contacts
                    .iter()
                    .filter(|contact| contact.point == point_index)
                    .map(|contact| NaryIntersectionSource::Contact {
                        pair: map_pair(contact.pair),
                        kind: contact.kind,
                    }),
            )
            .collect::<Vec<_>>();
        expected_sources.sort_unstable();
        expected_sources.dedup();
        assert_eq!(nary_point.sources, expected_sources);

        let mut binary_occurrence_pairs = binary_point
            .occurrences
            .iter()
            .map(|occurrence| map_pair(occurrence.pair))
            .collect::<Vec<_>>();
        binary_occurrence_pairs.sort_unstable();
        binary_occurrence_pairs.dedup();
        let mut nary_source_pairs = nary_point
            .sources
            .iter()
            .map(|source| match source {
                NaryIntersectionSource::Contact { pair, .. }
                | NaryIntersectionSource::CoplanarOverlapVertex { pair, .. }
                | NaryIntersectionSource::CoplanarOverlapEdge { pair, .. } => *pair,
            })
            .collect::<Vec<_>>();
        nary_source_pairs.sort_unstable();
        nary_source_pairs.dedup();
        assert_eq!(nary_source_pairs, binary_occurrence_pairs);
    }

    for (binary_segment, nary_segment) in binary.segments.iter().zip(&nary.segments) {
        assert_eq!(nary_segment.points, binary_segment.points);
        assert_eq!(nary_segment.kind, binary_segment.kind);
        assert_eq!(
            nary_segment.sources,
            binary_segment
                .source_pairs
                .iter()
                .copied()
                .map(|pair| NaryIntersectionSource::Contact {
                    pair: map_pair(pair),
                    kind: segment_contact_kind(binary_segment.kind),
                })
                .collect::<Vec<_>>()
        );
    }

    assert_eq!(nary.point_contacts.len(), binary.point_contacts.len());
    for (binary_contact, nary_contact) in binary.point_contacts.iter().zip(&nary.point_contacts) {
        assert_eq!(nary_contact.point, binary_contact.point);
        assert_eq!(nary_contact.pair, map_pair(binary_contact.pair));
        assert_eq!(nary_contact.kind, binary_contact.kind);
    }

    assert_eq!(nary.coplanar_overlaps.len(), binary.coplanar_overlaps.len());
    for (binary_overlap, nary_overlap) in
        binary.coplanar_overlaps.iter().zip(&nary.coplanar_overlaps)
    {
        assert_eq!(nary_overlap.pair, map_pair(binary_overlap.pair));
        assert_eq!(nary_overlap.points.len(), binary_overlap.points.len());
        for (vertex, (&point, occurrence)) in nary_overlap
            .points
            .iter()
            .zip(&binary_overlap.points)
            .enumerate()
        {
            let point = &nary.points[point as usize];
            assert_eq!(point.position, occurrence.position);
            assert_eq!(
                point.sources,
                vec![NaryIntersectionSource::CoplanarOverlapVertex {
                    pair: map_pair(binary_overlap.pair),
                    vertex: vertex as u32,
                }]
            );
        }
    }

    assert_eq!(nary.diagnostics.inputs, 2);
    assert_eq!(nary.diagnostics.source_vertices, source_vertices);
    assert_eq!(nary.diagnostics.source_triangles, source_triangles);
    assert_eq!(nary.diagnostics.arranged_vertices, source_vertices);
    assert_eq!(nary.diagnostics.arranged_triangles, source_triangles);
    assert_eq!(nary.diagnostics.graph_points, nary.points.len());
    assert_eq!(nary.diagnostics.graph_segments, binary.segments.len());
    assert_eq!(nary.diagnostics.graph_paths, binary.paths.len());
    assert_eq!(nary.diagnostics.graph_junctions, binary.junctions.len());
    assert_eq!(nary.diagnostics.point_contacts, binary.point_contacts.len());
    assert_eq!(
        nary.diagnostics.coplanar_overlap_polygons,
        binary.coplanar_overlaps.len()
    );
    assert_eq!(
        nary.diagnostics.maximum_equivalent_position_distance,
        binary.diagnostics.maximum_join_distance
    );
}

#[test]
#[ignore = "manual 11-sample A/B distribution"]
fn binary_fast_path_ab_distribution() {
    use std::hint::black_box;
    use std::time::Instant;

    let a = crater::primitives::cube(2.0).unwrap();
    let b = crater::primitives::uv_sphere(1.1, 64, 32).unwrap();
    let source_vertices = a.vertex_count() + b.vertex_count();
    let source_triangles = a.triangle_count() + b.triangle_count();
    let a = MeshInstance::new(&a);
    let b = MeshInstance::new(&b);
    let run_binary = || trace_mesh_intersection(a, b, IntersectionOptions::default()).unwrap();
    let run_nary =
        || trace_nary_mesh_intersection(&[a, b], NaryIntersectionOptions::default()).unwrap();
    black_box(run_binary());
    black_box(run_nary());

    let mut binary_ms = Vec::new();
    let mut nary_ms = Vec::new();
    for sample in 0..11 {
        let mut measure_binary = || {
            let start = Instant::now();
            let result = black_box(run_binary());
            binary_ms.push(start.elapsed().as_secs_f64() * 1_000.0);
            result
        };
        let mut measure_nary = || {
            let start = Instant::now();
            let result = black_box(run_nary());
            nary_ms.push(start.elapsed().as_secs_f64() * 1_000.0);
            result
        };
        let (binary, nary) = if sample % 2 == 0 {
            (measure_binary(), measure_nary())
        } else {
            let nary = measure_nary();
            let binary = measure_binary();
            (binary, nary)
        };
        assert_binary_nary_shared_contract(&binary, &nary, source_vertices, source_triangles);
    }
    binary_ms.sort_by(f64::total_cmp);
    nary_ms.sort_by(f64::total_cmp);
    let binary_median = binary_ms[5];
    let nary_median = nary_ms[5];
    eprintln!("binary median={binary_median:.3} ms, N-ary fast path median={nary_median:.3} ms");
    assert!(nary_median <= binary_median * 1.15 + 0.05);
}
