//! Regression tests for the wave-16 intersection-family defects: contact
//! identity must follow exact source features, not floating-point distances
//! to them. Each fixture is cut out of the wave-16 coverage inputs
//! (`benchmarks/reports/runs/2026-11-17-windows-w16-coverage/isect/`).

use crater::{
    ArrangementOptions, IntersectionFeature, IntersectionOptions, Mat4, Mesh, MeshCollider,
    MeshInstance, SelfCollisionFilter, arrange_mesh_intersection, trace_mesh_intersection,
};

/// Huge deformed sphere A triangles 42210 / 42211 (sharing the edge of source
/// vertices 20850 and 21363) against B triangle 113879. B crosses the shared
/// edge; the crossing point was classified as `Edge` in one pair and as the
/// interior of triangle 42211 in the other (its f64 construction error,
/// ~1e-16 at |p| ~ 1, exceeded the edge-scale feature tolerance), so the
/// graph split into two open paths.
fn huge_edge_crossing() -> (Mesh, Mesh) {
    let a = Mesh::new(
        vec![
            [-0.044358436, 0.94290274, -0.2382487],
            [-0.04151808, 0.9448751, -0.2392746],
            [-0.042607807, 0.9455716, -0.24555483],
            [-0.0455206, 0.94355386, -0.24449065],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )
    .unwrap();
    let b = Mesh::new(
        vec![
            [-0.041437507, 0.9469004, -0.24182592],
            [-0.03764303, 0.94761336, -0.25029722],
            [-0.043262996, 0.94479895, -0.24697174],
        ],
        vec![[0, 1, 2]],
    )
    .unwrap();
    (a, b)
}

#[test]
fn crossing_of_a_shared_edge_is_one_graph_point() {
    let (a, b) = huge_edge_crossing();
    let graph = trace_mesh_intersection(
        MeshInstance::new(&a),
        MeshInstance::new(&b),
        IntersectionOptions::default(),
    )
    .unwrap();
    assert_eq!(graph.segments.len(), 2);
    assert_eq!(graph.points.len(), 3, "{:#?}", graph.points);
    assert_eq!(graph.paths.len(), 1);
    let on_edge = graph
        .points
        .iter()
        .filter(|point| point.feature_a == IntersectionFeature::Edge { vertices: [0, 2] })
        .count();
    assert_eq!(on_edge, 1);
    // Both pairs see that point.
    let shared = graph
        .points
        .iter()
        .find(|point| point.feature_a == IntersectionFeature::Edge { vertices: [0, 2] })
        .unwrap();
    let mut pairs: Vec<u32> = shared
        .occurrences
        .iter()
        .map(|occurrence| occurrence.pair.triangle_a)
        .collect();
    pairs.sort_unstable();
    pairs.dedup();
    assert_eq!(pairs, [0, 1]);
}

#[test]
fn crossing_of_a_shared_edge_arranges() {
    let (a, b) = huge_edge_crossing();
    let arranged =
        arrange_mesh_intersection(MeshInstance::new(&a), MeshInstance::new(&b), ArrangementOptions::default())
            .unwrap();
    assert_eq!(arranged.a.intersection_edges.len(), 2);
    assert_eq!(arranged.b.intersection_edges.len(), 2);
}

/// Giant deformed-sphere pair (224069, 569604), whose exact transverse segment
/// is shorter than the old materializer's matching tolerance.
#[test]
fn short_giant_contact_keeps_its_two_distinct_rounded_endpoints() {
    let a = Mesh::new(vec![
        [0.00288624433, 0.976797104, -0.264573425],
        [0.00438250648, 0.978246987, -0.267811656],
        [0.00291915145, 0.977364421, -0.267589927],
    ], vec![[0, 1, 2]]).unwrap();
    let b = Mesh::new(vec![
        [0.00101134507, 0.975674748, -0.261725634],
        [0.0032512031, 0.977512896, -0.263308764],
        [0.00271507748, 0.976534486, -0.265633911],
    ], vec![[0, 1, 2]]).unwrap();
    let result = arrange_mesh_intersection(
        MeshInstance::new(&a), MeshInstance::new(&b), ArrangementOptions::default(),
    ).unwrap();
    let endpoints = |arranged: &crater::ArrangedMesh| {
        assert_eq!(arranged.intersection_edges.len(), 1);
        let edge = arranged.intersection_edges[0].vertices;
        assert!(arranged.mesh.triangles().iter().any(|tri| edge.iter().all(|v| tri.contains(v))));
        let mut points = edge.map(|v| arranged.mesh.vertices()[v as usize].map(f32::to_bits));
        points.sort_unstable();
        points
    };
    let points = endpoints(&result.a);
    assert_ne!(points[0], points[1]);
    assert_eq!(points, endpoints(&result.b));
}

/// Small deformed sphere triangles 22 and 74, which share only source vertex
/// 23. Triangle 22 lies strictly on one side of triangle 74's plane apart
/// from that vertex, so the exact contact is the shared vertex alone; the
/// tolerance narrow phase reported a degenerate `Segment` there and the self
/// arrangement refused it ("collapsed to output vertex").
fn small_shared_vertex_fan() -> Mesh {
    Mesh::new(
        vec![
            [0.0, 1.0, 0.0],
            [-0.03627973049879074, 0.9349027276039124, -0.1823904812335968],
            [-0.06941355019807816, 0.9118914604187012, -0.1675792932510376],
            [-0.09866718202829361, 0.89283686876297, -0.14766594767570496],
            [-0.14111287891864777, 0.8902315497398376, -0.3406769633293152],
        ],
        vec![[0, 1, 2], [3, 2, 4]],
    )
    .unwrap()
}

#[test]
fn shared_vertex_contact_is_the_vertex() {
    let mesh = small_shared_vertex_fan();
    let collider = MeshCollider::new(&mesh);
    let graph = collider
        .trace_self_intersection(
            Mat4::IDENTITY,
            IntersectionOptions {
                self_collision: SelfCollisionFilter::DistinctTriangles,
                ..IntersectionOptions::default()
            },
        )
        .unwrap();
    assert!(graph.segments.is_empty(), "{:#?}", graph.segments);
    assert_eq!(graph.point_contacts.len(), 1);
    let point = &graph.points[graph.point_contacts[0].point as usize];
    assert_eq!(point.feature_a, IntersectionFeature::Vertex { vertex: 2 });
    assert_eq!(point.feature_b, IntersectionFeature::Vertex { vertex: 2 });
}

#[test]
fn shared_vertex_fan_self_arrangement_is_identity() {
    let mesh = small_shared_vertex_fan();
    let arranged = MeshCollider::new(&mesh)
        .arrange_self_intersection(Mat4::IDENTITY, ArrangementOptions::default())
        .unwrap();
    assert_eq!(arranged.arranged.mesh.triangles(), mesh.triangles());
    assert!(arranged.arranged.intersection_edges.is_empty());
    assert!(arranged.contact_vertex_equivalence.is_empty());
}

#[test]
fn skinny_facet_contacts_preserve_weights_channels_and_provenance() {
    use crater::{ArrangementVertexOccurrence, MeshAttributes};

    let h = 2.0_f32.powi(-28);
    let p = [0.75, h * 0.25, 0.0];
    let a = Mesh::new_with_attributes(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, h, 0.0]],
        vec![[0, 1, 2]],
        MeshAttributes {
            tex_coords_0: Some(vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
            ..Default::default()
        },
        None,
    ).unwrap();
    let b = Mesh::new(vec![p, [p[0], p[1], 1.0], [0.8, p[1], 1.0]], vec![[0, 1, 2]]).unwrap();
    let graph = trace_mesh_intersection(MeshInstance::new(&a), MeshInstance::new(&b), Default::default()).unwrap();
    assert_eq!(graph.points.len(), 1);
    let occurrence = &graph.points[0].occurrences[0];
    assert_eq!(occurrence.barycentric_a, [0.25, 0.5, 0.25]);
    assert_eq!(occurrence.position_a, p.map(f64::from));
    let arranged = arrange_mesh_intersection(MeshInstance::new(&a), MeshInstance::new(&b), Default::default()).unwrap();
    let id = arranged.a.intersection_points[0].vertex as usize;
    assert_eq!(arranged.a.mesh.vertices()[id], p);
    assert_eq!(arranged.a.mesh.attributes().tex_coords_0.as_ref().unwrap()[id], [0.5, 0.25]);
    assert!(arranged.a.vertex_provenance[id].contains(&ArrangementVertexOccurrence::SourceTriangle {
        triangle: 0,
        barycentric: [0.25, 0.5, 0.25],
    }));
}

#[test]
fn transform_midpoint_before_rounding_the_world_vertex() {
    let a = Mesh::new(vec![[1., -2., 0.], [2., -2., 0.], [1., 2., 0.]], vec![[0, 1, 2]]).unwrap();
    let next = 1.0 + f32::EPSILON;
    let b = Mesh::new(vec![[1., 0., -1.], [next, 0., 1.], [next, 1., 1.]], vec![[0, 1, 2]]).unwrap();
    let t = Mat4::from_translation(glam::Vec3::new(-1., 0., 0.));
    let result = arrange_mesh_intersection(
        MeshInstance::with_transform(&a, t),
        MeshInstance::with_transform(&b, t),
        ArrangementOptions::default(),
    ).unwrap();
    for operand in [&result.a, &result.b] {
        assert_eq!(operand.intersection_points.len(), 2);
        for contact in &operand.intersection_points {
            assert_eq!(operand.mesh.vertices()[contact.vertex as usize][0], 0.5 * f32::EPSILON);
        }
    }
}
