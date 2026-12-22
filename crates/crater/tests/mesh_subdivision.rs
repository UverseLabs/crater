use approx::assert_relative_eq;
use crater::{
    LoopBoundaryRule, LoopIrregularRule, Mesh, MeshAttributes, MeshSubdivisionOptions,
    MeshSubdivisionReport, MeshSubdivisionResult, SubdivisionEdgeClass, SubdivisionEdgeProvenance,
    SubdivisionScheme, SubdivisionTriangleProvenance, SubdivisionVertexContribution,
    SubdivisionVertexOrigin, SubdivisionVertexProvenance, primitives, subdivide_mesh,
};

const TRIANGLE_PERMUTATIONS: [[u32; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

#[test]
fn loop_extreme_triangle_classification_is_robust_and_permutation_invariant() {
    let options = MeshSubdivisionOptions {
        scheme: SubdivisionScheme::Loop,
        loop_irregular: LoopIrregularRule::Reject,
        ..MeshSubdivisionOptions::default()
    };
    for scale in [f32::MAX, f32::from_bits(1)] {
        for triangle in TRIANGLE_PERMUTATIONS {
            let mesh = Mesh::new(
                vec![[0.0, 0.0, 0.0], [scale, 0.0, 0.0], [0.0, scale, 0.0]],
                vec![triangle],
            )
            .unwrap();
            let result = subdivide_mesh(&mesh, options).unwrap();
            assert_eq!(result.report.topology_before.degenerate_triangles, 0);
            assert!(result.report.preserved_irregular_source_vertices.is_empty());
        }
    }

    for triangle in TRIANGLE_PERMUTATIONS {
        let mesh = Mesh::new(
            vec![[-f32::MAX, 0.0, 0.0], [0.0, 0.0, 0.0], [f32::MAX, 0.0, 0.0]],
            vec![triangle],
        )
        .unwrap();
        assert!(subdivide_mesh(&mesh, options).is_err());
    }
}

#[test]
fn subdivision_is_exactly_power_of_two_scale_equivariant() {
    let mut expected = None;
    for scale in [2.0_f32.powi(-100), 1.0, 2.0_f32.powi(100)] {
        let mesh = Mesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [4.0 * scale, 0.0, 0.0],
                [0.0, 4.0 * scale, 0.0],
            ],
            vec![[0, 1, 2]],
        )
        .unwrap();
        let result = subdivide_mesh(
            &mesh,
            MeshSubdivisionOptions {
                scheme: SubdivisionScheme::Loop,
                loop_irregular: LoopIrregularRule::Reject,
                ..MeshSubdivisionOptions::default()
            },
        )
        .unwrap();
        let normalized = result
            .mesh
            .vertices()
            .iter()
            .map(|position| position.map(|component| component / scale))
            .collect::<Vec<_>>();
        if let Some((vertices, triangles)) = &expected {
            assert_eq!(&normalized, vertices);
            assert_eq!(result.mesh.triangles(), triangles);
        } else {
            expected = Some((normalized, result.mesh.triangles().to_vec()));
        }
    }
}

#[test]
fn midpoint_refines_closed_manifold_without_changing_incidence_or_volume() {
    let mesh = primitives::cube(2.0).unwrap();
    let result = subdivide_mesh(&mesh, MeshSubdivisionOptions::default()).unwrap();

    assert_eq!(result.mesh.vertex_count(), 26);
    assert_eq!(result.mesh.triangle_count(), 48);
    assert!(result.report.topology_before.is_closed_manifold());
    assert!(result.report.topology_after.is_closed_manifold());
    assert_eq!(result.report.edge_provenance.len(), 18);
    assert_eq!(result.report.triangle_provenance.len(), 48);
    assert_eq!(result.report.source_triangle_children[0], [0, 1, 2, 3]);
    assert_relative_eq!(
        result.report.topology_after.signed_volume,
        result.report.topology_before.signed_volume,
        epsilon = 1.0e-12
    );
    assert!(
        result
            .report
            .edge_provenance
            .iter()
            .all(|edge| edge.class == SubdivisionEdgeClass::Interior)
    );
}

#[test]
fn midpoint_preserves_and_interpolates_every_channel_and_material() {
    let mesh = Mesh::new_with_attributes(
        vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
        vec![[0, 1, 2]],
        MeshAttributes {
            normals: Some(vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            tangents: Some(vec![
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, -1.0],
                [0.0, 0.0, 1.0, -1.0],
            ]),
            tex_coords_0: Some(vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
            colors_0: Some(vec![
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 1.0],
            ]),
        },
        Some(vec![37]),
    )
    .unwrap();
    let result = mesh.subdivided(MeshSubdivisionOptions::default()).unwrap();
    let edge = result
        .report
        .edge_provenance
        .iter()
        .find(|edge| edge.source_edge == [0, 1])
        .unwrap();
    let midpoint = edge.output_vertex as usize;
    let attributes = result.mesh.attributes();

    assert_eq!(result.mesh.vertices()[midpoint], [1.0, 0.0, 0.0]);
    assert_eq!(attributes.normals.as_ref().unwrap()[0], [1.0, 0.0, 0.0]);
    assert_relative_eq!(
        attributes.normals.as_ref().unwrap()[midpoint][0],
        std::f32::consts::FRAC_1_SQRT_2,
        epsilon = 1.0e-6
    );
    assert_relative_eq!(
        attributes.normals.as_ref().unwrap()[midpoint][1],
        std::f32::consts::FRAC_1_SQRT_2,
        epsilon = 1.0e-6
    );
    let tangent = attributes.tangents.as_ref().unwrap()[midpoint];
    assert_relative_eq!(
        tangent[0],
        std::f32::consts::FRAC_1_SQRT_2,
        epsilon = 1.0e-6
    );
    assert_relative_eq!(
        tangent[1],
        std::f32::consts::FRAC_1_SQRT_2,
        epsilon = 1.0e-6
    );
    assert_eq!(tangent[3], 1.0);
    assert_eq!(
        attributes.tex_coords_0.as_ref().unwrap()[midpoint],
        [0.5, 0.0]
    );
    assert_eq!(
        attributes.colors_0.as_ref().unwrap()[midpoint],
        [0.5, 0.5, 0.0, 1.0]
    );
    assert_eq!(result.mesh.triangle_materials(), Some(&[37; 4][..]));
    assert_eq!(
        result.report.vertex_provenance[midpoint].origin,
        SubdivisionVertexOrigin::SourceEdge([0, 1])
    );
    assert_eq!(
        result
            .report
            .triangle_provenance
            .iter()
            .map(|entry| (entry.source_triangle, entry.child))
            .collect::<Vec<_>>(),
        vec![(0, 0), (0, 1), (0, 2), (0, 3)]
    );
}

#[test]
fn loop_uses_classical_open_boundary_and_interior_edge_masks() {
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
    let result = subdivide_mesh(
        &mesh,
        MeshSubdivisionOptions {
            scheme: SubdivisionScheme::Loop,
            ..MeshSubdivisionOptions::default()
        },
    )
    .unwrap();

    assert_eq!(result.mesh.vertices()[0], [0.125, 0.125, 0.0]);
    let diagonal = result
        .report
        .edge_provenance
        .iter()
        .find(|edge| edge.source_edge == [0, 2])
        .unwrap();
    assert_eq!(diagonal.class, SubdivisionEdgeClass::Interior);
    assert_eq!(
        result.mesh.vertices()[diagonal.output_vertex as usize],
        [0.5, 0.5, 0.0]
    );
    assert_eq!(result.report.topology_before.boundary_edges, 4);
    assert_eq!(result.report.topology_after.boundary_edges, 8);
    assert_eq!(result.report.topology_after.non_manifold_edges, 0);
    assert!(result.report.preserved_irregular_source_vertices.is_empty());

    let preserved = subdivide_mesh(
        &mesh,
        MeshSubdivisionOptions {
            scheme: SubdivisionScheme::Loop,
            loop_boundary: LoopBoundaryRule::Preserve,
            ..MeshSubdivisionOptions::default()
        },
    )
    .unwrap();
    assert_eq!(preserved.mesh.vertices()[..4], mesh.vertices()[..4]);
}

#[test]
fn loop_refines_a_closed_manifold_deterministically() {
    let mesh = tetrahedron();
    let options = MeshSubdivisionOptions {
        scheme: SubdivisionScheme::Loop,
        ..MeshSubdivisionOptions::default()
    };
    let first = subdivide_mesh(&mesh, options).unwrap();
    let second = subdivide_mesh(&mesh, options).unwrap();

    assert_eq!(first.mesh, second.mesh);
    assert_eq!(first.report, second.report);
    assert!(first.report.topology_after.is_closed_manifold());
    assert_eq!(first.mesh.vertex_count(), 10);
    assert_eq!(first.mesh.triangle_count(), 16);
    // Valence-three Loop mask: 7/16 at the source and 3/16 at each neighbor.
    assert_eq!(first.mesh.vertices()[0], [0.1875, 0.1875, 0.1875]);
}

#[test]
fn non_manifold_edges_are_refined_without_being_silently_healed() {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    )
    .unwrap();
    let options = MeshSubdivisionOptions {
        scheme: SubdivisionScheme::Loop,
        ..MeshSubdivisionOptions::default()
    };
    let result = subdivide_mesh(&mesh, options).unwrap();
    let shared = result
        .report
        .edge_provenance
        .iter()
        .find(|edge| edge.source_edge == [0, 1])
        .unwrap();

    assert_eq!(
        shared.class,
        SubdivisionEdgeClass::NonManifold { incidence: 3 }
    );
    assert_eq!(
        result.mesh.vertices()[shared.output_vertex as usize],
        [1.0, 0.0, 0.0]
    );
    assert_eq!(result.mesh.vertices()[0], mesh.vertices()[0]);
    assert_eq!(result.mesh.vertices()[1], mesh.vertices()[1]);
    assert_eq!(result.report.topology_before.non_manifold_edges, 1);
    assert_eq!(result.report.topology_after.non_manifold_edges, 2);
    assert_eq!(
        result.report.preserved_irregular_source_vertices,
        vec![0, 1]
    );

    let rejected = subdivide_mesh(
        &mesh,
        MeshSubdivisionOptions {
            scheme: SubdivisionScheme::Loop,
            loop_irregular: LoopIrregularRule::Reject,
            ..MeshSubdivisionOptions::default()
        },
    );
    assert!(rejected.is_err());

    // Topology-neutral midpoint mode supports the same input regardless of
    // the Loop-only rejection option.
    let midpoint = subdivide_mesh(
        &mesh,
        MeshSubdivisionOptions {
            scheme: SubdivisionScheme::Midpoint,
            loop_irregular: LoopIrregularRule::Reject,
            ..MeshSubdivisionOptions::default()
        },
    )
    .unwrap();
    assert_eq!(midpoint.report.topology_after.non_manifold_edges, 2);
}

#[test]
fn disconnected_vertex_fans_are_detected_even_when_every_edge_is_manifold() {
    let mesh = two_tetrahedra_sharing_one_vertex();
    assert_eq!(mesh.topology_report().boundary_edges, 0);
    assert_eq!(mesh.topology_report().non_manifold_edges, 0);
    let result = subdivide_mesh(
        &mesh,
        MeshSubdivisionOptions {
            scheme: SubdivisionScheme::Loop,
            ..MeshSubdivisionOptions::default()
        },
    )
    .unwrap();

    assert!(
        result
            .report
            .preserved_irregular_source_vertices
            .contains(&0)
    );
    assert_eq!(result.mesh.vertices()[0], mesh.vertices()[0]);
    assert!(
        subdivide_mesh(
            &mesh,
            MeshSubdivisionOptions {
                scheme: SubdivisionScheme::Loop,
                loop_irregular: LoopIrregularRule::Reject,
                ..MeshSubdivisionOptions::default()
            }
        )
        .is_err()
    );
}

#[test]
fn degenerate_facets_remain_auditable_and_do_not_panic() {
    let mesh = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [9.0, 9.0, 9.0]],
        vec![[0, 0, 1]],
    )
    .unwrap();
    let result = subdivide_mesh(
        &mesh,
        MeshSubdivisionOptions {
            scheme: SubdivisionScheme::Loop,
            ..MeshSubdivisionOptions::default()
        },
    )
    .unwrap();

    assert_eq!(result.mesh.triangle_count(), 4);
    assert_eq!(result.report.topology_before.degenerate_triangles, 1);
    assert_eq!(result.report.topology_after.degenerate_triangles, 4);
    assert_eq!(result.report.topology_after.unreferenced_vertices, 1);
    assert!(
        result
            .report
            .edge_provenance
            .iter()
            .all(|edge| matches!(edge.class, SubdivisionEdgeClass::Degenerate { .. }))
    );
    assert_eq!(
        result.report.preserved_irregular_source_vertices,
        vec![0, 1]
    );
}

fn tetrahedron() -> Mesh {
    Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
    )
    .unwrap()
}

fn two_tetrahedra_sharing_one_vertex() -> Mesh {
    Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        vec![
            [0, 2, 1],
            [0, 1, 3],
            [1, 2, 3],
            [2, 0, 3],
            [0, 5, 4],
            [0, 4, 6],
            [4, 5, 6],
            [5, 0, 6],
        ],
    )
    .unwrap()
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "manual release-mode alternating 11-sample midpoint subdivision A/B benchmark"]
fn benchmark_hash_edge_index_against_ordered_reference() {
    use std::collections::BTreeMap;
    use std::hint::black_box;
    use std::time::{Duration, Instant};

    let base = primitives::deformed_sphere(1.0, 192, 96).unwrap();
    let mesh = Mesh::new_with_attributes(
        base.vertices().to_vec(),
        base.triangles().to_vec(),
        MeshAttributes::default(),
        Some(vec![19; base.triangle_count()]),
    )
    .unwrap();
    let options = MeshSubdivisionOptions::default();

    // Validate identical geometry, indexing, materials, and topology before
    // measuring either implementation.
    let candidate = subdivide_mesh(&mesh, options).unwrap();
    let reference = ordered_reference(&mesh);
    assert_eq!(candidate.mesh, reference.mesh);
    assert_eq!(candidate.report, reference.report);
    assert!(candidate.report.topology_after.is_closed_manifold());

    black_box(subdivide_mesh(&mesh, options).unwrap());
    black_box(ordered_reference(&mesh));
    let mut ordered = Vec::with_capacity(11);
    let mut hashed = Vec::with_capacity(11);
    for sample in 0..11 {
        if sample & 1 == 0 {
            ordered.push(measure(|| ordered_reference(&mesh)));
            hashed.push(measure(|| subdivide_mesh(&mesh, options).unwrap()));
        } else {
            hashed.push(measure(|| subdivide_mesh(&mesh, options).unwrap()));
            ordered.push(measure(|| ordered_reference(&mesh)));
        }
    }
    let ordered = distribution(&ordered);
    let hashed = distribution(&hashed);
    eprintln!(
        "midpoint subdivision A/B: vertices={} triangles={} ordered+provenance median/p95/p99/MAD={:.3}/{:.3}/{:.3}/{:.3} ms hash+provenance median/p95/p99/MAD={:.3}/{:.3}/{:.3}/{:.3} ms speedup={:.2}x",
        mesh.vertex_count(),
        mesh.triangle_count(),
        milliseconds(ordered.median),
        milliseconds(ordered.p95),
        milliseconds(ordered.p99),
        milliseconds(ordered.mad),
        milliseconds(hashed.median),
        milliseconds(hashed.p95),
        milliseconds(hashed.p99),
        milliseconds(hashed.mad),
        ordered.median.as_secs_f64() / hashed.median.as_secs_f64(),
    );

    struct ReferenceEdge {
        low: u32,
        high: u32,
        incident_triangles: Vec<u32>,
    }

    fn ordered_reference(mesh: &Mesh) -> MeshSubdivisionResult {
        let topology_before = mesh.topology_report();
        let mut edge_by_key = BTreeMap::<u64, u32>::new();
        let mut edges = Vec::<ReferenceEdge>::new();
        let mut triangle_edges = vec![[0_u32; 3]; mesh.triangle_count()];
        for (source_triangle, &[a, b, c]) in mesh.triangles().iter().enumerate() {
            for (slot, (first, second)) in [(a, b), (b, c), (c, a)].into_iter().enumerate() {
                let (low, high) = if first <= second {
                    (first, second)
                } else {
                    (second, first)
                };
                let key = (u64::from(low) << 32) | u64::from(high);
                let edge = if let Some(&edge) = edge_by_key.get(&key) {
                    edge
                } else {
                    let edge = edges.len() as u32;
                    edges.push(ReferenceEdge {
                        low,
                        high,
                        incident_triangles: Vec::new(),
                    });
                    edge_by_key.insert(key, edge);
                    edge
                };
                edges[edge as usize]
                    .incident_triangles
                    .push(source_triangle as u32);
                triangle_edges[source_triangle][slot] = edge;
            }
        }

        let mut vertices = mesh.vertices().to_vec();
        let mut vertex_provenance = (0..mesh.vertex_count() as u32)
            .map(|source_vertex| SubdivisionVertexProvenance {
                output_vertex: source_vertex,
                origin: SubdivisionVertexOrigin::SourceVertex(source_vertex),
                contributions: vec![SubdivisionVertexContribution {
                    source_vertex,
                    weight: 1.0,
                }],
            })
            .collect::<Vec<_>>();
        let mut edge_provenance = Vec::with_capacity(edges.len());
        for edge in &edges {
            let output_vertex = vertices.len() as u32;
            vertices.push(std::array::from_fn(|component| {
                ((f64::from(mesh.vertices()[edge.low as usize][component])
                    + f64::from(mesh.vertices()[edge.high as usize][component]))
                    * 0.5) as f32
            }));
            vertex_provenance.push(SubdivisionVertexProvenance {
                output_vertex,
                origin: SubdivisionVertexOrigin::SourceEdge([edge.low, edge.high]),
                contributions: vec![
                    SubdivisionVertexContribution {
                        source_vertex: edge.low,
                        weight: 0.5,
                    },
                    SubdivisionVertexContribution {
                        source_vertex: edge.high,
                        weight: 0.5,
                    },
                ],
            });
            edge_provenance.push(SubdivisionEdgeProvenance {
                source_edge: [edge.low, edge.high],
                output_vertex,
                class: match edge.incident_triangles.len() {
                    1 => SubdivisionEdgeClass::Boundary,
                    2 => SubdivisionEdgeClass::Interior,
                    incidence => SubdivisionEdgeClass::NonManifold {
                        incidence: incidence as u32,
                    },
                },
                incident_triangles: edge.incident_triangles.clone(),
            });
        }

        let mut triangles = Vec::with_capacity(mesh.triangle_count() * 4);
        let mut triangle_provenance = Vec::with_capacity(mesh.triangle_count() * 4);
        let mut source_triangle_children = Vec::with_capacity(mesh.triangle_count());
        let mut materials = mesh
            .triangle_materials()
            .map(|_| Vec::with_capacity(mesh.triangle_count() * 4));
        for (source_triangle, &[a, b, c]) in mesh.triangles().iter().enumerate() {
            let [ab, bc, ca] =
                triangle_edges[source_triangle].map(|edge| mesh.vertex_count() as u32 + edge);
            let first_child = triangles.len() as u32;
            source_triangle_children.push([
                first_child,
                first_child + 1,
                first_child + 2,
                first_child + 3,
            ]);
            triangles.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
            triangle_provenance.extend((0..4).map(|child| SubdivisionTriangleProvenance {
                output_triangle: first_child + child,
                source_triangle: source_triangle as u32,
                child: child as u8,
            }));
            if let (Some(output), Some(source)) = (&mut materials, mesh.triangle_materials()) {
                output.extend([source[source_triangle]; 4]);
            }
        }
        let mesh =
            Mesh::new_with_attributes(vertices, triangles, MeshAttributes::default(), materials)
                .unwrap();
        let topology_after = mesh.topology_report();
        MeshSubdivisionResult {
            mesh,
            report: MeshSubdivisionReport {
                topology_before,
                topology_after,
                vertex_provenance,
                edge_provenance,
                triangle_provenance,
                source_triangle_children,
                preserved_irregular_source_vertices: Vec::new(),
            },
        }
    }

    fn measure<T>(operation: impl FnOnce() -> T) -> Duration {
        let start = Instant::now();
        black_box(operation());
        start.elapsed()
    }

    #[derive(Clone, Copy)]
    struct Distribution {
        median: Duration,
        p95: Duration,
        p99: Duration,
        mad: Duration,
    }

    fn distribution(samples: &[Duration]) -> Distribution {
        let mut sorted = samples.to_vec();
        sorted.sort_unstable();
        let median = sorted[sorted.len() / 2];
        let p95 = sorted[percentile_index(sorted.len(), 0.95)];
        let p99 = sorted[percentile_index(sorted.len(), 0.99)];
        let mut deviations = samples
            .iter()
            .map(|sample| sample.abs_diff(median))
            .collect::<Vec<_>>();
        deviations.sort_unstable();
        let mad = deviations[deviations.len() / 2];
        Distribution {
            median,
            p95,
            p99,
            mad,
        }
    }

    fn percentile_index(len: usize, percentile: f64) -> usize {
        ((len as f64 * percentile).ceil() as usize)
            .saturating_sub(1)
            .min(len - 1)
    }

    fn milliseconds(duration: Duration) -> f64 {
        duration.as_secs_f64() * 1_000.0
    }
}
