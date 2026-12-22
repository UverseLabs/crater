//! Adversarial tests of the exact offset embedding check: touching,
//! coplanar and near-degenerate contacts, seams, folds, large offsets, and an
//! independent oracle (the repair module's exact self-intersection
//! diagnosis) on random degenerate-rich triangle soups.

use std::collections::BTreeSet;

use crater::Mesh;
use crater::generators::{PlaneOptions, TorusOptions, plane, torus};
use crater::offset::{
    BoundaryWallSeamPolicy, MeshOffsetOptions, OffsetEmbeddingStatus, OffsetError,
    OffsetIntersectionKind, OffsetIntersectionPolicy, OffsetOperation, OffsetResourceLimits,
    OffsetTopologyHandling, OffsetTopologyPolicy, PreparedMeshOffset, ShellPlacement,
    offset_mesh,
};
use crater::primitives;
use crater::repair::{RepairResourceLimits, SelfIntersectionPolicy, diagnose_mesh_repair};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn preserve_all() -> OffsetTopologyPolicy {
    OffsetTopologyPolicy {
        open_boundaries: OffsetTopologyHandling::Preserve,
        non_manifold_edges: OffsetTopologyHandling::Preserve,
        orientation_conflicts: OffsetTopologyHandling::Preserve,
        degenerate_triangles: OffsetTopologyHandling::Preserve,
        duplicate_facets: OffsetTopologyHandling::Preserve,
        disconnected_vertex_fans: OffsetTopologyHandling::Preserve,
        unreferenced_vertices: OffsetTopologyHandling::Preserve,
    }
}

fn exact(intersections: OffsetIntersectionPolicy) -> MeshOffsetOptions {
    MeshOffsetOptions {
        topology: preserve_all(),
        intersections,
        ..MeshOffsetOptions::default()
    }
}

/// The exact contacts of `mesh` itself (a zero offset is the identity).
fn contacts(mesh: &Mesh) -> Vec<(u32, u32, OffsetIntersectionKind)> {
    let result = offset_mesh(
        mesh,
        OffsetOperation::Surface { distance: 0.0 },
        exact(OffsetIntersectionPolicy::DiagnoseExact),
    )
    .unwrap();
    assert_eq!(result.mesh.vertices(), mesh.vertices());
    result
        .report
        .embedding
        .intersections
        .iter()
        .map(|c| (c.triangle_a, c.triangle_b, c.kind))
        .collect()
}

fn soup(triangles: &[[[f32; 3]; 3]]) -> Mesh {
    let vertices = triangles.iter().flatten().copied().collect();
    let indices = (0..triangles.len() as u32)
        .map(|t| [3 * t, 3 * t + 1, 3 * t + 2])
        .collect();
    Mesh::new(vertices, indices).unwrap()
}

const T: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];

#[test]
fn default_policy_is_the_exact_check() {
    assert_eq!(
        MeshOffsetOptions::default().intersections,
        OffsetIntersectionPolicy::DiagnoseExact
    );
}

#[test]
fn crossing_touching_coplanar_and_near_degenerate_soups() -> TestResult {
    use OffsetIntersectionKind::*;
    let ulp = f32::from_bits(1.0f32.to_bits() + 1) - 1.0;
    let cases: [([[f32; 3]; 3], Option<OffsetIntersectionKind>); 9] = [
        ([[0.2, 0.2, -1.0], [0.2, 0.2, 1.0], [5.0, 5.0, 0.5]], Some(Crossing)),
        ([[0.2, 0.2, 0.0], [0.3, 0.2, 1.0], [0.2, 0.3, 1.0]], Some(DegenerateContact)),
        ([[0.5, 0.5, 0.0], [0.5, 0.5, 1.0], [1.0, 1.0, 1.0]], Some(DegenerateContact)),
        ([[0.5, 0.0, 0.0], [1.5, 0.0, 0.0], [0.5, 1.0, 0.0]], Some(DegenerateContact)),
        ([[0.1, 0.1, 0.0], [0.2, 0.1, 0.0], [0.1, 0.2, 0.0]], Some(DegenerateContact)),
        ([[0.6, 0.6, 0.0], [1.0, 1.0, 0.0], [0.6, 1.0, 0.0]], None),
        ([[0.2, 0.2, ulp], [0.3, 0.2, 1.0], [0.2, 0.3, 1.0]], None),
        ([[0.2, 0.2, -ulp], [0.3, 0.2, 1.0], [0.2, 0.3, 1.0]], Some(Crossing)),
        // A vertex one ulp beyond the hypotenuse, in the plane.
        ([[0.5, 0.5 + 0.5 * ulp, 0.0], [2.0, 2.0, 0.0], [0.5, 2.0, 0.0]], None),
    ];
    for (other, expected) in cases {
        let mesh = soup(&[T, other]);
        let found = contacts(&mesh);
        assert_eq!(
            found,
            expected.map(|kind| (0, 1, kind)).into_iter().collect::<Vec<_>>(),
            "{other:?}"
        );
        let status = offset_mesh(
            &mesh,
            OffsetOperation::Surface { distance: 0.0 },
            exact(OffsetIntersectionPolicy::DiagnoseExact),
        )?
        .report
        .embedding
        .status;
        assert_eq!(
            status,
            if expected.is_some() {
                OffsetEmbeddingStatus::NotEmbedded
            } else {
                OffsetEmbeddingStatus::ExactlyEmbedded
            }
        );
        let rejected = offset_mesh(
            &mesh,
            OffsetOperation::Surface { distance: 0.0 },
            exact(OffsetIntersectionPolicy::RejectExact),
        );
        match expected {
            Some(kind) => assert!(matches!(
                rejected,
                Err(OffsetError::SelfIntersection {
                    triangle_a: 0,
                    triangle_b: 1,
                    kind: found_kind
                }) if found_kind == kind
            )),
            None => assert!(rejected.is_ok()),
        }
    }
    Ok(())
}

#[test]
fn shared_corner_and_shared_edge_folds_are_found_where_the_box_screen_is_blind() -> TestResult {
    // Two coplanar triangles sharing edge 0-1 and folded onto one side.
    let fold = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.5, 0.0],
        ],
        vec![[0, 1, 2], [1, 0, 3]],
    )?;
    assert_eq!(
        contacts(&fold),
        vec![(0, 1, OffsetIntersectionKind::SharedEdgeFold)]
    );
    // The same pair with the apex across the edge is a valid hinge.
    let hinge = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, -0.5, 0.0],
        ],
        vec![[0, 1, 2], [1, 0, 3]],
    )?;
    assert!(contacts(&hinge).is_empty());
    // Two triangles sharing only vertex 0 with overlapping wedges.
    let wedge = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 2.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 3, 4]],
    )?;
    assert_eq!(
        contacts(&wedge),
        vec![(0, 1, OffsetIntersectionKind::SharedCornerOverlap)]
    );
    // The legacy box screen skips index-adjacent pairs: it calls both clear.
    for mesh in [&fold, &wedge] {
        let screened = offset_mesh(
            mesh,
            OffsetOperation::Surface { distance: 0.0 },
            MeshOffsetOptions {
                topology: preserve_all(),
                intersections: OffsetIntersectionPolicy::DiagnosePotential,
                ..MeshOffsetOptions::default()
            },
        )?;
        assert_eq!(
            screened.report.embedding.status,
            OffsetEmbeddingStatus::NonAdjacentAabbsDisjoint
        );
    }
    // A duplicate facet is coincident.
    let duplicate = Mesh::new(T.to_vec(), vec![[0, 1, 2], [0, 2, 1]])?;
    assert_eq!(
        contacts(&duplicate),
        vec![(0, 1, OffsetIntersectionKind::CoincidentFacets)]
    );
    Ok(())
}

#[test]
fn coordinate_seams_are_one_point_not_a_contact() -> TestResult {
    // The quad split along its diagonal, with the diagonal's vertices
    // duplicated: the two triangles share no index but two exact points.
    let seam = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )?;
    assert!(contacts(&seam).is_empty());
    // A torus with UV seams at distance zero.
    let ring = torus(TorusOptions::default())?;
    assert!(contacts(&ring).is_empty());
    Ok(())
}

#[test]
fn degenerate_output_triangles_are_reported_and_rejected() -> TestResult {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [5.0, 5.0, 5.0],
            [6.0, 6.0, 6.0],
            [7.0, 7.0, 7.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )?;
    let result = offset_mesh(
        &mesh,
        OffsetOperation::Surface { distance: 0.0 },
        exact(OffsetIntersectionPolicy::DiagnoseExact),
    )?;
    assert_eq!(result.report.embedding.degenerate_triangles, vec![1]);
    assert_eq!(
        result.report.embedding.status,
        OffsetEmbeddingStatus::NotEmbedded
    );
    assert!(matches!(
        offset_mesh(
            &mesh,
            OffsetOperation::Surface { distance: 0.0 },
            exact(OffsetIntersectionPolicy::RejectExact),
        ),
        Err(OffsetError::DegenerateOutputTriangle { triangle: 1 })
    ));
    Ok(())
}

#[test]
fn small_offsets_are_embedded_and_large_offsets_self_intersect() -> TestResult {
    let sphere = primitives::deformed_sphere(1.0, 48, 32)?;
    let options = MeshOffsetOptions::default();
    let prepared = PreparedMeshOffset::new(&sphere, options)?;
    for distance in [0.0, 0.001, 0.01, 0.05, -0.01] {
        let result = prepared.apply(OffsetOperation::Surface { distance })?;
        let embedding = &result.report.embedding;
        assert_eq!(
            embedding.status,
            OffsetEmbeddingStatus::ExactlyEmbedded,
            "{distance}: {:?}",
            &embedding.intersections[..embedding.intersections.len().min(4)]
        );
        assert!(embedding.index_adjacent_pair_tests > 0);
        assert_eq!(embedding.ignored_index_adjacent_pairs, 0);
    }
    // Far beyond the smallest radius of curvature of the deformation, the
    // vertex-normal offset folds over. Whatever the status, RejectExact
    // names the first listed contact.
    for distance in [-0.6, -1.5, 0.5, 3.0] {
        let result = prepared.apply(OffsetOperation::Surface { distance })?;
        let embedding = &result.report.embedding;
        eprintln!(
            "distance {distance}: {:?}, {} contacts, {} degenerate",
            embedding.status,
            embedding.intersections.len(),
            embedding.degenerate_triangles.len()
        );
        if distance < 0.0 {
            assert_eq!(embedding.status, OffsetEmbeddingStatus::NotEmbedded, "{distance}");
        }
        // Ascending and unique.
        assert!(embedding.intersections.windows(2).all(|w| w[0] < w[1]));
        let rejected = PreparedMeshOffset::new(
            &sphere,
            MeshOffsetOptions {
                intersections: OffsetIntersectionPolicy::RejectExact,
                ..options
            },
        )?
        .apply(OffsetOperation::Surface { distance });
        match (embedding.degenerate_triangles.first(), embedding.intersections.first()) {
            (Some(&triangle), _) => assert!(matches!(
                rejected,
                Err(OffsetError::DegenerateOutputTriangle { triangle: found }) if found == triangle
            )),
            (None, Some(first)) => assert!(matches!(
                rejected,
                Err(OffsetError::SelfIntersection { triangle_a, triangle_b, kind })
                    if (triangle_a, triangle_b, kind)
                        == (first.triangle_a, first.triangle_b, first.kind)
            )),
            (None, None) => assert!(rejected.is_ok()),
        }
    }
    Ok(())
}

#[test]
fn thickened_sheets_with_exact_seams_and_overlapping_layers() -> TestResult {
    let sheet = plane(PlaneOptions {
        x_segments: 12,
        z_segments: 8,
        ..Default::default()
    })?;
    for seams in [
        BoundaryWallSeamPolicy::ShareLayerVertices,
        BoundaryWallSeamPolicy::DuplicateBoundaryVertices,
    ] {
        let options = MeshOffsetOptions {
            boundary_wall_seams: seams,
            ..MeshOffsetOptions::default()
        };
        let result = offset_mesh(
            &sheet,
            OffsetOperation::ThickenOpenSheets {
                thickness: 0.05,
                placement: ShellPlacement::Centered,
            },
            options,
        )?;
        assert_eq!(
            result.report.embedding.status,
            OffsetEmbeddingStatus::ExactlyEmbedded,
            "{seams:?}"
        );
    }
    // A sheet folded back over itself 0.05 above, joined by a strip at
    // x = 1: a 0.2 shell's layers interpenetrate.
    let folded = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.05],
            [1.0, 0.0, 0.05],
            [1.0, 1.0, 0.05],
            [0.0, 1.0, 0.05],
        ],
        vec![
            [0, 1, 2],
            [0, 2, 3],
            [2, 1, 5],
            [2, 5, 6],
            [4, 6, 5],
            [4, 7, 6],
        ],
    )?;
    let result = offset_mesh(
        &folded,
        OffsetOperation::ThickenOpenSheets {
            thickness: 0.2,
            placement: ShellPlacement::Centered,
        },
        MeshOffsetOptions::default(),
    )?;
    assert_eq!(
        result.report.embedding.status,
        OffsetEmbeddingStatus::NotEmbedded
    );
    Ok(())
}

#[test]
fn exact_budgets_fail_explicitly() -> TestResult {
    let mesh = primitives::deformed_sphere(1.0, 16, 8)?;
    let full = offset_mesh(
        &mesh,
        OffsetOperation::Surface { distance: -1.5 },
        MeshOffsetOptions::default(),
    )?;
    let tests = full.report.embedding.candidate_pair_tests;
    let found = full.report.embedding.intersections.len();
    assert!(found > 1);
    let limited = |tests: usize, retained: usize| {
        offset_mesh(
            &mesh,
            OffsetOperation::Surface { distance: -1.5 },
            MeshOffsetOptions {
                limits: OffsetResourceLimits {
                    maximum_candidate_pair_tests: tests,
                    maximum_retained_potential_pairs: retained,
                    ..OffsetResourceLimits::default()
                },
                ..MeshOffsetOptions::default()
            },
        )
    };
    assert!(limited(tests, found).is_ok());
    for budget in [1, full.report.embedding.index_adjacent_pair_tests, tests - 1] {
        assert!(matches!(
            limited(budget, found),
            Err(OffsetError::ResourceLimit {
                resource: "exact embedding pair tests",
                actual,
                limit
            }) if limit == budget && actual == budget + 1
        ));
    }
    assert!(matches!(
        limited(tests, found - 1),
        Err(OffsetError::ResourceLimit {
            resource: "retained exact intersections",
            actual,
            limit
        }) if actual == found && limit == found - 1
    ));
    Ok(())
}

/// Random soups on a 5³ integer lattice: coplanar, collinear, touching and
/// shared-vertex configurations are common. Vertices are welded by
/// coordinate, so index sharing equals point sharing, and the exact contact
/// set must equal the repair module's independent exact diagnosis.
#[test]
fn random_lattice_soups_match_the_independent_repair_oracle() -> TestResult {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut compared = 0usize;
    let mut kinds = BTreeSet::new();
    for _ in 0..400 {
        let mut vertices: Vec<[f32; 3]> = Vec::new();
        let mut triangles = Vec::new();
        let index_of = |point: [f32; 3], vertices: &mut Vec<[f32; 3]>| {
            if let Some(index) = vertices.iter().position(|&v| v == point) {
                index as u32
            } else {
                vertices.push(point);
                vertices.len() as u32 - 1
            }
        };
        for _ in 0..12 {
            let mut corner = || {
                let r = next();
                [(r % 5) as f32, ((r >> 8) % 5) as f32, ((r >> 16) % 5) as f32]
            };
            let corners = [corner(), corner(), corner()];
            let triangle = corners.map(|c| index_of(c, &mut vertices));
            if triangle[0] != triangle[1] && triangle[1] != triangle[2] && triangle[0] != triangle[2]
            {
                triangles.push(triangle);
            }
        }
        if triangles.len() < 2 {
            continue;
        }
        let mesh = Mesh::new(vertices, triangles)?;
        let mine: BTreeSet<(u32, u32)> = contacts(&mesh)
            .into_iter()
            .map(|(a, b, kind)| {
                kinds.insert(kind);
                (a, b)
            })
            .collect();
        let oracle = diagnose_mesh_repair(
            &mesh,
            SelfIntersectionPolicy::Diagnose,
            RepairResourceLimits::default(),
        )?;
        let theirs: BTreeSet<(u32, u32)> = oracle
            .self_intersections
            .contacts
            .iter()
            .map(|c| (c.triangle_a, c.triangle_b))
            .collect();
        assert_eq!(mine, theirs, "{mesh:?}");
        compared += mine.len();
    }
    assert!(compared > 500, "{compared}");
    assert!(kinds.len() >= 4, "{kinds:?}");
    Ok(())
}
