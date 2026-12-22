//! Include as child of simplify::contract_tests; existing bit oracle remains unchanged.
use super::*;
use crate::simplify::face_map_shadow;

fn check(source: &Mesh, options: MeshSimplifyOptions) -> face_map_shadow::Census {
    let original = simplify_mesh(source, options);
    let (observed, census) = face_map_shadow::capture(|| simplify_mesh(source, options));
    match (original, observed) {
        (Ok(original), Ok(observed)) => {
            assert_complete_result(&original, &observed);
            assert_eq!(
                original.report.topology_before.signed_volume.to_bits(),
                observed.report.topology_before.signed_volume.to_bits()
            );
            assert_eq!(
                original.report.topology_after.signed_volume.to_bits(),
                observed.report.topology_after.signed_volume.to_bits()
            );
            assert_eq!(
                census.map_constructions,
                usize::from(source.vertex_count() != 0)
            );
            if census.map_constructions != 0 {
                assert_eq!(census.construction_entries, source.triangle_count());
                assert_eq!(
                    census.accepted_snapshots,
                    observed.report.accepted_collapses
                );
                assert_eq!(census.snapshots, observed.report.accepted_collapses + 1);
            }
        }
        (Err(original), Err(observed)) => {
            assert_eq!(
                std::mem::discriminant(&original),
                std::mem::discriminant(&observed)
            );
            assert_eq!(original.to_string(), observed.to_string());
        }
        _ => panic!("observer changed success/error result"),
    }
    census
}

fn tetrahedron() -> Mesh {
    Mesh::new(
        vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
    )
    .unwrap()
}

#[test]
fn shadow_keeps_tetrahedron_local_duplicate_rejection_and_resets_on_unwind() {
    let source = tetrahedron();
    let options = MeshSimplifyOptions {
        maximum_normal_deviation_radians: std::f64::consts::PI,
        minimum_triangle_area: 0.0,
        ..MeshSimplifyOptions::triangle_count(2)
    };
    let result = simplify_mesh(&source, options).unwrap();
    assert_eq!(result.report.accepted_collapses, 0);
    assert!(result.report.rejections.duplicate_facet > 0);
    let census = check(&source, options);
    assert!(census.admitted_closed);
    assert_eq!(census.accepted_snapshots, 0);
    let unwind = std::panic::catch_unwind(|| {
        face_map_shadow::capture(|| panic!("intentional observer-reset check"));
    });
    assert!(unwind.is_err());
    let (_, empty) = face_map_shadow::capture(|| ());
    assert_eq!(empty.snapshots, 0);
    check(&source, options);
}

#[test]
fn shadow_checks_productive_closed_irregular_material_and_quality_paths() {
    let cube = primitives::cube(2.0).unwrap();
    let mut points = cube.vertices().to_vec();
    let mut faces = cube.triangles().to_vec();
    let offset = points.len() as u32;
    points.extend(
        cube.vertices()
            .iter()
            .map(|point| [point[0] + 5.0, point[1], point[2]]),
    );
    faces.extend(
        cube.triangles()
            .iter()
            .map(|face| face.map(|id| id + offset)),
    );
    points.push([-0.0, 0.0, 17.0]);
    let mut sources = closed_sources();
    sources.push(Mesh::new(points, faces).unwrap());
    sources.push(primitives::uv_sphere(1.0, 96, 8).unwrap());
    sources.extend(fallback_sources().into_iter().map(|(_, source)| source));
    let mut productive = 0;
    let mut queries = 0;
    let mut saw_irregular = false;
    for source in sources {
        for source in [
            source.clone(),
            attributed(&source, false),
            attributed(&source, true),
        ] {
            for placement in [
                SimplifyPlacement::EdgeConstrained,
                SimplifyPlacement::Unconstrained,
            ] {
                let base = MeshSimplifyOptions {
                    placement,
                    ..MeshSimplifyOptions::triangle_ratio(0.75)
                };
                for options in [
                    base,
                    MeshSimplifyOptions {
                        maximum_quadric_error: Some(0.0),
                        ..base
                    },
                    MeshSimplifyOptions {
                        maximum_normal_deviation_radians: 0.0,
                        ..base
                    },
                    MeshSimplifyOptions {
                        minimum_triangle_area: 1.0e6,
                        ..base
                    },
                    MeshSimplifyOptions {
                        boundary: SimplifyBoundaryPolicy::Allow,
                        non_manifold: SimplifyNonManifoldPolicy::Allow,
                        orientation_conflicts: SimplifyOrientationConflictPolicy::Allow,
                        ..base
                    },
                    MeshSimplifyOptions {
                        non_manifold: SimplifyNonManifoldPolicy::Reject,
                        ..base
                    },
                    MeshSimplifyOptions {
                        orientation_conflicts: SimplifyOrientationConflictPolicy::Reject,
                        ..base
                    },
                ] {
                    let census = check(&source, options);
                    productive += usize::from(census.accepted_snapshots != 0);
                    queries += census.queries;
                    saw_irregular |= census.map_constructions != 0 && !census.admitted_closed;
                }
            }
        }
    }
    assert!(productive > 0 && queries > 0 && saw_irregular);
}

#[test]
#[ignore = "root-only untimed original live-map shadow/census on four frozen SFP1 inputs"]
fn frozen_face_map_shadow_census() {
    let root = std::env::var("PHOTONMESH_SIMPLIFICATION_FIXTURES").unwrap();
    for name in [
        "cube-grid-8",
        "sphere-deformed-24x12",
        "sheet-grid-8",
        "nonmanifold-grid-8",
    ] {
        let bytes = std::fs::read(std::path::Path::new(&root).join(format!("{name}.sfp"))).unwrap();
        assert!(bytes.len() >= 20);
        assert_eq!(&bytes[..4], b"SFP1");
        assert_eq!((bytes.len() - 4) % 4, 0);
        let words: Vec<_> = bytes[4..]
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let (nv, nf, target, policy) = (
            words[0] as usize,
            words[1] as usize,
            words[2] as usize,
            words[3],
        );
        assert!(nv <= 1_000_000 && nf <= 2_000_000 && target < nf && policy & !7 == 0);
        assert_eq!(bytes.len(), 20 + 12 * (nv + nf));
        let points = words[4..4 + nv * 3]
            .chunks_exact(3)
            .map(|p| {
                [
                    f32::from_bits(p[0]),
                    f32::from_bits(p[1]),
                    f32::from_bits(p[2]),
                ]
            })
            .collect();
        let faces = words[4 + nv * 3..]
            .chunks_exact(3)
            .map(|t| [t[0], t[1], t[2]])
            .collect();
        let source = Mesh::new(points, faces).unwrap();
        let options = MeshSimplifyOptions {
            boundary: if policy & 1 != 0 {
                SimplifyBoundaryPolicy::Allow
            } else {
                SimplifyBoundaryPolicy::Preserve
            },
            non_manifold: if policy & 2 != 0 {
                SimplifyNonManifoldPolicy::Allow
            } else {
                SimplifyNonManifoldPolicy::Preserve
            },
            orientation_conflicts: if policy & 4 != 0 {
                SimplifyOrientationConflictPolicy::Allow
            } else {
                SimplifyOrientationConflictPolicy::Preserve
            },
            ..MeshSimplifyOptions::triangle_count(target)
        };
        let census = check(&source, options);
        assert!(census.accepted_snapshots > 0, "{name}");
        assert!(census.queries > 0, "{name}");
        assert_eq!(
            census.erase_calls,
            census.insertion_calls + source.triangle_count()
                - simplify_mesh(&source, options)
                    .unwrap()
                    .report
                    .achieved_triangle_count
        );
        eprintln!("untimed live-map source operation census {name}: {census:?}");
    }
}
