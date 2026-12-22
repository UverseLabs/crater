use std::hint::black_box;
use std::time::{Duration, Instant};

use crater::distance_map::{
    DistanceMapDomain, DistanceMapError, DistanceMapLimits, DistanceMapPreparationLimits,
    DistanceMapProvenance, DistanceMapRequest, DistanceMapSign, DistanceSignReliability,
    PreparedDistanceMesh, distance_map,
};
use crater::{Error, Mesh, Vec3, primitives};
use glam::DVec3;

fn request(
    min: [f64; 3],
    max: [f64; 3],
    dimensions: [u32; 3],
    sign: DistanceMapSign,
) -> DistanceMapRequest {
    DistanceMapRequest {
        domain: DistanceMapDomain::Explicit { min, max },
        dimensions,
        sign,
        limits: DistanceMapLimits {
            max_samples: u32::MAX as u64,
            max_work: u64::MAX,
            max_workspace_bytes: 2 * 1024 * 1024 * 1024,
        },
        ..DistanceMapRequest::default()
    }
}

fn open_triangle() -> Mesh {
    Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .unwrap()
}

fn non_manifold_edge() -> Mesh {
    Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    )
    .unwrap()
}

fn cube_with_duplicate() -> Mesh {
    let cube = primitives::cube(2.0).unwrap();
    let vertices = cube.vertices().to_vec();
    let mut triangles = cube.triangles().to_vec();
    triangles.push(triangles[0]);
    Mesh::new(vertices, triangles).unwrap()
}

#[test]
fn thin_coplanar_facet_cannot_mask_a_nearer_offset_plane() {
    let height = 9.9e-6_f32;
    let width = 2.0_f32.powi(-26);
    let point = [1.00001, -f64::from(width) / 2.0, 0.0];
    let vertices = vec![
        [0.0, -1.0, height], [3.0, -1.0, height], [0.0, 2.0, height],
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, width, 0.0],
    ];
    for (triangles, winner) in [
        (vec![[0, 1, 2], [3, 4, 5]], 0),
        (vec![[3, 4, 5], [0, 1, 2]], 1),
    ] {
        let mesh = Mesh::new(vertices.clone(), triangles).unwrap();
        let mut req = request(point, point, [1; 3], DistanceMapSign::Unsigned);
        req.provenance = DistanceMapProvenance::ClosestTriangle;
        let map = distance_map(&mesh, req).unwrap();
        assert_eq!(map.values, [height]);
        assert_eq!(map.closest_triangle(0, 0, 0), Some(winner));
    }
}

#[test]
fn far_finite_sample_returns_finite_distance() {
    let mesh = Mesh::new(
        vec![[0.0; 3], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    ).unwrap();
    let far = 2.0_f64.powi(55);
    let point = [-far, far, 0.0];
    let map = distance_map(&mesh, request(point, point, [1; 3], DistanceMapSign::Unsigned)).unwrap();
    assert_eq!(map.values, [far.hypot(far - 1.0) as f32]);
}

#[test]
fn mixed_scale_face_contains_its_interior_in_every_corner_order() {
    let big = 2.0_f32.powi(60);
    let vertices = [[big, big, 0.0], [0.0; 3], [1.0, 0.0, 0.0]];
    let point = [0.5, 0.25, 0.0];
    for triangle in [[0, 1, 2], [1, 2, 0], [2, 0, 1]] {
        let mesh = Mesh::new(vertices.to_vec(), vec![triangle]).unwrap();
        let map = distance_map(&mesh, request(point, point, [1; 3], DistanceMapSign::Unsigned)).unwrap();
        assert_eq!(map.values, [0.0]);
    }
}

#[test]
fn mixed_scale_edge_preserves_the_endpoint_and_adjacent_interior() {
    let mesh = Mesh::new(
        vec![[2.0_f32.powi(60), 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    ).unwrap();
    for (point, distance) in [([0.0; 3], 1.0_f32), ([1.5, -0.1, 0.0], 0.1)] {
        let map = distance_map(&mesh, request(point, point, [1; 3], DistanceMapSign::Unsigned)).unwrap();
        assert_eq!(map.values, [distance]);
    }
}

#[test]
fn distinct_surface_distances_that_round_equal_keep_the_nearer_facet() {
    let mesh = Mesh::new(
        vec![
            [0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    ).unwrap();
    let point = [0.25, 0.25, 2.0_f64.powi(55)];
    let mut req = request(point, point, [1; 3], DistanceMapSign::Unsigned);
    req.provenance = DistanceMapProvenance::ClosestTriangle;
    assert_eq!(distance_map(&mesh, req).unwrap().closest_triangle(0, 0, 0), Some(1));
}

#[test]
fn grid_transform_is_x_major_and_covers_explicit_bounds() {
    let map = distance_map(
        &open_triangle(),
        request(
            [-2.0, -3.0, -4.0],
            [2.0, 3.0, 4.0],
            [3, 4, 5],
            DistanceMapSign::Unsigned,
        ),
    )
    .unwrap();

    assert_eq!(map.grid.origin, [-2.0, -3.0, -4.0]);
    assert_eq!(map.grid.step, [2.0, 2.0, 2.0]);
    assert_eq!(map.grid.linear_index(0, 0, 0), Some(0));
    assert_eq!(map.grid.linear_index(1, 0, 0), Some(1));
    assert_eq!(map.grid.linear_index(0, 1, 0), Some(3));
    assert_eq!(map.grid.linear_index(0, 0, 1), Some(12));
    assert_eq!(map.grid.linear_index(2, 3, 4), Some(59));
    assert_eq!(map.grid.coordinates(59), Some([2, 3, 4]));
    assert_eq!(map.grid.point(2, 3, 4), Some([2.0, 3.0, 4.0]));
    assert_eq!(map.grid.linear_index(3, 0, 0), None);
    assert_eq!(map.values.len(), 60);
}

#[test]
fn singleton_axes_sample_the_interval_center() {
    let map = distance_map(
        &open_triangle(),
        request(
            [-4.0, 0.25, -2.0],
            [8.0, 0.75, 2.0],
            [1, 1, 3],
            DistanceMapSign::Unsigned,
        ),
    )
    .unwrap();
    assert_eq!(map.grid.origin, [2.0, 0.5, -2.0]);
    assert_eq!(map.grid.step, [0.0, 0.0, 2.0]);
}

#[test]
fn closed_cube_sign_conventions_are_explicit() {
    let cube = primitives::cube(2.0).unwrap();
    for sign in [DistanceMapSign::EvenOdd, DistanceMapSign::NonZero] {
        let map = distance_map(
            &cube,
            request([-2.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3, 1, 1], sign),
        )
        .unwrap();
        assert!(map.values[0] > 0.0, "{sign:?}: {:?}", map.values);
        assert!(map.values[1] < 0.0, "{sign:?}: {:?}", map.values);
        assert!(map.values[2] > 0.0, "{sign:?}: {:?}", map.values);
        assert_eq!(
            map.report.source.sign_reliability,
            DistanceSignReliability::ClosedManifoldTopology
        );
        assert!(map.report.source.closed_manifold_sign);
    }

    let unsigned = distance_map(
        &cube,
        request(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1, 1, 1],
            DistanceMapSign::Unsigned,
        ),
    )
    .unwrap();
    assert_eq!(unsigned.values, [1.0]);
    assert_eq!(
        unsigned.report.source.sign_reliability,
        DistanceSignReliability::Unsigned
    );
    assert!(!unsigned.report.source.closed_manifold_sign);
}

#[test]
fn oriented_sheet_uses_source_winding_without_claiming_a_solid() {
    let map = distance_map(
        &open_triangle(),
        request(
            [0.2, 0.2, -1.0],
            [0.2, 0.2, 1.0],
            [1, 1, 3],
            DistanceMapSign::OrientedSheet,
        ),
    )
    .unwrap();
    assert!(map.values[0] < 0.0, "{:?}", map.values);
    assert_eq!(map.values[1], 0.0);
    assert!(map.values[2] > 0.0, "{:?}", map.values);
    assert_eq!(
        map.report.source.sign_reliability,
        DistanceSignReliability::LocalOrientedSheet
    );
    assert!(!map.report.source.closed_manifold_sign);
}

#[test]
fn topology_report_never_promotes_open_degenerate_or_non_manifold_sources() {
    let degenerate = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let fixtures = [
        (open_triangle(), DistanceSignReliability::OpenSurface),
        (degenerate, DistanceSignReliability::DegenerateSurface),
        (
            non_manifold_edge(),
            DistanceSignReliability::NonManifoldSurface,
        ),
    ];
    for (mesh, expected) in fixtures {
        let map = distance_map(
            &mesh,
            request(
                [0.125, 0.125, 0.125],
                [0.125, 0.125, 0.125],
                [1, 1, 1],
                DistanceMapSign::EvenOdd,
            ),
        )
        .unwrap();
        assert_eq!(map.report.source.topology, mesh.topology_report());
        assert_eq!(map.report.source.sign_reliability, expected);
        assert!(!map.report.source.closed_manifold_sign);
    }

    assert!(matches!(
        Mesh::new(Vec::new(), Vec::new()),
        Err(Error::EmptyVertices)
    ));
}

#[test]
fn extreme_collinear_closed_shell_never_receives_a_solid_sign_claim() {
    let maximum = f32::MAX;
    let shell = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [0.25 * maximum, 0.25 * maximum, 0.0],
            [0.5 * maximum, 0.5 * maximum, 0.0],
            [maximum, maximum, 0.0],
        ],
        vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
    )
    .unwrap();
    let map = distance_map(
        &shell,
        request(
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [1, 1, 1],
            DistanceMapSign::EvenOdd,
        ),
    )
    .unwrap();

    assert_eq!(map.report.source.topology.degenerate_triangles, 4);
    assert!(!map.report.source.topology.is_closed_manifold());
    assert_eq!(
        map.report.source.sign_reliability,
        DistanceSignReliability::DegenerateSurface
    );
    assert!(!map.report.source.closed_manifold_sign);
}

#[test]
fn duplicates_are_retained_and_lowest_source_triangle_wins_ties() {
    let duplicated = cube_with_duplicate();
    let mut req = request(
        [0.0, 0.0, -1.0],
        [0.0, 0.0, -1.0],
        [1, 1, 1],
        DistanceMapSign::EvenOdd,
    );
    req.provenance = DistanceMapProvenance::ClosestTriangle;
    let map = distance_map(&duplicated, req).unwrap();
    assert_eq!(map.report.source.topology, duplicated.topology_report());
    assert!(!map.report.source.topology.is_closed_manifold());
    assert_eq!(map.report.source.duplicate_same_winding_triangles, 1);
    assert_eq!(map.report.source.duplicate_reversed_winding_triangles, 0);
    assert_eq!(
        map.report.source.sign_reliability,
        DistanceSignReliability::DuplicateSurface
    );
    assert!(!map.report.source.closed_manifold_sign);
    assert_eq!(map.closest_triangles.as_ref().unwrap().len(), 1);

    let twice = Mesh::new(open_triangle().vertices().to_vec(), vec![[0, 1, 2]; 2]).unwrap();
    let mut req = request(
        [0.25, 0.25, 1.0],
        [0.25, 0.25, 1.0],
        [1, 1, 1],
        DistanceMapSign::Unsigned,
    );
    req.provenance = DistanceMapProvenance::ClosestTriangle;
    let tie = distance_map(&twice, req).unwrap();
    assert_eq!(tie.closest_triangles.unwrap(), [0]);
}

#[test]
fn non_zero_accumulates_same_winding_and_cancels_reversed_duplicates() {
    // A closed cube doubled with the same winding has winding number 2 at its
    // centre (NonZero: inside); doubled with reversed winding the two shells
    // cancel to winding 0 (outside). Signs come from the exact +X winding.
    let cube = primitives::cube(2.0).unwrap();
    let vertices = cube.vertices().to_vec();
    let base = cube.triangles().to_vec();
    let mut same_triangles = base.clone();
    same_triangles.extend(base.iter().copied());
    let mut reversed_triangles = base.clone();
    reversed_triangles.extend(base.iter().map(|&[a, b, c]| [a, c, b]));
    let same = Mesh::new(vertices.clone(), same_triangles).unwrap();
    let reversed = Mesh::new(vertices, reversed_triangles).unwrap();
    let req = request(
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [1, 1, 1],
        DistanceMapSign::NonZero,
    );
    let accumulated = distance_map(&same, req).unwrap();
    assert!(accumulated.values[0] < 0.0, "{:?}", accumulated.values);
    assert_eq!(
        accumulated.report.source.duplicate_same_winding_triangles,
        base.len()
    );
    assert!(!accumulated.report.source.closed_manifold_sign);

    let cancelled = distance_map(&reversed, req).unwrap();
    assert!(cancelled.values[0] > 0.0, "{:?}", cancelled.values);
    assert_eq!(
        cancelled.report.source.duplicate_reversed_winding_triangles,
        base.len()
    );
    // The exact duplicate report prevents a solid-sign claim either way.
    assert_eq!(
        cancelled.report.source.sign_reliability,
        DistanceSignReliability::DuplicateSurface
    );
    assert!(!cancelled.report.source.closed_manifold_sign);
}

#[test]
fn derived_bounds_are_exact_and_extreme_f32_collapse_is_reported() {
    let triangle = open_triangle();
    let derived = distance_map(
        &triangle,
        DistanceMapRequest {
            domain: DistanceMapDomain::MeshBounds { padding: 0.25 },
            dimensions: [3, 3, 3],
            limits: DistanceMapLimits {
                max_samples: 27,
                max_work: 1_000,
                max_workspace_bytes: 1_000,
            },
            ..DistanceMapRequest::default()
        },
    )
    .unwrap();
    assert_eq!(derived.report.bounds.min, [-0.25, -0.25, -0.25]);
    assert_eq!(derived.report.bounds.max, [1.25, 1.25, 0.25]);

    let base = 10_000_000_000.0_f64;
    let extreme = distance_map(
        &triangle,
        request(
            [base, 0.0, 0.0],
            [base + 100.0, 0.0, 0.0],
            [4, 1, 1],
            DistanceMapSign::Unsigned,
        ),
    )
    .unwrap();
    assert!(extreme.values.iter().all(|value| value.is_finite()));
    assert!(extreme.report.bounds.f32_collapsed_axes[0]);
    assert!(extreme.report.bounds.max_f32_coordinate_error > 0.0);

    let tiny = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0e-18, 0.0, 0.0], [0.0, 1.0e-18, 0.0]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let tiny_map = distance_map(
        &tiny,
        request(
            [2.5e-19, 2.5e-19, 1.0e-18],
            [2.5e-19, 2.5e-19, 1.0e-18],
            [1, 1, 1],
            DistanceMapSign::Unsigned,
        ),
    )
    .unwrap();
    assert!(tiny_map.values[0].is_finite());
    assert!((tiny_map.values[0] - 1.0e-18).abs() <= 1.0e-24);
}

#[test]
fn signed_zero_underflow_is_reported_as_f32_axis_collapse() {
    let mesh = Mesh::new(
        vec![[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let map = distance_map(
        &mesh,
        request(
            [-1.0e-50, 0.25, 1.0],
            [1.0e-50, 0.25, 1.0],
            [2, 1, 1],
            DistanceMapSign::Unsigned,
        ),
    )
    .unwrap();
    assert!(map.report.bounds.f32_collapsed_axes[0]);
    assert!(map.values.iter().all(|value| value.is_finite()));
}

#[test]
fn f64_closest_selection_survives_normalized_f32_facet_collapse() {
    let low = 1.0_f32;
    let high = f32::from_bits(low.to_bits() + 1);
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, low],
            [1.0, 0.0, low],
            [0.0, 1.0, low],
            [0.0, 0.0, high],
            [1.0, 0.0, high],
            [0.0, 1.0, high],
            // Source bounds intentionally include unreferenced vertices. This
            // large extent makes the adjacent z planes coincide after f32
            // normalization, while they remain distinct source facets.
            [f32::MAX, 0.0, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )
    .unwrap();
    let point = [0.25, 0.25, f64::from(high)];
    for sign in [
        DistanceMapSign::Unsigned,
        DistanceMapSign::EvenOdd,
        DistanceMapSign::NonZero,
        DistanceMapSign::OrientedSheet,
    ] {
        let mut req = request(point, point, [1, 1, 1], sign);
        req.provenance = DistanceMapProvenance::ClosestTriangle;
        let map = distance_map(&mesh, req).unwrap();
        assert_eq!(map.values, [0.0], "{sign:?}");
        assert_eq!(map.closest_triangles.as_deref(), Some([1].as_slice()));
        assert_eq!(map.report.bounds.f32_collapsed_axes, [false; 3]);
    }
}

#[test]
fn invalid_bounds_dimensions_and_count_overflow_fail_before_allocation() {
    let prepared = PreparedDistanceMesh::new(&open_triangle()).unwrap();
    let mut req = request([0.0; 3], [1.0; 3], [0, 1, 1], DistanceMapSign::Unsigned);
    assert!(matches!(
        prepared.distance_map(req),
        Err(DistanceMapError::InvalidDimensions { .. })
    ));

    req.dimensions = [1, 1, 1];
    req.domain = DistanceMapDomain::Explicit {
        min: [1.0, 0.0, 0.0],
        max: [0.0, 1.0, 1.0],
    };
    assert!(matches!(
        prepared.distance_map(req),
        Err(DistanceMapError::InvalidBounds { .. })
    ));
    req.domain = DistanceMapDomain::Explicit {
        min: [f64::NAN, 0.0, 0.0],
        max: [1.0; 3],
    };
    assert!(matches!(
        prepared.distance_map(req),
        Err(DistanceMapError::InvalidBounds { .. })
    ));
    req.domain = DistanceMapDomain::Explicit {
        min: [0.0; 3],
        max: [f64::MAX, 1.0, 1.0],
    };
    assert!(matches!(
        prepared.distance_map(req),
        Err(DistanceMapError::BoundsNotRepresentableAsF32)
    ));

    req.domain = DistanceMapDomain::Explicit {
        min: [0.0; 3],
        max: [1.0; 3],
    };
    req.dimensions = [u32::MAX; 3];
    req.limits.max_samples = u64::MAX;
    assert!(matches!(
        prepared.distance_map(req),
        Err(DistanceMapError::SampleCountOverflow)
    ));
    req.dimensions = [65_536, 65_536, 1];
    assert!(matches!(
        prepared.distance_map(req),
        Err(DistanceMapError::U32SampleLimit { .. })
    ));
}

#[test]
fn sample_work_and_workspace_limits_accept_the_exact_boundary() {
    let cube = primitives::cube(2.0).unwrap();
    let prepared = PreparedDistanceMesh::new(&cube).unwrap();
    let mut req = request([-1.0; 3], [1.0; 3], [2, 2, 2], DistanceMapSign::Unsigned);
    let exact_work = 8 * cube.triangle_count() as u64;
    req.limits = DistanceMapLimits {
        max_samples: 8,
        max_work: exact_work,
        max_workspace_bytes: 8 * size_of::<f32>() as u64,
    };
    let map = prepared.distance_map(req).unwrap();
    assert_eq!(map.report.sample_count, 8);
    assert_eq!(map.report.conservative_triangle_work, exact_work);
    assert_eq!(map.report.peak_workspace_bytes, 32);

    req.limits.max_samples = 7;
    assert!(matches!(
        prepared.distance_map(req),
        Err(DistanceMapError::SampleLimit {
            requested: 8,
            limit: 7
        })
    ));
    req.limits.max_samples = 8;
    req.limits.max_work = exact_work - 1;
    assert!(matches!(
        prepared.distance_map(req),
        Err(DistanceMapError::WorkLimit { .. })
    ));
    req.limits.max_work = exact_work;
    req.limits.max_workspace_bytes = 31;
    assert!(matches!(
        prepared.distance_map(req),
        Err(DistanceMapError::WorkspaceLimit {
            requested: 32,
            limit: 31
        })
    ));
}

#[test]
fn seeded_bvh_projection_respects_exact_work_boundary_for_every_sign_mode() {
    let triangle = open_triangle();
    let mesh = Mesh::new(triangle.vertices().to_vec(), vec![[0, 1, 2]; 24]).unwrap();
    let prepared = PreparedDistanceMesh::new(&mesh).unwrap();
    for sign in [
        DistanceMapSign::Unsigned,
        DistanceMapSign::OrientedSheet,
        DistanceMapSign::EvenOdd,
        DistanceMapSign::NonZero,
    ] {
        let passes = if matches!(sign, DistanceMapSign::EvenOdd | DistanceMapSign::NonZero) {
            2
        } else {
            1
        };
        let exact_work = mesh.triangle_count() as u64 * passes;
        let mut req = request([0.25, 0.25, 1.0], [0.25, 0.25, 1.0], [1, 1, 1], sign);
        req.limits.max_work = exact_work;
        let map = prepared.distance_map(req).unwrap();
        assert_eq!(map.report.conservative_triangle_work, exact_work);

        req.limits.max_work = exact_work - 1;
        assert!(matches!(
            prepared.distance_map(req),
            Err(DistanceMapError::WorkLimit { requested, limit })
                if requested == exact_work && limit == exact_work - 1
        ));
    }
}

#[test]
fn even_odd_workspace_includes_per_worker_heap_traversal_stack() {
    let cube = primitives::cube(2.0).unwrap();
    let prepared = PreparedDistanceMesh::new(&cube).unwrap();
    let mut req = request([0.0; 3], [0.0; 3], [1, 1, 1], DistanceMapSign::EvenOdd);
    let expected =
        size_of::<f32>() as u64 + (cube.triangle_count() as u64 + 2) * size_of::<u32>() as u64;
    req.limits.max_workspace_bytes = expected;
    let map = prepared.distance_map(req).unwrap();
    assert_eq!(map.report.peak_workspace_bytes, expected);

    req.limits.max_workspace_bytes = expected - 1;
    assert!(matches!(
        prepared.distance_map(req),
        Err(DistanceMapError::WorkspaceLimit { requested, limit })
            if requested == expected && limit == expected - 1
    ));
}

#[test]
fn preparation_limits_accept_the_reported_exact_workspace_boundary() {
    let mesh = primitives::cube(2.0).unwrap();
    let baseline = PreparedDistanceMesh::new(&mesh).unwrap();
    let exact = baseline.preparation_report().conservative_workspace_bound;
    let limits = DistanceMapPreparationLimits {
        max_source_vertices: mesh.vertex_count() as u64,
        max_source_triangles: mesh.triangle_count() as u64,
        max_workspace_bytes: exact,
    };
    PreparedDistanceMesh::new_with_limits(&mesh, limits).unwrap();

    assert!(matches!(
        PreparedDistanceMesh::new_with_limits(
            &mesh,
            DistanceMapPreparationLimits {
                max_workspace_bytes: exact - 1,
                ..limits
            }
        ),
        Err(DistanceMapError::PreparationWorkspaceLimit {
            requested,
            limit
        }) if requested == exact && limit == exact - 1
    ));
    assert!(matches!(
        PreparedDistanceMesh::new_with_limits(
            &mesh,
            DistanceMapPreparationLimits {
                max_source_triangles: mesh.triangle_count() as u64 - 1,
                ..limits
            }
        ),
        Err(DistanceMapError::PreparationTriangleLimit { .. })
    ));
}

#[test]
fn unsigned_small_grid_matches_a_brute_force_triangle_oracle() {
    let mesh = primitives::cube(2.0).unwrap();
    let req = request(
        [-1.5, -1.25, -1.75],
        [1.5, 1.25, 1.75],
        [7, 6, 5],
        DistanceMapSign::Unsigned,
    );
    let map = distance_map(&mesh, req).unwrap();
    for index in 0..map.grid.sample_count() {
        let [x, y, z] = map.grid.coordinates(index).unwrap();
        let point = map.grid.point(x, y, z).unwrap();
        let point = Vec3::new(point[0] as f32, point[1] as f32, point[2] as f32);
        let expected = mesh
            .triangles()
            .iter()
            .map(|&triangle| brute_triangle_distance(point, &mesh, triangle))
            .fold(f32::INFINITY, f32::min);
        assert!(
            (map.values[index as usize] - expected).abs() <= 2.0e-6,
            "index={index}, actual={}, expected={expected}",
            map.values[index as usize]
        );
    }
}

#[test]
fn prepared_f64_bvh_exactly_matches_randomized_brute_force() {
    let mut state = 0x7a6d_5b4c_3210_fedc_u64;
    let mut vertices = Vec::with_capacity(64 * 3);
    let mut triangles = Vec::with_capacity(64);
    for triangle in 0..64_u32 {
        let a = std::array::from_fn(|_| deterministic_coordinate(&mut state));
        let x_extent = 0.125 + deterministic_coordinate(&mut state).abs() * 0.2;
        let y_extent = 0.125 + deterministic_coordinate(&mut state).abs() * 0.2;
        let skew = deterministic_coordinate(&mut state) * 0.025;
        let b = [a[0] + x_extent, a[1] + skew, a[2] - skew];
        let c = [a[0] - skew, a[1] + y_extent, a[2] + skew];
        let base = triangle * 3;
        vertices.extend([a, b, c]);
        triangles.push([base, base + 1, base + 2]);
    }
    let mesh = Mesh::new(vertices, triangles).unwrap();
    let mut req = request(
        [-12.0, -11.0, -10.0],
        [12.0, 11.0, 10.0],
        [11, 9, 7],
        DistanceMapSign::Unsigned,
    );
    req.provenance = DistanceMapProvenance::ClosestTriangle;
    let map = distance_map(&mesh, req).unwrap();
    for index in 0..map.grid.sample_count() {
        let [x, y, z] = map.grid.coordinates(index).unwrap();
        let point = map.grid.point(x, y, z).unwrap();
        let mut expected_distance = f64::INFINITY;
        let mut expected_triangle = u32::MAX;
        for triangle in 0..mesh.triangle_count() as u32 {
            let distance = brute_triangle_distance_f64(point, &mesh, triangle);
            if distance < expected_distance
                || (distance == expected_distance && triangle < expected_triangle)
            {
                expected_distance = distance;
                expected_triangle = triangle;
            }
        }
        assert_eq!(
            map.values[index as usize].to_bits(),
            (expected_distance as f32).to_bits(),
            "value mismatch at {index}"
        );
        assert_eq!(
            map.closest_triangles.as_ref().unwrap()[index as usize],
            expected_triangle,
            "provenance mismatch at {index}"
        );
    }
}

#[test]
fn prepared_f64_bvh_remains_finite_beyond_f32_squared_distance_range() {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1_000.0, 0.0, 0.0],
            [1_001.0, 0.0, 0.0],
            [1_000.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )
    .unwrap();
    let point = [1.0e22, 0.25, 0.5];
    let mut req = request(point, point, [1, 1, 1], DistanceMapSign::Unsigned);
    req.provenance = DistanceMapProvenance::ClosestTriangle;
    let map = distance_map(&mesh, req).unwrap();
    let expected = (0..mesh.triangle_count() as u32)
        .map(|triangle| brute_triangle_distance_f64(point, &mesh, triangle))
        .fold(f64::INFINITY, f64::min) as f32;
    assert!(map.values[0].is_finite());
    assert_eq!(map.values[0].to_bits(), expected.to_bits());
    // Both distances round to the same f64. Triangle 1 is a translation
    // of triangle 0 toward the query along +X, so its exact distance is
    // strictly smaller for every pair of corresponding surface points.
    assert_eq!(map.closest_triangles.as_deref(), Some([1].as_slice()));
}

#[test]
fn preparation_report_charges_the_f64_source_acceleration() {
    let mesh = open_triangle();
    let prepared = PreparedDistanceMesh::new(&mesh).unwrap();
    let report = prepared.preparation_report();
    // One f64 triangle stores four [f64; 3] vectors, plus a u32 order entry
    // and at least one 64-byte node. The normalized sign-query BVH is extra.
    let source_tree_minimum = 4 * 3 * size_of::<f64>() + size_of::<u32>() + 64;
    assert!(report.acceleration_bytes >= source_tree_minimum as u64);
    assert!(report.conservative_workspace_bound >= report.acceleration_bytes);
}

#[test]
fn preparation_limit_covers_balanced_tree_leaf_rounding() {
    let triangle = open_triangle();
    let mesh = Mesh::new(triangle.vertices().to_vec(), vec![[0, 1, 2]; 24]).unwrap();
    let baseline = PreparedDistanceMesh::new(&mesh).unwrap();
    let exact = baseline.preparation_report().conservative_workspace_bound;
    let limits = DistanceMapPreparationLimits {
        max_source_vertices: mesh.vertex_count() as u64,
        max_source_triangles: mesh.triangle_count() as u64,
        max_workspace_bytes: exact,
    };
    let bounded = PreparedDistanceMesh::new_with_limits(&mesh, limits).unwrap();
    assert!(bounded.preparation_report().acceleration_bytes <= exact);
    let mut req = request(
        [0.25, 0.25, 1.0],
        [0.25, 0.25, 1.0],
        [1, 1, 1],
        DistanceMapSign::Unsigned,
    );
    req.provenance = DistanceMapProvenance::ClosestTriangle;
    assert_eq!(
        bounded.distance_map(req).unwrap().closest_triangles,
        Some(vec![0])
    );
    assert!(matches!(
        PreparedDistanceMesh::new_with_limits(
            &mesh,
            DistanceMapPreparationLimits {
                max_workspace_bytes: exact - 1,
                ..limits
            }
        ),
        Err(DistanceMapError::PreparationWorkspaceLimit { requested, limit })
            if requested == exact && limit == exact - 1
    ));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn native_thread_widths_are_bit_identical() {
    let mesh = primitives::cube(2.0).unwrap();
    let prepared = PreparedDistanceMesh::new(&mesh).unwrap();
    let mut req = request([-1.5; 3], [1.5; 3], [17, 13, 11], DistanceMapSign::NonZero);
    req.provenance = DistanceMapProvenance::ClosestTriangle;
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| prepared.distance_map(req).unwrap());
    let four = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| prepared.distance_map(req).unwrap());
    assert_eq!(one.grid, four.grid);
    assert_eq!(one.values, four.values);
    assert_eq!(one.closest_triangles, four.closest_triangles);
    assert!(!one.report.parallel);
    assert!(four.report.parallel);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn expensive_medium_grid_parallelizes_without_changing_values() {
    let mesh = primitives::uv_sphere(1.0, 24, 12).unwrap();
    let prepared = PreparedDistanceMesh::new(&mesh).unwrap();
    let mut req = request([-1.5; 3], [1.5; 3], [9, 9, 9], DistanceMapSign::Unsigned);
    req.provenance = DistanceMapProvenance::ClosestTriangle;
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| prepared.distance_map(req).unwrap());
    let four = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| prepared.distance_map(req).unwrap());
    assert!(!one.report.parallel);
    assert!(four.report.parallel);
    assert_eq!(one.values, four.values);
    assert_eq!(one.closest_triangles, four.closest_triangles);

    let cheap = PreparedDistanceMesh::new(&primitives::cube(2.0).unwrap()).unwrap();
    let cheap_report = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| cheap.distance_map(req).unwrap().report);
    assert!(!cheap_report.parallel);
}

#[test]
fn prepared_and_cold_are_exactly_equal() {
    let mesh = primitives::cube(2.0).unwrap();
    let prepared = PreparedDistanceMesh::new(&mesh).unwrap();
    let mut req = request([-1.5; 3], [1.5; 3], [9, 8, 7], DistanceMapSign::EvenOdd);
    req.provenance = DistanceMapProvenance::ClosestTriangle;
    assert_eq!(
        prepared.distance_map(req).unwrap(),
        distance_map(&mesh, req).unwrap()
    );
}

#[test]
#[ignore = "distribution benchmark; run explicitly in a quiet release-test environment"]
fn prepared_and_cold_order_balanced_eleven_sample_distribution() {
    let mesh = primitives::uv_sphere(1.0, 32, 16).unwrap();
    let prepared = PreparedDistanceMesh::new(&mesh).unwrap();
    let mut req = request([-1.25; 3], [1.25; 3], [9, 9, 9], DistanceMapSign::EvenOdd);
    req.provenance = DistanceMapProvenance::ClosestTriangle;
    let expected = prepared.distance_map(req).unwrap();
    let mut prepared_times = Vec::with_capacity(11);
    let mut cold_times = Vec::with_capacity(11);
    for run in 0..11 {
        if run % 2 == 0 {
            measure_prepared(&prepared, req, &expected, run, &mut prepared_times);
            measure_cold(&mesh, req, &expected, run, &mut cold_times);
        } else {
            measure_cold(&mesh, req, &expected, run, &mut cold_times);
            measure_prepared(&prepared, req, &expected, run, &mut prepared_times);
        }
    }
    let warm_stats = timing_stats(&prepared_times);
    let cold_stats = timing_stats(&cold_times);
    eprintln!(
        "distance-map A/B n=11 prepared median/p95/p99/MAD={warm_stats:?}; cold={cold_stats:?}"
    );
    assert!(warm_stats.iter().all(|sample| *sample > Duration::ZERO));
    assert!(cold_stats.iter().all(|sample| *sample > Duration::ZERO));
    assert!(
        warm_stats[0] < cold_stats[0],
        "prepared median {:?} did not beat cold median {:?}",
        warm_stats[0],
        cold_stats[0]
    );
}

fn measure_prepared(
    prepared: &PreparedDistanceMesh,
    request: DistanceMapRequest,
    expected: &crater::distance_map::DistanceMap,
    run: usize,
    samples: &mut Vec<Duration>,
) {
    let started = Instant::now();
    let result = prepared.distance_map(black_box(request)).unwrap();
    samples.push(started.elapsed());
    assert_eq!(&result, expected, "prepared run {run}");
}

fn measure_cold(
    mesh: &Mesh,
    request: DistanceMapRequest,
    expected: &crater::distance_map::DistanceMap,
    run: usize,
    samples: &mut Vec<Duration>,
) {
    let started = Instant::now();
    let result = distance_map(black_box(mesh), black_box(request)).unwrap();
    samples.push(started.elapsed());
    assert_eq!(&result, expected, "cold run {run}");
}

fn timing_stats(samples: &[Duration]) -> [Duration; 4] {
    assert_eq!(samples.len(), 11);
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let median = sorted[5];
    let p95 = sorted[10];
    let p99 = sorted[10];
    let mut deviations = samples
        .iter()
        .map(|&sample| sample.abs_diff(median))
        .collect::<Vec<_>>();
    deviations.sort_unstable();
    [median, p95, p99, deviations[5]]
}

fn brute_triangle_distance(point: Vec3, mesh: &Mesh, triangle: [u32; 3]) -> f32 {
    let [a, b, c] = triangle.map(|vertex| mesh.vertex(vertex));
    let ab = b - a;
    let ac = c - a;
    let ap = point - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return point.distance(a);
    }
    let bp = point - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return point.distance(b);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return point.distance(a + ab * (d1 / (d1 - d3)));
    }
    let cp = point - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return point.distance(c);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return point.distance(a + ac * (d2 / (d2 - d6)));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        return point.distance(b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6))));
    }
    let denominator = (va + vb + vc).recip();
    let closest = a + ab * (vb * denominator) + ac * (vc * denominator);
    point.distance(closest)
}

fn deterministic_coordinate(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let unit = ((*state >> 40) as u32) as f32 / ((1_u32 << 24) - 1) as f32;
    unit * 16.0 - 8.0
}

fn brute_triangle_distance_f64(point: [f64; 3], mesh: &Mesh, triangle: u32) -> f64 {
    let [a, b, c] = mesh
        .triangle_vertices(triangle)
        .map(|vertex| vertex.as_dvec3());
    let point = DVec3::from_array(point);
    let normal = (b - a).cross(c - a);
    let plane_numerator = normal.dot(point - a);
    let normal_squared = normal.length_squared();
    if normal_squared > 0.0 {
        let projection = point - normal * (plane_numerator / normal_squared);
        if brute_projected_point_in_triangle(projection, a, b, c) {
            return plane_numerator.abs() / normal_squared.sqrt();
        }
    }
    point.distance(brute_closest_point_on_triangle_f64(point, a, b, c))
}

fn brute_projected_point_in_triangle(point: DVec3, a: DVec3, b: DVec3, c: DVec3) -> bool {
    let v0 = b - a;
    let v1 = c - a;
    let v2 = point - a;
    let d00 = v0.dot(v0);
    let d01 = v0.dot(v1);
    let d11 = v1.dot(v1);
    let d20 = v2.dot(v0);
    let d21 = v2.dot(v1);
    let denominator = d00 * d11 - d01 * d01;
    if denominator <= 0.0 || !denominator.is_finite() {
        return false;
    }
    let v = (d11 * d20 - d01 * d21) / denominator;
    let w = (d00 * d21 - d01 * d20) / denominator;
    v >= 0.0 && w >= 0.0 && v + w <= 1.0
}

fn brute_closest_point_on_triangle_f64(point: DVec3, a: DVec3, b: DVec3, c: DVec3) -> DVec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = point - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = point - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = point - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 >= d3 && d5 >= d6 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let denominator = va + vb + vc;
    if denominator == 0.0 || !denominator.is_finite() {
        return [a, b, c]
            .into_iter()
            .min_by(|left, right| {
                point
                    .distance_squared(*left)
                    .total_cmp(&point.distance_squared(*right))
            })
            .unwrap_or(a);
    }
    let inverse = denominator.recip();
    a + ab * (vb * inverse) + ac * (vc * inverse)
}
