// Include as child of existing exact_moments_trial::rich_contract_tests.
// Existing independent quality helpers and historical tests stay UNCHANGED.
use super::super::super::centered_rich_trial::{Route, build, build_with_route};
use super::*;

fn centered_box_points(x: f32, y: f32, z: f32) -> Vec<[f32; 3]> {
    let mut points = Vec::new();
    for sx in [-1.0, 1.0] {
        for sy in [-1.0, 1.0] {
            for sz in [-1.0, 1.0] {
                points.push([sx * x, sy * y, sz * z]);
            }
        }
    }
    points
}

fn centered_check_variants(points: &[[f32; 3]]) {
    let (expected, route) = build_with_route(points).unwrap();
    assert_eq!(route, Route::CenteredExactSolid);
    for input in variants(points) {
        let before = point_bits(&input);
        let (actual, route) = build_with_route(&input).unwrap();
        assert_eq!(route, Route::CenteredExactSolid);
        check_solid_rich(&input, &actual);
        check_pca_residual(&input, &actual);
        assert_eq!(geometry_bits(&actual), geometry_bits(&expected));
        assert_eq!(
            report_bits(&actual, true),
            report_bits(&build(&input).unwrap(), true)
        );
        assert_eq!(point_bits(&input), before);
        // Literal unchanged public and prepared bodies remain historical and
        // agree with EACH OTHER; admitted candidate bits need not match them.
        let historical = oriented_bounds(&input, BoundsMethod::PrincipalAxes).unwrap();
        let prepared = PreparedOrientedBounds::from_points(&input)
            .unwrap()
            .bounds(BoundsMethod::PrincipalAxes)
            .unwrap();
        assert_eq!(report_bits(&historical, true), report_bits(&prepared, true));
    }
}

#[test]
fn centered_full_rich_extremes_ties_thin_rank_and_zero_interiors() {
    for (x, y, z) in [
        (4.0, 2.0, 1.0),
        (2.0, 2.0, 2.0),
        (2.0, 2.0, 1.0),
        (1.0, 0.5, 1.0e-20),
        (1.0e30, 5.0e29, 2.5e29),
        (1.0e-30, 5.0e-31, 2.5e-31),
        (f32::from_bits(8), f32::from_bits(4), f32::from_bits(2)),
        (f32::MAX * 0.5, f32::MAX * 0.25, f32::MAX * 0.125),
    ] {
        centered_check_variants(&centered_box_points(x, y, z));
    }
    let mut points = centered_box_points(4.0, 2.0, 1.0);
    // Zero coordinate INTERIORS are permitted, not silently canonicalized.
    points.extend([[0.0, -0.0, 0.0], [-0.0, 0.0, -0.0], [1.0, 0.0, -0.0]]);
    centered_check_variants(&points);
    let mut near_tied = centered_box_points(2.0, 2.0, 2.0);
    near_tied.push([2.0_f32.powi(-20), 2.0_f32.powi(-21), 2.0_f32.powi(-22)]);
    centered_check_variants(&near_tied);
    // Exact Solid, but rounded covariance can lose both thin directions.
    // Zero support ties/cancellation are NOT granted a relaxed bit check.
    let tiny = f32::from_bits(1);
    let collapsed = vec![
        [-1.0; 3],
        [1.0; 3],
        [0.0, tiny, 0.0],
        [0.0, 0.0, tiny],
        [0.0, -0.0, 0.0],
        [-0.0, 0.0, -0.0],
    ];
    centered_check_variants(&collapsed);
    // Widest finite exponent separation, including signed-zero interiors.
    let wide_thin = vec![
        [-f32::MAX, -tiny, -tiny],
        [f32::MAX, tiny, tiny],
        [0.0, tiny, -tiny],
        [-0.0, -tiny, tiny],
        [0.0, tiny, tiny],
        [0.0, -0.0, 0.0],
    ];
    centered_check_variants(&wide_thin);
}

#[test]
fn centered_multiplicity_and_lowest_current_source_witnesses() {
    let points = centered_box_points(4.0, 2.0, 1.0);
    let original = build(&points).unwrap();
    let mut repeated = points.clone();
    repeated.extend_from_slice(&points);
    centered_check_variants(&repeated);
    assert_eq!(
        geometry_bits(&original),
        geometry_bits(&build(&repeated).unwrap())
    );
    // A single-point repetition is NOT deduplication: it changes centered
    // covariance and is checked against the independent weighted oracle.
    let mut weighted = points;
    weighted.extend([[4.0, 2.0, 1.0]; 5]);
    centered_check_variants(&weighted);
    assert_ne!(
        geometry_bits(&original),
        geometry_bits(&build(&weighted).unwrap())
    );
}

#[test]
fn centered_historical_fallback_all_fields_and_first_error() {
    let mut cases = vec![
        vec![],
        vec![[0.0, -0.0, 0.0]],
        vec![[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]],
        vec![[-2.0, -4.0, -6.0], [0.0; 3], [3.0, 6.0, 9.0]],
        vec![
            [1.0, 2.0, 3.0],
            [-1.0, 2.0, 1.0],
            [1.0, -2.0, -1.0],
            [-1.0, -2.0, -3.0],
        ],
    ];
    // Exact Solid with zero coordinate extrema: fixed metadata fallback.
    cases.push(vec![
        [0.0; 3],
        [2.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 2.0],
    ]);
    for points in cases {
        for input in variants(&points) {
            let before = point_bits(&input);
            let (actual, route) = build_with_route(&input).unwrap();
            assert_ne!(route, Route::CenteredExactSolid);
            let historical = oriented_bounds(&input, BoundsMethod::PrincipalAxes).unwrap();
            assert_eq!(report_bits(&actual, true), report_bits(&historical, true));
            assert_eq!(point_bits(&input), before);
        }
    }
    for invalid in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        let points = [[1.0; 3], [invalid, 2.0, 3.0], [f32::NAN; 3]];
        assert!(matches!(
            build(&points),
            Err(OrientedBoundsError::NonFinitePoint { index: 1 })
        ));
        assert!(matches!(
            oriented_bounds(&points, BoundsMethod::PrincipalAxes),
            Err(OrientedBoundsError::NonFinitePoint { index: 1 })
        ));
    }
}

#[test]
fn centered_frozen_full_point_clouds_source_reverse_permuted() {
    let cases: [(&[u8], usize); 2] = [
        (
            include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../benchmarks/fixtures/oriented-bounds/cloud-256.obp"
            )),
            256,
        ),
        (
            include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../benchmarks/fixtures/oriented-bounds/cloud-4k.obp"
            )),
            4096,
        ),
    ];
    for (bytes, count) in cases {
        assert_eq!(&bytes[..4], b"OBP1");
        assert_eq!(
            u64::from_le_bytes(bytes[4..12].try_into().unwrap()),
            count as u64
        );
        assert_eq!(bytes.len(), 12 + 12 * count);
        let points: Vec<[f32; 3]> = bytes[12..]
            .chunks_exact(12)
            .map(|p| {
                std::array::from_fn(|a| f32::from_le_bytes(p[4 * a..4 * a + 4].try_into().unwrap()))
            })
            .collect();
        centered_check_variants(&points);
        // Every original point, including points unreferenced by any mesh, is
        // included. Add a strictly farther point and validate its rich witness.
        let mut extra = points;
        extra.push([1.0e4, -2.0e4, 3.0e4]);
        centered_check_variants(&extra);
    }
}
