use super::*;

#[test]
#[ignore = "root-only untimed full-rich candidate export for independent JavaScript geometric oracle"]
fn export_centered_rich_frozen_geometry() {
    let fixtures: [(&str, &[u8]); 2] = [
        (
            "cloud-256",
            include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../benchmarks/fixtures/oriented-bounds/cloud-256.obp"
            )),
        ),
        (
            "cloud-4k",
            include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../benchmarks/fixtures/oriented-bounds/cloud-4k.obp"
            )),
        ),
    ];
    for (name, bytes) in fixtures {
        assert_eq!(&bytes[..4], b"OBP1");
        let count = u64::from_le_bytes(bytes[4..12].try_into().unwrap()) as usize;
        assert_eq!(bytes.len(), 12 + 12 * count);
        let points: Vec<[f32; 3]> = bytes[12..]
            .chunks_exact(12)
            .map(|point| {
                std::array::from_fn(|axis| {
                    f32::from_le_bytes(point[4 * axis..4 * axis + 4].try_into().unwrap())
                })
            })
            .collect();
        let (bounds, route) = build_with_route(&points).unwrap();
        assert_eq!(route, Route::CenteredExactSolid);
        let values: Vec<String> = bounds
            .center
            .into_iter()
            .chain(bounds.axes.into_iter().flatten())
            .chain(bounds.half_extents)
            .map(|value| format!("\"{:016x}\"", value.to_bits()))
            .collect();
        eprintln!(
            "CENTERED_PCA {{\"fixture\":\"{name}\",\"values\":[{}]}}",
            values.join(",")
        );
    }
}

fn cuboid(scale: f32) -> Vec<[f32; 3]> {
    let mut points = Vec::new();
    for x in [-3.0, 3.0] {
        for y in [-2.0, 2.0] {
            for z in [-1.0, 1.0] {
                points.push([(x + 0.25) * scale, (y + 0.5) * scale, (z + 0.125) * scale]);
            }
        }
    }
    points
}

fn geometry_bits(bounds: &OrientedBox) -> Vec<u64> {
    bounds
        .center
        .into_iter()
        .chain(bounds.axes.into_iter().flatten())
        .chain(bounds.half_extents)
        .chain([
            bounds.volume,
            bounds.surface_area,
            bounds.footprint_area,
            bounds.length,
        ])
        .map(f64::to_bits)
        .collect()
}

#[test]
fn full_rich_cuboid_preserves_analytic_metrics_and_source_witnesses() {
    let points = cuboid(1.0);
    let (bounds, route) = build_with_route(&points).unwrap();
    assert_eq!(route, Route::CenteredExactSolid);
    assert_eq!(bounds.dimension, BoundsDimension::Solid);
    assert!(bounds.planar_bounds.is_none());
    assert_eq!(bounds.center, [0.25, 0.5, 0.125]);
    assert_eq!(bounds.half_extents, [3.0, 2.0, 1.0]);
    assert_eq!(bounds.volume, 48.0);
    assert_eq!(bounds.surface_area, 88.0);
    assert_eq!(bounds.footprint_area, 24.0);
    assert_eq!(bounds.length, 6.0);
    for (slot, witness) in bounds.support_witnesses.into_iter().enumerate() {
        let witness = witness.unwrap();
        assert_eq!(witness.position, points[witness.source_point]);
        assert_eq!(
            witness.projection.to_bits(),
            dot(witness.position.map(f64::from), bounds.axes[slot / 2]).to_bits()
        );
    }
}

#[test]
fn full_rich_admitted_geometry_is_permutation_stable_at_extreme_f32_scales() {
    for scale in [f32::from_bits(1), 1e-30, 1.0, 1e30] {
        let points = cuboid(scale);
        let expected = build(&points).unwrap();
        assert_eq!(expected.dimension, BoundsDimension::Solid);
        assert!(
            geometry_bits(&expected)
                .iter()
                .all(|&bits| f64::from_bits(bits).is_finite())
        );
        for shift in 0..points.len() {
            let mut permuted = points.clone();
            permuted.rotate_left(shift);
            assert_eq!(
                geometry_bits(&build(&permuted).unwrap()),
                geometry_bits(&expected)
            );
            permuted.reverse();
            assert_eq!(
                geometry_bits(&build(&permuted).unwrap()),
                geometry_bits(&expected)
            );
        }
    }
}

#[test]
fn lower_rank_and_zero_extrema_retain_original_full_output() {
    for points in [
        vec![],
        vec![[1.0, 2.0, 3.0]],
        vec![[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]],
        vec![[1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [1.0, 2.0, 1.0]],
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
    ] {
        let candidate = build(&points).unwrap();
        let original = oriented_bounds(&points, BoundsMethod::PrincipalAxes).unwrap();
        assert_eq!(candidate, original);
        assert_eq!(geometry_bits(&candidate), geometry_bits(&original));
    }
}
