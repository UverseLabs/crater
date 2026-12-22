// Complete-rich-result regressions for the private exact-moment trial.
// No production wiring, timers, or weakened historical regressions.
#[cfg(test)]
mod rich_contract_tests {
    #[cfg(not(target_arch = "wasm32"))]
    mod centered_rich_tests {
        include!("oriented_bounds_centered_rich_tests.rs");
        include!("oriented_bounds_centered_rich_runtime_screen.rs");
    }
    use super::super::{
        BoundsDimension, BoundsMethod, FrameProvenance, Mesh, OrientedBoundsError, OrientedBox,
        PreparedOrientedBounds, SupportWitness, affine_analysis, oriented_bounds, validate_points,
    };
    use super::*;

    fn point_bits(points: &[[f32; 3]]) -> Vec<[u32; 3]> {
        points.iter().map(|p| p.map(f32::to_bits)).collect()
    }

    fn floats(values: &[f64], output: &mut Vec<u64>) {
        output.extend(values.iter().map(|v| v.to_bits()));
    }

    // Includes every public numeric field, nested planar fields and witnesses.
    pub(super) fn report_bits(b: &OrientedBox, include_ids: bool) -> Vec<u64> {
        let mut out = geometry_bits(b);
        fn witnesses(ws: &[Option<SupportWitness>], ids: bool, out: &mut Vec<u64>) {
            for w in ws {
                out.push(u64::from(w.is_some()));
                if let Some(w) = w {
                    if ids {
                        out.push(w.source_point as u64);
                    }
                    out.extend(w.position.map(|v| u64::from(v.to_bits())));
                    out.push(w.projection.to_bits());
                }
            }
        }
        witnesses(&b.support_witnesses, include_ids, &mut out);
        if let Some(p) = &b.planar_bounds {
            witnesses(&p.support_witnesses, include_ids, &mut out);
        }
        out
    }

    pub(super) fn geometry_bits(b: &OrientedBox) -> Vec<u64> {
        let mut out = Vec::new();
        floats(&b.center, &mut out);
        for axis in b.axes {
            floats(&axis, &mut out);
        }
        floats(&b.half_extents, &mut out);
        floats(
            &[b.volume, b.surface_area, b.footprint_area, b.length],
            &mut out,
        );
        out.push(match b.dimension {
            BoundsDimension::Empty => 0,
            BoundsDimension::Point => 1,
            BoundsDimension::Segment => 2,
            BoundsDimension::Planar => 3,
            BoundsDimension::Solid => 4,
        });
        match b.provenance {
            FrameProvenance::WorldAxes => out.push(0),
            FrameProvenance::PrincipalAxes => out.push(1),
            FrameProvenance::HullFacetEdge {
                facet,
                edge_source_points,
            } => {
                out.extend([
                    2,
                    u64::from(facet),
                    edge_source_points[0] as u64,
                    edge_source_points[1] as u64,
                ]);
            }
        }
        out.push(u64::from(b.planar_bounds.is_some()));
        if let Some(p) = &b.planar_bounds {
            floats(&p.center, &mut out);
            for axis in p.axes {
                floats(&axis, &mut out);
            }
            floats(&p.half_extents, &mut out);
            out.push(p.area.to_bits());
        }
        out
    }

    // Independent scalar oracle; deliberately never calls production dot/sub.
    fn scalar_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
        (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
    }
    fn difference(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }
    fn near(a: f64, b: f64, tolerance: f64) {
        assert!(a.is_finite() && b.is_finite());
        assert!(
            (a - b).abs() <= tolerance,
            "{a:?} != {b:?}; tol={tolerance:?}"
        );
    }

    fn canonical_anchor(points: &[[f32; 3]]) -> [f64; 3] {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in points {
            for a in 0..3 {
                let v = if p[a] == 0.0 { 0.0 } else { f64::from(p[a]) };
                if v < lo[a] {
                    lo[a] = v;
                }
                if v > hi[a] {
                    hi[a] = v;
                }
            }
        }
        std::array::from_fn(|a| lo[a] * 0.5 + hi[a] * 0.5)
    }

    pub(super) fn check_solid_rich(points: &[[f32; 3]], b: &OrientedBox) {
        assert_eq!(b.provenance, FrameProvenance::PrincipalAxes);
        check_solid_geometry(points, b);
    }

    pub(super) fn check_solid_geometry(points: &[[f32; 3]], b: &OrientedBox) {
        assert_eq!(b.dimension, BoundsDimension::Solid);
        assert!(b.planar_bounds.is_none());
        let anchor = canonical_anchor(points);
        let scale = points
            .iter()
            .flat_map(|p| (0..3).map(move |a| (f64::from(p[a]) - anchor[a]).abs()))
            .fold(0.0_f64, f64::max);
        let tolerance = scale.max(f64::MIN_POSITIVE) * 1.0e-8;
        for a in 0..3 {
            for other in 0..3 {
                near(
                    scalar_dot(b.axes[a], b.axes[other]),
                    if a == other { 1.0 } else { 0.0 },
                    1.0e-9,
                );
            }
            let first = scalar_dot(difference(points[0].map(f64::from), anchor), b.axes[a]);
            let mut lo = (first, 0usize);
            let mut hi = lo;
            for (index, point) in points.iter().enumerate().skip(1) {
                let v = scalar_dot(difference(point.map(f64::from), anchor), b.axes[a]);
                // Source order means strict comparisons retain lowest tie IDs.
                if v < lo.0 {
                    lo = (v, index);
                }
                if v > hi.0 {
                    hi = (v, index);
                }
            }
            for (slot, expected) in [(2 * a, lo), (2 * a + 1, hi)] {
                let w = b.support_witnesses[slot].expect("solid witness missing");
                assert_eq!(w.source_point, expected.1);
                assert_eq!(
                    w.position.map(f32::to_bits),
                    points[expected.1].map(f32::to_bits)
                );
                assert_eq!(
                    w.projection.to_bits(),
                    scalar_dot(points[expected.1].map(f64::from), b.axes[a]).to_bits()
                );
            }
            near(b.half_extents[a], (hi.0 - lo.0) * 0.5, tolerance);
            let center_projection = scalar_dot(difference(b.center, anchor), b.axes[a]);
            near(center_projection, lo.0 * 0.5 + hi.0 * 0.5, tolerance);
            for p in points {
                assert!(
                    scalar_dot(difference(p.map(f64::from), b.center), b.axes[a]).abs()
                        <= b.half_extents[a] + tolerance
                );
            }
        }
        let handedness = b.axes[0][0] * (b.axes[1][1] * b.axes[2][2] - b.axes[1][2] * b.axes[2][1])
            - b.axes[0][1] * (b.axes[1][0] * b.axes[2][2] - b.axes[1][2] * b.axes[2][0])
            + b.axes[0][2] * (b.axes[1][0] * b.axes[2][1] - b.axes[1][1] * b.axes[2][0]);
        near(handedness, 1.0, 1.0e-9);
        let ext = b.half_extents.map(|v| v * 2.0);
        let areas = [ext[0] * ext[1], ext[1] * ext[2], ext[2] * ext[0]];
        assert_eq!(b.volume.to_bits(), (ext[0] * ext[1] * ext[2]).to_bits());
        assert_eq!(
            b.surface_area.to_bits(),
            (2.0 * (areas[0] + areas[1] + areas[2])).to_bits()
        );
        assert_eq!(
            b.footprint_area.to_bits(),
            areas.into_iter().fold(0.0_f64, f64::max).to_bits()
        );
        assert_eq!(
            b.length.to_bits(),
            ext.into_iter().fold(0.0_f64, f64::max).to_bits()
        );
    }

    // Neumaier accumulator, independent of exact-integer production moments.
    fn compensated_add(sum: &mut f64, correction: &mut f64, v: f64) {
        let next = *sum + v;
        *correction += if sum.abs() >= v.abs() {
            (*sum - next) + v
        } else {
            (v - next) + *sum
        };
        *sum = next;
    }
    fn reference_covariance(points: &[[f32; 3]]) -> [[f64; 3]; 3] {
        let origin = points[0].map(f64::from);
        let scale = points
            .iter()
            .flat_map(|p| (0..3).map(move |a| (f64::from(p[a]) - origin[a]).abs()))
            .fold(0.0_f64, f64::max);
        assert!(scale > 0.0 && scale.is_finite());
        let deltas: Vec<[f64; 3]> = points
            .iter()
            .map(|p| difference(p.map(f64::from), origin).map(|v| v / scale))
            .collect();
        let mut mean = [0.0; 3];
        let mut corrections = [0.0; 3];
        for d in &deltas {
            for a in 0..3 {
                compensated_add(&mut mean[a], &mut corrections[a], d[a]);
            }
        }
        for a in 0..3 {
            mean[a] = (mean[a] + corrections[a]) / points.len() as f64;
        }
        let mut sums = [[0.0; 3]; 3];
        let mut corrections = [[0.0; 3]; 3];
        for d in deltas {
            let centered = difference(d, mean);
            for a in 0..3 {
                for b in a..3 {
                    compensated_add(
                        &mut sums[a][b],
                        &mut corrections[a][b],
                        centered[a] * centered[b],
                    );
                }
            }
        }
        for a in 0..3 {
            for b in a..3 {
                sums[a][b] = (sums[a][b] + corrections[a][b]) / points.len() as f64;
                sums[b][a] = sums[a][b];
            }
        }
        sums
    }
    pub(super) fn check_pca_residual(points: &[[f32; 3]], b: &OrientedBox) {
        let m = reference_covariance(points);
        let scale = (0..3).map(|a| m[a][a]).fold(0.0_f64, f64::max);
        for axis in b.axes {
            let applied: [f64; 3] = std::array::from_fn(|a| scalar_dot(m[a], axis));
            let eigenvalue = scalar_dot(axis, applied);
            for a in 0..3 {
                near(applied[a], eigenvalue * axis[a], scale * 1.0e-8);
            }
        }
    }

    fn fixture() -> Vec<[f32; 3]> {
        // Exact dyadic, correlated, anisotropic, solid; distinct eigenspaces.
        let mut points = Vec::new();
        for x in -3..=3 {
            for y in -2..=2 {
                for z in -1..=1 {
                    points.push([
                        x as f32 * 4.0 + y as f32 * 0.25,
                        y as f32 + z as f32 * 0.125,
                        z as f32 * 0.25,
                    ]);
                }
            }
        }
        points.push(points[17]);
        points
    }
    fn variants(points: &[[f32; 3]]) -> Vec<Vec<[f32; 3]>> {
        let mut reversed = points.to_vec();
        reversed.reverse();
        let mut rotated = points.to_vec();
        if !rotated.is_empty() {
            rotated.rotate_left(points.len() / 3);
        }
        let mut shuffled = points.to_vec();
        let mut state = 0x6213_ab71_u32;
        for end in (1..shuffled.len()).rev() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            shuffled.swap(end, state as usize % (end + 1));
        }
        vec![points.to_vec(), reversed, rotated, shuffled]
    }

    #[test]
    fn exact_rich_solid_permutations_and_complete_prepared_identity() {
        let points = fixture();
        assert!(
            trial_reductions(&points).unwrap().is_some(),
            "fixture must hit exact branch"
        );
        let expected = trial_bounds(&points).unwrap();
        for input in variants(&points) {
            let reductions = trial_reductions(&input).unwrap().unwrap();
            assert_eq!(
                reductions.sorted_indices,
                (0..input.len()).collect::<Vec<_>>()
            );
            let before = point_bits(&input);
            let actual = trial_bounds(&input).unwrap();
            assert_eq!(geometry_bits(&actual), geometry_bits(&expected));
            check_solid_rich(&input, &actual);
            check_pca_residual(&input, &actual);
            let prepared = trial_prepared(&input).unwrap();
            assert_eq!(prepared.point_count(), input.len());
            assert_eq!(prepared.dimension(), BoundsDimension::Solid);
            assert_eq!(point_bits(&prepared.points), before);
            for _ in 0..2 {
                assert_eq!(
                    report_bits(&prepared.bounds(BoundsMethod::PrincipalAxes).unwrap(), true),
                    report_bits(&actual, true)
                );
            }
            assert_eq!(point_bits(&input), before);
            let mesh = Mesh::new(input.clone(), vec![[0, 1, 2]]).unwrap();
            assert_eq!(
                report_bits(&trial_bounds(mesh.vertices()).unwrap(), true),
                report_bits(&actual, true)
            );
            assert_eq!(point_bits(mesh.vertices()), before); // Unreferenced points participate.
        }
    }

    #[test]
    fn exact_rich_fallback_all_affine_dimensions_and_wide_solid_keep_every_bit() {
        let cases = [
            (Vec::new(), BoundsDimension::Empty),
            (
                vec![[0.0, -0.0, 0.0], [-0.0, 0.0, -0.0]],
                BoundsDimension::Point,
            ),
            (
                vec![[0., 0., 0.], [1., 2., 3.], [2., 4., 6.], [1., 2., 3.]],
                BoundsDimension::Segment,
            ),
            (
                vec![[0., 0., 0.], [1., 0., 1.], [0., 1., 1.], [1., 1., 2.]],
                BoundsDimension::Planar,
            ),
            (
                vec![
                    [f32::MAX, 0., 0.],
                    [f32::from_bits(1), 0., 0.],
                    [0., 1., 0.],
                    [0., 0., 1.],
                ],
                BoundsDimension::Solid,
            ),
        ];
        for (points, dimension) in cases {
            for input in variants(&points) {
                let before = point_bits(&input);
                assert!(trial_reductions(&input).unwrap().is_none());
                let original = oriented_bounds(&input, BoundsMethod::PrincipalAxes).unwrap();
                assert_eq!(original.dimension, dimension);
                let actual = trial_bounds(&input).unwrap();
                assert_eq!(report_bits(&actual, true), report_bits(&original, true));
                let prepared = trial_prepared(&input).unwrap();
                let old_prepared = PreparedOrientedBounds::from_points(&input).unwrap();
                for method in [BoundsMethod::PrincipalAxes, BoundsMethod::AxisAligned] {
                    assert_eq!(
                        report_bits(&prepared.bounds(method).unwrap(), true),
                        report_bits(&old_prepared.bounds(method).unwrap(), true)
                    );
                }
                assert_eq!(point_bits(&input), before);
            }
        }
    }

    #[test]
    fn admitted_prepared_world_and_serial_hull_keep_complete_rich_geometry() {
        let points = vec![[0., 0., 0.], [4., 1., 0.], [1., 3., 1.], [0., 1., 2.]];
        assert!(trial_reductions(&points).unwrap().is_some());
        for input in variants(&points) {
            let snapshot = point_bits(&input);
            let prepared = trial_prepared(&input).unwrap();
            let world = prepared.bounds(BoundsMethod::AxisAligned).unwrap();
            assert_eq!(world.provenance, FrameProvenance::WorldAxes);
            check_solid_geometry(&input, &world);
            assert_eq!(
                report_bits(&world, true),
                report_bits(
                    &oriented_bounds(&input, BoundsMethod::AxisAligned).unwrap(),
                    true
                )
            );
            let pca = prepared.bounds(BoundsMethod::PrincipalAxes).unwrap();
            check_solid_rich(&input, &pca);
            let method = BoundsMethod::HullFacetFrames(FacetFrameOptions {
                execution: FacetFrameExecution::Serial,
                ..FacetFrameOptions::default()
            });
            let hull = prepared.bounds(method).unwrap();
            check_solid_geometry(&input, &hull);
            assert!(hull.volume <= world.volume && hull.volume <= pca.volume);
            assert_eq!(
                report_bits(&hull, true),
                report_bits(&prepared.bounds(method).unwrap(), true)
            );
            if let FrameProvenance::HullFacetEdge {
                facet,
                edge_source_points,
            } = hull.provenance
            {
                let native_hull = prepared.hull.get().unwrap().as_ref().unwrap();
                let source_points = &native_hull.facets[facet as usize].source_points;
                assert!(
                    source_points
                        .windows(2)
                        .any(|edge| edge == edge_source_points)
                        || [*source_points.last().unwrap(), source_points[0]] == edge_source_points
                );
            }
            assert!(matches!(
                prepared.bounds(BoundsMethod::HullFacetFrames(FacetFrameOptions {
                    candidate_limit: 0,
                    execution: FacetFrameExecution::Serial,
                })),
                Err(OrientedBoundsError::CandidateLimitExceeded { .. })
            ));
            assert_eq!(point_bits(&prepared.points), snapshot);
            assert_eq!(point_bits(&input), snapshot);
        }
    }

    #[test]
    fn exact_rich_first_bad_source_and_freshness() {
        for count in [4, 65, 129, 256, 4096] {
            let base = fixture();
            for bad_index in [0, count / 2, count - 1] {
                for axis in 0..3 {
                    for bad in [
                        f32::INFINITY,
                        f32::NEG_INFINITY,
                        f32::from_bits(0x7f80_0001),
                        f32::from_bits(0xffc0_1203),
                    ] {
                        let mut input: Vec<_> = (0..count).map(|i| base[i % base.len()]).collect();
                        input[bad_index][axis] = bad;
                        if bad_index + 1 < count {
                            input[bad_index + 1][0] = f32::NAN;
                        }
                        let before = point_bits(&input);
                        let error = OrientedBoundsError::NonFinitePoint { index: bad_index };
                        assert_eq!(trial_bounds(&input).unwrap_err(), error);
                        assert_eq!(trial_prepared(&input).unwrap_err(), error);
                        assert_eq!(validate_points(&input).unwrap_err(), error);
                        assert_eq!(point_bits(&input), before);
                    }
                }
            }
        }
        let original = fixture();
        let mut changed = original.clone();
        let retained = trial_prepared(&changed).unwrap();
        let first = trial_bounds(&changed).unwrap();
        changed[0] = [80.0, 3.0, -2.0];
        let second = trial_bounds(&changed).unwrap();
        assert_ne!(geometry_bits(&first), geometry_bits(&second));
        check_solid_rich(&changed, &second);
        assert_eq!(
            report_bits(&retained.bounds(BoundsMethod::PrincipalAxes).unwrap(), true),
            report_bits(&first, true)
        );
        assert_eq!(point_bits(&retained.points), point_bits(&original));
    }

    #[test]
    fn exact_rich_duplicate_multiplicity_and_signed_zero_witnesses() {
        let mut points = fixture();
        // This asymmetric duplicate changes covariance rather than only count.
        let selected = points[0];
        let previous = trial_bounds(&points).unwrap();
        points.extend(std::iter::repeat_n(selected, 50));
        let duplicate = trial_bounds(&points).unwrap();
        check_solid_rich(&points, &duplicate);
        check_pca_residual(&points, &duplicate);
        assert_ne!(
            previous.axes.map(|a| a.map(f64::to_bits)),
            duplicate.axes.map(|a| a.map(f64::to_bits))
        );
        let zeros = vec![
            [0., -0., 0.],
            [-0., 0., -0.],
            [4., 0., 0.],
            [0., 2., 0.],
            [0., 0., 1.],
            [4., -0., -0.],
        ];
        let expected = trial_bounds(&zeros).unwrap();
        for input in variants(&zeros) {
            assert!(trial_reductions(&input).unwrap().is_some());
            let b = trial_bounds(&input).unwrap();
            assert_eq!(geometry_bits(&b), geometry_bits(&expected));
            check_solid_rich(&input, &b);
            check_pca_residual(&input, &b);
        }
    }

    #[test]
    fn exact_rich_independent_pairwise_covariance_and_scale_guards() {
        let points = vec![
            [0., 0., 0.],
            [4., 1., 0.],
            [1., 3., 1.],
            [0., 1., 2.],
            [4., 1., 0.],
        ];
        // Pairwise-difference identity uses neither raw sums nor decoded limbs.
        let mut pair = [[0.0_f64; 3]; 3];
        for i in 0..points.len() {
            for j in i + 1..points.len() {
                let delta = difference(points[i].map(f64::from), points[j].map(f64::from));
                for a in 0..3 {
                    for b in 0..3 {
                        pair[a][b] += delta[a] * delta[b];
                    }
                }
            }
        }
        let max = (0..3).map(|a| pair[a][a]).fold(0.0_f64, f64::max);
        let reductions = trial_reductions(&points)
            .unwrap()
            .expect("small dyadic solid admitted");
        for (a, row) in pair.iter().enumerate() {
            for (b, value) in row.iter().enumerate() {
                near(reductions.covariance[a][b], value / max, 2.0e-15);
            }
        }
        for exponent in [-140, -80, 0, 80, 120] {
            let scaled: Vec<_> = points
                .iter()
                .map(|p| p.map(|v| (f64::from(v) * 2.0_f64.powi(exponent)) as f32))
                .collect();
            assert!(trial_reductions(&scaled).unwrap().is_some());
            let b = trial_bounds(&scaled).unwrap();
            check_solid_rich(&scaled, &b);
            check_pca_residual(&scaled, &b);
        }
        let shifted: Vec<_> = points.iter().map(|p| p.map(|v| v + 1_048_576.0)).collect();
        let translated = trial_bounds(&shifted).unwrap();
        check_solid_rich(&shifted, &translated);
        check_pca_residual(&shifted, &translated);
        assert_eq!(
            trial_bounds(&points)
                .unwrap()
                .axes
                .map(|a| a.map(f64::to_bits)),
            translated.axes.map(|a| a.map(f64::to_bits))
        );
        // Independent axis scales expose accidentally omitted dyadic factors.
        let mixed: Vec<_> = points
            .iter()
            .map(|p| [p[0] * 16.0, p[1] * 0.5, p[2] * 0.125])
            .collect();
        check_pca_residual(&mixed, &trial_bounds(&mixed).unwrap());
        let near_planar = vec![
            [0., 0., 0.],
            [1., 0., 0.],
            [0., 1., 0.],
            [1., 1., 2.0_f32.powi(-60)],
        ];
        assert_eq!(
            affine_analysis(&near_planar, &[0, 1, 2, 3]).0,
            BoundsDimension::Solid
        );
        assert_eq!(
            trial_bounds(&near_planar).unwrap().dimension,
            BoundsDimension::Solid
        );
        let isotropic = vec![
            [-1., 0., 0.],
            [1., 0., 0.],
            [0., -1., 0.],
            [0., 1., 0.],
            [0., 0., -1.],
            [0., 0., 1.],
        ];
        let tied = trial_bounds(&isotropic).unwrap();
        for input in variants(&isotropic) {
            let b = trial_bounds(&input).unwrap();
            assert_eq!(geometry_bits(&tied), geometry_bits(&b));
            check_solid_rich(&input, &b);
            check_pca_residual(&input, &b);
        }
        // n=4 => k=3. Mixed 1 and 2^58 gives b=59, below the
        // current conservative bound; 2^59 gives b=60 and fails it.
        let accepted = vec![
            [2.0_f32.powi(58), 0., 0.],
            [1., 0., 0.],
            [0., 1., 0.],
            [0., 0., 1.],
        ];
        assert!(trial_reductions(&accepted).unwrap().is_some());
        let mut refused = accepted;
        refused[0][0] = 2.0_f32.powi(59);
        assert!(trial_reductions(&refused).unwrap().is_none());
        assert_eq!(
            report_bits(&trial_bounds(&refused).unwrap(), true),
            report_bits(
                &oriented_bounds(&refused, BoundsMethod::PrincipalAxes).unwrap(),
                true
            )
        );
    }

    #[test]
    fn exact_rich_frozen_clouds_quality_and_permutation_report_determinism() {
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
                    std::array::from_fn(|a| {
                        f32::from_le_bytes(p[4 * a..4 * a + 4].try_into().unwrap())
                    })
                })
                .collect();
            assert!(
                trial_reductions(&points).unwrap().is_some(),
                "frozen cloud must exercise proposed branch"
            );
            let expected = trial_bounds(&points).unwrap();
            for input in variants(&points) {
                let before = point_bits(&input);
                let b = trial_bounds(&input).unwrap();
                check_solid_rich(&input, &b);
                check_pca_residual(&input, &b);
                assert_eq!(report_bits(&b, false), report_bits(&expected, false));
                assert_eq!(
                    report_bits(
                        &trial_prepared(&input)
                            .unwrap()
                            .bounds(BoundsMethod::PrincipalAxes)
                            .unwrap(),
                        true
                    ),
                    report_bits(&b, true)
                );
                assert_eq!(point_bits(&input), before);
            }
        }
    }

    #[test]
    fn exact_rich_independent_oracle_rejects_corrupted_reports() {
        let points = fixture();
        let good = trial_bounds(&points).unwrap();
        check_solid_rich(&points, &good);
        let mut mutations = Vec::new();
        let mut bad = good.clone();
        let witness = bad.support_witnesses[0].as_mut().unwrap();
        witness.source_point = (witness.source_point + 1) % points.len();
        mutations.push(bad);
        let mut bad = good.clone();
        bad.support_witnesses[0].as_mut().unwrap().position[0] += 0.5;
        mutations.push(bad);
        let mut bad = good.clone();
        bad.support_witnesses[0].as_mut().unwrap().projection += 0.5;
        mutations.push(bad);
        let mut bad = good.clone();
        bad.half_extents[0] *= 1.1;
        mutations.push(bad);
        let mut bad = good.clone();
        bad.volume += 1.0;
        mutations.push(bad);
        let mut bad = good.clone();
        bad.surface_area += 1.0;
        mutations.push(bad);
        let mut bad = good.clone();
        bad.length += 1.0;
        mutations.push(bad);
        let mut bad = good.clone();
        bad.footprint_area += 1.0;
        mutations.push(bad);
        for bad in mutations {
            assert!(
                std::panic::catch_unwind(|| check_solid_rich(&points, &bad)).is_err(),
                "independent rich oracle accepted a corrupted report"
            );
        }
        // Unit axes and tight supports alone do not establish a PCA frame.
        let mut forged = good.clone();
        forged.axes = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        assert!(std::panic::catch_unwind(|| check_pca_residual(&points, &forged)).is_err());
    }

    #[test]
    #[ignore = "root-only untimed export for independent geometric and BigInt auditors"]
    fn exact_rich_export_frozen_two_record_traces_and_actual_compiled_moments() {
        use std::io::Write;
        use std::path::Path;
        fn exclusive_file(path: &Path, bytes: &[u8]) {
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(path)
                .expect("exclusive export file");
            file.write_all(bytes).unwrap();
            file.flush().unwrap();
        }
        let destination = std::env::var_os("PHOTONMESH_EXACT_PCA_TRACE_DIR")
            .expect("root must supply an exclusive-new export leaf");
        let directory = Path::new(&destination);
        std::fs::create_dir(directory).expect("export leaf must not already exist");
        let cases: [(&[u8], &str); 2] = [
            (
                include_bytes!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../../benchmarks/fixtures/oriented-bounds/cloud-256.obp"
                )),
                "cloud-256",
            ),
            (
                include_bytes!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../../benchmarks/fixtures/oriented-bounds/cloud-4k.obp"
                )),
                "cloud-4k",
            ),
        ];
        for (bytes, name) in cases {
            assert_eq!(&bytes[..4], b"OBP1");
            let count =
                usize::try_from(u64::from_le_bytes(bytes[4..12].try_into().unwrap())).unwrap();
            assert_eq!(bytes.len(), 12 + 12 * count);
            let points: Vec<[f32; 3]> = bytes[12..]
                .chunks_exact(12)
                .map(|p| {
                    std::array::from_fn(|a| {
                        f32::from_le_bytes(p[4 * a..4 * a + 4].try_into().unwrap())
                    })
                })
                .collect();
            let mut reverse = points.clone();
            reverse.reverse();
            let mut rotate = points.clone();
            rotate.rotate_left(11);
            for (order, input) in [
                ("original", points),
                ("reverse", reverse),
                ("rotate11", rotate),
            ] {
                let before = point_bits(&input);
                assert!(trial_reductions(&input).unwrap().is_some());
                let control = oriented_bounds(&input, BoundsMethod::PrincipalAxes).unwrap();
                let candidate = trial_bounds(&input).unwrap();
                check_solid_rich(&input, &control);
                check_pca_residual(&input, &control);
                check_solid_rich(&input, &candidate);
                check_pca_residual(&input, &candidate);
                assert_eq!(point_bits(&input), before);
                let prefix = format!("{name}-{order}");
                let mut obp = Vec::with_capacity(12 + 12 * input.len());
                obp.extend_from_slice(b"OBP1");
                obp.extend_from_slice(&(input.len() as u64).to_le_bytes());
                for p in &input {
                    for v in p {
                        obp.extend_from_slice(&v.to_le_bytes());
                    }
                }
                exclusive_file(&directory.join(format!("{prefix}.obp")), &obp);
                let mut trace = Vec::with_capacity(12 + 2 * 15 * 8);
                trace.extend_from_slice(b"OBT1");
                trace.extend_from_slice(&2_u64.to_le_bytes());
                for bounds in [&control, &candidate] {
                    for v in bounds.center {
                        trace.extend_from_slice(&v.to_le_bytes());
                    }
                    for axis in bounds.axes {
                        for v in axis {
                            trace.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    for v in bounds.half_extents {
                        trace.extend_from_slice(&v.to_le_bytes());
                    }
                }
                exclusive_file(&directory.join(format!("{prefix}.obt")), &trace);
                exclusive_file(
                    &directory.join(format!("{prefix}.rich.txt")),
                    format!("record0=control\n{control:#?}\nrecord1=candidate\n{candidate:#?}\n")
                        .as_bytes(),
                );
                let m = exact_moments(&input).unwrap();
                let centered: Vec<_> = m
                    .centered
                    .iter()
                    .flatten()
                    .map(|v| format!("\"{v}\""))
                    .collect();
                let json = format!(
                    "{{\"schema\":1,\"timed\":false,\"count\":{},\"exponent\":{:?},\"width\":{:?},\"centered\":[{}],\"record_order\":[\"control\",\"candidate\"]}}\n",
                    input.len(),
                    m.exponent,
                    m.width,
                    centered.join(",")
                );
                exclusive_file(
                    &directory.join(format!("{prefix}.moments.json")),
                    json.as_bytes(),
                );
            }
        }
    }
}
