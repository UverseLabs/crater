//! Integration: child of existing proximity::upper_bound_trial::tests; reuse
//! its bounded loader/mesh builders only, never upper carry numerical logic.
//! Root must wire sibling proximity::child_bound_trial with reference child.
use super::*;
use crate::proximity::child_bound_trial as candidate;

type BoundsBits = ([u64; 3], [u64; 3]);
fn bounds_bits(bounds: Bounds64) -> BoundsBits {
    (
        bounds.minimum.to_array().map(f64::to_bits),
        bounds.maximum.to_array().map(f64::to_bits),
    )
}
fn pairs_bits(pairs: &[NodePair]) -> Vec<(u32, u32, u64)> {
    pairs
        .iter()
        .map(|p| (p.a, p.b, p.lower.to_bits()))
        .collect()
}

fn check<const N: usize>(
    source: [(u32, u32); N],
    a: ProximityInstance<'_>,
    b: ProximityInstance<'_>,
) {
    let (context, _) = context_and_seed(a, b);
    let got = candidate::expansion(source, a, b, context.common_from_a, context.common_from_b);
    let frozen =
        candidate::reference::expansion(source, a, b, context.common_from_a, context.common_from_b);
    for (got, expected) in got.operands.iter().zip(&frozen.operands) {
        assert_eq!(bounds_bits(got.0), bounds_bits(expected.0));
        assert_eq!(bounds_bits(got.1), bounds_bits(expected.1));
        assert_eq!(
            got.0.squared_distance_lower(got.1).to_bits(),
            candidate::reference::squared_distance_lower(expected.0, expected.1).to_bits()
        );
    }
    assert_eq!(pairs_bits(&got.sorted), pairs_bits(&frozen.sorted));
    assert!(got.calls_a <= N && got.calls_b <= N);
    if !got.reused {
        assert_eq!((got.calls_a, got.calls_b), (N, N));
    }
    // Compare both expansion forms with the uncached DFS helper.
    // Nonempty prefix verifies stack append, not just independently sorted arrays.
    let prefix = NodePair {
        a: a.prepared.root,
        b: b.prepared.root,
        lower: -0.0,
    };
    let mut actual = vec![prefix];
    push_node_pairs_near_first(
        &mut actual,
        source,
        a,
        b,
        context.common_from_a,
        context.common_from_b,
    );
    assert_eq!(pairs_bits(&actual[..1]), pairs_bits(&[prefix]));
    assert_eq!(pairs_bits(&actual[1..]), pairs_bits(&frozen.sorted));
}

fn patterns(a: ProximityInstance<'_>, b: ProximityInstance<'_>) {
    assert!(a.prepared.nodes.len() >= 2 && b.prepared.nodes.len() >= 2);
    check([], a, b);
    check([(0, 0)], a, b);
    check([(0, 0), (0, 1)], a, b);
    check([(0, 0), (1, 0)], a, b);
    check([(0, 0), (0, 0)], a, b);
    check([(0, 0), (1, 1)], a, b); // unrecognized N2
    check([(0, 0), (0, 1), (1, 0)], a, b); // fallback N3
    check([(0, 0), (0, 1), (1, 0), (1, 1)], a, b);
    check([(1, 1), (1, 0), (0, 1), (0, 0)], a, b);
    check([(0, 0); 4], a, b); // ties/all-identical tuple class
    check([(0, 0), (1, 0), (0, 1), (1, 1)], a, b); // wrong Cartesian order
    check([(0, 0); 5], a, b); // generic fallback despite repeated IDs
    let (ctx, _) = context_and_seed(a, b);
    let cartesian = candidate::expansion(
        [(0, 0), (0, 1), (1, 0), (1, 1)],
        a,
        b,
        ctx.common_from_a,
        ctx.common_from_b,
    );
    assert_eq!((cartesian.calls_a, cartesian.calls_b), (2, 2));
    let same = candidate::expansion([(0, 0); 4], a, b, ctx.common_from_a, ctx.common_from_b);
    assert_eq!((same.calls_a, same.calls_b), (1, 1));
    let non_cartesian = candidate::expansion(
        [(0, 0), (1, 0), (0, 1), (1, 1)],
        a,
        b,
        ctx.common_from_a,
        ctx.common_from_b,
    );
    assert!(!non_cartesian.reused);
    assert_eq!((non_cartesian.calls_a, non_cartesian.calls_b), (4, 4));
    let unshared =
        candidate::expansion([(0, 0), (1, 1)], a, b, ctx.common_from_a, ctx.common_from_b);
    assert!(!unshared.reused);
    assert_eq!((unshared.calls_a, unshared.calls_b), (2, 2));
    let non_cartesian = candidate::expansion(
        [(0, 0), (1, 0), (0, 1), (1, 1)],
        a,
        b,
        ctx.common_from_a,
        ctx.common_from_b,
    );
    assert!(!non_cartesian.reused);
    assert_eq!((non_cartesian.calls_a, non_cartesian.calls_b), (4, 4));
    let unshared =
        candidate::expansion([(0, 0), (1, 1)], a, b, ctx.common_from_a, ctx.common_from_b);
    assert!(!unshared.reused);
    assert_eq!((unshared.calls_a, unshared.calls_b), (2, 2));
}

#[test]
fn direct_patterns_similarity_transforms_and_degenerate_sources() {
    for vertices in [
        face(0.0),
        [[0.0, -0.0, 0.0]; 3],
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        [[f32::MAX / 4.0, 0.0, 0.0]; 3],
        [[f32::from_bits(1), -f32::from_bits(1), 0.0]; 3],
    ] {
        for shared in [false, true] {
            let mesh = repeated(vertices, 32, shared);
            let prepared = PreparedProximityMesh::new(&mesh).unwrap();
            let transforms = [
                Mat4::IDENTITY,
                Mat4::from_translation(Vec3::new(3.0, -0.0, -2.0)),
                Mat4::from_scale(Vec3::splat(-2.0)),
                Mat4::from_rotation_z(0.71),
                Mat4::from_scale_rotation_translation(
                    Vec3::splat(0.125),
                    Quat::from_rotation_y(-0.4),
                    Vec3::splat(1.0e20),
                ),
            ];
            for ta in transforms {
                for tb in transforms {
                    patterns(
                        prepared.instance(ta).unwrap(),
                        prepared.instance(tb).unwrap(),
                    );
                }
            }
        }
    }
}

#[test]
fn frozen_numeric_stress_non_query_affine_domain() {
    // Stress ONLY copied arithmetic, not similarity validation or runtime route.
    // Finite source operands may overflow center/half-extent/matrix products.
    let matrices = [
        DMat3::IDENTITY,
        DMat3::from_cols(
            DVec3::new(-0.0, 1.0, -1.0),
            DVec3::new(1.0, 0.0, 0.5),
            DVec3::new(0.25, -0.5, 1.0),
        ),
        DMat3::from_diagonal(DVec3::splat(f64::MAX)),
        DMat3::from_diagonal(DVec3::splat(f64::from_bits(1))),
    ];
    let sources = [
        Bounds64 {
            minimum: DVec3::new(-0.0, 0.0, -0.0),
            maximum: DVec3::ZERO,
        },
        Bounds64 {
            minimum: DVec3::splat(-f64::MAX),
            maximum: DVec3::splat(f64::MAX),
        },
        Bounds64 {
            minimum: DVec3::splat(f64::MAX),
            maximum: DVec3::splat(f64::MAX),
        },
        Bounds64 {
            minimum: DVec3::ZERO,
            maximum: DVec3::splat(f64::from_bits(1)),
        },
        Bounds64 {
            minimum: DVec3::splat(-1.0),
            maximum: DVec3::splat(1.0),
        },
    ];
    for linear in matrices {
        for translation in [DVec3::ZERO, DVec3::splat(-0.0), DVec3::splat(f64::MAX)] {
            let transform = Affine64 {
                linear,
                translation,
            };
            for bounds in sources {
                let actual = transform.transform_bounds(bounds);
                let frozen = candidate::reference::transform_bounds(transform, bounds);
                assert_eq!(bounds_bits(actual), bounds_bits(frozen));
                for other in sources {
                    assert_eq!(
                        actual.squared_distance_lower(other).to_bits(),
                        candidate::reference::squared_distance_lower(frozen, other).to_bits()
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "manual tracked-fixture correctness only; root executes serially"]
fn direct_frozen_expansions_all_source_node_pairs() -> Result<(), Box<dyn Error>> {
    let cube_mesh = read_frozen_mesh("cube-grid-8.sfp")?;
    let sphere_mesh = read_frozen_mesh("sphere-deformed-24x12.sfp")?;
    let cube = PreparedProximityMesh::new(&cube_mesh)?;
    let sphere = PreparedProximityMesh::new(&sphere_mesh)?;
    for other in [&cube, &sphere] {
        let a = cube.identity();
        let b = other.instance(Mat4::from_translation(Vec3::X * 3.0))?;
        for (a, b) in [(a, b), (b, a)] {
            patterns(a, b);
            let na = u32::try_from(a.prepared.nodes.len())?;
            let nb = u32::try_from(b.prepared.nodes.len())?;
            for ai in 0..na {
                for bi in 0..nb {
                    let aj = (ai + 1) % na;
                    let bj = (bi + 1) % nb;
                    check([(ai, bi), (ai, bi)], a, b);
                    check([(ai, bi), (ai, bj)], a, b);
                    check([(ai, bi), (aj, bi)], a, b);
                    check([(ai, bi), (ai, bj), (aj, bi), (aj, bj)], a, b);
                }
            }
        }
    }
    Ok(())
}
