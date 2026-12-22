//! Certified `f32` pair screen for the exact offset embedding check.
//!
//! This is the host reference of the GPU kernel
//! (`shaders/gpu_offset_pair_screen.wgsl`, used by
//! [`crate::gpu_offset`]): the same `f32` operations in the same order, so
//! the kernel can be checked against it pair by pair. The screen never decides a contact. For each candidate pair
//! it either certifies that the exact check returns no contact
//! ([`certified_no_contact`] is `true`), or it leaves the pair to the exact
//! CPU test. Because a certified pair is one whose exact result is `None`,
//! the contacts of "screen, then exact test of the uncertain pairs" are the
//! contacts of the exact check, pair for pair; after the existing sort the
//! report is bit-identical.
//!
//! # The certified side test
//!
//! [`certified_side`] evaluates `det[x - t0, t1 - t0, t2 - t0]` in `f32` in
//! the order of `offset_exact::Plane::side` and compares it against
//!
//! `bound = 2^-19 * P + 2^-120 * max(M, 1)^2`
//!
//! - `P` is the computed permanent (the same expression with every product
//!   replaced by its absolute value), `M` the largest computed difference.
//! - Relative part: with unit roundoff `u = 2^-24` every operation of the
//!   determinant is one rounding, and each of the three terms passes
//!   through at most 8 of them (difference, product, product, cofactor
//!   difference, product, two sums), so the rounding error is at most
//!   `gamma_8 * P_true < 8.0001u * P_true`. The computed permanent is at
//!   least `(1 - u)^8 * P_true`, so `32u * P` covers it four times (the
//!   containment toolkit's margin). The
//!   argument holds for any association of the three-term sum and when a
//!   product is fused into an `fma` (one rounding fewer). Shewchuk's tighter
//!   `(7 + 56u)u` is not used: its higher-order slack is sized for `f64`.
//! - Absolute part: every operation may also lose up to `mu = 2^-126` to
//!   underflow, including a flush-to-zero (D3D12 flushes subnormals). A
//!   difference error `mu` meets a cofactor of at most `2M^2` (9 entries:
//!   `18 M^2 mu`), the six inner products lose `mu * M` each after the outer
//!   multiplication, the three cofactor differences `mu * M` each, and the
//!   five remaining operations `mu` each: in total at most
//!   `(18M^2 + 9M + 5) mu <= 32 max(M, 1)^2 mu`. `2^-120 = 64 mu` covers it
//!   twice, including the rounding of the bound itself.
//! - Domain: every coordinate is finite, zero or normal, and at most `2^40`
//!   in magnitude ([`screen_domain`]). Then differences are at most `2^41`,
//!   triple products at most `2^123`, sums and the bound stay finite, and no
//!   input is a subnormal that a device could flush on load. Outside the
//!   domain the screen is off and every pair goes to the exact test.
//!
//! A value that clears the bound has the sign of the exact determinant, so
//! the side is `sign(orient3d(t0, t1, t2, x))` exactly. A value inside the
//! bound (including every exact zero) is "uncertain" (`0`).
//!
//! # Pair decisions
//!
//! Corners are matched by exact coordinates, as in the exact check:
//! - no shared corner: all of one triangle certified strictly on one side
//!   of the other's plane (the first two filters of the exact test);
//! - one shared corner `v`: the other two corners of one triangle certified
//!   strictly on the same side of the other's plane (the triangle then meets
//!   that plane only in `v`);
//! - a shared edge: the other apex certified off the first plane (no fold);
//! - three shared corners: never certified (coincident facets).
//!
//! An exactly degenerate triangle has an identically zero orientation, so
//! no side test against its plane is certified; the exact check skips such
//! pairs (`None`), and a certified separation by the other triangle's plane
//! also means `None`. A certified pair is therefore always an exact `None`.

// The GPU lane uses `screen_domain`; the rest is the kernel's reference.
#![cfg_attr(not(test), allow(dead_code))]

/// `2^-19 = 32u` for `u = 2^-24`.
const RELATIVE_BOUND: f32 = 1.0 / 524_288.0;
/// `2^-120 = 64 * 2^-126`.
const ABSOLUTE_BOUND: f32 = f32::from_bits((127 - 120) << 23);
/// Largest coordinate magnitude inside the screen's domain, `2^40`.
pub(crate) const DOMAIN_LIMIT: f32 = f32::from_bits((127 + 40) << 23);

/// Every coordinate is finite, zero or normal, and at most `2^40` in
/// magnitude: the screen's error bound holds. `false` turns the screen off
/// (every pair goes to the exact test).
pub(crate) fn screen_domain(vertices: &[[f32; 3]]) -> bool {
    let inside = |chunk: &[[f32; 3]]| {
        chunk.iter().flatten().fold(true, |inside, &c| inside & coordinate_in_domain(c))
    };
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if vertices.len() > DOMAIN_CHUNK {
        use rayon::prelude::*;
        return vertices.par_chunks(DOMAIN_CHUNK).all(inside);
    }
    vertices.chunks(DOMAIN_CHUNK).all(inside)
}

/// One coordinate of [`screen_domain`]: finite, zero or normal, and at
/// most `2^40` in magnitude.
#[inline]
pub(crate) fn coordinate_in_domain(c: f32) -> bool {
    let magnitude = c.abs();
    magnitude <= DOMAIN_LIMIT && (c == 0.0 || magnitude >= f32::MIN_POSITIVE)
}

/// Vertices per parallel block of [`screen_domain`].
const DOMAIN_CHUNK: usize = 1 << 15;

/// `sign(orient3d(t0, t1, t2, x))` when the `f32` evaluation certifies it
/// (`-1` or `1`), otherwise `0` (uncertain, which includes every exact
/// zero). Requires [`screen_domain`] for all inputs.
#[inline]
pub(crate) fn certified_side(t: [[f32; 3]; 3], x: [f32; 3]) -> i8 {
    let b: [f32; 3] = std::array::from_fn(|k| t[1][k] - t[0][k]);
    let c: [f32; 3] = std::array::from_fn(|k| t[2][k] - t[0][k]);
    let a: [f32; 3] = std::array::from_fn(|k| x[k] - t[0][k]);
    let p = [b[1] * c[2], b[2] * c[1], b[2] * c[0], b[0] * c[2], b[0] * c[1], b[1] * c[0]];
    let cofactor = [p[0] - p[1], p[2] - p[3], p[4] - p[5]];
    let weight = [
        p[0].abs() + p[1].abs(),
        p[2].abs() + p[3].abs(),
        p[4].abs() + p[5].abs(),
    ];
    let det = a[0] * cofactor[0] + a[1] * cofactor[1] + a[2] * cofactor[2];
    let permanent = a[0].abs() * weight[0] + a[1].abs() * weight[1] + a[2].abs() * weight[2];
    let largest = a
        .iter()
        .chain(&b)
        .chain(&c)
        .fold(1.0f32, |largest, &value| largest.max(value.abs()));
    let bound = RELATIVE_BOUND * permanent + ABSOLUTE_BOUND * (largest * largest);
    // The sign convention of `offset_exact::Plane::side`: `det` is
    // `-orient3d(t0, t1, t2, x)`.
    if det > bound {
        -1
    } else if -det > bound {
        1
    } else {
        0
    }
}

/// All `points` certified strictly on one side of the plane of `t`.
#[inline]
fn certified_one_side(t: [[f32; 3]; 3], points: &[[f32; 3]]) -> bool {
    let first = certified_side(t, points[0]);
    first != 0 && points[1..].iter().all(|&point| certified_side(t, point) == first)
}

/// The exact `segment_triangle(p, q, t)` is certainly `Hit::None`: both
/// ends certified strictly on one side of the plane of `t`, or two of the
/// edge orientations `orient3d(p, q, t_i, t_i+1)` certified strictly
/// opposite. A certified non-zero edge orientation rules out the coplanar
/// branch (`p`, `q` both on the plane make all three exactly zero), so the
/// second criterion is `None` in every branch of the exact test. Both
/// criteria are invariant under a cyclic rotation of `t`.
#[inline]
fn certified_segment_misses(p: [f32; 3], q: [f32; 3], t: [[f32; 3]; 3]) -> bool {
    let op = certified_side(t, p);
    if op != 0 && certified_side(t, q) == op {
        return true;
    }
    let s = [
        certified_side([p, q, t[0]], t[1]),
        certified_side([p, q, t[1]], t[2]),
        certified_side([p, q, t[2]], t[0]),
    ];
    s.contains(&1) && s.contains(&-1)
}

/// `true` when the exact embedding check certainly finds no contact between
/// the triangles with corners `a` and `b` (any candidate pair: index-adjacent
/// or index-disjoint). `false` means "uncertain": the pair needs the exact
/// test. Requires [`screen_domain`] for all corners.
///
/// Each certified criterion mirrors a path of `offset_exact` that returns
/// no contact, with every sign it needs certified non-zero:
/// - no shared corner: the two plane filters, or else all six
///   edge-against-triangle tests of `disjoint_corner_contact` miss;
/// - one shared corner: the two plane filters of `shared_corner_overlap`,
///   or else both far edges miss the other triangle and all four
///   `ray_enters_wedge` tests fail on their (certified non-zero) side test;
/// - a shared edge: the apex is off the plane (`shared_edge_fold`).
pub(crate) fn certified_no_contact(a: [[f32; 3]; 3], b: [[f32; 3]; 3]) -> bool {
    // Corner correspondences by exact coordinates (`==` on f32 equals `==`
    // on their f64 images; the domain excludes NaN).
    let mut in_b = [usize::MAX; 3];
    let mut shared = 0;
    for (i, corner) in a.iter().enumerate() {
        if let Some(j) = b.iter().position(|other| other == corner) {
            in_b[i] = j;
            shared += 1;
        }
    }
    match shared {
        0 => {
            certified_one_side(a, &b)
                || certified_one_side(b, &a)
                || ((0..3).all(|e| certified_segment_misses(a[e], a[(e + 1) % 3], b))
                    && (0..3).all(|e| certified_segment_misses(b[e], b[(e + 1) % 3], a)))
        }
        1 => {
            let i = in_b.iter().position(|&j| j != usize::MAX).unwrap();
            let j = in_b[i];
            let a_rest = [a[(i + 1) % 3], a[(i + 2) % 3]];
            let b_rest = [b[(j + 1) % 3], b[(j + 2) % 3]];
            // A repeated coordinate in a degenerate `b` can put the shared
            // corner into `b_rest`; its side against `a` is then an exact
            // zero (never certified), and no side against the degenerate
            // `b` is certified either, so such pairs stay uncertain.
            if certified_one_side(a, &b_rest) || certified_one_side(b, &a_rest) {
                return true;
            }
            let wedges_fail = a_rest.iter().all(|&x| certified_side(b, x) != 0)
                && b_rest.iter().all(|&x| certified_side(a, x) != 0);
            wedges_fail
                && certified_segment_misses(a_rest[0], a_rest[1], b)
                && certified_segment_misses(b_rest[0], b_rest[1], a)
        }
        2 => {
            let apex_b = (0..3).find(|j| !in_b.contains(j));
            match apex_b {
                Some(apex) => certified_side(a, b[apex]) != 0,
                None => false,
            }
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Mesh;
    use crate::offset_exact::{
        ExactTriangles, TriangleAdjacency, index_disjoint_box_pairs, predicates,
    };

    /// xorshift64*: deterministic, no dependency.
    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }

        /// Uniform in [-1, 1).
        fn unit(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    fn exact_side(t: [[f32; 3]; 3], x: [f32; 3]) -> i8 {
        let w = |p: [f32; 3]| p.map(f64::from);
        let value = predicates::orient3d(w(t[0]), w(t[1]), w(t[2]), w(x));
        if value > 0.0 {
            1
        } else if value < 0.0 {
            -1
        } else {
            0
        }
    }

    fn step(value: f32, up: bool) -> f32 {
        // One f32 ulp away from or towards zero, staying in the domain
        // (normal or zero).
        if value == 0.0 {
            return value;
        }
        let bits = value.to_bits();
        let next = f32::from_bits(if up { bits + 1 } else { bits - 1 });
        if next != 0.0 && next.abs() < f32::MIN_POSITIVE { value } else { next }
    }

    /// Every certified side equals the exact orientation sign: random,
    /// sliver, coplanar (lattice) and one-ulp-off points, at scales from
    /// `2^-100` (products underflow) to the `2^40` domain limit.
    #[test]
    fn certified_side_equals_exact_orientation() {
        let mut random = Random(0x9e37_79b9_7f4a_7c15);
        let mut certified = 0usize;
        let mut total = 0usize;
        let (mut generic, mut generic_certified) = (0usize, 0usize);
        for &scale_exp in &[-100i32, -60, -20, -4, 0, 3, 12, 30, 39] {
            let scale = 2f32.powi(scale_exp);
            for round in 0..20_000 {
                let point = |random: &mut Random| -> [f32; 3] {
                    std::array::from_fn(|_| random.unit() * scale)
                };
                let mut t = [point(&mut random), point(&mut random), point(&mut random)];
                let mut x = point(&mut random);
                match round % 6 {
                    // Coplanar on an integer lattice (exact zero sides).
                    1 => {
                        let lattice = |random: &mut Random| -> [f32; 3] {
                            [
                                (random.below(9) as f32 - 4.0) * scale,
                                (random.below(9) as f32 - 4.0) * scale,
                                0.0,
                            ]
                        };
                        t = [lattice(&mut random), lattice(&mut random), lattice(&mut random)];
                        x = lattice(&mut random);
                    }
                    // x on (the f32 rounding of) the plane, then nudged.
                    2 | 3 => {
                        let (u, v) = (random.unit().abs(), random.unit().abs() * 0.5);
                        x = std::array::from_fn(|k| {
                            t[0][k] + u * (t[1][k] - t[0][k]) + v * (t[2][k] - t[0][k])
                        });
                        if round % 6 == 3 {
                            let axis = random.below(3) as usize;
                            x[axis] = step(x[axis], random.below(2) == 0);
                        }
                    }
                    // Sliver: the third corner one ulp off the first edge.
                    4 => {
                        t[2] = std::array::from_fn(|k| (t[0][k] + t[1][k]) * 0.5);
                        let axis = random.below(3) as usize;
                        t[2][axis] = step(t[2][axis], true);
                    }
                    // Mixed magnitudes: a near-zero coordinate difference.
                    5 => {
                        x[0] = step(t[0][0], true);
                    }
                    _ => {}
                }
                let flat: Vec<[f32; 3]> = t.iter().copied().chain([x]).collect();
                if !screen_domain(&flat) {
                    continue;
                }
                let side = certified_side(t, x);
                total += 1;
                // Below 2^-40 a generic determinant (~scale^3) is under the
                // absolute (underflow) term, so only larger scales count.
                if round % 6 == 0 && scale_exp >= -20 {
                    generic += 1;
                    generic_certified += usize::from(side != 0);
                }
                if side != 0 {
                    certified += 1;
                    assert_eq!(side, exact_side(t, x), "t {t:?} x {x:?}");
                }
            }
        }
        // Sanity: the screen decides nearly every generic case.
        eprintln!("certified {certified} of {total}; generic {generic_certified} of {generic}");
        assert!(generic_certified * 100 > generic * 99, "{generic_certified} of {generic}");
    }

    #[test]
    fn domain_excludes_subnormal_huge_and_non_finite() {
        assert!(screen_domain(&[[0.0, -0.0, 1.0], [DOMAIN_LIMIT, -DOMAIN_LIMIT, 1e-37]]));
        assert!(!screen_domain(&[[f32::MIN_POSITIVE / 2.0, 0.0, 0.0]]));
        assert!(!screen_domain(&[[DOMAIN_LIMIT.next_up(), 0.0, 0.0]]));
        assert!(!screen_domain(&[[f32::NAN, 0.0, 0.0]]));
        assert!(!screen_domain(&[[f32::INFINITY, 0.0, 0.0]]));
    }

    /// Screen plus exact fallback against the exact check, pair by pair:
    /// a certified pair must be an exact `None`. Returns (pairs, certified).
    fn check_pairs(mesh: &Mesh, pairs: impl Iterator<Item = [u32; 2]>) -> (usize, usize) {
        let exact = ExactTriangles::new(mesh);
        let corners =
            |t: u32| mesh.triangles()[t as usize].map(|v| mesh.vertices()[v as usize]);
        let (mut total, mut certified) = (0, 0);
        for [a, b] in pairs {
            total += 1;
            if certified_no_contact(corners(a), corners(b)) {
                certified += 1;
                assert_eq!(exact.test(a, b), None, "pair {a} {b}");
            }
            // The screen is symmetric in what it may certify.
            if certified_no_contact(corners(b), corners(a)) {
                assert_eq!(exact.test(a, b), None, "pair {b} {a}");
            }
        }
        (total, certified)
    }

    fn all_candidate_pairs(mesh: &Mesh) -> Vec<[u32; 2]> {
        let adjacency = TriangleAdjacency::new(mesh);
        let mut pairs = Vec::with_capacity(adjacency.pair_count());
        for index in 0..mesh.triangle_count() {
            adjacency.for_each_later_neighbor(index, |other| pairs.push([index as u32, other]));
        }
        assert_eq!(pairs.len(), adjacency.pair_count());
        pairs.extend(index_disjoint_box_pairs(mesh, usize::MAX).unwrap());
        pairs
    }

    fn offset_fixture(segments: u32, rings: u32, distance: f64) -> Mesh {
        use crate::offset::{MeshOffsetOptions, OffsetIntersectionPolicy, OffsetOperation};
        let sphere = crate::primitives::deformed_sphere(1.0, segments, rings).unwrap();
        crate::offset::offset_mesh(
            &sphere,
            OffsetOperation::Surface { distance },
            MeshOffsetOptions {
                intersections: OffsetIntersectionPolicy::Unchecked,
                ..Default::default()
            },
        )
        .unwrap()
        .mesh
    }

    /// The screen fixtures' offsets, embedded and self-intersecting.
    #[test]
    fn screened_pairs_are_exact_none_on_offset_fixtures() {
        for (segments, rings, distance) in
            [(24, 12, 0.01f64), (64, 32, 0.01), (64, 32, -0.3), (64, 32, -0.6), (48, 24, 0.5)]
        {
            let mesh = offset_fixture(segments, rings, distance);
            assert!(screen_domain(mesh.vertices()));
            let pairs = all_candidate_pairs(&mesh);
            let (total, certified) = check_pairs(&mesh, pairs.into_iter());
            eprintln!(
                "{segments}x{rings} at {distance}: {certified} of {total} pairs certified ({:.3}% uncertain)",
                100.0 * (total - certified) as f64 / total as f64
            );
            assert!(certified * 2 > total);
        }
    }

    /// Random soups on a small integer lattice: shared corners and edges by
    /// coordinates (not indices), touching and coplanar contacts, folds,
    /// coincident facets and degenerate triangles.
    #[test]
    fn screened_pairs_are_exact_none_on_lattice_soups() {
        let mut random = Random(0x1234_5678_9abc_def1);
        let (mut total, mut certified) = (0, 0);
        for soup in 0..400 {
            let side = 3 + (soup % 3) as u64;
            let scale = [1.0f32, 0.125, 1024.0, 3.0e-9][soup % 4];
            let mut vertices = Vec::new();
            let mut triangles = Vec::new();
            for _ in 0..24 {
                let base = vertices.len() as u32;
                for _ in 0..3 {
                    vertices.push(std::array::from_fn(|_| random.below(side) as f32 * scale));
                }
                triangles.push([base, base + 1, base + 2]);
            }
            let mesh = Mesh::new(vertices, triangles).unwrap();
            let count = mesh.triangle_count() as u32;
            let pairs = (0..count).flat_map(|a| (a + 1..count).map(move |b| [a, b]));
            let (t, c) = check_pairs(&mesh, pairs);
            total += t;
            certified += c;
        }
        eprintln!("lattice soups: {certified} of {total} pairs certified");
        assert!(certified > 0);
    }
}

#[cfg(test)]
mod profile {
    use super::*;
    use crate::offset_exact::{ExactTriangles, TriangleAdjacency, index_disjoint_box_pairs};
    use std::time::Instant;

    /// Certified fraction and host timing of the screen on a screen fixture
    /// (default Giant, 1152x1152, offset 0.01), against the exact tests.
    /// `OFFSET_PROFILE_SIZE=SEGMENTSxRINGS cargo test --profile correctness
    /// --lib offset_screen::profile -- --ignored --nocapture`.
    #[test]
    #[ignore = "Giant fixture: certified fraction and host timing, ~10 s"]
    fn giant_screen_profile() {
        let (segments, rings) = std::env::var("OFFSET_PROFILE_SIZE")
            .ok()
            .and_then(|size| {
                let (segments, rings) = size.split_once('x')?;
                Some((segments.parse().ok()?, rings.parse().ok()?))
            })
            .unwrap_or((1152u32, 1152u32));
        let sphere = crate::primitives::deformed_sphere(1.0, segments, rings).unwrap();
        let mesh = crate::offset::offset_mesh(
            &sphere,
            crate::offset::OffsetOperation::Surface { distance: 0.01 },
            crate::offset::MeshOffsetOptions {
                intersections: crate::offset::OffsetIntersectionPolicy::Unchecked,
                ..Default::default()
            },
        )
        .unwrap()
        .mesh;
        assert!(screen_domain(mesh.vertices()));
        let adjacency = TriangleAdjacency::new(&mesh);
        let mut adjacent = Vec::with_capacity(adjacency.pair_count());
        for index in 0..mesh.triangle_count() {
            adjacency.for_each_later_neighbor(index, |other| adjacent.push([index as u32, other]));
        }
        let boxes = index_disjoint_box_pairs(&mesh, usize::MAX).unwrap();
        let exact = ExactTriangles::new(&mesh);
        let corners =
            |t: u32| mesh.triangles()[t as usize].map(|v| mesh.vertices()[v as usize]);
        for (name, pairs) in [("index-adjacent", &adjacent), ("box", &boxes)] {
            let t = Instant::now();
            let uncertain: Vec<[u32; 2]> = pairs
                .iter()
                .copied()
                .filter(|&[a, b]| !certified_no_contact(corners(a), corners(b)))
                .collect();
            let t_screen = t.elapsed();
            let t = Instant::now();
            let all: Vec<_> = pairs.iter().filter_map(|&[a, b]| exact.test(a, b)).collect();
            let t_exact_all = t.elapsed();
            let t = Instant::now();
            let screened: Vec<_> = uncertain.iter().filter_map(|&[a, b]| exact.test(a, b)).collect();
            let t_exact_uncertain = t.elapsed();
            assert_eq!(all, screened);
            eprintln!(
                "{name}: {} pairs, {} uncertain ({:.4}%), {} contacts; single-thread host: screen {t_screen:?}, exact on all {t_exact_all:?}, exact on uncertain {t_exact_uncertain:?}",
                pairs.len(),
                uncertain.len(),
                100.0 * uncertain.len() as f64 / pairs.len().max(1) as f64,
                all.len()
            );
        }
    }
}
