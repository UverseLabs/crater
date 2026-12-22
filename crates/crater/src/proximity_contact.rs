//! Exact qualification of roundoff-scale gaps and positive contact thresholds.
//! Form transformed positions as sums of dyadics, before any affine addition
//! or witness interpolation can round two separated points onto one another.

use super::*;
use crate::exact::big::{BigInt as Int, ScaledInputs};

type Point = [Int; 3];
type Triangle = [Point; 3];

fn zero() -> Int { Int::zero() }
fn one() -> Int { Int::from_i128(1) }

fn sub(a: &Point, b: &Point) -> Point {
    std::array::from_fn(|i| a[i].sub_ref(&b[i]))
}

fn dot(a: &Point, b: &Point) -> Int {
    a[0].mul_ref(&b[0]) + a[1].mul_ref(&b[1]) + a[2].mul_ref(&b[2])
}

fn cross(a: &Point, b: &Point) -> Point {
    std::array::from_fn(|i| {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        a[j].mul_ref(&b[k]) - a[k].mul_ref(&b[j])
    })
}

#[derive(Clone)]
struct Ratio {
    num: Int,
    den: Int,
    exponent: i32,
}

fn compare_scaled(a: &Int, a_exp: i32, b: &Int, b_exp: i32) -> Ordering {
    let shift = a_exp - b_exp;
    let difference = if shift >= 0 {
        a.shl(shift as u32).sub_ref(b)
    } else {
        a.sub_ref(&b.shl((-shift) as u32))
    };
    difference.signum().cmp(&0)
}

impl Ratio {
    fn squared_tolerance(tolerance: f64) -> Self {
        let (mantissa, exponent, _) = crate::exact::big::decompose(tolerance).unwrap();
        let m = Int::from_i128(mantissa as i128);
        Self { num: m.mul_ref(&m), den: one(), exponent: 2 * exponent }
    }

    fn cmp(&self, rhs: &Self) -> Ordering {
        compare_scaled(&self.num.mul_ref(&rhs.den), self.exponent,
                       &rhs.num.mul_ref(&self.den), rhs.exponent)
    }

    /// Round a rational, or its square root, directly to binary64. Adjacent
    /// encodings have an exactly representable integer half-ULP midpoint in
    /// this comparison, including the zero/subnormal boundary.
    fn rounded(&self, sqrt: bool) -> f64 {
        if self.num.is_zero() { return 0.0; }
        let n = self.num.clone().abs();
        let cmp = |mantissa: u64, exponent: i32| {
            let mantissa = Int::from_i128(mantissa as i128);
            let (m, e) = if sqrt {
                (mantissa.mul_ref(&mantissa), exponent * 2)
            } else {
                (mantissa, exponent)
            };
            compare_scaled(&n, self.exponent, &self.den.mul_ref(&m), e)
        };
        // Positive finite encodings sort in numerical order. For f32
        // inputs/instances all possible output magnitudes fit binary64.
        let parts = |bits: u64| {
            let field = (bits >> 52) as i32;
            let frac = bits & ((1_u64 << 52) - 1);
            if field == 0 { (frac, -1074) } else { (frac | (1_u64 << 52), field - 1075) }
        };
        let mut lo = 0_u64;
        let mut hi = f64::INFINITY.to_bits();
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            let (m, e) = parts(mid);
            match cmp(m, e) {
                Ordering::Less => hi = mid,
                Ordering::Greater => lo = mid,
                Ordering::Equal => return f64::from_bits(mid).copysign(self.num.signum() as f64),
            }
        }
        let (m, e) = parts(lo);
        let midpoint = cmp(2*m + 1, e-1);
        let bits = if midpoint == Ordering::Greater || (midpoint == Ordering::Equal && hi % 2 == 0) { hi } else { lo };
        f64::from_bits(bits).copysign(self.num.signum() as f64)
    }
}

#[derive(Clone)]
struct Weights([Int; 3]);

impl Weights {
    fn from_barycentric(barycentric: [f64; 3]) -> Option<Self> {
        if !barycentric.iter().all(|w| w.is_finite() && *w >= 0.0)
            || !barycentric.iter().any(|w| *w > 0.0)
        {
            return None;
        }
        let scale = ScaledInputs::new(barycentric);
        Some(Self(barycentric.map(|w| scale.convert(w))))
    }

    fn vertex(i: usize) -> Self {
        Self(std::array::from_fn(|j| if j == i { one() } else { zero() }))
    }

    fn edge(i: usize, parameter: Int, denominator: &Int) -> Self {
        let mut w = [zero(), zero(), zero()];
        w[i] = denominator.sub_ref(&parameter);
        w[(i+1)%3] = parameter;
        Self(w)
    }

    fn face(u: Int, v: Int, den: &Int) -> Option<Self> {
        let first = den.sub_ref(&u).sub_ref(&v);
        if u.signum() < 0 || v.signum() < 0 || first.signum() < 0 {
            None
        } else {
            Some(Self([first, u, v]))
        }
    }

    fn homogeneous(&self, tri: &Triangle) -> (Point, Int) {
        let den = self.0[0].add_ref(&self.0[1]).add_ref(&self.0[2]);
        (std::array::from_fn(|k| self.0[0].mul_ref(&tri[0][k]) +
            self.0[1].mul_ref(&tri[1][k]) + self.0[2].mul_ref(&tri[2][k])), den)
    }
}

struct Geometry {
    triangles: [Triangle; 2],
    shift: i32,
}

impl Geometry {
    fn new(a: Triangle64, b: Triangle64, ta: Affine64, tb: Affine64) -> Self {
        let terms = [(a,ta),(b,tb)].map(|(tri,t)| {
            tri.vertices.map(|p| std::array::from_fn::<_, 3, _>(|i| [
                t.linear.x_axis[i] * p.x, t.linear.y_axis[i] * p.y,
                t.linear.z_axis[i] * p.z, t.translation[i],
            ]))
        });
        // Each product of two finite binary32 inputs is exact in binary64.
        let scale = ScaledInputs::new(terms.iter().flatten().flatten().flatten().copied());
        let triangles = terms.map(|tri| tri.map(|p| p.map(|v| {
            v.into_iter().map(|x| scale.convert(x)).fold(zero(), |a,b| a+b)
        })));
        Self { triangles, shift: scale.shift }
    }

    fn sample(&self, weights: [Weights; 2]) -> ExactPair {
        let (p, pd) = weights[0].homogeneous(&self.triangles[0]);
        let (q, qd) = weights[1].homogeneous(&self.triangles[1]);
        let delta = std::array::from_fn(|i| p[i].mul_ref(&qd) - q[i].mul_ref(&pd));
        let den = pd.mul_ref(&qd);
        ExactPair { squared: Ratio {
            num: dot(&delta,&delta), den: den.mul_ref(&den), exponent: 2*self.shift,
        }, weights }
    }

    fn nearest(&self) -> ExactPair {
        let mut best = self.sample([Weights::vertex(0), Weights::vertex(0)]);
        if best.squared.num.is_zero() { return best; }
        for side in 0..2 {
            let a = &self.triangles[side];
            let b = &self.triangles[1-side];
            let e1 = sub(&b[1],&b[0]);
            let e2 = sub(&b[2],&b[0]);
            let normal = cross(&e1,&e2);
            let n2 = dot(&normal,&normal);
            for i in 0..3 {
                let p = &a[i];
                let offset = sub(p,&b[0]);
                let direction = sub(&a[(i+1)%3],p);
                // Exact segment/face intersection, including endpoint hits.
                let h = cross(&direction,&e2);
                let det = dot(&e1,&h);
                if !det.is_zero() {
                    let q = cross(&offset,&e1);
                    let positive = |x: Int| if det.signum() < 0 { -x } else { x };
                    let d = det.clone().abs();
                    let t = positive(dot(&e2,&q));
                    if t.signum() >= 0 && d.sub_ref(&t).signum() >= 0
                        && let Some(face) = Weights::face(positive(dot(&offset,&h)), positive(dot(&direction,&q)), &d)
                    {
                        let mut w = [Weights::edge(i,t,&d), face];
                        w.swap(0,side);
                        return self.sample(w);
                    }
                }
                let mut consider = |other: Weights| {
                    let mut w = [Weights::vertex(i),other];
                    w.swap(0,side);
                    let candidate = self.sample(w);
                    if candidate.squared.cmp(&best.squared) == Ordering::Less { best = candidate; }
                };
                if !n2.is_zero()
                    && let Some(face) = Weights::face(dot(&cross(&offset,&e2),&normal),
                                                       dot(&cross(&e1,&offset),&normal), &n2)
                {
                    consider(face);
                }
                // Closest points on closed segments cover vertex/vertex,
                // boundary projections and exactly degenerate triangles.
                for j in 0..3 {
                    let e = sub(&b[(j+1)%3],&b[j]);
                    let length = dot(&e,&e);
                    let projection = dot(&sub(p,&b[j]),&e);
                    if projection.signum() <= 0 {
                        consider(Weights::vertex(j));
                    } else if length.sub_ref(&projection).signum() <= 0 {
                        consider(Weights::vertex((j+1)%3));
                    } else {
                        consider(Weights::edge(j,projection,&length));
                    }
                }
                if best.squared.num.is_zero() { return best; }
            }
        }
        let [a,b] = &self.triangles;
        // A remaining minimum can only be interior to two nonparallel
        // edges. Parallel minima have an equally close projected endpoint.
        for i in 0..3 {
            let u = sub(&a[(i+1)%3],&a[i]);
            let uu = dot(&u,&u);
            for j in 0..3 {
                let v = sub(&b[(j+1)%3],&b[j]);
                let uv = dot(&u,&v);
                let vv = dot(&v,&v);
                let den = uu.mul_ref(&vv) - uv.mul_ref(&uv);
                if den.signum() <= 0 { continue; }
                let delta = sub(&a[i],&b[j]);
                let pu = dot(&u,&delta);
                let pv = dot(&v,&delta);
                let s = uv.mul_ref(&pv) - vv.mul_ref(&pu);
                let t = uu.mul_ref(&pv) - uv.mul_ref(&pu);
                if s.signum() > 0 && t.signum() > 0 &&
                    den.sub_ref(&s).signum() > 0 && den.sub_ref(&t).signum() > 0 {
                    let candidate = self.sample([Weights::edge(i,s,&den),Weights::edge(j,t,&den)]);
                    if candidate.squared.cmp(&best.squared) == Ordering::Less { best = candidate; }
                }
            }
        }
        best
    }
}

struct ExactPair {
    squared: Ratio,
    weights: [Weights; 2],
}

impl ExactPair {
    fn witness(&self, geom: &Geometry, side: usize, triangle: u32) -> SurfaceWitness {
        let (p, den) = self.weights[side].homogeneous(&geom.triangles[side]);
        let rounded = |num: Int, exponent| Ratio { num, den: den.clone(), exponent }.rounded(false);
        SurfaceWitness {
            triangle,
            position: p.map(|x| rounded(x,geom.shift)),
            barycentric: self.weights[side].0.clone().map(|x| rounded(x,0)),
        }
    }
}

/// Outward-round each affine operation separately. Opposite-signed products
/// may cancel before translation; rounding only the final endpoints would
/// not enclose the unrounded affine image used by the exact feature tests.
fn affine_bounds(t: Affine64, b: Bounds64, origin: DVec3) -> Bounds64 {
    let translation = t.translation - origin;
    let mut out = Bounds64 { minimum: translation, maximum: translation };
    for axis in 0..3 {
        if origin[axis] != 0.0 && t.translation[axis] != origin[axis] {
            out.minimum[axis] = translation[axis].next_down();
            out.maximum[axis] = translation[axis].next_up();
        }
    }
    if t.linear == DMat3::IDENTITY {
        if t.translation == origin { return b; }
        for axis in 0..3 {
            if t.translation[axis] == origin[axis] {
                out.minimum[axis] = b.minimum[axis];
                out.maximum[axis] = b.maximum[axis];
            } else {
                out.minimum[axis] = (out.minimum[axis] + b.minimum[axis]).next_down();
                out.maximum[axis] = (out.maximum[axis] + b.maximum[axis]).next_up();
            }
        }
        return out;
    }
    let columns = [t.linear.x_axis,t.linear.y_axis,t.linear.z_axis];
    for (axis,col) in columns.into_iter().enumerate() {
        let x0 = col*b.minimum[axis];
        let x1 = col*b.maximum[axis];
        let product = Bounds64 { minimum:x0.min(x1), maximum:x0.max(x1) }.outward();
        out = Bounds64 { minimum:out.minimum+product.minimum, maximum:out.maximum+product.maximum }.outward();
    }
    out
}

/// Visit pairs whose exact affine node boxes may be as close as the current
/// squared upper bound. The visitor may tighten it or stop the traversal.
fn visit_candidates(
    a: ProximityInstance<'_>, b: ProximityInstance<'_>, mode: ProximityBroadPhase,
    upper: &mut f64, node_tests: &mut usize,
    mut visit: impl FnMut(Triangle64, Triangle64, &mut f64) -> bool,
) -> ProximityResult<bool> {
    if mode == ProximityBroadPhase::CompletePairs {
        for &left in a.prepared.triangles.iter() {
            for &right in b.prepared.triangles.iter() {
                if !visit(left, right, upper) { return Ok(false); }
            }
        }
        return Ok(true);
    }
    let origin = a.transform.translation.min(b.transform.translation);
    // At most three pending siblings per level of a balanced u32 tree.
    let mut stack = try_vec_with_capacity(128, "exact proximity traversal")?;
    stack.push((a.prepared.root, b.prepared.root));
    while let Some((ia, ib)) = stack.pop() {
        *node_tests = node_tests.saturating_add(1);
        let na = a.prepared.nodes[ia as usize];
        let nb = b.prepared.nodes[ib as usize];
        let ba = affine_bounds(a.transform, na.bounds, origin);
        let bb = affine_bounds(b.transform, nb.bounds, origin);
        if ba.squared_distance_lower(bb) > *upper { continue; }
        match (na.is_leaf(), nb.is_leaf()) {
            (true, true) => {
                for &left in &a.prepared.triangles[na.start as usize..(na.start+na.count) as usize] {
                    for &right in &b.prepared.triangles[nb.start as usize..(nb.start+nb.count) as usize] {
                        if !visit(left, right, upper) { return Ok(false); }
                    }
                }
            }
            (true, false) => stack.extend([(ia, nb.left), (ia, nb.right)]),
            (false, true) => stack.extend([(na.left, ib), (na.right, ib)]),
            (false, false) => stack.extend([(na.left, nb.left), (na.left, nb.right), (na.right, nb.left), (na.right, nb.right)]),
        }
    }
    Ok(true)
}

/// When the affine vertex envelopes span the seed gap, even its leading
/// bits may be determined by coordinate rounding. This precision decision
/// is independent of the caller's contact tolerance.
pub(super) fn gap_within_affine_roundoff(
    a: ProximityInstance<'_>, b: ProximityInstance<'_>, left: Triangle64, right: Triangle64, squared: f64,
) -> bool {
    if a.transform.linear == DMat3::IDENTITY && b.transform.linear == DMat3::IDENTITY
        && a.transform.translation == b.transform.translation
    {
        return false;
    }
    let origin = a.transform.translation.min(b.transform.translation);
    let width = |t: Affine64, tri: Triangle64| {
        if t.linear == DMat3::IDENTITY && t.translation == origin { return DVec3::ZERO; }
        tri.vertices.into_iter().fold(DVec3::ZERO, |result, p| {
            let point = affine_bounds(t, Bounds64 { minimum: p, maximum: p }, origin);
            result.max(point.maximum - point.minimum)
        })
    };
    let uncertainty = width(a.transform, left) + width(b.transform, right);
    squared <= squared_distance_upper(uncertainty, DVec3::ZERO)
}

/// One feasible point pair proves contact-like status. Separation requires
/// a lower bound for every region, including survivors of BVH pruning.
pub(super) fn positive_threshold_relation(
    a: ProximityInstance<'_>, b: ProximityInstance<'_>, seed: PairCandidate,
    mode: ProximityBroadPhase, distance: f64, tolerance: f64, node_tests: &mut usize, pair_tests: &mut usize,
) -> ProximityResult<UnsignedSurfaceRelation> {
    let threshold = std::cell::OnceCell::new();
    let exact_threshold = || threshold.get_or_init(|| Ratio::squared_tolerance(tolerance));
    if distance <= tolerance
        && let (Some(wa), Some(wb)) = (
            Weights::from_barycentric(seed.barycentric_a),
            Weights::from_barycentric(seed.barycentric_b),
        )
    {
        let geometry = Geometry::new(triangle_by_source_index(a.prepared, seed.triangle_a),
                                     triangle_by_source_index(b.prepared, seed.triangle_b), a.transform, b.transform);
        if geometry.sample([wa, wb]).squared.cmp(exact_threshold()) != Ordering::Greater {
            return Ok(UnsignedSurfaceRelation::ContactOrOverlap);
        }
    }
    let mut upper = (tolerance * tolerance).next_up();
    let origin = a.transform.translation.min(b.transform.translation);
    let separated = visit_candidates(a, b, mode, &mut upper, node_tests, |left, right, limit| {
        let left_bounds = affine_bounds(a.transform, left.bounds, origin);
        let right_bounds = affine_bounds(b.transform, right.bounds, origin);
        if left_bounds.squared_distance_lower(right_bounds) > *limit { return true; }
        *pair_tests = pair_tests.saturating_add(1);
        let geom = Geometry::new(left, right, a.transform, b.transform);
        geom.nearest().squared.cmp(exact_threshold()) == Ordering::Greater
    })?;
    Ok(if separated { UnsignedSurfaceRelation::Separated } else { UnsignedSurfaceRelation::ContactOrOverlap })
}

/// Enclose the projection of the exact transformed triangle along an arbitrary
/// finite direction. Each vertex uses the same common-origin enclosure as the
/// BVH. Linear projection attains its extrema at vertices.
fn projection_interval(
    tri: Triangle64, transform: Affine64, origin: DVec3, direction: DVec3,
) -> (f64, f64) {
    let mut minimum = f64::INFINITY;
    let mut maximum = f64::NEG_INFINITY;
    for vertex in tri.vertices {
        let bounds = affine_bounds(transform, Bounds64 { minimum: vertex, maximum: vertex }, origin);
        let mut low = 0.0;
        let mut high = 0.0;
        for i in 0..3 {
            let (a, b) = if direction[i] >= 0.0 {
                (bounds.minimum[i], bounds.maximum[i])
            } else {
                (bounds.maximum[i], bounds.minimum[i])
            };
            low = (low + (a * direction[i]).next_down()).next_down();
            high = (high + (b * direction[i]).next_up()).next_up();
        }
        minimum = minimum.min(low);
        maximum = maximum.max(high);
    }
    (minimum, maximum)
}

struct ProjectionFilter {
    direction: DVec3,
    norm_squared_upper: f64,
}

impl ProjectionFilter {
    fn new(seed: PairCandidate) -> Option<Self> {
        let difference = seed.local_a - seed.local_b;
        let direction = difference / difference.abs().max_element();
        if !direction.is_finite() { return None; }
        let norm_squared_upper = squared_distance_upper(direction, DVec3::ZERO);
        Some(Self { direction, norm_squared_upper })
    }

    fn excludes(&self, a: (f64, f64), b: (f64, f64), squared_upper: f64) -> bool {
        let gap = (a.0 - b.1).max(b.0 - a.1).next_down();
        gap > 0.0 && (gap * gap).next_down() > (squared_upper * self.norm_squared_upper).next_up()
    }

    fn excludes_pair(
        &self, left: Triangle64, right: Triangle64, a: Affine64, b: Affine64,
        origin: DVec3, squared_upper: f64,
    ) -> bool {
        let pa = projection_interval(left, a, origin, self.direction);
        let pb = projection_interval(right, b, origin, self.direction);
        self.excludes(pa, pb, squared_upper)
    }
}

pub(super) fn refine<const EXACT_METRIC: bool>(
    a: ProximityInstance<'_>, b: ProximityInstance<'_>, options: ProximityOptions,
    seed: PairCandidate, mut node_pair_tests: usize, mut triangle_pair_tests: usize,
) -> ProximityResult<MeshProximity> {
    let mut ids = (seed.triangle_a,seed.triangle_b);
    let mut geom = Geometry::new(triangle_by_source_index(a.prepared,ids.0),
        triangle_by_source_index(b.prepared,ids.1),a.transform,b.transform);
    if EXACT_METRIC {
        triangle_pair_tests = triangle_pair_tests.saturating_add(1);
    }
    let mut best = geom.nearest();
    // Preserve an established feature tie only when its exact normalized
    // weights attain the exact minimum of the seed triangle pair.
    let mut retained_seed_weights = false;
    if !EXACT_METRIC && let (Some(wa), Some(wb)) = (
            Weights::from_barycentric(seed.barycentric_a),
            Weights::from_barycentric(seed.barycentric_b),
        )
    {
        let previous = geom.sample([wa, wb]);
        if previous.squared.cmp(&best.squared) == Ordering::Equal {
            best = previous;
            retained_seed_weights = true;
        }
    }
    let mut upper = best.squared.rounded(false).next_up();
    let seed_ids = ids;
    let search = !(ids == (0, 0) && best.squared.num.is_zero());
    let origin = a.transform.translation.min(b.transform.translation);
    let projection = if EXACT_METRIC && options.broad_phase == ProximityBroadPhase::Bvh {
        ProjectionFilter::new(seed)
    } else {
        None
    };
    let common_a = Affine64 { linear: a.transform.linear, translation: a.transform.translation - origin };
    let common_b = Affine64 { linear: b.transform.linear, translation: b.transform.translation - origin };
    let mut consider = |left: Triangle64, right: Triangle64, upper: &mut f64| {
        let key = (left.index,right.index);
        if key == seed_ids || (best.squared.num.is_zero() && key >= ids) { return; }
        if EXACT_METRIC && options.broad_phase == ProximityBroadPhase::Bvh {
            let a_box = affine_bounds(a.transform, vertex_bounds(left.vertices), origin);
            let b_box = affine_bounds(b.transform, vertex_bounds(right.vertices), origin);
            if a_box.squared_distance_lower(b_box) > *upper { return; }
            let rejects = |filter: &ProjectionFilter| {
                filter.excludes_pair(left, right, a.transform, b.transform, origin, *upper)
            };
            if projection.as_ref().is_some_and(rejects) { return; }
            // The approximate pair supplies only a direction. Re-evaluate the
            // exact affine vertex intervals along it before excluding the pair.
            triangle_pair_tests = triangle_pair_tests.saturating_add(1);
            let local = triangle_pair_distance(left, right, common_a, common_b, false);
            if ProjectionFilter::new(local).as_ref().is_some_and(rejects) { return; }
        }
        triangle_pair_tests = triangle_pair_tests.saturating_add(1);
        let candidate_geom = Geometry::new(left,right,a.transform,b.transform);
        let candidate = candidate_geom.nearest();
        if candidate.squared.cmp(&best.squared).then_with(|| key.cmp(&ids)) == Ordering::Less {
            *upper = candidate.squared.rounded(false).next_up();
            ids = key;
            retained_seed_weights = false;
            best = candidate;
            geom = candidate_geom;
        }
    };
    if search {
        visit_candidates(a, b, options.broad_phase, &mut upper, &mut node_pair_tests, |left, right, bound| {
            consider(left, right, bound);
            true
        })?;
    }
    let distance = best.squared.rounded(true);
    let squared_distance = if EXACT_METRIC { best.squared.rounded(false) } else { distance * distance };
    let tol = options.contact_tolerance();
    let relation = if tol == 0.0 {
        if best.squared.num.is_zero() { UnsignedSurfaceRelation::ContactOrOverlap } else { UnsignedSurfaceRelation::Separated }
    } else {
        let threshold = Ratio::squared_tolerance(tol);
        if best.squared.cmp(&threshold) == Ordering::Greater { UnsignedSurfaceRelation::Separated } else { UnsignedSurfaceRelation::ContactOrOverlap }
    };
    let mut witness_a = best.witness(&geom, 0, ids.0);
    let mut witness_b = best.witness(&geom, 1, ids.1);
    if retained_seed_weights {
        // A dyadic zero has no sign. Preserve the public bit pattern when the
        // original weights already locate this exact shared surface point.
        for (witness, original) in [
            (&mut witness_a, seed.barycentric_a),
            (&mut witness_b, seed.barycentric_b),
        ] {
            for (weight, old) in witness.barycentric.iter_mut().zip(original) {
                if old == 0.0 {
                    *weight = old;
                }
            }
        }
    }
    Ok(MeshProximity {
        distance, squared_distance, relation, broad_phase:options.broad_phase,
        witness_a, witness_b,
        triangle_pair_tests, node_pair_tests,
    })
}
