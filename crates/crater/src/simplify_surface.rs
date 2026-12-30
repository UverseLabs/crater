//! Opt-in simplification for fitted surfaces.
//!
//! A closed patch owns only vertices with no neighbor in a later patch.
//! Thus no edge, and no triangle, has movable corners in two different
//! patches. Each patch may plan a sequence of contractions independently.
//! Commit a prefix of every sequence, retaining source slots until emission.
//! The choice of prefixes and the order of replay do not depend on workers.

use super::*;
use rayon::prelude::*;

#[path = "simplify_embedding.rs"]
mod embedding;

const EXTERIOR: u32 = 1 << 31;
const NONE: u32 = u32::MAX;
const MAX_PATCH: usize = 8192;
const BINS: usize = 2048;

pub(super) fn simplify(mesh: &Mesh, target: SimplifyTarget) -> Result<MeshSimplifyResult> {
    let (options, count) = resolve(mesh, target)?;
    simplify_with_links(mesh, options, count, None)
}

pub(crate) fn resolve(
    mesh: &Mesh,
    target: SimplifyTarget,
) -> Result<(MeshSimplifyOptions, Option<usize>)> {
    let options = MeshSimplifyOptions {
        target,
        placement: SimplifyPlacement::Unconstrained,
        ..MeshSimplifyOptions::default()
    };
    validate_public_id_capacity(mesh.vertex_count(), mesh.triangle_count())?;
    if mesh.vertex_count() == 0 {
        return Err(Error::EmptyVertices);
    }
    if mesh.triangle_count() == 0 {
        return Err(Error::EmptyTriangles);
    }
    let target = validate_and_resolve_target(mesh, options)?;
    let remove = mesh.triangle_count() - target;
    // A closed interior step removes two triangles. Let the ordinary
    // simplifier report a partial result or preserve unusual constraints.
    let eligible = mesh.vertex_count() < EXTERIOR as usize
        && remove >= 2
        && remove.is_multiple_of(2)
        && remove / 2 <= mesh.vertex_count().saturating_sub(4)
        && mesh.triangle_materials().is_none_or(|materials| {
            materials.iter().all(|&id| id == materials[0])
        });
    Ok((options, eligible.then_some(target)))
}

pub(crate) fn simplify_with_links(
    mesh: &Mesh,
    options: MeshSimplifyOptions,
    count: Option<usize>,
    links: Option<FirstPass<'_>>,
) -> Result<MeshSimplifyResult> {
    let parallel = parallel_setup(mesh);
    let result = if let Some(target) = count
        && let Some(result) = run_fit(mesh, target, links, parallel)?
    {
        result
    } else {
        simplify_mesh(mesh, options)?
    };
    // An odd reduction can also reach the greedy fallback. Check its
    // actual output, even when it stopped short of the requested count.
    if result.report.accepted_collapses == 0
        || !result.report.topology_before.is_closed_manifold()
        || (result.report.topology_after.is_closed_manifold()
            && embedding::preserves(mesh, &result, parallel))
    {
        return Ok(result);
    }
    let target = result.report.requested_triangle_count;
    // A topology-preserving step may still penetrate a nearby sheet.
    // Retry with the regular edge-constrained order and check the
    // actual rounded result. Never expose either rejected placement.
    drop(result);
    let retry = simplify_mesh(mesh, MeshSimplifyOptions {
        placement: SimplifyPlacement::EdgeConstrained,
        ..options
    })?;
    if retry.report.accepted_collapses != 0
        && retry.report.topology_after.is_closed_manifold()
        && embedding::preserves(mesh, &retry, parallel)
    {
        return Ok(retry);
    }
    // No safe schedule was found. Report an unchanged mesh rather
    // than a completed reduction or a new input-validation failure.
    drop(retry);
    let mut unchanged = simplify_mesh(mesh, MeshSimplifyOptions {
        target: SimplifyTarget::TriangleCount(mesh.triangle_count()),
        compact_unreferenced_vertices: false,
        ..options
    })?;
    // Even a zero-step emission can normalize attribute directions.
    // Keep the input channels and unreferenced vertices exactly as given.
    unchanged.mesh = mesh.clone();
    unchanged.report.requested_triangle_count = target;
    unchanged.report.stop_reason = SimplifyStopReason::NoLegalCollapse;
    Ok(unchanged)
}

// One pool visit covers setup, planning, fitting and emission.
// Keep the fallback on the calling thread, including nested calls.
fn run_fit(
    mesh: &Mesh,
    target: usize,
    links: Option<FirstPass<'_>>,
    parallel: bool,
) -> Result<Option<MeshSimplifyResult>> {
    if parallel {
        rayon::scope(|_| fit_surface(mesh, target, links, true))
    } else {
        fit_surface(mesh, target, links, false)
    }
}

#[inline]
fn precise(p: [f32; 3]) -> DVec3 {
    DVec3::from_array(p.map(f64::from))
}

/// Each cross product uses differences of finite f32 coordinates. Its
/// squared length fits in f64, even for subnormal coordinates. The product
/// of two squared lengths need not fit. Take each length first.
#[inline]
fn normal_scale(a: DVec3, b: DVec3) -> f64 {
    a.length() * b.length()
}

#[inline]
fn opposing_fans(a: DVec3, b: DVec3) -> bool {
    let dot = a.dot(b);
    dot < 0.0 && -dot > std::f64::consts::FRAC_1_SQRT_2 * normal_scale(a, b)
}

#[test]
fn opposing_fan_angles_are_independent_of_coordinate_exponent() {
    for scale in [f32::from_bits(1), 2.0_f64.powi(-140) as f32, 1.0, 2.0_f32.powi(127), f32::MAX] {
        let x = precise([scale, 0.0, 0.0]);
        let y = precise([0.0, scale, 0.0]);
        let z = precise([0.0, 0.0, scale]);
        let face = x.cross(y);
        let opposite = y.cross(x);
        let other = x.cross(z);
        let norm = normal_scale(face, opposite);
        assert!(norm > 0.0 && norm.is_finite());
        assert!(opposing_fans(face, opposite));
        assert!(opposing_fans(face, opposite + 0.25 * other));
        assert!(!opposing_fans(face, opposite + 2.0 * other));
        assert!(!opposing_fans(face, face));
        assert!(!opposing_fans(face, other));
    }
}

#[derive(Clone, Copy)]
struct Wedge {
    left: u32,
    right: u32,
    face: u32,
}

#[derive(Clone)]
struct Adjacency {
    offsets: Vec<usize>,
    wedges: Vec<Wedge>,
}

impl Adjacency {
    /// Count into the ends of the rows, then fill backwards. This retains
    /// source order without an additional cursor or a sort per vertex.
    fn build(
        vertex_count: usize,
        faces: impl DoubleEndedIterator<Item = (u32, [u32; 3])> + Clone,
    ) -> Option<Self> {
        let mut offsets = vec![0_usize; vertex_count + 1];
        for (_, [a, b, c]) in faces.clone() {
            if a == b || b == c || c == a {
                return None;
            }
            for v in [a, b, c] {
                offsets[v as usize] += 1;
            }
        }
        let mut total = 0;
        for offset in &mut offsets {
            total += *offset;
            *offset = total;
        }
        let mut wedges = vec![Wedge { left: 0, right: 0, face: 0 }; total];
        for (face, [a, b, c]) in faces.rev() {
            for (id, left, right) in [(a, b, c), (b, c, a), (c, a, b)] {
                let cursor = &mut offsets[id as usize];
                *cursor -= 1;
                wedges[*cursor] = Wedge { left, right, face };
            }
        }
        Some(Self { offsets, wedges })
    }

    fn source(mesh: &Mesh) -> Option<Self> {
        let faces = mesh.triangles().iter().enumerate().map(|(i, &t)| (i as u32, t));
        Self::build(mesh.vertex_count(), faces)
    }

    fn remaining(n: usize, triangles: &[TriangleState]) -> Option<Self> {
        let active = triangles.iter().filter(|t| t.active).map(|t| (t.source, t.indices));
        Self::build(n, active)
    }

    #[inline]
    fn row(&self, v: usize) -> &[Wedge] {
        &self.wedges[self.offsets[v]..self.offsets[v + 1]]
    }
}

/// Successor lookup is a function, even on a duplicate start. Its first
/// return to the start after exactly the row length therefore proves all
/// starts distinct and the link a single, consistently oriented cycle.
/// A cycle of length two could be a duplicated triangle.
fn closed_fan(wedges: &[Wedge]) -> bool {
    if wedges.len() < 3 {
        return false;
    }
    let start = wedges[0].left;
    let mut current = start;
    if wedges.len() <= 16 {
        for i in 0..wedges.len() {
            let Some(wedge) = wedges.iter().find(|w| w.left == current) else {
                return false;
            };
            current = wedge.right;
            if current == start {
                return i + 1 == wedges.len();
            }
        }
    } else {
        let mut sorted: Vec<_> = wedges.iter().map(|w| (w.left, w.right)).collect();
        sorted.sort_unstable();
        for i in 0..wedges.len() {
            let Ok(index) = sorted.binary_search_by_key(&current, |&(left, _)| left) else {
                return false;
            };
            current = sorted[index].1;
            if current == start {
                return i + 1 == wedges.len();
            }
        }
    }
    false
}

fn spread(mut n: u32) -> u32 {
    n = (n | (n << 16)) & 0x0300_00ff;
    n = (n | (n << 8)) & 0x0300_f00f;
    n = (n | (n << 4)) & 0x030c_30c3;
    (n | (n << 2)) & 0x0924_9249
}

fn position_bits(position: [f32; 3]) -> [u32; 3] {
    position.map(|v| if v == 0.0 { 0 } else { v.to_bits() })
}

/// Coincident positions must have the same Morton code. Use the code
/// only to group them, and compare the actual coordinates within a cell.
fn spatial_order(mesh: &Mesh, width: usize, parallel: bool) -> Option<Vec<u32>> {
    if mesh.vertex_count() <= width {
        let mut distinct = crate::fast_hash::fast_map_with_capacity(mesh.vertex_count());
        for &p in mesh.vertices() {
            if distinct.insert(position_bits(p), ()).is_some() {
                return None;
            }
        }
        return Some((0..mesh.vertex_count() as u32).collect());
    }

    let mut lo = DVec3::splat(f64::INFINITY);
    let mut hi = DVec3::splat(f64::NEG_INFINITY);
    for &p in mesh.vertices() {
        lo = lo.min(precise(p));
        hi = hi.max(precise(p));
    }
    let extent = (hi - lo).max_element();
    if extent == 0.0 {
        return None;
    }
    let scale = 1023.0 / extent;
    let key = |(id, &p): (usize, &[f32; 3])| {
        let c = ((precise(p) - lo) * scale).as_uvec3();
        let code = spread(c.x) | (spread(c.y) << 1) | (spread(c.z) << 2);
        (code, id as u32)
    };
    let keys = if parallel {
        let mut keys: Vec<_> = mesh.vertices().par_iter().enumerate().map(key).collect();
        keys.par_sort_unstable();
        keys
    } else {
        let mut keys: Vec<_> = mesh.vertices().iter().enumerate().map(key).collect();
        keys.sort_unstable();
        keys
    };
    for cell in keys.chunk_by(|a, b| a.0 == b.0) {
        if cell.len() <= 8 {
            for (i, &(_, a)) in cell.iter().enumerate().skip(1) {
                if cell[..i].iter().any(|&(_, b)| mesh.vertices()[a as usize] == mesh.vertices()[b as usize]) {
                    return None;
                }
            }
        } else {
            let mut distinct = crate::fast_hash::fast_map_with_capacity(cell.len());
            for &(_, v) in cell {
                if distinct.insert(position_bits(mesh.vertices()[v as usize]), ()).is_some() {
                    return None;
                }
            }
        }
    }
    Some(keys.into_iter().map(|(_, id)| id).collect())
}

/// The two quadrics have different roles. Weight by the fourth root of area
/// for placement so that a very narrow source strip still affects the fit.
/// Preserve the ordinary area-weighted source planes for the public errors.
fn checked_vertices(
    mesh: &Mesh,
    rows: &Adjacency,
    parallel: bool,
    links: Option<FirstPass<'_>>,
) -> Option<(Vec<VertexState>, Vec<Quadric>)> {
    let valid_link = |v: usize| links.is_some() || closed_fan(rows.row(v));
    let plane = |index: usize| {
        let [a, b, c] = mesh.triangles()[index];
        let p = dposition(mesh, a);
        let cross = (dposition(mesh, b) - p).cross(dposition(mesh, c) - p);
        let length = cross.length();
        if length == 0.0 {
            // The concurrent source scan will reject this face.
            return (Quadric::default(), Quadric::default());
        }
        let normal = cross / length;
        let offset = -normal.dot(p);
        (
            Quadric::plane(normal, offset, length.sqrt().sqrt()),
            Quadric::plane(normal, offset, length * 0.5),
        )
    };
    if !parallel {
        if links.is_none() && !(0..mesh.vertex_count()).all(valid_link) {
            return None;
        }
        let mut vertices = make_vertices(mesh);
        let mut metrics = vec![Quadric::default(); mesh.vertex_count()];
        for (index, &face) in mesh.triangles().iter().enumerate() {
            let (cost, area) = plane(index);
            for id in face {
                let v = id as usize;
                vertices[v].quadric = vertices[v].quadric + cost;
                metrics[v] = metrics[v] + area;
            }
        }
        return Some((vertices, metrics));
    }

    // The rows retain face order, so both sums match the sequential scatter.
    let gather = |v: usize| {
        let row = rows.row(v);
        let mut quadric = Quadric::default();
        let mut metric = Quadric::default();
        for w in row {
            let (cost, area) = plane(w.face as usize);
            quadric = quadric + cost;
            metric = metric + area;
        }
        (VertexState {
            position: precise(mesh.vertices()[v]),
            version: 0,
            active: valid_link(v),
            quadric,
            provenance_node: v,
        }, metric)
    };
    let (vertices, metrics): (Vec<_>, Vec<_>) = (0..mesh.vertex_count())
        .into_par_iter().with_min_len(256).map(gather).unzip();
    (links.is_some() || vertices.iter().all(|v| v.active)).then_some((vertices, metrics))
}

/// The input links prove all edge and fan counts. The link condition
/// preserves that proof, including the absence of unreferenced vertices.
/// Evaluate the public degeneracy test and ordered volume exactly as in
/// the general report. Source preflight also checks the simplifier's own
/// degeneracy guard. A failure causes the general policy to run instead.
fn closed_report(mesh: &Mesh, parallel: bool, source: bool) -> (TopologyReport, (f64, f64)) {
    let mut result = TopologyReport {
        vertex_count: mesh.vertex_count(),
        triangle_count: mesh.triangle_count(),
        ..TopologyReport::default()
    };
    let terms = |&tri: &[u32; 3]| {
        let points = tri.map(|id| dposition(mesh, id));
        let [a, b, c] = points;
        let bad = !well_shaped_source_face(a, b, c)
            && (crate::topology::triangle_is_degenerate(mesh, tri)
                || (source && triangle_is_degenerate(points)));
        let area = (b - a).cross(c - a).length() * 0.5;
        let volume = a.dot(b.cross(c)) / 6.0;
        // Area is a nonnegative finite length for all finite f32 inputs.
        // Its sign can carry the predicate (including negative zero) in
        // the same two words previously used for (bad, volume).
        (if bad { -area } else { area }, volume)
    };
    let (mut area, mut volume) = (0.0, 0.0);
    let mut append = |[a, b, c]: [u32; 3], (marked, raw): (f64, f64)| {
        result.degenerate_triangles += usize::from(marked.is_sign_negative());
        area += marked.abs();
        volume += raw;
        // Topology rotates the minimum vertex to the front. The geometric
        // volume uses the original order, which can round differently.
        result.signed_volume += if a <= b && a <= c {
            raw
        } else {
            crate::topology::triangle_volume_term(mesh, a, b, c)
        };
    };
    if parallel {
        let all: Vec<_> = mesh.triangles().par_iter().with_min_len(1024).map(terms).collect();
        for (&tri, values) in mesh.triangles().iter().zip(all) {
            append(tri, values);
        }
    } else {
        for tri in mesh.triangles() {
            append(*tri, terms(tri));
        }
    }
    (result, (area, volume))
}

const SHAPE: f64 = 0.17;

// The first partition and its link certificate depend only on the source.
// Budget-specific decisions begin after this partition is prepared.
#[derive(Clone, Copy)]
struct FitPolicy {
    crease_shape: f64,
    smooth_shape: f64,
    plane_spread: f64,
    relative_shape: f64,
    edge_penalty: f64,
    normalize: bool,
    fit_cone: f64,
    crease_limit: f64,
    tangent_step: f64,
    height_step: f64,
    integral_step: f64,
    fit_single: bool,
    improve_shape: bool,
}

const STANDARD_FIT: FitPolicy = FitPolicy {
    crease_shape: SHAPE,
    smooth_shape: SHAPE,
    plane_spread: 0.04,
    relative_shape: 0.5,
    edge_penalty: 0.0,
    normalize: false,
    fit_cone: 0.8,
    crease_limit: 0.85,
    tangent_step: 1.0,
    height_step: 0.78,
    integral_step: 0.95,
    fit_single: false,
    improve_shape: false,
};

// For a regular multi-patch reduction, discourage long contractions
// and relax the tangent positions of the surviving triangles.
const FINE_FIT: FitPolicy = FitPolicy {
    smooth_shape: 0.34,
    relative_shape: 0.72,
    plane_spread: 0.02,
    edge_penalty: 0.04,
    normalize: true,
    improve_shape: true,
    ..STANDARD_FIT
};

const LARGE_CUT: FitPolicy = FitPolicy {
    crease_shape: 0.09,
    smooth_shape: 0.1,
    plane_spread: 0.02,
    relative_shape: 0.25,
    normalize: true,
    fit_cone: 0.55,
    crease_limit: 0.8,
    integral_step: 0.25,
    fit_single: true,
    ..STANDARD_FIT
};

const SMALL_CUT: FitPolicy = FitPolicy {
    crease_shape: 0.1,
    smooth_shape: 0.26,
    plane_spread: 0.06,
    relative_shape: 0.25,
    normalize: true,
    fit_cone: 0.55,
    crease_limit: 0.81,
    height_step: 0.95,
    fit_single: true,
    ..STANDARD_FIT
};

const COARSE_CURVATURE: FitPolicy = FitPolicy {
    crease_shape: 0.3,
    smooth_shape: 0.5,
    plane_spread: 0.08,
    relative_shape: 0.25,
    edge_penalty: 0.02,
    normalize: true,
    ..STANDARD_FIT
};

// Test the spread of the weighted face normals without computing
// eigenvectors. On planar strips the second invariant is small. At a
// crease the matrix still has an almost null tangent direction. Exclude
// very broad cones where the local tangent is poorly determined.
fn coarse_curvature(vertices: &[VertexState]) -> bool {
    let supported = |v: &&VertexState| {
        let q = v.quadric;
        let trace = q.xx + q.yy + q.zz;
        let spread = q.xx * q.yy + q.yy * q.zz + q.zz * q.xx
            - q.xy * q.xy - q.yz * q.yz - q.xz * q.xz;
        spread > 0.02 * trace * trace
            && spread < 0.2 * trace * trace
            && q.matrix().determinant() * trace > 0.08 * spread * spread
    };
    vertices.iter().filter(supported).count() > vertices.len() / 2
}


/// The unconstrained optimum can be arbitrarily far away when the local
/// planes are nearly parallel. Stay within one edge length of the midpoint,
/// and score the actual stored position after rounding.
fn optimum(q: Quadric, a: DVec3, b: DVec3) -> Option<([f32; 3], f64)> {
    let center = (a + b) * 0.5;
    let matrix = q.matrix();
    let scale = q.xx.max(q.yy).max(q.zz);
    let determinant = matrix.determinant();
    let mut point = center;
    if scale > 0.0 && determinant > 1.0e-15 * scale * scale * scale {
        let solution = matrix.inverse() * -q.linear();
        if (solution - center).length_squared() <= 0.81 * (a - b).length_squared() {
            point = solution;
        }
    }
    let rounded = round_to_mesh_position(point)?;
    let cost = q.evaluate(rounded);
    cost.is_finite().then_some((rounded.as_vec3().to_array(), cost))
}

// Sufficient filter for well-shaped faces. Finite f32 sides are bounded
// between 2^-149 (when nonzero) and 2^129 per component. Fourth-degree
// terms fit in f64. With e² = |u|² + |v|² the absolute error in the cross
// product is bounded by 32 eps e² from the rounded subtractions, products
// and final differences. Require norm > e²/4096, leaving over four orders
// of magnitude of slack at either comparison. For positive b, the bound
// n·m > b(n²+m²) implies cos(n,m) > 2b. Ambiguous cases take the original
// exact predicates. Shape only imposes an additional rejection.
#[inline]
fn normal_and_scale([a, b, c]: [[f32; 3]; 3]) -> (DVec3, f64, f64, bool) {
    let a = precise(a);
    let u = precise(b) - a;
    let v = precise(c) - a;
    let n = u.cross(v);
    let norm = n.length_squared();
    let size = u.length_squared() + v.length_squared();
    let scale = size + (v - u).length_squared();
    (n, norm, scale * scale, norm > size * size / 16_777_216.0)
}

#[inline]
fn acceptable(
    original: [[f32; 3]; 3],
    current: [[f32; 3]; 3],
    target: [[f32; 3]; 3],
    shape: f64,
    relative: f64,
) -> std::result::Result<DVec3, CollapseRejection> {
    let (after, n2, scale, broad) = normal_and_scale(target);
    let (before, m2, source_scale, regular) = normal_and_scale(original);
    let (prior, p2, _, stable) = normal_and_scale(current);
    let fast = broad && regular && stable
        && after.dot(before) > (n2 + m2) * 0.251
        && after.dot(prior) > (n2 + p2) / 65_536.0;
    if !fast {
        match exact::check_collapsed_triangle(original, target, 0.5, 0.0) {
            exact::TriangleCheck::Valid => {}
            exact::TriangleCheck::Normal => return Err(CollapseRejection::Normal),
            exact::TriangleCheck::Area => return Err(CollapseRejection::Area),
        }
        if !exact::normal_within(current, target, std::f64::consts::FRAC_PI_2.cos()) {
            return Err(CollapseRejection::Normal);
        }
        if !broad && crate::topology::triangle_is_degenerate_coordinates(target) {
            return Err(CollapseRejection::Area);
        }
    }
    // The triangle mean ratio is 4 sqrt(3) times its area divided by
    // the sum of squared edge lengths. Allow a thin input strip some
    // freedom to contract along its short edges.
    if 12.0 * n2 < shape * shape * scale {
        // A higher quality target also retains the ordinary minimum.
        // For example, a narrow input can start below the high target
        // but above SHAPE. Do not let that face cross the lower bound.
        let loses_floor = relative > 0.5
            && 12.0 * n2 < SHAPE * SHAPE * scale
            && 12.0 * m2 >= SHAPE * SHAPE * source_scale;
        if loses_floor
            || 12.0 * m2 >= shape * shape * source_scale
            || n2 / scale < (relative * relative) * (m2 / source_scale)
        {
            return Err(CollapseRejection::Area);
        }
    }
    Ok(prior)
}

#[test]
fn surface_fit_applies_the_public_area_guard_even_without_a_shape_floor() {
    let original = [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
    let target = [[0.0, 2_f32.powi(-25), 0.0], original[1], original[2]];
    assert_eq!(
        exact::check_collapsed_triangle(original, target, 0.5, 0.0),
        exact::TriangleCheck::Valid,
    );
    assert!(crate::topology::triangle_is_degenerate_coordinates(target));
    assert!(matches!(
        acceptable(original, original, target, 0.0, 0.5),
        Err(CollapseRejection::Area),
    ));
}

// Each local contraction retires one vertex. A live patch version
// advances fewer than MAX_PATCH times before the next pass resets it.
const _: () = assert!(MAX_PATCH < u16::MAX as usize);

#[derive(Clone, Copy)]
struct Entry {
    a: u16,
    b: u16,
    versions: [u16; 2],
    point: [f32; 3],
    // Both the bucket and prefix use these same leading bits. The public
    // plane error is evaluated independently in f64 during replay.
    rank: u32,
    next: u32,
}

/// Rank nearby costs together. A bit set per nonempty bucket locates the
/// next entry, and a second bit set locates the first populated word.
/// Equal ranks pop in reverse insertion order. Ranking never stands in
/// for a geometric predicate or a reported plane error.
struct Buckets {
    mask: u32,
    base: Option<usize>,
    present: [u64; BINS / 64],
    heads: [u32; BINS],
    entries: Vec<Entry>,
    free: u32,
    limit: usize,
    overflowed: bool,
}

impl Buckets {
    fn new(n: usize) -> Self {
        Self {
            mask: 0,
            base: None,
            present: [0; BINS / 64],
            heads: [NONE; BINS],
            entries: Vec::with_capacity(n * 4),
            free: NONE,
            limit: n * 32,
            overflowed: false,
        }
    }

    fn insert(&mut self, mut entry: Entry) {
        let id = self.free;
        if id == NONE && self.entries.len() == self.limit {
            // A hub can generate a quadratic number of stale entries.
            // Retain only the already certified prefix in that case.
            self.overflowed = true;
            return;
        }
        // Eight bins per octave, with a window relative to the first
        // positive cost. This also handles meshes whose units make all
        // positive priorities overflow or underflow in f32.
        let bits = (entry.rank >> 17) as usize;
        let bucket = if bits == 0 {
            0
        } else {
            let base = self.base.get_or_insert_with(|| bits.saturating_sub(BINS / 2));
            bits.saturating_sub(*base).clamp(1, BINS - 1)
        };
        let word = bucket / 64;
        self.mask |= 1 << word;
        self.present[word] |= 1 << (bucket % 64);
        entry.next = self.heads[bucket];
        if id == NONE {
            self.heads[bucket] = self.entries.len() as u32;
            self.entries.push(entry);
        } else {
            self.free = self.entries[id as usize].next;
            self.entries[id as usize] = entry;
            self.heads[bucket] = id;
        }
    }

    fn pop(&mut self) -> Option<Entry> {
        if self.mask == 0 || self.overflowed {
            return None;
        }
        let word = self.mask.trailing_zeros() as usize;
        let bucket = word * 64 + self.present[word].trailing_zeros() as usize;
        let head = self.heads[bucket];
        let entry = self.entries[head as usize];
        self.heads[bucket] = entry.next;
        if entry.next == NONE {
            self.present[word] &= !(1 << (bucket % 64));
            if self.present[word] == 0 {
                self.mask &= !(1 << word);
            }
        }
        self.entries[head as usize].next = self.free;
        self.free = head;
        Some(entry)
    }
}

/// Four independent fitted scores. The cofactor signs, determinant order,
/// inverse scaling and dot products follow DMat3 in glam 0.33.5. The point
/// is rounded before evaluating the same ten terms as Quadric::polynomial.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
fn four_optima(
    start: [&Vertex; 4],
    end: [&Vertex; 4],
) -> [Option<([f32; 3], f64)>; 4] {
    use std::arch::x86_64::{
        _CMP_GT_OQ, _CMP_LE_OQ, _mm_setr_ps, _mm_storeu_ps, _mm256_add_pd as add,
        _mm256_and_pd as both, _mm256_andnot_pd, _mm256_blendv_pd as blend,
        _mm256_cmp_pd as cmp, _mm256_cvtpd_ps as narrow, _mm256_cvtps_pd as wide,
        _mm256_div_pd as div, _mm256_max_pd as max, _mm256_movemask_pd,
        _mm256_mul_pd as mul, _mm256_set1_pd as splat, _mm256_setr_pd,
        _mm256_storeu_pd, _mm256_sub_pd as sub, _mm256_xor_pd,
    };
    macro_rules! fields {
        ($side:ident, $key:ident) => {
            _mm256_setr_pd(
                $side[0].quadric.$key, $side[1].quadric.$key,
                $side[2].quadric.$key, $side[3].quadric.$key,
            )
        };
    }
    macro_rules! q {
        ($key:ident) => { add(fields!(start, $key), fields!(end, $key)) };
    }
    macro_rules! coords {
        ($side:ident, $axis:expr) => {
            wide(_mm_setr_ps(
                $side[0].position[$axis], $side[1].position[$axis],
                $side[2].position[$axis], $side[3].position[$axis],
            ))
        };
    }

    let zero = splat(0.0);
    let one = splat(1.0);
    let sign = splat(-0.0);
    let (xx, xy, xz, yy, yz, zz) = (q!(xx), q!(xy), q!(xz), q!(yy), q!(yz), q!(zz));
    let (xw, yw, zw, ww) = (q!(xw), q!(yw), q!(zw), q!(ww));
    let xz_minor = sub(mul(xy, yz), mul(yy, xz));
    let yz_minor = sub(mul(xz, xy), mul(yz, xx));
    let zz_minor = sub(mul(xx, yy), mul(xy, xy));
    let determinant = add(add(mul(xz, xz_minor), mul(yz, yz_minor)), mul(zz, zz_minor));
    let scale = max(max(xx, yy), zz);
    let limit = mul(mul(mul(splat(1.0e-15), scale), scale), scale);
    let valid = both(cmp::<_CMP_GT_OQ>(scale, zero), cmp::<_CMP_GT_OQ>(determinant, limit));
    let inverse = div(one, blend(one, determinant, valid));
    let xx_minor = sub(mul(yy, zz), mul(yz, yz));
    let xy_minor = sub(mul(yz, xz), mul(zz, xy));
    let yy_minor = sub(mul(zz, xx), mul(xz, xz));
    let solve = |x, y, z| {
        let a = mul(mul(x, inverse), _mm256_xor_pd(xw, sign));
        let b = mul(mul(y, inverse), _mm256_xor_pd(yw, sign));
        let c = mul(mul(z, inverse), _mm256_xor_pd(zw, sign));
        add(add(a, b), c)
    };
    let (ax, ay, az) = (coords!(start, 0), coords!(start, 1), coords!(start, 2));
    let (bx, by, bz) = (coords!(end, 0), coords!(end, 1), coords!(end, 2));
    let mid = |a, b| mul(add(a, b), splat(0.5));
    let (cx, cy, cz) = (mid(ax, bx), mid(ay, by), mid(az, bz));
    let sx = blend(cx, solve(xx_minor, xy_minor, xz_minor), valid);
    let sy = blend(cy, solve(xy_minor, yy_minor, yz_minor), valid);
    let sz = blend(cz, solve(xz_minor, yz_minor, zz_minor), valid);
    let norm = |x, y, z| add(add(mul(x, x), mul(y, y)), mul(z, z));
    let length = norm(sub(ax, bx), sub(ay, by), sub(az, bz));
    let distance = norm(sub(sx, cx), sub(sy, cy), sub(sz, cz));
    let take = cmp::<_CMP_LE_OQ>(distance, mul(splat(0.81), length));
    let px = narrow(blend(cx, sx, take));
    let py = narrow(blend(cy, sy, take));
    let pz = narrow(blend(cz, sz, take));
    let (x, y, z) = (wide(px), wide(py), wide(pz));
    let finite = |v| cmp::<_CMP_LE_OQ>(_mm256_andnot_pd(sign, v), splat(f64::from(f32::MAX)));
    if _mm256_movemask_pd(both(finite(x), both(finite(y), finite(z)))) != 15 {
        // A legal unclipped solution can lie outside finite f32 coordinates.
        return std::array::from_fn(|i| {
            let (a, b) = (start[i], end[i]);
            optimum(a.quadric + b.quadric, precise(a.position), precise(b.position))
        });
    }

    let twice = |v| mul(splat(2.0), v);
    let value = mul(mul(xx, x), x);
    let value = add(value, mul(mul(twice(xy), x), y));
    let value = add(value, mul(mul(twice(xz), x), z));
    let value = add(value, mul(twice(xw), x));
    let value = add(value, mul(mul(yy, y), y));
    let value = add(value, mul(mul(twice(yz), y), z));
    let value = add(value, mul(twice(yw), y));
    let value = add(value, mul(mul(zz, z), z));
    let value = add(value, mul(twice(zw), z));
    let value = max(add(value, ww), zero);
    let (mut out_x, mut out_y, mut out_z) = ([0.0_f32; 4], [0.0_f32; 4], [0.0_f32; 4]);
    let mut costs = [0.0_f64; 4];
    // SAFETY: each destination is a separate array with space for four lanes.
    unsafe {
        _mm_storeu_ps(out_x.as_mut_ptr(), px);
        _mm_storeu_ps(out_y.as_mut_ptr(), py);
        _mm_storeu_ps(out_z.as_mut_ptr(), pz);
        _mm256_storeu_pd(costs.as_mut_ptr(), value);
    }
    std::array::from_fn(|i| {
        costs[i].is_finite().then_some(([out_x[i], out_y[i], out_z[i]], costs[i]))
    })
}

// Pack the 96 bytes read by the placement solver into at most two
// 64-byte cache lines. Keep the mutable fan out of this prefix.
#[repr(C, align(32))]
struct Vertex {
    position: [f32; 3],
    source: u32,
    quadric: Quadric,
    version: u16,
    fan: SmallVec<[Wedge; 8]>,
}

/// A contraction only invalidates the other rows in the retired
/// vertex's link. Resolve those rows the next time an endpoint needs
/// them. A live slot is clean or dirty. All other slots point to a
/// surviving representative, possibly through later contractions.
struct PendingFans(Vec<u16>);

impl PendingFans {
    const CLEAN: u16 = u16::MAX;
    const DIRTY: u16 = u16::MAX - 1;

    #[inline]
    fn root(&mut self, id: u32) -> u32 {
        if id & EXTERIOR != 0 {
            return id;
        }
        let mut root = self.0[id as usize];
        if root >= Self::DIRTY {
            return id;
        }
        while self.0[root as usize] < Self::DIRTY {
            root = self.0[root as usize];
        }
        self.0[id as usize] = root;
        u32::from(root)
    }

    fn refresh(&mut self, id: u16, fan: &mut SmallVec<[Wedge; 8]>) {
        if self.0[id as usize] != Self::DIRTY {
            return;
        }
        self.0[id as usize] = Self::CLEAN;
        fan.retain(|w| {
            w.left = self.root(w.left);
            w.right = self.root(w.right);
            // The two removed faces are the ones whose other corners
            // now coincide. Stable retention preserves the scoring order.
            w.left != w.right
        });
    }

    fn retire(&mut self, low: u16, high: u16, old: &[Wedge]) {
        self.0[high as usize] = low;
        // The live row has one outgoing wedge per neighbor.
        for w in old {
            if w.left & EXTERIOR == 0 && w.left != u32::from(low) {
                self.0[w.left as usize] = Self::DIRTY;
            }
        }
    }
}

const _: () = assert!(MAX_PATCH < PendingFans::DIRTY as usize);

struct Step {
    low: u32,
    high: u32,
    removed: [u32; 2],
    point: [f32; 3],
    fraction: f64,
    prefix: u32,
    stale: u32,
}

struct Schedule {
    steps: Vec<Step>,
    // The position of a rejection is the number of preceding accepted
    // steps. Ignore evaluations beyond the selected prefix.
    // Aggregate consecutive failures so even a large star uses no more
    // than one counter record per accepted step plus one trailing record.
    rejected: Vec<(u32, SimplifyRejectionSummary)>,
}

fn selected_steps<'a>(
    schedules: &'a [Schedule],
    counts: &'a [usize],
) -> impl Iterator<Item = (&'a Step, Option<&'a Step>)> {
    schedules.iter().zip(counts).flat_map(|(schedule, &take)| {
        let chosen = &schedule.steps[..take];
        chosen.iter().enumerate().map(move |(i, step)| (step, chosen.get(i + 6)))
    })
}

fn select_prefixes(schedules: &[Schedule], desired: usize) -> Option<Vec<usize>> {
    if schedules.len() == 1 {
        return (schedules[0].steps.len() >= desired).then_some(vec![desired]);
    }
    let total: usize = schedules.iter().map(|s| s.steps.len()).sum();
    if total < desired {
        return None;
    }
    if total == desired {
        return Some(schedules.iter().map(|s| s.steps.len()).collect());
    }
    // Each patch's prefix costs are nondecreasing. Find the lowest cost
    // that covers the request without materializing every ranking tuple.
    let mut low = schedules.iter().filter_map(|s| s.steps.first()).map(|s| s.prefix).min()?;
    let mut high = schedules.iter().filter_map(|s| s.steps.last()).map(|s| s.prefix).max()?;
    while low < high {
        let pivot = low + (high - low) / 2;
        let mut covered = 0;
        for s in schedules {
            covered += s.steps.partition_point(|step| step.prefix <= pivot);
            if covered >= desired {
                break;
            }
        }
        if covered >= desired {
            high = pivot;
        } else {
            low = pivot + 1;
        }
    }
    let mut counts: Vec<_> = schedules.iter()
        .map(|s| s.steps.partition_point(|step| step.prefix < low))
        .collect();
    // Ties are ordered first by patch, then by index within that patch.
    let mut remaining = desired - counts.iter().sum::<usize>();
    for (s, count) in schedules.iter().zip(&mut counts) {
        if remaining == 0 {
            break;
        }
        let tied = s.steps[*count..].partition_point(|step| step.prefix == low);
        let take = remaining.min(tied);
        *count += take;
        remaining -= take;
    }
    debug_assert_eq!(remaining, 0);
    Some(counts)
}

/// A full block certifies that all its steps have rank at most its
/// final (prefix, patch) key. Keep enough of the lowest such bounds to
/// cover the requested count. No worker waits for another to publish.
struct PrefixWindow {
    block: usize,
    need: usize,
    best: std::sync::Mutex<std::collections::BinaryHeap<(u32, u32)>>,
}

impl PrefixWindow {
    fn new(desired: usize) -> Self {
        // At most 8192 keys even on large meshes.
        let block = desired.div_ceil(8192).next_power_of_two().max(16);
        let need = desired.div_ceil(block);
        Self {
            block,
            need,
            best: std::sync::Mutex::new(std::collections::BinaryHeap::with_capacity(need)),
        }
    }

    fn complete(&self, part: u32, steps: &[Step], published: &mut usize) -> bool {
        if !steps.len().is_multiple_of(self.block) {
            return false;
        }
        let Ok(mut best) = self.best.try_lock() else { return false };
        // Catch up missed publications. Each certified block belongs to a
        // single worker and contributes to this bound at most once.
        for block in steps[*published..].chunks_exact(self.block) {
            let key = (block.last().unwrap().prefix, part);
            if best.len() < self.need {
                best.push(key);
            } else {
                let mut last = best.peek_mut().unwrap();
                if key >= *last {
                    return true;
                }
                *last = key;
            }
        }
        *published = steps.len();
        // Equality is safe too. Further equal-rank steps in this patch
        // follow the previously published block in the final tiebreak.
        best.len() == self.need && (steps.last().unwrap().prefix, part) >= *best.peek().unwrap()
    }
}

struct Patch<'a> {
    policy: &'static FitPolicy,
    mesh: &'a Mesh,
    current: &'a [VertexState],
    vertices: Vec<Vertex>,
    queue: Buckets,
}

impl Patch<'_> {
    #[inline]
    fn position(&self, id: u32) -> [f32; 3] {
        if id & EXTERIOR != 0 {
            self.current[(id ^ EXTERIOR) as usize].position.as_vec3().to_array()
        } else {
            self.vertices[id as usize].position
        }
    }

    fn score_rows<const INITIAL: bool>(&mut self, ids: std::ops::Range<usize>) {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx") {
            // SAFETY: AVX and OS support detected before this call.
            unsafe { self.score_packed_rows::<INITIAL>(ids) };
            return;
        }
        for id in ids {
            for index in 0..self.vertices[id].fan.len() {
                let other = self.vertices[id].fan[index].left;
                if !INITIAL || (id as u32) < other {
                    self.score(id as u32, other);
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx")]
    fn score_packed_rows<const INITIAL: bool>(&mut self, ids: std::ops::Range<usize>) {
        // Scoring reads immutable local vertices. Fill in the original fan
        // order so equal-cost buckets still pop in reverse insertion order.
        let mut pairs = [(0, 0); 4];
        let mut count = 0;
        for id in ids {
            for index in 0..self.vertices[id].fan.len() {
                let other = self.vertices[id].fan[index].left;
                if other & EXTERIOR != 0 || (INITIAL && id as u32 >= other) {
                    continue;
                }
                pairs[count] = if self.vertices[id].source < self.vertices[other as usize].source {
                    (id as u32, other)
                } else {
                    (other, id as u32)
                };
                count += 1;
                if count == 4 {
                    self.score_group(pairs, 4);
                    if self.queue.overflowed {
                        return;
                    }
                    count = 0;
                }
            }
        }
        if count == 1 {
            self.score(pairs[0].0, pairs[0].1);
        } else if count > 1 {
            let first = pairs[0];
            pairs[count..].fill(first);
            self.score_group(pairs, count);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx")]
    fn score_group(&mut self, pairs: [(u32, u32); 4], count: usize) {
        let start = pairs.map(|(a, _)| &self.vertices[a as usize]);
        let end = pairs.map(|(_, b)| &self.vertices[b as usize]);
        let choices = four_optima(start, end);
        for i in 0..count {
            let (a, b) = pairs[i];
            self.insert_choice(a, b, choices[i]);
            if self.queue.overflowed {
                return;
            }
        }
    }

    fn score(&mut self, a: u32, b: u32) {
        if b & EXTERIOR != 0 || self.queue.overflowed {
            return;
        }
        let (a, b) = if self.vertices[a as usize].source < self.vertices[b as usize].source {
            (a, b)
        } else {
            (b, a)
        };
        let va = &self.vertices[a as usize];
        let vb = &self.vertices[b as usize];
        let quadric = va.quadric + vb.quadric;
        let choice = optimum(quadric, precise(va.position), precise(vb.position));
        self.insert_choice(a, b, choice);
    }

    #[inline]
    fn insert_choice(&mut self, a: u32, b: u32, choice: Option<([f32; 3], f64)>) {
        let va = &self.vertices[a as usize];
        let vb = &self.vertices[b as usize];
        if let Some((point, cost)) = choice {
            // Add the squared edge length in the same units as the plane
            // error. Priority affects the queue only. Reported errors use
            // the original planes in the ordinary replay below.
            let cost = if self.policy.normalize || self.policy.edge_penalty > 0.0 {
                let q = va.quadric + vb.quadric;
                let trace = q.xx + q.yy + q.zz;
                let cost = if self.policy.edge_penalty > 0.0 {
                    let edge = precise(va.position) - precise(vb.position);
                    if self.policy.improve_shape {
                        let spread = (q.xx * q.yy + q.yy * q.zz + q.zz * q.xx)
                            - (q.xy * q.xy + q.yz * q.yz + q.xz * q.xz);
                        cost.abs() + self.policy.edge_penalty * (spread / trace).max(0.0) * edge.length_squared()
                    } else {
                        cost + self.policy.edge_penalty * trace * edge.length_squared()
                    }
                } else {
                    cost
                };
                if self.policy.normalize { cost / trace.sqrt() } else { cost }
            } else {
                cost
            };
            self.queue.insert(Entry {
                a: a as u16,
                b: b as u16,
                point,
                rank: (cost.abs().to_bits() >> 32) as u32,
                versions: [va.version, vb.version],
                next: NONE,
            });
        }
    }

    // A sharp tip with just three incident faces can disappear even
    // when every surviving face passes its normal test. Detect opposing
    // face normals before the two removed faces leave the local fan.
    fn folded_tip(&self, index: u32) -> bool {
        let vertex = &self.vertices[index as usize];
        if vertex.fan.len() != 3 {
            return false;
        }
        let point = precise(vertex.position);
        let normal = |w: Wedge| {
            let a = precise(self.position(w.left)) - point;
            let b = precise(self.position(w.right)) - point;
            a.cross(b)
        };
        let a = normal(vertex.fan[0]);
        let b = normal(vertex.fan[1]);
        let c = normal(vertex.fan[2]);
        a.dot(b) < 0.0 || a.dot(c) < 0.0 || b.dot(c) < 0.0
    }

    // The second invariant of the normal matrix vanishes for parallel
    // planes. Compare it to the squared trace to remove the unit scale.
    #[inline]
    fn feature(&self, q: Quadric) -> bool {
        let trace = q.xx + q.yy + q.zz;
        let diagonal = q.xx * q.yy + q.yy * q.zz + q.zz * q.xx;
        let spread = if self.policy.improve_shape {
            diagonal - (q.xy * q.xy + q.yz * q.yz + q.xz * q.xz)
        } else {
            diagonal - q.xy * q.xy - q.yz * q.yz - q.xz * q.xz
        };
        spread > self.policy.plane_spread * trace * trace
    }

    fn validate(&self, edge: &Entry) -> std::result::Result<[u32; 2], CollapseRejection> {
        let Entry { a, b, point, .. } = *edge;
        let (a, b) = (u32::from(a), u32::from(b));
        let left = &self.vertices[a as usize].fan;
        let right = &self.vertices[b as usize].fan;
        // Each link is a simple cycle. Two degree-three endpoints bound a
        // tetrahedron, the case in which the links also share an edge.
        if left.len() == 3 && right.len() == 3 {
            return Err(CollapseRejection::Duplicate);
        }
        if self.folded_tip(a) || self.folded_tip(b) {
            return Err(CollapseRejection::Normal);
        }
        let one = left.iter().find(|w| w.left == b).ok_or(CollapseRejection::Policy)?;
        let two = right.iter().find(|w| w.left == a).ok_or(CollapseRejection::Policy)?;
        if one.right == two.right {
            return Err(CollapseRejection::Policy);
        }
        for wedge in left {
            if wedge.left != one.right && wedge.left != two.right
                && right.iter().any(|other| other.left == wedge.left)
            {
                return Err(CollapseRejection::Policy);
            }
        }
        let minimum = if self.policy.crease_shape == self.policy.smooth_shape
            || self.feature(self.vertices[a as usize].quadric + self.vertices[b as usize].quadric)
        {
            self.policy.crease_shape
        } else {
            self.policy.smooth_shape
        };
        let relative = if self.policy.improve_shape && minimum == SHAPE {
            0.5
        } else {
            self.policy.relative_shape
        };
        let removed = [one.face, two.face];
        // Sum only the faces that survive the proposed contraction.
        // The two deleted faces can form the entire short wall of a
        // narrow slot and would obscure the normals on opposing lips.
        let mut surviving = [DVec3::ZERO; 2];
        for (side, id) in surviving.iter_mut().zip([a, b]) {
            let v = &self.vertices[id as usize];
            for w in &v.fan {
                if removed.contains(&w.face) {
                    continue;
                }
                let u = self.position(w.left);
                let t = self.position(w.right);
                let original = self.mesh.triangles()[w.face as usize]
                    .map(|id| self.mesh.vertices()[id as usize]);
                *side += acceptable(original, [v.position, u, t], [point, u, t], minimum, relative)?;
            }
        }
        let [left, right] = surviving;
        if opposing_fans(left, right) {
            return Err(CollapseRejection::Normal);
        }
        Ok(removed)
    }

    fn contract(&mut self, edge: Entry, removed: [u32; 2], prefix: u32, stale: u32) -> Step {
        let Entry { a, b, point, .. } = edge;
        let (a, b) = (u32::from(a), u32::from(b));
        let high = &mut self.vertices[b as usize];
        let old = std::mem::take(&mut high.fan);
        let high_quadric = high.quadric;
        let high_position = precise(high.position);
        let high_id = high.source;
        high.version = u16::MAX;

        let low = &mut self.vertices[a as usize];
        low.fan.retain(|w| !removed.contains(&w.face));
        low.fan.extend(old.into_iter().filter(|w| !removed.contains(&w.face)));
        let low_position = precise(low.position);
        let direction = high_position - low_position;
        let length = direction.length_squared();
        let fraction = if length > 1.0e-30 {
            ((precise(point) - low_position).dot(direction) / length).clamp(0.0, 1.0)
        } else {
            0.0
        };
        low.position = point;
        low.quadric = low.quadric + high_quadric;
        low.version += 1;
        let step = Step { low: low.source, high: high_id, removed, point, fraction, prefix, stale };
        self.score_rows::<false>(a as usize..a as usize + 1);
        step
    }

    fn plan(
        mut self,
        maximum: usize,
        part: u32,
        window: Option<&PrefixWindow>,
        initial: Option<&InitialScores>,
    ) -> Schedule {
        let mut published = 0;
        let cache = initial.map(|scores| &scores.patches[part as usize]);
        if let Some(edges) = cache.and_then(|slot| slot.get()).and_then(Option::as_ref) {
            // Insert in the same order. Equal ranks pop in reverse order.
            for edge in edges {
                self.queue.insert(Entry {
                    a: edge.a,
                    b: edge.b,
                    versions: [0, 0],
                    point: edge.point,
                    rank: edge.rank,
                    next: NONE,
                });
            }
        } else {
            self.score_rows::<true>(0..self.vertices.len());
            if let Some(slot) = cache {
                // Before the first pop there are no holes or stale entries.
                // The queue and every subsequent edit remain local to this call.
                slot.get_or_init(|| self.queue.initial_scores(self.vertices.len()));
            }
        }
        let mut steps = Vec::with_capacity(maximum);
        let mut rejected = Vec::new();
        let mut prefix = 0;
        let mut stale = 0;
        let mut pending = PendingFans(vec![PendingFans::CLEAN; self.vertices.len()]);
        while steps.len() < maximum {
            let Some(edge) = self.queue.pop() else { break };
            if self.vertices[edge.a as usize].version != edge.versions[0]
                || self.vertices[edge.b as usize].version != edge.versions[1]
            {
                stale += 1;
                continue;
            }
            // Stale queue entries need no links. Only these two live rows
            // feed validation, contraction and the following refresh.
            pending.refresh(edge.a, &mut self.vertices[edge.a as usize].fan);
            pending.refresh(edge.b, &mut self.vertices[edge.b as usize].fan);
            match self.validate(&edge) {
                Ok(removed) => {
                    pending.retire(edge.a, edge.b, &self.vertices[edge.b as usize].fan);
                    prefix = prefix.max(edge.rank);
                    steps.push(self.contract(edge, removed, prefix, stale));
                    stale = 0;
                    if window.is_some_and(|bound| bound.complete(part, &steps, &mut published)) {
                        break;
                    }
                }
                Err(reason) => {
                    let at = steps.len() as u32;
                    if rejected.last().is_none_or(|&(position, _)| position != at) {
                        rejected.push((at, SimplifyRejectionSummary::default()));
                    }
                    reason.record(&mut rejected.last_mut().unwrap().1);
                }
            }
        }
        Schedule { steps, rejected }
    }
}

/// A boundary vertex with a neighbor in a higher-numbered patch stays
/// fixed for this pass. Every writable vertex has a complete local fan.
/// For an edge to another patch the opposite endpoint is fixed, even if
/// its patch and this patch execute in reverse order.
fn sequences(
    mesh: &Mesh,
    source: &[VertexState],
    rows: &Adjacency,
    desired: usize,
    width: usize,
    order: &[u32],
    parallel: bool,
    links: Option<FirstPass<'_>>,
    policy: &'static FitPolicy,
) -> Vec<Schedule> {
    // A complete source patch in index order needs no local map.
    // Check the permutation so a rotated second pass still remaps.
    let direct = order.len() <= width && order.len() == source.len()
        && order.iter().enumerate().all(|(i, &v)| i == v as usize);
    let owned_local;
    let local = if let Some(layout) = links {
        layout.local
    } else {
        let mut local = if direct { Vec::new() } else { vec![NONE; source.len()] };
        if order.len() <= width {
            if !direct {
                for (offset, &v) in order.iter().enumerate() {
                    local[v as usize] = offset as u32;
                }
            }
        } else {
            let rank = ranks(source.len(), order, width);
            let owns = |v: usize| {
                let owner = rank[v];
                rows.row(v).iter().all(|w| rank[w.left as usize] <= owner)
            };
            let owners: Vec<_> = if parallel {
                (0..source.len()).into_par_iter().with_min_len(256).map(owns).collect()
            } else {
                (0..source.len()).map(owns).collect()
            };
            for group in order.chunks(width) {
                let mut index = 0;
                for &v in group {
                    local[v as usize] = if owners[v as usize] {
                        index += 1;
                        index - 1
                    } else {
                        v | EXTERIOR
                    };
                }
            }
        }
        owned_local = local;
        &owned_local
    };

    // Only the unmodified first pass receives a device classification.
    // The source order is fixed, but always verify the fresh local indices.
    let initial = links.and_then(|layout| {
        layout.fixed.initial.get_or_init(|| InitialScores::new(local, width, policy))
            .as_ref().filter(|scores| scores.matches(local, policy))
    });
    let window = (parallel && order.len() > width && desired >= 32)
        .then(|| PrefixWindow::new(desired));
    let plan = |(part, group): (usize, &[u32])| {
        let mut vertices = Vec::with_capacity(group.len());
        for &id in group {
            let offset = if direct { id } else { local[id as usize] };
            if offset & EXTERIOR != 0 {
                continue;
            }
            debug_assert_eq!(offset as usize, vertices.len());
            let mut fan = SmallVec::<[Wedge; 8]>::from_slice(rows.row(id as usize));
            if !direct {
                for w in &mut fan {
                    w.left = local[w.left as usize];
                    w.right = local[w.right as usize];
                }
            }
            vertices.push(Vertex {
                position: source[id as usize].position.as_vec3().to_array(),
                quadric: source[id as usize].quadric,
                source: id,
                version: 0,
                fan,
            });
        }
        // Allow a smooth patch to contribute more than its proportional
        // share. A shortfall falls back to a complete ordinary call.
        let maximum = if group.len() == order.len() {
            desired
        } else {
            let share = (desired as u64 * group.len() as u64).div_ceil(order.len() as u64) as usize;
            let mut budget = if policy.improve_shape { share * 7 / 5 } else { share * 8 / 5 };
            budget = (budget + 12).min(vertices.len() * 9 / 10);
            if policy.improve_shape && vertices.len() >= 16 {
                // Regions sampled much more densely in one direction can
                // safely offer more steps. Only a globally selected
                // prefix is committed, under the same geometric checks.
                let narrow = |v: &Vertex| {
                    let p = precise(v.position);
                    let mut near = f64::MAX;
                    let mut far = 0.0_f64;
                    for w in rows.row(v.source as usize) {
                        let dist = (source[w.left as usize].position - p).length_squared();
                        near = near.min(dist);
                        far = far.max(dist);
                    }
                    near < 0.06 * far
                };
                if (0..16).filter(|&i| narrow(&vertices[i * vertices.len() / 16])).nth(1).is_some() {
                    budget = budget.max(vertices.len() * 19 / 20);
                }
            }
            desired.min(budget)
        };
        let queue = Buckets::new(vertices.len());
        Patch { mesh, current: source, vertices, queue, policy }
            .plan(maximum, part as u32, window.as_ref(), initial)
    };
    if order.len() <= width {
        vec![plan((0, order))]
    } else if parallel {
        order.par_chunks(width).enumerate().map(plan).collect()
    } else {
        order.chunks(width).enumerate().map(plan).collect()
    }
}

/// Project through the fan along its area normal. The first two covectors
/// give barycentric coordinates, and the third gives height above the face.
struct Sector {
    u: DVec3,
    v: DVec3,
    height: DVec3,
}

struct Surface<'a> {
    policy: &'static FitPolicy,
    mesh: &'a Mesh,
    rows: &'a Adjacency,
    parents: &'a [usize],
    next: &'a [u32],
    positions: &'a [DVec3],
}

#[derive(Default)]
struct Fit {
    weight: f64,
    distance: f64,
    slope: DVec3,
    tilt: DVec3,
    scatter: f64,
}

impl Fit {
    fn add(&mut self, weight: f64, height: f64, slope: DVec3) {
        self.weight += weight;
        self.distance += weight * height;
        self.slope += weight * height * slope;
        self.tilt += weight * slope;
        self.scatter += weight * slope.length_squared();
    }

    fn forward(&mut self, sectors: &[Sector], axis: DVec3, p: DVec3, scale: f64) {
        for s in sectors {
            let x = s.u.dot(p);
            if x < 0.0 {
                continue;
            }
            let y = s.v.dot(p);
            if y < 0.0 {
                continue;
            }
            let basis = 1.0 - x - y;
            if basis > 0.0 {
                self.add(basis * scale, s.height.dot(p), s.height - axis);
            }
            break;
        }
    }

    fn offset(
        &self,
        axis: DVec3,
        edge_squared: f64,
        limit: f64,
        policy: &FitPolicy,
        shape: DVec3,
    ) -> DVec3 {
        let mean = self.distance / self.weight;
        // Remove the constant part of the slope. Use the trace of the
        // remaining covariance to bound the tangent step on a nearly
        // planar fan. Both step limits scale with the shortest edge.
        let variance = (self.scatter - self.tilt.length_squared() / self.weight).max(0.0);
        let mut slide = policy.tangent_step * (self.slope - self.tilt * mean) / (variance + 0.0001 * self.weight);
        if policy.improve_shape {
            slide = slide + shape - axis * axis.dot(shape);
        }
        let cap = 0.05 * edge_squared;
        let len = slide.length_squared();
        if len > cap {
            slide *= (cap / len).sqrt();
        }
        let distance = policy.height_step * (mean - self.tilt.dot(slide) / self.weight);
        axis * distance.clamp(-limit, limit) + slide
    }
}

/// A point on the coarse fan and its nearest projection onto a source
/// triangle along the same axis. Exclude folds with back-facing normals.
struct Probe {
    point: DVec3,
    height: f64,
    slope: DVec3,
}

impl Probe {
    fn new(point: DVec3) -> Self {
        Self { point, height: f64::INFINITY, slope: DVec3::ZERO }
    }

    fn reverse(probes: &mut [Self], axis: DVec3, p: DVec3, u: DVec3, v: DVec3) {
        let face = u.cross(v);
        let det = axis.dot(face);
        if det <= 0.0 || det * det < 0.6 * face.length_squared() {
            return;
        }
        let a = v.cross(axis);
        let b = axis.cross(u);
        let height = face / det;
        for probe in probes {
            let d = probe.point - p;
            let x = d.dot(a);
            if x < 0.0 {
                continue;
            }
            let y = d.dot(b);
            if y < 0.0 || x + y > det {
                continue;
            }
            let h = -d.dot(height);
            if h.abs() < probe.height.abs() {
                probe.height = h;
                probe.slope = height - axis;
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Correction {
    axis: DVec3,
    offset: DVec3,
    area: f64,
    volume: f64,
    limit: f64,
}

impl Correction {
    /// The two sides should continue with similar dihedral angles.
    /// A missing continuation, a corner, or a third side pins the vertex.
    fn ridge(spans: &[(DVec3, DVec3)]) -> Option<Self> {
        if spans.len() < 4 {
            return None;
        }
        let mut sides = [DVec3::ZERO; 2];
        let mut cosines = [0.0; 2];
        let mut normals = [(DVec3::ZERO, DVec3::ZERO); 2];
        let mut count = 0;
        for &(u, v) in spans {
            let &(prev, _) = spans.iter().find(|&&(_, w)| w == u)?;
            let a = prev.cross(u);
            let b = u.cross(v);
            let dot = a.dot(b);
            let product = normal_scale(a, b);
            if dot <= 0.0 || dot < 0.84_f64.sqrt() * product {
                *sides.get_mut(count)? = u;
                cosines[count] = dot / product;
                normals[count] = (a, b);
                count += 1;
            }
        }
        let [a, b] = sides;
        let dot = a.dot(b);
        if count != 2 || dot >= 0.0 || dot * dot < 0.81 * a.length_squared() * b.length_squared()
            || (cosines[0] - cosines[1]).abs() > 0.1
        {
            return None;
        }
        let [(u, v), (x, y)] = normals;
        for (p, q) in [(u, y), (v, x)] {
            if p.dot(q) < 0.94 * normal_scale(p, q) {
                return None;
            }
        }
        // Interpolate the three ridge vertices with a parabola. Bound
        // both the parameter change and the displacement by the shorter
        // adjacent edge. Long steps can cross an adjacent sharp feature.
        let chord = b - a;
        let t = (-a).dot(chord) / chord.length_squared();
        if !(0.12..0.88).contains(&t) {
            return None;
        }
        let cap = t.min(1.0 - t) * 0.095;
        let s = t + (0.675 * (0.5 - t)).clamp(-cap, cap);
        let bend = a + t * chord;
        let offset = a + s * chord - bend * (s * (1.0 - s) / (t * (1.0 - t)) + 0.015);
        if offset.length_squared() > 0.01 * a.length_squared().min(b.length_squared()) {
            return None;
        }
        Some(Self { offset, ..Self::default() })
    }
}

impl Surface<'_> {
    fn cluster(&self, root: usize) -> impl Iterator<Item = usize> + '_ {
        std::iter::successors(Some(root), |&i| {
            let id = self.next[i];
            (id != NONE).then_some(id as usize)
        })
    }


    // Coarsening a finely sampled bend can increase face angles on a
    // smooth surface. Test the original dihedrals in that case.
    fn crease(&self, root: usize, threshold: f64) -> bool {
        for source in self.cluster(root) {
            let row = self.rows.row(source);
            if row.len() > 32 {
                return true;
            }
            let p = precise(self.mesh.vertices()[source]);
            for w in row {
                let u = precise(self.mesh.vertices()[w.left as usize]) - p;
                let v = precise(self.mesh.vertices()[w.right as usize]) - p;
                let Some(prev) = row.iter().find(|other| other.right == w.left) else {
                    return true;
                };
                let before = precise(self.mesh.vertices()[prev.left as usize]) - p;
                let a = before.cross(u);
                let b = u.cross(v);
                let d = a.dot(b);
                if d <= 0.0 || d < threshold.sqrt() * normal_scale(a, b) {
                    return true;
                }
            }
        }
        false
    }

    // A normalized plane is not an exact planarity test. Its roundoff
    // can otherwise let a remote area residual move an exactly flat cap.
    // The closed wedges list every neighbor as a left endpoint once.
    fn planar_cluster(&self, root: usize) -> bool {
        let base = self.rows.row(root)[0];
        let ids = [root as u32, base.left, base.right];
        let point = |v: u32| self.mesh.vertices()[v as usize].map(f64::from);
        let [a, b, c] = ids.map(point);
        self.cluster(root).all(|source| self.rows.row(source).iter().all(|w| {
            ids.contains(&w.left)
                || crate::exact_predicates::orient3d(a, b, c, point(w.left)) == 0.0
        }))
    }

    fn fit(&self, root: usize) -> Option<Correction> {
        if self.parents[root] != root {
            return None;
        }
        if self.next[root] == NONE && self.rows.row(root).iter().all(|w| {
            self.next[self.parents[w.left as usize]] == NONE
        }) {
            return None;
        }
        let origin = self.positions[root];
        let mut normal = DVec3::ZERO;
        let mut min_edge = f64::MAX;
        let mut spans: SmallVec<[(DVec3, DVec3); 10]> = SmallVec::new();
        for source in self.cluster(root) {
            for w in self.rows.row(source) {
                let left = self.parents[w.left as usize];
                let right = self.parents[w.right as usize];
                if left == root || right == root || left == right {
                    continue;
                }
                if spans.len() == 32 {
                    return None;
                }
                let u = self.positions[left] - origin;
                let v = self.positions[right] - origin;
                min_edge = min_edge.min(u.length_squared());
                normal += u.cross(v);
                spans.push((u, v));
            }
        }
        let axis = normal.try_normalize()?;
        let axes = axis.abs();
        let major = if axes.x >= axes.y && axes.x >= axes.z {
            0
        } else if axes.y >= axes.z {
            1
        } else {
            2
        };
        let row = (major + 1) % 3;
        let mut crossings = 0;
        let mut wide = false;
        let mut gradient = 0.0;
        let mut quality = DVec3::ZERO;
        let mut stiffness = 0.0;
        let mut sectors: SmallVec<[Sector; 10]> = SmallVec::new();
        for &(u, v) in &spans {
            let face = u.cross(v);
            let det = axis.dot(face);
            if det <= 0.0 || det * det < self.policy.fit_cone * face.length_squared()
                || face[major] * axis[major] <= 0.0
            {
                return Correction::ridge(&spans);
            }
            wide |= det * det < 0.94 * face.length_squared();
            crossings += usize::from(u[row] <= 0.0 && v[row] > 0.0);
            gradient += 0.5 * (u - v).cross(face).dot(axis) / face.length();
            if self.policy.improve_shape {
                // Gradient of log(mean ratio) with respect to the common
                // endpoint of u and v. Scale by the local squared lengths
                // before projecting the correction into the tangent plane.
                let area_squared = face.length_squared();
                let edge = (u - v).length_squared();
                let sum = u.length_squared() + v.length_squared() + edge;
                let direction = (u - v).cross(face) / area_squared + (u + v) * (2.0 / sum);
                quality += direction;
                stiffness += edge / area_squared + 4.0 / sum;
            }
            let inv = det.recip();
            sectors.push(Sector {
                u: v.cross(axis) * inv,
                v: axis.cross(u) * inv,
                height: face * inv,
            });
        }
        if wide && self.crease(root, self.policy.crease_limit) {
            return Correction::ridge(&spans);
        }
        if crossings != 1 {
            return None;
        }
        // Vertices and centroids give a local least-squares fit in both
        // directions. Split a face sample evenly over its three corners.
        let mut fit = Fit::default();
        let mut probes: SmallVec<[Probe; 11]> = SmallVec::new();
        probes.push(Probe::new(DVec3::ZERO));
        for &(u, v) in &spans {
            probes.push(Probe::new((u + v) * (1.0 / 3.0)));
        }
        for source in self.cluster(root) {
            let p = precise(self.mesh.vertices()[source]) - origin;
            fit.forward(&sectors, axis, p, 1.0);
            for w in self.rows.row(source) {
                let q = precise(self.mesh.vertices()[w.left as usize]) - origin;
                let r = precise(self.mesh.vertices()[w.right as usize]) - origin;
                fit.forward(&sectors, axis, (p + q + r) * (1.0 / 3.0), 1.0 / 3.0);
                Probe::reverse(&mut probes, axis, p, q - p, r - p);
            }
        }
        for (i, sample) in probes.iter().enumerate() {
            if sample.height.is_finite() {
                let weight = if i == 0 { 1.5 } else { 2.0 / 3.0 };
                fit.add(weight, sample.height, sample.slope);
            }
        }
        if fit.weight <= 0.0 {
            return None;
        }
        // A locally planar source and target need no height adjustment.
        // Keep their vertices out of the shared integral correction.
        if (fit.scatter == 0.0 && fit.distance == 0.0) || self.planar_cluster(root) {
            return None;
        }
        let shape = if stiffness > 0.0 {
            quality * (0.7 / stiffness)
        } else {
            DVec3::ZERO
        };
        let limit = 0.1 * min_edge.sqrt();
        Some(Correction {
            axis,
            offset: fit.offset(axis, min_edge, limit, self.policy, shape),
            area: gradient,
            volume: normal.length() / 6.0,
            limit,
        })
    }
}

/// Sum the signed change over the input faces, including all removals.
/// For a closed oriented mesh with vertex velocities da, db, dc, the
/// derivative of its signed volume is the sum of
/// (da + db + dc) dot ((b-a) cross (c-a)) / 6.
/// Terms along shared edges cancel by opposite incidence. Moving every
/// source vertex linearly to its final representative makes the area
/// vector quadratic in time, so Simpson integration is exact in real
/// arithmetic. The middle cross below is four times the midpoint value.
/// No disconnected component needs another component's origin.
#[inline]
fn fitted_integral_change(
    mesh: &Mesh,
    block: &[TriangleState],
    parents: &[usize],
    proposal: &[DVec3],
) -> (f64, f64) {
    let mut area = 0.0;
    let mut volume = 0.0;
    for face in block {
        let ids = mesh.triangles()[face.source as usize];
        let [a, b, c] = ids.map(|i| precise(mesh.vertices()[i as usize]));
        // Removed faces store report metadata in face.indices. Map their
        // original corners through the resolved representative table.
        let [x, y, z] = if face.active {
            face.indices.map(|i| proposal[i as usize])
        } else {
            ids.map(|i| proposal[parents[i as usize]])
        };
        let (u, v) = (b - a, c - a);
        let (s, t) = (y - x, z - x);
        let before = u.cross(v);
        let after = if face.active { s.cross(t) } else { DVec3::ZERO };
        area += after.length() - before.length();
        let displacement = (x - a) + (y - b) + (z - c);
        volume += displacement.dot(before + (u + s).cross(v + t) + after);
    }
    (area * 0.5, volume / 36.0)
}

#[test]
fn fitted_residual_handles_remote_components_and_removed_faces() {
    // At 2^70 the f64 spacing swallows the entire second component
    // after subtracting vertex zero. Both tetrahedra are valid f32 data.
    let far = 2.0_f32.powi(70);
    let side = 2.0_f32.powi(50);
    let mesh = Mesh::new(
        vec![
            [far; 3], [far + side, far, far],
            [far, far + side, far], [far, far, far + side],
            [0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
        ],
        vec![
            [0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3],
            [4, 6, 5], [4, 5, 7], [5, 6, 7], [6, 4, 7],
        ],
    ).unwrap();
    let mut faces: Vec<_> = mesh.triangles().iter().enumerate().map(|(i, &indices)| {
        TriangleState { indices, active: true, source: i as u32 }
    }).collect();
    let original: Vec<_> = mesh.vertices().iter().copied().map(precise).collect();
    let mut parents: Vec<_> = (0..original.len()).collect();
    let mut proposal = original.clone();
    for p in &mut proposal[4..] {
        *p *= 2.0;
    }
    assert_eq!(proposal[5] - original[0], proposal[4] - original[0]);
    let area = (3.0 + 3.0_f64.sqrt()) * 0.5;
    let check = |got: (f64, f64), want: (f64, f64)| {
        assert!((got.0 - want.0).abs() < 1.0e-13, "area {got:?} vs {want:?}");
        assert!((got.1 - want.1).abs() < 1.0e-13, "volume {got:?} vs {want:?}");
    };
    check(fitted_integral_change(&mesh, &faces, &parents, &proposal),
        (3.0 * area, 7.0 / 6.0));

    // Exercise the integration identity on a contraction. This is a
    // geometric fixture only. The topology pass would protect a tetrahedron.
    parents[7] = 4;
    proposal.clone_from(&original);
    // A simultaneous translation gives each removed face nonzero flux.
    // Leaving them out would corrupt the otherwise translation-free sum.
    for p in &mut proposal[4..7] {
        *p += DVec3::new(2.0, 3.0, 4.0);
    }
    proposal[7] = DVec3::splat(37.0);
    for i in [5, 7] {
        faces[i].active = false;
        faces[i].indices = [1, 4, 7];
    }
    faces[6].indices = [5, 6, 4];
    check(fitted_integral_change(&mesh, &faces, &parents, &proposal),
        (1.0 - area, -1.0 / 6.0));
}

/// Correct the first-order area and volume drift using the two derivatives
/// along each movable normal. Use one fixed reduction order on every worker
/// count. Near a singular system (e.g. a sphere) leave the local fit alone.
fn preserve_integrals(
    mesh: &Mesh,
    triangles: &[TriangleState],
    corrections: &[Correction],
    parents: &[usize],
    proposal: &mut [DVec3],
    parallel: bool,
    strength: f64,
) {
    let gram = |block: &[Correction]| {
        let mut aa = 0.0;
        let mut av = 0.0;
        let mut vv = 0.0;
        for c in block {
            aa += c.area * c.area;
            av += c.area * c.volume;
            vv += c.volume * c.volume;
        }
        (aa, av, vv)
    };
    let change = |block: &[TriangleState]| {
        fitted_integral_change(mesh, block, parents, proposal)
    };
    let (matrix, residual) = join(
        parallel,
        || {
            if parallel {
                corrections.par_chunks(2048).map(gram).collect::<Vec<_>>()
            } else {
                corrections.chunks(2048).map(gram).collect()
            }
        },
        || {
            if parallel {
                triangles.par_chunks(2048).map(change).collect::<Vec<_>>()
            } else {
                triangles.chunks(2048).map(change).collect()
            }
        },
    );
    let (mut aa, mut av, mut vv) = (0.0, 0.0, 0.0);
    for (a, b, c) in matrix {
        aa += a;
        av += b;
        vv += c;
    }
    let det = aa * vv - av * av;
    if det <= 0.0005 * aa * vv || !det.is_finite() {
        return;
    }
    let mut area = 0.0;
    let mut volume = 0.0;
    for (a, v) in residual {
        area += a;
        volume += v;
    }
    let g = strength * (area * vv - volume * av) / det;
    let h = strength * (volume * aa - area * av) / det;
    let adjust = |(p, c): (&mut DVec3, &Correction)| {
        if c.volume > 0.0 {
            let height = c.offset.dot(c.axis);
            let step = g * c.area + h * c.volume;
            *p += c.axis * ((height - step).clamp(-c.limit, c.limit) - height);
        }
    };
    if parallel {
        proposal.par_iter_mut().zip(corrections.par_iter()).with_min_len(512).for_each(adjust);
    } else {
        proposal.iter_mut().zip(corrections).for_each(adjust);
    }
}

/// The integral correction is shared only by a single connected surface.
/// A path of descending vertex IDs certifies connectivity without a visit
/// table. With arbitrary numbering, traverse the actual undirected links.
fn single_component(rows: &Adjacency, count: usize, parallel: bool) -> bool {
    if count < 2 {
        return true;
    }
    let descends = |v: usize| rows.row(v).iter().any(|w| (w.left as usize) < v);
    let ordered = if parallel {
        (1..count).into_par_iter().with_min_len(1024).all(descends)
    } else {
        (1..count).all(descends)
    };
    if ordered {
        return true;
    }

    let mut seen = vec![false; count];
    seen[0] = true;
    let mut work = vec![0u32];
    let mut remaining = count - 1;
    while let Some(v) = work.pop() {
        for edge in rows.row(v as usize) {
            let i = edge.left as usize;
            if !seen[i] {
                seen[i] = true;
                remaining -= 1;
                if remaining == 0 {
                    return true;
                }
                work.push(edge.left);
            }
        }
    }
    false
}

// A smooth patch may still have a few poorly shaped triangles, especially
// at a change of sampling density. Take a short tangent step only when the
// smallest mean ratio in the entire incident fan strictly improves
// at the final mesh precision. Visit the actual surviving faces. A
// rejected step must leave every previously accepted corner intact.
fn improve_thin_faces(
    surface: &Surface<'_>,
    triangles: &[TriangleState],
    corrections: &[Correction],
    proposal: &mut [DVec3],
    parallel: bool,
) {
    let floor = SHAPE * SHAPE;
    let metric = |u: DVec3, v: DVec3| {
        let perimeter = u.length_squared() + v.length_squared() + (u - v).length_squared();
        12.0 * u.cross(v).length_squared() / (perimeter * perimeter)
    };
    let poor = |t: &TriangleState| {
        if !t.active {
            return None;
        }
        let [a, b, c] = t.indices.map(|v| proposal[v as usize]);
        (metric(b - a, c - a) < floor).then_some(t.indices)
    };
    let faces: Vec<_> = if parallel {
        triangles.par_iter().with_min_len(2048).filter_map(poor).collect()
    } else {
        triangles.iter().filter_map(poor).collect()
    };
    if faces.is_empty() {
        return;
    }
    // Apply changes in vertex order even if parallel collection reordered the faces.
    let mut ids: Vec<u32> = faces.into_iter().flatten().collect();
    ids.sort_unstable();
    ids.dedup();
    for vertex in ids {
        let i = vertex as usize;
        let axis = corrections[i].axis;
        if axis == DVec3::ZERO {
            continue;
        }
        let center = proposal[i];
        let mut worst = floor;
        let mut closest = f64::MAX;
        let mut direction = DVec3::ZERO;
        let mut incident: SmallVec<[u32; 10]> = SmallVec::new();
        for index in surface.cluster(i) {
            for w in surface.rows.row(index) {
                let t = &triangles[w.face as usize];
                if !t.active {
                    continue;
                }
                let a = surface.parents[w.left as usize];
                let b = surface.parents[w.right as usize];
                debug_assert!(a != b && a != i && b != i);
                debug_assert!(t.indices.contains(&vertex));
                let u = proposal[a] - center;
                let v = proposal[b] - center;
                let [p, q, r] = t.indices.map(|v| proposal[v as usize]);
                let q = metric(q - p, r - p);
                if q < worst {
                    worst = q;
                    let face = u.cross(v);
                    let sum = u.length_squared() + v.length_squared() + (u - v).length_squared();
                    direction = (u - v).cross(face) / face.length_squared() + (u + v) * (2.0 / sum);
                }
                closest = closest.min(u.length_squared());
                incident.push(w.face);
            }
        }
        if worst == floor || worst <= 0.0 {
            continue;
        }
        direction -= axis * axis.dot(direction);
        let length = direction.length_squared();
        if length <= 0.0 || !length.is_finite() {
            continue;
        }
        let amount = 0.25 * (SHAPE / worst.sqrt() - 1.0);
        let delta = direction * (amount / length).min(0.099 * (closest / length).sqrt());
        let Some(next) = round_to_mesh_position(center + delta) else {
            continue;
        };
        if next == center || next.distance_squared(center) > 0.01 * closest {
            continue;
        }
        let valid = incident.iter().all(|&id| {
            let t = &triangles[id as usize];
            let points = t.indices.map(|v| if v == vertex { next } else { proposal[v as usize] });
            let [a, b, c] = points;
            if metric(b - a, c - a) <= worst {
                return false;
            }
            let original = surface.mesh.triangles()[t.source as usize]
                .map(|v| surface.mesh.vertices()[v as usize]);
            let old = t.indices.map(|v| surface.positions[v as usize].as_vec3().to_array());
            let new = points.map(|v| v.as_vec3().to_array());
            acceptable(original, old, new, surface.policy.crease_shape, 0.5).is_ok()
        });
        if valid {
            proposal[i] = next;
        }
    }
}

fn settle(
    mesh: &Mesh,
    rows: &Adjacency,
    parents: &[usize],
    vertices: &[VertexState],
    triangles: &[TriangleState],
    next: &[u32],
    parallel: bool,
    policy: &'static FitPolicy,
    connected: Option<&std::sync::OnceLock<bool>>,
) -> Vec<DVec3> {
    let positions: Vec<_> = if parallel {
        vertices.par_iter().with_min_len(1024).map(|v| v.position).collect()
    } else {
        vertices.iter().map(|v| v.position).collect()
    };
    let surface = Surface { mesh, rows, parents, next, positions: &positions, policy };
    let update = |i| surface.fit(i).unwrap_or_default();
    let corrections: Vec<_> = if parallel {
        (0..vertices.len()).into_par_iter().with_min_len(128).map(update).collect()
    } else {
        (0..vertices.len()).map(update).collect()
    };
    let mut proposal: Vec<_> = if parallel {
        positions.par_iter().zip(corrections.par_iter()).with_min_len(512)
            .map(|(&p, c)| p + c.offset).collect()
    } else {
        positions.iter().zip(&corrections).map(|(&p, c)| p + c.offset).collect()
    };
    // A residual from another shell must not move this surface.
    let check = || single_component(rows, positions.len(), parallel);
    if connected.map_or_else(check, |cached| *cached.get_or_init(check)) {
        preserve_integrals(mesh, triangles, &corrections, parents, &mut proposal, parallel, policy.integral_step);
    }
    // Preserve signed zero on untouched components. Small steps and even
    // correctly rounded displacements must still pass the public guards.
    let round = |(p, &old): (&mut DVec3, &DVec3)| {
        *p = if *p == old { old } else { round_to_mesh_position(*p).unwrap_or(old) };
    };
    if parallel {
        proposal.par_iter_mut().zip(positions.par_iter()).with_min_len(512).for_each(round);
    } else {
        proposal.iter_mut().zip(&positions).for_each(round);
    }
    // Reverting a corner can invalidate its neighbors. Check all faces
    // once, then only faces touched by a reverted vertex. A source corner
    // belongs to exactly one final cluster. Its row is scanned at most
    // once, since the cluster's correction can be reverted only once.
    let failed = |t: &TriangleState, proposed: &[DVec3]| {
        if !t.active {
            return None;
        }
        let old = t.indices.map(|v| positions[v as usize].as_vec3().to_array());
        let new = t.indices.map(|v| proposed[v as usize].as_vec3().to_array());
        let original = mesh.triangles()[t.source as usize].map(|v| mesh.vertices()[v as usize]);
        let relative = if policy.improve_shape { 0.5 } else { policy.relative_shape };
        acceptable(original, old, new, policy.crease_shape, relative).err().map(|_| t.indices)
    };
    let mut rejected: Vec<_> = if parallel {
        triangles.par_iter().with_min_len(512).filter_map(|t| failed(t, &proposal)).collect()
    } else {
        triangles.iter().filter_map(|t| failed(t, &proposal)).collect()
    };
    let mut changed = Vec::new();
    while !rejected.is_empty() {
        if rejected.iter().any(|ids| ids.iter().all(|&id| {
            proposal[id as usize] == positions[id as usize]
        })) {
            // Leave all certified contractions untouched on a failed
            // final predicate that no correction can change.
            return positions;
        }
        for face in rejected.drain(..) {
            for vertex in face {
                let id = vertex as usize;
                if proposal[id] != positions[id] {
                    proposal[id] = positions[id];
                    changed.push(id);
                }
            }
        }
        debug_assert!(!changed.is_empty());
        for root in changed.drain(..) {
            for source in surface.cluster(root) {
                for w in rows.row(source) {
                    if let Some(face) = failed(&triangles[w.face as usize], &proposal) {
                        rejected.push(face);
                    }
                }
            }
        }
    }
    if policy.improve_shape {
        improve_thin_faces(&surface, triangles, &corrections, &mut proposal, parallel);
    }
    proposal
}

// Classification and ownership come from the device on every call.
// Reuse the host status words for the local vertex indices. Only ranks
// and source rows are consulted when the device delegates a long fan.
#[derive(Clone, Copy)]
pub(crate) struct FirstPass<'a> {
    order: &'a [u32],
    local: &'a [u32],
    fixed: &'a FixedSource,
    valid: bool,
}

#[cfg(feature = "gpu-core")]
impl<'a> FirstPass<'a> {
    pub(crate) fn new(
        order: &'a [u32],
        ranks: &[u32],
        status: &'a mut [u32],
        fixed: &'a FixedSource,
    ) -> Self {
        let width = patch_width(order.len());
        let valid = order.chunks(width).all(|group| {
            let mut next = 0;
            group.iter().all(|&id| {
                let v = id as usize;
                let movable = match status[v] {
                    1 => false,
                    2 => true,
                    3 if closed_fan(fixed.rows.row(v)) => {
                        fixed.rows.row(v).iter().all(|w| ranks[w.left as usize] <= ranks[v])
                    }
                    _ => return false,
                };
                // A single patch contains all endpoints, in index order.
                status[v] = if movable || order.len() <= width {
                    next += 1;
                    next - 1
                } else {
                    id | EXTERIOR
                };
                true
            })
        });
        Self { order, local: status, fixed, valid }
    }
}

pub(crate) struct FixedSource {
    rows: Adjacency,
    terms: (TopologyReport, (f64, f64)),
    connected: std::sync::OnceLock<bool>,
    initial: std::sync::OnceLock<Option<InitialScores>>,
}

// Only the unmodified input edge scores are reusable. Ownership, patch
// budgets, validation, all collapses and the complete report are per call.
struct InitialEdge {
    a: u16,
    b: u16,
    point: [f32; 3],
    rank: u32,
}

type PatchScores = std::sync::OnceLock<Option<Vec<InitialEdge>>>;

struct InitialScores {
    local: Vec<u32>,
    policy: &'static FitPolicy,
    patches: Vec<PatchScores>,
}

impl InitialScores {
    fn new(local: &[u32], width: usize, policy: &'static FitPolicy) -> Option<Self> {
        // Bound the entire optional allocation per prepared input. No
        // score storage is needed for one-shot CPU calls or later passes.
        let limit = if usize::BITS == 32 { 8 } else { 96 } * 1024 * 1024;
        let count = local.len().div_ceil(width);
        let bytes = local.len().checked_mul(size_of::<u32>() + 3 * size_of::<InitialEdge>())?
            .checked_add(count.checked_mul(size_of::<PatchScores>())?)?;
        if bytes > limit {
            return None;
        }
        let mut indices = Vec::new();
        indices.try_reserve_exact(local.len()).ok()?;
        indices.extend_from_slice(local);
        let mut patches = Vec::new();
        patches.try_reserve_exact(count).ok()?;
        patches.resize_with(count, PatchScores::new);
        Some(Self { local: indices, policy, patches })
    }

    fn matches(&self, local: &[u32], policy: &FitPolicy) -> bool {
        self.policy.normalize == policy.normalize
            && self.policy.edge_penalty.to_bits() == policy.edge_penalty.to_bits()
            && self.policy.improve_shape == policy.improve_shape
            && self.local == local
    }
}

impl Buckets {
    fn initial_scores(&self, vertices: usize) -> Option<Vec<InitialEdge>> {
        if self.overflowed || self.entries.len() > 3 * vertices {
            return None;
        }
        let mut scores = Vec::new();
        scores.try_reserve_exact(self.entries.len()).ok()?;
        scores.extend(self.entries.iter().map(|e| InitialEdge {
            a: e.a, b: e.b, point: e.point, rank: e.rank,
        }));
        Some(scores)
    }
}

// Near a regular triangular lattice, the lengths of adjacent edges
// convey local scale. On irregular triangulations an edge-length term
// can suppress good fits across an intentional change of sampling.
fn regular_grid(rows: &Adjacency, vertices: &[VertexState], parallel: bool) -> bool {
    let regular = |(i, v): (usize, &VertexState)| {
        if rows.row(i).len() != 6 {
            return 0;
        }
        let q = v.quadric;
        let trace = q.xx + q.yy + q.zz;
        let spread = q.xx * q.yy + q.yy * q.zz + q.zz * q.xx
            - q.xy * q.xy - q.yz * q.yz - q.xz * q.xz;
        // The same two-direction support test as on a coarse patch.
        // Long parallel strips and sharp rims need the ordinary cost.
        usize::from(spread > 0.0 && spread < 0.02 * trace * trace
            && q.matrix().determinant() * trace > 0.08 * spread * spread)
    };
    let count: usize = if parallel {
        vertices.par_iter().enumerate().with_min_len(1024).map(regular).sum()
    } else {
        vertices.iter().enumerate().map(regular).sum()
    };
    count >= vertices.len() - vertices.len() / 3
}

fn patch_width(vertices: usize) -> usize {
    vertices.div_ceil(64).next_power_of_two().clamp(1280, 6144)
}

fn ranks(count: usize, order: &[u32], width: usize) -> Vec<u32> {
    let mut rank = vec![0_u32; count];
    for (i, &v) in order.iter().enumerate() {
        rank[v as usize] = (i / width) as u32;
    }
    rank
}

fn parallel_setup(mesh: &Mesh) -> bool {
    mesh.triangle_count() >= PARALLEL_SETUP_TRIANGLES
        && threads_available()
        && !inside_thread_pool()
        && !sequential_setup_forced()
}

#[cfg(feature = "gpu-core")]
pub(crate) fn prepare(mesh: &Mesh) -> Option<(Vec<u32>, Vec<u32>, FixedSource)> {
    let count = mesh.vertex_count();
    if count == 0 || count >= EXTERIOR as usize {
        return None;
    }
    let width = patch_width(count);
    let parallel = parallel_setup(mesh);
    let order = spatial_order(mesh, width, parallel)?;
    let rank = ranks(count, &order, width);
    let (rows, terms) = join(
        parallel,
        || Adjacency::source(mesh),
        || closed_report(mesh, parallel, true),
    );
    Some((order, rank, FixedSource {
        rows: rows?, terms, connected: Default::default(), initial: Default::default(),
    }))
}

pub(super) fn fit_surface(
    mesh: &Mesh,
    target: usize,
    links: Option<FirstPass<'_>>,
    parallel: bool,
) -> Result<Option<MeshSimplifyResult>> {
    if links.is_some_and(|layout| !layout.valid) {
        return Ok(None);
    }
    let desired = (mesh.triangle_count() - target) / 2;
    let large_cut = target <= mesh.triangle_count() / 3;
    let small_cut = target >= mesh.triangle_count() - mesh.triangle_count() / 3;
    let policy = if large_cut {
        &LARGE_CUT
    } else if small_cut {
        &SMALL_CUT
    } else {
        &STANDARD_FIT
    };
    let width = patch_width(mesh.vertex_count());
    let ((adjacency, checked), (order, ((topology_before, (area_before, volume_before)), mut triangles))) = join(
        parallel,
        || {
            let adjacency = match links {
                Some(layout) => Some(std::borrow::Cow::Borrowed(&layout.fixed.rows)),
                None => Adjacency::source(mesh).map(std::borrow::Cow::Owned),
            };
            let checked = adjacency.as_ref().and_then(|rows| checked_vertices(mesh, rows, parallel, links));
            (adjacency, checked)
        },
        || join(
            parallel,
            || match links {
                Some(layout) => Some(layout.order.to_vec()),
                None => spatial_order(mesh, width, parallel),
            },
            || join(
                parallel,
                || match links {
                    Some(layout) => layout.fixed.terms.clone(),
                    None => closed_report(mesh, parallel, true),
                },
                || mesh.triangles().iter().enumerate().map(|(index, &indices)| TriangleState {
                    indices,
                    active: true,
                    source: index as u32,
                }).collect::<Vec<_>>(),
            ),
        ),
    );
    let (Some(source_rows), Some((mut vertices, mut metrics)), Some(mut order)) =
        (adjacency, checked, order)
    else {
        return Ok(None);
    };
    if topology_before.degenerate_triangles != 0 {
        return Ok(None);
    }

    let policy = if order.len() <= width && coarse_curvature(&vertices) {
        &COARSE_CURVATURE
    } else if order.len() > width && !small_cut && !large_cut
        && regular_grid(&source_rows, &vertices, parallel)
    {
        &FINE_FIT
    } else {
        policy
    };
    let mut channels = ChannelState::source(mesh);
    let mut roots: Vec<_> = (0..mesh.vertex_count()).collect();
    let mut blends = Vec::with_capacity(desired);
    let mut maximum_error = 0.0_f64;
    let mut accumulated_error = 0.0;
    let mut rejections = SimplifyRejectionSummary::default();
    // A patch has at most MAX_PATCH vertices. Even a complete graph and a
    // full refresh after every step fit u32. Use u64 for the cross-patch
    // totals, especially when running on a 32-bit target.
    let mut attempts = desired as u64;
    let mut stale = 0_u64;
    // A later pass can coarsen across boundaries left by a previous pass.
    let (first, second) = if order.len() <= width {
        (desired, 0)
    } else if large_cut {
        let first = (desired as u64 * 40 / 100) as usize;
        (first, (desired - first) / 2)
    } else {
        let second = desired.div_ceil(5);
        (desired - second, second)
    };
    let widths = if large_cut {
        [width, (width * 4).min(MAX_PATCH), MAX_PATCH]
    } else {
        [width, width * 3 / 4, width]
    };
    let counts = [first, second, desired - first - second];
    for (pass, count) in counts.into_iter().enumerate() {
        if count == 0 {
            continue;
        }
        let width = widths[pass];
        let rebuilt;
        let rows: &Adjacency = if pass == 0 {
            &source_rows
        } else {
            // Change both the patch boundaries and their precedence so a
            // previously frozen edge can participate in the second pass.
            order.retain(|&v| vertices[v as usize].active);
            let shift = (width / 2).min(order.len());
            order.rotate_left(shift);
            order.reverse();
            let Some(active) = Adjacency::remaining(mesh.vertex_count(), &triangles) else {
                return Ok(None);
            };
            rebuilt = active;
            &rebuilt
        };
        #[cfg(test)]
        if pass != 0 {
            check_placement_history(mesh, &source_rows, &vertices, &blends);
        }
        let initial = if pass == 0 { links } else { None };
        let proposals = sequences(mesh, &vertices, rows, count, width, &order, parallel, initial, policy);
        let Some(counts) = select_prefixes(&proposals, count) else {
            return Ok(None);
        };
        for (schedule, &take) in proposals.iter().zip(&counts) {
            for &(before, skipped) in &schedule.rejected {
                if before as usize >= take {
                    break;
                }
                attempts += (skipped.policy_or_link_condition + skipped.normal_deviation
                    + skipped.triangle_area + skipped.duplicate_facet) as u64;
                if attempts > usize::MAX as u64 {
                    return Ok(None);
                }
                rejections.policy_or_link_condition += skipped.policy_or_link_condition;
                rejections.normal_deviation += skipped.normal_deviation;
                rejections.triangle_area += skipped.triangle_area;
                rejections.duplicate_facet += skipped.duplicate_facet;
            }
        }
        // Each stream visits the selected prefixes in exactly the original
        // order. Errors depend on metrics, provenance depends on vertices,
        // and face remapping needs only the completed root table.
        let previous = blends.len();
        let measure = || {
            for (step, ahead) in selected_steps(&proposals, &counts) {
                if let Some(next) = ahead {
                    prefetch(&metrics[next.low as usize]);
                    prefetch(&metrics[next.high as usize]);
                }
                stale += u64::from(step.stale);
                let low = step.low as usize;
                let high = step.high as usize;
                metrics[low] = metrics[low] + metrics[high];
                let error = metrics[low].evaluate(precise(step.point));
                maximum_error = maximum_error.max(error);
                accumulated_error += error;
            }
        };
        let place = || {
            for (step, ahead) in selected_steps(&proposals, &counts) {
                if let Some(next) = ahead {
                    prefetch(&vertices[next.low as usize]);
                    prefetch(&vertices[next.high as usize]);
                }
                let low = step.low as usize;
                let high = step.high as usize;
                debug_assert!(vertices[low].active && vertices[high].active && low < high);
                channels.blend(low, high, step.fraction);
                let node = mesh.vertex_count() + blends.len();
                blends.push(ProvenanceBlend {
                    left: vertices[low].provenance_node,
                    right: vertices[high].provenance_node,
                    right_weight: step.fraction,
                });
                vertices[low].provenance_node = node;
                // Each subsequent pass needs the union of every input
                // plane absorbed so far, including intermediate passes.
                if previous + count < desired {
                    vertices[low].quadric = vertices[low].quadric + vertices[high].quadric;
                }
                vertices[low].position = precise(step.point);
                vertices[high].active = false;
            }
        };
        let remap = || {
            for (index, (step, ahead)) in selected_steps(&proposals, &counts).enumerate() {
                if let Some(next) = ahead {
                    for face in next.removed {
                        prefetch(&triangles[face as usize]);
                    }
                }
                roots[step.high as usize] = step.low as usize;
                for &face in &step.removed {
                    let t = &mut triangles[face as usize];
                    debug_assert!(t.active);
                    t.active = false;
                    t.indices = [(previous + index + 1) as u32, step.low, step.high];
                }
            }
            resolve_cluster_roots(&mut roots);
            let update = |t: &mut TriangleState| {
                if !t.active {
                    return true;
                }
                t.indices = t.indices.map(|id| roots[id as usize] as u32);
                let [a, b, c] = t.indices;
                a != b && b != c && a != c
            };
            if parallel {
                triangles.par_iter_mut().with_min_len(2048).all(update)
            } else {
                triangles.iter_mut().all(update)
            }
        };
        let (valid, _) = join(parallel, remap, || join(parallel, measure, place));
        if !valid {
            return Ok(None);
        }
    }
    debug_assert_eq!(blends.len(), desired);
    let Ok(stale_count) = usize::try_from(stale) else { return Ok(None) };
    rejections.stale_candidates = stale_count;
    drop(metrics);
    let next = cluster_lists(&roots);
    let fitted = (policy.fit_single || first < desired).then(|| {
        settle(
            mesh, &source_rows, &roots, &vertices, &triangles, &next, parallel, policy,
            links.map(|layout| &layout.fixed.connected),
        )
    });
    drop(source_rows);
    let output = emit(
        mesh, &vertices, &triangles, &channels, &roots, &next, &blends, desired, parallel, fitted,
    )?;
    let ((topology_after, (area_after, volume_after)), (max_displacement, rms_displacement)) = join(
        parallel,
        || join(parallel, || closed_report(&output.mesh, parallel, false), || output.mesh.fingerprint()).0,
        || source_displacement(mesh, &output),
    );
    if topology_after.degenerate_triangles != 0 || output.mesh.triangle_count() != target {
        return Ok(None);
    }
    Ok(Some(MeshSimplifyResult {
        mesh: output.mesh,
        report: MeshSimplifyReport {
            topology_before,
            topology_after,
            requested_triangle_count: target,
            achieved_triangle_count: target,
            stop_reason: SimplifyStopReason::TargetReached,
            candidate_attempts: attempts as usize,
            accepted_collapses: desired,
            accepted_boundary_collapses: 0,
            accepted_non_manifold_collapses: 0,
            accepted_orientation_conflict_collapses: 0,
            constraints: SimplifyConstraintSummary::default(),
            rejections,
            maximum_accepted_quadric_error: maximum_error,
            accumulated_quadric_error: accumulated_error,
            maximum_source_vertex_displacement: max_displacement,
            rms_source_vertex_displacement: rms_displacement,
            surface_area_before: area_before,
            surface_area_after: area_after,
            signed_volume_before: volume_before,
            signed_volume_after: volume_after,
            source_vertex_to_output: output.source_vertex_to_output,
            vertex_provenance: output.vertex_provenance,
            source_triangle_to_output: output.source_triangle_to_output,
            output_triangle_sources: output.output_triangle_sources,
            triangle_removals: output.removals,
        },
    }))
}

// Result's Rayon collector stops at the first error by erasing the
// iterator length. Keep the exact output length here so workers can
// write into the final vector in place. No partial row can escape.
fn indexed_provenance(
    count: usize,
    row: impl Fn(usize) -> Result<SimplifyVertexProvenance> + Sync,
) -> Result<Vec<SimplifyVertexProvenance>> {
    let failed = std::sync::OnceLock::new();
    let values = (0..count).into_par_iter().with_min_len(256).map(|i| {
        if failed.get().is_none() {
            match row(i) {
                Ok(value) => return value,
                Err(error) => { let _ = failed.set(error); }
            }
        }
        SimplifyVertexProvenance {
            output_vertex: 0,
            representative_source_vertex: 0,
            source_vertices: Vec::new(),
            contributions: Vec::new(),
        }
    }).collect();
    match failed.into_inner() {
        Some(error) => Err(error),
        None => Ok(values),
    }
}

fn cluster_lists(parents: &[usize]) -> Vec<u32> {
    let mut next = vec![NONE; parents.len()];
    for (index, &root) in parents.iter().enumerate() {
        if root != index {
            next[index] = next[root];
            next[root] = index as u32;
        }
    }
    next
}

fn fitted_contributions(
    node: usize,
    count: usize,
    blends: &[ProvenanceBlend],
) -> Result<Vec<SimplifyVertexContribution>> {
    // A leaf and a pair of ordered leaves need neither a stack nor sorting.
    // Use the same push order, zero-weight rule and ID checks as expansion.
    let mut values = Vec::new();
    let mut push = |id, weight| -> Result<()> {
        if weight != 0.0 {
            values.push(SimplifyVertexContribution {
                source_vertex: checked_public_id(id, "contributing source vertex")?,
                weight,
            });
        }
        Ok(())
    };
    if node < count {
        push(node, 1.0)?;
    } else {
        let blend = blends[node - count];
        if blend.left >= blend.right || blend.right >= count || !blend.right_weight.is_finite() {
            return expand_contributions(node, count, blends);
        }
        push(blend.left, 1.0 - blend.right_weight)?;
        push(blend.right, blend.right_weight)?;
    }
    Ok(values)
}

struct EmittedFaces {
    faces: Vec<[u32; 3]>,
    reverse: Vec<u32>,
    forward: Vec<Option<u32>>,
    removals: Vec<SimplifyTriangleRemoval>,
}

fn compact_faces(
    triangles: &[TriangleState],
    mapped: &[Option<u32>],
    accepted: usize,
    parallel: bool,
) -> EmittedFaces {
    let triangle_count = triangles.len() - 2 * accepted;
    let mut faces = Vec::with_capacity(triangle_count);
    let mut reverse = Vec::with_capacity(triangle_count);
    let mut forward = Vec::with_capacity(triangles.len());
    let mut removals = Vec::with_capacity(2 * accepted);
    let removal = |t: &TriangleState| {
        let [accepted_collapse, low, high] = t.indices;
        SimplifyTriangleRemoval {
            source_triangle: t.source,
            accepted_collapse,
            reason: SimplifyTriangleRemovalReason::CollapsedEdge {
                representative_edge: [low, high],
            },
        }
    };
    if !parallel || triangles.is_empty() {
        for t in triangles {
            if t.active {
                forward.push(Some(faces.len() as u32));
                reverse.push(t.source);
                faces.push(t.indices.map(|v| mapped[v as usize].unwrap()));
            } else {
                removals.push(removal(t));
                forward.push(None);
            }
        }
        return EmittedFaces { faces, reverse, forward, removals };
    }

    // Each block contributes two ordered subsequences, live faces and
    // removals. Count the former while initializing the final storage.
    const BLOCKS: usize = 32;
    let span = triangles.len().div_ceil(BLOCKS);
    let mut counts = [0_usize; BLOCKS];
    rayon::join(
        || {
            counts.par_iter_mut().zip(triangles.par_chunks(span)).for_each(|(len, block)| {
                *len = block.iter().map(|t| usize::from(t.active)).sum();
            });
        },
        || rayon::join(
            || {
                faces.resize(triangle_count, [0; 3]);
                reverse.resize(triangle_count, 0);
            },
            || rayon::join(
                || forward.resize(triangles.len(), None),
                || removals.resize(2 * accepted, SimplifyTriangleRemoval {
                    source_triangle: 0,
                    accepted_collapse: 0,
                    reason: SimplifyTriangleRemovalReason::CollapsedEdge {
                        representative_edge: [0, 0],
                    },
                }),
            ),
        ),
    );
    fn take<'a, T>(tail: &mut &'a mut [T], count: usize) -> &'a mut [T] {
        let (block, rest) = std::mem::take(tail).split_at_mut(count);
        *tail = rest;
        block
    }
    let mut input = triangles.chunks(span);
    let mut active = faces.as_mut_slice();
    let mut back = reverse.as_mut_slice();
    let mut ahead = forward.as_mut_slice();
    let mut dead = removals.as_mut_slice();
    let work = counts.map(|live| {
        let block = input.next().unwrap_or_default();
        let first = triangle_count - active.len();
        (
            block, first, take(&mut active, live), take(&mut back, live),
            take(&mut ahead, block.len()), take(&mut dead, block.len() - live),
        )
    });
    work.into_par_iter().for_each(|(block, first, out, rev, fwd, removed)| {
        let mut kept = 0;
        for (i, (slot, t)) in fwd.iter_mut().zip(block).enumerate() {
            if t.active {
                *slot = Some((first + kept) as u32);
                rev[kept] = t.source;
                out[kept] = t.indices.map(|v| mapped[v as usize].unwrap());
                kept += 1;
            } else {
                removed[i - kept] = removal(t);
            }
        }
    });
    EmittedFaces { faces, reverse, forward, removals }
}

// Each surviving vertex has one nonempty closed fan. The contraction scan
// also left the removal record in the inactive triangle's three free slots.
fn emit(
    source: &Mesh,
    vertices: &[VertexState],
    triangles: &[TriangleState],
    channels: &ChannelState,
    roots: &[usize],
    next: &[u32],
    blends: &[ProvenanceBlend],
    accepted: usize,
    parallel: bool,
    fitted: Option<Vec<DVec3>>,
) -> Result<OutputBuild> {
    let vertex_count = vertices.len() - accepted;
    let mut kept = Vec::with_capacity(vertex_count);
    let mut mapped = Vec::<Option<u32>>::with_capacity(vertices.len());
    let mut points = Vec::with_capacity(vertex_count);
    for (vertex, &root) in roots.iter().enumerate() {
        let output = if vertex == root {
            let output = kept.len() as u32;
            kept.push(vertex);
            let point = match &fitted {
                Some(positions) => positions[vertex],
                None => vertices[vertex].position,
            };
            points.push(point.as_vec3().to_array());
            Some(output)
        } else {
            mapped[root]
        };
        mapped.push(output);
    }
    drop(fitted);
    let (provenance, (mesh, reverse, forward, removals)) = join(
        parallel,
        || {
            let collect = |output: usize| -> Result<SimplifyVertexProvenance> {
                let root = kept[output];
                let mut sources = Vec::with_capacity(2);
                let mut id = root as u32;
                while id != NONE {
                    sources.push(id);
                    id = next[id as usize];
                }
                // All children have higher IDs than the representative and
                // were prepended in ascending order.
                sources[1..].reverse();
                Ok(SimplifyVertexProvenance {
                    output_vertex: output as u32,
                    representative_source_vertex: root as u32,
                    source_vertices: sources,
                    contributions: fitted_contributions(
                        vertices[root].provenance_node, source.vertex_count(), blends,
                    )?,
                })
            };
            if parallel {
                indexed_provenance(kept.len(), collect)
            } else {
                (0..kept.len()).map(collect).collect::<Result<Vec<_>>>()
            }
        },
        || {
            let EmittedFaces { faces, reverse, forward, removals } =
                compact_faces(triangles, &mapped, accepted, parallel);
            let attributes = if channels.normals.is_none() && channels.tangents.is_none()
                && channels.tex_coords.is_none() && channels.colors.is_none()
            {
                MeshAttributes::default()
            } else {
                let values = kept.iter().map(|&i| channels.vertex(i)).collect::<Vec<_>>();
                channels_to_attributes(source.attributes(), &values)
            };
            let materials = source.triangle_materials().map(|values| {
                reverse.iter().map(|&id| values[id as usize]).collect::<Vec<_>>()
            });
            // The deferred constructor validates in parallel. The final
            // topology branch fills the same fingerprint before return.
            let mesh = if parallel {
                Mesh::new_with_attributes_deferred(points, faces, attributes, materials)
            } else {
                Mesh::new_with_attributes(points, faces, attributes, materials)
            };
            (mesh, reverse, forward, removals)
        },
    );
    Ok(OutputBuild {
        vertex_provenance: provenance?,
        mesh: mesh?,
        source_vertex_to_output: mapped,
        source_triangle_to_output: forward,
        output_triangle_sources: reverse,
        removals,
    })
}

#[cfg(target_arch = "x86_64")]
#[test]
fn fitted_four_optima_match_scalar_placement_and_full_cost_bits() {
    if !std::is_x86_feature_detected!("avx") {
        return;
    }
    let mesh = crate::primitives::deformed_sphere(1.0, 32, 16).unwrap();
    let rows = Adjacency::source(&mesh).unwrap();
    let (states, _) = checked_vertices(&mesh, &rows, false, None).unwrap();
    let record = |position, quadric| Vertex {
        position, quadric, fan: SmallVec::new(), source: 0, version: 0,
    };
    let mut verts: Vec<_> = states.iter()
        .map(|v| record(v.position.as_vec3().to_array(), v.quadric))
        .collect();
    let big = f64::from(f32::MAX);
    let anchor = verts.len();
    // A solution inside the clipping radius can still overflow f32.
    verts.push(record([f32::MAX, 0.0, -0.0], Quadric {
        xx: 1.0, yy: 1.0, zz: 1.0, xw: -1.25 * big,
        ww: (1.25 * big) * (1.25 * big), ..Quadric::default()
    }));
    verts.push(record([-f32::MAX, 0.0, 0.0], Quadric::default()));
    for z in [0.0, 0.999e-15, 1.0e-15, 1.001e-15, 1.0] {
        verts.push(record([-0.0, 1.0, -1.0], Quadric {
            xx: 1.0, yy: 1.0, zz: z, xw: -0.25, ww: 0.0625, ..Quadric::default()
        }));
    }
    for s in [f32::from_bits(1), f32::MIN_POSITIVE, 1.0, f32::MAX] {
        let v = f64::from(s);
        verts.push(record([-s, -0.0, s], Quadric::plane(DVec3::X, v, v)));
    }
    let enc = |(p, c): ([f32; 3], f64)| (p.map(f32::to_bits), c.to_bits());
    let check = |start: [&Vertex; 4], end: [&Vertex; 4]| {
        // SAFETY: feature detection above covers all calls.
        let scores = unsafe { four_optima(start, end) };
        for i in 0..4 {
            let (a, b) = (start[i], end[i]);
            let expected = optimum(a.quadric + b.quadric, precise(a.position), precise(b.position));
            assert_eq!(scores[i].map(enc), expected.map(enc));
        }
    };
    check([&verts[anchor]; 4], [&verts[anchor + 1]; 4]);
    for i in 0..verts.len() {
        let a = std::array::from_fn(|j| &verts[(i + j) % verts.len()]);
        let b = std::array::from_fn(|j| &verts[(i * 31 + 17 * j) % verts.len()]);
        check(a, b);
        check(b, a);
    }
    for i in anchor + 2..verts.len() {
        let zero = record([0.0, -0.0, 0.0], Quadric::default());
        check([&verts[i]; 4], [&zero; 4]);
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn fitted_groups_keep_initial_and_refresh_bucket_order() {
    let mesh = crate::primitives::deformed_sphere(1.0, 32, 16).unwrap();
    let rows = Adjacency::source(&mesh).unwrap();
    let (states, _) = checked_vertices(&mesh, &rows, false, None).unwrap();
    let build = || Patch {
        policy: &STANDARD_FIT,
        mesh: &mesh,
        current: &states,
        vertices: states.iter().enumerate().map(|(i, v)| Vertex {
            position: v.position.as_vec3().to_array(),
            quadric: v.quadric,
            source: (states.len() - 1 - i) as u32,
            version: (i % 61) as _,
            fan: rows.row(i).iter().copied().map(|mut w| {
                if w.left % 11 == 0 {
                    w.left |= EXTERIOR;
                }
                w
            }).collect(),
        }).collect(),
        queue: Buckets::new(states.len()),
    };
    let entry = |e: Entry| (e.a, e.b, e.versions, e.rank, e.point.map(f32::to_bits), e.next);
    for count in [0, 1, 2, 3, 4, 7, 8, 19, states.len()] {
        for initial in [true, false] {
            let mut scalar = build();
            let mut grouped = build();
            for i in 0..count {
                for index in 0..scalar.vertices[i].fan.len() {
                    let other = scalar.vertices[i].fan[index].left;
                    if !initial || (i as u32) < other {
                        scalar.score(i as u32, other);
                    }
                }
            }
            if initial {
                grouped.score_rows::<true>(0..count);
            } else {
                grouped.score_rows::<false>(0..count);
            }
            assert_eq!(grouped.queue.overflowed, scalar.queue.overflowed);
            while let Some(expected) = scalar.queue.pop() {
                assert_eq!(grouped.queue.pop().map(entry), Some(entry(expected)));
            }
            assert!(grouped.queue.pop().is_none());
        }
    }
}

#[test]
fn fitted_bulk_rows_preserve_identity_and_permuted_sequences() {
    let mesh = crate::primitives::deformed_sphere(1.0, 32, 16).unwrap();
    let rows = Adjacency::source(&mesh).unwrap();
    let (states, _) = checked_vertices(&mesh, &rows, false, None).unwrap();
    let mut order: Vec<_> = (0..states.len() as u32).collect();
    let goal = states.len() / 3;
    let key = |step: &Step| (
        step.low, step.high, step.removed, step.point.map(f32::to_bits),
        step.fraction.to_bits(), step.prefix, step.stale,
    );
    for shift in [0, 31, 97] {
        order.rotate_left(shift);
        let mut local = vec![NONE; states.len()];
        for (i, &id) in order.iter().enumerate() {
            local[id as usize] = i as u32;
        }
        let mut vertices = Vec::with_capacity(order.len());
        for &id in &order {
            let mut fan = SmallVec::new();
            for w in rows.row(id as usize) {
                fan.push(Wedge {
                    left: local[w.left as usize], right: local[w.right as usize], face: w.face,
                });
            }
            vertices.push(Vertex {
                position: states[id as usize].position.as_vec3().to_array(),
                quadric: states[id as usize].quadric, source: id, version: 0, fan,
            });
        }
        let queue = Buckets::new(vertices.len());
        let reference = Patch {
            policy: &STANDARD_FIT,
            mesh: &mesh,
            current: &states,
            vertices,
            queue,
        }.plan(goal, 0, None, None);
        let result = sequences(
            &mesh, &states, &rows, goal, 1024, &order, false, None, &STANDARD_FIT,
        );
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].rejected, reference.rejected);
        assert!(result[0].steps.iter().map(key).eq(reference.steps.iter().map(key)));
        order.reverse();
    }
}

#[test]
fn fitted_report_preserves_raw_and_canonical_volume_bits() {
    let points = vec![
        [1.2, 2.3, 3.4], [1.0, -0.1, 0.2], [-10.1, 50.5, 66.6],
        [0.0, -0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0e-20, 0.0],
        [f32::MAX, 0.0, 0.0], [0.0, f32::MAX, 0.0], [0.0, 0.0, f32::MAX],
    ];
    let rotations = [[0, 1, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
    let cases = [
        vec![[1, 2, 0]],
        vec![[0, 0, 1], [0, 1, 1], [4, 4, 4], [3, 4, 5], [7, 8, 6]],
        rotations.iter().copied().cycle().take(8195).collect::<Vec<_>>(),
    ];
    for faces in cases {
        let mesh = Mesh::new(points.clone(), faces).unwrap();
        let (expected_area, expected_volume) = geometric_integrals(&mesh);
        for source in [false, true] {
            let mut canonical = 0.0_f64;
            let mut bad_count = 0_usize;
            for &tri in mesh.triangles() {
                let [a, b, c] = tri;
                let p = tri.map(|id| dposition(&mesh, id));
                let bad = !well_shaped_source_face(p[0], p[1], p[2])
                    && (crate::topology::triangle_is_degenerate(&mesh, tri)
                        || (source && triangle_is_degenerate(p)));
                bad_count += usize::from(bad);
                canonical += crate::topology::triangle_volume_term(&mesh, a, b, c);
            }
            for parallel in [false, true] {
                let (topology, (area, volume)) = closed_report(&mesh, parallel, source);
                assert_eq!(topology.vertex_count, mesh.vertex_count());
                assert_eq!(topology.triangle_count, mesh.triangle_count());
                assert_eq!(topology.degenerate_triangles, bad_count);
                assert_eq!(topology.signed_volume.to_bits(), canonical.to_bits());
                assert_eq!(area.to_bits(), expected_area.to_bits());
                assert_eq!(volume.to_bits(), expected_volume.to_bits());
            }
        }
    }
}

#[test]
fn fitted_face_compaction_retains_slots_labels_and_collapse_reports() {
    let mapped: Vec<_> = (0..1031_u32).map(|v| Some((v * 57) % 1031)).collect();
    for len in [0, 1, 2, 31, 32, 33, 159, 2049, 16384, 30193] {
        for mode in 0..4 {
            let mut accepted = 0;
            let mut rows = Vec::new();
            for i in 0..len {
                let pair = i / 2;
                let removed = pair < len / 2 && match mode {
                    0 => false,
                    1 => true,
                    2 => (pair / 31) % 2 == 1,
                    _ => (pair * 17 + 3) % 11 < 6,
                };
                if removed && i % 2 == 0 {
                    accepted += 1;
                }
                let base = (i * 739 % 1028) as u32;
                rows.push(TriangleState {
                    indices: if removed {
                        [accepted as u32, u32::MAX - 8, u32::MAX - 2]
                    } else {
                        [base + 2, base, base + 1]
                    },
                    active: !removed,
                    source: (len - i - 1) as u32,
                });
            }
            let old = compact_faces(&rows, &mapped, accepted, false);
            let new = compact_faces(&rows, &mapped, accepted, true);
            assert_eq!(new.faces, old.faces);
            assert_eq!(new.reverse, old.reverse);
            assert_eq!(new.forward, old.forward);
            assert_eq!(new.removals, old.removals);
        }
    }
}

#[test]
fn fitted_pending_fans_keep_the_reference_wedge_order() {
    let mesh = crate::primitives::deformed_sphere(1.0, 32, 16).unwrap();
    let adjacency = Adjacency::source(&mesh).unwrap();
    type Row = SmallVec<[Wedge; 8]>;
    let key = |row: &Row| row.iter().map(|w| (w.left, w.right, w.face)).collect::<Vec<_>>();
    for freeze in [false, true] {
        let fixed = |i: u32| freeze && i.is_multiple_of(7);
        let local = |i| if fixed(i) { i | EXTERIOR } else { i };
        let mut eager = (0..mesh.vertex_count()).map(|i| {
            adjacency.row(i).iter().map(|w| Wedge {
                left: local(w.left), right: local(w.right), face: w.face,
            }).collect::<Row>()
        }).collect::<Vec<_>>();
        let mut deferred = eager.clone();
        let mut pending = PendingFans(vec![PendingFans::CLEAN; eager.len()]);
        let mut accepted = 0;
        for turn in 0..4 {
            for i in 0..eager.len() {
                if fixed(i as u32) || eager[i].is_empty() {
                    continue;
                }
                let neighbor = eager[i][(turn + i) % eager[i].len()].left;
                if neighbor & EXTERIOR != 0 {
                    continue;
                }
                let a = i.min(neighbor as usize);
                let b = i.max(neighbor as usize);
                for id in [a, b] {
                    pending.refresh(id as u16, &mut deferred[id]);
                    assert_eq!(key(&deferred[id]), key(&eager[id]));
                }
                if i.is_multiple_of(11) || (eager[a].len() == 3 && eager[b].len() == 3) {
                    continue;
                }
                let one = eager[a].iter().find(|w| w.left as usize == b).copied().unwrap();
                let two = eager[b].iter().find(|w| w.left as usize == a).copied().unwrap();
                if one.right == two.right || eager[a].iter().any(|w| {
                    w.left != one.right && w.left != two.right
                        && eager[b].iter().any(|other| other.left == w.left)
                }) {
                    continue;
                }
                let removed = [one.face, two.face];
                pending.retire(a as u16, b as u16, &deferred[b]);
                let retired = std::mem::take(&mut eager[b]);
                for w in &retired {
                    if w.left & EXTERIOR != 0 || w.left as usize == a {
                        continue;
                    }
                    eager[w.left as usize].retain(|x| {
                        if removed.contains(&x.face) {
                            return false;
                        }
                        if x.left as usize == b {
                            x.left = a as u32;
                        }
                        if x.right as usize == b {
                            x.right = a as u32;
                        }
                        true
                    });
                }
                eager[a].retain(|w| !removed.contains(&w.face));
                eager[a].extend(retired.into_iter().filter(|w| !removed.contains(&w.face)));
                let retired = std::mem::take(&mut deferred[b]);
                deferred[a].retain(|w| !removed.contains(&w.face));
                deferred[a].extend(retired.into_iter().filter(|w| !removed.contains(&w.face)));
                accepted += 1;
            }
        }
        assert!(accepted > mesh.vertex_count() / 3);
        for i in 0..eager.len() {
            if !fixed(i as u32) && !eager[i].is_empty() {
                pending.refresh(i as u16, &mut deferred[i]);
                assert_eq!(key(&deferred[i]), key(&eager[i]));
            }
        }
    }
}

#[test]
fn fitted_windows_keep_prefixes_across_ties_exhaustion_and_delayed_blocks() {
    let mut shortened = 0;
    for profile in 0..4 {
        for desired in [32, 33, 79, 128, 270, 431, 800] {
            for reverse in [false, true] {
                let mut full: Vec<_> = [0_usize, 1, 16, 19, 61, 87, 93, 111, 128]
                    .into_iter().enumerate().map(|(part, len)| {
                        let steps = (0..len).map(|i| Step {
                            low: 0, high: 1, removed: [0, 1], point: [0.0; 3],
                            fraction: 0.5, stale: 0,
                            prefix: match profile {
                                0 => 0,
                                1 => ((i + part) / 9) as u32,
                                2 => ((i / 5) * (11 - part)) as u32,
                                _ => u32::MAX - ((len - i) / 3) as u32,
                            },
                        }).collect();
                        Schedule { steps, rejected: Vec::new() }
                    }).collect();
                let expected = select_prefixes(&full, desired);
                let window = PrefixWindow::new(desired);
                let mut published = vec![0; full.len()];
                let mut stopped = vec![false; full.len()];
                for round in 1..=8 {
                    for index in 0..full.len() {
                        let part = if reverse { full.len() - index - 1 } else { index };
                        let len = full[part].steps.len();
                        let end = round * window.block;
                        if stopped[part] || end >= len || (part + round).is_multiple_of(3) {
                            continue;
                        }
                        if window.complete(part as u32, &full[part].steps[..end], &mut published[part]) {
                            full[part].steps.truncate(end);
                            stopped[part] = true;
                            shortened += 1;
                        }
                    }
                }
                assert_eq!(select_prefixes(&full, desired), expected);
            }
        }
    }
    assert!(shortened > 0);
}

#[test]
fn fitted_prefixes_keep_global_ordinals_and_step_order() {
    let schedules: Vec<_> = (0..39_u32).map(|s| {
        let steps = (0..s).map(|i| Step {
            low: s * 101 + i,
            high: s * 101 + i + 1,
            removed: [s * 202 + 2 * i, s * 202 + 2 * i + 1],
            point: [0.0; 3],
            fraction: 0.25,
            prefix: i / 4,
            stale: 3 * i,
        }).collect();
        Schedule { steps, rejected: Vec::new() }
    }).collect();
    for count in [0, 1, 37, 106, 511, 741] {
        let counts = select_prefixes(&schedules, count).unwrap();
        let mut expected = Vec::new();
        for (s, &take) in schedules.iter().zip(&counts) {
            for step in &s.steps[..take] {
                expected.push((expected.len() + 18, step.low, step.high, step.removed));
            }
        }
        let read = || selected_steps(&schedules, &counts).enumerate()
            .map(|(i, (step, _))| (i + 18, step.low, step.high, step.removed))
            .collect::<Vec<_>>();
        let (a, (b, c)) = join(true, read, || join(true, read, read));
        assert_eq!(expected.len(), count);
        assert_eq!(a, expected);
        assert_eq!(b, expected);
        assert_eq!(c, expected);
    }
}

#[test]
fn fitted_leaf_contributions_are_bit_identical() {
    for w in [0.0, -0.0, f64::from_bits(1), 0.125, 0.99, 1.0, -1.0, f64::MAX, f64::NAN, f64::INFINITY] {
        let blends = [
            ProvenanceBlend { left: 0, right: 2, right_weight: w },
            ProvenanceBlend { left: 3, right: 1, right_weight: w },
            ProvenanceBlend { left: 4, right: 5, right_weight: 0.25 },
        ];
        for node in 0..7 {
            let old = expand_contributions(node, 4, &blends);
            let candidate = fitted_contributions(node, 4, &blends);
            let bits = |v: Vec<SimplifyVertexContribution>| v.iter()
                .map(|c| (c.source_vertex, c.weight.to_bits())).collect::<Vec<_>>();
            assert_eq!(
                old.map(bits).map_err(|e| e.to_string()),
                candidate.map(bits).map_err(|e| e.to_string()),
            );
        }
    }
}

#[test]
fn fitted_indexed_provenance_keeps_order_and_reports_failed_expansion() {
    let collect = |i: usize| -> Result<SimplifyVertexProvenance> {
        let root = (11 * i) as u32;
        Ok(SimplifyVertexProvenance {
            output_vertex: i as u32,
            representative_source_vertex: root,
            source_vertices: vec![root, root + 1],
            contributions: vec![SimplifyVertexContribution { source_vertex: root, weight: 1.0 }],
        })
    };
    for count in [0, 1, 255, 256, 257, 4099, 16667] {
        let reference = (0..count).map(collect).collect::<Result<Vec<_>>>().unwrap();
        assert_eq!(indexed_provenance(count, collect).unwrap(), reference);
    }
    for bad in [0, 257, 2048, 8192] {
        let error = indexed_provenance(8193, |i| {
            if i == bad {
                Err(invalid("provenance interpolation produced a non-finite weight"))
            } else {
                collect(i)
            }
        }).unwrap_err();
        assert_eq!(error.to_string(), invalid("provenance interpolation produced a non-finite weight").to_string());
    }
}

#[test]
fn fitted_scale_opposing_lips_cannot_collapse() {
    for s in [1.0_f32, f32::from_bits(1 << 9), f32::from_bits(0x7f78_0000)] {
        // Two opposing lips joined at the wall (0, 1). The four surviving
        // faces are regular and keep their normals under midpoint placement.
        let h = s / 8.0;
        let mesh = Mesh::new(
            vec![
                [0.0, 0.0, h], [0.0, 0.0, -h], [s, 0.0, 0.0],
                [-s, 0.0, 0.0], [0.0, s, h], [0.0, s, -h],
            ],
            vec![
                [0, 1, 2], [1, 0, 3], [0, 2, 4], [0, 4, 3],
                [1, 3, 5], [1, 5, 2], [4, 2, 5], [4, 5, 3],
            ],
        ).unwrap();
        let rows = Adjacency::source(&mesh).unwrap();
        let states = make_vertices(&mesh);
        let vertices = mesh.vertices().iter().enumerate().map(|(i, &position)| {
            assert!(closed_fan(rows.row(i)));
            Vertex {
                position, source: i as u32, version: 0,
                quadric: Quadric::default(),
                fan: rows.row(i).iter().copied().collect(),
            }
        }).collect();
        let patch = Patch { policy: &STANDARD_FIT, mesh: &mesh, current: &states, vertices, queue: Buckets::new(6) };
        let mut sides = [DVec3::ZERO; 2];
        for f in 2..6 {
            let tri = mesh.triangles()[f].map(|v| mesh.vertices()[v as usize]);
            let proposal = [[0.0; 3], tri[1], tri[2]];
            assert!(acceptable(tri, tri, proposal, SHAPE, 0.5).is_ok());
            let [p, q, r] = tri.map(precise);
            sides[(f - 2) / 2] += (q - p).cross(r - p);
        }
        let [left, right] = sides;
        let norm = left.length() * right.length();
        assert!(norm.is_finite() && norm > 0.0);
        assert!(left.dot(right) < -0.999 * norm);
        let edge = Entry { a: 0, b: 1, versions: [0; 2], point: [0.0; 3], rank: 0, next: NONE };
        assert!(matches!(patch.validate(&edge), Err(CollapseRejection::Normal)), "scale {s:e}");
    }
}

#[test]
fn fitted_scale_ridge_stays_a_ridge() {
    for s in [1.0_f32, f32::from_bits(1 << 9), f32::from_bits(0x7f78_0000)] {
        // Two flat panels meet along the x axis, their normals have cosine
        // 3/5. Unequal side lengths exercise the bounded redistribution.
        let mesh = Mesh::new(
            vec![
                [0.0; 3], [-s, 0.0, 0.0], [0.0, s, 0.5 * s],
                [0.75 * s, 0.0, 0.0], [0.0, -s, 0.5 * s], [0.0, 0.0, s],
            ],
            vec![
                [0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1],
                [5, 2, 1], [5, 3, 2], [5, 4, 3], [5, 1, 4],
            ],
        ).unwrap();
        let rows = Adjacency::source(&mesh).unwrap();
        let positions: Vec<_> = mesh.vertices().iter().copied().map(precise).collect();
        let surface = Surface {
            policy: &STANDARD_FIT,
            mesh: &mesh, rows: &rows, parents: &[0, 1, 2, 3, 4, 5],
            next: &[NONE; 6], positions: &positions,
        };
        let spans: Vec<_> = rows.row(0).iter().map(|w| {
            (positions[w.left as usize], positions[w.right as usize])
        }).collect();
        let a = spans[0].0.cross(spans[0].1);
        let b = spans[3].0.cross(spans[3].1);
        let cosine = a.dot(b) / (a.length() * b.length());
        assert!((cosine - 0.6).abs() < 1e-12);
        assert!(surface.crease(0, 0.85), "missed source crease at {s:e}");
        let shift = Correction::ridge(&spans)
            .unwrap_or_else(|| panic!("missed ridge at {s:e}")).offset;
        assert!(shift.is_finite());
        assert!(shift.x < 0.0 && shift.x.abs() <= 0.075 * f64::from(s));
        assert_eq!(shift.y, 0.0);
        assert_eq!(shift.z, 0.0);
    }
}

#[test]
fn fitted_pressure_cannot_warp_a_flat_part_to_pay_for_another_part() {
    let mut points = Vec::<[f32; 3]>::new();
    let mut faces = Vec::<[u32; 3]>::new();
    // Two square-based pyramids. Their top fans are split once along the
    // positive x edge. The first is perfectly planar. The other is shallow.
    for (x, h, l, r) in [(0., 0., -0.125, 0.125), (5., 0.15625, 0., 0.5)] {
        let base = points.len() as u32;
        points.extend([
            [x + l, 0., h], [x + 1., 0., 0.], [x, 1., 0.],
            [x - 1., 0., 0.], [x, -1., 0.], [x, 0., -1.],
            [x + r, 0., h * 0.5],
        ]);
        for f in [
            [0, 6, 2], [6, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 6], [6, 4, 1],
            [5, 2, 1], [5, 3, 2], [5, 4, 3], [5, 1, 4],
        ] {
            faces.push(f.map(|i| base + i));
        }
    }
    // A separate icosahedron. Its corners are protected at settling time,
    // but contracting one edge gives a real area and volume residual.
    let phi = (1.0 + 5.0_f32.sqrt()) * 0.5;
    let base = points.len() as u32;
    for [x, y, z] in [
        [0., 1., phi], [0., -1., phi], [0., 1., -phi], [0., -1., -phi],
        [phi, 0., 1.], [phi, 0., -1.], [-phi, 0., 1.], [-phi, 0., -1.],
        [1., phi, 0.], [-1., phi, 0.], [1., -phi, 0.], [-1., -phi, 0.],
    ] {
        points.push([x + 10., y, z]);
    }
    for f in [
        [0, 1, 4], [0, 4, 8], [0, 6, 1], [0, 8, 9], [0, 9, 6],
        [1, 6, 11], [1, 10, 4], [1, 11, 10], [2, 3, 7], [2, 5, 3],
        [2, 7, 9], [2, 8, 5], [2, 9, 8], [3, 5, 10], [3, 10, 11],
        [3, 11, 7], [4, 5, 8], [4, 10, 5], [6, 7, 11], [6, 9, 7],
    ] {
        faces.push(f.map(|i| base + i));
    }
    // A tiny untouched tetrahedron above the flat fan. At x=y=0 it occupies
    // z in [0.05,0.15]. The source and the contracted fan are both at z=0.
    let base = points.len() as u32;
    points.extend([[0.05, 0., 0.05], [-0.05, 0.05, 0.05],
                   [-0.05, -0.05, 0.05], [0., 0., 0.15]]);
    for f in [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]] {
        faces.push(f.map(|i| base + i));
    }
    let mesh = Mesh::new(points, faces).unwrap();
    assert!(mesh.topology_report().is_closed_manifold());
    let rows = Adjacency::source(&mesh).unwrap();
    let (source, _) = checked_vertices(&mesh, &rows, false, None).unwrap();
    let vertices = source.iter().enumerate().map(|(i, v)| Vertex {
        position: v.position.as_vec3().to_array(), source: i as u32, version: 0,
        quadric: v.quadric, fan: rows.row(i).iter().copied().collect(),
    }).collect();
    let patch = Patch { policy: &STANDARD_FIT, mesh: &mesh, current: &source, vertices, queue: Buckets::new(source.len()) };
    let mut states = make_vertices(&mesh);
    let mut parents: Vec<_> = (0..states.len()).collect();
    let mut triangles: Vec<_> = mesh.triangles().iter().enumerate().map(|(i, &indices)| {
        TriangleState { indices, active: true, source: i as u32 }
    }).collect();
    for (low, high) in [(0, 6), (7, 13), (14, 15)] {
        let (a, b) = (&source[low], &source[high]);
        let (point, _) = optimum(a.quadric + b.quadric, a.position, b.position).unwrap();
        let edge = Entry { a: low as u16, b: high as u16, versions: [0; 2],
                           point, rank: 0, next: NONE };
        let Ok(removed) = patch.validate(&edge) else { panic!("invalid edge {low} {high}") };
        for face in removed { triangles[face as usize].active = false; }
        parents[high] = low;
        states[high].active = false;
        states[low].position = precise(point);
    }
    for t in &mut triangles {
        if t.active { t.indices = t.indices.map(|i| parents[i as usize] as u32); }
    }
    let next = cluster_lists(&parents);
    assert_eq!(states[0].position, DVec3::ZERO);
    assert!(!single_component(&rows, states.len(), false));
    assert!(!single_component(&rows, states.len(), true));
    let result = settle(&mesh, &rows, &parents, &states, &triangles, &next, false, &STANDARD_FIT, None);
    assert_eq!(result[0].z, 0.0, "unrelated residual bent the flat part to {:?}", result[0]);
}

#[test]
fn fitted_pressure_cannot_bend_a_planar_lid_into_a_neighboring_solid() {
    let mut points = Vec::<[f32; 3]>::new();
    let mut faces = Vec::<[u32; 3]>::new();
    // Two square-based pyramids. Their top fans are split once along the
    // positive x edge. The first is perfectly planar. The other is shallow.
    for (x, h, l, r) in [(0., 0., -0.125, 0.125), (5., -0.15625, 0., 0.5)] {
        let base = points.len() as u32;
        points.extend([
            [x + l, 0., h], [x + 1., 0., 0.], [x, 1., 0.],
            [x - 1., 0., 0.], [x, -1., 0.], [x, 0., -0.375],
            [x + r, 0., h * 0.5],
        ]);
        for f in [
            [0, 6, 2], [6, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 6], [6, 4, 1],
            [5, 2, 1], [5, 3, 2], [5, 4, 3], [5, 1, 4],
        ] {
            faces.push(f.map(|i| base + i));
        }
    }
    // A separate icosahedron. Its corners are protected at settling time,
    // but contracting one edge gives a real area and volume residual.
    let phi = (1.0 + 5.0_f32.sqrt()) * 0.5;
    let base = points.len() as u32;
    for [x, y, z] in [
        [0., 1., phi], [0., -1., phi], [0., 1., -phi], [0., -1., -phi],
        [phi, 0., 1.], [phi, 0., -1.], [-phi, 0., 1.], [-phi, 0., -1.],
        [1., phi, 0.], [-1., phi, 0.], [1., -phi, 0.], [-1., -phi, 0.],
    ] {
        points.push([x + 10., y, z]);
    }
    for f in [
        [0, 1, 4], [0, 4, 8], [0, 6, 1], [0, 8, 9], [0, 9, 6],
        [1, 6, 11], [1, 10, 4], [1, 11, 10], [2, 3, 7], [2, 5, 3],
        [2, 7, 9], [2, 8, 5], [2, 9, 8], [3, 5, 10], [3, 10, 11],
        [3, 11, 7], [4, 5, 8], [4, 10, 5], [6, 7, 11], [6, 9, 7],
    ] {
        faces.push(f.map(|i| base + i));
    }
    // A tiny untouched tetrahedron above the flat fan. At x=y=0 it occupies
    // z in [0.05,0.15]. The source and the contracted fan are both at z=0.
    let base = points.len() as u32;
    points.extend([[0.05, 0., 0.05], [-0.05, 0.05, 0.05],
                   [-0.05, -0.05, 0.05], [0., 0., 0.15]]);
    for f in [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]] {
        faces.push(f.map(|i| base + i));
    }
    // These small closed tetrahedra cannot be reduced. A total of 1,286
    // vertices forces a genuine second pass and activates settlement.
    for i in 0..314 {
        let x = 1_048_576.0 + (i as f32) * 8.0;
        let base = points.len() as u32;
        points.extend([[x, 0., 0.], [x + 1., 0., 0.], [x, 1., 0.], [x, 0., 1.]]);
        for f in [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]] {
            faces.push(f.map(|i| base + i));
        }
    }
    let mesh = Mesh::new(points, faces).unwrap();
    assert!(mesh.topology_report().is_closed_manifold());
    assert_eq!(mesh.vertex_count(), 1286);
    let count = mesh.triangle_count() - 6;
    let out = mesh.simplified_surface(SimplifyTarget::TriangleCount(count)).unwrap();
    assert_eq!(out.mesh.triangle_count(), count);
    assert!(out.mesh.topology_report().is_closed_manifold());
    let map = &out.report.source_vertex_to_output;
    // The only legal contractions on the two flat parts are the split
    // center edges. Both are much cheaper than the first icosahedron edge.
    assert_eq!(map[0], map[6]);
    assert_eq!(map[7], map[13]);
    assert_eq!(map[14..26].iter().collect::<std::collections::BTreeSet<_>>().len(), 11);
    let center = out.mesh.vertices()[map[0].unwrap() as usize];
    assert_eq!(center[2], 0.0, "remote volume correction bent the flat lid to {center:?}");
}

#[cfg(test)]
fn check_placement_history(
    mesh: &Mesh,
    rows: &Adjacency,
    vertices: &[VertexState],
    blends: &[ProvenanceBlend],
) {
    // Rebuild directly from the input and the provenance tree. Neither
    // the patch planner nor the persistent per-vertex updates are reused.
    let (original, _) = checked_vertices(mesh, rows, false, None).unwrap();
    let mut tree = original.iter().map(|v| v.quadric).collect::<Vec<_>>();
    for node in blends {
        tree.push(tree[node.left] + tree[node.right]);
    }
    let bits = |q: Quadric| {
        [q.xx, q.xy, q.xz, q.xw, q.yy, q.yz, q.yw, q.zz, q.zw, q.ww].map(f64::to_bits)
    };
    for v in vertices.iter().filter(|v| v.active) {
        assert_eq!(bits(v.quadric), bits(tree[v.provenance_node]), "fitting plane history");
    }
}

#[test]
fn fitted_deep_reduction_carries_all_source_planes_into_the_last_pass() {
    let mesh = crate::primitives::deformed_sphere(1.0, 64, 32).unwrap();
    let target = mesh.triangle_count() / 4;
    assert!(mesh.vertex_count() > patch_width(mesh.vertex_count()));
    for parallel in [false, true] {
        let result = fit_surface(&mesh, target, None, parallel).unwrap().unwrap();
        assert_eq!(result.mesh.triangle_count(), target);
        assert_eq!(result.report.accepted_collapses, (mesh.triangle_count() - target) / 2);
    }
}

#[test]
fn fitted_icosahedron_stays_outside_disjoint_neighboring_solids() {
    let phi = (1.0 + 5.0_f32.sqrt()) * 0.5;
    let mut points: Vec<[f32; 3]> = vec![
        [0., 1., phi], [0., -1., phi], [0., 1., -phi], [0., -1., -phi],
        [phi, 0., 1.], [phi, 0., -1.], [-phi, 0., 1.], [-phi, 0., -1.],
        [1., phi, 0.], [-1., phi, 0.], [1., -phi, 0.], [-1., -phi, 0.],
    ];
    let mut faces: Vec<[u32; 3]> = vec![
        [0, 1, 4], [0, 4, 8], [0, 6, 1], [0, 8, 9], [0, 9, 6],
        [1, 6, 11], [1, 10, 4], [1, 11, 10], [2, 3, 7], [2, 5, 3],
        [2, 7, 9], [2, 8, 5], [2, 9, 8], [3, 5, 10], [3, 10, 11],
        [3, 11, 7], [4, 5, 8], [4, 10, 5], [6, 7, 11], [6, 9, 7],
    ];
    let mut edges = std::collections::BTreeSet::new();
    for &[a, b, c] in &faces {
        for (x, y) in [(a, b), (b, c), (c, a)] {
            edges.insert((x.min(y), x.max(y)));
        }
    }
    assert_eq!(edges.len(), 30);
    let mut centers = Vec::<DVec3>::new();
    let tetra_faces = [[0_u32, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]];
    for (a, b) in edges {
        // Midpoint multiplied by 1.25. Each new solid is separated by
        // the radial support plane of this edge from the icosahedron.
        let center = (precise(points[a as usize]) + precise(points[b as usize])) * 0.625;
        assert!(centers.iter().all(|&c| (center - c).length() > 1.0));
        centers.push(center);
        let axis = center.normalize();
        let top = points[..12].iter().map(|&p| axis.dot(precise(p)))
            .fold(f64::NEG_INFINITY, f64::max);
        let base = points.len() as u32;
        for d in [[1., 1., 1.], [1., -1., -1.], [-1., 1., -1.], [-1., -1., 1.]] {
            let p = (center + 0.125 * DVec3::from_array(d)).as_vec3().to_array();
            assert!(axis.dot(precise(p)) > top + 0.15);
            assert!((precise(p) - center).length() < 0.22);
            points.push(p);
        }
        faces.extend(tetra_faces.map(|f| f.map(|i| base + i)));
    }
    let mesh = Mesh::new(points, faces).unwrap();
    assert!(mesh.topology_report().is_closed_manifold());
    assert_eq!(mesh.triangle_count(), 140);
    // The first can use patches. The second must use the ordinary
    // fallback, since an interior step removes two triangles.
    for count in [138, 137] {
        let out = mesh.simplified_surface(SimplifyTarget::TriangleCount(count)).unwrap();
        assert!(out.mesh.topology_report().is_closed_manifold());
        assert_eq!(out.mesh.topology_report(), out.report.topology_after);
        assert_eq!(out.report.accepted_collapses, 1);
        assert_eq!(out.report.requested_triangle_count, count);
        assert_eq!(out.mesh.triangle_count(), 138);
        assert_eq!(out.report.reached_target(), count == 138);
        let map = &out.report.source_vertex_to_output;
        let position = |source: usize| {
            precise(out.mesh.vertices()[map[source].unwrap() as usize])
        };
        let (a, b) = (0..12).flat_map(|a| (a+1..12).map(move |b| (a, b)))
            .find(|&(a,b)| map[a] == map[b]).unwrap();
        let p = position(a);
        for (index, &center) in centers.iter().enumerate() {
            let base = 12 + 4 * index;
            for i in base..base+4 {
                assert_eq!(position(i), precise(mesh.vertices()[i]));
            }
            // All four triangle normals face outward. Strictly negative
            // signed distances certify an interior point without any tolerance.
            let inside = |q: DVec3| tetra_faces.iter().all(|&f| {
                let [x,y,z] = f.map(|i| position(base + i as usize));
                let n = (y - x).cross(z - x);
                assert!(n.dot(center - x) < 0.);
                n.dot(q - x) < 0.
            });
            if inside(p) {
                // The icosahedron has an edge from the interior to the exterior.
                let rep = map[a].unwrap();
                assert!(out.mesh.triangles().iter().any(|t| t.contains(&rep) &&
                    t.iter().any(|&v| !inside(precise(out.mesh.vertices()[v as usize])))));
                panic!("edge {a}--{b} enters disjoint tetrahedron {index}, point {p:?}, center {center:?}");
            }
        }
    }
}

#[test]
fn fitted_contraction_does_not_pierce_the_opposite_wall_of_a_single_shell() {
    let a = 53.0_f32 / 128.0;
    let h = 1.0_f32 / 8.0;
    let depth = 83.0_f32 / 512.0;
    let mesh = Mesh::new(
        vec![
            [-a, 0., -h], [a, 0., -h],
            [1., 0., 0.], [0., 1., 0.], [-1., 0., 0.], [0., -1., 0.],
            [0.75, 0., -1.], [0., 0.75, -1.], [-0.75, 0., -1.], [0., -0.75, -1.],
            [0., 0., -depth],
        ],
        vec![
            [0, 1, 3], [0, 5, 1], [1, 2, 3], [0, 3, 4], [0, 4, 5], [1, 5, 2],
            [2, 6, 3], [3, 6, 7], [10, 7, 6],
            [3, 7, 4], [4, 7, 8], [10, 8, 7],
            [4, 8, 5], [5, 8, 9], [10, 9, 8],
            [5, 9, 2], [2, 9, 6], [10, 6, 9],
        ],
    ).unwrap();
    assert!(mesh.topology_report().is_closed_manifold());
    let rows = Adjacency::source(&mesh).unwrap();
    assert!(single_component(&rows, mesh.vertex_count(), false));
    let gap = |m: &Mesh, ids: &[u32], x: f64| {
        let mut heights = [None; 2];
        for (&face, &id) in m.triangles().iter().zip(ids) {
            let side = match id {
                0..=5 => 0,
                8 | 11 | 14 | 17 => 1,
                _ => continue,
            };
            let origin = DVec3::new(x, 0.0, 0.0);
            let [p,q,r] = face.map(|v| precise(m.vertices()[v as usize]) - origin);
            let d = (q-p).cross(r-p).z;
            if d == 0.0 { continue; }
            let [s,t,u] = [q.cross(r).z/d, r.cross(p).z/d, p.cross(q).z/d];
            if s >= -1e-12 && t >= -1e-12 && u >= -1e-12 {
                heights[side] = Some(s*p.z + t*q.z + u*r.z);
            }
        }
        heights[0].unwrap() - heights[1].unwrap()
    };
    let original = (0..18_u32).collect::<Vec<_>>();
    assert_eq!(gap(&mesh, &original, 0.), 19.0 / 512.0);
    // Every original roof point has z >= -h. The lower cap has z <= -depth.
    // Outside that cap the wall falls more steeply than the roof.
    let target = SimplifyTarget::TriangleCount(16);
    let ordinary = simplify_mesh(&mesh, MeshSimplifyOptions {
        target, placement: SimplifyPlacement::Unconstrained, ..MeshSimplifyOptions::default()
    }).unwrap();
    let old = gap(&ordinary.mesh, &ordinary.report.output_triangle_sources, 0.);
    assert!(old > 0.0, "ordinary unconstrained gap {old}");
    let out = mesh.simplified_surface(target).unwrap();
    assert!(out.mesh.topology_report().is_closed_manifold());
    assert_eq!(out.report.topology_after, out.mesh.topology_report());
    let inner = gap(&out.mesh, &out.report.output_triangle_sources, 0.);
    let outer = gap(&out.mesh, &out.report.output_triangle_sources, 0.125);
    assert!(outer > 0.0);
    assert!(inner > 0.0, "opposite sides cross: center {inner}, outer {outer}, ordinary {old}");
}

#[test]
fn fitted_planar_lid_is_not_a_pressure_degree_of_freedom_after_roundoff() {
    let mesh = Mesh::new(
        vec![
            [-1., 0., 0.], [1., 0., 0.],
            [7., 0., 0.], [0., 7., 0.], [-7., 0., 0.], [0., -7., 0.],
            [-2., 0., -1.], [2., 0., -1.],
        ],
        vec![
            [0, 1, 3], [0, 5, 1], [1, 2, 3], [0, 3, 4], [0, 4, 5], [1, 5, 2],
            [6, 3, 7], [6, 7, 5], [7, 3, 2], [6, 4, 3], [6, 5, 4], [7, 2, 5],
        ],
    ).unwrap();
    let rows = Adjacency::source(&mesh).unwrap();
    assert!(mesh.topology_report().is_closed_manifold());
    assert!(single_component(&rows, mesh.vertex_count(), false));
    let out = mesh.simplified_surface(SimplifyTarget::TriangleCount(8)).unwrap();
    let map = &out.report.source_vertex_to_output;
    assert_eq!(map[0], map[1]);
    assert_eq!(map[6], map[7]);
    let point = out.mesh.vertices()[map[0].unwrap() as usize];
    // Perfect planarity survives the first contraction. In the local fit
    // the four crosses have z = 49 and their sum has z = 196, but
    // 196 * (1 / 196) rounds to 0.9999999999999999 in binary64.
    // Tiny positive slope scatter must not admit the flat cap to pressure.
    assert_eq!(point[2], 0.0, "planar cap moved to {point:?}");
}

#[test]
fn touching_closed_lobes_cannot_mask_a_flip() {
    {
        for reverse in [false,true] {
            let mut points = vec![
                [7.,6.,4.], [0.,8.,0.], [-8.,0.,0.], [8.,0.,0.], [-7.,-14.,-1.],
            ];
            let mut faces = vec![
                [0_u32,1,2], [0,2,3], [0,3,1], [4,2,1], [4,3,2], [4,1,3],
            ];
            let mut labels = vec![0_u32,0,0,0,1,0];
            {
                points.extend([
                    [-40.,10.,10.], [-40.,-10.,10.], [-40.,0.,-10.],
                ]);
                faces.extend([[2,5,6],[2,7,5],[2,6,7],[5,7,6]]);
                labels.extend([2,3,4,5]);
            }
            if reverse {
                for f in &mut faces { f.swap(1,2); }
            }
            let mesh = Mesh::new_with_attributes(points,faces,MeshAttributes::default(),Some(labels)).unwrap();
            assert!(mesh.topology_report().is_closed_manifold());
            assert!(embedding::embedded(&mesh,false));
            let target = SimplifyTarget::TriangleCount(mesh.triangle_count()-2);
            let sign = if reverse {-1.} else {1.};
            let small_volume = |out: &MeshSimplifyResult| {
                out.mesh.triangles().iter().zip(&out.report.output_triangle_sources)
                    .filter(|(_,id)| **id < 6)
                    .map(|(f,_)| {
                        let [a,b,c] = f.map(|id| precise(out.mesh.vertices()[id as usize]));
                        a.dot(b.cross(c)) / 6.
                    }).sum::<f64>()
            };
            // Both ordinary placements are legal, and both invert the small
            // shell despite preserving the local normals and all incidence.
            for placement in [SimplifyPlacement::Unconstrained, SimplifyPlacement::EdgeConstrained] {
                let ordinary = simplify_mesh(&mesh,MeshSimplifyOptions {
                    target, placement, ..MeshSimplifyOptions::default()
                }).unwrap();
                assert!(ordinary.report.constraints.non_manifold_vertices > 0);
                assert_eq!(ordinary.report.accepted_collapses,1);
                assert!(ordinary.report.topology_after.is_closed_manifold());
                assert!(embedding::embedded(&ordinary.mesh,false));
                assert!(sign * small_volume(&ordinary) < -10.);
                {
                    assert!(sign * ordinary.report.signed_volume_after > 0.);
                }
            }
            let out = mesh.simplified_surface(target).unwrap();
            assert!(sign * small_volume(&out) > 0.);
            assert_eq!(out.report.accepted_collapses,0);
            assert_eq!(out.report.stop_reason,SimplifyStopReason::NoLegalCollapse);
            assert_eq!(out.mesh,mesh);
        }
    }
}

#[test]
fn touching_cubes_keep_a_safe_reduction() {
    let cube = crate::primitives::cube(2.0).unwrap();
    // Two separately closed components share one indexed vertex: a disconnected fan.
    let mut points = cube.vertices().to_vec();
    points.extend(
        cube.vertices()
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != 6)
            .map(|(_, p)| [p[0] - 2.0, p[1] - 2.0, p[2] - 2.0]),
    );
    let mut faces = cube.triangles().to_vec();
    faces.extend(cube.triangles().iter().map(|face| {
        face.map(|v| {
            if v == 6 {
                0
            } else if v < 6 {
                v + 8
            } else {
                v + 7
            }
        })
    }));
    let mesh = Mesh::new(points, faces).unwrap();
    let target = SimplifyTarget::TriangleCount(mesh.triangle_count()-2);
    let ordinary = simplify_mesh(&mesh, MeshSimplifyOptions {
        target,
        placement: SimplifyPlacement::Unconstrained,
        ..MeshSimplifyOptions::default()
    }).unwrap();
    let out = mesh.simplified_surface(target).unwrap();
    assert_eq!(ordinary.report.accepted_collapses, 1);
    assert_eq!(ordinary.mesh, out.mesh);
    assert_eq!(ordinary.report.output_triangle_sources, out.report.output_triangle_sources);
}

#[test]
fn fitted_tangent_adjustment_improves_the_thinnest_face_and_keeps_pins() {
    let points = vec![
        [0.0, -0.96, 1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ];
    let mesh = Mesh::new(points, vec![[0,1,2],[0,2,3],[0,3,4],[0,4,1]]).unwrap();
    let rows = Adjacency::source(&mesh).unwrap();
    let old: Vec<_> = mesh.vertices().iter().map(|&p| precise(p)).collect();
    let faces: Vec<_> = mesh.triangles().iter().enumerate().map(|(i, &indices)| {
        TriangleState { indices, active: true, source: i as u32 }
    }).collect();
    let surface = Surface {
        policy: &FINE_FIT,
        mesh: &mesh,
        rows: &rows,
        parents: &[0, 1, 2, 3, 4],
        next: &[NONE; 5],
        positions: &old,
    };
    let mut corrections = [Correction::default(); 5];
    corrections[0].axis = DVec3::Z;
    let quality = |a: DVec3| faces.iter().map(|t| {
        let b = old[t.indices[1] as usize];
        let c = old[t.indices[2] as usize];
        (b-a).cross(c-a).length()
            / (b.distance_squared(a)+c.distance_squared(a)+b.distance_squared(c))
    }).fold(f64::INFINITY, f64::min);
    let mut answer = None;
    for parallel in [false, true] {
        let mut proposal = old.clone();
        improve_thin_faces(&surface, &faces, &corrections, &mut proposal, parallel);
        assert_eq!(proposal[1..], old[1..]);
        assert_eq!(proposal[0].z, old[0].z);
        assert!(quality(proposal[0]) > quality(old[0]));
        assert_eq!(*answer.get_or_insert(proposal[0]), proposal[0]);
    }
}

// The coarse f32 grid rounds a desirable tangent step past its optimum.
// The nonplanar saddle has an area-weighted normal exactly parallel to Z.
#[test]
fn fitted_tangent_step_does_not_worsen_the_stored_fan_after_rounding() {
    for baseline in [0.0_f32, 10_000_000.0] {
        let z = 0.0625_f32;
        let mesh = Mesh::new(
            vec![
                [0., baseline, 0.],
                [-22., baseline - 1., z],
                [22., baseline - 1., -z],
                [30., baseline + 2., z],
                [-30., baseline + 2., -z],
            ],
            vec![[0,1,2],[0,2,3],[0,3,4],[0,4,1]],
        ).unwrap();
        let rows = Adjacency::source(&mesh).unwrap();
        let old: Vec<_> = mesh.vertices().iter().map(|&p| precise(p)).collect();
        let faces: Vec<_> = mesh.triangles().iter().enumerate().map(|(i,&indices)| {
            TriangleState { indices, active: true, source: i as u32 }
        }).collect();
        let surface = Surface {
            policy: &FINE_FIT, mesh: &mesh, rows: &rows,
            parents: &[0,1,2,3,4], next: &[NONE;5], positions: &old,
        };
        let mut corrections = [Correction::default();5];
        let normal = faces.iter().map(|f| {
            let [a,b,c] = f.indices.map(|v| old[v as usize]);
            (b-a).cross(c-a)
        }).fold(DVec3::ZERO, |sum, n| sum+n);
        corrections[0].axis = normal.normalize();
        assert_eq!(corrections[0].axis, DVec3::Z);
        let quality = |center: DVec3| faces.iter().map(|f| {
            let [_,b,c] = f.indices.map(|v| old[v as usize]);
            12.0_f64.sqrt() * (b-center).cross(c-center).length() /
                (b.distance_squared(center)+c.distance_squared(center)+b.distance_squared(c))
        }).fold(f64::INFINITY,f64::min);
        let before = quality(old[0]);
        let mut answer = None;
        for parallel in [false,true] {
            let mut proposal = old.clone();
            improve_thin_faces(&surface,&faces,&corrections,&mut proposal,parallel);
            assert_eq!(proposal[1..],old[1..]);
            let stored = round_to_mesh_position(proposal[0]).unwrap();
            assert_eq!(*answer.get_or_insert(stored),stored);
            for face in &faces {
                let original = face.indices.map(|v| mesh.vertices()[v as usize]);
                let current = [stored.as_vec3().to_array(),original[1],original[2]];
                assert!(acceptable(original,original,current,SHAPE,0.5).is_ok());
            }
            let after = quality(stored);
            if baseline == 0.0 {
                assert!(after > before, "the resolvable tangent step should improve");
            } else {
                // The continuous step improves 0.05245005 to 0.05534200 before rounding,
                // but adding one whole f32 unit lowers the stored minimum
                // to 0.03847568. Rejection or a better trial is acceptable.
                assert!(after >= before, "stored fan quality {after} fell below {before}");
            }
        }
    }
}

#[test]
fn zero_total_signed_volume_does_not_block_a_safe_surface_reduction() {
    // Two disjoint octahedra with opposite winding. All volume terms are
    // exactly representable, including the shifts.
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for (x, reverse) in [(-12.0_f32,false),(12.0,true)] {
        let base = vertices.len() as u32;
        vertices.extend([
            [x,0.,3.],[x,0.,-3.],[x+3.,0.,0.],
            [x,3.,0.],[x-3.,0.,0.],[x,-3.,0.],
        ]);
        for i in 0..4 {
            let a = base+2+i;
            let b = base+2+(i+1)%4;
            for mut face in [[base,a,b],[base+1,b,a]] {
                if reverse { face.swap(1,2); }
                triangles.push(face);
            }
        }
    }
    let mesh = Mesh::new(vertices,triangles).unwrap();
    assert_eq!(mesh.topology_report().signed_volume,0.);
    for target in [14,13] {
        let out = mesh.simplified_surface(SimplifyTarget::TriangleCount(target)).unwrap();
        assert_eq!(out.report.requested_triangle_count,target);
        assert_eq!(out.report.achieved_triangle_count,14);
        assert_eq!(out.report.accepted_collapses,1);
        assert_eq!(out.report.reached_target(),target==14);
        assert!(out.mesh.topology_report().is_closed_manifold());
        assert!(embedding::preserves(&mesh,&out,false));
        let mut signed = [0.;2];
        for (tri,&id) in out.mesh.triangles().iter().zip(&out.report.output_triangle_sources) {
            let [a,b,c] = tri.map(|i| precise(out.mesh.vertices()[i as usize]));
            signed[(id / 8) as usize] += a.dot(b.cross(c));
        }
        assert!(signed[0] > 0. && signed[1] < 0.);
    }
}

#[test]
fn opposite_windings_cannot_hide_a_move_between_a_cavity_and_the_exterior() {
    // Two mirror arrangements ensure the aggregate signed volume vanishes.
    // The tiny tetrahedron in either cavity sees +1 and -1 from its two
    // containers, for a combined winding of zero, also true outside.
    let build = |shift: f32| {
        let mut points = Vec::new();
        let mut faces = Vec::new();
        for (center,reverse) in [(-60.0_f32,false),(60.0,true)] {
            for (radius,cavity,offset) in [(12.,false,0.),(6.,true,0.),(1.5,false,shift)] {
                let base = points.len() as u32;
                for [u,v,w] in [[1.,1.,1.],[1.,-1.,-1.],[-1.,1.,-1.],[-1.,-1.,1.]] {
                    points.push([center+offset+u*radius,v*radius,w*radius]);
                }
                for mut f in [[0,1,2],[0,3,1],[0,2,3],[1,3,2]] {
                    if reverse != cavity { f.swap(1,2); }
                    faces.push(f.map(|v| v + base));
                }
            }
        }
        Mesh::new(points,faces).unwrap()
    };
    let source = build(0.);
    assert_eq!(source.topology_report().signed_volume,0.);
    let mut candidate = simplify_mesh(&source,MeshSimplifyOptions::triangle_count(24)).unwrap();
    for (shift,pass) in [(0.,true),(1.5,true),(24.,false)] {
        candidate.mesh = build(shift);
        candidate.report.topology_after = candidate.mesh.topology_report();
        assert_eq!(candidate.report.topology_after.signed_volume,0.);
        for parallel in [false,true] {
            assert!(embedding::embedded(&candidate.mesh,parallel));
            assert_eq!(embedding::preserves(&source,&candidate,parallel),pass);
        }
    }
}

#[cfg(test)]
fn protected_icosahedron_for_contact_test(block_retry: bool, unused_vertex: bool) -> Mesh {
    let phi = (1.0 + 5.0_f32.sqrt()) * 0.5;
    let mut points: Vec<[f32; 3]> = vec![
        [0., 1., phi], [0., -1., phi], [0., 1., -phi], [0., -1., -phi],
        [phi, 0., 1.], [phi, 0., -1.], [-phi, 0., 1.], [-phi, 0., -1.],
        [1., phi, 0.], [-1., phi, 0.], [1., -phi, 0.], [-1., -phi, 0.],
    ];
    let mut faces: Vec<[u32; 3]> = vec![
        [0, 1, 4], [0, 4, 8], [0, 6, 1], [0, 8, 9], [0, 9, 6],
        [1, 6, 11], [1, 10, 4], [1, 11, 10], [2, 3, 7], [2, 5, 3],
        [2, 7, 9], [2, 8, 5], [2, 9, 8], [3, 5, 10], [3, 10, 11],
        [3, 11, 7], [4, 5, 8], [4, 10, 5], [6, 7, 11], [6, 9, 7],
    ];
    let mut edges = std::collections::BTreeSet::new();
    for &[a, b, c] in &faces {
        for (x, y) in [(a, b), (b, c), (c, a)] {
            edges.insert((x.min(y), x.max(y)));
        }
    }
    assert_eq!(edges.len(), 30);
    let tetra_faces = [[0_u32, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]];
    let mut obstacles = Vec::<(DVec3, f64)>::new();
    for (a,b) in edges {
        let m = (precise(points[a as usize]) + precise(points[b as usize])) * 0.5;
        // A surviving constrained face places its midpoint corner at m.
        // Center a cavity at barycentric weights (0.5,0.2,0.3).
        let cavity = if block_retry {
            let v: Vec<_> = faces[..20].iter().find(|f| f.contains(&a) && !f.contains(&b))
                .unwrap().iter().copied().filter(|&id| id != a).collect();
            let center = m * 0.5 + precise(points[v[0] as usize]) * 0.2
                + precise(points[v[1] as usize]) * 0.3;
            assert!(faces[..20].iter().all(|f| {
                let [x,y,z] = f.map(|i| precise(points[i as usize]));
                (y-x).cross(z-x).normalize().dot(center-x) < -0.22
            }));
            Some(center)
        } else {
            None
        };
        let mut add_shell = |center: DVec3, scale: f64, cavity: bool| {
            let radius = scale * 1.733;
            assert!(obstacles.iter().all(|&(other, r)| (center - other).length() > radius + r));
            obstacles.push((center, radius));
            let base = points.len() as u32;
            for d in [[1., 1., 1.], [1., -1., -1.], [-1., 1., -1.], [-1., -1., 1.]] {
                let p = (center + scale * DVec3::from_array(d)).as_vec3().to_array();
                assert!((precise(p) - center).length() < radius);
                points.push(p);
            }
            faces.extend(tetra_faces.map(|[i, j, k]| {
                if cavity { [base+i, base+k, base+j] } else { [base+i, base+j, base+k] }
            }));
        };
        if let Some(center) = cavity {
            add_shell(m * 1.25, 0.125, false);
            add_shell(center, 0.012, true);
        } else {
            add_shell(m * 1.125, 0.008, false);
        }
    }
    if unused_vertex {
        points.push([0., 0., 0.]);
    }
    let attrs = MeshAttributes {
        normals: Some(vec![[0., 0., 3.]; points.len()]),
        tangents: Some(vec![[2., 0., 0., -2.]; points.len()]),
        ..MeshAttributes::default()
    };
    let mesh = Mesh::new_with_attributes(points, faces, attrs, None).unwrap();
    assert!(mesh.topology_report().is_closed_manifold());
    assert!(embedding::embedded(&mesh, false));
    mesh
}

#[test]
fn neither_schedule_safe_preserves_the_original_mesh_and_identity_report() {
    for unused in [false, true] {
        let mesh = protected_icosahedron_for_contact_test(true, unused);
        assert_eq!(mesh.triangle_count(), 260);
        // Test the fallback preconditions independently of the fitted solver.
        for placement in [SimplifyPlacement::Unconstrained, SimplifyPlacement::EdgeConstrained] {
            let ordinary = simplify_mesh(&mesh, MeshSimplifyOptions {
                placement, ..MeshSimplifyOptions::triangle_count(258)
            }).unwrap();
            assert_eq!(ordinary.report.accepted_collapses, 1);
            assert!(!embedding::embedded(&ordinary.mesh, false));
        }
        for target in [258, 257] {
            let out = mesh.simplified_surface(SimplifyTarget::TriangleCount(target)).unwrap();
            assert_eq!(out.report.accepted_collapses, 0);
            assert_eq!(out.report.requested_triangle_count, target);
            assert_eq!(out.report.achieved_triangle_count, 260);
            assert_eq!(out.report.stop_reason, SimplifyStopReason::NoLegalCollapse);
            assert!(out.report.triangle_removals.is_empty());
            assert_eq!(out.report.topology_after, out.report.topology_before);
            assert_eq!(out.mesh.vertices(), mesh.vertices());
            assert_eq!(out.mesh.triangles(), mesh.triangles());
            assert_eq!(out.mesh.attributes(), mesh.attributes());
            assert_eq!(out.report.source_vertex_to_output.len(), mesh.vertex_count());
            assert_eq!(out.report.source_triangle_to_output.len(), 260);
            for (i, &v) in out.report.source_vertex_to_output.iter().enumerate() {
                assert_eq!(v, Some(i as u32));
            }
            for (i, &f) in out.report.source_triangle_to_output.iter().enumerate() {
                assert_eq!(f, Some(i as u32));
            }
        }
    }
}

#[test]
fn fitted_endpoint_does_not_swallow_a_closed_external_solid() {
    let mesh = protected_icosahedron_for_contact_test(false, false);
    for target in [138, 137] {
        let out = mesh.simplified_surface(SimplifyTarget::TriangleCount(target)).unwrap();
        assert!(embedding::embedded(&out.mesh, false));
        let shell: Vec<_> = out.report.output_triangle_sources.iter()
            .zip(out.mesh.triangles()).filter(|(id, _)| **id < 20)
            .map(|(_, f)| f.map(|v| precise(out.mesh.vertices()[v as usize])))
            .collect();
        assert!(shell.len() >= 18);
        let mut swallowed = vec![];
        for k in 0..30 {
            let wholly_inside = (12+k*4..16+k*4).all(|i| {
                let id = out.report.source_vertex_to_output[i].unwrap();
                let p = precise(out.mesh.vertices()[id as usize]);
                assert_eq!(p, precise(mesh.vertices()[i]));
                shell.iter().all(|&[x,y,z]| (y-x).cross(z-x).dot(p-x) < 0.)
            });
            if wholly_inside {
                swallowed.push(k);
            }
        }
        assert!(swallowed.is_empty(), "target {target} put exterior tetrahedra {swallowed:?} inside");
    }
}

#[test]
fn rejected_surface_with_zero_step_retry_returns_input_channels_and_unused_vertices() {
    let phi = (1.0 + 5.0_f32.sqrt()) * 0.5;
    let mut points: Vec<[f32; 3]> = vec![
        [0., 1., phi], [0., -1., phi], [0., 1., -phi], [0., -1., -phi],
        [phi, 0., 1.], [phi, 0., -1.], [-phi, 0., 1.], [-phi, 0., -1.],
        [1., phi, 0.], [-1., phi, 0.], [1., -phi, 0.], [-1., -phi, 0.],
    ];
    let mut faces: Vec<[u32; 3]> = vec![
        [0, 1, 4], [0, 4, 8], [0, 6, 1], [0, 8, 9], [0, 9, 6],
        [1, 6, 11], [1, 10, 4], [1, 11, 10], [2, 3, 7], [2, 5, 3],
        [2, 7, 9], [2, 8, 5], [2, 9, 8], [3, 5, 10], [3, 10, 11],
        [3, 11, 7], [4, 5, 8], [4, 10, 5], [6, 7, 11], [6, 9, 7],
    ];
    for [x, y, _] in &mut points {
        *y += *x * 0.75;
        *x *= 0.125;
    }
    // All original points are below z=1.62. The predicted unconstrained
    // optimum is (0,0,1.99895), strictly inside this tetrahedron.
    points.extend([
        [0.03, 0.03, 2.03], [0.03,-0.03,1.97],
        [-0.03,0.03,1.97], [-0.03,-0.03,2.03],
        [0.,0.,0.], // intentionally unreferenced
    ]);
    faces.extend([[12,13,14],[12,15,13],[12,14,15],[13,15,14]]);
    let materials = faces.iter().enumerate().map(|(i,f)| {
        if f.contains(&0) || f.contains(&1) { 0 } else { i as u32 + 1 }
    }).collect();
    let attrs = MeshAttributes {
        normals: Some(vec![[0.,0.,3.]; points.len()]),
        tangents: Some(vec![[2.,0.,0.,-2.]; points.len()]),
        ..MeshAttributes::default()
    };
    let mesh = Mesh::new_with_attributes(points,faces,attrs,Some(materials)).unwrap();
    assert!(mesh.topology_report().is_closed_manifold());
    assert!(embedding::embedded(&mesh,false));
    let target = SimplifyTarget::TriangleCount(22);
    let ordinary = |placement| simplify_mesh(&mesh, MeshSimplifyOptions {
        target, placement, ..MeshSimplifyOptions::default()
    }).unwrap();
    let first = ordinary(SimplifyPlacement::Unconstrained);
    assert_eq!(first.report.accepted_collapses,1);
    assert!(!embedding::embedded(&first.mesh,false));
    let retry = ordinary(SimplifyPlacement::EdgeConstrained);
    assert_eq!(retry.report.accepted_collapses,0);
    assert!(embedding::embedded(&retry.mesh,false));
    assert_eq!(retry.mesh.vertex_count(),16);
    let out = mesh.simplified_surface(target).unwrap();
    assert_eq!(out.report.stop_reason,SimplifyStopReason::NoLegalCollapse);
    assert_eq!(out.report.accepted_collapses,0);
    assert_eq!(out.report.requested_triangle_count,22);
    assert_eq!(out.report.achieved_triangle_count,24);
    assert_eq!(out.mesh.vertex_count(),mesh.vertex_count());
    assert_eq!(out.mesh.attributes(),mesh.attributes());
    assert_eq!(out.report.source_vertex_to_output[16],Some(16));
    assert_eq!(out.report.topology_before,out.report.topology_after);
}

#[test]
fn a_contact_free_reduction_must_not_turn_a_closed_shell_inside_out() {
    for spectator in [false,true] {
        for reverse in [false,true] {
            let mut points = vec![
                [7.,6.,4.], [0.,8.,0.], [-8.,0.,0.], [8.,0.,0.], [-7.,-14.,-1.],
            ];
            let mut faces = vec![
                [0_u32,1,2], [0,2,3], [0,3,1], [4,2,1], [4,3,2], [4,1,3],
            ];
            let mut labels = vec![0_u32,0,0,0,1,0];
            if spectator {
                points.extend([
                    [42.,10.,10.], [42.,-10.,-10.], [22.,10.,-10.], [22.,-10.,10.],
                ]);
                faces.extend([[5,6,7],[5,8,6],[5,7,8],[6,8,7]]);
                labels.extend([2,3,4,5]);
            }
            if reverse {
                for f in &mut faces { f.swap(1,2); }
            }
            let mesh = Mesh::new_with_attributes(points,faces,MeshAttributes::default(),Some(labels)).unwrap();
            assert!(mesh.topology_report().is_closed_manifold());
            assert!(embedding::embedded(&mesh,false));
            let target = SimplifyTarget::TriangleCount(mesh.triangle_count()-2);
            let sign = if reverse {-1.} else {1.};
            let small_volume = |out: &MeshSimplifyResult| {
                out.mesh.triangles().iter().zip(&out.report.output_triangle_sources)
                    .filter(|(_,id)| **id < 6)
                    .map(|(f,_)| {
                        let [a,b,c] = f.map(|id| precise(out.mesh.vertices()[id as usize]));
                        a.dot(b.cross(c)) / 6.
                    }).sum::<f64>()
            };
            // Both ordinary placements are legal, and both invert the small
            // shell despite preserving the local normals and all incidence.
            for placement in [SimplifyPlacement::Unconstrained, SimplifyPlacement::EdgeConstrained] {
                let ordinary = simplify_mesh(&mesh,MeshSimplifyOptions {
                    target, placement, ..MeshSimplifyOptions::default()
                }).unwrap();
                assert_eq!(ordinary.report.accepted_collapses,1);
                assert!(ordinary.report.topology_after.is_closed_manifold());
                assert!(embedding::embedded(&ordinary.mesh,false));
                assert!(sign * small_volume(&ordinary) < -10.);
                if spectator {
                    assert!(sign * ordinary.report.signed_volume_after > 0.);
                }
            }
            let out = mesh.simplified_surface(target).unwrap();
            assert!(sign * small_volume(&out) > 0.);
            assert_eq!(out.report.accepted_collapses,0);
            assert_eq!(out.report.stop_reason,SimplifyStopReason::NoLegalCollapse);
            assert_eq!(out.mesh,mesh);
        }
    }
}

#[cfg(all(test, feature = "gpu-core"))]
mod prepared_edge_tests {
    use super::*;

    fn statuses(source: &FixedSource, ranks: &[u32]) -> Vec<u32> {
        (0..ranks.len()).map(|i| {
            let row = source.rows.row(i);
            if row.len() > 16 {
                3
            } else if !closed_fan(row) {
                0
            } else if row.iter().any(|w| ranks[w.left as usize] > ranks[i]) {
                1
            } else {
                2
            }
        }).collect()
    }

    #[test]
    fn initial_scores_require_the_same_ownership_and_ranking() {
        let local = [0, 1, EXTERIOR | 2];
        let scores = InitialScores::new(&local, 1280, &LARGE_CUT).unwrap();
        assert!(scores.matches(&local, &SMALL_CUT));
        assert!(!scores.matches(&local, &STANDARD_FIT));
        assert!(!scores.matches(&local, &FINE_FIT));
        assert!(!scores.matches(&[0, 1, 2], &LARGE_CUT));

        let mut queue = Buckets::new(2);
        for i in 0..7 {
            queue.insert(Entry {
                a: 0, b: 1, versions: [0; 2], point: [i as f32; 3], rank: 1, next: NONE,
            });
        }
        // A dense or overflowed queue is never partially captured.
        assert!(queue.initial_scores(2).is_none());
        assert_eq!(queue.initial_scores(3).unwrap().len(), 7);
        queue.overflowed = true;
        assert!(queue.initial_scores(3).is_none());
    }

    #[test]
    fn prepared_scores_preserve_cold_warm_and_changed_target_results() {
        for mesh in [
            crate::primitives::deformed_sphere(1.0, 32, 16).unwrap(),
            crate::primitives::deformed_sphere(1.0, 64, 32).unwrap(),
            crate::primitives::uv_sphere(1.0, 64, 32).unwrap(),
        ] {
            for targets in [[2, 2, 1, 3], [1, 3, 2, 2]] {
                let (order, ranks, fixed) = prepare(&mesh).unwrap();
                let status = statuses(&fixed, &ranks);
                assert!(status.contains(&3));
                assert_eq!(status.contains(&1), order.len() > patch_width(order.len()));
                let mut completed = 0;
                for numerator in targets {
                    let target = mesh.triangle_count() / 4 * numerator;
                    let expected = fit_surface(&mesh, target, None, false).unwrap();
                    for parallel in [false, true] {
                        let mut words = status.clone();
                        let links = FirstPass::new(&order, &ranks, &mut words, &fixed);
                        assert!(links.valid);
                        let actual = fit_surface(&mesh, target, Some(links), parallel).unwrap();
                        assert_eq!(expected.is_some(), actual.is_some());
                        if let (Some(a), Some(b)) = (&expected, &actual) {
                            completed += 1;
                            assert_eq!(a.report, b.report);
                            assert_eq!(a.mesh.triangles(), b.mesh.triangles());
                            assert_eq!(a.mesh.vertex_count(), b.mesh.vertex_count());
                            assert!(a.mesh.vertices().iter().zip(b.mesh.vertices())
                                .all(|(&x, &y)| x.map(f32::to_bits) == y.map(f32::to_bits)));
                        }
                    }
                }
                assert!(completed > 0);
                let initial = fixed.initial.get().unwrap().as_ref().unwrap();
                assert!(initial.patches.iter().any(|p| p.get().is_some_and(Option::is_some)));
                let mut words = status;
                words[0] = 0;
                let invalid = FirstPass::new(&order, &ranks, &mut words, &fixed);
                assert!(!invalid.valid);
                assert!(fit_surface(&mesh, mesh.triangle_count() / 2, Some(invalid), false)
                    .unwrap().is_none());
            }
        }
    }
}
