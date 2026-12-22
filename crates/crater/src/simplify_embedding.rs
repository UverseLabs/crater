//! Check the actual returned triangles, after f32 rounding.
//!
//! A link test prevents a topological pinch. It cannot tell whether a
//! contraction has pushed a point through a remote part of the surface.
//! This check runs only on topologically closed oriented results.

use super::*;

// For any coordinate projection, bound the error of the six operations
// in the oriented area by 16 eps times the sum of the product magnitudes.
// Finite f32 coordinates cannot overflow or underflow the f64 intermediates.
// A zero bit is inconclusive and requires another projection or an exact test.
#[inline]
fn projected(u: DVec3, v: DVec3) -> u8 {
    let left = DVec3::new(u.y * v.z, u.z * v.x, u.x * v.y);
    let right = DVec3::new(u.z * v.y, u.x * v.z, u.y * v.x);
    let det = left - right;
    let err = (left.abs() + right.abs()) * (16.0 * f64::EPSILON);
    (det.cmpgt(err).bitmask() | (det.cmplt(-err).bitmask() << 3)) as u8
}

// If all wedges at v project with the same strict orientation and make
// exactly one turn, their interiors are disjoint in projection. Wedges
// can then meet only in the shared indexed vertex or edge. Count one
// crossing per turn with half-open intervals, including rays through a
// neighbor. Every wedge has projected angle strictly between 0 and pi.
fn simple_fans(mesh: &Mesh) -> Vec<u8> {
    let mut flags = vec![0x3f_u8; mesh.vertex_count()];
    let mut once = vec![0_u8; mesh.vertex_count()];
    for &[a, b, c] in mesh.triangles() {
        let [x, y, z] = [a, b, c].map(|i| precise(mesh.vertices()[i as usize]));
        let sign = projected(y - x, z - x);
        for (id, p, q, r) in [(a, x, y, z), (b, y, z, x), (c, z, x, y)] {
            let i = id as usize;
            let up = (q.cmple(p) & r.cmpgt(p)).bitmask() as u8;
            // Drop X/Y/Z and count crossings in Y/Z/X respectively.
            let hits = (up >> 1) | ((up & 1) << 2);
            let repeated = once[i] & hits;
            flags[i] &= sign & !(repeated | repeated << 3);
            once[i] |= hits;
        }
    }
    for (mask, seen) in flags.iter_mut().zip(once) {
        *mask &= seen | seen << 3;
    }
    flags
}

#[derive(Clone, Copy)]
struct Bounds {
    lo: [f32; 3],
    hi: [f32; 3],
}

impl Bounds {
    #[inline]
    fn union(self, other: Self) -> Self {
        Self {
            lo: std::array::from_fn(|i| self.lo[i].min(other.lo[i])),
            hi: std::array::from_fn(|i| self.hi[i].max(other.hi[i])),
        }
    }

    #[inline]
    fn overlaps(self, other: Self) -> bool {
        (0..3).all(|i| self.lo[i] <= other.hi[i] && other.lo[i] <= self.hi[i])
    }

    #[inline]
    fn face(mesh: &Mesh, face: u32) -> Self {
        let [a, b, c] = mesh.triangles()[face as usize].map(|v| mesh.vertices()[v as usize]);
        Self {
            lo: std::array::from_fn(|i| a[i].min(b[i]).min(c[i])),
            hi: std::array::from_fn(|i| a[i].max(b[i]).max(c[i])),
        }
    }
}

struct Tree<'a> {
    mesh: &'a Mesh,
    simple: Vec<u8>,
    order: Vec<(u32, u32)>,
    levels: Vec<Vec<Bounds>>,
}

const FANOUT_BITS: usize = 2;
const FANOUT: usize = 1 << FANOUT_BITS;

impl Tree<'_> {
    // The sort affects locality only. Every closed box is formed from
    // actual vertices and every overlapping pair reaches the leaf test.
    fn build(mesh: &Mesh, parallel: bool) -> Tree<'_> {
        Self::index(mesh, parallel, true)
    }

    fn index(mesh: &Mesh, parallel: bool, fans: bool) -> Tree<'_> {
        let mut lo = DVec3::splat(f64::INFINITY);
        let mut hi = DVec3::splat(f64::NEG_INFINITY);
        for &v in mesh.vertices() {
            let p = precise(v);
            lo = lo.min(p);
            hi = hi.max(p);
        }
        let scale = (1023.0 / 3.0) / (hi - lo).max_element();
        let key = |(i, ids): (usize, &[u32; 3])| {
            let [a, b, c] = ids.map(|id| precise(mesh.vertices()[id as usize]) - lo);
            let p = ((a + b + c) * scale).as_uvec3();
            let morton = spread(p.x) | (spread(p.y) << 1) | (spread(p.z) << 2);
            (morton, i as u32)
        };
        let (simple, (order, levels)) = join(
            parallel,
            || if fans { simple_fans(mesh) } else { Vec::new() },
            || {
                let order: Vec<_> = if parallel {
                    let mut items: Vec<_> = mesh.triangles().par_iter().enumerate().map(key).collect();
                    items.par_sort_unstable();
                    items
                } else {
                    let mut items: Vec<_> = mesh.triangles().iter().enumerate().map(key).collect();
                    items.sort_unstable();
                    items
                };
                let bounds = |&(_, id): &(u32, u32)| Bounds::face(mesh, id);
                let leaves: Vec<_> = if parallel {
                    order.par_iter().with_min_len(1024).map(bounds).collect()
                } else {
                    order.iter().map(bounds).collect()
                };
                let mut levels = vec![leaves];
                while levels.last().unwrap().len() > 1 {
                    let lower = levels.last().unwrap();
                    let merge = |chunk: &[Bounds]| chunk.iter().copied().reduce(Bounds::union).unwrap();
                    let upper = if parallel && lower.len() >= 4096 {
                        lower.par_chunks(FANOUT).with_min_len(256).map(merge).collect()
                    } else {
                        lower.chunks(FANOUT).map(merge).collect()
                    };
                    levels.push(upper);
                }
                (order, levels)
            },
        );
        Tree { mesh, simple, order, levels }
    }

    #[inline]
    fn clear(&self, i: usize, j: usize) -> bool {
        let a = self.order[i].1;
        let b = self.order[j].1;
        let pa = self.mesh.triangles()[a as usize];
        let pb = self.mesh.triangles()[b as usize];
        if pa.into_iter().any(|v| pb.contains(&v) && self.simple[v as usize] != 0) {
            return true;
        }
        !matches!(crate::repair::exact_triangle_contact(self.mesh, a.min(b), a.max(b)), Some((_, true)))
    }

    // Each pair of leaf blocks is visited once by the earlier block.
    fn visit(&self, first: usize, depth: usize, node: usize) -> bool {
        if node < first >> (FANOUT_BITS * (depth - 1)) {
            return true;
        }
        let left = self.levels[1][first];
        if !left.overlaps(self.levels[depth][node]) {
            return true;
        }
        if depth == 1 {
            let leaves = &self.levels[0];
            let limit = |n: usize| ((n + 1) * FANOUT).min(leaves.len());
            for i in first * FANOUT..limit(first) {
                for j in (node * FANOUT).max(i + 1)..limit(node) {
                    if leaves[i].overlaps(leaves[j]) && !self.clear(i, j) {
                        return false;
                    }
                }
            }
            return true;
        }
        let start = node * FANOUT;
        (start..(start + FANOUT).min(self.levels[depth - 1].len())).all(|id| {
            self.visit(first, depth - 1, id)
        })
    }
}

// Count a +X ray through (y + e, z + e^2) for infinitesimal e > 0.
// This half-open rule counts a shared edge or vertex consistently, even
// when its projected endpoints are horizontal. There is no numeric offset.
fn crossing(p: [f32; 3], triangle: [[f32; 3]; 3]) -> Option<i64> {
    use crate::exact_predicates::{orient2d, orient3d, sign};

    let [a, b, c] = triangle.map(|v| v.map(f64::from));
    let p = p.map(f64::from);
    let yz = |v: [f64; 3]| [v[1], v[2]];
    let direction = sign(orient2d(yz(a), yz(b), yz(c)));
    if direction == 0 {
        return Some(0);
    }
    for (u, v) in [(a, b), (b, c), (c, a)] {
        let mut side = sign(orient2d(yz(u), yz(v), yz(p)));
        if side == 0 {
            side = sign(u[2] - v[2]);
            if side == 0 {
                side = sign(v[1] - u[1]);
            }
        }
        if side != direction {
            return Some(0);
        }
    }
    // orient3d is positive *below* the oriented plane. A zero here
    // would put the unperturbed representative on a foreign triangle.
    let side = sign(orient3d(a, b, c, p));
    (side != 0).then_some(if side == direction { i64::from(direction) } else { 0 })
}

// An embedded, locally consistent mesh can still turn inside out. For
// each closed shell, the sign of its enclosed volume fixes its winding.
fn exact_orientation<'a>(mesh: &Mesh, faces: impl Iterator<Item = &'a [u32; 3]>) -> i32 {
    use crate::exact::sum::ExactSum;

    let mut sum = ExactSum::new();
    let mut triple = |x: f64, y: f64, z: f64| {
        // x*y has at most 48 significant bits. Split after 24, so both
        // products with z are exact too. All nonzero intermediate values
        // for finite f32 coordinates are normal f64, even at the extremes.
        let pair = x * y;
        let high = f64::from_bits(pair.to_bits() & (u64::MAX << 29));
        sum.add(high * z);
        sum.add((pair - high) * z);
    };
    for face in faces {
        let [a, b, c] = face.map(|i| mesh.vertices()[i as usize].map(f64::from));
        for (i, j, k) in [(0, 1, 2), (1, 2, 0), (2, 0, 1)] {
            triple(a[i], b[j], c[k]);
            triple(-a[i], b[k], c[j]);
        }
    }
    // Every nonzero sum is at least 2^-447. Final rounding cannot
    // obscure its sign. The common factor 1/6 is unnecessary.
    crate::exact_predicates::sign(sum.value())
}

fn orientation(mesh: &Mesh, volume: f64) -> i32 {
    let bounds = mesh.bounds();
    let m = precise(bounds.min.to_array()).abs().max(precise(bounds.max.to_array()).abs());
    let n = mesh.triangle_count() as f64;
    // Each report term has six signed products divided by six. Their
    // absolute sum is at most Mx*My*Mz. A product encounters at most
    // n+8 roundings including accumulation. For n <= u32::MAX this
    // bound exceeds gamma(n+8) and allows for rounding the bound itself.
    let bound = 2.0 * f64::EPSILON * (n + 8.0) * n * m.x * m.y * m.z;
    if volume.abs() > bound {
        crate::exact_predicates::sign(volume)
    } else {
        exact_orientation(mesh, mesh.triangles().iter())
    }
}

fn same_orientation(source: &Mesh, output: &Mesh, report: &MeshSimplifyReport) -> bool {
    let sign = orientation(source, report.topology_before.signed_volume);
    sign != 0 && sign == orientation(output, report.topology_after.signed_volume)
}

fn shell_orientations(
    mesh: &Mesh,
    owners: impl Iterator<Item = u32>,
) -> std::collections::BTreeMap<u32, i32> {
    let mut faces = std::collections::BTreeMap::<u32, Vec<_>>::new();
    for (owner, face) in owners.zip(mesh.triangles()) {
        faces.entry(owner).or_default().push(face);
    }
    faces.into_iter().map(|(id, list)| (id, exact_orientation(mesh, list.into_iter()))).collect()
}

fn component(parents: &mut [u32], mut i: u32) -> u32 {
    while parents[i as usize] != i {
        let next = parents[i as usize];
        parents[i as usize] = parents[next as usize];
        i = parents[i as usize];
    }
    i
}

// Two closed shells can share one index in the ordinary fallback.
// Join across edges only. Give each shell a representative that does
// not lie on any of the others, or decline the attempted reduction.
fn touching_shells(mesh: &Mesh) -> Option<(Vec<u32>, Vec<u32>)> {
    let mut parents: Vec<u32> = (0..mesh.triangle_count()).map(|i| i as u32).collect();
    let mut open = crate::fast_hash::u64_map_with_capacity::<u32>(0);
    for (i, &[a, b, c]) in mesh.triangles().iter().enumerate() {
        for (x, y) in [(a, b), (b, c), (c, a)] {
            let key = (u64::from(x.min(y)) << 32) | u64::from(x.max(y));
            if let Some(other) = open.remove(&key) {
                let left = component(&mut parents, i as u32);
                let right = component(&mut parents, other);
                parents[left.max(right) as usize] = left.min(right);
            } else {
                open.insert(key, i as u32);
            }
        }
    }
    if !open.is_empty() {
        return None;
    }
    let mut owner = vec![NONE; mesh.vertex_count()];
    let mut shared = vec![false; mesh.vertex_count()];
    for (i, face) in mesh.triangles().iter().enumerate() {
        let label = component(&mut parents, i as u32);
        parents[i] = label;
        for v in face.map(|v| v as usize) {
            shared[v] |= owner[v] != NONE && owner[v] != label;
            owner[v] = label;
        }
    }
    let mut representatives = vec![None; parents.len()];
    for (v, &id) in owner.iter().enumerate() {
        if id != NONE && !shared[v] && representatives[id as usize].is_none() {
            representatives[id as usize] = Some(v as u32);
        }
    }
    for id in &mut parents {
        *id = representatives[*id as usize]?;
    }
    Some((parents, representatives.into_iter().flatten().collect()))
}

fn shell_labels(mesh: &Mesh) -> (Vec<u32>, Vec<u32>) {
    let mut parents = vec![NONE; mesh.vertex_count()];
    for face in mesh.triangles() {
        let ids = face.map(|i| {
            if parents[i as usize] == NONE {
                parents[i as usize] = i;
            }
            component(&mut parents, i)
        });
        let first = ids[0].min(ids[1]).min(ids[2]);
        for i in ids {
            parents[i as usize] = first;
        }
    }
    let mut samples = Vec::new();
    for i in 0..parents.len() {
        if parents[i] != NONE {
            parents[i] = component(&mut parents, i as u32);
            if parents[i] == i as u32 {
                samples.push(i as u32);
            }
        }
    }
    let labels = if samples.len() < 2 {
        Vec::new()
    } else {
        mesh.triangles().iter().map(|f| parents[f[0] as usize]).collect()
    };
    (labels, samples)
}

impl Tree<'_> {
    fn clear_pairs(&self, parallel: bool) -> bool {
        let mut roots = 0..self.levels[1].len();
        let clear = |i| self.visit(i, self.levels.len() - 1, 0);
        if parallel {
            roots.into_par_iter().with_min_len(16).all(clear)
        } else {
            roots.all(clear)
        }
    }

    fn ray_faces(&self, point: [f32; 3], depth: usize, node: usize, hit: &mut impl FnMut(u32) -> bool) -> bool {
        let b = self.levels[depth][node];
        if b.hi[0] < point[0] || (1..3).any(|i| point[i] < b.lo[i] || point[i] > b.hi[i]) {
            return true;
        }
        if depth == 0 {
            return hit(self.order[node].1);
        }
        let start = node * FANOUT;
        (start..(start + FANOUT).min(self.levels[depth - 1].len()))
            .all(|child| self.ray_faces(point, depth - 1, child, hit))
    }

    // On a connected shell disjoint from another closed, oriented shell,
    // winding with respect to the latter is constant. Compare one mapped
    // vertex per shell. A total winding could hide a move between solids.
    fn same_nesting(&self, source: &Mesh, report: &MeshSimplifyReport, parallel: bool) -> bool {
        let (labels, samples) = if report.constraints.non_manifold_vertices == 0 {
            shell_labels(source)
        } else if let Some(parts) = touching_shells(source) {
            parts
        } else {
            return false;
        };
        if samples.len() < 2 {
            return same_orientation(source, self.mesh, report);
        }
        let original = shell_orientations(source, labels.iter().copied());
        let remaining = shell_orientations(self.mesh, report.output_triangle_sources.iter()
            .map(|&i| labels[i as usize]));
        if original != remaining || original.values().any(|&sign| sign == 0) {
            return false;
        }
        let before = Tree::index(source, parallel, false);
        let check = |&id: &u32| {
            let Some(out) = report.source_vertex_to_output[id as usize] else {
                return false;
            };
            let mut differences = std::collections::BTreeMap::<u32, i64>::new();
            for (tree, vertex, step) in [(&before, id, 1_i64), (self, out, -1)] {
                let point = tree.mesh.vertices()[vertex as usize];
                if !tree.ray_faces(point, tree.levels.len() - 1, 0, &mut |face| {
                    let original = if step == 1 { face } else { report.output_triangle_sources[face as usize] };
                    let owner = labels[original as usize];
                    if owner == id {
                        return true;
                    }
                    let triangle = tree.mesh.triangles()[face as usize].map(|i| tree.mesh.vertices()[i as usize]);
                    let Some(w) = crossing(point, triangle) else {
                        return false;
                    };
                    if w != 0 {
                        *differences.entry(owner).or_default() += step * w;
                    }
                    true
                }) {
                    return false;
                }
            }
            differences.values().all(|&w| w == 0)
        };
        if parallel {
            samples.par_iter().all(check)
        } else {
            samples.iter().all(check)
        }
    }
}

pub(super) fn preserves(source: &Mesh, result: &MeshSimplifyResult, parallel: bool) -> bool {
    let mesh = &result.mesh;
    if mesh.triangle_count() < 2 {
        return false;
    }
    // A degree-one radial embedding has only one shell. Link-preserving
    // contractions cannot merge or eliminate a closed component.
    if result.report.constraints.non_manifold_vertices == 0
        && certifies_radial_embedding(mesh, parallel, usize::MAX, None)
    {
        return same_orientation(source, mesh, &result.report);
    }
    let tree = Tree::build(mesh, parallel);
    tree.clear_pairs(parallel) && tree.same_nesting(source, &result.report, parallel)
}

#[cfg(test)]
pub(super) fn embedded(mesh: &Mesh, parallel: bool) -> bool {
    mesh.triangle_count() < 2
        || certifies_radial_embedding(mesh, parallel, usize::MAX, None)
        || Tree::build(mesh, parallel).clear_pairs(parallel)
}

/// A sufficient embedding test for the consistently wound closed surface
/// proved by closed_fan and preserved by the link-checked contractions.
/// Orientability alone does not guarantee the stored faces are coherent.
/// A false result leaves the general intersection check responsible.
///
/// Use the emitted f32 coordinates. The center is either an explicit f32
/// point or the midpoint of the output bounds, evaluated in f64. Neither
/// candidate is trusted. The face budget is checked before reading bounds.
fn certifies_radial_embedding(
    mesh: &Mesh,
    parallel: bool,
    max_faces: usize,
    center: Option<[f32; 3]>,
) -> bool {
    let faces = mesh.triangles();
    if faces.len() < 4 || faces.len() > max_faces {
        return false;
    }
    let Some(witness) = RadialWitness::from_anchor(mesh, faces[0], center) else {
        return false;
    };
    let check = |&face: &[u32; 3]| {
        let offsets = face.map(|v| dposition(mesh, v) - witness.origin);
        witness.separates(offsets)
    };
    if parallel {
        faces[1..].par_iter().with_min_len(2048).all(check)
    } else {
        faces[1..].iter().all(check)
    }
}

struct RadialWitness {
    origin: DVec3,
    sign: f64,
    ray: DVec3,
    plane: DVec3,
    volume_guard: f64,
    plane_guard: f64,
}

impl RadialWitness {
    // All coordinates are finite binary32 values. The rounded midpoint,
    // translated coordinates and stored ray are multiples of 2^-150.
    // A triple product therefore cannot underflow or overflow binary64.
    // Each determinant monomial sees at most 8 roundings. The six terms
    // have magnitude at most the box volume each, or four times that for
    // a determinant with the stored ray. 64 eps exceeds 6 gamma_8 even
    // accounting for the rounded box spans and their product.
    const MARGIN: f64 = 64.0 * f64::EPSILON;

    fn from_anchor(mesh: &Mesh, face: [u32; 3], center: Option<[f32; 3]>) -> Option<Self> {
        let bounds = mesh.bounds();
        let lo = precise(bounds.min.to_array());
        let hi = precise(bounds.max.to_array());
        let origin = center.map_or_else(|| (lo + hi) * 0.5, precise);
        if !origin.cmpgt(lo).all() || !origin.cmplt(hi).all() {
            return None;
        }
        let span = hi - lo;
        let volume_guard = Self::MARGIN * span.x * span.y * span.z;
        let [a, b, c] = face.map(|v| dposition(mesh, v) - origin);
        let volume = a.dot(b.cross(c));
        let sign = if volume > volume_guard {
            1.0
        } else if volume < -volume_guard {
            -1.0
        } else {
            return None;
        };

        // Aim toward the first face's centroid, then prove the stored
        // direction actually hits its strict interior. The sign folds
        // inward winding into all three Cramer numerators.
        let ray = ((a + b) + c) * sign;
        let guard = 4.0 * volume_guard;
        if !(ray.dot(b.cross(c)) > guard
            && ray.dot(c.cross(a)) > guard
            && ray.dot(a.cross(b)) > guard)
        {
            return None;
        }
        // A cheap plane through the ray excludes most other triangles.
        // Choose the larger normalized component without a division.
        let (plane, width) = if ray.y.abs() * span.z > ray.z.abs() * span.y {
            (DVec3::new(ray.y, -ray.x, 0.0), span.y)
        } else {
            (DVec3::new(ray.z, 0.0, -ray.x), span.z)
        };
        Some(Self {
            origin,
            sign,
            ray,
            plane,
            volume_guard,
            plane_guard: Self::MARGIN * span.x * width,
        })
    }

    #[inline]
    fn separates(&self, [a, b, c]: [DVec3; 3]) -> bool {
        let bc = b.cross(c);
        let oriented = self.sign * a.dot(bc) > self.volume_guard;
        if !oriented {
            return false;
        }
        let p = self.plane.dot(a);
        let q = self.plane.dot(b);
        let r = self.plane.dot(c);
        let side = self.plane_guard;
        if (p > side && q > side && r > side)
            || (p < -side && q < -side && r < -side)
        {
            return true;
        }

        // A single strictly negative cone coefficient excludes even a
        // boundary hit. Another hit or any unresolved case fails closed.
        let outside = -4.0 * self.volume_guard;
        self.ray.dot(bc) < outside
            || self.ray.dot(c.cross(a)) < outside
            || self.ray.dot(a.cross(b)) < outside
    }
}

#[cfg(test)]
mod radial_embedding_tests {
    use super::*;

    fn suspension(z: f32, belt: &[[f32; 3]], inward: bool) -> Mesh {
        let mut points = vec![[0.0, 0.0, z], [0.0, 0.0, -z]];
        points.extend_from_slice(belt);
        let mut faces = Vec::new();
        for i in 0..belt.len() {
            let a = 2 + i as u32;
            let b = 2 + ((i + 1) % belt.len()) as u32;
            faces.push([0, a, b]);
            faces.push([1, b, a]);
        }
        if inward {
            for face in &mut faces {
                face.swap(1, 2);
            }
        }
        let mesh = Mesh::new(points, faces).unwrap();
        let adjacency = Adjacency::source(&mesh).unwrap();
        assert!((0..mesh.vertex_count()).all(|v| closed_fan(adjacency.row(v))));
        mesh
    }

    fn octahedron([x, y, z]: [f32; 3], inward: bool) -> Mesh {
        suspension(z, &[
            [x, 0.0, 0.0], [0.0, y, 0.0], [-x, 0.0, 0.0], [0.0, -y, 0.0],
        ], inward)
    }

    #[test]
    fn signs_hold_for_both_windings_and_the_full_binary32_range() {
        let tiny = f32::from_bits(1);
        for axes in [[tiny; 3], [1.0; 3], [f32::MAX; 3], [tiny, f32::MAX, 1.0]] {
            for inward in [false, true] {
                let mesh = octahedron(axes, inward);
                assert!(certifies_radial_embedding(&mesh, false, 8, None));
                assert!(certifies_radial_embedding(&mesh, false, 8, Some([0.0; 3])));
                assert!(!certifies_radial_embedding(&mesh, false, 7, None));
            }
        }
    }

    #[test]
    fn a_nonconvex_star_and_a_remote_translation_both_pass() {
        let belt = [
            [2.0, 0.0, 0.0], [0.25, 0.25, 0.0],
            [0.0, 2.0, 0.0], [-0.25, 0.25, 0.0],
            [-2.0, 0.0, 0.0], [-0.25, -0.25, 0.0],
            [0.0, -2.0, 0.0], [0.25, -0.25, 0.0],
        ];
        let mesh = suspension(1.0, &belt, false);
        assert!(certifies_radial_embedding(&mesh, false, 16, None));
        let unit = 2.0_f32.powi(80);
        let shift = 2.0_f32.powi(100);
        let points = mesh.vertices().iter().map(|&p| p.map(|x| x * unit + shift)).collect();
        let moved = Mesh::new(points, mesh.triangles().to_vec()).unwrap();
        assert!(certifies_radial_embedding(&moved, false, 16, None));
        assert!(certifies_radial_embedding(&moved, false, 16, Some([shift; 3])));
    }

    fn double_turn(extra: Option<[f32; 3]>) -> Mesh {
        // One coherent combinatorial sphere. The polar links each go
        // around twice geometrically. Every vertex has a distinct position.
        let mut belt = vec![
            [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0],
            [2.0, 0.0, 0.0],
        ];
        if let Some(p) = extra {
            belt.push(p);
        }
        belt.extend([[0.0, 2.0, 0.0], [-2.0, 0.0, 0.0], [0.0, -2.0, 0.0]]);
        suspension(1.0, &belt, false)
    }

    #[test]
    fn a_double_winding_fails_despite_every_face_having_positive_orientation() {
        let mesh = double_turn(None);
        let mut hits = 0;
        for &face in mesh.triangles() {
            let [a, b, c] = face.map(|i| dposition(&mesh, i));
            // These small integer determinants are exactly representable.
            assert!(a.dot(b.cross(c)) > 0.0);
            if [b.cross(c), c.cross(a), a.cross(b)].into_iter()
                .all(|n| n.dot(DVec3::ONE) > 0.0)
            {
                hits += 1;
            }
        }
        assert_eq!(hits, 2);
        assert!(!certifies_radial_embedding(&mesh, false, usize::MAX, None));
    }

    #[test]
    fn a_second_sheet_hit_at_an_edge_or_vertex_is_never_ignored() {
        // The anchor aims at (1,1,1). At z=0 the other hit is inside
        // the polar edge ending at (2,2,0). At z=2 it is the endpoint.
        for z in [0.0, 2.0] {
            let mesh = double_turn(Some([2.0, 2.0, z]));
            let origin = Some([0.0; 3]);
            let w = RadialWitness::from_anchor(&mesh, mesh.triangles()[0], origin).unwrap();
            let contact = mesh.triangles()[8].map(|v| dposition(&mesh, v));
            assert!(!w.separates(contact));
            assert!(!certifies_radial_embedding(&mesh, false, usize::MAX, origin));
        }
    }

    #[test]
    fn unreliable_or_invalid_centers_and_mixed_orientations_fail_closed() {
        let mesh = octahedron([1.0; 3], false);
        for center in [[1.0, 0.0, 0.0], [2.0; 3], [f32::NAN; 3], [f32::INFINITY; 3]] {
            assert!(!certifies_radial_embedding(&mesh, false, 8, Some(center)));
        }
        let belt = |x| [[x, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]];
        for x in [2.0_f32.powi(-50), -0.25] {
            let mesh = suspension(1.0, &belt(x), false);
            assert!(!certifies_radial_embedding(&mesh, false, 8, Some([0.0; 3])));
        }
    }

    #[test]
    fn nested_closed_components_cannot_share_the_single_hit() {
        let smaller = octahedron([1.0; 3], false);
        let larger = octahedron([2.0; 3], false);
        let mut vertices = smaller.vertices().to_vec();
        let mut faces = smaller.triangles().to_vec();
        let offset = vertices.len() as u32;
        vertices.extend_from_slice(larger.vertices());
        faces.extend(larger.triangles().iter().map(|&f| f.map(|i| i + offset)));
        let nested = Mesh::new(vertices, faces).unwrap();
        assert!(!certifies_radial_embedding(&nested, false, 16, None));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn the_ray_and_decision_do_not_depend_on_worker_count() {
        let ring: Vec<_> = (0..8192).map(|i| {
            let a = std::f64::consts::TAU * i as f64 / 8192.0;
            [a.cos() as f32, a.sin() as f32, 0.0]
        }).collect();
        let one = suspension(1.0, &ring, false);
        let mut two_rings = ring.clone();
        two_rings.extend(ring.iter().map(|&v| v.map(|x| 2.0 * x)));
        let two = suspension(1.0, &two_rings, false);
        for (mesh, expected) in [(&one, true), (&two, false)] {
            assert_eq!(certifies_radial_embedding(mesh, false, usize::MAX, None), expected);
            for workers in [1, 7] {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
                let result = pool.install(|| certifies_radial_embedding(
                    mesh, true, usize::MAX, None,
                ));
                assert_eq!(result, expected);
            }
        }
    }
}

#[cfg(test)]
mod embedding_tests {
    use super::*;

    fn check(mesh: &Mesh) -> bool {
        let count = mesh.triangle_count() as u32;
        let rows = Adjacency::source(mesh).unwrap();
        assert!((0..mesh.vertex_count()).all(|i| closed_fan(rows.row(i))));
        let clear = (0..count).all(|i| {
            (i+1..count).all(|j| {
                !matches!(crate::repair::exact_triangle_contact(mesh, i, j), Some((_, true)))
            })
        });
        for parallel in [false, true] {
            assert_eq!(embedded(mesh, parallel), clear);
            let tree = Tree::build(mesh, parallel);
            assert_eq!((0..tree.levels[1].len()).all(|i| {
                tree.visit(i, tree.levels.len()-1, 0)
            }), clear);
        }
        clear
    }

    #[test]
    fn broad_phase_includes_contacts_on_box_boundaries() {
        let corners = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        let triangles = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
        for exponent in [-110, 0, 110] {
            let scale = 2.0_f32.powi(exponent);
            for n in [2, 5, 17] {
                for shift in [0.0_f32, 0.25, 1.0, f32::from_bits(1.0_f32.to_bits() + 1), 2.0] {
                    let mut vertices = Vec::new();
                    let mut faces = Vec::new();
                    for i in 0..n {
                        let dx = if i + 1 == n { shift } else { (4 * i) as f32 };
                        let base = vertices.len() as u32;
                        vertices.extend(corners.map(|[x,y,z]| [(x+dx)*scale, y*scale, z*scale]));
                        faces.extend(triangles.map(|face| face.map(|id| base+id)));
                    }
                    let mesh = Mesh::new(vertices, faces).unwrap();
                    assert_eq!(check(&mesh), shift > 1.0);
                }
            }
        }
    }

    #[test]
    fn exact_pair_replay_on_folded_and_inverted_fans() {
        let mut state = 0x8c0a_b643_u32;
        let mut coordinate = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 16) as f32 - 32768.0) / 32768.0
        };
        let mut clean = 0;
        let mut intersect = 0;
        for n in [4, 7, 13, 21] {
            for sample in 0..12 {
                let mut points = vec![[0., 0., 1.], [0., 0., -1.]];
                let mut faces = Vec::new();
                for i in 0..n {
                    let point = if sample == 0 {
                        let angle = (i as f32 / n as f32) * std::f32::consts::TAU;
                        [angle.cos(), angle.sin(), coordinate() * 0.125]
                    } else {
                        [coordinate(), coordinate(), coordinate()]
                    };
                    points.push(point);
                    let a = i + 2;
                    let b = (i+1) % n + 2;
                    faces.extend([[0, a, b], [1, b, a]]);
                }
                let mesh = Mesh::new(points, faces).unwrap();
                if check(&mesh) {
                    clean += 1;
                } else {
                    intersect += 1;
                }
            }
        }
        assert!(clean >= 4 && intersect >= 4);
    }

    fn check_perturbed_ray(mut ray: impl FnMut([f32; 3], [[f32; 3]; 3]) -> i64) {
        // The vertex on (2,0) and its opposite force a horizontal edge, so
        // the query at the center needs the second-order perturbation.
        let ring = [[-2.,-2.], [2.,-2.], [2.,0.], [2.,2.], [-2.,2.], [-2.,0.]];
        for s in [f32::from_bits(2), 1., f32::from_bits(253 << 23)] {
            let left = ring.map(|[y,z]| [-2.*s,y*s,z*s]);
            let right = ring.map(|[y,z]| [2.*s,y*s,z*s]);
            let mut faces = Vec::new();
            for i in 0..ring.len() {
                let j = (i+1)%ring.len();
                faces.push([[-2.*s,0.,0.], left[j], left[i]]);
                faces.push([[2.*s,0.,0.], right[i], right[j]]);
                faces.push([left[i], left[j], right[j]]);
                faces.push([left[i], right[j], right[i]]);
            }
            let p = [0.,-0.,0.];
            for (k,&f) in faces.iter().enumerate() {
                // The +X exit is the wedge from (2,0) to (2,2).
                assert_eq!(ray(p,f), i64::from(k == 9), "face {k}, scale {s}");
            }
            for (q, count, winding) in [
                ([0.,0.,0.], 1, 1), ([0.,1.,0.], 1, 1),
                ([0.,-1.,0.], 1, 1), ([0.,-1.,-1.], 1, 1),
                ([-3.,0.,0.], 2, 0), ([3.,0.,0.], 0, 0),
                ([-3.,-2.,0.], 2, 0), ([-3.,2.,0.], 0, 0),
                ([-3.,-2.,-2.], 2, 0), ([-3.,-2.,2.], 0, 0),
            ] {
                let p = q.map(|v|v*s);
                let mut hits = 0;
                let mut sum = 0;
                for &[a,b,c] in &faces {
                    let w = ray(p,[a,b,c]);
                    assert!((-1..=1).contains(&w));
                    assert_eq!(w, ray(p,[b,c,a]));
                    assert_eq!(-w, ray(p,[a,c,b]));
                    hits += w.abs();
                    sum += w;
                }
                assert_eq!((hits,sum), (count,winding), "point {p:?}, scale {s}");
            }
        }
    }

    #[test]
    fn symbolic_ray_handles_edges_vertices_and_signed_zero() {
        check_perturbed_ray(|p, f| crossing(p, f).unwrap());
    }

    #[test]
    fn equal_total_winding_does_not_hide_a_change_of_container() {
        let build = |shift: f32| {
            let mut vertices = Vec::new();
            let mut faces = Vec::new();
            for (x, scale) in [(0., 4.), (16., 4.), (shift, 0.25)] {
                let base = vertices.len() as u32;
                for [u, v, w] in [[1., 1., 1.], [1., -1., -1.], [-1., 1., -1.], [-1., -1., 1.]] {
                    vertices.push([x + scale * u, scale * v, scale * w]);
                }
                for [a, b, c] in [[0_u32, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]] {
                    faces.push([base + a, base + b, base + c]);
                }
            }
            Mesh::new(vertices, faces).unwrap()
        };
        let source = build(0.);
        let mut out = simplify_mesh(&source, MeshSimplifyOptions::triangle_count(12)).unwrap();
        for (shift, safe) in [(0.25, true), (16., false), (-16., false)] {
            out.mesh = build(shift);
            for parallel in [false, true] {
                assert!(embedded(&out.mesh, parallel));
                assert_eq!(preserves(&source, &out, parallel), safe);
            }
        }
    }

    #[test]
    fn volume_sign_survives_large_translation_and_cancellation() {
        for scale in [f32::from_bits(2), 1.0, 2.0_f32.powi(100)] {
            let center = 1_048_576.0 * scale;
            let points = vec![
                [center, center, center],
                [center + scale, center, center],
                [center, center + 1.5 * scale, center],
                [center, center, center + 1.25 * scale],
            ];
            for reversed in [false, true] {
                let mut triangles = vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
                if reversed {
                    for tri in &mut triangles {
                        tri.swap(0, 1);
                    }
                }
                let mesh = Mesh::new(points.clone(), triangles).unwrap();
                let expected = if reversed { -1 } else { 1 };
                assert_eq!(exact_orientation(&mesh, mesh.triangles().iter()), expected);
                assert_eq!(orientation(&mesh, mesh.topology_report().signed_volume), expected);
                assert_eq!(orientation(&mesh, 0.), expected);
            }
        }
    }

    #[test]
    fn extreme_exponents_and_permutations_retain_shell_orientation() {
        let shifted = vec![
            [10_000_000.,10_000_001.,10_000_002.],
            [10_000_267.,10_000_001.,10_000_003.],
            [10_000_000.,10_000_269.,10_000_003.],
            [10_000_266.,10_000_270.,10_000_004.],
        ];
        let tiny = f32::from_bits(1);
        let big = f32::MAX;
        let simplex = |s: f32| vec![[0.,0.,0.],[s,0.,0.],[0.,s,0.],[0.,0.,s]];
        let flat = vec![[0.,0.,0.],[big,0.,0.],[0.,big,0.],[big,big,tiny]];
        for points in [shifted, simplex(tiny), simplex(big), flat] {
            for sign in [1_i8,-1] {
                let mut faces = vec![[0,2,1],[0,1,3],[0,3,2],[1,2,3]];
                if sign < 0 {
                    for f in &mut faces { f.swap(1,2); }
                }
                for _ in 0..3 {
                    let mesh = Mesh::new(points.clone(),faces.clone()).unwrap();
                    assert!(mesh.topology_report().is_closed_manifold());
                    assert_eq!(orientation(&mesh, mesh.topology_report().signed_volume), i32::from(sign));
                    for f in &mut faces { f.rotate_left(1); }
                    faces.rotate_right(1);
                }
            }
        }
    }
}
