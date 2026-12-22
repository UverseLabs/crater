//! Admission for finite open cutters. The surface plan can emit source
//! triangles and their splits, so its finite facets must supply every part
//! of the cutting surface used inside the other operand's bounds.
use std::collections::BTreeMap;

use super::world_vertex;
use crate::{Error, MeshInstance, Result};
use crate::exact::big::{BigInt, ScaledInputs};
use crate::exact::filter::Ring;
use crate::exact::predicates::{P3, cross, dominant_axis, dot, fe3, orient2d, orient3d, project, sub3};

struct Patch {
    plane: [P3; 3],
    axis: usize,
    winding: i32,
    edges: Vec<[u32; 3]>,
}

fn side(plane: [P3; 3], p: P3) -> i32 {
    orient3d(plane[0], plane[1], plane[2], p)
}

fn boundary_edges(uses: &mut [[u32; 3]]) -> Option<Vec<[u32; 3]>> {
    let key = |&[a, b, _]: &[u32; 3]| (a.min(b), a.max(b));
    uses.sort_unstable_by_key(key);
    let mut edges = Vec::new();
    for group in uses.chunk_by(|a, b| key(a) == key(b)) {
        match group {
            [edge] => edges.push(*edge),
            [a, b] if a[0] == b[1] && a[1] == b[0] => {}
            _ => return None,
        }
    }

    Some(edges)
}

// An interior edge cancels in opposite directions. A single convex boundary
// with the face winding proves degree one throughout its interior: the
// positively oriented triangles cover that polygon exactly once.
fn boundary(patch: &mut Patch, points: &[P3]) -> Option<Vec<[u32; 3]>> {
    let edges = boundary_edges(&mut patch.edges)?;
    let mut next = BTreeMap::new();
    for &[a, b, _] in &edges {
        if next.insert(a, b).is_some() {
            return None;
        }
    }
    let start = edges.first()?[0];
    let proj = |id: u32| project(points[id as usize], patch.axis);
    let increasing = |a: [f64; 2], b: [f64; 2]| a[0] < b[0] || (a[0] == b[0] && a[1] < b[1]);
    let mut turns = 0;
    let mut a = start;
    for _ in 0..edges.len() {
        let b = next.remove(&a)?;
        let c = if b == start { edges[0][1] } else { *next.get(&b)? };
        let [pa, pb, pc] = [a, b, c].map(proj);
        let turn = orient2d(pa, pb, pc) * patch.winding;
        let forward = increasing(pa, pb);
        let next_forward = increasing(pb, pc);
        if pa == pb || turn < 0 || (turn == 0 && forward != next_forward) {
            return None;
        }
        turns += usize::from(forward && !next_forward);
        a = b;
    }
    // Consistent turns and a single turn around the circle rule out a
    // multiply wound or self-intersecting boundary.
    (a == start && turns == 1).then_some(edges)
}

fn exact_points<const N: usize>(points: [P3; N]) -> [[BigInt; 3]; N] {
    let scale = ScaledInputs::new(points.into_iter().flatten());
    points.map(|point| point.map(|v| scale.convert(v)))
}

// The orthogonal projection of p onto the triangle's plane must lie on the
// interior side of the boundary line ab. This expression is affine in p,
// so checking the eight world-space box corners proves it for the box.
fn inside_edge([a, b, c]: [P3; 3], p: P3) -> bool {
    fn inner<T: Ring>([a, b, c, p]: [[T; 3]; 4]) -> T {
        let edge = sub3(b, a.clone());
        dot(cross(edge.clone(), sub3(c, a.clone())), cross(edge, sub3(p, a)))
    }
    let points = [a, b, c, p];
    inner(points.map(fe3)).sign().unwrap_or_else(|| inner(exact_points(points)).signum()) >= 0
}

fn along_edge(a: P3, b: P3, p: P3) -> bool {
    fn forward<T: Ring>([a, b, p]: [[T; 3]; 3]) -> T {
        dot(sub3(b, a.clone()), sub3(p, a))
    }
    let points = [a, b, p];
    forward(points.map(fe3)).sign().unwrap_or_else(|| forward(exact_points(points)).signum()) >= 0
}

// A consistently oriented triangle chart of slope strictly below one has
// the same sign above/below the chart as the closest-facet predicate. For
// p and a closest point q, write r = p - q in orthogonal chart coordinates.
// A move from q toward the projection of p stays inside the footprint
// because p projects into its kernel. Minimality and the Lipschitz bound
// give |r_xy| <= L |r_z|. Thus every incident face normal agrees on the
// sign, and p lies on that side of the graph at its own projection.
fn height_chart(faces: &[[u32; 3]], points: &[P3], corners: &[P3; 8]) -> bool {
    // This rounded vector only proposes a direction. All certificates below
    // use its exact bits. Summing the area normals also handles rotated grids.
    let mut dir = [0.0; 3];
    for &face in faces {
        let [a, b, c] = face.map(|i| points[i as usize]);
        let ab: P3 = std::array::from_fn(|k| b[k] - a[k]);
        let ac: P3 = std::array::from_fn(|k| c[k] - a[k]);
        for k in 0..3 {
            let (i, j) = ((k + 1) % 3, (k + 2) % 3);
            dir[k] += ab[i] * ac[j] - ab[j] * ac[i];
        }
    }
    let scale = dir.into_iter().map(f64::abs).fold(0.0, f64::max);
    if scale == 0.0 || !scale.is_finite() {
        return false;
    }
    let dir = dir.map(|v| v / scale);
    let mut edges = Vec::new();
    for &face in faces {
        let [a, b, c] = face.map(|i| points[i as usize]);
        let inputs = [a, b, c, dir];
        let (axial, slope) = chart_slope(inputs.map(fe3));
        let certified = match (axial.sign(), slope.sign()) {
            (Some(a), Some(s)) => a > 0 && s > 0,
            _ => {
                let (axial, slope) = chart_slope(exact_points(inputs));
                axial.signum() > 0 && slope.signum() > 0
            }
        };
        if !certified {
            return false;
        }
        let [i, j, k] = face;
        edges.extend([[i, j, k], [j, k, i], [k, i, j]]);
    }
    let Some(edges) = boundary_edges(&mut edges) else { return false };
    let axis = (0..3).find(|&k| dir[(k + 1) % 3] != 0.0 || dir[(k + 2) % 3] != 0.0).unwrap();
    let mut crossings = 0;
    for [i, j, _] in edges {
        let [a, b] = [points[i as usize], points[j as usize]];
        // Each projected edge turns strictly forward around every projection
        // in the box. One complete turn proves the boundary is simple and
        // star-shaped about each projection. The coherent face winding then
        // gives exactly one triangle layer throughout that polygon.
        for &p in corners {
            let input = [a, b, p, dir];
            let sign = chart_side(input.map(fe3)).sign()
                .unwrap_or_else(|| chart_side(exact_points(input)).signum());
            if sign <= 0 {
                return false;
            }
        }
        let upper = |v| {
            let input = [dir, v, corners[0]];
            let sign = chart_height(input.map(fe3), axis).sign()
                .unwrap_or_else(|| chart_height(exact_points(input), axis).signum());
            sign > 0
        };
        crossings += usize::from(!upper(a) && upper(b));
    }
    crossings == 1
}

// n·d > 0 and 2(n·d)² > |n|² |d|² put the normal inside the
// open 45-degree cone about the chart direction.
fn chart_slope<T: Ring>([a, b, c, d]: [[T; 3]; 4]) -> (T, T) {
    let n = cross(sub3(b, a.clone()), sub3(c, a));
    let axial = dot(n.clone(), d.clone());
    let sq = axial.clone() * axial.clone();
    (axial, sq.clone() + sq - dot(n.clone(), n) * dot(d.clone(), d))
}

fn chart_side<T: Ring>([a, b, p, d]: [[T; 3]; 4]) -> T {
    dot(d, cross(sub3(b, a.clone()), sub3(p, a)))
}

fn chart_height<T: Ring>([d, p, origin]: [[T; 3]; 3], axis: usize) -> T {
    cross(d, sub3(p, origin))[axis].clone()
}

fn planar_patches(faces: &[[u32; 3]], points: &[P3]) -> Result<Vec<Patch>> {
    let mut patches = Vec::<Patch>::new();
    for &face in faces {
        let plane = face.map(|v| points[v as usize]);
        let Some((axis, winding)) = dominant_axis(plane) else { continue };
        let existing = patches.iter().position(|patch| plane.iter().all(|&p| side(patch.plane, p) == 0));
        let patch = if let Some(i) = existing {
            &mut patches[i]
        } else {
            if patches.len() == 2 {
                return Err(Error::UnsupportedSheetExtent);
            }
            patches.push(Patch { plane, axis, winding, edges: Vec::new() });
            patches.last_mut().unwrap()
        };
        let [a, b, c] = plane.map(|p| project(p, patch.axis));
        if orient2d(a, b, c) != patch.winding {
            return Err(Error::UnsupportedSheetExtent);
        }
        let [i, j, k] = face;
        patch.edges.extend([[i, j, k], [j, k, i], [k, i, j]]);
    }

    Ok(patches)
}

pub(super) fn check(sheet: MeshInstance<'_>, other: MeshInstance<'_>) -> Result<()> {
    if other.mesh.triangles().is_empty() || sheet.mesh.triangles().is_empty() {
        return Ok(());
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for i in 0..other.mesh.vertex_count() {
        let p = world_vertex(other, i as u32);
        if !p.iter().all(|v| v.is_finite()) {
            return Err(Error::UnsupportedTransform);
        }
        for axis in 0..3 {
            lo[axis] = lo[axis].min(p[axis]);
            hi[axis] = hi[axis].max(p[axis]);
        }
    }
    let corners: [P3; 8] = std::array::from_fn(|i| {
        std::array::from_fn(|axis| if i & (1 << axis) == 0 { lo[axis] } else { hi[axis] })
    });
    let points: Vec<_> = (0..sheet.mesh.vertex_count()).map(|i| world_vertex(sheet, i as u32)).collect();
    if !points.iter().flatten().all(|v| v.is_finite()) {
        return Err(Error::UnsupportedTransform);
    }
    let tri = |face: [u32; 3]| face.map(|i| points[i as usize]);

    // A common strict side of every possible nearest facet is constant
    // throughout the entire box, including for a very distant, tiny cutter.
    let mut common = None;
    if sheet.mesh.triangles().iter().all(|&face| {
        let plane = tri(face);
        if dominant_axis(plane).is_none() {
            return true;
        }
        let sign = *common.get_or_insert_with(|| side(plane, corners[0]));
        sign != 0 && corners.iter().all(|&p| side(plane, p) == sign)
    }) {
        return Ok(());
    }

    if height_chart(sheet.mesh.triangles(), &points, &corners) {
        return Ok(());
    }

    let mut patches = planar_patches(sheet.mesh.triangles(), &points)?;
    let boundaries = patches.iter_mut()
        .map(|patch| boundary(patch, &points))
        .collect::<Option<Vec<_>>>()
        .ok_or(Error::UnsupportedSheetExtent)?;
    let mut seam = BTreeMap::new();
    for (i, edges) in boundaries.iter().enumerate() {
        for &edge in edges {
            let [a, b, _] = tri(edge);
            if patches.len() == 2
                && side(patches[1 - i].plane, a) == 0
                && side(patches[1 - i].plane, b) == 0
            {
                let (start, end) = (edge[0], edge[1]);
                let key = (start.min(end), start.max(end));
                let entry = seam.entry(key).or_insert([None, None]);
                entry[i] = Some(start == key.0);
            } else if !corners.iter().all(|&p| inside_edge(tri(edge), p)) {
                return Err(Error::UnsupportedSheetExtent);
            }
        }
    }
    if patches.len() == 2 {
        // The nearest point of an infinite half-plane is the perpendicular
        // projection either on its plane, or on its crease. Both patches
        // must physically contain that crease projection. Convexity fills
        // the whole interval between the extreme shared endpoints.
        if seam.is_empty() || seam.values().any(|v| v[0].is_none() || v[1].is_none() || v[0] == v[1]) {
            return Err(Error::UnsupportedSheetExtent);
        }
        let &(first, second) = seam.keys().next().unwrap();
        let axis = (0..3).find(|&k| points[first as usize][k] != points[second as usize][k]).unwrap();
        let mut endpoints = seam.keys().flat_map(|&(a, b)| [points[a as usize], points[b as usize]]);
        let first = endpoints.next().unwrap();
        let (mut start, mut end) = (first, first);
        for p in endpoints {
            if p[axis] < start[axis] { start = p; }
            if p[axis] > end[axis] { end = p; }
        }
        if !corners.iter().all(|&p| along_edge(start, end, p) && along_edge(end, start, p)) {
            return Err(Error::UnsupportedSheetExtent);
        }
    }
    Ok(())
}
