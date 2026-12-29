//! Closes a surface completely, whatever its holes look like. [`repair_mesh`]
//! fills flat holes with a certified result; this fills the others, too, with
//! the smallest surface that fits the rim, and takes out the faces that no
//! closed surface can have.
//!
//! [`repair_mesh`]: crate::repair::repair_mesh
use std::collections::{HashMap, HashSet};

use crate::{Mesh, MeshAttributes, Result};

/// A surface without holes, and where its parts come from.
#[derive(Clone, Debug)]
pub struct ClosedMesh {
    /// `None` when nothing is left: the input was flat or only scraps.
    pub mesh: Option<Mesh>,
    /// Holes closed.
    pub holes: usize,
    /// Faces taken out: three or more on one edge, or loose flat scraps.
    pub removed: usize,
    /// For every face the one of the input, or `None` for a new one.
    pub triangle_sources: Vec<Option<u32>>,
    /// For every input vertex its new number, or `None` when it is gone.
    pub vertex_outputs: Vec<Option<u32>>,
}

/// Above this many corners the best fill costs too much, and corners are cut
/// off one by one.
const EXACT_RIM: usize = 160;
/// Taking out faces opens new holes; a few rounds settle almost every mesh.
const ROUNDS: usize = 12;

type Face = [u32; 3];

fn edge(a: u32, b: u32) -> u64 {
    (u64::from(a.min(b)) << 32) | u64::from(a.max(b))
}

fn edges_of([a, b, c]: Face) -> [(u32, u32); 3] {
    [(a, b), (b, c), (c, a)]
}

/// Closes `mesh`, whose equal corners are one vertex and whose faces agree
/// with their neighbours where they can. New faces take the material of their
/// neighbours; the other channels are left out, because a new face has none.
pub fn close_mesh(mesh: &Mesh) -> Result<ClosedMesh> {
    let mut points: Vec<[f64; 3]> = mesh.vertices().iter().map(|p| p.map(f64::from)).collect();
    let mut faces: Vec<Face> = mesh.triangles().to_vec();
    let mut own: Vec<Option<u32>> = (0..faces.len() as u32).map(Some).collect();
    let mut rims = Vec::new();
    for _ in 0..ROUNDS {
        let mut edges = Edges::of(&faces);
        let sound = |face: &Face| {
            let [a, b, c] = *face;
            let crowded = |(a, b)| edges.crowded.contains(&edge(a, b));
            a != b && b != c && c != a && !edges_of(*face).into_iter().any(crowded)
        };
        if !faces.iter().all(sound) {
            let kept = faces.iter().zip(&own).filter(|(face, _)| sound(face));
            (faces, own) = kept.map(|(&face, &own)| (face, own)).unzip();
            edges = Edges::of(&faces);
        }
        let found = rims_of(&faces, &edges.open);
        if found.is_empty() {
            break;
        }
        let mut fill = Fill::new(&edges.all, &found);
        for whole in found {
            let from = fill.faces.len();
            let rim = fill.shorten(whole.clone(), &points);
            let smallest = (rim.len() <= EXACT_RIM)
                .then(|| fill.smallest(&rim, &points))
                .flatten();
            match smallest {
                Some(more) => fill.faces.extend(more),
                None => {
                    // Every way across uses an edge that is there already: a
                    // new corner in the middle.
                    let middle = points.len() as u32;
                    let sum = |k| rim.iter().map(|&v| points[v as usize][k]).sum::<f64>();
                    points.push([0, 1, 2].map(|k| sum(k) / rim.len() as f64));
                    let next = rim.iter().cycle().skip(1);
                    let around = rim.iter().zip(next).map(|(&a, &b)| [a, b, middle]);
                    fill.faces.extend(around);
                }
            }
            for &face in &fill.faces[from..] {
                fill.near.extend(edges_of(face).map(|(a, b)| edge(a, b)));
            }
            rims.push(whole);
        }
        own.resize(own.len() + fill.faces.len(), None);
        faces.extend(fill.faces);
    }
    finish(mesh, points, faces, own, &rims)
}

struct Edges {
    /// Every edge once per face, sorted.
    all: Vec<u64>,
    /// Edges with one face.
    open: HashSet<u64>,
    /// Edges with three or more.
    crowded: HashSet<u64>,
}

impl Edges {
    fn of(faces: &[Face]) -> Self {
        let edges = faces.iter().flat_map(|&face| edges_of(face));
        let mut all: Vec<u64> = edges.map(|(a, b)| edge(a, b)).collect();
        all.sort_unstable();
        let (mut open, mut crowded) = (HashSet::new(), HashSet::new());
        for same in all.chunk_by(|a, b| a == b) {
            match same.len() {
                1 => open.insert(same[0]),
                2 => false,
                _ => crowded.insert(same[0]),
            };
        }
        Self { all, open, crowded }
    }
}

/// The open edges as closed walks without a repeated corner, against the
/// faces beside them.
fn rims_of(faces: &[Face], open: &HashSet<u64>) -> Vec<Vec<u32>> {
    let mut starts = Vec::new();
    let mut next: HashMap<u32, Vec<u32>> = HashMap::new();
    if open.is_empty() {
        return Vec::new();
    }
    for (a, b) in faces.iter().flat_map(|&face| edges_of(face)) {
        if open.contains(&edge(a, b)) {
            let list = next.entry(b).or_insert_with(|| {
                starts.push(b);
                Vec::new()
            });
            list.push(a);
        }
    }
    let mut rims = Vec::new();
    for start in starts {
        while next[&start].last().is_some() {
            let mut path = vec![start];
            let mut at = HashMap::from([(start, 0)]);
            loop {
                let from = path[path.len() - 1];
                // Faces that disagree about the outside: no closed walk here.
                let Some(to) = next.get_mut(&from).and_then(Vec::pop) else {
                    break;
                };
                if let Some(&seen) = at.get(&to) {
                    let rim = path.split_off(seen);
                    for v in &rim {
                        at.remove(v);
                    }
                    if rim.len() > 2 {
                        rims.push(rim);
                    }
                    if path.is_empty() {
                        break;
                    }
                }
                at.insert(to, path.len());
                path.push(to);
            }
        }
    }
    rims
}

fn length(points: &[[f64; 3]], a: u32, b: u32) -> f64 {
    let (a, b) = (points[a as usize], points[b as usize]);
    let [x, y, z] = [0, 1, 2].map(|k| a[k] - b[k]);
    (x * x + y * y + z * z).sqrt()
}

fn area(points: &[[f64; 3]], a: u32, b: u32, c: u32) -> f64 {
    let [a, b, c] = [a, b, c].map(|v| points[v as usize]);
    let [u, v] = [b, c].map(|p| [0, 1, 2].map(|k| p[k] - a[k]));
    let x = u[1] * v[2] - u[2] * v[1];
    let y = u[2] * v[0] - u[0] * v[2];
    let z = u[0] * v[1] - u[1] * v[0];
    (x * x + y * y + z * z).sqrt() / 2.0
}

/// New faces of one round, and the edges that they must not run into.
struct Fill {
    faces: Vec<Face>,
    near: HashSet<u64>,
}

impl Fill {
    /// Only edges between two corners of rims can be in the way.
    fn new(edges: &[u64], rims: &[Vec<u32>]) -> Self {
        let on_rim: HashSet<u32> = rims.iter().flatten().copied().collect();
        let both = |&&edge: &&u64| {
            on_rim.contains(&((edge >> 32) as u32)) && on_rim.contains(&(edge as u32))
        };
        Self {
            faces: Vec::new(),
            near: edges.iter().filter(both).copied().collect(),
        }
    }

    fn taken(&self, a: u32, b: u32) -> bool {
        self.near.contains(&edge(a, b))
    }

    /// Cuts the corners with the shortest new edges off a long rim until few
    /// enough are left.
    fn shorten(&mut self, mut rim: Vec<u32>, points: &[[f64; 3]]) -> Vec<u32> {
        while rim.len() > EXACT_RIM {
            let m = rim.len();
            let sides = |i: usize| ((i + m - 1) % m, (i + 1) % m);
            let mut order: Vec<(f64, usize)> = (0..m)
                .map(|i| {
                    let (h, j) = sides(i);
                    (length(points, rim[h], rim[j]), i)
                })
                .collect();
            order.sort_by(|a, b| a.0.total_cmp(&b.0));
            // One pass takes a third at most, never two neighbours, so the
            // fill grows inward evenly.
            let mut gone = vec![false; m];
            let mut cut = 0;
            for (_, i) in order {
                if cut * 3 >= m || m - cut <= EXACT_RIM {
                    break;
                }
                let (h, j) = sides(i);
                if gone[h] || gone[i] || gone[j] || self.taken(rim[h], rim[j]) {
                    continue;
                }
                gone[i] = true;
                cut += 1;
                self.faces.push([rim[h], rim[i], rim[j]]);
                self.near.insert(edge(rim[h], rim[j]));
            }
            if cut == 0 {
                break;
            }
            let mut corner = gone.into_iter();
            rim.retain(|_| !corner.next().unwrap_or(false));
        }
        rim
    }

    /// The triangles of least area across a rim, without an edge that the
    /// surface already has.
    fn smallest(&self, rim: &[u32], points: &[[f64; 3]]) -> Option<Vec<Face>> {
        let m = rim.len();
        let mut cost = vec![f64::INFINITY; m * m];
        let mut via = vec![0; m * m];
        for i in 0..m - 1 {
            cost[i * m + i + 1] = 0.0;
        }
        for gap in 2..m {
            for i in 0..m - gap {
                let j = i + gap;
                if gap < m - 1 && self.taken(rim[i], rim[j]) {
                    continue;
                }
                for k in i + 1..j {
                    let rest = cost[i * m + k] + cost[k * m + j];
                    if rest >= cost[i * m + j] {
                        continue;
                    }
                    let all = rest + area(points, rim[i], rim[k], rim[j]);
                    if all < cost[i * m + j] {
                        cost[i * m + j] = all;
                        via[i * m + j] = k;
                    }
                }
            }
        }
        if !cost[m - 1].is_finite() {
            return None;
        }
        let mut out = Vec::with_capacity(m - 2);
        let mut open = vec![(0, m - 1)];
        while let Some((i, j)) = open.pop() {
            if j - i < 2 {
                continue;
            }
            let k = via[i * m + j];
            out.push([rim[i], rim[k], rim[j]]);
            open.extend([(i, k), (k, j)]);
        }
        Some(out)
    }
}

/// Without flat scraps, and only with the vertices in use, numbered again.
fn finish(
    source: &Mesh,
    points: Vec<[f64; 3]>,
    faces: Vec<Face>,
    own: Vec<Option<u32>>,
    rims: &[Vec<u32>],
) -> Result<ClosedMesh> {
    // A flat scrap closes to two faces back to back. It holds nothing.
    let (pieces, count) = pieces_of(&faces, points.len());
    let mut size = vec![(0.0, 0.0, None); count];
    for (&face, &piece) in faces.iter().zip(&pieces) {
        let (volume, area_sum, origin) = &mut size[piece as usize];
        let corners = face.map(|v| points[v as usize]);
        // Measured from a corner of the piece: exact enough far from zero.
        let origin = *origin.get_or_insert(corners[0]);
        let [a, b, c] = corners.map(|p| [0, 1, 2].map(|k| p[k] - origin[k]));
        *volume += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0]))
            / 6.0;
        *area_sum += area(&points, face[0], face[1], face[2]);
    }
    let solid = |piece: u32| {
        let (volume, area, _) = size[piece as usize];
        f64::abs(volume) > 1e-5 * f64::powf(area, 1.5)
    };
    let kept = faces.iter().zip(&own).zip(&pieces);
    let kept = kept.filter(|&(_, &piece)| solid(piece));
    let (faces, sources): (Vec<Face>, Vec<Option<u32>>) =
        kept.map(|((&face, &own), _)| (face, own)).unzip();

    let mut place = vec![None; points.len()];
    let mut vertices = Vec::new();
    let triangles: Vec<Face> = faces
        .iter()
        .map(|face| {
            face.map(|v| {
                *place[v as usize].get_or_insert_with(|| {
                    vertices.push(points[v as usize].map(|x| x as f32));
                    vertices.len() as u32 - 1
                })
            })
        })
        .collect();
    let whole = |rim: &&Vec<u32>| rim.iter().all(|&v| place[v as usize].is_some());
    let holes = rims.iter().filter(whole).count();
    let left = sources.iter().filter(|source| source.is_some()).count();
    let materials = source
        .triangle_materials()
        .map(|own| spread(&triangles, &sources, own));
    let mesh = (!triangles.is_empty()).then(|| {
        Mesh::new_with_attributes(vertices, triangles, MeshAttributes::default(), materials)
    });
    place.truncate(source.vertex_count());
    Ok(ClosedMesh {
        mesh: mesh.transpose()?,
        holes,
        removed: source.triangle_count() - left,
        triangle_sources: sources,
        vertex_outputs: place,
    })
}

/// The number of the piece of each face. Faces that share a corner are one.
fn pieces_of(faces: &[Face], vertices: usize) -> (Vec<u32>, usize) {
    let mut parent: Vec<u32> = (0..vertices as u32).collect();
    fn root(parent: &mut [u32], mut i: u32) -> u32 {
        while parent[i as usize] != i {
            parent[i as usize] = parent[parent[i as usize] as usize];
            i = parent[i as usize];
        }
        i
    }
    for &[a, b, c] in faces {
        let to = root(&mut parent, a);
        for v in [b, c] {
            let from = root(&mut parent, v);
            parent[from as usize] = to;
        }
    }
    let mut names = HashMap::new();
    let ids = faces.iter().map(|&[a, _, _]| {
        let next = names.len() as u32;
        *names.entry(root(&mut parent, a)).or_insert(next)
    });
    let ids = ids.collect();
    (ids, names.len())
}

/// The material of every face. New ones get it from their neighbours, from
/// the rim of the hole inwards.
fn spread(faces: &[Face], sources: &[Option<u32>], materials: &[u32]) -> Vec<u32> {
    let mut found: Vec<Option<u32>> = sources
        .iter()
        .map(|source| source.map(|t| materials[t as usize]))
        .collect();
    let mut ring: Vec<usize> = (0..faces.len()).filter(|&t| found[t].is_none()).collect();
    let mut beside: HashMap<u64, Vec<usize>> = ring
        .iter()
        .flat_map(|&t| edges_of(faces[t]))
        .map(|(a, b)| (edge(a, b), Vec::new()))
        .collect();
    for (t, &face) in faces.iter().enumerate() {
        for (a, b) in edges_of(face) {
            if let Some(list) = beside.get_mut(&edge(a, b)) {
                list.push(t);
            }
        }
    }
    while !ring.is_empty() {
        let next: Vec<_> = ring
            .iter()
            .filter_map(|&t| {
                let around = edges_of(faces[t]).into_iter();
                let mut around = around.flat_map(|(a, b)| &beside[&edge(a, b)]);
                Some((t, around.find_map(|&other| found[other])?))
            })
            .collect();
        if next.is_empty() {
            break;
        }
        for (t, material) in next {
            found[t] = Some(material);
        }
        ring.retain(|&t| found[t].is_none());
    }
    found.into_iter().map(Option::unwrap_or_default).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::deformed_sphere;

    /// Every edge has one triangle on each side.
    fn is_closed(mesh: &Mesh) -> bool {
        let mut edges = std::collections::HashMap::new();
        for &[a, b, c] in mesh.triangles() {
            for (a, b) in [(a, b), (b, c), (c, a)] {
                let sides = edges.entry((a.min(b), a.max(b))).or_insert([0, 0]);
                sides[usize::from(a > b)] += 1;
            }
        }
        edges.values().all(|sides| *sides == [1, 1])
    }

    #[test]
    fn a_curved_hole_is_closed() {
        let whole = deformed_sphere(1.0, 32, 16).unwrap();
        assert!(is_closed(&whole));
        let open = Mesh::new(whole.vertices().to_vec(), whole.triangles()[40..].to_vec()).unwrap();
        assert!(!is_closed(&open));
        let closed = close_mesh(&open).unwrap();
        assert!(closed.holes > 0);
        let mesh = closed.mesh.unwrap();
        assert!(is_closed(&mesh));
        assert_eq!(closed.triangle_sources.len(), mesh.triangle_count());
        assert_eq!(closed.vertex_outputs.len(), open.vertex_count());
        for (triangle, source) in mesh.triangles().iter().zip(&closed.triangle_sources) {
            let Some(source) = source else { continue };
            let outputs = open.triangles()[*source as usize];
            let mut outputs = outputs.map(|v| closed.vertex_outputs[v as usize].unwrap());
            let mut triangle = *triangle;
            outputs.sort_unstable();
            triangle.sort_unstable();
            assert_eq!(triangle, outputs);
        }
    }
}
