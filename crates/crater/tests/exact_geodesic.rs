//! Exact polyhedral geodesics (`GeodesicMode::Exact`) against analytic
//! ground truth (plane, unrolled cylinder, cube unfolding, sphere great
//! circles), against a subdivided copy of the same surface (identical metric,
//! so identical exact distances), and against the Edge / Steiner upper bounds.
use std::collections::HashMap;

use crater::Mesh;
use crater::geodesic::{
    DegenerateTrianglePolicy, ExactPathLocation, GeodesicField, GeodesicMode, GeodesicOptions,
    SurfaceGeodesic, SurfacePointProvenance,
};
use crater::primitives;

fn exact() -> GeodesicOptions {
    GeodesicOptions {
        mode: GeodesicMode::Exact,
        ..GeodesicOptions::default()
    }
}

fn mode(mode: GeodesicMode) -> GeodesicOptions {
    GeodesicOptions {
        mode,
        ..GeodesicOptions::default()
    }
}

fn exact_field(mesh: &Mesh, sources: &[u32]) -> GeodesicField {
    SurfaceGeodesic::new(mesh, exact())
        .unwrap()
        .distances(sources)
        .unwrap()
}

fn pos(mesh: &Mesh, v: u32) -> [f64; 3] {
    mesh.vertices()[v as usize].map(f64::from)
}

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// Deterministic pseudo-random value in [0, 1).
fn hash01(i: u32, j: u32, salt: u32) -> f32 {
    let mut h = i
        .wrapping_mul(0x9E37_79B1)
        .wrapping_add(j.wrapping_mul(0x85EB_CA77))
        .wrapping_add(salt.wrapping_mul(0xC2B2_AE3D));
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    (h >> 8) as f32 / (1u32 << 24) as f32
}

/// Jittered planar grid in z = 0 with alternating diagonals; `keep` filters
/// quads (for non-convex domains).
fn plane_grid(n: u32, jitter: f32, keep: impl Fn(u32, u32) -> bool) -> Mesh {
    let mut vertices = Vec::new();
    let step = 1.0 / n as f32;
    for j in 0..=n {
        for i in 0..=n {
            let interior = i > 0 && i < n && j > 0 && j < n;
            let (dx, dy) = if interior {
                (
                    (hash01(i, j, 1) - 0.5) * jitter * step,
                    (hash01(i, j, 2) - 0.5) * jitter * step,
                )
            } else {
                (0.0, 0.0)
            };
            vertices.push([i as f32 * step + dx, j as f32 * step + dy, 0.0]);
        }
    }
    let id = |i: u32, j: u32| j * (n + 1) + i;
    let mut triangles = Vec::new();
    for j in 0..n {
        for i in 0..n {
            if !keep(i, j) {
                continue;
            }
            let (a, b, c, d) = (id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1));
            if (i + j) % 2 == 0 {
                triangles.push([a, b, c]);
                triangles.push([a, c, d]);
            } else {
                triangles.push([a, b, d]);
                triangles.push([b, c, d]);
            }
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

fn assert_rel(actual: f64, expected: f64, rel: f64, what: &str) {
    let scale = expected.abs().max(1.0e-30);
    assert!(
        (actual - expected).abs() <= rel * scale,
        "{what}: {actual} vs {expected} (rel {:e})",
        (actual - expected).abs() / scale
    );
}

#[test]
fn plane_distances_are_euclidean_single_and_multi_source() {
    let mesh = plane_grid(24, 0.6, |_, _| true);
    let n = mesh.vertex_count() as u32;
    for sources in [vec![0], vec![12 * 25 + 7], vec![3, 300, n - 1]] {
        let field = exact_field(&mesh, &sources);
        for v in 0..n {
            let expected = sources
                .iter()
                .map(|&s| dist3(pos(&mesh, s), pos(&mesh, v)))
                .fold(f64::INFINITY, f64::min);
            assert_rel(field.vertex_distances()[v as usize], expected, 1.0e-12, "plane");
        }
    }
}

#[test]
fn non_convex_plane_wraps_around_the_reflex_corner() {
    // L-shape: the quadrant i >= n/2, j >= n/2 is removed; the reflex corner
    // is the boundary vertex (n/2, n/2).
    let n = 16;
    let half = n / 2;
    let mesh = plane_grid(n, 0.0, |i, j| !(i >= half && j >= half));
    let id = |i: u32, j: u32| j * (n + 1) + i;
    let source = id(n, 0);
    let corner = pos(&mesh, id(half, half));
    let field = exact_field(&mesh, &[source]);
    let s = pos(&mesh, source);
    // Every vertex of the upper-left arm with j > half: the straight segment
    // from the source leaves the domain when it passes right of the corner.
    for j in 0..=n {
        for i in 0..=n {
            if i > half && j > half {
                continue;
            }
            let v = id(i, j);
            let p = pos(&mesh, v);
            // Visible iff the segment stays in the L: blocked when it crosses
            // the removed quadrant, i.e. when the corner is strictly left of
            // the direction source -> p.
            let cross = (p[0] - s[0]) * (corner[1] - s[1]) - (p[1] - s[1]) * (corner[0] - s[0]);
            let expected = if j > half && cross > 0.0 {
                dist3(s, corner) + dist3(corner, p)
            } else {
                dist3(s, p)
            };
            assert_rel(field.vertex_distances()[v as usize], expected, 1.0e-12, "L-shape");
        }
    }
}

fn cylinder(radius: f32, height: f32, segments: u32, rings: u32) -> Mesh {
    let mut vertices = Vec::new();
    for j in 0..=rings {
        let z = height * j as f32 / rings as f32;
        for i in 0..segments {
            let theta = std::f32::consts::TAU * i as f32 / segments as f32;
            vertices.push([radius * theta.cos(), radius * theta.sin(), z]);
        }
    }
    let id = |i: u32, j: u32| j * segments + i % segments;
    let mut triangles = Vec::new();
    for j in 0..rings {
        for i in 0..segments {
            let (a, b, c, d) = (id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1));
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

#[test]
fn cylinder_distances_match_the_unrolled_strip() {
    let (segments, rings) = (40, 30);
    let mesh = cylinder(1.0, 3.0, segments, rings);
    let source = 7 * segments + 3;
    let field = exact_field(&mesh, &[source]);
    for v in 0..mesh.vertex_count() as u32 {
        let (i, j) = (v % segments, v / segments);
        let si = source % segments;
        // Unrolled: neighbouring vertices of one ring are one chord apart.
        let _ = j;
        let chord = dist3(pos(&mesh, 0), pos(&mesh, 1));
        let dz = pos(&mesh, v)[2] - pos(&mesh, source)[2];
        let di = (i as i64 - si as i64).rem_euclid(segments as i64);
        let steps = di.min(segments as i64 - di) as f64;
        let expected = (steps * steps * chord * chord + dz * dz).sqrt();
        // f32 vertex rounding makes the chords differ in the 7th digit.
        assert_rel(field.vertex_distances()[v as usize], expected, 2.0e-6, "cylinder");
    }
}

/// Cube [-1, 1]^3 with a k x k grid per face (shared seam vertices).
fn grid_cube(k: u32) -> Mesh {
    let mut vertices: Vec<[f32; 3]> = Vec::new();
    let mut index: HashMap<[i64; 3], u32> = HashMap::new();
    let mut triangles = Vec::new();
    let mut vertex = |p: [f32; 3]| -> u32 {
        let key = p.map(|value| (value * 1024.0).round() as i64);
        *index.entry(key).or_insert_with(|| {
            vertices.push(p);
            (vertices.len() - 1) as u32
        })
    };
    // (normal axis, sign); the face basis (u, v) keeps outward orientation.
    for axis in 0..3 {
        for sign in [-1.0_f32, 1.0] {
            let (ua, va) = ((axis + 1) % 3, (axis + 2) % 3);
            let point = |a: u32, b: u32| {
                let mut p = [0.0_f32; 3];
                p[axis] = sign;
                p[ua] = -1.0 + 2.0 * a as f32 / k as f32;
                p[va] = -1.0 + 2.0 * b as f32 / k as f32;
                p
            };
            let mut ids = vec![0u32; ((k + 1) * (k + 1)) as usize];
            for b in 0..=k {
                for a in 0..=k {
                    ids[(b * (k + 1) + a) as usize] = vertex(point(a, b));
                }
            }
            for b in 0..k {
                for a in 0..k {
                    let q = |da: u32, db: u32| ids[((b + db) * (k + 1) + a + da) as usize];
                    let (p00, p10, p11, p01) = (q(0, 0), q(1, 0), q(1, 1), q(0, 1));
                    if sign > 0.0 {
                        triangles.push([p00, p10, p11]);
                        triangles.push([p00, p11, p01]);
                    } else {
                        triangles.push([p00, p11, p10]);
                        triangles.push([p00, p01, p11]);
                    }
                }
            }
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

#[test]
fn cube_distances_match_the_unfolding() {
    let k = 8;
    let mesh = grid_cube(k);
    let source = (0..mesh.vertex_count() as u32)
        .find(|&v| pos(&mesh, v) == [0.0, 0.0, 1.0])
        .unwrap();
    let field = exact_field(&mesh, &[source]);
    let mut checked = 0;
    for v in 0..mesh.vertex_count() as u32 {
        let [x, y, z] = pos(&mesh, v);
        let d = field.vertex_distances()[v as usize];
        let expected = if z == 1.0 {
            (x * x + y * y).sqrt()
        } else if z == -1.0 {
            if x.abs() == 1.0 || y.abs() == 1.0 {
                continue;
            }
            // Bottom face: across one side face (the four direct unfoldings).
            [(x, y), (-x, y), (y, x), (-y, x)]
                .iter()
                .map(|&(u, w)| ((4.0 - u).powi(2) + w * w).sqrt())
                .fold(f64::INFINITY, f64::min)
        } else if x.abs() == 1.0 {
            ((2.0 - z).powi(2) + y * y).sqrt()
        } else {
            ((2.0 - z).powi(2) + x * x).sqrt()
        };
        assert_rel(d, expected, 1.0e-12, "cube");
        checked += 1;
    }
    assert!(checked > 300);
}

fn icosphere(level: u32) -> Mesh {
    let t = (1.0 + 5.0_f64.sqrt()) / 2.0;
    let mut vertices: Vec<[f64; 3]> = vec![
        [-1.0, t, 0.0],
        [1.0, t, 0.0],
        [-1.0, -t, 0.0],
        [1.0, -t, 0.0],
        [0.0, -1.0, t],
        [0.0, 1.0, t],
        [0.0, -1.0, -t],
        [0.0, 1.0, -t],
        [t, 0.0, -1.0],
        [t, 0.0, 1.0],
        [-t, 0.0, -1.0],
        [-t, 0.0, 1.0],
    ];
    let mut faces: Vec<[u32; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    let normalize = |p: [f64; 3]| {
        let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        [p[0] / l, p[1] / l, p[2] / l]
    };
    for p in &mut vertices {
        *p = normalize(*p);
    }
    for _ in 0..level {
        let mut mid: HashMap<(u32, u32), u32> = HashMap::new();
        let mut next = Vec::new();
        for f in &faces {
            let mut m = [0u32; 3];
            for e in 0..3 {
                let (a, b) = (f[e], f[(e + 1) % 3]);
                let key = (a.min(b), a.max(b));
                m[e] = *mid.entry(key).or_insert_with(|| {
                    let (pa, pb) = (vertices[a as usize], vertices[b as usize]);
                    vertices.push(normalize([pa[0] + pb[0], pa[1] + pb[1], pa[2] + pb[2]]));
                    (vertices.len() - 1) as u32
                });
            }
            next.push([f[0], m[0], m[2]]);
            next.push([f[1], m[1], m[0]]);
            next.push([f[2], m[2], m[1]]);
            next.push([m[0], m[1], m[2]]);
        }
        faces = next;
    }
    Mesh::new(
        vertices.iter().map(|p| p.map(|v| v as f32)).collect(),
        faces,
    )
    .unwrap()
}

#[test]
fn sphere_distances_converge_to_great_circles() {
    let mut previous = f64::INFINITY;
    for level in [2, 3, 4, 5] {
        let mesh = icosphere(level);
        let field = exact_field(&mesh, &[0]);
        let p0 = pos(&mesh, 0);
        let mut worst = 0.0_f64;
        for v in 0..mesh.vertex_count() as u32 {
            let p = pos(&mesh, v);
            let r0 = dist3(p0, [0.0; 3]);
            let r = dist3(p, [0.0; 3]);
            let cos = (p0[0] * p[0] + p0[1] * p[1] + p0[2] * p[2]) / (r0 * r);
            let great = cos.clamp(-1.0, 1.0).acos();
            let d = field.vertex_distances()[v as usize];
            // A surface path is never shorter than the chord.
            assert!(d >= dist3(p0, p) * (1.0 - 1.0e-12));
            worst = worst.max((d - great).abs());
        }
        // Discretisation error ~ h^2: at least 3x smaller per level.
        assert!(worst < previous / 3.0, "level {level}: {worst} vs {previous}");
        previous = worst;
    }
    assert!(previous < 2.0e-3, "level 5 error {previous}");
}

/// Splits every facet 1-to-4 at its edge midpoints. With coordinates on a
/// coarse dyadic grid the midpoints are exact, so the polyhedral surface (and
/// every exact geodesic distance) is unchanged.
fn subdivide(mesh: &Mesh) -> Mesh {
    let mut vertices = mesh.vertices().to_vec();
    let mut mid: HashMap<(u32, u32), u32> = HashMap::new();
    let mut faces = Vec::new();
    for f in mesh.triangles() {
        let mut m = [0u32; 3];
        for e in 0..3 {
            let (a, b) = (f[e], f[(e + 1) % 3]);
            m[e] = *mid.entry((a.min(b), a.max(b))).or_insert_with(|| {
                let (pa, pb) = (vertices[a as usize], vertices[b as usize]);
                let p = [0, 1, 2].map(|i| (pa[i] + pb[i]) * 0.5);
                for i in 0..3 {
                    assert_eq!(f64::from(p[i]), (f64::from(pa[i]) + f64::from(pb[i])) * 0.5);
                }
                vertices.push(p);
                (vertices.len() - 1) as u32
            });
        }
        faces.push([f[0], m[0], m[2]]);
        faces.push([f[1], m[1], m[0]]);
        faces.push([f[2], m[2], m[1]]);
        faces.push([m[0], m[1], m[2]]);
    }
    Mesh::new(vertices, faces).unwrap()
}

fn quantized_deformed_sphere(segments: u32, rings: u32) -> Mesh {
    let mesh = primitives::deformed_sphere(1.0, segments, rings).unwrap();
    let vertices = mesh
        .vertices()
        .iter()
        .map(|p| p.map(|v| (v * 4096.0).round() / 4096.0))
        .collect();
    Mesh::new(vertices, mesh.triangles().to_vec()).unwrap()
}

#[test]
fn subdividing_the_same_surface_leaves_exact_distances_unchanged() {
    let coarse = quantized_deformed_sphere(28, 14);
    let fine = subdivide(&subdivide(&coarse));
    let n = coarse.vertex_count();
    let sources = [5, 200];
    let coarse_exact = exact_field(&coarse, &sources);
    let fine_exact = exact_field(&fine, &sources);
    let mut edge_excess = 0.0_f64;
    let coarse_edge = SurfaceGeodesic::new(&coarse, GeodesicOptions::default())
        .unwrap()
        .distances(&sources)
        .unwrap();
    let fine_edge = SurfaceGeodesic::new(&fine, GeodesicOptions::default())
        .unwrap()
        .distances(&sources)
        .unwrap();
    for v in 0..n {
        assert_rel(
            fine_exact.vertex_distances()[v],
            coarse_exact.vertex_distances()[v],
            1.0e-12,
            "subdivision invariance",
        );
        // 1-to-4 splits add no shortcut between original vertices to the
        // edge graph, so its distances do not move either; they stay above.
        assert_rel(
            fine_edge.vertex_distances()[v],
            coarse_edge.vertex_distances()[v],
            1.0e-12,
            "edge mode",
        );
        edge_excess = edge_excess.max(coarse_edge.vertex_distances()[v] - coarse_exact.vertex_distances()[v]);
    }
    assert!(edge_excess > 1.0e-2, "edge-mode excess {edge_excess}");
}

#[test]
fn exact_is_below_steiner_and_edge_and_above_the_chord() {
    let mesh = primitives::deformed_sphere(1.0, 48, 24).unwrap();
    let sources = [3, 500, 900];
    let exact_d = exact_field(&mesh, &sources);
    let steiner = SurfaceGeodesic::new(&mesh, mode(GeodesicMode::TriangleSteiner))
        .unwrap()
        .distances(&sources)
        .unwrap();
    let edge = SurfaceGeodesic::new(&mesh, mode(GeodesicMode::Edge))
        .unwrap()
        .distances(&sources)
        .unwrap();
    let mut strictly_below = 0;
    for v in 0..mesh.vertex_count() {
        let e = exact_d.vertex_distances()[v];
        let s = steiner.vertex_distances()[v];
        assert!(e <= s * (1.0 + 1.0e-12), "vertex {v}: exact {e} > steiner {s}");
        assert!(e <= edge.vertex_distances()[v] * (1.0 + 1.0e-12));
        let chord = sources
            .iter()
            .map(|&src| dist3(pos(&mesh, src), pos(&mesh, v as u32)))
            .fold(f64::INFINITY, f64::min);
        assert!(e >= chord * (1.0 - 1.0e-12));
        if e < s * (1.0 - 1.0e-6) {
            strictly_below += 1;
        }
    }
    assert!(strictly_below > mesh.vertex_count() / 2);
}

fn check_path(mesh: &Mesh, field: &GeodesicField, target: u32) {
    let path = field.exact_path_to(target).unwrap().unwrap();
    let first = path.points.first().unwrap();
    let last = path.points.last().unwrap();
    assert_eq!(first.location, ExactPathLocation::Vertex(path.source_vertex));
    assert_eq!(last.location, ExactPathLocation::Vertex(target));
    assert_eq!(first.distance_from_source, 0.0);
    let mut length = 0.0;
    for pair in path.points.windows(2) {
        length += dist3(pair[0].position, pair[1].position);
        assert!(pair[1].distance_from_source >= pair[0].distance_from_source - 1.0e-12);
    }
    assert_rel(length, path.distance, 1.0e-9, "path length");
    for point in &path.points {
        if let ExactPathLocation::Edge {
            vertices,
            parameter,
        } = point.location
        {
            assert!((0.0..=1.0).contains(&parameter));
            let (a, b) = (pos(mesh, vertices[0]), pos(mesh, vertices[1]));
            let expected = [0, 1, 2].map(|i| a[i] + (b[i] - a[i]) * parameter);
            assert!(dist3(expected, point.position) < 1.0e-12);
        }
    }
    let compact = field.shortest_path_to(target).unwrap().unwrap();
    assert_eq!(compact.points.len(), path.points.len());
    for (point, exact_point) in compact.points.iter().zip(&path.points) {
        let edge = matches!(point.provenance, SurfacePointProvenance::EdgeCrossing { .. });
        assert_eq!(edge, matches!(exact_point.location, ExactPathLocation::Edge { .. }));
    }
}

#[test]
fn exact_paths_are_straight_polylines_with_the_field_length() {
    let plane = plane_grid(20, 0.6, |_, _| true);
    let field = exact_field(&plane, &[0]);
    let target = plane.vertex_count() as u32 - 1;
    check_path(&plane, &field, target);
    // On the plane the path is the straight segment.
    let path = field.exact_path_to(target).unwrap().unwrap();
    let (a, b) = (pos(&plane, 0), pos(&plane, target));
    for point in &path.points {
        let p = point.position;
        let cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
        assert!(cross.abs() < 1.0e-12);
    }

    let sphere = primitives::deformed_sphere(1.0, 48, 24).unwrap();
    let field = exact_field(&sphere, &[3, 700]);
    for target in (0..sphere.vertex_count() as u32).step_by(37) {
        check_path(&sphere, &field, target);
    }

    let cube = grid_cube(6);
    let field = exact_field(&cube, &[0]);
    for target in 0..cube.vertex_count() as u32 {
        check_path(&cube, &field, target);
    }

    let n = 16;
    let half = n / 2;
    let l_shape = plane_grid(n, 0.0, |i, j| !(i >= half && j >= half));
    let field = exact_field(&l_shape, &[n]);
    let target = (n + 1) * n + n / 4; // (0.25, 1): behind the reflex corner
    check_path(&l_shape, &field, target);
    let path = field.exact_path_to(target).unwrap().unwrap();
    let corner = half * (n + 1) + half;
    assert!(path
        .points
        .iter()
        .any(|point| point.location == ExactPathLocation::Vertex(corner)));
}

#[test]
fn components_junctions_and_degenerate_facets() {
    // Two disjoint triangles: the unsourced one stays at infinity.
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [5.0, 0.0, 0.0],
            [6.0, 0.0, 0.0],
            [5.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )
    .unwrap();
    let field = exact_field(&mesh, &[0]);
    assert_eq!(field.vertex_distances()[4], f64::INFINITY);
    assert_eq!(field.nearest_source(4).unwrap(), None);
    assert!(field.exact_path_to(4).unwrap().is_none());

    // Three sheets sharing edge 0-1: every sheet is reached across the
    // junction edge.
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [0.5, 0.0, 1.0],
            [0.5, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    )
    .unwrap();
    let field = exact_field(&mesh, &[2]);
    let d2 = dist3(pos(&mesh, 2), [0.5, 0.0, 0.0]);
    assert_rel(field.vertex_distances()[3], d2 + 1.0, 1.0e-12, "junction sheet");
    assert_rel(field.vertex_distances()[4], d2 + 1.0, 1.0e-12, "junction sheet");
    check_path(&mesh, &field, 3);

    // A zero-area facet between two good ones: kept edges stay walkable.
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, -1.0, 0.0],
        ],
        vec![[0, 2, 3], [2, 1, 3], [0, 1, 2], [0, 4, 1]],
    )
    .unwrap();
    for policy in [DegenerateTrianglePolicy::KeepEdges, DegenerateTrianglePolicy::Skip] {
        let graph = SurfaceGeodesic::new(
            &mesh,
            GeodesicOptions {
                mode: GeodesicMode::Exact,
                degenerate_policy: policy,
                ..GeodesicOptions::default()
            },
        )
        .unwrap();
        let field = graph.distances(&[3]).unwrap();
        assert!(field.vertex_distances().iter().all(|d| d.is_finite()));
        // The zero-area facet is not unfolded: the straight drop through it
        // (length 2) is replaced by the walk around it, an upper bound.
        let d4 = field.vertex_distances()[4];
        assert_rel(d4, 2.0 * 2.0_f64.sqrt(), 1.0e-12, "degenerate barrier");
        check_path(&mesh, &field, 4);
    }
}

#[cfg(feature = "gpu-core")]
#[test]
fn gpu_preparation_refuses_the_exact_mode() {
    use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
    let Ok(device) = pollster::block_on(GpuMeshDevice::request()) else {
        eprintln!("no GPU adapter; skipped");
        return;
    };
    let mesh = primitives::deformed_sphere(1.0, 16, 8).unwrap();
    let graph = SurfaceGeodesic::new(&mesh, exact()).unwrap();
    assert!(matches!(
        device.prepare_geodesic(&graph),
        Err(GpuMeshAssetError::UnsupportedExactGeodesic)
    ));
}

#[test]
fn exact_fields_are_deterministic_and_order_independent() {
    let mesh = primitives::deformed_sphere(1.0, 40, 20).unwrap();
    let graph = SurfaceGeodesic::new(&mesh, exact()).unwrap();
    let a = graph.distances(&[10, 400, 10]).unwrap();
    let b = graph.distances(&[400, 10]).unwrap();
    assert_eq!(a.source_vertices(), &[10, 400]);
    assert!(a
        .vertex_distances()
        .iter()
        .zip(b.vertex_distances())
        .all(|(x, y)| x.to_bits() == y.to_bits()));
    assert_eq!(a.node_sources(), b.node_sources());
    let stats = a.exact_stats().unwrap();
    assert!(stats.windows_propagated > 0);
    assert!(SurfaceGeodesic::new(&mesh, GeodesicOptions::default())
        .unwrap()
        .distances(&[10])
        .unwrap()
        .exact_stats()
        .is_none());
}
