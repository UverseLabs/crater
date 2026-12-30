//! Pins the exact CPU contour output (points with f64 bits, segments,
//! polylines, junctions, tangents, coplanar and on-contour records,
//! diagnostics) of `slice_plane`, `split_mesh_by_plane`, multilevel
//! isocontours and isobands. The digest was taken after the finishing-step
//! rewrite in 7fa92216, whose output a randomized differential test showed
//! byte-identical to its predecessor 881b3dfc; any change to it must be
//! deliberate. Repinned when the test sphere became platform-independent:
//! that rewrite's code gives this digest for the new sphere too.
use crater::{
    Mesh, MultiContourLimits, PlaneSplitOptions, SliceOptions, SlicePlane, SlicePointSource,
    SliceResult, primitives, scalar_isobands, scalar_multilevel_isocontours, slice_plane,
    split_mesh_by_plane,
};

/// FNV-1a over 64-bit words.
struct Digest(u64);

impl Digest {
    fn word(&mut self, value: u64) {
        for byte in value.to_le_bytes() {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn words(&mut self, values: impl IntoIterator<Item = u64>) {
        let values: Vec<u64> = values.into_iter().collect();
        self.word(values.len() as u64);
        for value in values {
            self.word(value);
        }
    }

    fn result(&mut self, result: &SliceResult) {
        self.word(result.points.len() as u64);
        for point in &result.points {
            self.words(point.position.map(f64::to_bits));
            match point.source {
                SlicePointSource::Vertex { vertex } => self.words([0, u64::from(vertex)]),
                SlicePointSource::Edge { vertices } => {
                    self.words([1, u64::from(vertices[0]), u64::from(vertices[1])])
                }
            }
        }
        self.word(result.segments.len() as u64);
        for segment in &result.segments {
            self.words(segment.points.map(u64::from));
            self.words(segment.source_triangles.iter().map(|&t| u64::from(t)));
            self.word(segment.kind as u64);
        }
        self.word(result.polylines.len() as u64);
        for polyline in &result.polylines {
            self.words(polyline.points.iter().map(|&p| u64::from(p)));
            self.words(polyline.segments.iter().map(|&s| u64::from(s)));
            self.word(u64::from(polyline.closed));
        }
        self.word(result.junctions.len() as u64);
        for junction in &result.junctions {
            self.word(u64::from(junction.point));
            self.words(junction.incident_segments.iter().map(|&s| u64::from(s)));
        }
        self.words(
            result
                .tangents
                .iter()
                .flat_map(|t| [u64::from(t.point), u64::from(t.source_triangle)]),
        );
        self.words(result.coplanar_triangles.iter().map(|&t| u64::from(t)));
        self.word(result.on_contour_edges.len() as u64);
        for edge in &result.on_contour_edges {
            self.words(edge.vertices.map(u64::from));
            self.words(edge.points.map(u64::from));
            self.words(edge.source_triangles.iter().map(|&t| u64::from(t)));
            self.words(edge.coplanar_triangles.iter().map(|&t| u64::from(t)));
            self.word(edge.kind as u64);
        }
        let d = result.diagnostics;
        self.words(
            [
                d.positive_triangles,
                d.negative_triangles,
                d.crossing_triangles,
                d.coplanar_triangles,
                d.tangent_triangles,
            ]
            .map(|count| count as u64),
        );
    }
}

/// A deterministic soup on a 0.5 grid (vertices lie exactly on the test
/// planes) with repeated, duplicated, flipped and non-manifold triangles.
fn grid_soup(seed: u64, vertices: usize, triangles: usize) -> Mesh {
    let mut state = seed;
    let mut next = |bound: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % bound
    };
    let positions: Vec<[f32; 3]> = (0..vertices)
        .map(|_| [0, 1, 2].map(|_| next(9) as f32 * 0.5 - 2.0))
        .collect();
    let mut faces: Vec<[u32; 3]> = (0..triangles)
        .map(|_| [0, 1, 2].map(|_| next(vertices as u64) as u32))
        .collect();
    let copies: Vec<_> = faces.iter().step_by(7).copied().collect();
    faces.extend(copies.iter().map(|&[a, b, c]| [a, c, b]));
    faces.extend(copies);
    Mesh::new(positions, faces).unwrap()
}

/// Debug builds stopped at a triangle that names a vertex twice.
#[test]
fn isobands_take_a_triangle_with_a_repeated_vertex() {
    let corners = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let mesh = Mesh::new(corners, vec![[0, 1, 2], [1, 1, 0], [1, 0, 1], [0, 1, 1]]).unwrap();
    let options = SliceOptions::default();
    let levels = [0.25, 0.75];
    let found =
        scalar_isobands(&mesh, &[0.0, 1.0, 0.0], &levels, options, MultiContourLimits::default());
    assert_eq!(found.unwrap().bands[0].triangle_provenance, [0, 0]);
}

#[test]
fn slice_outputs_match_the_pinned_digest() {
    let meshes = [
        primitives::deformed_sphere(1.0, 90, 70).unwrap(),
        primitives::cube(2.0).unwrap(),
        grid_soup(0x9e37_79b9_7f4a_7c15, 30, 400),
        grid_soup(0x1234_5678_9abc_def1, 300, 6000),
    ];
    let planes = [
        SlicePlane::from_point_normal([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]).unwrap(),
        SlicePlane::from_point_normal([0.0, 0.0, 0.5], [0.0, 0.0, -1.0]).unwrap(),
        SlicePlane::from_point_normal([0.5, 0.0, 0.0], [1.0, 0.0, 0.0]).unwrap(),
        SlicePlane::from_point_normal([0.1, -0.2, 0.3], [0.3, -0.7, 0.2]).unwrap(),
        SlicePlane::from_point_normal([0.0, 0.0, 0.0], [1.0, 1.0, 0.0]).unwrap(),
    ];
    let option_sets = [
        SliceOptions::default(),
        SliceOptions {
            tolerance: 0.3,
            include_coplanar_interior_edges: true,
        },
    ];
    let mut digest = Digest(0xcbf2_9ce4_8422_2325);
    for mesh in &meshes {
        for plane in planes {
            for options in option_sets {
                digest.result(&slice_plane(mesh, plane, options).unwrap());
                for cap in [false, true] {
                    let split = split_mesh_by_plane(
                        mesh,
                        plane,
                        PlaneSplitOptions {
                            slice: options,
                            cap,
                            cap_material: None,
                        },
                    );
                    if let Ok(split) = split {
                        digest.result(&split.contour);
                        digest.word(u64::from(split.capped));
                        for side in [&split.negative, &split.positive] {
                            digest.word(side.triangle_provenance.len() as u64);
                            if let Some(side) = &side.mesh {
                                digest.words(
                                    side.vertices().iter().flatten().map(|v| u64::from(v.to_bits())),
                                );
                            }
                        }
                    } else {
                        digest.word(u64::MAX);
                    }
                }
            }
        }
        let scalars: Vec<f64> = mesh
            .vertices()
            .iter()
            .map(|p| f64::from(p[0]) * 0.7 + f64::from(p[1]) * f64::from(p[2]))
            .collect();
        let levels = [scalars[0], scalars[0] + 0.01, -0.2, 0.3, 0.3, 0.5];
        for options in option_sets {
            let contours = scalar_multilevel_isocontours(
                mesh,
                &scalars,
                &levels,
                options,
                MultiContourLimits::default(),
            )
            .unwrap();
            for level in &contours.levels {
                digest.word(level.level.to_bits());
                digest.result(&level.contour);
            }
            let bands = scalar_isobands(
                mesh,
                &scalars,
                &[-0.5, -0.2, 0.0, 0.3, 0.5],
                options,
                MultiContourLimits::default(),
            )
            .unwrap();
            for level in &bands.contours.levels {
                digest.result(&level.contour);
            }
            for band in &bands.bands {
                digest.word(band.triangle_provenance.len() as u64);
            }
        }
    }
    println!("digest {:016x}", digest.0);
    assert_eq!(digest.0, PINNED_DIGEST, "digest {:016x}", digest.0);
}

const PINNED_DIGEST: u64 = 0x3cd4_fc19_0464_600d;
